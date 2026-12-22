# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Block-sparse MoBA mean-K routing and forward-only block-sparse attention.

Provides four inference primitives with exact PyTorch CPU fallbacks, standalone
CuTe DSL / Triton CUDA selectors, and Tensor-Core Triton CUDA attention kernels:

- :func:`compute_block_means`: FP32 mean reduction over uniform sequence blocks
  (handling partial tail blocks exactly).
- :func:`select_topk_blocks`: aligned chunked query-vs-mean scoring with exact
  IEEE bit-ordered tie-breaking (smaller block IDs win ties; ``-inf`` becomes
  ``-1``) backed by a 3-tier exact selector (CuTe DSL radix -> Triton BF16
  top-K -> portable PyTorch).
- :func:`block_sparse_attention`: block-sparse attention over contiguous
  ``(B, Nkv, H, D)`` K/V tensors (bidirectional mode).
- :func:`paged_block_sparse_attention`: block-sparse attention over resident
  and scratch ``(pages, 2, S, D)`` K/V page banks (causal/streaming mode).
"""

from __future__ import annotations

import torch
from torch import Tensor

from memor._device import is_nvidia_cuda_device
from memor.kernels.quantization import triton_is_usable

from ._moba_radix_selector import cute_selector_available, select_blocks_cute

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

_SCORE_WORKSPACE_BYTES = 1 << 30
_SCORE_COLUMN_ALIGNMENT = 64
_TILE_SCAN_GROUPS = 4096
_MERGE_BLOCK_Q = 32
_SM103_MERGE_BLOCK_Q = 16
_MAX_HEADS_PER_SPARSE_CALL = 8
_MAX_PACKED_WORKSPACE_BYTES = 2 << 30
if _HAS_TRITON:
    _LOG2E = tl.constexpr(1.4426950408889634)


# ---------------------------------------------------------------------------
# Block mean summaries
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["NUM_TOKENS", "BATCH"])
    def _block_means_kernel(
        KEYS_ptr,
        OUT_ptr,
        NUM_TOKENS,
        BATCH,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        KB_stride: tl.int64,
        KN_stride: tl.int64,
        KH_stride: tl.int64,
        OB_stride: tl.int64,
        OG_stride: tl.int64,
        OH_stride: tl.int64,
        BLOCK_SIZE: tl.constexpr,
        D_BLOCK: tl.constexpr,
    ):
        block = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        batch = tl.program_id(2).to(tl.int64)

        rows = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        channels = tl.arange(0, D_BLOCK)
        mask = (rows[:, None] < NUM_TOKENS) & (channels[None, :] < HEAD_DIM)
        values = tl.load(
            KEYS_ptr
            + batch * KB_stride
            + rows[:, None] * KN_stride
            + head * KH_stride
            + channels[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        valid_count = tl.minimum(BLOCK_SIZE, NUM_TOKENS - block * BLOCK_SIZE).to(tl.float32)
        mean = tl.sum(values, axis=0) / valid_count
        tl.store(
            OUT_ptr + batch * OB_stride + block * OG_stride + head * OH_stride + channels,
            mean.to(OUT_ptr.dtype.element_ty),
            mask=channels < HEAD_DIM,
        )


@torch.no_grad()
def compute_block_means(keys: Tensor, block_size: int) -> Tensor:
    """Compute per-block mean keys ``(B, ceil(N / S), H, D)`` from ``(B, N, H, D)`` keys.

    Reductions accumulate in FP32 and round once to ``keys.dtype``. Partial
    trailing blocks divide by their exact valid token count.
    """
    if keys.ndim != 4:
        raise ValueError(f"Expected 4D (B, N, H, D) keys, got shape {tuple(keys.shape)}.")
    batch, num_tokens, num_heads, head_dim = keys.shape
    if num_tokens == 0:
        return keys.new_empty((batch, 0, num_heads, head_dim))

    num_blocks = (num_tokens + block_size - 1) // block_size
    if (
        _HAS_TRITON
        and keys.device.type in ("cuda", "xpu")
        and triton_is_usable(keys.device)
        and keys.stride(-1) == 1
        and (block_size & (block_size - 1)) == 0
    ):
        output = torch.empty(
            (batch, num_blocks, num_heads, head_dim), device=keys.device, dtype=keys.dtype
        )
        _block_means_kernel[(num_blocks, num_heads, batch)](
            keys,
            output,
            num_tokens,
            batch,
            num_heads,
            head_dim,
            keys.stride(0),
            keys.stride(1),
            keys.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            BLOCK_SIZE=block_size,
            D_BLOCK=triton.next_power_of_2(head_dim),
            num_warps=4,
        )
        return output

    padded_tokens = num_blocks * block_size
    with torch.autocast(device_type=keys.device.type, enabled=False):
        if padded_tokens == num_tokens:
            grouped = keys.float().reshape(batch, num_blocks, block_size, num_heads, head_dim)
            return grouped.mean(dim=2).to(keys.dtype)
        padded = keys.new_zeros((batch, padded_tokens, num_heads, head_dim), dtype=torch.float32)
        padded[:, :num_tokens].copy_(keys.float())
        grouped = padded.reshape(batch, num_blocks, block_size, num_heads, head_dim)
        lengths = (
            num_tokens
            - torch.arange(num_blocks, device=keys.device, dtype=torch.float32) * block_size
        ).clamp(max=float(block_size))
        return (grouped.sum(dim=2) / lengths[None, :, None, None]).to(keys.dtype)


# ---------------------------------------------------------------------------
# Top-K block selection (3-tier exact: CuTe DSL -> Triton -> portable PyTorch)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _select_blocks_triton_kernel(
        scores,
        selected,
        ROW_SHAPE: tl.constexpr,
        ROW_STRIDES: tl.constexpr,
        COLUMN_STRIDE: tl.constexpr,
        COLUMNS: tl.constexpr,
        WIDTH: tl.constexpr,
        PADDED_COLUMNS: tl.constexpr,
        PADDED_WIDTH: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        remainder = row
        source_offset = tl.full((), 0, tl.int64)
        for axis in tl.static_range(len(ROW_SHAPE) - 1, -1, -1):
            coordinate = remainder % ROW_SHAPE[axis]
            source_offset += coordinate * ROW_STRIDES[axis]
            remainder //= ROW_SHAPE[axis]

        columns = tl.arange(0, PADDED_COLUMNS)
        column_offsets = columns.to(tl.int64) * COLUMN_STRIDE
        values = tl.load(
            scores + source_offset + column_offsets,
            columns < COLUMNS,
            other=-float("inf"),
        )
        bits = values.to(tl.uint16, bitcast=True).to(tl.uint32)

        # Exact IEEE BF16 float-flip: NaN > +inf > finite > +0 > -0 > -inf.
        magnitude = bits & 0x7FFF
        ordered_scores = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
        ordered_scores = tl.where(magnitude > 0x7F80, 0xFFFF, ordered_scores)

        # Pack score with inverted column ID so smaller IDs win ties; padding = 0 < -inf.
        keys = (ordered_scores << 16) | (0xFFFF - columns.to(tl.uint32))
        keys = tl.where(columns < COLUMNS, keys, 0).to(tl.uint32)
        if PADDED_COLUMNS == 1:
            best_keys = keys
        elif PADDED_WIDTH == 1:
            best_keys = tl.max(keys, axis=0, keep_dims=True)
        else:
            best_keys = tl.topk(keys, PADDED_WIDTH)
        block_ids = (0xFFFF - (best_keys & 0xFFFF)).to(tl.int32)
        block_ids = tl.where((best_keys >> 16) > 0x007F, block_ids, -1)
        positions = tl.arange(0, PADDED_WIDTH)
        tl.store(selected + row * WIDTH + positions, block_ids, positions < WIDTH)


@torch.no_grad()
def _select_blocks_triton(scores: Tensor, topk: int, *, num_warps: int = 4) -> Tensor:
    """Exact BF16 Triton block selector matching IEEE bit order and lower-ID ties."""
    if not _HAS_TRITON:
        raise RuntimeError("_select_blocks_triton requires Triton")
    if not isinstance(topk, int) or isinstance(topk, bool) or topk < 1:
        raise ValueError("topk must be a positive integer")
    if (
        not isinstance(num_warps, int)
        or isinstance(num_warps, bool)
        or num_warps not in (1, 2, 4, 8)
    ):
        raise ValueError("num_warps must be 1, 2, 4, or 8")
    if scores.ndim < 1 or not 1 <= scores.shape[-1] <= 65535:
        raise ValueError("scores must have a final dimension between 1 and 65535")
    if scores.dtype != torch.bfloat16 or scores.device.type not in ("cuda", "xpu"):
        raise ValueError("scores must be GPU BF16")

    width = min(topk, scores.shape[-1])
    selected = torch.empty((*scores.shape[:-1], width), device=scores.device, dtype=torch.int32)
    rows = scores.numel() // scores.shape[-1]
    if rows == 0:
        return selected
    _select_blocks_triton_kernel[(rows,)](
        scores,
        selected,
        scores.shape[:-1],
        scores.stride()[:-1],
        scores.stride(-1),
        scores.shape[-1],
        width,
        triton.next_power_of_2(scores.shape[-1]),
        triton.next_power_of_2(width),
        num_warps=num_warps,
    )
    return selected


@torch.no_grad()
def _select_topk_exact(scores: Tensor, topk: int) -> Tensor:
    """Select exact top-K block indices from ``(..., G)`` scores with deterministic tie-breaking.

    Ordering matches IEEE bit order: ``NaN > +inf > finite > +0 > -0 > -inf``.
    Ties prefer smaller block indices. Selected ``-inf`` slots become ``-1``.
    """
    num_blocks = scores.shape[-1]
    if num_blocks <= topk:
        indices = torch.arange(num_blocks, device=scores.device, dtype=torch.int32)
        indices = indices.expand(*scores.shape[:-1], num_blocks).contiguous()
        return indices.masked_fill(scores == float("-inf"), -1)

    if scores.dtype in (torch.float16, torch.bfloat16):
        bits = scores.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        infinity = 0x7C00 if scores.dtype == torch.float16 else 0x7F80
        order_keys = torch.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
        order_keys = torch.where((bits & 0x7FFF) > infinity, 0xFFFF, order_keys)
        shift = max(1, (num_blocks - 1).bit_length())
        col_tie = (num_blocks - 1) - torch.arange(
            num_blocks, device=scores.device, dtype=torch.int64
        )
        packed = (order_keys.to(torch.int64) << shift) | col_tie
        indices = torch.topk(packed, k=topk, dim=-1, largest=True, sorted=True).indices
    else:
        bits = scores.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        order_keys = torch.where(
            (bits & 0x80000000) != 0,
            bits ^ 0xFFFFFFFF,
            bits ^ 0x80000000,
        )
        order_keys = torch.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, order_keys)
        shift = max(1, (num_blocks - 1).bit_length())
        if shift <= 30:
            col_tie = (num_blocks - 1) - torch.arange(
                num_blocks, device=scores.device, dtype=torch.int64
            )
            packed = (order_keys << shift) | col_tie
            indices = torch.topk(packed, k=topk, dim=-1, largest=True, sorted=True).indices
        else:  # pragma: no cover - astronomical block counts
            indices = torch.argsort(order_keys, dim=-1, descending=True, stable=True)[..., :topk]

    selected_scores = scores.gather(-1, indices)
    return indices.to(torch.int32).masked_fill(selected_scores == float("-inf"), -1)


@torch.no_grad()
def select_blocks_portable(scores: Tensor, topk: int) -> Tensor:
    """Portable exact top-K selector matching the CuTe DSL IEEE bit ordering."""
    return _select_topk_exact(scores, topk)


@torch.no_grad()
def select_topk_blocks(
    queries: Tensor,
    current_means: Tensor,
    topk: int,
    *,
    cache_means: Tensor | None = None,
    score_chunk_tokens: int = 32768,
    workspace_bytes: int = _SCORE_WORKSPACE_BYTES,
) -> Tensor:
    """Score ``(B, N, H, D)`` queries against ``[cache_means ; current_means]`` for top-K blocks.

    Uses a 64-column-aligned head-major mean table so cuBLAS GEMMs stay aligned
    on odd block counts, followed by a 3-tier exact selector (standalone CuTe
    DSL radix -> Triton BF16 top-K -> portable PyTorch) with identical total
    ordering (``NaN > +inf > finite > +0 > -0 > -inf``, smaller block IDs win
    ties, selected ``-inf`` becomes ``-1``).

    Args:
        queries: ``(B, N, H, D)`` query tensor.
        current_means: ``(B, G_cur, H, D)`` current-group block means.
        topk: Maximum number of blocks selected per query.
        cache_means: Optional ``(B, G_cache, H, D)`` historical block means.
        score_chunk_tokens: Upper bound on query tokens scored per chunk.
        workspace_bytes: Upper bound on transient score tensor memory.

    Returns:
        ``(B, H, N, min(topk, G_cache + G_cur))`` int32 block indices addressing
        the combined ``[cache ; current]`` block space (``-1`` for ``-inf`` scores).
    """
    batch, num_queries, num_heads, head_dim = queries.shape
    cache_blocks = 0 if cache_means is None else cache_means.shape[1]
    total_blocks = cache_blocks + current_means.shape[1]
    effective_topk = min(int(topk), total_blocks)
    if effective_topk <= 0 or num_queries == 0:
        return torch.empty(
            (batch, num_heads, num_queries, max(0, effective_topk)),
            device=queries.device,
            dtype=torch.int32,
        )
    if total_blocks <= effective_topk:
        return (
            torch.arange(total_blocks, device=queries.device, dtype=torch.int32)
            .view(1, 1, 1, total_blocks)
            .expand(batch, num_heads, num_queries, total_blocks)
            .contiguous()
        )

    # 64-column-aligned head-major mean table: each head's (B, G_pad, D) means
    # form one contiguous GEMM operand without unaligned odd-column rows.
    padded = -(-total_blocks // _SCORE_COLUMN_ALIGNMENT) * _SCORE_COLUMN_ALIGNMENT
    table = queries.new_empty((num_heads, batch, padded, head_dim))
    if cache_blocks > 0:
        assert cache_means is not None
        table[:, :, :cache_blocks] = cache_means.permute(2, 0, 1, 3)
    if current_means.shape[1] > 0:
        table[:, :, cache_blocks:total_blocks] = current_means.permute(2, 0, 1, 3)
    if padded > total_blocks:
        table[:, :, total_blocks:].zero_()
    table_t = table.transpose(-1, -2)  # (H, B, D, G_pad)

    use_cute = (
        cute_selector_available(queries.device)
        and queries.dtype in (torch.float16, torch.bfloat16)
        and 1 <= effective_topk <= 128
    )
    use_triton = (
        not use_cute
        and _HAS_TRITON
        and queries.device.type in ("cuda", "xpu")
        and triton_is_usable(queries.device)
        and queries.dtype == torch.bfloat16
        and 1 <= total_blocks <= 65535
    )

    # Portable PyTorch allocates int64 packed keys alongside scores; CuTe/Triton do not.
    extra_bytes = 0 if (use_cute or use_triton) else 8
    query_bytes = batch * padded * (queries.element_size() + extra_bytes)
    chunk_q = max(1, workspace_bytes // max(1, query_bytes))
    if score_chunk_tokens is not None:
        chunk_q = min(chunk_q, int(score_chunk_tokens))
    head_window = max(1, min(num_heads, workspace_bytes // max(1, query_bytes * chunk_q)))

    selected: Tensor | None = None
    q_bhnd = queries.transpose(1, 2)  # (B, H, N, D)
    for q_start in range(0, num_queries, chunk_q):
        q_end = min(q_start + chunk_q, num_queries)
        for h_start in range(0, num_heads, head_window):
            h_end = min(h_start + head_window, num_heads)
            q_slice = q_bhnd[:, h_start:h_end, q_start:q_end].transpose(0, 1).contiguous()
            scores = queries.new_empty((h_end - h_start, batch, q_end - q_start, padded))
            for local_h in range(h_end - h_start):
                torch.bmm(q_slice[local_h], table_t[h_start + local_h], out=scores[local_h])
            valid_scores = scores[..., :total_blocks]
            if use_cute:
                chosen = select_blocks_cute(valid_scores, effective_topk)
            elif use_triton:
                chosen = _select_blocks_triton(valid_scores, effective_topk)
            else:
                chosen = _select_topk_exact(valid_scores, effective_topk)
            if selected is None and (h_end - h_start, q_end - q_start) == (num_heads, num_queries):
                return (
                    chosen.view(batch, num_heads, num_queries, effective_topk)
                    if batch == 1
                    else chosen.transpose(0, 1).contiguous()
                )
            if selected is None:
                selected = torch.empty(
                    (batch, num_heads, num_queries, effective_topk),
                    device=queries.device,
                    dtype=torch.int32,
                )
            selected[:, h_start:h_end, q_start:q_end].copy_(chosen.transpose(0, 1))

    if selected is None:
        return torch.empty(
            (batch, num_heads, num_queries, effective_topk),
            device=queries.device,
            dtype=torch.int32,
        )
    return selected


# ---------------------------------------------------------------------------
# Forward-only block-sparse Triton kernels (contiguous and paged KV)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["num_routes", "query_tokens", "num_groups"])
    def _route_keys(
        Selected,
        Keys,
        num_routes,
        query_tokens,
        TOPK: tl.constexpr,
        num_groups,
        BLOCK: tl.constexpr,
    ):
        route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        block = tl.load(Selected + route, route < num_routes, other=0)
        key = route // (query_tokens * TOPK) * num_groups + block
        key = tl.where(block >= 0, key, num_routes // (query_tokens * TOPK) * num_groups)
        tl.store(Keys + route, key, route < num_routes)

    @triton.jit(do_not_specialize=["num_routes"])
    def _pack_routes(
        Order,
        GatherRows,
        InverseOrder,
        num_routes,
        TOPK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        packed = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        route = tl.load(Order + packed, packed < num_routes, other=0)
        tl.store(GatherRows + packed, route // TOPK, packed < num_routes)
        if InverseOrder is not None:
            tl.store(InverseOrder + route, packed, packed < num_routes)

    @triton.jit(
        do_not_specialize=[
            "num_routes",
            "num_groups",
            "tokens_per_block",
            "steps",
            "num_blocks",
            "kv_tokens",
        ]
    )
    def _group_boundaries(
        Keys,
        Order,
        CuQ,
        CuK,
        num_routes,
        num_groups,
        tokens_per_block,
        steps,
        BLOCK: tl.constexpr,
        BlockOffsets=None,
        num_blocks=0,
        kv_tokens=0,
    ):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        left = tl.full((BLOCK,), 0, tl.int32)
        right = tl.full((BLOCK,), 0, tl.int32) + num_routes
        for _ in range(steps):
            middle = left + (right - left) // 2
            active = (left < right) & (group <= num_groups)
            route = tl.load(Order + middle, active, other=0)
            key = tl.load(Keys + route, active, other=num_groups)
            advance = active & (key < group)
            left = tl.where(advance, middle + 1, left)
            right = tl.where(active & ~advance, middle, right)
        tl.store(CuQ + group, left, group <= num_groups)
        if BlockOffsets is None:
            kv_start = group * tokens_per_block
        else:
            pool = group // num_blocks
            block = group % num_blocks
            kv_start = pool * kv_tokens + tl.load(
                BlockOffsets + block, group <= num_groups, other=0
            )
        tl.store(CuK + group, kv_start, group <= num_groups)

    @triton.jit(do_not_specialize=["num_groups"])
    def _tile_offsets(CuQ, TileOffsets, num_groups, BLOCK_M: tl.constexpr, BLOCK: tl.constexpr):
        """One-CTA prefix scan producing the compact query-tile schedule without D2H sync."""
        groups = tl.arange(0, BLOCK)
        start = tl.load(CuQ + groups, groups < num_groups, other=0)
        end = tl.load(CuQ + groups + 1, groups < num_groups, other=0)
        counts = tl.cdiv(end - start, BLOCK_M)
        prefix = tl.cumsum(counts)
        tl.store(TileOffsets, 0)
        tl.store(TileOffsets + groups + 1, prefix, groups < num_groups)

    @triton.jit(do_not_specialize=["kv_tokens", "num_groups"])
    def _sparse_block_fwd_kernel(
        Q,
        K,
        V,
        Out,
        Lse,
        GatherRows,
        CuSeqlensQ,
        CuSeqlensK,
        stride_q_row: tl.int64,
        stride_o_row: tl.int64,
        softmax_scale: tl.float32,
        key_strides,
        value_strides,
        HEADS: tl.constexpr,
        kv_tokens,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TileOffsets=None,
        num_groups=0,
        COMPACT: tl.constexpr = False,
        GROUP_MAJOR: tl.constexpr = False,
        OutRows=None,
        PageTable=None,
        PageLengths=None,
        CachedBank=None,
        ScratchBank=None,
        cache_pages=0,
        PAGE_SIZE: tl.constexpr = 0,
    ):
        """FA2 online-softmax forward over one (batch, head, block) route group."""
        if COMPACT:
            tile = tl.program_id(0)
            total_tiles = tl.load(TileOffsets + num_groups)
            if tile >= total_tiles:
                return
            left = tl.full((), 0, tl.int32)
            right = num_groups
            while left < right:
                middle = (left + right) // 2
                end = tl.load(TileOffsets + middle + 1)
                advance = tile >= end
                left = tl.where(advance, middle + 1, left)
                right = tl.where(advance, right, middle)
            group = left
            pid_m = tile - tl.load(TileOffsets + group)
        elif GROUP_MAJOR:
            group = tl.program_id(0)
            pid_m = tl.program_id(1)
        else:
            pid_m = tl.program_id(0)
            group = tl.program_id(1)

        q_start = tl.load(CuSeqlensQ + group).to(tl.int64)
        q_end = tl.load(CuSeqlensQ + group + 1).to(tl.int64)
        num_q = q_end - q_start
        m0 = pid_m * BLOCK_M
        if m0 >= num_q:
            return

        kv_start = tl.load(CuSeqlensK + group).to(tl.int64)
        kv_end = tl.load(CuSeqlensK + group + 1).to(tl.int64)
        kv_len = kv_end - kv_start

        batch = kv_start // (HEADS * kv_tokens)
        head = kv_start // kv_tokens % HEADS
        first_token = kv_start % kv_tokens
        key_base = batch * key_strides[0] + head * key_strides[1] + first_token * key_strides[2]
        value_base = (
            batch * value_strides[0] + head * value_strides[1] + first_token * value_strides[2]
        )
        key_pointer, value_pointer = K, V
        key_token_stride, key_dim_stride = key_strides[2], key_strides[3]
        value_token_stride, value_dim_stride = value_strides[2], value_strides[3]

        if PageTable is not None:
            page = tl.load(PageTable + group).to(tl.int64)
            resident = page < cache_pages
            physical_page = tl.where(resident, page, page - cache_pages)
            key_pointer = tl.where(resident, CachedBank, ScratchBank)
            value_pointer = key_pointer
            key_base = physical_page * (2 * PAGE_SIZE * D)
            value_base = key_base + PAGE_SIZE * D
            key_token_stride, key_dim_stride = D, 1
            value_token_stride, value_dim_stride = D, 1
            kv_len = tl.load(PageLengths + group % (kv_tokens // PAGE_SIZE))

        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m < num_q
        offs_d = tl.arange(0, D)

        rows = tl.load(GatherRows + q_start + offs_m, mask=m_mask, other=0).to(tl.int64)
        q = tl.load(
            Q + rows[:, None] * stride_q_row + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        for start_n in range(0, kv_len, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_len

            k = tl.load(
                key_pointer
                + key_base
                + offs_n[None, :] * key_token_stride
                + offs_d[:, None] * key_dim_stride,
                mask=n_mask[None, :],
                other=0.0,
            )
            s = tl.dot(q, k) * softmax_scale
            s = tl.where(n_mask[None, :], s, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(s, 1))
            safe_max = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.math.exp2((s - safe_max[:, None]) * _LOG2E)
            alpha = tl.math.exp2((m_i - safe_max) * _LOG2E)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(
                value_pointer
                + value_base
                + offs_n[:, None] * value_token_stride
                + offs_d[None, :] * value_dim_stride,
                mask=n_mask[:, None],
                other=0.0,
            )
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        acc = acc / l_safe[:, None]
        lse = tl.where(l_i == 0.0, float("-inf"), m_i + tl.math.log2(l_safe) / _LOG2E)

        out_rows = q_start + offs_m
        if OutRows is not None:
            out_rows = tl.load(OutRows + out_rows, mask=m_mask, other=0).to(tl.int64)
        tl.store(
            Out + out_rows[:, None] * stride_o_row + offs_d[None, :],
            acc.to(Out.dtype.element_ty),
            mask=m_mask[:, None],
        )
        tl.store(Lse + out_rows, lse, mask=m_mask)

    @triton.jit(do_not_specialize=["num_rows"])
    def _merge_output(
        Packed,
        PackedLse,
        Inverse,
        Output,
        GlobalLse,
        num_rows,
        D: tl.constexpr,
        TOPK: tl.constexpr,
        SLOT_BLOCK: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        Selected=None,
        SLOT_ORDER: tl.constexpr = False,
    ):
        """Merge each query's top-K block partials via FP32 union-softmax LSE.

        When ``SLOT_ORDER=True``, partials are stored at their caller slots
        ``row * TOPK + slot`` (written via ``OutRows=order`` in the forward
        kernel), so each query's K partials stream contiguously without
        inverse-map gathers.
        """
        rows = (tl.program_id(0) * BLOCK_Q).to(tl.int64) + tl.arange(0, BLOCK_Q)
        slots = tl.arange(0, SLOT_BLOCK)
        slot_mask = (rows[:, None] < num_rows) & (slots[None, :] < TOPK)
        selected = tl.load(Selected + rows[:, None] * TOPK + slots[None, :], slot_mask, other=-1)
        slot_mask &= selected >= 0
        if SLOT_ORDER:
            packed_rows = rows[:, None] * TOPK + slots[None, :]
        else:
            packed_rows = tl.load(
                Inverse + rows[:, None] * TOPK + slots[None, :], slot_mask, other=0
            ).to(tl.int64)
        lse = tl.load(PackedLse + packed_rows, slot_mask, other=float("-inf"))
        maximum = tl.max(lse, 1)
        safe_max = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.exp(lse - safe_max[:, None])
        denominator = tl.sum(weights, 1)
        empty_row = denominator <= 0.0
        global_lse = tl.where(
            empty_row,
            float("-inf"),
            maximum + tl.log(tl.where(empty_row, 1.0, denominator)),
        )
        safe_lse = tl.where(empty_row, 0.0, global_lse)

        dims = tl.arange(0, D)
        acc = tl.zeros((BLOCK_Q, D), dtype=tl.float32)
        for slot in tl.static_range(TOPK):
            sel = tl.load(Selected + rows * TOPK + slot, rows < num_rows, other=-1)
            valid = (rows < num_rows) & (sel >= 0)
            if SLOT_ORDER:
                packed = rows * TOPK + slot
            else:
                packed = tl.load(Inverse + rows * TOPK + slot, valid, other=0).to(tl.int64)
            route_lse = tl.load(PackedLse + packed, valid, other=float("-inf"))
            weight = tl.where(valid, tl.exp(route_lse - safe_lse), 0.0)
            value = tl.load(
                Packed + packed[:, None] * D + dims[None, :],
                valid[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += weight[:, None] * value

        tl.store(
            Output + rows[:, None] * D + dims[None, :],
            acc.to(Output.dtype.element_ty),
            rows[:, None] < num_rows,
        )
        tl.store(GlobalLse + rows, global_lse, rows < num_rows)


def _triton_block_offsets(num_tokens: int, block_size: int, device: torch.device) -> Tensor:
    offsets = torch.arange(0, num_tokens, block_size, device=device, dtype=torch.int32)
    return torch.cat((offsets, torch.full((1,), num_tokens, device=device, dtype=torch.int32)))


def _kernel_launch_config(
    head_dim: int, *, device: torch.device | None = None
) -> tuple[int, int, int, int]:
    """Arch-tuned ``(BLOCK_M, BLOCK_N, num_warps, num_stages)`` for D in {64, 128}."""
    if not is_nvidia_cuda_device(device):
        return (32, 32, 4, 2) if head_dim == 128 else (64, 64, 4, 2)
    capability = torch.cuda.get_device_capability(device)
    if head_dim == 128:
        if capability == (10, 3):
            return 128, 32, 4, 3
        return 32, 32, 4, 3
    if capability == (9, 0):
        return 128, 64, 4, 3
    return 64, 64, 4, 3


def _build_route_metadata(
    selected: Tensor,
    block_size: int,
    batch: int,
    heads: int,
    queries: int,
    kv_tokens: int,
    offsets: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build stable CSR route metadata and caller slot permutation without D2H sync."""
    topk = selected.shape[-1]
    num_blocks = (kv_tokens // block_size) if offsets is None else (offsets.shape[0] - 1)
    num_routes = selected.numel()
    num_groups = batch * heads * num_blocks
    if num_routes >= 2**31 or num_groups >= 2**31 or batch * heads * kv_tokens >= 2**31:
        raise ValueError("Route or pool row counts must fit int32.")

    keys = torch.empty(num_routes, dtype=torch.int32, device=selected.device)
    _route_keys[(triton.cdiv(num_routes, 256),)](
        selected.contiguous(), keys, num_routes, queries, topk, num_blocks, 256
    )
    order = torch.argsort(keys, stable=True)
    gather = torch.empty_like(keys)
    cu_q = torch.empty(num_groups + 1, dtype=torch.int32, device=selected.device)
    cu_k = torch.empty_like(cu_q)
    # Forward-only merge uses SLOT_ORDER=True via OutRows=order, so Inverse is unnecessary.
    _pack_routes[(triton.cdiv(num_routes, 256),)](order, gather, None, num_routes, topk, 256)
    _group_boundaries[(triton.cdiv(num_groups + 1, 128),)](
        keys,
        order,
        cu_q,
        cu_k,
        num_routes,
        num_groups,
        block_size,
        (num_routes + 1).bit_length(),
        128,
        BlockOffsets=offsets,
        num_blocks=num_blocks,
        kv_tokens=kv_tokens,
    )
    return gather, cu_q, cu_k, order


def _can_use_triton_sparse(q: Tensor, block_size: int) -> bool:
    return (
        _HAS_TRITON
        and q.device.type in ("cuda", "xpu")
        and triton_is_usable(q.device)
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] in (64, 128)
        and block_size >= 16
        and (block_size & (block_size - 1)) == 0
    )


def _run_triton_sparse_core(
    q_bhnd: Tensor,
    k_bhnd: Tensor,
    v_bhnd: Tensor,
    selected: Tensor,
    *,
    block_size: int,
    scale: float,
    offsets: Tensor | None = None,
    page_table: Tensor | None = None,
    block_lengths: Tensor | None = None,
    cached_bank: Tensor | None = None,
    scratch_bank: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run the shared Triton CSR forward (with ``OutRows=order``) + ``SLOT_ORDER`` merge."""
    batch, heads, num_q, head_dim = q_bhnd.shape
    topk = selected.shape[-1]
    rows = batch * heads * num_q
    if page_table is not None:
        assert block_lengths is not None and cached_bank is not None and scratch_bank is not None
        num_blocks = page_table.shape[1]
        kv_tokens = num_blocks * block_size
    else:
        kv_tokens = k_bhnd.shape[2]
        num_blocks = (kv_tokens + block_size - 1) // block_size

    gather, cu_q, cu_k, order = _build_route_metadata(
        selected, block_size, batch, heads, num_q, kv_tokens, offsets
    )
    q_rows = q_bhnd.reshape(rows, head_dim)
    if q_rows.stride(-1) != 1:
        q_rows = q_rows.contiguous()

    packed = torch.empty((rows * topk, head_dim), device=q_bhnd.device, dtype=q_bhnd.dtype)
    packed_lse = torch.empty(rows * topk, device=q_bhnd.device, dtype=torch.float32)

    block_m, block_n, warps, stages = _kernel_launch_config(head_dim, device=q_bhnd.device)
    block_n = min(block_n, block_size)
    groups = batch * heads * num_blocks

    capability = (
        torch.cuda.get_device_capability(q_bhnd.device)
        if is_nvidia_cuda_device(q_bhnd.device)
        else (0, 0)
    )
    compact = (
        num_q >= 1024
        or groups > 65535
        or (head_dim == 64 and capability == (9, 0) and groups <= _TILE_SCAN_GROUPS)
    )
    tile_offsets = None
    group_major = groups > 65535
    if compact:
        tile_offsets = torch.empty_like(cu_q)
        if groups <= _TILE_SCAN_GROUPS:
            _tile_offsets[(1,)](cu_q, tile_offsets, groups, block_m, _TILE_SCAN_GROUPS, num_warps=4)
        else:
            tile_offsets[:1].zero_()
            tile_counts = (cu_q[1:] - cu_q[:-1] + block_m - 1) // block_m
            torch.cumsum(tile_counts, dim=0, dtype=torch.int32, out=tile_offsets[1:])
        grid = (triton.cdiv(rows * topk, block_m) + min(groups, rows * topk),)
    else:
        grid = (
            (groups, triton.cdiv(num_q, block_m))
            if group_major
            else (triton.cdiv(num_q, block_m), groups)
        )

    _sparse_block_fwd_kernel[grid](
        q_rows,
        k_bhnd,
        v_bhnd,
        packed,
        packed_lse,
        gather,
        cu_q,
        cu_k,
        q_rows.stride(0),
        head_dim,
        scale,
        key_strides=k_bhnd.stride(),
        value_strides=v_bhnd.stride(),
        HEADS=heads,
        kv_tokens=kv_tokens,
        D=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        TileOffsets=tile_offsets,
        num_groups=groups,
        COMPACT=compact,
        GROUP_MAJOR=group_major,
        OutRows=order,
        PageTable=page_table,
        PageLengths=block_lengths,
        CachedBank=cached_bank,
        ScratchBank=scratch_bank,
        cache_pages=0 if cached_bank is None else cached_bank.shape[0],
        PAGE_SIZE=block_size if page_table is not None else 0,
        num_warps=warps,
        num_stages=stages,
    )
    del order

    output = torch.empty((batch, heads, num_q, head_dim), device=q_bhnd.device, dtype=q_bhnd.dtype)
    lse = torch.empty((batch, heads, num_q), device=q_bhnd.device, dtype=torch.float32)
    merge_rows = _SM103_MERGE_BLOCK_Q if capability == (10, 3) else _MERGE_BLOCK_Q
    _merge_output[(triton.cdiv(rows, merge_rows),)](
        packed,
        packed_lse,
        None,
        output,
        lse,
        rows,
        head_dim,
        topk,
        triton.next_power_of_2(topk),
        merge_rows,
        Selected=selected.contiguous(),
        SLOT_ORDER=True,
        num_warps=4,
    )
    return output, lse


# ---------------------------------------------------------------------------
# Exact PyTorch fallbacks
# ---------------------------------------------------------------------------


def _block_sparse_attention_pytorch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selected_blocks: Tensor,
    block_size: int,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Exact FP32 reference for contiguous block-sparse attention on ``(B, N, H, D)``."""
    batch, num_q, num_heads, head_dim = q.shape
    num_k = k.shape[1]
    num_blocks = (num_k + block_size - 1) // block_size
    padded_k = num_blocks * block_size

    with torch.autocast(device_type=q.device.type, enabled=False):
        k_pad = k.new_zeros((batch, padded_k, num_heads, head_dim), dtype=torch.float32)
        v_pad = v.new_zeros((batch, padded_k, num_heads, head_dim), dtype=torch.float32)
        k_pad[:, :num_k].copy_(k.float())
        v_pad[:, :num_k].copy_(v.float())
        # (B, H, G, S, D)
        k_blocks = k_pad.permute(0, 2, 1, 3).reshape(
            batch, num_heads, num_blocks, block_size, head_dim
        )
        v_blocks = v_pad.permute(0, 2, 1, 3).reshape(
            batch, num_heads, num_blocks, block_size, head_dim
        )
        valid_token = (
            torch.arange(padded_k, device=q.device).reshape(num_blocks, block_size) < num_k
        )  # (G, S)

        q_f = q.transpose(1, 2).float() * scale  # (B, H, Nq, D)
        out = torch.zeros((batch, num_heads, num_q, head_dim), device=q.device, dtype=torch.float32)
        lse = torch.full(
            (batch, num_heads, num_q), float("-inf"), device=q.device, dtype=torch.float32
        )

        q_chunk = max(1, min(num_q, 64))
        for start in range(0, num_q, q_chunk):
            end = min(start + q_chunk, num_q)
            sel = selected_blocks[:, :, start:end].long()  # (B, H, qc, K)
            valid_slot = sel >= 0
            safe_sel = sel.clamp(min=0)
            b_idx = torch.arange(batch, device=q.device)[:, None, None, None]
            h_idx = torch.arange(num_heads, device=q.device)[None, :, None, None]

            gathered_k = k_blocks[b_idx, h_idx, safe_sel]  # (B, H, qc, K, S, D)
            gathered_v = v_blocks[b_idx, h_idx, safe_sel]  # (B, H, qc, K, S, D)
            gathered_valid = valid_slot[..., None] & valid_token[safe_sel]  # (B, H, qc, K, S)

            qc = end - start
            k_flat = gathered_k.reshape(batch, num_heads, qc, -1, head_dim)
            v_flat = gathered_v.reshape(batch, num_heads, qc, -1, head_dim)
            mask_flat = gathered_valid.reshape(batch, num_heads, qc, -1)

            scores = torch.einsum("bhqd,bhqkd->bhqk", q_f[:, :, start:end], k_flat)
            scores = scores.masked_fill(~mask_flat, float("-inf"))
            row_max = scores.max(dim=-1).values
            safe_max = torch.where(torch.isneginf(row_max), torch.zeros_like(row_max), row_max)
            weights = torch.exp(scores - safe_max.unsqueeze(-1))
            denom = weights.sum(dim=-1)
            empty = denom <= 0.0
            safe_denom = torch.where(empty, torch.ones_like(denom), denom)
            probs = torch.where(
                empty.unsqueeze(-1), torch.zeros_like(weights), weights / safe_denom.unsqueeze(-1)
            )
            out[:, :, start:end] = torch.einsum("bhqk,bhqkd->bhqd", probs, v_flat)
            lse[:, :, start:end] = torch.where(
                empty,
                torch.full_like(row_max, float("-inf")),
                row_max + torch.log(safe_denom),
            )

        return out.transpose(1, 2).to(q.dtype).contiguous(), lse


def _paged_block_sparse_attention_pytorch(
    q: Tensor,
    selected_blocks: Tensor,
    page_table: Tensor,
    block_lengths: Tensor,
    cached_bank: Tensor,
    scratch_bank: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Exact FP32 reference for paged block-sparse attention on ``(Q, H, D)``."""
    num_q, num_heads, head_dim = q.shape
    block_size = cached_bank.shape[2]
    cache_pages = cached_bank.shape[0]
    slots_in_block = torch.arange(block_size, device=q.device)

    with torch.autocast(device_type=q.device.type, enabled=False):
        q_f = q.transpose(0, 1).float() * scale  # (H, Q, D)
        out = torch.zeros((num_heads, num_q, head_dim), device=q.device, dtype=torch.float32)
        lse = torch.full((num_heads, num_q), float("-inf"), device=q.device, dtype=torch.float32)

        def fetch_pages(page_ids: Tensor) -> Tensor:
            if cache_pages == 0:
                return scratch_bank[page_ids].float()
            if scratch_bank.shape[0] == 0:
                return cached_bank[page_ids].float()
            resident = cached_bank[page_ids.clamp(max=cache_pages - 1)].float()
            scratch = scratch_bank[(page_ids - cache_pages).clamp(min=0)].float()
            return torch.where((page_ids < cache_pages)[..., None, None, None], resident, scratch)

        q_chunk = max(1, min(num_q, 64))
        h_idx = torch.arange(num_heads, device=q.device)[:, None, None]
        for start in range(0, num_q, q_chunk):
            end = min(start + q_chunk, num_q)
            sel = selected_blocks[:, start:end].long()  # (H, qc, K)
            valid_slot = sel >= 0
            safe_sel = sel.clamp(min=0)
            page_ids = page_table[h_idx, safe_sel].long().clamp(min=0)  # (H, qc, K)
            pages = fetch_pages(page_ids)  # (H, qc, K, 2, S, D)
            lengths = block_lengths[safe_sel]  # (H, qc, K)
            valid = valid_slot[..., None] & (
                slots_in_block[None, None, None, :] < lengths[..., None]
            )

            qc = end - start
            k_flat = pages[:, :, :, 0].reshape(num_heads, qc, -1, head_dim)
            v_flat = pages[:, :, :, 1].reshape(num_heads, qc, -1, head_dim)
            mask_flat = valid.reshape(num_heads, qc, -1)

            scores = torch.einsum("hqd,hqkd->hqk", q_f[:, start:end], k_flat)
            scores = scores.masked_fill(~mask_flat, float("-inf"))
            row_max = scores.max(dim=-1).values
            safe_max = torch.where(torch.isneginf(row_max), torch.zeros_like(row_max), row_max)
            weights = torch.exp(scores - safe_max.unsqueeze(-1))
            denom = weights.sum(dim=-1)
            empty = denom <= 0.0
            safe_denom = torch.where(empty, torch.ones_like(denom), denom)
            probs = torch.where(
                empty.unsqueeze(-1), torch.zeros_like(weights), weights / safe_denom.unsqueeze(-1)
            )
            out[:, start:end] = torch.einsum("hqk,hqkd->hqd", probs, v_flat)
            lse[:, start:end] = torch.where(
                empty,
                torch.full_like(row_max, float("-inf")),
                row_max + torch.log(safe_denom),
            )

        return out.transpose(0, 1).to(q.dtype).contiguous(), lse.transpose(0, 1).contiguous()


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------


def _sparse_heads_per_call(
    batch: int,
    num_queries: int,
    num_heads: int,
    topk: int,
    head_dim: int,
    packed_dtype: torch.dtype,
) -> int:
    """Bound the transient ``packed`` partial buffer to ``<= _MAX_PACKED_WORKSPACE_BYTES``."""
    bytes_per_head = batch * num_queries * topk * head_dim * packed_dtype.itemsize
    budget_heads = _MAX_PACKED_WORKSPACE_BYTES // max(1, bytes_per_head)
    max_heads = _MAX_HEADS_PER_SPARSE_CALL if num_queries >= 512 else num_heads
    return max(1, min(num_heads, max_heads, budget_heads))


@torch.no_grad()
def block_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selected_blocks: Tensor,
    block_size: int,
    *,
    scale: float | None = None,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Block-sparse attention over contiguous ``(B, Nkv, H, D)`` K/V tensors.

    Args:
        q: ``(B, Nq, H, D)`` query tensor.
        k, v: ``(B, Nkv, H, D)`` key and value tensors.
        selected_blocks: ``(B, H, Nq, K)`` int32 block IDs (``-1`` for masked slots).
        block_size: Tokens per block (the final block may be partial).
        scale: Optional softmax scale (defaults to ``D ** -0.5``).
        return_lse: When True, also return FP32 natural-log LSE ``(B, H, Nq)``.
    """
    batch, num_q, num_heads, head_dim = q.shape
    scale_value = head_dim**-0.5 if scale is None else float(scale)

    if num_q == 0 or selected_blocks.shape[-1] == 0 or k.shape[1] == 0:
        out = torch.zeros_like(q)
        lse = torch.full(
            (batch, num_heads, num_q), float("-inf"), device=q.device, dtype=torch.float32
        )
        return (out, lse) if return_lse else out

    if _can_use_triton_sparse(q, block_size) and k.dtype == q.dtype and v.dtype == q.dtype:
        offsets = (
            None
            if k.shape[1] % block_size == 0
            else _triton_block_offsets(k.shape[1], block_size, q.device)
        )
        sel = selected_blocks.to(torch.int32).contiguous()
        # Bound transient packed workspace <= _MAX_PACKED_WORKSPACE_BYTES (2 GiB).
        group_heads = _sparse_heads_per_call(
            batch, num_q, num_heads, sel.shape[-1], head_dim, q.dtype
        )
        if num_heads <= group_heads:
            out_bhnd, lse = _run_triton_sparse_core(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                sel,
                block_size=block_size,
                scale=scale_value,
                offsets=offsets,
            )
            out = out_bhnd.transpose(1, 2).contiguous()
            return (out, lse) if return_lse else out

        out = torch.empty((batch, num_q, num_heads, head_dim), device=q.device, dtype=q.dtype)
        lse = (
            torch.empty((batch, num_heads, num_q), device=q.device, dtype=torch.float32)
            if return_lse
            else None
        )
        for h_start in range(0, num_heads, group_heads):
            h_end = min(h_start + group_heads, num_heads)
            part_out, part_lse = _run_triton_sparse_core(
                q[:, :, h_start:h_end].transpose(1, 2),
                k[:, :, h_start:h_end].transpose(1, 2),
                v[:, :, h_start:h_end].transpose(1, 2),
                sel[:, h_start:h_end],
                block_size=block_size,
                scale=scale_value,
                offsets=offsets,
            )
            out[:, :, h_start:h_end].copy_(part_out.transpose(1, 2))
            if lse is not None:
                lse[:, h_start:h_end].copy_(part_lse)
            del part_out, part_lse
        return (out, lse) if return_lse else out  # type: ignore[return-value]

    out, lse = _block_sparse_attention_pytorch(q, k, v, selected_blocks, block_size, scale_value)
    return (out, lse) if return_lse else out


@torch.no_grad()
def paged_block_sparse_attention(
    q: Tensor,
    selected_blocks: Tensor,
    page_table: Tensor,
    block_lengths: Tensor,
    cached_bank: Tensor,
    scratch_bank: Tensor,
    *,
    scale: float | None = None,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Block-sparse attention over resident and scratch ``(pages, 2, S, D)`` page banks.

    Args:
        q: ``(Q, H, D)`` query tensor.
        selected_blocks: ``(H, Q, K)`` int32 logical block IDs (``-1`` masked).
        page_table: ``(H, G)`` int32 physical page IDs; IDs ``< cached_bank.shape[0]``
            address ``cached_bank``, larger IDs address ``scratch_bank``.
        block_lengths: ``(G,)`` int32 valid token count per logical block.
        cached_bank: ``(P_cache, 2, S, D)`` resident K/V pages.
        scratch_bank: ``(P_scratch, 2, S, D)`` temporary miss/current K/V pages.
        scale: Optional softmax scale (defaults to ``D ** -0.5``).
        return_lse: When True, also return FP32 natural-log LSE ``(Q, H)``.
    """
    num_q, num_heads, head_dim = q.shape
    block_size = cached_bank.shape[2]
    scale_value = head_dim**-0.5 if scale is None else float(scale)

    if num_q == 0 or selected_blocks.shape[-1] == 0 or page_table.shape[1] == 0:
        out = torch.zeros_like(q)
        lse = torch.full((num_q, num_heads), float("-inf"), device=q.device, dtype=torch.float32)
        return (out, lse) if return_lse else out

    if (
        _can_use_triton_sparse(q, block_size)
        and cached_bank.dtype == q.dtype
        and scratch_bank.dtype == q.dtype
    ):
        sel = selected_blocks.to(torch.int32).contiguous()
        pt = page_table.to(torch.int32).contiguous()
        lengths = block_lengths.to(torch.int32).contiguous()
        cached_c = cached_bank.contiguous()
        scratch_c = scratch_bank.contiguous()
        group_heads = _sparse_heads_per_call(1, num_q, num_heads, sel.shape[-1], head_dim, q.dtype)
        if num_heads <= group_heads:
            out_bhnd, lse_bhq = _run_triton_sparse_core(
                q.transpose(0, 1).unsqueeze(0),
                cached_c,
                scratch_c,
                sel.unsqueeze(0),
                block_size=block_size,
                scale=scale_value,
                offsets=None,
                page_table=pt,
                block_lengths=lengths,
                cached_bank=cached_c,
                scratch_bank=scratch_c,
            )
            out = out_bhnd[0].transpose(0, 1).contiguous()
            lse = lse_bhq[0].transpose(0, 1).contiguous()
            return (out, lse) if return_lse else out

        out = torch.empty((num_q, num_heads, head_dim), device=q.device, dtype=q.dtype)
        lse = (
            torch.empty((num_q, num_heads), device=q.device, dtype=torch.float32)
            if return_lse
            else None
        )
        for h_start in range(0, num_heads, group_heads):
            h_end = min(h_start + group_heads, num_heads)
            part_out, part_lse = _run_triton_sparse_core(
                q[:, h_start:h_end].transpose(0, 1).unsqueeze(0),
                cached_c,
                scratch_c,
                sel[h_start:h_end].unsqueeze(0),
                block_size=block_size,
                scale=scale_value,
                offsets=None,
                page_table=pt[h_start:h_end].contiguous(),
                block_lengths=lengths,
                cached_bank=cached_c,
                scratch_bank=scratch_c,
            )
            out[:, h_start:h_end].copy_(part_out[0].transpose(0, 1))
            if lse is not None:
                lse[:, h_start:h_end].copy_(part_lse[0].transpose(0, 1))
            del part_out, part_lse
        return (out, lse) if return_lse else out  # type: ignore[return-value]

    out, lse = _paged_block_sparse_attention_pytorch(
        q,
        selected_blocks,
        page_table,
        block_lengths,
        cached_bank,
        scratch_bank,
        scale_value,
    )
    return (out, lse) if return_lse else out
