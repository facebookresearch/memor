# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Memory-bounded deployment execution backend (``backend="exact_optimized"``).

Houses the production scheduling and KV-cache machinery cleanly separated from
``memor/models/`` and ``memor/memory.py``:
- :func:`run_bidirectional_chunked`: layerwise reusable K/V staging, chunked
  Q/MLP execution, and optional pinned host residual offload.
- :class:`EmbeddingBank`: append-only bank of raw, un-clobbered final AAT
  embeddings stored in ``config.embedding_dtype`` (default ``bfloat16``), paired
  with lazy FP32 per-token LayerNorm statistics (``mean``, ``inv_std``) so
  projected KV pages standardize on the fly without modifying raw tokens.
- :class:`KVProjector` & :class:`ProjectedKVCache`: bounded per-page projected
  KV pools with LRU / EWMA / reader-EWMA replacement and exact on-miss
  reprojection from :class:`EmbeddingBank`.
- :class:`ExactOptimizedMemoryBackend`: pure AAT memory-token backend retaining
  consolidated raw AAT embeddings (GPU or pinned CPU) and lazily promoting the
  8-site causal AAT :class:`ProjectedKVCache` on the first ``extend()`` call.
  VCT KV projection is owned independently by downstream decoders.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from memor._device import (
    device_empty_cache,
    device_free_memory_bytes,
    is_accelerator_device,
    is_unified_memory_device,
    oom_error_types,
    pin_memory_supported,
)
from memor.config import (
    CachePolicy,
    InferenceConfig,
    ResolvedBackend,
    RoutingMode,
)
from memor.engine.quantization import (
    W8A16PackedKVExporter,
    has_w8a16_weights,
    quantize_model_weights,
)
from memor.kernels.attention import (
    combine_attention_outputs,
    dense_attention,
    dense_attention_with_lse,
)
from memor.kernels.kv_projection import ExporterSpec, PatchRoPESpec, project_kv_pages
from memor.kernels.sparse_attention import (
    block_sparse_attention,
    compute_block_means,
    paged_block_sparse_attention,
    select_topk_blocks,
)
from memor.models.consolidator import SparseAAT, should_use_sparse

if TYPE_CHECKING:
    from memor.models.memor import Memor

_DENSE_KV_BATCH_BYTES = 256 << 20
_REPRESENTATIVE_WORKSPACE_BYTES = 32 << 20
_DEFAULT_CPU_AAT_CACHE_BYTES = 4 << 30
_DEFAULT_PAGED_VCT_CACHE_BYTES = 2 << 30
_AAT_CUDA_SAFETY_FLOOR_BYTES = 6 << 30
_AAT_CUDA_SAFETY_FLOOR_FRACTION = 0.20
_MAX_PINNED_PENDING_BYTES = 2 << 30


def _validate_cache_budget_bytes(budget_bytes: int) -> int:
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 0:
        raise ValueError(f"budget_bytes must be a nonnegative int, got {budget_bytes!r}.")
    return int(budget_bytes)


# ---------------------------------------------------------------------------
# Chunked bidirectional consolidation with optional pinned host residual offload
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_bidirectional_chunked(
    consolidator: SparseAAT,
    tokens: Tensor,
    *,
    tokens_per_view: int,
    patch_grid_hw: tuple[int, int],
    compute_dtype: torch.dtype,
    routing: RoutingMode = "auto",
    projection_chunk_views: int = 16,
    query_chunk_tokens: int = 8192,
    host_residual_above_tokens: int | None = None,
) -> Tensor:
    """Run memory-bounded bidirectional consolidation on ``(B, V * T, C)`` tokens.

    Stages one reusable K/V bank pair per odd global layer, chunks Q/MLP updates
    over views and query tokens, and optionally keeps the FP32 residual stream
    in pinned host memory when ``num_tokens > host_residual_above_tokens``.
    """
    if tokens.ndim != 3 or tokens.shape[-1] != consolidator.embed_dim:
        raise ValueError(
            f"Expected tokens of shape (B, N, {consolidator.embed_dim}), got {tuple(tokens.shape)}."
        )
    batch, num_tokens, dim = tokens.shape
    if num_tokens % tokens_per_view != 0:
        raise ValueError(
            f"num_tokens ({num_tokens}) must be divisible by tokens_per_view ({tokens_per_view})."
        )
    num_views = num_tokens // tokens_per_view
    device = consolidator.rope_periods.device

    use_host_residual = (
        is_accelerator_device(device)
        and not is_unified_memory_device(device)
        and host_residual_above_tokens is not None
        and num_tokens > host_residual_above_tokens
    )
    if use_host_residual:
        residual = torch.empty(
            (batch, num_tokens, dim),
            dtype=torch.float32,
            pin_memory=pin_memory_supported(device),
        )
        copy_chunk = 16_384
        for start in range(0, num_tokens, copy_chunk):
            stop = min(start + copy_chunk, num_tokens)
            part = tokens[:, start:stop]
            if part.device.type != "cpu":
                part = part.to(device="cpu", non_blocking=False)
            residual[:, start:stop].copy_(part)
    else:
        residual = tokens.to(device=device, dtype=torch.float32, copy=True).contiguous()

    proj_chunk_tokens = min(num_views, projection_chunk_views) * tokens_per_view
    policy = consolidator.sparse_policy.for_sequence_views(num_views)
    use_sparse = should_use_sparse(
        routing,
        policy,
        cache_tokens=0,
        new_tokens=num_tokens,
        tokens_per_view=tokens_per_view,
        device=device,
    )

    keys = torch.empty(
        (batch, num_tokens, consolidator.num_heads, consolidator.head_dim),
        device=device,
        dtype=compute_dtype,
    )
    values = torch.empty_like(keys)

    def read_residual_chunk(start: int, stop: int) -> Tensor:
        chunk = residual[:, start:stop]
        return chunk.to(device, non_blocking=True) if use_host_residual else chunk

    with torch.autocast(device_type=device.type, enabled=False):
        for layer_idx, block in enumerate(consolidator.blocks):
            is_local = layer_idx % 2 == 0
            means: Tensor | None = None
            if not is_local:
                for start in range(0, num_tokens, proj_chunk_tokens):
                    stop = min(start + proj_chunk_tokens, num_tokens)
                    _, k_chunk, v_chunk = consolidator.project_qkv(
                        read_residual_chunk(start, stop),
                        block,
                        banks="kv",
                        tokens_per_view=tokens_per_view,
                        patch_grid_hw=patch_grid_hw,
                        compute_dtype=compute_dtype,
                    )
                    assert k_chunk is not None and v_chunk is not None
                    keys[:, start:stop].copy_(k_chunk)
                    values[:, start:stop].copy_(v_chunk)
                if use_sparse:
                    means = compute_block_means(keys, policy.block_size)

            for start in range(0, num_tokens, proj_chunk_tokens):
                stop = min(start + proj_chunk_tokens, num_tokens)
                rows = read_residual_chunk(start, stop)
                if is_local:
                    q_chunk, k_chunk, v_chunk = consolidator.project_qkv(
                        rows,
                        block,
                        banks="qkv",
                        tokens_per_view=tokens_per_view,
                        patch_grid_hw=patch_grid_hw,
                        compute_dtype=compute_dtype,
                    )
                    assert q_chunk is not None and k_chunk is not None and v_chunk is not None
                    chunk_views = (stop - start) // tokens_per_view
                    local_shape = (
                        batch * chunk_views,
                        tokens_per_view,
                        consolidator.num_heads,
                        consolidator.head_dim,
                    )
                    attended = dense_attention(
                        q_chunk.reshape(local_shape),
                        k_chunk.reshape(local_shape),
                        v_chunk.reshape(local_shape),
                        scale=block.attn.scale,
                    ).reshape(q_chunk.shape)
                    del q_chunk, k_chunk, v_chunk
                    for q_off in range(0, stop - start, query_chunk_tokens):
                        q_end = min(q_off + query_chunk_tokens, stop - start)
                        rows[:, q_off:q_end].copy_(
                            consolidator.finish_block(
                                rows[:, q_off:q_end],
                                attended[:, q_off:q_end],
                                block,
                                compute_dtype=compute_dtype,
                            )
                        )
                    del attended
                else:
                    q_chunk, _, _ = consolidator.project_qkv(
                        rows,
                        block,
                        banks="q",
                        tokens_per_view=tokens_per_view,
                        patch_grid_hw=patch_grid_hw,
                        compute_dtype=compute_dtype,
                    )
                    assert q_chunk is not None
                    for q_off in range(0, stop - start, query_chunk_tokens):
                        q_end = min(q_off + query_chunk_tokens, stop - start)
                        sub_q = q_chunk[:, q_off:q_end]
                        if means is None:
                            attended = dense_attention(sub_q, keys, values, scale=block.attn.scale)
                        else:
                            selected = select_topk_blocks(
                                sub_q,
                                means,
                                policy.topk,
                                score_chunk_tokens=policy.score_chunk_tokens,
                            )
                            attended = block_sparse_attention(
                                sub_q,
                                keys,
                                values,
                                selected,
                                policy.block_size,
                                scale=block.attn.scale,
                            )
                            del selected
                        rows[:, q_off:q_end].copy_(
                            consolidator.finish_block(
                                rows[:, q_off:q_end],
                                attended,
                                block,
                                compute_dtype=compute_dtype,
                            )
                        )
                        del attended
                    del q_chunk

                if use_host_residual:
                    residual[:, start:stop].copy_(rows)
                del rows
            del means

    return residual


# ---------------------------------------------------------------------------
# Standardized embedding bank and bounded projected-KV cache
# ---------------------------------------------------------------------------


def copy_raw_embeddings_to_cpu(embeddings: Tensor, dtype: torch.dtype) -> Tensor:
    """Copy raw ``(N, C)`` AAT embeddings synchronously to CPU in ``dtype`` without D2H races."""
    if embeddings.device.type == "cpu" and embeddings.dtype == dtype:
        return embeddings.detach().clone()
    total = int(embeddings.shape[0])
    dim = int(embeddings.shape[1])
    with torch.inference_mode(False):
        out = torch.empty((total, dim), device="cpu", dtype=dtype)
        chunk_rows = 16_384
        for first in range(0, total, chunk_rows):
            last = min(first + chunk_rows, total)
            part = embeddings[first:last]
            if part.device.type != "cpu" and part.dtype != dtype:
                part = part.to(dtype=dtype)
            out[first:last].copy_(part, non_blocking=False)
    return out


def slice_raw_embedding_chunks(
    chunks: Sequence[Tensor],
    start_token: int,
    end_token: int,
) -> Tensor:
    """Slice ``[start_token:end_token]`` across a list of contiguous ``(N_i, C)`` chunks."""
    if start_token < 0 or end_token < start_token:
        raise ValueError(f"Invalid token slice [{start_token}:{end_token}].")
    if start_token == end_token:
        if not chunks:
            raise RuntimeError("No raw embeddings retained in backend.")
        return chunks[0][:0]
    parts: list[Tensor] = []
    cursor = 0
    for chunk in chunks:
        c_end = cursor + int(chunk.shape[0])
        if c_end > start_token and cursor < end_token:
            local_s = max(0, start_token - cursor)
            local_e = min(int(chunk.shape[0]), end_token - cursor)
            parts.append(chunk[local_s:local_e])
        cursor = c_end
        if cursor >= end_token:
            break
    if not parts or sum(int(p.shape[0]) for p in parts) != (end_token - start_token):
        raise IndexError(
            f"Raw embedding slice [{start_token}:{end_token}] out of range for {cursor} tokens."
        )
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


class EmbeddingBank:
    """Append-only bank of raw final AAT embeddings ``(num_tokens, C)`` + lazy LayerNorm stats."""

    def __init__(
        self,
        *,
        initial_capacity: int,
        embedding_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        norm_eps: float = 1e-5,
    ) -> None:
        capacity = max(1, int(initial_capacity))
        with torch.inference_mode(False):
            self.storage = torch.empty((capacity, embedding_dim), device=device, dtype=dtype)
            self._token_mean = torch.empty((capacity,), device=device, dtype=torch.float32)
            self._token_inv_std = torch.empty((capacity,), device=device, dtype=torch.float32)
        self.num_tokens = 0
        self._stats_tokens = 0
        self.norm_eps = float(norm_eps)

    @property
    def embeddings(self) -> Tensor:
        return self.standardized_view()

    @property
    def capacity(self) -> int:
        return self.storage.shape[0]

    @property
    def embedding_dim(self) -> int:
        return self.storage.shape[1]

    @property
    def device(self) -> torch.device:
        return self.storage.device

    @property
    def dtype(self) -> torch.dtype:
        return self.storage.dtype

    _MAX_GROWTH_STEP_TOKENS = 65_536
    _CUDA_GROWTH_HEADROOM_BYTES = 512 << 20

    def _ensure_capacity(self, required_tokens: int) -> None:
        if required_tokens <= self.capacity:
            return
        # Geometric 2x up to 65,536-token step (~512 MiB BF16 at C=4096), then bounded
        # linear growth to prevent large unused slack on 40 GB GPUs during streaming.
        grown = self.capacity + min(self.capacity, self._MAX_GROWTH_STEP_TOKENS)
        new_capacity = max(required_tokens, grown)
        new_bytes = new_capacity * self.embedding_dim * self.storage.element_size()

        target_device = self.device
        with torch.inference_mode(False):
            need_host_spill = False
            if (
                is_accelerator_device(target_device)
                and not is_unified_memory_device(target_device)
                and self.num_tokens > 0
            ):
                device_empty_cache(target_device)
                mem_info = device_free_memory_bytes(target_device)
                if mem_info is not None:
                    free_bytes, _ = mem_info
                    need_host_spill = free_bytes < (new_bytes + self._CUDA_GROWTH_HEADROOM_BYTES)

            if need_host_spill:
                host_copy = self.storage[: self.num_tokens].detach().to(device="cpu")
                # Release old GPU storage before allocating the expanded buffer.
                self.storage = torch.empty((0, self.embedding_dim), device="cpu", dtype=self.dtype)
                device_empty_cache(target_device)
                new_storage = torch.empty(
                    (new_capacity, self.embedding_dim), device=target_device, dtype=self.dtype
                )
                new_storage[: self.num_tokens].copy_(host_copy)
                del host_copy
            else:
                new_storage = torch.empty(
                    (new_capacity, self.embedding_dim), device=target_device, dtype=self.dtype
                )
                if self.num_tokens > 0:
                    new_storage[: self.num_tokens].copy_(self.storage[: self.num_tokens])
            new_mean = torch.empty((new_capacity,), device=target_device, dtype=torch.float32)
            new_inv_std = torch.empty((new_capacity,), device=target_device, dtype=torch.float32)
            if self._stats_tokens > 0:
                new_mean[: self._stats_tokens].copy_(self._token_mean[: self._stats_tokens])
                new_inv_std[: self._stats_tokens].copy_(self._token_inv_std[: self._stats_tokens])
        self.storage = new_storage
        self._token_mean = new_mean
        self._token_inv_std = new_inv_std

    def to(self, device: torch.device) -> EmbeddingBank:
        """Move the backing embedding storage and stats to ``device`` in place."""
        if self.storage.device != device:
            with torch.inference_mode(False):
                self.storage = self.storage.to(device=device, copy=True)
                self._token_mean = self._token_mean.to(device=device, copy=True)
                self._token_inv_std = self._token_inv_std.to(device=device, copy=True)
        return self

    @torch.no_grad()
    def append(self, features: Tensor) -> None:
        """Append raw (unnormalized) final AAT features ``(N, C)`` without eager LayerNorm."""
        if features.ndim != 2 or features.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected features of shape (N, {self.embedding_dim}), "
                f"got {tuple(features.shape)}."
            )
        num_new = features.shape[0]
        if num_new == 0:
            return
        self._ensure_capacity(self.num_tokens + num_new)
        dst_base = self.num_tokens
        if features.device == self.device:
            self.storage[dst_base : dst_base + num_new].copy_(features)
        else:
            chunk_rows = 16_384
            # Never use non_blocking=True on GPU->CPU transfers before a host read/copy.
            non_blocking = self.device.type != "cpu"
            for first in range(0, num_new, chunk_rows):
                last = min(first + chunk_rows, num_new)
                part = features[first:last]
                if part.dtype != self.dtype and part.device.type != "cpu":
                    # Cast on GPU before D2H to halve PCIe traffic for reduced-precision banks.
                    part = part.to(dtype=self.dtype)
                elif part.device != self.device and non_blocking:
                    part = part.to(self.device, non_blocking=True)
                self.storage[dst_base + first : dst_base + last].copy_(
                    part, non_blocking=non_blocking
                )
        self.num_tokens += num_new

    def raw_view(self) -> Tensor:
        """Return the raw, un-clobbered ``(num_tokens, C)`` AAT embeddings."""
        return self.storage[: self.num_tokens]

    @torch.no_grad()
    def norm_stats(self) -> tuple[Tensor, Tensor]:
        """Lazily compute and return FP32 ``(token_mean, token_inv_std)`` for stored tokens."""
        if self._stats_tokens < self.num_tokens:
            chunk_rows = 16_384
            with torch.autocast(device_type=self.device.type, enabled=False):
                for first in range(self._stats_tokens, self.num_tokens, chunk_rows):
                    last = min(first + chunk_rows, self.num_tokens)
                    part = self.storage[first:last].float()
                    mean = part.mean(dim=-1)
                    var = (part - mean[:, None]).square().mean(dim=-1)
                    inv_std = torch.rsqrt(var + self.norm_eps)
                    self._token_mean[first:last].copy_(mean)
                    self._token_inv_std[first:last].copy_(inv_std)
            self._stats_tokens = self.num_tokens
        return self._token_mean[: self.num_tokens], self._token_inv_std[: self.num_tokens]

    @torch.no_grad()
    def standardized_view(self) -> Tensor:
        """Return an FP32-standardized copy of ``raw_view()`` without clobbering raw storage."""
        if self.num_tokens == 0:
            return self.storage[:0]
        mean, inv_std = self.norm_stats()
        out = torch.empty(
            (self.num_tokens, self.embedding_dim),
            device=self.device,
            dtype=self.dtype,
        )
        chunk_rows = 16_384
        with torch.autocast(device_type=self.device.type, enabled=False):
            for first in range(0, self.num_tokens, chunk_rows):
                last = min(first + chunk_rows, self.num_tokens)
                part = self.storage[first:last].float()
                standardized = (part - mean[first:last, None]) * inv_std[first:last, None]
                out[first:last].copy_(standardized)
        return out


class KVProjector:
    """Projects requested ``(site, head, block)`` pages from an :class:`EmbeddingBank`."""

    def __init__(
        self,
        sites: Sequence[ExporterSpec],
        *,
        norm_eps: float,
        compute_dtype: torch.dtype,
    ) -> None:
        if not sites:
            raise ValueError("KVProjector requires at least one ExporterSpec.")
        self.sites = tuple(sites)
        self.norm_eps = float(norm_eps)
        self.compute_dtype = compute_dtype
        self.num_sites = len(sites)
        self.num_heads, self.head_dim, self.embedding_dim = sites[0].key_weight.shape
        self.device = sites[0].key_weight.device

    @torch.no_grad()
    def project(
        self,
        embeddings: Tensor,
        site: int,
        heads: Tensor,
        blocks: Tensor,
        *,
        block_size: int,
        keys_only: bool = False,
        out: Tensor | None = None,
        token_mean: Tensor | None = None,
        token_inv_std: Tensor | None = None,
    ) -> Tensor:
        return project_kv_pages(
            embeddings,
            heads,
            blocks,
            self.sites[site],
            block_size=block_size,
            keys_only=keys_only,
            out=out,
            compute_dtype=self.compute_dtype,
            token_mean=token_mean,
            token_inv_std=token_inv_std,
        )


@dataclass
class _ResolvedPages:
    site: int
    cached_bank: Tensor
    scratch_bank: Tensor
    attention_scratch_bank: Tensor
    logical_pages: Tensor
    selected_pages: Tensor
    requested_keys: Tensor
    miss_keys: Tensor
    committed: bool = False


class ProjectedKVCache:
    """Budgeted pool of projected ``(site, head, block)`` KV pages backed by an EmbeddingBank."""

    def __init__(
        self,
        bank: EmbeddingBank,
        projector: KVProjector,
        *,
        block_size: int,
        budget_bytes: int,
        policy: CachePolicy = "reader_ewma",
        half_life_steps: float = 8.0,
        compute_representatives: bool = True,
    ) -> None:
        self.bank = bank
        self.projector = projector
        self.block_size = int(block_size)
        self.budget_bytes = int(budget_bytes)
        self.policy = policy
        self.decay = 0.5 ** (1.0 / half_life_steps)
        self.compute_representatives = bool(compute_representatives)

        self.num_sites = projector.num_sites
        self.num_heads = projector.num_heads
        self.head_dim = projector.head_dim
        self.device = projector.device
        self.dtype = projector.compute_dtype
        self.item_bytes = (
            2 * self.block_size * self.head_dim * torch.empty((), dtype=self.dtype).element_size()
        )

        self.num_tokens = 0
        self.num_blocks = 0
        self.step = 0
        self._clock = 0
        self._active = False
        self._pending: _ResolvedPages | None = None

        self.max_blocks = max(1, (bank.capacity + self.block_size - 1) // self.block_size)
        total_items = self.num_sites * self.num_heads * self.max_blocks
        self.capacity = min(self.budget_bytes // self.item_bytes, total_items)

        with torch.inference_mode(False):
            self.cached_bank = torch.empty(
                (self.capacity, 2, self.block_size, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            self._means: Tensor | None = (
                torch.empty(
                    (self.num_sites, self.num_heads, self.max_blocks, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                if self.compute_representatives
                else None
            )
            self.key_to_slot = torch.full((total_items,), -1, device=self.device, dtype=torch.int64)
            self.slot_to_key = torch.full(
                (self.capacity,), -1, device=self.device, dtype=torch.int64
            )
            self.resident_keys = torch.empty(0, device=self.device, dtype=torch.int64)
            self._scores = torch.zeros(total_items, device=self.device, dtype=torch.float32)
            self._step_requested = torch.zeros(total_items, device=self.device, dtype=torch.int32)
            self._keep = torch.zeros(total_items, device=self.device, dtype=torch.bool)

    def _allocate_and_copy_bank(
        self,
        new_capacity: int,
        old_slots: Tensor | None,
    ) -> Tensor:
        """Allocate a ``(new_capacity, 2, S, D)`` page bank, spilling through host if VRAM is tight.

        Prevents ``2x budget_bytes`` transient OOM spikes when growing or resizing a
        large resident CUDA cache bank while ``self.cached_bank`` is still allocated.
        """
        n_copy = 0 if old_slots is None else int(old_slots.numel())
        copy_pages = max(1, (64 << 20) // self.item_bytes)
        new_bytes = new_capacity * self.item_bytes

        # Fast path when nothing needs copying: drop the old bank BEFORE allocating the new one.
        if n_copy == 0:
            self.cached_bank = torch.empty(
                (0, 2, self.block_size, self.head_dim), device=self.device, dtype=self.dtype
            )
            if is_accelerator_device(self.device):
                device_empty_cache(self.device)
            return torch.empty(
                (new_capacity, 2, self.block_size, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )

        need_host_spill = False
        if (
            is_accelerator_device(self.device)
            and not is_unified_memory_device(self.device)
            and self.capacity > 0
        ):
            device_empty_cache(self.device)
            mem_info = device_free_memory_bytes(self.device)
            if mem_info is not None:
                free_bytes, _ = mem_info
                # Require comfortable unfragmented headroom above new_bytes so tight growths spill
                # straight to CPU cleanly without triggering caching allocator retry warnings.
                need_host_spill = free_bytes < (new_bytes + (1 << 30))

        if not need_host_spill:
            try:
                new_bank = torch.empty(
                    (new_capacity, 2, self.block_size, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
            except oom_error_types():
                if not is_accelerator_device(self.device) or is_unified_memory_device(self.device):
                    raise
                need_host_spill = True
            else:
                assert old_slots is not None
                for first in range(0, n_copy, copy_pages):
                    end = min(first + copy_pages, n_copy)
                    new_bank[first:end].copy_(self.cached_bank[old_slots[first:end]])
                return new_bank

        # Spill resident pages to CPU, release old GPU bank, allocate new GPU bank, and restore.
        assert old_slots is not None
        staged = torch.empty(
            (n_copy, 2, self.block_size, self.head_dim), device="cpu", dtype=self.dtype
        )
        for first in range(0, n_copy, copy_pages):
            end = min(first + copy_pages, n_copy)
            staged[first:end].copy_(
                self.cached_bank[old_slots[first:end]].to("cpu", non_blocking=False)
            )
        self.cached_bank = torch.empty(
            (0, 2, self.block_size, self.head_dim), device=self.device, dtype=self.dtype
        )
        device_empty_cache(self.device)
        new_bank = torch.empty(
            (new_capacity, 2, self.block_size, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        for first in range(0, n_copy, copy_pages):
            end = min(first + copy_pages, n_copy)
            new_bank[first:end].copy_(staged[first:end].to(self.device, non_blocking=False))
        del staged
        return new_bank

    def _grow_for_blocks(self, required_blocks: int) -> None:
        """Expand block metadata (and optionally pool capacity) while keeping resident pages."""
        if required_blocks <= self.max_blocks:
            return
        old_max = self.max_blocks
        new_max = max(required_blocks, old_max * 2)
        new_total = self.num_sites * self.num_heads * new_max
        new_capacity = min(self.budget_bytes // self.item_bytes, new_total)

        def remap_keys(keys: Tensor) -> Tensor:
            site = keys // (self.num_heads * old_max)
            head = (keys // old_max) % self.num_heads
            block = keys % old_max
            return (site * self.num_heads + head) * new_max + block

        with torch.inference_mode(False):
            if new_capacity > self.capacity:
                old_capacity = self.capacity
                old_slots = (
                    torch.arange(old_capacity, device=self.device, dtype=torch.int64)
                    if old_capacity > 0 and self.resident_keys.numel() > 0
                    else None
                )
                self.cached_bank = self._allocate_and_copy_bank(new_capacity, old_slots)
                new_slot_to_key = torch.full(
                    (new_capacity,), -1, device=self.device, dtype=torch.int64
                )
                if old_capacity > 0:
                    valid_slots = self.slot_to_key >= 0
                    new_slot_to_key[:old_capacity] = torch.where(
                        valid_slots,
                        remap_keys(self.slot_to_key.clamp_min(0)),
                        torch.full_like(self.slot_to_key, -1),
                    )
                self.slot_to_key = new_slot_to_key
                self.capacity = new_capacity
            elif self.capacity > 0:
                valid_slots = self.slot_to_key >= 0
                self.slot_to_key = torch.where(
                    valid_slots,
                    remap_keys(self.slot_to_key.clamp_min(0)),
                    torch.full_like(self.slot_to_key, -1),
                )

            new_resident = (
                remap_keys(self.resident_keys) if self.resident_keys.numel() else self.resident_keys
            )
            new_key_to_slot = torch.full((new_total,), -1, device=self.device, dtype=torch.int64)
            if new_resident.numel():
                new_key_to_slot[new_resident] = self.key_to_slot[self.resident_keys]

            new_scores = torch.zeros(new_total, device=self.device, dtype=torch.float32)
            new_scores.view(self.num_sites, self.num_heads, new_max)[:, :, :old_max].copy_(
                self._scores.view(self.num_sites, self.num_heads, old_max)
            )

            if self._means is not None:
                new_means = torch.empty(
                    (self.num_sites, self.num_heads, new_max, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                copy_blocks = min(self.num_blocks, old_max)
                if copy_blocks > 0:
                    new_means[:, :, :copy_blocks].copy_(self._means[:, :, :copy_blocks])
                self._means = new_means

            self.max_blocks = new_max
            self.resident_keys = new_resident
            self.key_to_slot = new_key_to_slot
            self._scores = new_scores
            self._step_requested = torch.zeros(new_total, device=self.device, dtype=torch.int32)
            self._keep = torch.zeros(new_total, device=self.device, dtype=torch.bool)

    def begin_step(self) -> None:
        assert not self._active and self._pending is None
        self.step += 1
        self._active = True
        self._step_requested.zero_()

    def end_step(self) -> None:
        assert self._active and self._pending is None
        if self.policy in ("ewma", "reader_ewma"):
            self._scores.mul_(self.decay).add_(self._step_requested, alpha=1.0 - self.decay)
        self._active = False

    @torch.no_grad()
    def refresh(self) -> None:
        """Invalidate any old partial tail block and compute representatives for new blocks."""
        assert self._pending is None and self.bank.num_tokens >= self.num_tokens
        if self.bank.num_tokens == self.num_tokens:
            return
        first_dirty = self.num_tokens // self.block_size
        if self.num_tokens % self.block_size != 0:
            stale = self.resident_keys[self.resident_keys % self.max_blocks == first_dirty]
            if stale.numel():
                self.slot_to_key[self.key_to_slot[stale]] = -1
                self.key_to_slot[stale] = -1
                self.resident_keys = self.resident_keys[
                    self.resident_keys % self.max_blocks != first_dirty
                ]

        old_blocks = self.num_blocks
        self.num_tokens = self.bank.num_tokens
        self.num_blocks = (self.num_tokens + self.block_size - 1) // self.block_size
        self._grow_for_blocks(self.num_blocks)

        if self._means is not None:
            raw = self.bank.raw_view()
            token_mean, token_inv_std = self.bank.norm_stats()
            bytes_per_block = (
                self.num_heads
                * self.block_size
                * self.head_dim
                * (self.cached_bank.element_size() + 4)
            )
            chunk_blocks = max(1, _REPRESENTATIVE_WORKSPACE_BYTES // max(1, bytes_per_block))
            for start in range(first_dirty, self.num_blocks, chunk_blocks):
                stop = min(start + chunk_blocks, self.num_blocks)
                blocks = torch.arange(start, stop, device=self.device).repeat(self.num_heads)
                heads = torch.arange(self.num_heads, device=self.device).repeat_interleave(
                    stop - start
                )
                lengths = (
                    (self.num_tokens - blocks * self.block_size).clamp(max=self.block_size).float()
                )
                for site in range(self.num_sites):
                    keys = self.projector.project(
                        raw,
                        site,
                        heads,
                        blocks,
                        block_size=self.block_size,
                        keys_only=True,
                        token_mean=token_mean,
                        token_inv_std=token_inv_std,
                    )
                    means = (keys.float().sum(dim=1) / lengths[:, None]).to(self.dtype)
                    self._means[site, :, start:stop].copy_(
                        means.view(self.num_heads, stop - start, self.head_dim)
                    )
                    del keys, means

        self._scores.view(self.num_sites, self.num_heads, self.max_blocks)[
            :, :, old_blocks : self.num_blocks
        ] = 0.5

    def representatives(self, site: int) -> Tensor:
        assert self._means is not None, "Representatives were disabled on this dense-only cache."
        return self._means[site, :, : self.num_blocks]

    def block_lengths(self) -> Tensor:
        return (
            self.num_tokens
            - torch.arange(self.num_blocks, device=self.device, dtype=torch.int32) * self.block_size
        ).clamp(max=self.block_size)

    @torch.no_grad()
    def resolve(
        self,
        site: int,
        selected_blocks: Tensor,
        *,
        extra_scratch_pages: int = 0,
    ) -> _ResolvedPages:
        """Resolve ``(H, Q, K)`` historical block IDs (``-1`` masked) to pages."""
        assert self._active and self._pending is None and 0 <= site < self.num_sites
        offsets = (site * self.num_heads + torch.arange(self.num_heads, device=self.device))[
            :, None, None
        ] * self.max_blocks
        requested = torch.unique(torch.where(selected_blocks >= 0, selected_blocks + offsets, -1))
        requested = requested[requested >= 0]
        misses = requested[self.key_to_slot[requested] < 0]

        miss_heads = (misses // self.max_blocks) % self.num_heads
        miss_blocks = misses % self.max_blocks
        attention_scratch = self.cached_bank.new_empty(
            (misses.numel() + extra_scratch_pages, 2, self.block_size, self.head_dim)
        )
        token_mean, token_inv_std = self.bank.norm_stats()
        scratch = self.projector.project(
            self.bank.raw_view(),
            site,
            miss_heads,
            miss_blocks,
            block_size=self.block_size,
            out=attention_scratch[: misses.numel()],
            token_mean=token_mean,
            token_inv_std=token_inv_std,
        )
        lookup = self.key_to_slot.view(self.num_sites, self.num_heads, self.max_blocks)[
            site, :, : self.num_blocks
        ].clone()
        if misses.numel():
            lookup[miss_heads, miss_blocks] = self.capacity + torch.arange(
                misses.numel(), device=self.device
            )
        if self.num_blocks > 0:
            head_arange = torch.arange(self.num_heads, device=self.device)[:, None, None]
            pages = lookup[head_arange, selected_blocks.clamp_min(0)]
            pages = torch.where(selected_blocks >= 0, pages, -1).to(torch.int32)
        else:
            pages = torch.full_like(selected_blocks, -1, dtype=torch.int32)

        if self.policy == "reader_ewma":
            self._step_requested[requested] += 1
        else:
            self._step_requested[requested] = 1
        self._clock += 1
        if self.policy == "lru":
            self._scores[requested] = float(self._clock)

        resolved = _ResolvedPages(
            site=site,
            cached_bank=self.cached_bank,
            scratch_bank=scratch,
            attention_scratch_bank=attention_scratch,
            logical_pages=lookup.to(torch.int32).contiguous(),
            selected_pages=pages.contiguous(),
            requested_keys=requested,
            miss_keys=misses,
        )
        self._pending = resolved
        return resolved

    @torch.no_grad()
    def commit(self, resolved: _ResolvedPages) -> None:
        """Admit newly projected pages into the resident pool after attention finishes."""
        assert resolved is self._pending and not resolved.committed
        if self.capacity > 0 and resolved.miss_keys.numel() > 0:
            candidates = torch.cat((self.resident_keys, resolved.miss_keys))
            if candidates.numel() > self.capacity:
                candidates = candidates.sort().values
                resident = self.key_to_slot[candidates] >= 0
                candidates = candidates[
                    torch.argsort(resident.to(torch.int32), descending=True, stable=True)
                ]
                chosen = candidates[
                    torch.argsort(self._scores[candidates], descending=True, stable=True)[
                        : self.capacity
                    ]
                ]
            else:
                chosen = candidates
            self._keep.zero_()
            self._keep[chosen] = True
            evicted = self.resident_keys[~self._keep[self.resident_keys]]
            if evicted.numel():
                self.slot_to_key[self.key_to_slot[evicted]] = -1
                self.key_to_slot[evicted] = -1
            new_keys = chosen[self.key_to_slot[chosen] < 0]
            if new_keys.numel():
                free_slots = torch.nonzero(self.slot_to_key < 0, as_tuple=True)[0][
                    : new_keys.numel()
                ]
                self.key_to_slot[new_keys] = free_slots
                self.slot_to_key[free_slots] = new_keys
                copy_pages = max(1, (64 << 20) // self.item_bytes)
                for first in range(0, new_keys.numel(), copy_pages):
                    end = first + copy_pages
                    miss_rows = torch.searchsorted(resolved.miss_keys, new_keys[first:end])
                    self.cached_bank[free_slots[first:end]] = resolved.scratch_bank[miss_rows]
            self.resident_keys = chosen
        self._pending = None
        resolved.committed = True

    @torch.no_grad()
    def resize(self, budget_bytes: int) -> int:
        """Resize the resident KV page pool to ``budget_bytes`` (0 frees all pages).

        Preserves the highest-priority resident pages under the active
        replacement policy when shrinking below the current resident count, and
        compacts all kept pages into ``[0, n_kept)`` of the new ``cached_bank``.
        Returns the new pool capacity in pages.
        """
        budget = _validate_cache_budget_bytes(budget_bytes)
        if self._pending is not None:
            raise RuntimeError(
                "Cannot resize ProjectedKVCache while a resolve() is pending commit()."
            )

        old_capacity = self.capacity
        total_items = self.num_sites * self.num_heads * self.max_blocks
        self.budget_bytes = budget
        new_capacity = min(budget // self.item_bytes, total_items)

        if new_capacity == old_capacity:
            return self.capacity

        with torch.inference_mode(False):
            if new_capacity == 0:
                if self.resident_keys.numel() > 0:
                    self.key_to_slot[self.resident_keys] = -1
                self.resident_keys = torch.empty(0, device=self.device, dtype=torch.int64)
                self.slot_to_key = torch.empty(0, device=self.device, dtype=torch.int64)
                self.cached_bank = torch.empty(
                    (0, 2, self.block_size, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                self.capacity = 0
            else:
                n_res = self.resident_keys.numel()
                if n_res > new_capacity:
                    candidates = self.resident_keys.sort().values
                    top_idx = torch.argsort(self._scores[candidates], descending=True, stable=True)[
                        :new_capacity
                    ]
                    kept_keys = candidates[top_idx].sort().values
                elif n_res > 0:
                    kept_keys = self.resident_keys.sort().values
                else:
                    kept_keys = torch.empty(0, device=self.device, dtype=torch.int64)

                n_kept = kept_keys.numel()
                old_slots = self.key_to_slot[kept_keys] if n_kept > 0 else None
                new_bank = self._allocate_and_copy_bank(new_capacity, old_slots)

                if n_res > 0:
                    self.key_to_slot[self.resident_keys] = -1
                new_slot_to_key = torch.full(
                    (new_capacity,), -1, device=self.device, dtype=torch.int64
                )
                if n_kept > 0:
                    new_slots = torch.arange(n_kept, device=self.device, dtype=torch.int64)
                    self.key_to_slot[kept_keys] = new_slots
                    new_slot_to_key[:n_kept] = kept_keys

                self.cached_bank = new_bank
                self.slot_to_key = new_slot_to_key
                self.resident_keys = kept_keys
                self.capacity = new_capacity

        if is_accelerator_device(self.device) and new_capacity < old_capacity:
            device_empty_cache(self.device)
        return self.capacity


def _pack_current_pages(
    key: Tensor, value: Tensor, block_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack ``(N, H, D)`` current K/V into ``(H * G, 2, S, D)`` pages, means, and block lengths."""
    num_tokens, num_heads, head_dim = key.shape
    num_blocks = (num_tokens + block_size - 1) // block_size
    padded = key.new_zeros((num_heads, 2, num_blocks * block_size, head_dim))
    if num_tokens > 0:
        padded[:, 0, :num_tokens].copy_(key.transpose(0, 1))
        padded[:, 1, :num_tokens].copy_(value.transpose(0, 1))
    pages = (
        padded.reshape(num_heads, 2, num_blocks, block_size, head_dim)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
    )
    lengths = (
        (num_tokens - torch.arange(num_blocks, device=key.device) * block_size)
        .clamp(max=block_size)
        .to(torch.int32)
    )
    means = (pages[:, :, 0].sum(dim=2, dtype=torch.float32) / lengths[None, :, None]).to(key.dtype)
    return pages.flatten(0, 1), means, lengths


@torch.no_grad()
def _attend_dense_cached(
    cache: ProjectedKVCache,
    site: int,
    query: Tensor,
    current_key: Tensor | None,
    current_value: Tensor | None,
    *,
    scale: float,
) -> Tensor:
    """Dense ``(Q, H, D)`` read over bounded historical KV batches plus optional current KV."""
    has_current = current_key is not None and current_key.shape[0] > 0
    if cache.num_tokens == 0 and not has_current:
        raise ValueError("Attention requires at least one populated KV token.")
    if query.shape[0] == 0:
        return torch.empty_like(query)

    num_heads, head_dim = query.shape[1], query.shape[2]
    blocks_per_batch = max(1, _DENSE_KV_BATCH_BYTES // max(1, num_heads * cache.item_bytes))
    single_historical_batch = cache.num_blocks <= blocks_per_batch and not has_current

    queries = query.unsqueeze(0).contiguous()  # (1, Q, H, D)
    acc_out: Tensor | None = None
    acc_lse: Tensor | None = None

    if has_current:
        assert current_key is not None and current_value is not None
        if cache.num_tokens == 0:
            return dense_attention(
                queries,
                current_key.unsqueeze(0),
                current_value.unsqueeze(0),
                scale=scale,
            )[0]
        part_out, part_lse = dense_attention_with_lse(
            queries,
            current_key.unsqueeze(0).contiguous(),
            current_value.unsqueeze(0).contiguous(),
            scale=scale,
        )
        acc_out = part_out.float()
        acc_lse = part_lse

    for first in range(0, cache.num_blocks, blocks_per_batch):
        stop = min(first + blocks_per_batch, cache.num_blocks)
        selected = (
            torch.arange(first, stop, device=query.device, dtype=torch.int32)
            .expand(num_heads, 1, stop - first)
            .contiguous()
        )
        resolved = cache.resolve(site, selected)
        page_ids = resolved.selected_pages[:, 0].long()
        if resolved.cached_bank.shape[0] == 0:
            pages = resolved.scratch_bank[page_ids]
        elif resolved.scratch_bank.shape[0] == 0:
            pages = resolved.cached_bank[page_ids]
        else:
            resident = resolved.cached_bank[page_ids.clamp(max=cache.capacity - 1)]
            scratch = resolved.scratch_bank[(page_ids - cache.capacity).clamp(min=0)]
            pages = torch.where(
                (page_ids < cache.capacity)[..., None, None, None], resident, scratch
            )
            del resident, scratch

        batch_tokens = min(
            (stop - first) * cache.block_size,
            cache.num_tokens - first * cache.block_size,
        )
        batch_k = (
            pages[:, :, 0]
            .reshape(num_heads, -1, head_dim)
            .transpose(0, 1)[:batch_tokens]
            .contiguous()
        )
        batch_v = (
            pages[:, :, 1]
            .reshape(num_heads, -1, head_dim)
            .transpose(0, 1)[:batch_tokens]
            .contiguous()
        )

        if single_historical_batch:
            result = dense_attention(
                queries, batch_k.unsqueeze(0), batch_v.unsqueeze(0), scale=scale
            )[0]
            cache.commit(resolved)
            return result

        part_out, part_lse = dense_attention_with_lse(
            queries, batch_k.unsqueeze(0), batch_v.unsqueeze(0), scale=scale
        )
        if acc_out is None:
            acc_out, acc_lse = part_out.float(), part_lse
        else:
            assert acc_lse is not None
            acc_out, acc_lse = combine_attention_outputs(acc_out, acc_lse, part_out, part_lse)
        cache.commit(resolved)
        del pages, batch_k, batch_v, part_out, part_lse, resolved

    assert acc_out is not None
    return acc_out[0].to(query.dtype)


@torch.no_grad()
def attend_cached_kv(
    cache: ProjectedKVCache,
    site: int,
    query: Tensor,
    current_key: Tensor | None,
    current_value: Tensor | None,
    *,
    topk: int,
    use_sparse: bool,
    query_chunk_tokens: int,
    scale: float,
) -> Tensor:
    """Attend ``(Q, H, D)`` queries against cached historical K/V plus optional current K/V."""
    if not use_sparse:
        return _attend_dense_cached(cache, site, query, current_key, current_value, scale=scale)

    assert current_key is not None and current_value is not None
    transient, current_means, current_lengths = _pack_current_pages(
        current_key, current_value, cache.block_size
    )
    history_means = cache.representatives(site)  # (H, G_hist, D)
    history_blocks = history_means.shape[1]
    current_blocks = current_means.shape[1]
    total_blocks = history_blocks + current_blocks
    if total_blocks == 0:
        raise ValueError("Sparse attention requires at least one populated KV block.")

    num_heads = query.shape[1]
    lengths = torch.cat((cache.block_lengths(), current_lengths)).contiguous()
    output = torch.empty_like(query)

    for first in range(0, query.shape[0], query_chunk_tokens):
        end = min(first + query_chunk_tokens, query.shape[0])
        q_chunk = query[first:end].contiguous()
        selected = select_topk_blocks(
            q_chunk.unsqueeze(0),
            current_means.transpose(0, 1).unsqueeze(0),
            topk,
            cache_means=history_means.transpose(0, 1).unsqueeze(0),
        )[0].contiguous()  # (H, qc, K)

        historical_sel = torch.where(selected < history_blocks, selected, -1)
        resolved = cache.resolve(site, historical_sel, extra_scratch_pages=transient.shape[0])
        scratch = resolved.attention_scratch_bank
        num_misses = resolved.miss_keys.numel()
        if transient.shape[0] > 0:
            scratch[num_misses:].copy_(transient)
        current_table = (
            cache.capacity
            + num_misses
            + torch.arange(
                num_heads * current_blocks, device=query.device, dtype=torch.int32
            ).reshape(num_heads, current_blocks)
        )
        page_table = torch.cat((resolved.logical_pages, current_table), dim=1).contiguous()
        output[first:end] = paged_block_sparse_attention(
            q_chunk,
            selected,
            page_table,
            lengths,
            resolved.cached_bank,
            scratch,
            scale=scale,
        )
        cache.commit(resolved)
    return output


# ---------------------------------------------------------------------------
# ExactOptimizedMemoryBackend (minimal AAT-only execution backend)
# ---------------------------------------------------------------------------


def _build_aat_exporter_specs(
    model: Memor,
    rope_spec: PatchRoPESpec,
    compute_dtype: torch.dtype,
) -> tuple[ExporterSpec, ...]:
    """Build the 8-site AAT :class:`ExporterSpec` tuple, dequantizing W8A16 weights if present."""
    exporter = model.consolidator.kv_exporter
    if isinstance(exporter, W8A16PackedKVExporter):
        return exporter.exporter_specs(
            num_heads=model.config.num_heads,
            rope=rope_spec,
            norm_folded=model.consolidator.exporter_norm_folded,
            compute_dtype=compute_dtype,
        )
    return exporter.exporter_specs(
        num_heads=model.config.num_heads,
        rope=rope_spec,
        norm_folded=model.consolidator.exporter_norm_folded,
    )


def resolve_cache_budget(
    *,
    configured_bytes: int | None,
    reserve_bytes: int | None,
    device: torch.device,
    all_resident_bytes: int | None = None,
) -> int:
    """Resolve KV-cache byte budget from free CUDA memory when ``cache_reserve_bytes`` is set."""
    if reserve_bytes is None or not is_accelerator_device(device):
        return _DEFAULT_PAGED_VCT_CACHE_BYTES if configured_bytes is None else int(configured_bytes)
    device_empty_cache(device)
    mem_info = device_free_memory_bytes(device)
    if mem_info is None:
        return _DEFAULT_PAGED_VCT_CACHE_BYTES if configured_bytes is None else int(configured_bytes)
    free_bytes, _ = mem_info
    available = max(0, int(free_bytes) - int(reserve_bytes))
    if all_resident_bytes is not None:
        return min(available, all_resident_bytes)
    return available


def _resolve_aat_cache_budget(
    *,
    configured_bytes: int | None,
    reserve_bytes: int | None,
    free_fraction: float,
    device: torch.device,
) -> int:
    """Resolve the causal AAT projected-KV cache byte budget.

    - Explicit ``configured_bytes`` (``int >= 0``) is honored verbatim.
    - When ``configured_bytes is None``:
      - On accelerators with ``reserve_bytes`` set: ``max(0, free_bytes - reserve_bytes)``.
      - On accelerators without ``reserve_bytes``:
        ``int(max(0, free_bytes - floor) * free_fraction)``
        where ``floor = min(6 GiB, int(0.20 * total_bytes))``.
      - On CPU / devices without live free-memory queries: ``4 GiB``.
    """
    if configured_bytes is not None:
        return int(configured_bytes)
    if not is_accelerator_device(device):
        return _DEFAULT_CPU_AAT_CACHE_BYTES
    device_empty_cache(device)
    mem_info = device_free_memory_bytes(device)
    if mem_info is None:
        return _DEFAULT_CPU_AAT_CACHE_BYTES
    free_bytes, total_bytes = mem_info
    if reserve_bytes is not None:
        return max(0, int(free_bytes) - int(reserve_bytes))
    floor_bytes = min(
        _AAT_CUDA_SAFETY_FLOOR_BYTES,
        int(_AAT_CUDA_SAFETY_FLOOR_FRACTION * int(total_bytes)),
    )
    return int(max(0, int(free_bytes) - floor_bytes) * float(free_fraction))


class ExactOptimizedMemoryBackend:
    """Minimal chunked-AAT execution backend storing raw AAT tokens + lazy causal AAT KV cache."""

    name: ResolvedBackend = "exact_optimized"

    def __init__(
        self,
        *,
        model: Memor,
        config: InferenceConfig,
        compute_dtype: torch.dtype,
        embedding_bank: EmbeddingBank | None = None,
        pending_raw_embeddings: Tensor | None = None,
    ) -> None:
        self._model = model
        self._config = config
        self._device = model.device
        self._compute_dtype = compute_dtype
        self._embedding_bank: EmbeddingBank | None = embedding_bank
        self._pending_raw_embeddings: Tensor | None = pending_raw_embeddings
        self._aat_cache: ProjectedKVCache | None = None
        self._aat_cache_budget_override: int | None = None

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        model: Memor,
        memory_tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
        config: InferenceConfig,
        compute_dtype: torch.dtype,
    ) -> ExactOptimizedMemoryBackend:
        """Build scene memory via chunked bidirectional consolidation (zero VCT projection)."""
        uses_w8a16, _ = config.resolve_quantization("exact_optimized")
        if uses_w8a16 and not has_w8a16_weights(model):
            model.eval()
            quantize_model_weights(model)
        device = model.device
        num_views = memory_tokens.shape[0]
        total_tokens = num_views * tokens_per_view

        final_embeddings = run_bidirectional_chunked(
            model.consolidator,
            memory_tokens.reshape(1, total_tokens, model.config.embed_dim),
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            compute_dtype=compute_dtype,
            routing=config.routing,
            projection_chunk_views=config.projection_chunk_views,
            query_chunk_tokens=config.query_chunk_tokens,
            host_residual_above_tokens=config.host_residual_above_tokens,
        )

        used_host_residual = (
            is_accelerator_device(device)
            and not is_unified_memory_device(device)
            and config.host_residual_above_tokens is not None
            and total_tokens > config.host_residual_above_tokens
        )
        flat_final = final_embeddings.reshape(-1, model.config.embed_dim)
        retain_on_cpu = (
            device.type != "cpu"
            and not is_unified_memory_device(device)
            and (used_host_residual or total_tokens > 262_144)
        )
        with torch.inference_mode(False):
            if retain_on_cpu:
                pending_bytes = (
                    total_tokens
                    * model.config.embed_dim
                    * torch.empty((), dtype=config.embedding_dtype).element_size()
                )
                pin_pending = (
                    pin_memory_supported(device) and pending_bytes <= _MAX_PINNED_PENDING_BYTES
                )
                try:
                    pending_raw = torch.empty(
                        (total_tokens, model.config.embed_dim),
                        device="cpu",
                        dtype=config.embedding_dtype,
                        pin_memory=pin_pending,
                    )
                except RuntimeError:
                    pending_raw = torch.empty(
                        (total_tokens, model.config.embed_dim),
                        device="cpu",
                        dtype=config.embedding_dtype,
                    )
                chunk_rows = 16_384
                for first in range(0, total_tokens, chunk_rows):
                    last = min(first + chunk_rows, total_tokens)
                    part = flat_final[first:last]
                    if part.device.type != "cpu":
                        # Cast on GPU before synchronous D2H to halve PCIe traffic safely.
                        part = part.to(dtype=config.embedding_dtype)
                    pending_raw[first:last].copy_(part, non_blocking=False)
            else:
                pending_raw = flat_final.to(dtype=config.embedding_dtype, copy=True)
        del flat_final, final_embeddings

        return cls(
            model=model,
            config=config,
            compute_dtype=compute_dtype,
            embedding_bank=None,
            pending_raw_embeddings=pending_raw,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def compute_dtype(self) -> torch.dtype:
        return self._compute_dtype

    @property
    def has_causal_cache(self) -> bool:
        return self._aat_cache is not None

    @property
    def total_memory_tokens(self) -> int:
        if self._embedding_bank is not None:
            return int(self._embedding_bank.num_tokens)
        if self._pending_raw_embeddings is not None:
            return int(self._pending_raw_embeddings.shape[0])
        return 0

    def _raw_source(self) -> Tensor:
        if self._embedding_bank is not None:
            return self._embedding_bank.raw_view()
        if self._pending_raw_embeddings is not None:
            return self._pending_raw_embeddings
        raise RuntimeError("SceneMemory AAT tokens are unavailable (memory has been closed).")

    @torch.no_grad()
    def iter_memory_embeddings(self, chunk_tokens: int = 32_768) -> Iterator[tuple[Tensor, bool]]:
        """Yield raw consolidated AAT token slices ``(chunk_on_device, False)``."""
        step = max(1, int(chunk_tokens))
        source = self._raw_source()
        total = source.shape[0]
        for start in range(0, total, step):
            part = source[start : start + step]
            if part.device != self._device:
                part = part.to(self._device, non_blocking=part.is_pinned())
            yield part, False

    @torch.no_grad()
    def memory_tokens_slice(self, start_token: int, end_token: int) -> Tensor:
        """Return raw unstandardized final AAT embeddings ``[start_token:end_token]``."""
        source = self._raw_source()
        if start_token < 0 or end_token < start_token or end_token > source.shape[0]:
            raise ValueError(
                f"Invalid token slice [{start_token}:{end_token}] for {source.shape[0]} tokens."
            )
        return source[start_token:end_token]

    @property
    def embedding_bank(self) -> EmbeddingBank | None:
        return self._embedding_bank

    @property
    def aat_cache(self) -> ProjectedKVCache | None:
        return self._aat_cache

    def statistics(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "has_causal_cache": self.has_causal_cache,
            "total_memory_tokens": self.total_memory_tokens,
            "aat_cache_capacity": (0 if self._aat_cache is None else int(self._aat_cache.capacity)),
            "aat_cache_bytes": (
                0
                if self._aat_cache is None
                else int(self._aat_cache.capacity * self._aat_cache.item_bytes)
            ),
        }

    @torch.no_grad()
    def resize_aat_cache(self, budget_bytes: int) -> int:
        """Resize the lazy 8-site AAT projected-KV cache to ``budget_bytes`` (0 frees all pages)."""
        budget = _validate_cache_budget_bytes(budget_bytes)
        self._aat_cache_budget_override = budget
        if self._aat_cache is not None:
            return self._aat_cache.resize(budget)
        return 0

    @torch.no_grad()
    def _ensure_causal_cache(
        self,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
    ) -> ProjectedKVCache:
        """Lazily allocate the 8-site AAT KV pool (and EmbeddingBank if deferred)."""
        if self._aat_cache is not None:
            return self._aat_cache
        if self._embedding_bank is None:
            assert self._pending_raw_embeddings is not None
            raw = self._pending_raw_embeddings
            self._pending_raw_embeddings = None
            bank = EmbeddingBank(
                initial_capacity=raw.shape[0],
                embedding_dim=self._model.config.embed_dim,
                device=self._device,
                dtype=self._config.embedding_dtype,
                norm_eps=self._model.config.norm_eps,
            )
            bank.append(raw)
            del raw
            self._embedding_bank = bank
        elif self._embedding_bank.device != self._device:
            self._embedding_bank.to(self._device)
        rope_spec = PatchRoPESpec(
            periods=self._model.consolidator.rope_periods,
            grid_hw=patch_grid_hw,
            tokens_per_view=tokens_per_view,
        )
        aat_projector = KVProjector(
            _build_aat_exporter_specs(self._model, rope_spec, self._compute_dtype),
            norm_eps=self._model.config.norm_eps,
            compute_dtype=self._compute_dtype,
        )
        configured_bytes = (
            self._aat_cache_budget_override
            if self._aat_cache_budget_override is not None
            else self._config.aat_cache_bytes
        )
        aat_budget = _resolve_aat_cache_budget(
            configured_bytes=configured_bytes,
            reserve_bytes=self._config.cache_reserve_bytes,
            free_fraction=self._config.aat_cache_free_fraction,
            device=self._device,
        )
        aat_cache = ProjectedKVCache(
            self._embedding_bank,
            aat_projector,
            block_size=self._model.config.sparse_block_size,
            budget_bytes=aat_budget,
            policy=self._config.cache_policy,
            half_life_steps=self._config.half_life_steps,
            compute_representatives=True,
        )
        aat_cache.refresh()
        self._aat_cache = aat_cache
        return aat_cache

    @torch.no_grad()
    def extend(
        self,
        memory_tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
    ) -> None:
        """Consolidate ``memory_tokens`` as one causal group and append raw AAT embeddings."""
        aat_cache = self._ensure_causal_cache(
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
        )
        assert self._embedding_bank is not None

        def global_attention_fn(
            site: int,
            q: Tensor,
            k: Tensor,
            v: Tensor,
            topk: int,
            use_sparse: bool,
            scale: float,
        ) -> Tensor:
            return attend_cached_kv(
                aat_cache,
                site,
                q,
                k,
                v,
                topk=topk,
                use_sparse=use_sparse,
                query_chunk_tokens=self._config.query_chunk_tokens,
                scale=scale,
            )

        aat_cache.begin_step()
        try:
            final_embeddings = self._model.consolidator.forward_causal_group(
                memory_tokens,
                tokens_per_view=tokens_per_view,
                patch_grid_hw=patch_grid_hw,
                cache_tokens=self._embedding_bank.num_tokens,
                global_attention_fn=global_attention_fn,
                compute_dtype=self._compute_dtype,
                routing=self._config.routing,
            )
        finally:
            aat_cache.end_step()

        flat_embeddings = final_embeddings.reshape(-1, self._model.config.embed_dim)
        self._embedding_bank.append(flat_embeddings)
        aat_cache.refresh()

    def close(self) -> None:
        self._pending_raw_embeddings = None
        self._embedding_bank = None
        self._aat_cache = None
        self._aat_cache_budget_override = None
