# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Accelerated single-GPU execution backends for Memor.

Implements ``backend="accelerated"`` and ``"accelerated_w8a16_kv8"`` cleanly
separated from ``memor/models/``:

- :func:`run_accelerated_bidirectional`: wide-chunk bidirectional AAT
  consolidation with ``<1,024``-token remainder merging, optional pinned host
  residual streaming, exact block-sparse MoBA global attention, and transparent
  W8A16 weight support.
- :class:`SharedVCTMemoryBank`: contiguous head-major ``[H, N_spec, D]`` exact
  special-token bank plus ``[H, N_cand, D]`` patch-candidate bank (in
  BF16/FP16/FP32 or symmetric per-token ``KV-INT8``), with zero-copy streamed
  dense attention and resident-seeded ASAP3R
  (https://asap3r.github.io/) cross-attention for large scenes.
- :class:`AcceleratedMemoryBackend`: folds weights once, optionally quantizes
  trunk weights to W8A16, keeps zero AAT KV cache during bidirectional builds,
  and lazily promotes the 8-site AAT ``ProjectedKVCache`` on ``extend()``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor

from memor._device import (
    device_empty_cache,
    device_free_memory_bytes,
    is_accelerator_device,
    is_unified_memory_device,
    make_device_generator,
    pin_memory_supported,
)
from memor.config import AcceleratedConfig, InferenceConfig, ResolvedBackend, RoutingMode
from memor.engine.exact_optimized import (
    EmbeddingBank,
    KVProjector,
    ProjectedKVCache,
    _build_aat_exporter_specs,
    _resolve_aat_cache_budget,
    _validate_cache_budget_bytes,
    attend_cached_kv,
)
from memor.engine.quantization import has_w8a16_weights, quantize_model_weights
from memor.kernels.asap3r import (
    attend_vct_asap3r,
    streamed_dense_vct_attention,
    supports_asap3r_head_dim,
)
from memor.kernels.attention import dense_attention
from memor.kernels.kv_projection import PatchRoPESpec
from memor.kernels.quantization import quantize_kv_per_token_int8
from memor.kernels.sparse_attention import (
    block_sparse_attention,
    compute_block_means,
    select_topk_blocks,
)
from memor.models.consolidator import SparseAAT, should_use_sparse
from memor.models.decoders import VCTKVExporter
from memor.models.folding import fold_model_weights

if TYPE_CHECKING:
    from memor.models.memor import Memor

_MIN_MERGED_QUERY_REMAINDER = 1024
_DENSE_VCT_SLICE_TOKENS = 131_072
_MAX_PINNED_PENDING_BYTES = 2 << 30


def _iter_merged_query_chunks(
    total_tokens: int,
    chunk_size: int,
    min_remainder: int = _MIN_MERGED_QUERY_REMAINDER,
) -> list[tuple[int, int]]:
    """Split ``total_tokens`` into chunks while merging trailing ``< min_remainder`` tails."""
    if total_tokens <= chunk_size:
        return [(0, total_tokens)]
    spans: list[tuple[int, int]] = []
    for start in range(0, total_tokens, chunk_size):
        stop = min(start + chunk_size, total_tokens)
        if spans and (stop - start) < min_remainder:
            prev_start, _ = spans[-1]
            spans[-1] = (prev_start, stop)
        else:
            spans.append((start, stop))
    return spans


@torch.no_grad()
def run_accelerated_bidirectional(
    consolidator: SparseAAT,
    tokens: Tensor,
    *,
    tokens_per_view: int,
    patch_grid_hw: tuple[int, int],
    compute_dtype: torch.dtype,
    accel_config: AcceleratedConfig,
    routing: RoutingMode = "auto",
) -> tuple[Tensor, bool]:
    """Run accelerated bidirectional AAT consolidation on ``(1, V * T, C)`` tokens.

    Returns ``(final_embeddings, used_host_residual)`` where ``final_embeddings``
    is a contiguous FP32 ``(1, V * T, C)`` tensor (on pinned CPU memory if
    ``used_host_residual`` is True, else on ``consolidator``'s device).
    """
    if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[-1] != consolidator.embed_dim:
        raise ValueError(
            f"Expected tokens of shape (1, N, {consolidator.embed_dim}), got {tuple(tokens.shape)}."
        )
    batch, num_tokens, dim = tokens.shape
    if tokens_per_view < 1 or num_tokens % tokens_per_view != 0:
        raise ValueError(
            f"num_tokens ({num_tokens}) must be divisible by tokens_per_view ({tokens_per_view})."
        )
    num_views = num_tokens // tokens_per_view
    device = consolidator.rope_periods.device

    use_host_residual = (
        is_accelerator_device(device)
        and not is_unified_memory_device(device)
        and accel_config.host_residual_above_tokens is not None
        and num_tokens > accel_config.host_residual_above_tokens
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

    proj_chunk_tokens = min(num_views, accel_config.projection_chunk_views) * tokens_per_view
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
                    del k_chunk, v_chunk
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
                    for q_off, q_end in _iter_merged_query_chunks(
                        stop - start, accel_config.query_chunk_tokens
                    ):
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
                    if means is None:
                        for q_off, q_end in _iter_merged_query_chunks(
                            stop - start, accel_config.query_chunk_tokens
                        ):
                            attended = dense_attention(
                                q_chunk[:, q_off:q_end], keys, values, scale=block.attn.scale
                            )
                            rows[:, q_off:q_end].copy_(
                                consolidator.finish_block(
                                    rows[:, q_off:q_end],
                                    attended,
                                    block,
                                    compute_dtype=compute_dtype,
                                )
                            )
                            del attended
                    else:
                        for q_off, q_end in _iter_merged_query_chunks(
                            stop - start, accel_config.query_chunk_tokens
                        ):
                            sub_q = q_chunk[:, q_off:q_end]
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
                            del attended, sub_q
                    del q_chunk

                if use_host_residual:
                    residual[:, start:stop].copy_(rows)
                del rows
            del means

    return residual, use_host_residual


_VCT_MAX_GROWTH_STEP_VIEWS = 128
_VCT_GROWTH_HEADROOM_BYTES = 512 << 20


def _grow_head_major_buffer(
    old_buf: Tensor | None,
    *,
    shape: tuple[int, ...],
    old_cols: int,
    device: torch.device,
    dtype: torch.dtype,
    release_old: Any = None,
) -> Tensor:
    """Grow a head-major ``(H, N, ...)`` buffer, spilling via CPU on tight CUDA VRAM."""
    if old_cols <= 0 or old_buf is None:
        if release_old is not None:
            release_old()
        return torch.empty(shape, device=device, dtype=dtype)

    num_elems = 1
    for dim in shape:
        num_elems *= dim
    new_bytes = num_elems * torch.empty((), dtype=dtype).element_size()

    need_host_spill = False
    if is_accelerator_device(device) and not is_unified_memory_device(device):
        device_empty_cache(device)
        mem_info = device_free_memory_bytes(device)
        if mem_info is not None:
            free_bytes, _ = mem_info
            need_host_spill = free_bytes < (new_bytes + _VCT_GROWTH_HEADROOM_BYTES)

    if need_host_spill:
        host_copy = old_buf[:, :old_cols].detach().to(device="cpu")
        if release_old is not None:
            release_old()
        del old_buf
        device_empty_cache(device)
        new_buf = torch.empty(shape, device=device, dtype=dtype)
        new_buf[:, :old_cols].copy_(host_copy)
        del host_copy
        return new_buf

    new_buf = torch.empty(shape, device=device, dtype=dtype)
    new_buf[:, :old_cols].copy_(old_buf[:, :old_cols])
    if release_old is not None:
        release_old()
    return new_buf


class SharedVCTMemoryBank:
    """Contiguous head-major VCT memory bank split into exact special tokens and patch candidates.

    Routes ``poses`` and ``scale`` reads through streamed exact dense attention
    up to ``pose_dense_token_threshold`` and accelerates ``geometry`` reads with
    resident-seeded ASAP3R (https://asap3r.github.io/) above
    ``vct_dense_token_threshold``.
    """

    def __init__(
        self,
        exporter: VCTKVExporter,
        config: AcceleratedConfig,
        *,
        device: torch.device,
        compute_dtype: torch.dtype,
        use_kv_int8: bool = False,
    ) -> None:
        self.exporter = exporter
        self.config = config
        self.device = device
        self.dtype = compute_dtype
        self.use_kv_int8 = bool(use_kv_int8)
        self.num_heads = int(exporter.num_heads)
        self.head_dim = int(exporter.head_dim)

        self.num_tokens = 0
        self.num_views = 0
        self._capacity_views = 0
        self.tokens_per_view = 0
        self.patches_per_view = 0

        self._k_special_buf: Tensor | None = None
        self._v_special_buf: Tensor | None = None
        self._k_cand_buf: Tensor | None = None
        self._k_cand_s_buf: Tensor | None = None
        self._v_cand_buf: Tensor | None = None
        self._v_cand_s_buf: Tensor | None = None

        self.active_category: str = "geometry"
        self.active_view_ids: list[int] | None = None
        self._warm_centroids: Tensor | None = None
        self._vct_layer_step: int = 0
        self._generator = make_device_generator(device, config.seed)
        self.read_counts: dict[str, int] = {"dense": 0, "asap3r": 0}

    @property
    def capacity_views(self) -> int:
        """Current view capacity of the underlying head-major backing buffers."""
        return self._capacity_views

    @property
    def k_special(self) -> Tensor | None:
        if self._k_special_buf is None:
            return None
        active = self.num_views * (self.tokens_per_view - self.patches_per_view)
        return self._k_special_buf[:, :active]

    @property
    def v_special(self) -> Tensor | None:
        if self._v_special_buf is None:
            return None
        active = self.num_views * (self.tokens_per_view - self.patches_per_view)
        return self._v_special_buf[:, :active]

    @property
    def k_cand(self) -> Tensor | None:
        if self._k_cand_buf is None:
            return None
        active = self.num_views * self.patches_per_view
        return self._k_cand_buf[:, :active]

    @property
    def k_cand_s(self) -> Tensor | None:
        if self._k_cand_s_buf is None:
            return None
        active = self.num_views * self.patches_per_view
        return self._k_cand_s_buf[:, :active]

    @property
    def v_cand(self) -> Tensor | None:
        if self._v_cand_buf is None:
            return None
        active = self.num_views * self.patches_per_view
        return self._v_cand_buf[:, :active]

    @property
    def v_cand_s(self) -> Tensor | None:
        if self._v_cand_s_buf is None:
            return None
        active = self.num_views * self.patches_per_view
        return self._v_cand_s_buf[:, :active]

    def begin_decode(
        self,
        *,
        category: str = "geometry",
        view_indices: Sequence[int] | None = None,
    ) -> None:
        self.active_category = category
        self.active_view_ids = None if view_indices is None else [int(v) for v in view_indices]
        self._warm_centroids = None
        self._vct_layer_step = 0

    def _allocate_backing(self, capacity_views: int, *, copy_existing: bool) -> None:
        """Allocate backing buffers sequentially, preserving active prefix if asked."""
        num_special_per_view = self.tokens_per_view - self.patches_per_view
        cap_spec = capacity_views * num_special_per_view
        cap_cand = capacity_views * self.patches_per_view
        old_spec = self.num_views * num_special_per_view if copy_existing else 0
        old_cand = self.num_views * self.patches_per_view if copy_existing else 0

        def _clear(attr: str) -> Any:
            def _drop() -> None:
                setattr(self, attr, None)

            return _drop

        with torch.inference_mode(False):
            # Grow special K/V and candidate K/V one buffer at a time so the old buffer is
            # released before allocating the next, preventing 3x transient VRAM spikes on extend().
            self._k_special_buf = _grow_head_major_buffer(
                self._k_special_buf,
                shape=(self.num_heads, cap_spec, self.head_dim),
                old_cols=old_spec,
                device=self.device,
                dtype=self.dtype,
                release_old=_clear("_k_special_buf"),
            )
            self._v_special_buf = _grow_head_major_buffer(
                self._v_special_buf,
                shape=(self.num_heads, cap_spec, self.head_dim),
                old_cols=old_spec,
                device=self.device,
                dtype=self.dtype,
                release_old=_clear("_v_special_buf"),
            )

            if self.use_kv_int8:
                self._k_cand_buf = _grow_head_major_buffer(
                    self._k_cand_buf,
                    shape=(self.num_heads, cap_cand, self.head_dim),
                    old_cols=old_cand,
                    device=self.device,
                    dtype=torch.int8,
                    release_old=_clear("_k_cand_buf"),
                )
                self._k_cand_s_buf = _grow_head_major_buffer(
                    self._k_cand_s_buf,
                    shape=(self.num_heads, cap_cand),
                    old_cols=old_cand,
                    device=self.device,
                    dtype=torch.float16,
                    release_old=_clear("_k_cand_s_buf"),
                )
                self._v_cand_buf = _grow_head_major_buffer(
                    self._v_cand_buf,
                    shape=(self.num_heads, cap_cand, self.head_dim),
                    old_cols=old_cand,
                    device=self.device,
                    dtype=torch.int8,
                    release_old=_clear("_v_cand_buf"),
                )
                self._v_cand_s_buf = _grow_head_major_buffer(
                    self._v_cand_s_buf,
                    shape=(self.num_heads, cap_cand),
                    old_cols=old_cand,
                    device=self.device,
                    dtype=torch.float16,
                    release_old=_clear("_v_cand_s_buf"),
                )
            else:
                self._k_cand_s_buf = None
                self._v_cand_s_buf = None
                self._k_cand_buf = _grow_head_major_buffer(
                    self._k_cand_buf,
                    shape=(self.num_heads, cap_cand, self.head_dim),
                    old_cols=old_cand,
                    device=self.device,
                    dtype=self.dtype,
                    release_old=_clear("_k_cand_buf"),
                )
                self._v_cand_buf = _grow_head_major_buffer(
                    self._v_cand_buf,
                    shape=(self.num_heads, cap_cand, self.head_dim),
                    old_cols=old_cand,
                    device=self.device,
                    dtype=self.dtype,
                    release_old=_clear("_v_cand_buf"),
                )

        self._capacity_views = capacity_views

    @torch.no_grad()
    def _stream_views_into_slices(
        self,
        slice_fn: Callable[[int, int], Tensor],
        *,
        num_views: int,
        view_offset: int,
        source_token_offset: int = 0,
        chunk_views: int,
    ) -> None:
        assert self._k_special_buf is not None and self._v_special_buf is not None
        assert self._k_cand_buf is not None and self._v_cand_buf is not None
        tpv = self.tokens_per_view
        ppv = self.patches_per_view
        num_special_per_view = tpv - ppv

        for v_start in range(0, num_views, chunk_views):
            v_end = min(v_start + chunk_views, num_views)
            v_cnt = v_end - v_start
            raw_chunk = slice_fn(
                source_token_offset + v_start * tpv, source_token_offset + v_end * tpv
            )
            chunk = (
                raw_chunk
                if raw_chunk.device == self.device
                else raw_chunk.to(self.device, non_blocking=raw_chunk.is_pinned())
            )
            k_flat, v_flat = self.exporter(chunk, compute_dtype=self.dtype)
            k_proj = k_flat.view(v_cnt, tpv, self.num_heads, self.head_dim)
            v_proj = v_flat.view(v_cnt, tpv, self.num_heads, self.head_dim)

            if ppv > 0:
                k_p = (
                    k_proj[:, :ppv]
                    .permute(2, 0, 1, 3)
                    .reshape(self.num_heads, v_cnt * ppv, self.head_dim)
                    .contiguous()
                )
                v_p = (
                    v_proj[:, :ppv]
                    .permute(2, 0, 1, 3)
                    .reshape(self.num_heads, v_cnt * ppv, self.head_dim)
                    .contiguous()
                )
                c_slice = slice((view_offset + v_start) * ppv, (view_offset + v_end) * ppv)
                if self.use_kv_int8:
                    assert self._k_cand_s_buf is not None and self._v_cand_s_buf is not None
                    quantize_kv_per_token_int8(
                        k_p,
                        out_q=self._k_cand_buf[:, c_slice],
                        out_s=self._k_cand_s_buf[:, c_slice],
                    )
                    quantize_kv_per_token_int8(
                        v_p,
                        out_q=self._v_cand_buf[:, c_slice],
                        out_s=self._v_cand_s_buf[:, c_slice],
                    )
                else:
                    self._k_cand_buf[:, c_slice].copy_(k_p)
                    self._v_cand_buf[:, c_slice].copy_(v_p)
                del k_p, v_p

            if num_special_per_view > 0:
                k_s = (
                    k_proj[:, ppv:]
                    .permute(2, 0, 1, 3)
                    .reshape(self.num_heads, v_cnt * num_special_per_view, self.head_dim)
                )
                v_s = (
                    v_proj[:, ppv:]
                    .permute(2, 0, 1, 3)
                    .reshape(self.num_heads, v_cnt * num_special_per_view, self.head_dim)
                )
                s_slice = slice(
                    (view_offset + v_start) * num_special_per_view,
                    (view_offset + v_end) * num_special_per_view,
                )
                self._k_special_buf[:, s_slice].copy_(k_s)
                self._v_special_buf[:, s_slice].copy_(v_s)
            del chunk, k_flat, v_flat, k_proj, v_proj

    @torch.no_grad()
    def populate_from_slice_fn(
        self,
        slice_fn: Callable[[int, int], Tensor],
        *,
        num_views: int,
        tokens_per_view: int,
        patches_per_view: int,
        chunk_views: int = 64,
    ) -> None:
        """Stream final AAT embeddings via ``slice_fn(start, end)`` into exact-sized banks."""
        self.num_views = num_views
        self.tokens_per_view = tokens_per_view
        self.patches_per_view = patches_per_view
        self.num_tokens = num_views * tokens_per_view
        self._warm_centroids = None

        self._allocate_backing(num_views, copy_existing=False)
        self._stream_views_into_slices(
            slice_fn,
            num_views=num_views,
            view_offset=0,
            source_token_offset=0,
            chunk_views=max(1, int(chunk_views)),
        )

    @torch.no_grad()
    def populate_from_aat_features(
        self,
        features: Tensor,
        *,
        num_views: int,
        tokens_per_view: int,
        patches_per_view: int,
        chunk_views: int = 64,
    ) -> None:
        """Stream final AAT embeddings ``[1, V*T, C]`` or ``[V*T, C]`` into exact-sized banks."""
        rows = features[0] if features.ndim == 3 else features
        self.populate_from_slice_fn(
            lambda start, end: rows[start:end],
            num_views=num_views,
            tokens_per_view=tokens_per_view,
            patches_per_view=patches_per_view,
            chunk_views=chunk_views,
        )

    @torch.no_grad()
    def append_from_slice_fn(
        self,
        slice_fn: Callable[[int, int], Tensor],
        *,
        num_new_views: int,
        source_token_offset: int = 0,
        chunk_views: int = 64,
    ) -> None:
        """Append ``num_new_views`` via ``slice_fn(start, end)`` with bounded capacity growth."""
        if num_new_views <= 0:
            return
        assert self._k_special_buf is not None and self._v_special_buf is not None
        assert self._k_cand_buf is not None and self._v_cand_buf is not None

        old_views = self.num_views
        new_total_views = old_views + num_new_views
        if new_total_views > self._capacity_views:
            # Geometric 2x up to a 128-view increment, then bounded +128-view growth so
            # long-horizon streaming avoids large unused slack on 40 GB GPUs.
            grown = self._capacity_views + min(self._capacity_views, _VCT_MAX_GROWTH_STEP_VIEWS)
            new_capacity_views = max(new_total_views, grown)
            self._allocate_backing(new_capacity_views, copy_existing=True)

        self._stream_views_into_slices(
            slice_fn,
            num_views=num_new_views,
            view_offset=old_views,
            source_token_offset=source_token_offset,
            chunk_views=max(1, int(chunk_views)),
        )
        self.num_views = new_total_views
        self.num_tokens = new_total_views * self.tokens_per_view
        self._warm_centroids = None

    @torch.no_grad()
    def append_aat_features(
        self,
        features: Tensor,
        *,
        num_new_views: int,
        chunk_views: int = 64,
    ) -> None:
        """Append ``num_new_views`` of final AAT features with geometric ``2x`` capacity growth."""
        rows = features[0] if features.ndim == 3 else features
        self.append_from_slice_fn(
            lambda start, end: rows[start:end],
            num_new_views=num_new_views,
            source_token_offset=0,
            chunk_views=chunk_views,
        )

    def storage_bytes(self) -> int:
        """Total allocated bytes occupied by the head-major VCT memory bank backing tensors."""
        total = 0
        for tensor in (
            self._k_special_buf,
            self._v_special_buf,
            self._k_cand_buf,
            self._k_cand_s_buf,
            self._v_cand_buf,
            self._v_cand_s_buf,
        ):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def active_storage_bytes(self) -> int:
        """Active logical bytes occupied by currently populated views in the VCT memory bank."""
        total = 0
        for tensor in (
            self.k_special,
            self.v_special,
            self.k_cand,
            self.k_cand_s,
            self.v_cand,
            self.v_cand_s,
        ):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def _attend_dense_all(self, q_flat: Tensor, softmax_scale: float) -> Tensor:
        """Exact dense attention over active ``[k_special ; k_cand]`` streamed in bounded slices."""
        k_special = self.k_special
        v_special = self.v_special
        k_cand = self.k_cand
        v_cand = self.v_cand
        assert (
            k_special is not None
            and v_special is not None
            and k_cand is not None
            and v_cand is not None
        )
        return streamed_dense_vct_attention(
            q_flat,
            k_special_hm=k_special,
            v_special_hm=v_special,
            k_cand_hm=k_cand,
            v_cand_hm=v_cand,
            k_cand_s=self.k_cand_s,
            v_cand_s=self.v_cand_s,
            softmax_scale=softmax_scale,
            slice_tokens=_DENSE_VCT_SLICE_TOKENS,
        )

    @torch.no_grad()
    def read(self, query: Tensor, softmax_scale: float) -> Tensor:
        """Read VCT cross-attention output for ``(Q, H, D)`` or ``(B, Q, H, D)`` queries."""
        orig_shape = query.shape
        if query.ndim == 4:
            q_flat = query.flatten(0, 1).to(self.dtype).contiguous()
        elif query.ndim == 3:
            q_flat = query.to(self.dtype).contiguous()
        else:
            raise ValueError(
                f"Expected 3D (Q, H, D) or 4D (B, Q, H, D) query, got shape {tuple(query.shape)}."
            )

        is_exact_dense_category = self.active_category in ("poses", "scale", "tracks")
        threshold = (
            self.config.pose_dense_token_threshold
            if is_exact_dense_category
            else self.config.vct_dense_token_threshold
        )
        k_special = self.k_special
        v_special = self.v_special
        k_cand = self.k_cand
        v_cand = self.v_cand
        k_cand_s = self.k_cand_s
        v_cand_s = self.v_cand_s
        num_cand = 0 if k_cand is None else k_cand.shape[1]

        if (
            not supports_asap3r_head_dim(self.head_dim)
            or not is_accelerator_device(q_flat.device)
            or self.dtype not in (torch.bfloat16, torch.float16)
            or self.num_tokens <= threshold
            or num_cand <= self.config.vct_min_sampled_keys
        ):
            self.read_counts["dense"] += 1
            return self._attend_dense_all(q_flat, softmax_scale).to(query.dtype).reshape(orig_shape)

        assert (
            k_special is not None
            and v_special is not None
            and k_cand is not None
            and v_cand is not None
        )
        self.read_counts["asap3r"] += 1
        q_hm = q_flat.permute(1, 0, 2).contiguous()
        step = self._vct_layer_step
        self._vct_layer_step += 1
        kmeans_iters = (
            4 if (step == 0 or not self.config.warm_start_kmeans) else (2 if step == 1 else 1)
        )
        init_c = self._warm_centroids if self.config.warm_start_kmeans else None

        out_flat, centroids_fp32 = attend_vct_asap3r(
            q_hm,
            k_special_hm=k_special,
            v_special_hm=v_special,
            k_cand_hm=k_cand,
            k_cand_s=k_cand_s,
            v_cand_hm=v_cand,
            v_cand_s=v_cand_s,
            patches_per_view=self.patches_per_view,
            view_ids=self.active_view_ids if self.active_category == "geometry" else None,
            budget_fraction=self.config.vct_budget,
            min_sampled_keys=self.config.vct_min_sampled_keys,
            softmax_scale=softmax_scale,
            generator=self._generator,
            init_centroids=init_c,
            kmeans_iters=kmeans_iters,
        )
        self._warm_centroids = centroids_fp32
        return out_flat.to(query.dtype).reshape(orig_shape)

    def clear(self) -> None:
        self._k_special_buf = None
        self._v_special_buf = None
        self._k_cand_buf = None
        self._k_cand_s_buf = None
        self._v_cand_buf = None
        self._v_cand_s_buf = None
        self._warm_centroids = None
        self.active_view_ids = None
        self.num_tokens = 0
        self.num_views = 0
        self._capacity_views = 0


class AcceleratedMemoryBackend:
    """Minimal accelerated single-GPU AAT execution backend for ``accelerated*`` presets."""

    def __init__(
        self,
        *,
        name: Literal["accelerated", "accelerated_w8a16_kv8"],
        model: Memor,
        config: InferenceConfig,
        accel_config: AcceleratedConfig,
        compute_dtype: torch.dtype,
        embedding_bank: EmbeddingBank | None = None,
        pending_raw_embeddings: Tensor | None = None,
        uses_w8a16: bool,
        uses_kv_int8: bool,
        folded_scales: int,
        used_host_residual: bool,
    ) -> None:
        self.name: ResolvedBackend = name
        self._model = model
        self._config = config
        self._accel_config = accel_config
        self._device = model.device
        self._compute_dtype = compute_dtype
        self._embedding_bank: EmbeddingBank | None = embedding_bank
        self._pending_raw_embeddings: Tensor | None = pending_raw_embeddings
        self._aat_cache: ProjectedKVCache | None = None
        self._aat_cache_budget_override: int | None = None
        self._uses_w8a16 = uses_w8a16
        self._uses_kv_int8 = uses_kv_int8
        self._folded_scales = folded_scales
        self._used_host_residual = used_host_residual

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
        backend_name: Literal["accelerated", "accelerated_w8a16_kv8"] = "accelerated",
        folded_scales: int = 0,
    ) -> AcceleratedMemoryBackend:
        """Build accelerated scene memory via wide-chunk bidirectional AAT (zero VCT projection)."""
        if model.training:
            model.eval()
        accel_config = config.resolve_accelerated_config(backend_name)
        uses_w8a16, uses_kv_int8 = config.resolve_quantization(backend_name)

        total_folded = int(folded_scales) + fold_model_weights(model)
        if uses_w8a16 and not has_w8a16_weights(model):
            quantize_model_weights(model)

        device = model.device
        num_views = memory_tokens.shape[0]
        total_tokens = num_views * tokens_per_view

        final_embeddings, used_host_residual = run_accelerated_bidirectional(
            model.consolidator,
            memory_tokens.reshape(1, total_tokens, model.config.embed_dim),
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            compute_dtype=compute_dtype,
            accel_config=accel_config,
            routing=config.routing,
        )

        # Defer EmbeddingBank construction until the first extend(); keep raw tokens un-clobbered.
        flat_final = final_embeddings.reshape(-1, model.config.embed_dim)
        retain_on_cpu = (
            device.type != "cpu"
            and not is_unified_memory_device(device)
            and (
                used_host_residual
                or backend_name == "accelerated_w8a16_kv8"
                or total_tokens > 262_144
            )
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
                        # Cast on GPU before synchronous D2H to halve PCIe traffic and avoid races.
                        part = part.to(dtype=config.embedding_dtype)
                    pending_raw[first:last].copy_(part, non_blocking=False)
            else:
                pending_raw = flat_final.to(dtype=config.embedding_dtype, copy=True)
        # Release the full-scene FP32 bidirectional AAT residual tensor immediately.
        del flat_final, final_embeddings

        return cls(
            name=backend_name,
            model=model,
            config=config,
            accel_config=accel_config,
            compute_dtype=compute_dtype,
            embedding_bank=None,
            pending_raw_embeddings=pending_raw,
            uses_w8a16=uses_w8a16,
            uses_kv_int8=uses_kv_int8,
            folded_scales=total_folded,
            used_host_residual=used_host_residual,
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

    @torch.no_grad()
    def _ensure_causal_cache(
        self,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
    ) -> ProjectedKVCache:
        """Lazily promote the 8-site AAT ``ProjectedKVCache`` on first ``extend()``."""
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
                query_chunk_tokens=self._accel_config.query_chunk_tokens,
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

    @torch.no_grad()
    def resize_aat_cache(self, budget_bytes: int) -> int:
        """Resize the lazy 8-site AAT projected-KV cache to ``budget_bytes`` (0 frees all pages)."""
        budget = _validate_cache_budget_bytes(budget_bytes)
        self._aat_cache_budget_override = budget
        if self._aat_cache is not None:
            return self._aat_cache.resize(budget)
        return 0

    def statistics(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "quantize": self._config.quantize,
            "uses_w8a16": self._uses_w8a16,
            "uses_kv_int8": self._uses_kv_int8,
            "folded_scales": self._folded_scales,
            "has_causal_cache": self.has_causal_cache,
            "used_host_residual": self._used_host_residual,
            "total_memory_tokens": self.total_memory_tokens,
            "aat_cache_capacity": 0 if self._aat_cache is None else int(self._aat_cache.capacity),
            "aat_cache_bytes": (
                0
                if self._aat_cache is None
                else int(self._aat_cache.capacity * self._aat_cache.item_bytes)
            ),
        }

    def close(self) -> None:
        self._pending_raw_embeddings = None
        self._embedding_bank = None
        self._aat_cache = None
        self._aat_cache_budget_override = None
