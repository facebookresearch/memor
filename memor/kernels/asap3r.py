# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Clustered importance-sampled VCT cross-attention (building on ASAP3R, https://asap3r.github.io/).

Memor's decoupled monocular VCT decoder queries start from pre-AAT encoder
features, so view ``v``'s queries depend on view ``v``'s own ``P`` re-encoded
AAT patch keys for pixel-aligned depth and ray geometry, plus global special
(CLS) tokens for scene context. ``attend_vct_asap3r`` therefore computes an
exact batched intra-view + special-token resident seed ``(out_res, lse_res)``
over ``K_self(v) ⊔ K_exact`` and applies water-filled PPS importance sampling
with consistent Horvitz-Thompson ratio tail correction strictly to cross-view
patch keys (``kv_view != q_view``). Both BF16/FP16 and symmetric per-token
``int8`` (``KV-INT8``) candidate banks are supported, with an exact streamed
dense fallback for CPU, FP32, or unsupported head dimensions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from memor._device import (
    device_context,
    device_multiprocessor_count,
    is_accelerator_device,
    triton_num_stages,
)

from .attention import combine_attention_outputs, dense_attention_with_lse
from .quantization import (
    dequantize_kv_per_token_int8,
    quantize_kv_per_token_int8,
    triton_is_usable,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

LOG2E = 1.4426950408889634
MIN_DIVISOR = 1e-30
MASKED_MAX = -1e30

QUERIES_PER_CLUSTER = 164
MAX_CLUSTERS = 800
MIN_CLUSTER_SIZE = 2
MIN_BUDGET = 2
SEEDING_ROUNDS = 4
SEEDING_POOL_PER_CLUSTER = 64
SUBSAMPLE_SIZE = 4096
START_MARGIN = 1e-6
GUMBEL_MARGIN = 1e-6
PROBABILITY_BITS = 24
SAFETY_SLOTS = 2
MIN_REMAINING_BUDGET = 1.0
MAX_STEP_SCALE = 2.0**60
PROGRAMS_PER_SM = 4
MIN_BUDGET_PER_SPLIT = 2

ROW_BLOCK = 64
MEASURE_KEY_BLOCK = 128
SAMPLE_KEY_BLOCK = 32
SAMPLED_KEY_ALIGN = 128
NUM_WARPS = 4
_DEFAULT_DENSE_SLICE_TOKENS = 131_072


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def supports_asap3r_head_dim(head_dim: int) -> bool:
    """Return whether ``head_dim`` is a power of two supported by the Triton kernels."""
    return (head_dim & (head_dim - 1) == 0) and 16 <= head_dim <= 128


@dataclass(frozen=True)
class SamplingLayout:
    num_heads: int
    num_clusters: int
    num_keys: int
    num_splits: int
    split_keys: int
    budget: int

    @property
    def num_rows(self) -> int:
        return self.num_heads * self.num_clusters

    @property
    def grid(self) -> tuple[int, int, int]:
        return (self.num_heads, _cdiv(self.num_clusters, ROW_BLOCK), self.num_splits)


@dataclass(frozen=True)
class TailRatioCorrection:
    mass_gap: Tensor
    value_gap: Tensor
    sample_mass: Tensor


@dataclass(frozen=True)
class ASAP3RPlan:
    key_index: Tensor
    log_weight: Tensor
    key_count: Tensor
    correction: TailRatioCorrection
    assignment: Tensor
    num_clusters: int
    max_keys: int


def count_query_clusters(num_queries: int) -> int:
    return max(
        1,
        min(
            MAX_CLUSTERS,
            round(num_queries / QUERIES_PER_CLUSTER),
            max(1, num_queries // MIN_CLUSTER_SIZE),
        ),
    )


if _HAS_TRITON:
    KERNEL_LOG2E = tl.constexpr(LOG2E)
    KERNEL_MASKED_MAX = tl.constexpr(MASKED_MAX)
    KERNEL_PROBABILITY_BITS = tl.constexpr(PROBABILITY_BITS)
    KERNEL_PROBABILITY_ONE = tl.constexpr(float(2**PROBABILITY_BITS))
    KERNEL_FRACTION_MASK = tl.constexpr(2**PROBABILITY_BITS - 1)

    @triton.jit
    def _assign_clusters_kernel(
        Q,
        CENTROIDS,
        HALF_NORMS,
        ASSIGNMENT,
        BEST,
        SUMS,
        SIZES,
        stride_qh: tl.int64,
        stride_qn: tl.int64,
        N,
        G,
        BLOCK_QUERIES: tl.constexpr,
        BLOCK_CLUSTERS: tl.constexpr,
        D: tl.constexpr,
        HAS_SUMS: tl.constexpr,
        STORE_ASSIGNMENT: tl.constexpr,
        STORE_BEST: tl.constexpr,
    ):
        query_ids = tl.program_id(0) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        h = tl.program_id(1)
        h64 = h.to(tl.int64)
        is_query = query_ids < N
        dims = tl.arange(0, D)
        q = tl.load(
            Q + h64 * stride_qh + query_ids[:, None].to(tl.int64) * stride_qn + dims[None, :],
            mask=is_query[:, None],
            other=0.0,
        )
        best = tl.full([BLOCK_QUERIES], float("-inf"), tl.float32)
        best_cluster = tl.zeros([BLOCK_QUERIES], tl.int32)
        for first_cluster in range(0, G, BLOCK_CLUSTERS):
            cluster_ids = first_cluster + tl.arange(0, BLOCK_CLUSTERS)
            is_cluster = cluster_ids < G
            c_rows = h64 * G + cluster_ids.to(tl.int64)
            c = tl.load(
                CENTROIDS + c_rows[:, None] * D + dims[None, :],
                mask=is_cluster[:, None],
                other=0.0,
            )
            half_norm = tl.load(HALF_NORMS + c_rows, mask=is_cluster, other=float("inf"))
            scores = tl.dot(q, tl.trans(c)) - half_norm[None, :]
            block_best, block_idx = tl.max(scores, 1, return_indices=True)
            block_cluster = block_idx.to(tl.int32) + first_cluster
            is_better = block_best > best
            best = tl.where(is_better, block_best, best)
            best_cluster = tl.where(is_better, block_cluster, best_cluster)

        if STORE_ASSIGNMENT:
            tl.store(ASSIGNMENT + h64 * N + query_ids.to(tl.int64), best_cluster, mask=is_query)
        if STORE_BEST:
            tl.store(BEST + h64 * N + query_ids.to(tl.int64), best, mask=is_query)
        if HAS_SUMS:
            dest = (h64 * G + best_cluster.to(tl.int64)).to(tl.int64)
            tl.atomic_add(
                SUMS + dest[:, None] * D + dims[None, :],
                q.to(tl.float32),
                mask=is_query[:, None],
                sem="relaxed",
            )
            tl.atomic_add(
                SIZES + dest,
                tl.full([BLOCK_QUERIES], 1.0, tl.float32),
                mask=is_query,
                sem="relaxed",
            )

    @triton.jit
    def _measure_keys_bf16_kernel(
        CENTROIDS,
        K,
        THRESHOLD,
        CERTAIN,
        TAIL,
        stride_kh: tl.int64,
        stride_kn: tl.int64,
        clusters_per_head,
        num_keys,
        scale,
        split_keys,
        num_rows,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        D: tl.constexpr,
    ):
        h = tl.program_id(0)
        split = tl.program_id(2)
        clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        is_row = clusters < clusters_per_head
        rows = (h * clusters_per_head + tl.where(is_row, clusters, 0)).to(tl.int64)
        dims = tl.arange(0, D)
        c = tl.load(CENTROIDS + rows[:, None] * D + dims[None, :])
        threshold = tl.load(THRESHOLD + rows)
        key_base = K + h.to(tl.int64) * stride_kh
        certain = tl.zeros([BLOCK_ROWS], tl.float32)
        tail = tl.zeros([BLOCK_ROWS], tl.float32)
        key_end = tl.minimum(num_keys, (split + 1) * split_keys)
        for start in range(split * split_keys, key_end, BLOCK_KEYS):
            key_ids = start + tl.arange(0, BLOCK_KEYS)
            is_key = key_ids < key_end
            k = tl.load(
                key_base + key_ids[:, None].to(tl.int64) * stride_kn + dims[None, :],
                mask=is_key[:, None],
                other=0.0,
            )
            pi = tl.where(
                is_key[None, :],
                tl.minimum(
                    tl.exp2((tl.dot(c, tl.trans(k)) * scale - threshold[:, None]) * KERNEL_LOG2E),
                    1.0,
                ),
                0.0,
            )
            certain += tl.sum((pi >= 1.0).to(tl.float32), 1)
            tail += tl.sum(tl.where(pi < 1.0, pi, 0.0), 1)
        dest = split.to(tl.int64) * num_rows + rows
        tl.store(CERTAIN + dest, certain, mask=is_row)
        tl.store(TAIL + dest, tail, mask=is_row)

    @triton.jit
    def _measure_keys_kv8_kernel(
        C_Q,
        C_S,
        K_Q,
        K_S,
        THRESHOLD,
        CERTAIN,
        TAIL,
        stride_kh: tl.int64,
        stride_kn: tl.int64,
        stride_ksh: tl.int64,
        clusters_per_head,
        num_keys,
        scale,
        split_keys,
        num_rows,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        D: tl.constexpr,
    ):
        h = tl.program_id(0)
        split = tl.program_id(2)
        clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        is_row = clusters < clusters_per_head
        rows = (h * clusters_per_head + tl.where(is_row, clusters, 0)).to(tl.int64)
        dims = tl.arange(0, D)
        cq = tl.load(C_Q + rows[:, None] * D + dims[None, :])
        cs = tl.load(C_S + rows).to(tl.float32) * scale
        threshold = tl.load(THRESHOLD + rows)
        key_base = K_Q + h.to(tl.int64) * stride_kh
        ks_base = K_S + h.to(tl.int64) * stride_ksh
        certain = tl.zeros([BLOCK_ROWS], tl.float32)
        tail = tl.zeros([BLOCK_ROWS], tl.float32)
        key_end = tl.minimum(num_keys, (split + 1) * split_keys)
        for start in range(split * split_keys, key_end, BLOCK_KEYS):
            key_ids = start + tl.arange(0, BLOCK_KEYS)
            is_key = key_ids < key_end
            kq = tl.load(
                key_base + key_ids[:, None].to(tl.int64) * stride_kn + dims[None, :],
                mask=is_key[:, None],
                other=0,
            )
            ks = tl.load(ks_base + key_ids.to(tl.int64), mask=is_key, other=0.0).to(tl.float32)
            scores = tl.dot(cq, tl.trans(kq)).to(tl.float32) * (cs[:, None] * ks[None, :])
            pi = tl.where(
                is_key[None, :],
                tl.minimum(tl.exp2((scores - threshold[:, None]) * KERNEL_LOG2E), 1.0),
                0.0,
            )
            certain += tl.sum((pi >= 1.0).to(tl.float32), 1)
            tail += tl.sum(tl.where(pi < 1.0, pi, 0.0), 1)
        dest = split.to(tl.int64) * num_rows + rows
        tl.store(CERTAIN + dest, certain, mask=is_row)
        tl.store(TAIL + dest, tail, mask=is_row)

    @triton.jit
    def _sample_keys_bf16_kernel(
        CENTROIDS,
        K,
        V,
        THRESHOLD,
        START_OFFSET,
        KEY_INDEX,
        LOG_WEIGHT,
        REGION_START,
        REGION_END,
        MASS_GAP,
        VALUE_GAP,
        SAMPLE_MASS,
        stride_kh: tl.int64,
        stride_kn: tl.int64,
        stride_vh: tl.int64,
        stride_vn: tl.int64,
        clusters_per_head,
        num_keys,
        max_keys,
        scale,
        split_keys,
        num_rows,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        D: tl.constexpr,
    ):
        h = tl.program_id(0)
        split = tl.program_id(2)
        clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        is_row = clusters < clusters_per_head
        rows = (h * clusters_per_head + tl.where(is_row, clusters, 0)).to(tl.int64)
        dims = tl.arange(0, D)
        c = tl.load(CENTROIDS + rows[:, None] * D + dims[None, :])
        threshold = tl.load(THRESHOLD + rows)
        start_fixed = (tl.load(START_OFFSET + rows) * KERNEL_PROBABILITY_ONE).to(tl.int32)
        dest = split.to(tl.int64) * num_rows + rows
        carry = tl.load(REGION_START + dest).to(tl.int32)
        fraction = tl.zeros([BLOCK_ROWS], tl.int32)
        region_end = tl.load(REGION_END + dest)
        key_base = K + h.to(tl.int64) * stride_kh
        value_base = V + h.to(tl.int64) * stride_vh
        slot_base = rows * max_keys
        key_end = tl.minimum(num_keys, (split + 1) * split_keys)
        mass_gap = tl.zeros([BLOCK_ROWS], tl.float32)
        value_gap = tl.zeros([BLOCK_ROWS, D], tl.float32)
        sample_mass = tl.zeros([BLOCK_ROWS], tl.float32)
        for start in range(split * split_keys, key_end, BLOCK_KEYS):
            key_ids = start + tl.arange(0, BLOCK_KEYS)
            is_key = key_ids < key_end
            k = tl.load(
                key_base + key_ids[:, None].to(tl.int64) * stride_kn + dims[None, :],
                mask=is_key[:, None],
                other=0.0,
            )
            pi = tl.where(
                is_key[None, :],
                tl.minimum(
                    tl.exp2((tl.dot(c, tl.trans(k)) * scale - threshold[:, None]) * KERNEL_LOG2E),
                    1.0,
                ),
                0.0,
            )
            pi_fixed = (pi * KERNEL_PROBABILITY_ONE + 0.5).to(tl.int32)
            shifted = fraction[:, None] + tl.cumsum(pi_fixed, 1) - start_fixed[:, None]
            hits_through = shifted >> KERNEL_PROBABILITY_BITS
            hits_before = (shifted - pi_fixed) >> KERNEL_PROBABILITY_BITS
            slot = carry[:, None] + hits_through
            is_hit = (
                (hits_through > hits_before)
                & (pi > 0)
                & (slot < region_end[:, None])
                & (slot < max_keys)
                & (slot >= 0)
                & is_row[:, None]
            )
            tl.store(
                KEY_INDEX + slot_base[:, None] + slot,
                key_ids[None, :].to(tl.int32) + tl.zeros([BLOCK_ROWS, BLOCK_KEYS], tl.int32),
                mask=is_hit,
            )
            tl.store(LOG_WEIGHT + slot_base[:, None] + slot, pi, mask=is_hit)
            block_sum = fraction + tl.sum(pi_fixed, 1)
            carry = carry + (block_sum >> KERNEL_PROBABILITY_BITS)
            fraction = block_sum & KERNEL_FRACTION_MASK
            is_tail = (pi < 1.0) & is_key[None, :] & is_row[:, None]
            gap = tl.where(is_tail, pi - is_hit.to(tl.float32), 0.0)
            mass_gap += tl.sum(gap, 1)
            sample_mass += tl.sum((is_tail & is_hit).to(tl.float32), 1)
            values = tl.load(
                value_base + key_ids[:, None].to(tl.int64) * stride_vn + dims[None, :],
                mask=is_key[:, None],
                other=0.0,
            )
            gap_high = gap.to(values.dtype)
            block_v_gap = tl.dot(gap_high, values)
            value_gap += tl.dot(
                (gap - gap_high.to(tl.float32)).to(values.dtype), values, block_v_gap
            )
        tl.store(MASS_GAP + dest, mass_gap, mask=is_row)
        tl.store(VALUE_GAP + dest[:, None] * D + dims[None, :], value_gap, mask=is_row[:, None])
        tl.store(SAMPLE_MASS + dest, sample_mass, mask=is_row)

    @triton.jit
    def _sample_keys_kv8_kernel(
        C_Q,
        C_S,
        K_Q,
        K_S,
        V_Q,
        V_S,
        THRESHOLD,
        START_OFFSET,
        KEY_INDEX,
        LOG_WEIGHT,
        REGION_START,
        REGION_END,
        MASS_GAP,
        VALUE_GAP,
        SAMPLE_MASS,
        stride_kh: tl.int64,
        stride_kn: tl.int64,
        stride_ksh: tl.int64,
        stride_vh: tl.int64,
        stride_vn: tl.int64,
        stride_vsh: tl.int64,
        clusters_per_head,
        num_keys,
        max_keys,
        scale,
        split_keys,
        num_rows,
        USE_FP16: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        D: tl.constexpr,
    ):
        h = tl.program_id(0)
        split = tl.program_id(2)
        clusters = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        is_row = clusters < clusters_per_head
        rows = (h * clusters_per_head + tl.where(is_row, clusters, 0)).to(tl.int64)
        dims = tl.arange(0, D)
        cq = tl.load(C_Q + rows[:, None] * D + dims[None, :])
        cs = tl.load(C_S + rows).to(tl.float32) * scale
        threshold = tl.load(THRESHOLD + rows)
        start_fixed = (tl.load(START_OFFSET + rows) * KERNEL_PROBABILITY_ONE).to(tl.int32)
        dest = split.to(tl.int64) * num_rows + rows
        carry = tl.load(REGION_START + dest).to(tl.int32)
        fraction = tl.zeros([BLOCK_ROWS], tl.int32)
        region_end = tl.load(REGION_END + dest)
        key_base = K_Q + h.to(tl.int64) * stride_kh
        ks_base = K_S + h.to(tl.int64) * stride_ksh
        val_base = V_Q + h.to(tl.int64) * stride_vh
        vs_base = V_S + h.to(tl.int64) * stride_vsh
        slot_base = rows * max_keys
        key_end = tl.minimum(num_keys, (split + 1) * split_keys)
        mass_gap = tl.zeros([BLOCK_ROWS], tl.float32)
        value_gap = tl.zeros([BLOCK_ROWS, D], tl.float32)
        sample_mass = tl.zeros([BLOCK_ROWS], tl.float32)
        v_dtype = tl.float16 if USE_FP16 else tl.bfloat16
        for start in range(split * split_keys, key_end, BLOCK_KEYS):
            key_ids = start + tl.arange(0, BLOCK_KEYS)
            is_key = key_ids < key_end
            kq = tl.load(
                key_base + key_ids[:, None].to(tl.int64) * stride_kn + dims[None, :],
                mask=is_key[:, None],
                other=0,
            )
            ks = tl.load(ks_base + key_ids.to(tl.int64), mask=is_key, other=0.0).to(tl.float32)
            scores = tl.dot(cq, tl.trans(kq)).to(tl.float32) * (cs[:, None] * ks[None, :])
            pi = tl.where(
                is_key[None, :],
                tl.minimum(tl.exp2((scores - threshold[:, None]) * KERNEL_LOG2E), 1.0),
                0.0,
            )
            pi_fixed = (pi * KERNEL_PROBABILITY_ONE + 0.5).to(tl.int32)
            shifted = fraction[:, None] + tl.cumsum(pi_fixed, 1) - start_fixed[:, None]
            hits_through = shifted >> KERNEL_PROBABILITY_BITS
            hits_before = (shifted - pi_fixed) >> KERNEL_PROBABILITY_BITS
            slot = carry[:, None] + hits_through
            is_hit = (
                (hits_through > hits_before)
                & (pi > 0)
                & (slot < region_end[:, None])
                & (slot < max_keys)
                & (slot >= 0)
                & is_row[:, None]
            )
            tl.store(
                KEY_INDEX + slot_base[:, None] + slot,
                key_ids[None, :].to(tl.int32) + tl.zeros([BLOCK_ROWS, BLOCK_KEYS], tl.int32),
                mask=is_hit,
            )
            tl.store(LOG_WEIGHT + slot_base[:, None] + slot, pi, mask=is_hit)
            block_sum = fraction + tl.sum(pi_fixed, 1)
            carry = carry + (block_sum >> KERNEL_PROBABILITY_BITS)
            fraction = block_sum & KERNEL_FRACTION_MASK
            is_tail = (pi < 1.0) & is_key[None, :] & is_row[:, None]
            gap = tl.where(is_tail, pi - is_hit.to(tl.float32), 0.0)
            mass_gap += tl.sum(gap, 1)
            sample_mass += tl.sum((is_tail & is_hit).to(tl.float32), 1)
            vq = tl.load(
                val_base + key_ids[:, None].to(tl.int64) * stride_vn + dims[None, :],
                mask=is_key[:, None],
                other=0,
            ).to(tl.float32)
            vs = tl.load(vs_base + key_ids.to(tl.int64), mask=is_key, other=0.0).to(tl.float32)
            values = (vq * vs[:, None]).to(v_dtype)
            gap_high = gap.to(v_dtype)
            block_v_gap = tl.dot(gap_high, values)
            value_gap += tl.dot((gap - gap_high.to(tl.float32)).to(v_dtype), values, block_v_gap)
        tl.store(MASS_GAP + dest, mass_gap, mask=is_row)
        tl.store(VALUE_GAP + dest[:, None] * D + dims[None, :], value_gap, mask=is_row[:, None])
        tl.store(SAMPLE_MASS + dest, sample_mass, mask=is_row)

    @triton.jit
    def _compact_slots_kernel(
        RAW_KEY_INDEX,
        RAW_PI,
        RAW_KEY_COUNT,
        OUT_KEY_INDEX,
        OUT_LOG_WEIGHT,
        OUT_KEY_COUNT,
        max_keys,
        BLOCK_SLOTS: tl.constexpr,
    ):
        row = tl.program_id(0)
        raw_end = tl.load(RAW_KEY_COUNT + row)
        base = row.to(tl.int64) * max_keys
        write_pos = 0
        cols = tl.arange(0, BLOCK_SLOTS)
        for start in range(0, raw_end, BLOCK_SLOTS):
            slots = start + cols
            in_range = slots < raw_end
            pi = tl.load(RAW_PI + base + slots, mask=in_range, other=float("inf"))
            valid = in_range & (pi < float("inf"))
            ki = tl.load(RAW_KEY_INDEX + base + slots, mask=valid, other=0)
            v_int = valid.to(tl.int32)
            dst_offset = write_pos + tl.cumsum(v_int, 0) - v_int
            tl.store(OUT_KEY_INDEX + base + dst_offset, ki, mask=valid)
            tl.store(OUT_LOG_WEIGHT + base + dst_offset, -tl.log2(pi), mask=valid)
            write_pos += tl.sum(v_int, 0)
        tl.store(OUT_KEY_COUNT + row, write_pos)
        for start in range((write_pos // BLOCK_SLOTS) * BLOCK_SLOTS, max_keys, BLOCK_SLOTS):
            slots = start + cols
            need_pad = (slots >= write_pos) & (slots < max_keys)
            tl.store(OUT_KEY_INDEX + base + slots, 0, mask=need_pad)
            tl.store(OUT_LOG_WEIGHT + base + slots, float("-inf"), mask=need_pad)

    @triton.jit
    def _build_tiles_kernel(
        ORDER,
        SIZES,
        QUERY_OFFSETS,
        TILE_OFFSETS,
        TILE_ROW,
        TILE_QUERIES,
        M,
        rows,
        total_queries,
        QUERY_TILE: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= rows:
            return
        sz = tl.load(SIZES + row)
        if sz <= 0:
            return
        q_off = tl.load(QUERY_OFFSETS + row).to(tl.int64)
        t_start = tl.load(TILE_OFFSETS + row)
        t_end = tl.load(TILE_OFFSETS + row + 1)
        cols = tl.arange(0, QUERY_TILE)
        for t in range(0, t_end - t_start):
            tile_idx = t_start + t
            tl.store(TILE_ROW + tile_idx, row)
            rank = tl.minimum(t * QUERY_TILE + cols, sz - 1).to(tl.int64)
            flat_idx = tl.minimum(q_off + rank, total_queries - 1)
            q_id = tl.load(ORDER + flat_idx) % M
            tl.store(TILE_QUERIES + tile_idx.to(tl.int64) * QUERY_TILE + cols, q_id.to(tl.int32))

    @triton.jit
    def _attend_sampled_resident_bf16_kernel(
        Q,
        K,
        V,
        OUT,
        KEY_INDEX,
        LOG_WEIGHT,
        KEY_COUNT,
        TILE_ROW,
        TILE_QUERIES,
        NUM_TILES,
        RES_OUT,
        RES_LOG2_LSE,
        Q_VIEW_IDS,
        MASS_GAP,
        VALUE_GAP,
        SAMPLE_MASS,
        stride_qh: tl.int64,
        stride_qn: tl.int64,
        stride_kh: tl.int64,
        stride_kn: tl.int64,
        stride_vh: tl.int64,
        stride_vn: tl.int64,
        stride_roh: tl.int64,
        stride_ron: tl.int64,
        stride_oh: tl.int64,
        stride_on: tl.int64,
        M,
        G,
        max_keys,
        patches_per_view,
        scale_log2,
        HAS_SELF_RESIDENT: tl.constexpr,
        BLOCK_QUERIES: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        D: tl.constexpr,
    ):
        tile = tl.program_id(0)
        if tile >= tl.load(NUM_TILES):
            return
        row = tl.load(TILE_ROW + tile)
        h = (row // G).to(tl.int64)
        dims = tl.arange(0, D)
        q_ids = tl.load(
            TILE_QUERIES + tile.to(tl.int64) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        ).to(tl.int64)
        q = tl.load(Q + h * stride_qh + q_ids[:, None] * stride_qn + dims[None, :])
        q_view = (
            tl.load(Q_VIEW_IDS + q_ids)
            if HAS_SELF_RESIDENT
            else tl.zeros([BLOCK_QUERIES], tl.int32)
        )

        running_max = tl.load(RES_LOG2_LSE + h * M + q_ids)
        has_res = running_max > KERNEL_MASKED_MAX
        running_sum = tl.where(has_res, 1.0, 0.0).to(tl.float32)
        accumulator = tl.where(
            has_res[:, None],
            tl.load(RES_OUT + h * stride_roh + q_ids[:, None] * stride_ron + dims[None, :]).to(
                tl.float32
            ),
            0.0,
        )
        tail_mass = tl.zeros([BLOCK_QUERIES], tl.float32)

        key_base = K + h * stride_kh
        value_base = V + h * stride_vh
        slot_base = row.to(tl.int64) * max_keys
        key_cnt = tl.load(KEY_COUNT + row)

        for start in range(0, key_cnt, BLOCK_KEYS):
            slots = start + tl.arange(0, BLOCK_KEYS)
            valid_slot = slots < key_cnt
            key_ids = tl.load(KEY_INDEX + slot_base + slots, mask=valid_slot, other=0)
            key_ids64 = key_ids.to(tl.int64)
            k = tl.load(
                key_base + key_ids64[:, None] * stride_kn + dims[None, :],
                mask=valid_slot[:, None],
                other=0.0,
            )
            log_w = tl.load(LOG_WEIGHT + slot_base + slots, mask=valid_slot, other=float("-inf"))
            scores = tl.dot(q, tl.trans(k)) * scale_log2 + log_w[None, :]
            if HAS_SELF_RESIDENT:
                kv_view = key_ids // patches_per_view
                keep = valid_slot[None, :] & (kv_view[None, :] != q_view[:, None])
            else:
                keep = valid_slot[None, :]
            scores = tl.where(keep, scores, float("-inf"))
            v = tl.load(
                value_base + key_ids64[:, None] * stride_vn + dims[None, :],
                mask=valid_slot[:, None],
                other=0.0,
            )
            new_max = tl.maximum(running_max, tl.max(scores, 1))
            new_max = tl.where(new_max == float("-inf"), KERNEL_MASKED_MAX, new_max)
            rescale = tl.exp2(running_max - new_max)
            accumulator = accumulator * rescale[:, None]
            running_sum = running_sum * rescale
            running_max = new_max
            probs = tl.where(keep, tl.exp2(scores - running_max[:, None]), 0.0)
            running_sum = running_sum + tl.sum(probs, 1)
            tail_mass = tail_mass * rescale + tl.sum(tl.where(log_w[None, :] > 0.0, probs, 0.0), 1)
            accumulator = tl.dot(probs.to(v.dtype), v, accumulator)

        sample_mass = tl.load(SAMPLE_MASS + row)
        ratio = tl.where(sample_mass > 0, tail_mass / sample_mass, 0.0)
        accumulator += ratio[:, None] * tl.load(VALUE_GAP + row.to(tl.int64) * D + dims)[None, :]
        running_sum += ratio * tl.load(MASS_GAP + row)
        out = accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None]
        tl.store(
            OUT + h * stride_oh + q_ids[:, None] * stride_on + dims[None, :],
            out.to(OUT.dtype.element_ty),
        )

    @triton.jit
    def _attend_sampled_resident_kv8_kernel(
        Q_Q,
        Q_S,
        K_Q,
        K_S,
        V_Q,
        V_S,
        OUT,
        KEY_INDEX,
        LOG_WEIGHT,
        KEY_COUNT,
        TILE_ROW,
        TILE_QUERIES,
        NUM_TILES,
        RES_OUT,
        RES_LOG2_LSE,
        Q_VIEW_IDS,
        MASS_GAP,
        VALUE_GAP,
        SAMPLE_MASS,
        stride_qh: tl.int64,
        stride_qn: tl.int64,
        stride_qsh: tl.int64,
        stride_kh: tl.int64,
        stride_kn: tl.int64,
        stride_ksh: tl.int64,
        stride_vh: tl.int64,
        stride_vn: tl.int64,
        stride_vsh: tl.int64,
        stride_roh: tl.int64,
        stride_ron: tl.int64,
        stride_oh: tl.int64,
        stride_on: tl.int64,
        M,
        G,
        max_keys,
        patches_per_view,
        scale_log2,
        HAS_SELF_RESIDENT: tl.constexpr,
        USE_FP16: tl.constexpr,
        BLOCK_QUERIES: tl.constexpr,
        BLOCK_KEYS: tl.constexpr,
        D: tl.constexpr,
    ):
        tile = tl.program_id(0)
        if tile >= tl.load(NUM_TILES):
            return
        row = tl.load(TILE_ROW + tile)
        h = (row // G).to(tl.int64)
        dims = tl.arange(0, D)
        q_ids = tl.load(
            TILE_QUERIES + tile.to(tl.int64) * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
        ).to(tl.int64)
        qq = tl.load(Q_Q + h * stride_qh + q_ids[:, None] * stride_qn + dims[None, :])
        qs = tl.load(Q_S + h * stride_qsh + q_ids).to(tl.float32) * scale_log2
        q_view = (
            tl.load(Q_VIEW_IDS + q_ids)
            if HAS_SELF_RESIDENT
            else tl.zeros([BLOCK_QUERIES], tl.int32)
        )

        running_max = tl.load(RES_LOG2_LSE + h * M + q_ids)
        has_res = running_max > KERNEL_MASKED_MAX
        running_sum = tl.where(has_res, 1.0, 0.0).to(tl.float32)
        accumulator = tl.where(
            has_res[:, None],
            tl.load(RES_OUT + h * stride_roh + q_ids[:, None] * stride_ron + dims[None, :]).to(
                tl.float32
            ),
            0.0,
        )
        tail_mass = tl.zeros([BLOCK_QUERIES], tl.float32)

        key_base = K_Q + h * stride_kh
        ks_base = K_S + h * stride_ksh
        val_base = V_Q + h * stride_vh
        vs_base = V_S + h * stride_vsh
        slot_base = row.to(tl.int64) * max_keys
        key_cnt = tl.load(KEY_COUNT + row)
        v_dtype = tl.float16 if USE_FP16 else tl.bfloat16

        for start in range(0, key_cnt, BLOCK_KEYS):
            slots = start + tl.arange(0, BLOCK_KEYS)
            valid_slot = slots < key_cnt
            key_ids = tl.load(KEY_INDEX + slot_base + slots, mask=valid_slot, other=0)
            key_ids64 = key_ids.to(tl.int64)
            kq = tl.load(
                key_base + key_ids64[:, None] * stride_kn + dims[None, :],
                mask=valid_slot[:, None],
                other=0,
            )
            ks = tl.load(ks_base + key_ids64, mask=valid_slot, other=0.0).to(tl.float32)
            log_w = tl.load(LOG_WEIGHT + slot_base + slots, mask=valid_slot, other=float("-inf"))
            scores = (
                tl.dot(qq, tl.trans(kq)).to(tl.float32) * (qs[:, None] * ks[None, :])
                + log_w[None, :]
            )
            if HAS_SELF_RESIDENT:
                kv_view = key_ids // patches_per_view
                keep = valid_slot[None, :] & (kv_view[None, :] != q_view[:, None])
            else:
                keep = valid_slot[None, :]
            scores = tl.where(keep, scores, float("-inf"))
            vq = tl.load(
                val_base + key_ids64[:, None] * stride_vn + dims[None, :],
                mask=valid_slot[:, None],
                other=0,
            )
            vs = tl.load(vs_base + key_ids64, mask=valid_slot, other=0.0).to(tl.float32)
            new_max = tl.maximum(running_max, tl.max(scores, 1))
            new_max = tl.where(new_max == float("-inf"), KERNEL_MASKED_MAX, new_max)
            rescale = tl.exp2(running_max - new_max)
            accumulator = accumulator * rescale[:, None]
            running_sum = running_sum * rescale
            running_max = new_max
            probs = tl.where(keep, tl.exp2(scores - running_max[:, None]), 0.0)
            running_sum = running_sum + tl.sum(probs, 1)
            tail_mass = tail_mass * rescale + tl.sum(tl.where(log_w[None, :] > 0.0, probs, 0.0), 1)
            # Avoid materializing an FP32 [BLOCK_KEYS, D] value tile in registers (which spills
            # heavily on SM80). Every int8 in [-127, 127] converts exactly to BF16 and FP16.
            if USE_FP16:
                v = vq.to(v_dtype) * vs.to(v_dtype)[:, None]
                accumulator = tl.dot(probs.to(v_dtype), v, accumulator)
            else:
                accumulator = tl.dot((probs * vs[None, :]).to(v_dtype), vq.to(v_dtype), accumulator)

        sample_mass = tl.load(SAMPLE_MASS + row)
        ratio = tl.where(sample_mass > 0, tail_mass / sample_mass, 0.0)
        accumulator += ratio[:, None] * tl.load(VALUE_GAP + row.to(tl.int64) * D + dims)[None, :]
        running_sum += ratio * tl.load(MASS_GAP + row)
        out = accumulator / tl.where(running_sum > 0, running_sum, 1.0)[:, None]
        tl.store(
            OUT + h * stride_oh + q_ids[:, None] * stride_on + dims[None, :],
            out.to(OUT.dtype.element_ty),
        )


def _dense_attn_with_lse(
    q_bthd: Tensor,
    k_bshd: Tensor,
    v_bshd: Tensor,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    """Run standalone dense attention returning ``(out [B, T, H, D] fp32, lse [B, H, T] fp32)``."""
    out, lse = dense_attention_with_lse(q_bthd, k_bshd, v_bshd, scale=softmax_scale)
    return out.float(), lse.float()


@torch.no_grad()
def streamed_dense_vct_attention(
    q_flat: Tensor,
    *,
    k_special_hm: Tensor,
    v_special_hm: Tensor,
    k_cand_hm: Tensor,
    v_cand_hm: Tensor,
    k_cand_s: Tensor | None,
    v_cand_s: Tensor | None,
    softmax_scale: float,
    slice_tokens: int = _DEFAULT_DENSE_SLICE_TOKENS,
) -> Tensor:
    """Exact dense attention over ``[k_special ; k_cand]`` streamed in bounded slices.

    Args:
        q_flat: ``(M, H, D)`` queries in compute dtype.
        k_special_hm, v_special_hm: ``(H, N_spec, D)`` exact special-token K/V.
        k_cand_hm, v_cand_hm: ``(H, N_cand, D)`` candidate patch K/V (compute dtype or ``int8``).
        k_cand_s, v_cand_s: Optional ``(H, N_cand)`` FP16 scales when ``k_cand_hm`` is ``int8``.
        softmax_scale: Attention softmax scale.
        slice_tokens: Maximum candidate tokens processed per dense slice.

    Returns:
        ``(M, H, D)`` attended output in ``q_flat.dtype``.
    """
    if q_flat.shape[0] == 0:
        return torch.empty_like(q_flat)
    if k_special_hm.shape[1] == 0 and k_cand_hm.shape[1] == 0:
        return torch.zeros_like(q_flat)

    compute_dtype = q_flat.dtype
    q_bthd = q_flat.unsqueeze(0)
    acc_out: Tensor | None = None
    acc_lse: Tensor | None = None

    if k_special_hm.shape[1] > 0:
        k_sp = k_special_hm.permute(1, 0, 2).unsqueeze(0)
        v_sp = v_special_hm.permute(1, 0, 2).unsqueeze(0)
        acc_out, acc_lse = _dense_attn_with_lse(q_bthd, k_sp, v_sp, softmax_scale)

    total_cand = k_cand_hm.shape[1]
    for start in range(0, total_cand, slice_tokens):
        stop = min(start + slice_tokens, total_cand)
        if k_cand_s is not None and v_cand_s is not None:
            k_part = (
                dequantize_kv_per_token_int8(
                    k_cand_hm[:, start:stop], k_cand_s[:, start:stop], compute_dtype
                )
                .permute(1, 0, 2)
                .unsqueeze(0)
            )
            v_part = (
                dequantize_kv_per_token_int8(
                    v_cand_hm[:, start:stop], v_cand_s[:, start:stop], compute_dtype
                )
                .permute(1, 0, 2)
                .unsqueeze(0)
            )
        else:
            # Non-contiguous [1, S, H, D] view with stride(-1) == 1: zero-copy into dense attention.
            k_part = k_cand_hm[:, start:stop].permute(1, 0, 2).unsqueeze(0)
            v_part = v_cand_hm[:, start:stop].permute(1, 0, 2).unsqueeze(0)
        part_out, part_lse = _dense_attn_with_lse(q_bthd, k_part, v_part, softmax_scale)
        if acc_out is None:
            acc_out, acc_lse = part_out, part_lse
        else:
            assert acc_lse is not None
            acc_out, acc_lse = combine_attention_outputs(acc_out, acc_lse, part_out, part_lse)
        del k_part, v_part, part_out, part_lse

    assert acc_out is not None
    return acc_out[0].to(compute_dtype)


def _assign_to_centroids(
    queries: Tensor,
    centroids: Tensor,
    *,
    has_sums: bool,
    need_assignment: bool,
    need_best: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    num_heads, num_queries, head_dim = queries.shape
    num_clusters = centroids.shape[1]
    dummy = queries
    assignment = (
        torch.empty(num_heads, num_queries, device=queries.device, dtype=torch.int32)
        if need_assignment
        else None
    )
    best = (
        torch.empty(num_heads, num_queries, device=queries.device, dtype=torch.float32)
        if need_best
        else None
    )
    sums = (
        torch.zeros(num_heads * num_clusters, head_dim, device=queries.device, dtype=torch.float32)
        if has_sums
        else None
    )
    sizes = (
        torch.zeros(num_heads * num_clusters, device=queries.device, dtype=torch.float32)
        if has_sums
        else None
    )
    rounded = centroids.to(queries.dtype).reshape(num_heads * num_clusters, head_dim).contiguous()
    half_norms = (0.5 * (rounded.float() ** 2).sum(-1)).contiguous()
    block_clusters = 128 if (num_queries >= 262_144 and num_clusters >= 128) else 64
    with device_context(queries.device):
        _assign_clusters_kernel[(_cdiv(num_queries, 128), num_heads)](
            queries,
            rounded,
            half_norms,
            assignment if assignment is not None else dummy,
            best if best is not None else dummy,
            sums if sums is not None else dummy,
            sizes if sizes is not None else dummy,
            queries.stride(0),
            queries.stride(1),
            num_queries,
            num_clusters,
            BLOCK_QUERIES=128,
            BLOCK_CLUSTERS=block_clusters,
            D=head_dim,
            HAS_SUMS=has_sums,
            STORE_ASSIGNMENT=need_assignment,
            STORE_BEST=need_best,
            num_warps=NUM_WARPS,
            num_stages=2,
        )
    return assignment, best, sums, sizes


def _seed_centroids_d2(queries: Tensor, num_clusters: int, generator: torch.Generator) -> Tensor:
    num_heads, num_queries, head_dim = queries.shape
    pool_size = min(num_queries, SEEDING_POOL_PER_CLUSTER * num_clusters)
    pool_idx = torch.randperm(num_queries, device=queries.device, generator=generator)[:pool_size]
    pool = queries.index_select(1, pool_idx)
    rounds = min(SEEDING_ROUNDS, num_clusters)
    batch_sizes = [num_clusters // rounds + (idx < num_clusters % rounds) for idx in range(rounds)]
    seeds = pool[:, : batch_sizes[0]].float()
    sq_norm = pool.float().pow(2).sum(-1)
    for batch_size in batch_sizes[1:]:
        _, best, _, _ = _assign_to_centroids(
            pool, seeds, has_sums=False, need_assignment=False, need_best=True
        )
        assert best is not None
        sq_dist = (sq_norm - 2 * best).clamp_min(MIN_DIVISOR)
        uniform = torch.rand(
            num_heads, pool_size, device=queries.device, generator=generator
        ).clamp_(MIN_DIVISOR, 1.0 - GUMBEL_MARGIN)
        drawn = (sq_dist.log() - torch.log(-torch.log(uniform))).topk(batch_size, -1).indices
        seeds = torch.cat(
            [seeds, pool.gather(1, drawn[..., None].expand(-1, -1, head_dim)).float()], dim=1
        )
    return seeds


def cluster_queries(
    queries: Tensor,
    generator: torch.Generator,
    *,
    init_centroids: Tensor | None = None,
    num_iters: int = 4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cluster ``[H, M, D]`` queries; return ``(assignment, centroids_compute, centroids_fp32)``."""
    num_heads, num_queries, head_dim = queries.shape
    target_g = count_query_clusters(num_queries)
    if init_centroids is not None and init_centroids.shape == (num_heads, target_g, head_dim):
        centroids = init_centroids
    else:
        centroids = _seed_centroids_d2(queries, target_g, generator)
    assignment: Tensor | None = None
    iters = max(1, num_iters)
    for step_idx in range(iters):
        assignment, _, sums, sizes = _assign_to_centroids(
            queries,
            centroids,
            has_sums=True,
            need_assignment=(step_idx == iters - 1),
            need_best=False,
        )
        assert sums is not None and sizes is not None
        centroids = torch.where(
            sizes[:, None] > 0,
            sums / sizes.clamp_min(1.0)[:, None],
            centroids.reshape(-1, head_dim),
        ).view(num_heads, -1, head_dim)
    assert assignment is not None
    return assignment, centroids.to(queries.dtype).reshape(-1, head_dim).contiguous(), centroids


def _estimate_waterfill_threshold(
    centroids: Tensor,
    keys_subsample: Tensor,
    layout: SamplingLayout,
    softmax_scale: float,
) -> Tensor:
    num_heads, num_clusters, head_dim = layout.num_heads, layout.num_clusters, centroids.shape[-1]
    scores = (
        torch.bmm(
            centroids.view(num_heads, num_clusters, head_dim).float(),
            keys_subsample.float().transpose(1, 2),
        )
        .mul_(softmax_scale)
        .flatten(0, 1)
    )
    sampled_budget = max(1.0, layout.budget * scores.shape[1] / max(1, layout.num_keys))
    certain_cnt = min(scores.shape[1], max(1, int(math.ceil(sampled_budget))))
    certain = torch.arange(certain_cnt, device=scores.device)
    top, top_index = scores.topk(certain_cnt, -1)
    log_rest = torch.logsumexp(scores.scatter(1, top_index, float("-inf")), -1, keepdim=True)
    log_top_suffix = torch.logcumsumexp(top.flip(-1), -1).flip(-1)
    log_tail = torch.logaddexp(log_rest, log_top_suffix)
    thresholds = log_tail - torch.log((sampled_budget - certain).clamp_min(1e-6))
    is_fitting = top < thresholds
    is_fitting[:, -1] = True
    first_fit = is_fitting.float().argmax(-1, keepdim=True)
    return thresholds.gather(1, first_fit)[:, 0].contiguous()


def _tile_queries(
    assignment: Tensor,
    num_clusters: int,
    query_tile: int,
) -> tuple[Tensor, Tensor, Tensor, int]:
    num_heads, num_queries = assignment.shape
    rows = num_heads * num_clusters
    device = assignment.device
    row_of_query = (
        assignment.to(torch.int32)
        + (torch.arange(num_heads, device=device, dtype=torch.int32) * num_clusters)[:, None]
    ).reshape(-1)
    order = torch.argsort(row_of_query, stable=True)
    sizes = torch.zeros(rows, dtype=torch.int32, device=device)
    sizes.scatter_add_(0, row_of_query.long(), torch.ones_like(row_of_query))
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    query_offsets = torch.cat([zero, sizes.cumsum(0, dtype=torch.int32)])
    tile_offsets = torch.cat(
        [zero, ((sizes + query_tile - 1) // query_tile).cumsum(0, dtype=torch.int32)]
    )
    max_tiles = num_heads * _cdiv(num_queries, query_tile) + rows
    tile_row = torch.empty(max_tiles, dtype=torch.int32, device=device)
    tile_queries = torch.empty(max_tiles * query_tile, dtype=torch.int32, device=device)
    with device_context(device):
        _build_tiles_kernel[(rows,)](
            order,
            sizes,
            query_offsets,
            tile_offsets,
            tile_row,
            tile_queries,
            num_queries,
            rows,
            num_heads * num_queries,
            QUERY_TILE=query_tile,
            num_warps=2,
        )
    return tile_row, tile_queries, tile_offsets[-1:], max_tiles


@torch.no_grad()
def compute_exact_self_and_special_resident(
    queries_hm: Tensor,
    *,
    k_special_hm: Tensor,
    v_special_hm: Tensor,
    k_cand_hm: Tensor | None,
    k_cand_s: Tensor | None,
    v_cand_hm: Tensor | None,
    v_cand_s: Tensor | None,
    patches_per_view: int,
    view_ids: list[int] | None,
    softmax_scale: float,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Compute exact resident ``(out [H, M, D], log2_lse [H, M], q_view_ids [M])``."""
    num_heads, num_queries, head_dim = queries_hm.shape
    compute_dtype = queries_hm.dtype
    device = queries_hm.device

    if k_special_hm.shape[1] > 0:
        q_1 = queries_hm.permute(1, 0, 2).unsqueeze(0)
        k_sp = k_special_hm.permute(1, 0, 2).unsqueeze(0)
        v_sp = v_special_hm.permute(1, 0, 2).unsqueeze(0)
        out_sp, lse_sp = _dense_attn_with_lse(q_1, k_sp, v_sp, softmax_scale)
        del q_1, k_sp, v_sp
        res_out = out_sp[0].permute(1, 0, 2).contiguous()
        res_lse_ln = lse_sp[0].contiguous()
        del out_sp, lse_sp
    else:
        res_out = torch.zeros(
            (num_heads, num_queries, head_dim), device=device, dtype=torch.float32
        )
        res_lse_ln = torch.full(
            (num_heads, num_queries), MASKED_MAX / LOG2E, device=device, dtype=torch.float32
        )

    if (
        not view_ids
        or patches_per_view <= 0
        or num_queries % len(view_ids) != 0
        or k_cand_hm is None
        or v_cand_hm is None
    ):
        return res_out, (res_lse_ln * LOG2E).contiguous(), None

    v_chunk = len(view_ids)
    q_per_view = num_queries // v_chunk
    # Leave [V, P, H, D] as a view: dense_attention_with_lse immediately transposes to [V, H, P, D].
    q_batched = queries_hm.view(num_heads, v_chunk, q_per_view, head_dim).permute(1, 2, 0, 3)

    view_tensor = torch.tensor(view_ids, device=device, dtype=torch.int64)
    patch_offsets = (
        view_tensor[:, None] * patches_per_view
        + torch.arange(patches_per_view, device=device, dtype=torch.int64)[None, :]
    ).reshape(-1)

    if k_cand_s is not None and v_cand_s is not None:
        k_self_hm = dequantize_kv_per_token_int8(
            k_cand_hm.index_select(1, patch_offsets),
            k_cand_s.index_select(1, patch_offsets),
            compute_dtype,
        )
        v_self_hm = dequantize_kv_per_token_int8(
            v_cand_hm.index_select(1, patch_offsets),
            v_cand_s.index_select(1, patch_offsets),
            compute_dtype,
        )
    else:
        k_self_hm = k_cand_hm.index_select(1, patch_offsets)
        v_self_hm = v_cand_hm.index_select(1, patch_offsets)
    del patch_offsets

    k_self_b = k_self_hm.view(num_heads, v_chunk, patches_per_view, head_dim).permute(1, 2, 0, 3)
    v_self_b = v_self_hm.view(num_heads, v_chunk, patches_per_view, head_dim).permute(1, 2, 0, 3)
    out_self_b, lse_self_b = _dense_attn_with_lse(q_batched, k_self_b, v_self_b, softmax_scale)
    del q_batched, k_self_b, v_self_b, k_self_hm, v_self_hm

    lse_self_hm = lse_self_b.permute(1, 0, 2).reshape(num_heads, num_queries)
    del lse_self_b

    if k_special_hm.shape[1] > 0:
        joint_lse = torch.logaddexp(res_lse_ln, lse_self_hm)
        w_sp = torch.exp(res_lse_ln - joint_lse).unsqueeze(-1)
        w_self = torch.exp(lse_self_hm - joint_lse).unsqueeze(-1)
        res_out.mul_(w_sp)
        del w_sp
        out_self_b.mul_(w_self.view(num_heads, v_chunk, q_per_view, 1).permute(1, 2, 0, 3))
        del w_self
        res_out.add_(out_self_b.permute(2, 0, 1, 3).reshape(num_heads, num_queries, head_dim))
        del out_self_b
        merged_out = res_out
    else:
        joint_lse = lse_self_hm
        merged_out = (
            out_self_b.permute(2, 0, 1, 3).reshape(num_heads, num_queries, head_dim).contiguous()
        )
        del out_self_b

    q_view_ids = view_tensor.to(torch.int32).repeat_interleave(q_per_view).contiguous()
    return merged_out, (joint_lse * LOG2E).contiguous(), q_view_ids


@torch.no_grad()
def build_asap3r_plan(
    queries_hm: Tensor,
    *,
    k_cand_hm: Tensor,
    k_cand_s: Tensor | None,
    v_cand_hm: Tensor,
    v_cand_s: Tensor | None,
    budget_fraction: float,
    min_sampled_keys: int,
    softmax_scale: float,
    generator: torch.Generator,
    init_centroids: Tensor | None = None,
    kmeans_iters: int = 4,
) -> tuple[ASAP3RPlan, Tensor]:
    """Cluster queries and build a sampled patch-key plan over BF16/FP16 or KV-INT8 candidates."""
    if not (
        _HAS_TRITON
        and queries_hm.device.type in ("cuda", "xpu")
        and triton_is_usable(queries_hm.device)
    ):
        raise RuntimeError("build_asap3r_plan requires CUDA/ROCm/XPU with a usable Triton runtime.")
    if not supports_asap3r_head_dim(queries_hm.shape[-1]):
        raise ValueError(f"Unsupported ASAP3R head_dim: {queries_hm.shape[-1]}.")

    assignment, centroids_compute, centroids_fp32 = cluster_queries(
        queries_hm,
        generator,
        init_centroids=init_centroids,
        num_iters=kmeans_iters,
    )
    num_heads, num_candidates, head_dim = k_cand_hm.shape
    num_clusters = centroids_compute.shape[0] // num_heads

    budget = min(
        num_candidates,
        max(MIN_BUDGET, min_sampled_keys, int(round(budget_fraction * num_candidates))),
    )
    blocks = _cdiv(num_candidates, MEASURE_KEY_BLOCK)
    sm_count = device_multiprocessor_count(queries_hm.device)
    programs = PROGRAMS_PER_SM * sm_count
    programs_per_split = num_heads * _cdiv(num_clusters, ROW_BLOCK)
    splits = max(
        1,
        min(blocks, _cdiv(programs, programs_per_split), max(1, budget // MIN_BUDGET_PER_SPLIT)),
    )
    split_keys = _cdiv(blocks, splits) * MEASURE_KEY_BLOCK
    layout = SamplingLayout(
        num_heads=num_heads,
        num_clusters=num_clusters,
        num_keys=num_candidates,
        num_splits=_cdiv(num_candidates, split_keys),
        split_keys=split_keys,
        budget=budget,
    )

    sub_size = min(num_candidates, SUBSAMPLE_SIZE)
    sub_idx = torch.randperm(num_candidates, device=queries_hm.device, generator=generator)[
        :sub_size
    ]
    if k_cand_s is not None:
        k_sub = dequantize_kv_per_token_int8(
            k_cand_hm.index_select(1, sub_idx),
            k_cand_s.index_select(1, sub_idx),
            queries_hm.dtype,
        )
    else:
        k_sub = k_cand_hm.index_select(1, sub_idx)
    start_tau = _estimate_waterfill_threshold(centroids_compute, k_sub, layout, softmax_scale)

    certain = torch.empty(
        layout.num_splits, layout.num_rows, device=queries_hm.device, dtype=torch.float32
    )
    tail = torch.empty_like(certain)
    use_fp16 = queries_hm.dtype == torch.float16

    measure_stages = triton_num_stages(queries_hm.device, 3)
    with device_context(queries_hm.device):
        if k_cand_s is not None and v_cand_s is not None:
            c_q, c_s = quantize_kv_per_token_int8(
                centroids_compute.view(num_heads, num_clusters, head_dim)
            )
            c_q_flat = c_q.reshape(-1, head_dim).contiguous()
            c_s_flat = c_s.reshape(-1).contiguous()
            _measure_keys_kv8_kernel[layout.grid](
                c_q_flat,
                c_s_flat,
                k_cand_hm,
                k_cand_s,
                start_tau,
                certain,
                tail,
                k_cand_hm.stride(0),
                k_cand_hm.stride(1),
                k_cand_s.stride(0),
                layout.num_clusters,
                layout.num_keys,
                softmax_scale,
                layout.split_keys,
                layout.num_rows,
                BLOCK_ROWS=ROW_BLOCK,
                BLOCK_KEYS=MEASURE_KEY_BLOCK,
                D=head_dim,
                num_warps=NUM_WARPS,
                num_stages=measure_stages,
            )
        else:
            c_q_flat = c_s_flat = None
            _measure_keys_bf16_kernel[layout.grid](
                centroids_compute,
                k_cand_hm,
                start_tau,
                certain,
                tail,
                k_cand_hm.stride(0),
                k_cand_hm.stride(1),
                layout.num_clusters,
                layout.num_keys,
                softmax_scale,
                layout.split_keys,
                layout.num_rows,
                BLOCK_ROWS=ROW_BLOCK,
                BLOCK_KEYS=MEASURE_KEY_BLOCK,
                D=head_dim,
                num_warps=NUM_WARPS,
                num_stages=measure_stages,
            )

    scale = (
        (layout.budget - certain.sum(0)).clamp_min(MIN_REMAINING_BUDGET)
        / tail.sum(0).clamp_min(MIN_DIVISOR)
    ).clamp_max(MAX_STEP_SCALE)
    region_sizes = torch.floor(certain + scale[None] * tail) + SAFETY_SLOTS
    region_end = region_sizes.cumsum(0).contiguous()
    region_start = (region_end - region_sizes).contiguous()
    threshold = (start_tau - scale.log()).contiguous()
    # Intentional once-per-VCT-layer scalar read to size the compacted sampled-key buffer
    # to the realized water-fill upper bound.
    max_keys = max(
        SAMPLED_KEY_ALIGN,
        int(math.ceil(float(region_end[-1].amax().item()) / SAMPLED_KEY_ALIGN)) * SAMPLED_KEY_ALIGN,
    )

    rows = layout.num_rows
    raw_key_index = torch.zeros(rows, max_keys, device=queries_hm.device, dtype=torch.int32)
    raw_pi = torch.full(
        (rows, max_keys), float("inf"), device=queries_hm.device, dtype=torch.float32
    )
    raw_key_count = region_end[-1].clamp(0, max_keys).to(torch.int32)
    start_offset = torch.rand(rows, device=queries_hm.device, generator=generator).clamp_(
        START_MARGIN, 1.0 - START_MARGIN
    )
    mass_gap = torch.zeros(layout.num_splits, rows, device=queries_hm.device, dtype=torch.float32)
    sample_mass = torch.zeros_like(mass_gap)
    value_gap = torch.zeros(
        layout.num_splits, rows, head_dim, device=queries_hm.device, dtype=torch.float32
    )

    with device_context(queries_hm.device):
        if k_cand_s is not None and v_cand_s is not None:
            assert c_q_flat is not None and c_s_flat is not None
            _sample_keys_kv8_kernel[layout.grid](
                c_q_flat,
                c_s_flat,
                k_cand_hm,
                k_cand_s,
                v_cand_hm,
                v_cand_s,
                threshold,
                start_offset,
                raw_key_index,
                raw_pi,
                region_start,
                region_end,
                mass_gap,
                value_gap,
                sample_mass,
                k_cand_hm.stride(0),
                k_cand_hm.stride(1),
                k_cand_s.stride(0),
                v_cand_hm.stride(0),
                v_cand_hm.stride(1),
                v_cand_s.stride(0),
                layout.num_clusters,
                layout.num_keys,
                max_keys,
                softmax_scale,
                layout.split_keys,
                rows,
                USE_FP16=use_fp16,
                BLOCK_ROWS=ROW_BLOCK,
                BLOCK_KEYS=SAMPLE_KEY_BLOCK,
                D=head_dim,
                num_warps=NUM_WARPS,
                num_stages=2,
            )
        else:
            _sample_keys_bf16_kernel[layout.grid](
                centroids_compute,
                k_cand_hm,
                v_cand_hm,
                threshold,
                start_offset,
                raw_key_index,
                raw_pi,
                region_start,
                region_end,
                mass_gap,
                value_gap,
                sample_mass,
                k_cand_hm.stride(0),
                k_cand_hm.stride(1),
                v_cand_hm.stride(0),
                v_cand_hm.stride(1),
                layout.num_clusters,
                layout.num_keys,
                max_keys,
                softmax_scale,
                layout.split_keys,
                rows,
                BLOCK_ROWS=ROW_BLOCK,
                BLOCK_KEYS=SAMPLE_KEY_BLOCK,
                D=head_dim,
                num_warps=NUM_WARPS,
                num_stages=2,
            )

        key_index = torch.empty_like(raw_key_index)
        log_weight = torch.empty_like(raw_pi)
        key_count = torch.empty_like(raw_key_count)
        _compact_slots_kernel[(rows,)](
            raw_key_index,
            raw_pi,
            raw_key_count,
            key_index,
            log_weight,
            key_count,
            max_keys,
            BLOCK_SLOTS=128,
            num_warps=2,
        )

    correction = TailRatioCorrection(
        mass_gap=mass_gap.sum(0),
        value_gap=value_gap.sum(0).contiguous(),
        sample_mass=sample_mass.sum(0),
    )
    return (
        ASAP3RPlan(
            key_index=key_index,
            log_weight=log_weight,
            key_count=key_count,
            correction=correction,
            assignment=assignment,
            num_clusters=layout.num_clusters,
            max_keys=max_keys,
        ),
        centroids_fp32,
    )


def _safe_randperm(n: int, device: torch.device, generator: torch.Generator) -> Tensor:
    try:
        return torch.randperm(n, device=device, generator=generator)
    except (RuntimeError, NotImplementedError):
        cpu_gen = torch.Generator(device="cpu").manual_seed(generator.initial_seed())
        cpu_perm = torch.randperm(n, device="cpu", generator=cpu_gen)
        return cpu_perm.to(device)


def _safe_rand(shape: tuple[int, ...], device: torch.device, generator: torch.Generator) -> Tensor:
    try:
        return torch.rand(shape, device=device, generator=generator)
    except (RuntimeError, NotImplementedError):
        cpu_gen = torch.Generator(device="cpu").manual_seed(generator.initial_seed())
        cpu_rand = torch.rand(shape, device="cpu", generator=cpu_gen)
        return cpu_rand.to(device)


def _assign_centroids_pytorch(
    queries: Tensor,
    centroids: Tensor,
    *,
    has_sums: bool,
    need_assignment: bool,
    need_best: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Portable chunked GEMM centroid assignment for non-Triton accelerators / CPU."""
    num_heads, num_queries, head_dim = queries.shape
    num_clusters = centroids.shape[1]
    device = queries.device
    compute_dtype = queries.dtype

    c_cast = centroids.to(compute_dtype)
    c_t = c_cast.transpose(1, 2).contiguous()  # (H, D, G)
    half_norms = 0.5 * c_cast.float().square().sum(dim=-1)  # (H, G)

    assignment = (
        torch.empty((num_heads, num_queries), device=device, dtype=torch.int32)
        if need_assignment
        else None
    )
    best = (
        torch.empty((num_heads, num_queries), device=device, dtype=torch.float32)
        if need_best
        else None
    )
    sums = (
        torch.zeros((num_heads * num_clusters, head_dim), device=device, dtype=torch.float32)
        if has_sums
        else None
    )
    sizes = (
        torch.zeros((num_heads * num_clusters,), device=device, dtype=torch.float32)
        if has_sums
        else None
    )
    head_offsets = torch.arange(num_heads, device=device, dtype=torch.int64)[:, None] * num_clusters
    chunk_q = max(128, min(num_queries, max(128, 32_768 // max(1, num_clusters))))
    for start in range(0, num_queries, chunk_q):
        end = min(start + chunk_q, num_queries)
        q_chunk = queries[:, start:end]
        scores = torch.bmm(q_chunk, c_t).float() - half_norms.unsqueeze(1)
        chunk_best, chunk_idx = scores.max(dim=-1)
        if assignment is not None:
            assignment[:, start:end] = chunk_idx.to(torch.int32)
        if best is not None:
            best[:, start:end] = chunk_best
        if has_sums:
            assert sums is not None and sizes is not None
            flat_idx = (chunk_idx + head_offsets).reshape(-1)
            sums.index_add_(0, flat_idx, q_chunk.reshape(-1, head_dim).float())
            sizes.index_add_(
                0,
                flat_idx,
                torch.ones(flat_idx.shape[0], device=device, dtype=torch.float32),
            )
    return assignment, best, sums, sizes


@torch.no_grad()
def _cluster_queries_pytorch(
    queries: Tensor,
    generator: torch.Generator,
    *,
    init_centroids: Tensor | None = None,
    num_iters: int = 4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Portable k-means++ query clustering matching ``cluster_queries``."""
    num_heads, num_queries, head_dim = queries.shape
    num_clusters = count_query_clusters(num_queries)
    if init_centroids is not None and init_centroids.shape == (
        num_heads,
        num_clusters,
        head_dim,
    ):
        centroids = init_centroids.to(device=queries.device, dtype=torch.float32).contiguous()
    else:
        pool_size = min(num_queries, SEEDING_POOL_PER_CLUSTER * num_clusters)
        pool_idx = _safe_randperm(num_queries, queries.device, generator)[:pool_size]
        pool = queries.index_select(1, pool_idx)
        rounds = min(SEEDING_ROUNDS, num_clusters)
        batch_sizes = [
            num_clusters // rounds + (idx < num_clusters % rounds) for idx in range(rounds)
        ]
        centroids = pool[:, : batch_sizes[0]].float()
        sq_norm = pool.float().square().sum(-1)
        for batch_size in batch_sizes[1:]:
            _, best, _, _ = _assign_centroids_pytorch(
                pool, centroids, has_sums=False, need_assignment=False, need_best=True
            )
            assert best is not None
            sq_dist = (sq_norm - 2.0 * best).clamp_min(MIN_DIVISOR)
            uniform = _safe_rand((num_heads, pool_size), queries.device, generator).clamp_(
                MIN_DIVISOR, 1.0 - GUMBEL_MARGIN
            )
            drawn = (sq_dist.log() - torch.log(-torch.log(uniform))).topk(batch_size, -1).indices
            new_seeds = pool.gather(1, drawn[..., None].expand(-1, -1, head_dim)).float()
            centroids = torch.cat([centroids, new_seeds], dim=1)

    for _ in range(num_iters):
        _, _, sums, sizes = _assign_centroids_pytorch(
            queries, centroids, has_sums=True, need_assignment=False, need_best=False
        )
        assert sums is not None and sizes is not None
        sizes_2d = sizes.view(num_heads, num_clusters)
        sums_3d = sums.view(num_heads, num_clusters, head_dim)
        nonempty = sizes_2d > 0
        centroids = torch.where(
            nonempty[..., None],
            sums_3d / sizes_2d.clamp_min(1.0)[..., None],
            centroids,
        )
    assignment, _, _, _ = _assign_centroids_pytorch(
        queries, centroids, has_sums=False, need_assignment=True, need_best=False
    )
    assert assignment is not None
    centroids_compute = centroids.to(queries.dtype).reshape(num_heads * num_clusters, head_dim)
    return assignment, centroids_compute.contiguous(), centroids.contiguous()


@torch.no_grad()
def attend_vct_asap3r_pytorch(
    queries_hm: Tensor,
    *,
    k_special_hm: Tensor,
    v_special_hm: Tensor,
    k_cand_hm: Tensor,
    k_cand_s: Tensor | None,
    v_cand_hm: Tensor,
    v_cand_s: Tensor | None,
    patches_per_view: int,
    view_ids: list[int] | None,
    budget_fraction: float,
    min_sampled_keys: int,
    softmax_scale: float,
    generator: torch.Generator,
    init_centroids: Tensor | None = None,
    kmeans_iters: int = 4,
) -> tuple[Tensor, Tensor]:
    """Portable vectorized PyTorch resident-seeded ASAP3R VCT cross-attention.

    Provides true sub-quadratic ASAP3R attention with Horvitz-Thompson ratio
    tail correction on Apple Silicon MPS and other non-Triton accelerators
    (supporting both BF16/FP16/FP32 and KV-INT8 candidate banks).
    """
    num_heads, num_queries, head_dim = queries_hm.shape
    num_candidates = k_cand_hm.shape[1]
    device = queries_hm.device
    compute_dtype = queries_hm.dtype

    res_out, res_log2_lse, q_view_ids = compute_exact_self_and_special_resident(
        queries_hm,
        k_special_hm=k_special_hm,
        v_special_hm=v_special_hm,
        k_cand_hm=k_cand_hm,
        k_cand_s=k_cand_s,
        v_cand_hm=v_cand_hm,
        v_cand_s=v_cand_s,
        patches_per_view=patches_per_view,
        view_ids=view_ids,
        softmax_scale=softmax_scale,
    )
    assignment, centroids_compute, centroids_fp32 = _cluster_queries_pytorch(
        queries_hm,
        generator,
        init_centroids=init_centroids,
        num_iters=kmeans_iters,
    )
    num_clusters = centroids_fp32.shape[1]
    budget = min(
        num_candidates,
        max(MIN_BUDGET, min_sampled_keys, int(round(budget_fraction * num_candidates))),
    )
    # Exact water-fill + Horvitz-Thompson importance sampling per (head, cluster)
    # using streaming key blocks so peak memory stays O(H * G * block_k).
    c_3d = centroids_compute.view(num_heads, num_clusters, head_dim)
    sub_size = min(num_candidates, SUBSAMPLE_SIZE)
    sub_idx = _safe_randperm(num_candidates, device, generator)[:sub_size]
    if k_cand_s is not None:
        k_sub = dequantize_kv_per_token_int8(
            k_cand_hm.index_select(1, sub_idx),
            k_cand_s.index_select(1, sub_idx),
            compute_dtype,
        )
    else:
        k_sub = k_cand_hm.index_select(1, sub_idx)

    with torch.autocast(device_type=device.type, enabled=False):
        if budget >= num_candidates:
            # Full-budget regime: every candidate key is certain (pi = 1, log_w = 0, tail gap = 0).
            sample_budget = num_candidates
            best_idx = torch.arange(num_candidates, device=device, dtype=torch.int64)[
                None, None, :
            ].expand(num_heads, num_clusters, num_candidates)
            best_log_w = torch.zeros(
                (num_heads, num_clusters, num_candidates), device=device, dtype=torch.float32
            )
            exact_tail_mass = torch.zeros(
                (num_heads, num_clusters), device=device, dtype=torch.float32
            )
            exact_tail_val = torch.zeros(
                (num_heads, num_clusters, head_dim), device=device, dtype=torch.float32
            )
        else:
            sub_logits = torch.bmm(c_3d, k_sub.transpose(1, 2)).float() * softmax_scale
            sub_lse = torch.logsumexp(sub_logits, dim=-1)
            scale_sub = float(num_candidates) / float(max(1, sub_size))
            start_tau = sub_lse - math.log(max(1.0, float(budget) / scale_sub))

            key_block = max(256, min(num_candidates, 4096))
            certain = torch.zeros((num_heads, num_clusters), device=device, dtype=torch.float32)
            tail = torch.zeros_like(certain)
            for k_start in range(0, num_candidates, key_block):
                k_end = min(k_start + key_block, num_candidates)
                k_blk = (
                    dequantize_kv_per_token_int8(
                        k_cand_hm[:, k_start:k_end], k_cand_s[:, k_start:k_end], compute_dtype
                    )
                    if k_cand_s is not None
                    else k_cand_hm[:, k_start:k_end]
                )
                logits = torch.bmm(c_3d, k_blk.transpose(1, 2)).float() * softmax_scale
                diff = logits - start_tau.unsqueeze(-1)
                is_cert = diff >= 0.0
                certain.add_(is_cert.float().sum(dim=-1))
                tail.add_(torch.where(is_cert, torch.zeros_like(diff), torch.exp(diff)).sum(dim=-1))

            step_scale = (
                (float(budget) - certain).clamp_min(MIN_REMAINING_BUDGET)
                / tail.clamp_min(MIN_DIVISOR)
            ).clamp_max(MAX_STEP_SCALE)
            threshold = start_tau - step_scale.log()

            sample_budget = budget
            best_prio = torch.full(
                (num_heads, num_clusters, sample_budget),
                float("-inf"),
                device=device,
                dtype=torch.float32,
            )
            best_idx = torch.zeros(
                (num_heads, num_clusters, sample_budget),
                device=device,
                dtype=torch.int64,
            )
            best_log_w = torch.zeros_like(best_prio)
            exact_tail_mass = torch.zeros(
                (num_heads, num_clusters), device=device, dtype=torch.float32
            )
            exact_tail_val = torch.zeros(
                (num_heads, num_clusters, head_dim), device=device, dtype=torch.float32
            )

            for k_start in range(0, num_candidates, key_block):
                k_end = min(k_start + key_block, num_candidates)
                blk_len = k_end - k_start
                k_blk = (
                    dequantize_kv_per_token_int8(
                        k_cand_hm[:, k_start:k_end], k_cand_s[:, k_start:k_end], compute_dtype
                    )
                    if k_cand_s is not None
                    else k_cand_hm[:, k_start:k_end]
                )
                v_blk = (
                    dequantize_kv_per_token_int8(
                        v_cand_hm[:, k_start:k_end], v_cand_s[:, k_start:k_end], compute_dtype
                    )
                    if v_cand_s is not None
                    else v_cand_hm[:, k_start:k_end]
                )
                logits = torch.bmm(c_3d, k_blk.transpose(1, 2)).float() * softmax_scale
                diff = logits - threshold.unsqueeze(-1)
                is_tail = diff < 0.0
                log_pi = diff.clamp_max(0.0)
                tail_w = torch.where(is_tail, torch.exp(log_pi), torch.zeros_like(diff))
                exact_tail_mass.add_(tail_w.sum(dim=-1))
                exact_tail_val.add_(torch.bmm(tail_w.to(v_blk.dtype), v_blk).float())

                u = _safe_rand((num_heads, num_clusters, blk_len), device, generator).clamp_(
                    MIN_DIVISOR, 1.0 - GUMBEL_MARGIN
                )
                prio = torch.where(
                    is_tail,
                    log_pi - torch.log(-torch.log(u)),
                    torch.full_like(log_pi, 1e9) + logits,
                )
                idx_blk = torch.arange(k_start, k_end, device=device, dtype=torch.int64)[
                    None, None, :
                ].expand(num_heads, num_clusters, blk_len)
                log_w_blk = -log_pi * LOG2E

                merged_prio = torch.cat([best_prio, prio], dim=-1)
                merged_idx = torch.cat([best_idx, idx_blk], dim=-1)
                merged_lw = torch.cat([best_log_w, log_w_blk], dim=-1)
                top_prio, top_pos = torch.topk(merged_prio, k=sample_budget, dim=-1, largest=True)
                best_prio = top_prio
                best_idx = merged_idx.gather(-1, top_pos)
                best_log_w = merged_lw.gather(-1, top_pos)

        # Compute Horvitz-Thompson ratio tail correction against the selected sample.
        out = torch.empty((num_queries, num_heads, head_dim), device=device, dtype=compute_dtype)
        scale_log2 = softmax_scale * LOG2E
        has_self = q_view_ids is not None
        ppv = max(1, int(patches_per_view))

        # Group queries by cluster per head without boolean-mask MPS syncs:
        # sort once per head and slice contiguous cluster spans.
        for h in range(num_heads):
            asgn_h = assignment[h]
            order_h = torch.argsort(asgn_h, stable=True)
            counts_h = torch.bincount(asgn_h.long(), minlength=num_clusters).tolist()
            q_h = queries_hm[h]
            res_out_h = res_out[h].float()
            res_lse_h = res_log2_lse[h].float()
            k_cand_h = k_cand_hm[h]
            v_cand_h = v_cand_hm[h]
            k_s_h = None if k_cand_s is None else k_cand_s[h]
            v_s_h = None if v_cand_s is None else v_cand_s[h]

            cursor = 0
            for c_idx, count in enumerate(counts_h):
                if count == 0:
                    continue
                q_ids = order_h[cursor : cursor + count]
                cursor += count
                q_sub = q_h.index_select(0, q_ids)
                sel_ids = best_idx[h, c_idx]
                sel_lw = best_log_w[h, c_idx]

                if k_s_h is not None and v_s_h is not None:
                    k_sel = (
                        k_cand_h.index_select(0, sel_ids).float()
                        * k_s_h.index_select(0, sel_ids).float().unsqueeze(-1)
                    ).to(compute_dtype)
                    v_sel = (
                        v_cand_h.index_select(0, sel_ids).float()
                        * v_s_h.index_select(0, sel_ids).float().unsqueeze(-1)
                    ).to(compute_dtype)
                else:
                    k_sel = k_cand_h.index_select(0, sel_ids)
                    v_sel = v_cand_h.index_select(0, sel_ids)

                # For tail keys (sel_lw > 0), exact weight = pi and HT weight = 1/pi,
                # so each selected tail key contributes exact HT mass 1.0 at the centroid.
                tail_mask = (sel_lw > 0.0).float()
                samp_mass = tail_mask.sum()
                samp_val = torch.matmul(tail_mask, v_sel.float())
                mass_gap = exact_tail_mass[h, c_idx] - samp_mass
                val_gap = exact_tail_val[h, c_idx] - samp_val

                # Attend q_sub over sampled keys + merge exact resident seed + HT correction.
                scores = torch.matmul(q_sub, k_sel.transpose(0, 1)).float() * scale_log2 + sel_lw
                if has_self:
                    assert q_view_ids is not None
                    q_v = q_view_ids.index_select(0, q_ids)
                    k_v = sel_ids // ppv
                    scores = scores.masked_fill(q_v[:, None] == k_v[None, :], float("-inf"))

                s_max = scores.amax(dim=-1)
                r_lse = res_lse_h.index_select(0, q_ids)
                r_out = res_out_h.index_select(0, q_ids)
                m = torch.maximum(s_max, r_lse)
                finite_m = torch.isfinite(m)
                safe_m = torch.where(finite_m, m, torch.zeros_like(m))

                probs = torch.where(
                    torch.isfinite(scores),
                    torch.exp2(scores - safe_m.unsqueeze(-1)),
                    torch.zeros_like(scores),
                )
                s_mass = probs.sum(dim=-1)
                s_acc = torch.matmul(probs, v_sel.float())

                # Apply ratio tail correction scaled by each query's sampled tail mass.
                s_tail_mass = (probs * tail_mask.unsqueeze(0)).sum(dim=-1)
                has_tail_sample = samp_mass > 0.0
                ratio = torch.where(
                    has_tail_sample,
                    s_tail_mass / samp_mass.clamp_min(MIN_DIVISOR),
                    torch.zeros_like(s_tail_mass),
                )
                corr_mass = (s_mass + ratio * mass_gap).clamp_min(0.0)
                corr_acc = s_acc + ratio.unsqueeze(-1) * val_gap.unsqueeze(0)

                r_weight = torch.where(
                    torch.isfinite(r_lse),
                    torch.exp2(r_lse - safe_m),
                    torch.zeros_like(r_lse),
                )
                total_mass = (r_weight + corr_mass).clamp_min(MIN_DIVISOR)
                merged = (r_weight.unsqueeze(-1) * r_out + corr_acc) / total_mass.unsqueeze(-1)
                out[:, h, :].index_copy_(0, q_ids, merged.to(compute_dtype))

    return out, centroids_fp32


@torch.no_grad()
def attend_vct_asap3r(
    queries_hm: Tensor,
    *,
    k_special_hm: Tensor,
    v_special_hm: Tensor,
    k_cand_hm: Tensor,
    k_cand_s: Tensor | None,
    v_cand_hm: Tensor,
    v_cand_s: Tensor | None,
    patches_per_view: int,
    view_ids: list[int] | None,
    budget_fraction: float,
    min_sampled_keys: int,
    softmax_scale: float,
    generator: torch.Generator,
    init_centroids: Tensor | None = None,
    kmeans_iters: int = 4,
) -> tuple[Tensor, Tensor | None]:
    """Run resident-seeded ASAP3R VCT cross-attention; return ``(out [M, H, D], centroids_fp32)``.

    Uses fused Triton kernels on CUDA/ROCm/XPU when Triton is usable, portable
    vectorized PyTorch ASAP3R on Apple Silicon MPS and non-Triton accelerators,
    and falls back cleanly to exact streamed dense attention (returning
    ``centroids_fp32=None``) on CPU, FP32, unsupported head dimensions, or empty
    candidate banks.
    """
    num_heads, num_queries, head_dim = queries_hm.shape
    if num_queries == 0:
        return (
            torch.empty((0, num_heads, head_dim), device=queries_hm.device, dtype=queries_hm.dtype),
            None,
        )

    if (
        not supports_asap3r_head_dim(head_dim)
        or queries_hm.dtype not in (torch.bfloat16, torch.float16)
        or k_cand_hm.shape[1] == 0
        or not is_accelerator_device(queries_hm.device)
    ):
        q_flat = queries_hm.permute(1, 0, 2).contiguous()
        out = streamed_dense_vct_attention(
            q_flat,
            k_special_hm=k_special_hm,
            v_special_hm=v_special_hm,
            k_cand_hm=k_cand_hm,
            v_cand_hm=v_cand_hm,
            k_cand_s=k_cand_s,
            v_cand_s=v_cand_s,
            softmax_scale=softmax_scale,
        )
        return out, None

    if not (
        _HAS_TRITON
        and queries_hm.device.type in ("cuda", "xpu")
        and triton_is_usable(queries_hm.device)
    ):
        return attend_vct_asap3r_pytorch(
            queries_hm,
            k_special_hm=k_special_hm,
            v_special_hm=v_special_hm,
            k_cand_hm=k_cand_hm,
            k_cand_s=k_cand_s,
            v_cand_hm=v_cand_hm,
            v_cand_s=v_cand_s,
            patches_per_view=patches_per_view,
            view_ids=view_ids,
            budget_fraction=budget_fraction,
            min_sampled_keys=min_sampled_keys,
            softmax_scale=softmax_scale,
            generator=generator,
            init_centroids=init_centroids,
            kmeans_iters=kmeans_iters,
        )

    res_out, res_log2_lse, q_view_ids = compute_exact_self_and_special_resident(
        queries_hm,
        k_special_hm=k_special_hm,
        v_special_hm=v_special_hm,
        k_cand_hm=k_cand_hm,
        k_cand_s=k_cand_s,
        v_cand_hm=v_cand_hm,
        v_cand_s=v_cand_s,
        patches_per_view=patches_per_view,
        view_ids=view_ids,
        softmax_scale=softmax_scale,
    )
    plan, centroids_fp32 = build_asap3r_plan(
        queries_hm,
        k_cand_hm=k_cand_hm,
        k_cand_s=k_cand_s,
        v_cand_hm=v_cand_hm,
        v_cand_s=v_cand_s,
        budget_fraction=budget_fraction,
        min_sampled_keys=min_sampled_keys,
        softmax_scale=softmax_scale,
        generator=generator,
        init_centroids=init_centroids,
        kmeans_iters=kmeans_iters,
    )

    avg_q = num_queries / max(1, plan.num_clusters)
    is_kv8 = k_cand_s is not None and v_cand_s is not None
    if is_kv8:
        # Keep [64, 64] tiles for KV-INT8 so ptxas stays out of local-memory register spilling.
        q_tile, bk, warps, stages = (64, 64, 4, 2) if avg_q < 80.0 else (64, 64, 4, 3)
    else:
        q_tile, bk, warps, stages = (64, 128, 4, 2) if avg_q < 80.0 else (128, 64, 4, 3)
    stages = triton_num_stages(queries_hm.device, stages)
    tile_row, tile_queries, num_tiles, max_tiles = _tile_queries(
        plan.assignment, plan.num_clusters, q_tile
    )

    out = torch.empty(
        num_queries, num_heads, head_dim, device=queries_hm.device, dtype=queries_hm.dtype
    )
    head_major_out = out.permute(1, 0, 2)
    scale_log2 = softmax_scale * LOG2E
    has_self = q_view_ids is not None
    dummy_views = tile_row if q_view_ids is None else q_view_ids
    corr = plan.correction
    use_fp16 = queries_hm.dtype == torch.float16

    with device_context(queries_hm.device):
        if is_kv8:
            q_i8, q_s = quantize_kv_per_token_int8(queries_hm)
            _attend_sampled_resident_kv8_kernel[(max_tiles,)](
                q_i8,
                q_s,
                k_cand_hm,
                k_cand_s,
                v_cand_hm,
                v_cand_s,
                head_major_out,
                plan.key_index,
                plan.log_weight,
                plan.key_count,
                tile_row,
                tile_queries,
                num_tiles,
                res_out,
                res_log2_lse,
                dummy_views,
                corr.mass_gap,
                corr.value_gap,
                corr.sample_mass,
                q_i8.stride(0),
                q_i8.stride(1),
                q_s.stride(0),
                k_cand_hm.stride(0),
                k_cand_hm.stride(1),
                k_cand_s.stride(0),
                v_cand_hm.stride(0),
                v_cand_hm.stride(1),
                v_cand_s.stride(0),
                res_out.stride(0),
                res_out.stride(1),
                head_major_out.stride(0),
                head_major_out.stride(1),
                num_queries,
                plan.num_clusters,
                plan.max_keys,
                max(1, patches_per_view),
                scale_log2,
                HAS_SELF_RESIDENT=has_self,
                USE_FP16=use_fp16,
                BLOCK_QUERIES=q_tile,
                BLOCK_KEYS=bk,
                D=head_dim,
                num_warps=warps,
                num_stages=stages,
            )
        else:
            _attend_sampled_resident_bf16_kernel[(max_tiles,)](
                queries_hm,
                k_cand_hm,
                v_cand_hm,
                head_major_out,
                plan.key_index,
                plan.log_weight,
                plan.key_count,
                tile_row,
                tile_queries,
                num_tiles,
                res_out,
                res_log2_lse,
                dummy_views,
                corr.mass_gap,
                corr.value_gap,
                corr.sample_mass,
                queries_hm.stride(0),
                queries_hm.stride(1),
                k_cand_hm.stride(0),
                k_cand_hm.stride(1),
                v_cand_hm.stride(0),
                v_cand_hm.stride(1),
                res_out.stride(0),
                res_out.stride(1),
                head_major_out.stride(0),
                head_major_out.stride(1),
                num_queries,
                plan.num_clusters,
                plan.max_keys,
                max(1, patches_per_view),
                scale_log2,
                HAS_SELF_RESIDENT=has_self,
                BLOCK_QUERIES=q_tile,
                BLOCK_KEYS=bk,
                D=head_dim,
                num_warps=warps,
                num_stages=stages,
            )
    return out, centroids_fp32
