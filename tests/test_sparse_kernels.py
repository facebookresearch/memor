# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CPU and CUDA Triton kernel tests for all standalone Memor kernels.

Summary of tests in this file:
- test_make_rope_periods_formula_and_validation: verifies DINOv3 rotary periods
  and head_dim divisibility validation.
- test_rope_2d_special_first_and_patch_first_cpu: verifies unrotated special
  tokens, Euclidean norm preservation, paired vs single consistency, multi-view
  periodicity, non-square grids, empty inputs, and validation errors.
- test_rotate_keys_at_token_ids_matches_patch_first_rope: scattered token IDs
  across multiple views match ``apply_rope_2d_single(..., specials_first=False)``.
- test_rope_2d_cuda_triton_matches_pytorch: CUDA Triton 2D RoPE (paired, single,
  and non-contiguous QKV slices) matches FP32 PyTorch reference for D=64, 128
  in BF16, FP16, and FP32 across both layouts.
- test_dense_attention_and_lse_split_kv_merge_cpu: dense SDPA, LSE attention,
  empty-K/Q ``-inf`` handling, and exact multi-chunk split-KV LSE merging.
- test_dense_attention_with_lse_cuda_triton_matches_pytorch: CUDA FlashAttention-2
  Triton LSE kernel and split-KV LSE merge match PyTorch reference for D=64, 128
  in BF16 and FP16.
- test_compute_block_means_partial_tails_cpu: exact FP32 block means including
  partial trailing blocks and empty sequences.
- test_compute_block_means_cuda_triton_matches_pytorch: CUDA Triton block-means
  kernel matches PyTorch reference with partial tails for BF16/FP16/FP32.
- test_select_topk_blocks_tie_breaking_and_chunk_invariance: deterministic
  smaller-ID tie breaking, ``-inf`` -> ``-1`` masking, combined cache+current
  means, and bitwise invariance across ``score_chunk_tokens`` / workspace bounds.
- test_select_topk_blocks_cuda_chunk_invariance: CUDA BF16/FP16/FP32 top-K
  selection matches stable-argsort oracle and is invariant to chunking.
- test_contiguous_and_paged_sparse_attention_cpu: CPU contiguous and paged
  block-sparse attention (mixed cached+scratch, empty cache, empty scratch,
  partial tails, ``-1`` masked slots, all-masked rows) match exact masked SDPA.
- test_contiguous_sparse_attention_cuda_triton_matches_pytorch: CUDA Triton
  contiguous block-sparse attention (both non-compact small-Q and compact
  head-grouped large-Q grids) matches PyTorch reference for D=64, 128 in BF16/FP16.
- test_paged_sparse_attention_cuda_triton_matches_pytorch: CUDA Triton paged
  block-sparse attention matches PyTorch reference for D=64, 128 in BF16/FP16.
- test_paged_equals_contiguous_sparse_attention_bitwise_cuda: on CUDA, packing
  identical K/V into resident+scratch pages yields bitwise-identical output and
  LSE compared to contiguous ``block_sparse_attention`` across D=64, 128 and
  BF16/FP16 with partial tails and ``-1`` masked slots.
- test_project_kv_pages_aat_and_vct_cpu: CPU fused KV page projection matches
  unfolded reference for both AAT (LayerNorm affine + patch-first RoPE) and VCT
  (folded bias + ZeroCenteredHeadwiseRMSNorm), including partial tails and
  ``keys_only=True``.
- test_project_kv_pages_cuda_triton_matches_pytorch: CUDA Triton KV page
  projection kernel matches quantized PyTorch reference for AAT and VCT modes
  across D=64, 128 and BF16/FP16.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from memor.kernels import (
    ExporterSpec,
    PatchRoPESpec,
    apply_rope_2d,
    apply_rope_2d_single,
    block_sparse_attention,
    combine_attention_outputs,
    compute_block_means,
    cute_selector_available,
    dense_attention,
    dense_attention_with_lse,
    make_rope_periods,
    paged_block_sparse_attention,
    project_kv_pages,
    rotate_keys_at_token_ids,
    select_blocks_cute,
    select_blocks_portable,
    select_topk_blocks,
)
from memor.kernels import kv_projection as kv_proj_module
from memor.kernels.attention import _dense_attention_with_lse_pytorch
from memor.kernels.rope import _rope_2d_pytorch
from memor.kernels.sparse_attention import (
    _block_sparse_attention_pytorch,
    _paged_block_sparse_attention_pytorch,
    _select_blocks_triton,
)
from tests.conftest import skip_if_no_cuda

# ---------------------------------------------------------------------------
# 2D Axial RoPE tests
# ---------------------------------------------------------------------------


def test_make_rope_periods_formula_and_validation() -> None:
    periods = make_rope_periods(128, base=100.0)
    assert periods.shape == (32,) and periods.dtype == torch.float32
    expected = 100.0 ** (2.0 * torch.arange(32, dtype=torch.float32) / 64.0)
    torch.testing.assert_close(periods, expected, atol=0.0, rtol=0.0)

    for bad_dim in (0, -4, 6, 10):
        with pytest.raises(ValueError, match="multiple of 4"):
            make_rope_periods(bad_dim)


@pytest.mark.parametrize("specials_first", [True, False])
@pytest.mark.parametrize("grid_hw", [(3, 5), (5, 3)])
def test_rope_2d_special_first_and_patch_first_cpu(
    specials_first: bool,
    grid_hw: tuple[int, int],
) -> None:
    gen = torch.Generator().manual_seed(10)
    patch_count = grid_hw[0] * grid_hw[1]
    special_count = 5 if specials_first else 1
    tokens_per_view = patch_count + special_count
    views = 3
    q = torch.randn(2, views * tokens_per_view, 4, 64, generator=gen)
    k = torch.randn(2, views * tokens_per_view, 4, 64, generator=gen)
    periods = make_rope_periods(64, base=100.0)

    rq, rk = apply_rope_2d(
        q,
        k,
        periods,
        grid_hw,
        tokens_per_view=tokens_per_view,
        specials_first=specials_first,
    )
    rq_single = apply_rope_2d_single(
        q,
        periods,
        grid_hw,
        tokens_per_view=tokens_per_view,
        specials_first=specials_first,
    )
    assert torch.equal(rq, rq_single)

    # Special tokens are bitwise unrotated in every view; patch tokens are rotated.
    for v in range(views):
        base = v * tokens_per_view
        if specials_first:
            spec_slice = slice(base, base + special_count)
            patch_slice = slice(base + special_count, base + tokens_per_view)
        else:
            patch_slice = slice(base, base + patch_count)
            spec_slice = slice(base + patch_count, base + tokens_per_view)
        assert torch.equal(rq[:, spec_slice], q[:, spec_slice])
        assert torch.equal(rk[:, spec_slice], k[:, spec_slice])
        assert not torch.equal(rq[:, patch_slice], q[:, patch_slice])

    # Orthogonal rotation preserves per-head L2 norm and inner products at equal positions.
    torch.testing.assert_close(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((rq * rk).sum(dim=-1), (q * k).sum(dim=-1), atol=1e-4, rtol=1e-4)

    # Empty sequence returns empty clone.
    empty_q, empty_k = apply_rope_2d(
        q[:, :0], k[:, :0], periods, grid_hw, tokens_per_view=tokens_per_view
    )
    assert empty_q.shape == (2, 0, 4, 64) and empty_k.shape == (2, 0, 4, 64)

    # Validation errors.
    with pytest.raises(ValueError, match="share shape"):
        apply_rope_2d(q, k[:, :tokens_per_view], periods, grid_hw, tokens_per_view=tokens_per_view)
    with pytest.raises(ValueError, match="divisible"):
        apply_rope_2d_single(q[:, :-1], periods, grid_hw, tokens_per_view=tokens_per_view)
    with pytest.raises(ValueError, match="Invalid patch grid"):
        apply_rope_2d_single(q, periods, (10, 10), tokens_per_view=tokens_per_view)


def test_rotate_keys_at_token_ids_matches_patch_first_rope() -> None:
    gen = torch.Generator().manual_seed(12)
    grid_hw = (4, 6)
    tokens_per_view = 4 * 6 + 1
    total_tokens = 3 * tokens_per_view
    keys = torch.randn(1, total_tokens, 2, 32, generator=gen)
    periods = make_rope_periods(32, base=100.0)

    expected = apply_rope_2d_single(
        keys, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=False
    )[0]
    token_ids = torch.tensor([0, 7, 23, 24, 25, 49, total_tokens - 1])
    gathered = keys[0, token_ids]  # (M, H, D)
    rotated = rotate_keys_at_token_ids(
        gathered, token_ids[:, None], periods, grid_hw, tokens_per_view
    )
    torch.testing.assert_close(rotated, expected[token_ids], atol=1e-6, rtol=1e-6)
    # Trailing CLS positions (24, 49, total_tokens - 1) must remain unrotated.
    for idx, tok in enumerate(token_ids.tolist()):
        if tok % tokens_per_view == 24:
            assert torch.equal(rotated[idx], gathered[idx])


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("specials_first", [True, False])
def test_rope_2d_cuda_triton_matches_pytorch(
    head_dim: int,
    dtype: torch.dtype,
    specials_first: bool,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(14)
    grid_hw = (4, 6)
    special_count = 5 if specials_first else 1
    tokens_per_view = grid_hw[0] * grid_hw[1] + special_count
    num_heads = 6
    # Use QKV unbind to exercise non-contiguous (strided) Q/K inputs in the Triton kernel.
    qkv = torch.randn(
        2, 3 * tokens_per_view, 3, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen
    )
    q, k, _ = qkv.unbind(dim=2)
    assert not q.is_contiguous()
    periods = make_rope_periods(head_dim, base=100.0, device="cuda")

    out_q, out_k = apply_rope_2d(
        q, k, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
    )
    out_q_single = apply_rope_2d_single(
        q, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
    )
    ref_q = _rope_2d_pytorch(
        q, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
    )
    ref_k = _rope_2d_pytorch(
        k, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
    )

    assert torch.equal(out_q, out_q_single)
    fp32_tol = 5e-6 if getattr(torch.version, "hip", None) is not None else 1e-6
    tol = fp32_tol if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 3e-3)
    torch.testing.assert_close(out_q, ref_q, atol=tol, rtol=tol)
    torch.testing.assert_close(out_k, ref_k, atol=tol, rtol=tol)

    # Special tokens must be bitwise exact on CUDA too.
    spec_idx = slice(0, special_count) if specials_first else slice(24, 25)
    assert torch.equal(out_q[:, spec_idx], q[:, spec_idx])
    assert torch.equal(out_k[:, spec_idx], k[:, spec_idx])


# ---------------------------------------------------------------------------
# Dense attention & LSE merge tests
# ---------------------------------------------------------------------------


def test_dense_attention_and_lse_split_kv_merge_cpu() -> None:
    gen = torch.Generator().manual_seed(20)
    q = torch.randn(2, 19, 3, 32, generator=gen)
    k = torch.randn(2, 53, 3, 32, generator=gen)
    v = torch.randn(2, 53, 3, 32, generator=gen)
    scale = 0.15

    # Explicit FP32 oracle
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * scale
    ref_lse = torch.logsumexp(scores, dim=-1)
    ref_out = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v)

    out_sdpa = dense_attention(q, k, v, scale=scale)
    out_lse, lse = dense_attention_with_lse(q, k, v, scale=scale)
    torch.testing.assert_close(out_sdpa, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_lse, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=1e-5)

    # Split K/V into 4 uneven chunks and merge via combine_attention_outputs.
    splits = [0, 7, 20, 41, 53]
    acc_out: torch.Tensor | None = None
    acc_lse: torch.Tensor | None = None
    for s, e in zip(splits[:-1], splits[1:], strict=True):
        part_out, part_lse = dense_attention_with_lse(q, k[:, s:e], v[:, s:e], scale=scale)
        if acc_out is None:
            acc_out, acc_lse = part_out, part_lse
        else:
            assert acc_lse is not None
            acc_out, acc_lse = combine_attention_outputs(acc_out, acc_lse, part_out, part_lse)
    assert acc_out is not None and acc_lse is not None
    torch.testing.assert_close(acc_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(acc_lse, ref_lse, atol=1e-5, rtol=1e-5)

    # Empty K produces zeros and -inf LSE; combining with -inf produces no NaNs.
    empty_out, empty_lse = dense_attention_with_lse(q, k[:, :0], v[:, :0], scale=scale)
    assert torch.count_nonzero(empty_out) == 0 and torch.isneginf(empty_lse).all()

    merged_out, merged_lse = combine_attention_outputs(empty_out, empty_lse, out_lse, lse)
    torch.testing.assert_close(merged_out, out_lse, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(merged_lse, lse, atol=1e-6, rtol=1e-6)

    both_empty_out, both_empty_lse = combine_attention_outputs(
        empty_out, empty_lse, empty_out, empty_lse
    )
    assert torch.count_nonzero(both_empty_out) == 0 and torch.isneginf(both_empty_lse).all()
    assert dense_attention(q[:, :0], k, v).shape == (2, 0, 3, 32)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dense_attention_with_lse_cuda_triton_matches_pytorch(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(24)
    q = torch.randn(2, 73, 4, head_dim, device="cuda", dtype=dtype, generator=gen)
    k = torch.randn(2, 197, 4, head_dim, device="cuda", dtype=dtype, generator=gen)
    v = torch.randn(2, 197, 4, head_dim, device="cuda", dtype=dtype, generator=gen)
    scale = head_dim**-0.5

    out, lse = dense_attention_with_lse(q, k, v, scale=scale)
    ref_out, ref_lse = _dense_attention_with_lse_pytorch(q, k, v, scale=scale)
    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(out.float(), ref_out.float(), atol=atol, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=1e-2)

    # Split-KV Triton LSE merge matches full Triton dense attention.
    out1, lse1 = dense_attention_with_lse(q, k[:, :89], v[:, :89], scale=scale)
    out2, lse2 = dense_attention_with_lse(q, k[:, 89:], v[:, 89:], scale=scale)
    merged_out, merged_lse = combine_attention_outputs(out1, lse1, out2, lse2)
    torch.testing.assert_close(merged_out, ref_out.float(), atol=atol, rtol=2e-2)
    torch.testing.assert_close(merged_lse, ref_lse, atol=2e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# Block means & top-K selection tests
# ---------------------------------------------------------------------------


def test_compute_block_means_partial_tails_cpu() -> None:
    gen = torch.Generator().manual_seed(30)
    keys = torch.randn(2, 135, 3, 16, generator=gen)
    means = compute_block_means(keys, block_size=64)
    assert means.shape == (2, 3, 3, 16)
    torch.testing.assert_close(means[:, 0], keys[:, :64].mean(dim=1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(means[:, 1], keys[:, 64:128].mean(dim=1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(means[:, 2], keys[:, 128:135].mean(dim=1), atol=1e-6, rtol=1e-6)

    # Exact multiple of block_size and empty keys.
    exact = compute_block_means(keys[:, :128], block_size=64)
    assert exact.shape == (2, 2, 3, 16)
    torch.testing.assert_close(exact, means[:, :2], atol=1e-6, rtol=1e-6)
    assert compute_block_means(keys[:, :0], block_size=64).shape == (2, 0, 3, 16)

    with pytest.raises(ValueError, match="4D"):
        compute_block_means(keys[0], block_size=64)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_compute_block_means_cuda_triton_matches_pytorch(dtype: torch.dtype) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(32)
    keys = torch.randn(2, 135, 4, 128, device="cuda", dtype=dtype, generator=gen)
    means = compute_block_means(keys, block_size=64)
    ref = compute_block_means(keys.cpu(), block_size=64).cuda()
    atol = 1e-5 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 3e-3)
    torch.testing.assert_close(means, ref, atol=atol, rtol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_select_topk_blocks_tie_breaking_and_chunk_invariance(dtype: torch.dtype) -> None:
    # Exact tie-breaking: identical mean keys -> smallest block IDs [0, 1, 2] win.
    q = torch.ones(1, 5, 2, 16, dtype=dtype)
    means = torch.ones(1, 6, 2, 16, dtype=dtype)
    tied = select_topk_blocks(q, means, topk=3)
    expected_tied = torch.tensor([0, 1, 2], dtype=torch.int32).view(1, 1, 1, 3).expand(1, 2, 5, 3)
    assert torch.equal(tied, expected_tied)

    # -inf scores become -1 masked slots.
    means_inf = torch.zeros(1, 5, 1, 16, dtype=dtype)
    means_inf[:, 1] = 1.0
    means_inf[:, 3] = float("-inf")
    means_inf[:, 4] = float("-inf")
    q_pos = torch.ones(1, 2, 1, 16, dtype=dtype)
    sel_inf = select_topk_blocks(q_pos, means_inf, topk=4)
    assert sel_inf[0, 0, 0].tolist() == [1, 0, 2, -1]

    # Chunk invariance across score_chunk_tokens and workspace_bytes with cache+current means.
    gen = torch.Generator().manual_seed(35)
    queries = torch.randn(2, 37, 4, 32, generator=gen).to(dtype)
    cache_m = torch.randn(2, 9, 4, 32, generator=gen).to(dtype)
    cur_m = torch.randn(2, 6, 4, 32, generator=gen).to(dtype)
    full = select_topk_blocks(queries, cur_m, topk=5, cache_means=cache_m, score_chunk_tokens=32768)
    chunked = select_topk_blocks(
        queries, cur_m, topk=5, cache_means=cache_m, score_chunk_tokens=7, workspace_bytes=4096
    )
    assert torch.equal(full, chunked)

    # total_blocks <= topk returns [0, 1, ..., total_blocks - 1]
    all_sel = select_topk_blocks(queries, cur_m, topk=20, cache_means=cache_m)
    assert all_sel.shape == (2, 4, 37, 15)
    assert torch.equal(all_sel[0, 0, 0], torch.arange(15, dtype=torch.int32))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_select_topk_blocks_cuda_chunk_invariance(dtype: torch.dtype) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(36)
    queries = torch.randn(1, 65, 4, 64, device="cuda", dtype=dtype, generator=gen)
    cache_m = torch.randn(1, 11, 4, 64, device="cuda", dtype=dtype, generator=gen)
    cur_m = torch.randn(1, 7, 4, 64, device="cuda", dtype=dtype, generator=gen)

    full = select_topk_blocks(queries, cur_m, topk=6, cache_means=cache_m, score_chunk_tokens=32768)
    chunked = select_topk_blocks(
        queries, cur_m, topk=6, cache_means=cache_m, score_chunk_tokens=11, workspace_bytes=8192
    )
    assert torch.equal(full, chunked)

    # Independent stable-argsort oracle over the same dtype scores (unordered top-K set).
    all_m = torch.cat([cache_m, cur_m], dim=1)
    scores = torch.matmul(queries.transpose(1, 2), all_m.permute(0, 2, 3, 1))
    oracle = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :6].to(torch.int32)
    assert torch.equal(full.sort(dim=-1).values, oracle.sort(dim=-1).values)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dense_attention_with_lse_cuda_fa2_shapes_and_fallback(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    skip_if_no_cuda()
    scale = head_dim**-0.5
    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    for num_q in (1, 17, 1024):
        for num_k in (1, 63, 4096):
            gen = torch.Generator(device="cuda").manual_seed(num_q * 31 + num_k + head_dim)
            q = torch.randn(2, num_q, 4, head_dim, device="cuda", dtype=dtype, generator=gen)
            k = torch.randn(2, num_k, 4, head_dim, device="cuda", dtype=dtype, generator=gen)
            v = torch.randn(2, num_k, 4, head_dim, device="cuda", dtype=dtype, generator=gen)

            out, lse = dense_attention_with_lse(q, k, v, scale=scale)
            ref_out, ref_lse = _dense_attention_with_lse_pytorch(q, k, v, scale=scale)
            assert lse.shape == (2, 4, num_q) and lse.dtype == torch.float32
            torch.testing.assert_close(out.float(), ref_out.float(), atol=atol, rtol=2e-2)
            torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=1e-2)

            if num_k >= 63:
                split = num_k // 2
                o1, l1 = dense_attention_with_lse(q, k[:, :split], v[:, :split], scale=scale)
                o2, l2 = dense_attention_with_lse(q, k[:, split:], v[:, split:], scale=scale)
                merged_out, merged_lse = combine_attention_outputs(o1, l1, o2, l2)
                torch.testing.assert_close(merged_out, ref_out.float(), atol=atol, rtol=2e-2)
                torch.testing.assert_close(merged_lse, ref_lse, atol=2e-2, rtol=1e-2)

    # Non-multiple-of-8 head_dim exercises the Triton fallback cleanly on CUDA.
    q20 = torch.randn(1, 17, 2, 20, device="cuda", dtype=dtype)
    k20 = torch.randn(1, 63, 2, 20, device="cuda", dtype=dtype)
    v20 = torch.randn(1, 63, 2, 20, device="cuda", dtype=dtype)
    o20, l20 = dense_attention_with_lse(q20, k20, v20)
    ro20, rl20 = _dense_attention_with_lse_pytorch(q20, k20, v20, scale=20**-0.5)
    torch.testing.assert_close(o20.float(), ro20.float(), atol=atol, rtol=2e-2)
    torch.testing.assert_close(l20, rl20, atol=2e-2, rtol=1e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("num_blocks", "topk"),
    [(5, 3), (18, 6), (1346, 64), (2692, 64), (4097, 64), (65537, 64)],
)
def test_select_blocks_cute_and_triton_bitwise_exact_cuda(
    dtype: torch.dtype,
    num_blocks: int,
    topk: int,
) -> None:
    skip_if_no_cuda()
    if not cute_selector_available(torch.device("cuda")):
        pytest.skip("CuTe DSL radix selector unavailable on this device")

    gen = torch.Generator(device="cuda").manual_seed(num_blocks + topk)
    padded = ((num_blocks + 63) // 64) * 64
    buf = torch.randn(9, padded, device="cuda", dtype=dtype, generator=gen)
    scores = buf[:, :num_blocks]
    scores[1].fill_(1.0)
    scores[2].fill_(float("-inf"))
    scores[3, ::3] = float("nan")
    scores[4, ::2] = float("inf")
    scores[5].zero_()
    scores[5, ::2] = -0.0
    if num_blocks >= 7:
        scores[6, :7] = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 8.0, 8.0],
            device="cuda",
            dtype=dtype,
        )
    scores[7].fill_(float("-inf"))
    scores[7, 1] = -0.0
    scores[7, 2] = 0.0

    expected = select_blocks_portable(scores, topk)
    actual_cute = select_blocks_cute(scores, topk)
    assert torch.equal(actual_cute.sort(dim=-1).values, expected.sort(dim=-1).values)

    if dtype == torch.bfloat16 and num_blocks <= 4096:
        actual_triton = _select_blocks_triton(scores, topk)
        assert torch.equal(actual_triton, expected)


@pytest.mark.cuda
def test_select_blocks_cute_zero_private_imports_subprocess_cuda() -> None:
    skip_if_no_cuda()
    if not cute_selector_available(torch.device("cuda")):
        pytest.skip("CuTe DSL radix selector unavailable on this device")

    repo_root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys

FORBIDDEN = frozenset({"flash_attn", "quack", "hydra", "omegaconf"})

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in FORBIDDEN:
            raise ImportError(f"Blocked forbidden import: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())

import torch
from memor.kernels import cute_selector_available, select_blocks_cute, select_blocks_portable

assert cute_selector_available(torch.device("cuda"))
gen = torch.Generator(device="cuda").manual_seed(1346)
scores = torch.randn(32, 1346, device="cuda", dtype=torch.bfloat16, generator=gen)
scores[0].zero_()
scores[0, ::2] = -0.0
scores[1, ::5] = float("-inf")
scores[2, :4] = float("nan")
got = select_blocks_cute(scores, 64)
ref = select_blocks_portable(scores, 64)
assert torch.equal(got.sort(dim=-1).values, ref.sort(dim=-1).values)
loaded = [m for m in sys.modules if m.split(".", 1)[0] in FORBIDDEN]
assert not loaded, f"Forbidden modules loaded: {loaded}"
print("OK")
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip().endswith("OK")


# ---------------------------------------------------------------------------
# Contiguous & paged block-sparse attention tests
# ---------------------------------------------------------------------------


def _pack_contiguous_to_paged(
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int,
    *,
    cache_fraction: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``(Nkv, H, D)`` K/V into resident ``cached_bank`` and ``scratch_bank`` pages."""
    num_tokens, num_heads, head_dim = k.shape
    num_blocks = (num_tokens + block_size - 1) // block_size
    padded_tokens = num_blocks * block_size
    k_pad = k.new_zeros((padded_tokens, num_heads, head_dim))
    v_pad = v.new_zeros((padded_tokens, num_heads, head_dim))
    k_pad[:num_tokens].copy_(k)
    v_pad[:num_tokens].copy_(v)

    all_pages = torch.stack(
        [
            k_pad.transpose(0, 1).reshape(num_heads, num_blocks, block_size, head_dim),
            v_pad.transpose(0, 1).reshape(num_heads, num_blocks, block_size, head_dim),
        ],
        dim=2,
    ).reshape(num_heads * num_blocks, 2, block_size, head_dim)

    total_pages = all_pages.shape[0]
    perm = torch.randperm(total_pages, generator=torch.Generator().manual_seed(99))
    num_cached = int(total_pages * cache_fraction)
    cached_bank = all_pages[perm[:num_cached]].contiguous()
    scratch_bank = all_pages[perm[num_cached:]].contiguous()

    inv_perm = torch.empty(total_pages, dtype=torch.int32)
    inv_perm[perm] = torch.arange(total_pages, dtype=torch.int32)
    page_table = inv_perm.reshape(num_heads, num_blocks).to(k.device).contiguous()
    block_lengths = (
        (num_tokens - torch.arange(num_blocks, device=k.device, dtype=torch.int32) * block_size)
        .clamp(max=block_size)
        .contiguous()
    )
    return cached_bank, scratch_bank, page_table, block_lengths


def test_contiguous_and_paged_sparse_attention_cpu() -> None:
    gen = torch.Generator().manual_seed(40)
    block_size = 16
    num_q, num_k, num_heads, head_dim = 19, 71, 3, 16  # 5 blocks, tail length 7
    q = torch.randn(1, num_q, num_heads, head_dim, generator=gen)
    k = torch.randn(1, num_k, num_heads, head_dim, generator=gen)
    v = torch.randn(1, num_k, num_heads, head_dim, generator=gen)
    scale = head_dim**-0.5

    # Construct distinct top-K selections with partial tail block (4), -1 slots, and one all--1 row.
    selected = torch.tensor(
        [
            [4, 0, 2],
            [1, -1, 4],
            [-1, -1, -1],
        ],
        dtype=torch.int32,
    )
    selected = selected.repeat((num_q + 2) // 3, 1)[:num_q]
    selected = selected[None, None].expand(1, num_heads, num_q, 3).contiguous()

    # Explicit dense masked SDPA oracle.
    mask = torch.zeros(1, num_heads, num_q, num_k, dtype=torch.bool)
    for h in range(num_heads):
        for qi in range(num_q):
            for blk in selected[0, h, qi].tolist():
                if blk >= 0:
                    mask[0, h, qi, blk * block_size : min((blk + 1) * block_size, num_k)] = True
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * scale
    scores = scores.masked_fill(~mask, float("-inf"))
    has_any = mask.any(dim=-1)
    safe_scores = torch.where(has_any.unsqueeze(-1), scores, torch.zeros_like(scores))
    probs = torch.where(has_any.unsqueeze(-1), safe_scores.softmax(dim=-1), 0.0)
    oracle_out = torch.einsum("bhqk,bkhd->bqhd", probs, v)
    oracle_lse = torch.where(has_any, torch.logsumexp(safe_scores, dim=-1), float("-inf"))

    out, lse = block_sparse_attention(q, k, v, selected, block_size, scale=scale, return_lse=True)
    torch.testing.assert_close(out, oracle_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, oracle_lse, atol=1e-5, rtol=1e-5)
    # Row 2 was all -1: output is 0 and LSE is -inf.
    assert torch.count_nonzero(out[0, 2]) == 0 and torch.isneginf(lse[0, :, 2]).all()

    # Paged path across mixed cache (0.5), empty cache (0.0), and all-resident cache (1.0).
    for frac in (0.0, 0.5, 1.0):
        cached, scratch, page_table, lengths = _pack_contiguous_to_paged(
            k[0], v[0], block_size, cache_fraction=frac
        )
        p_out, p_lse = paged_block_sparse_attention(
            q[0],
            selected[0],
            page_table,
            lengths,
            cached,
            scratch,
            scale=scale,
            return_lse=True,
        )
        torch.testing.assert_close(p_out, out[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p_lse, lse[0].transpose(0, 1), atol=1e-6, rtol=1e-6)

    # Empty query / topk=0 edge cases.
    empty_out = block_sparse_attention(q[:, :0], k, v, selected[:, :, :0], block_size)
    assert empty_out.shape == (1, 0, num_heads, head_dim)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("large_compact", [False, True])
def test_contiguous_sparse_attention_cuda_triton_matches_pytorch(
    head_dim: int,
    dtype: torch.dtype,
    large_compact: bool,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(42)
    block_size = 64
    # large_compact exercises COMPACT=True (num_q >= 1024) and multi-head grouping (>8 heads).
    num_q = 1030 if large_compact else 67
    num_heads = 10 if large_compact else 4
    num_k = 5 * block_size + 13  # partial tail of 13 tokens
    q = torch.randn(1, num_q, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    k = torch.randn(1, num_k, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    v = torch.randn(1, num_k, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    means = compute_block_means(k, block_size)
    selected = select_topk_blocks(q, means, topk=3)
    # Inject -1 masked slots (including one fully masked row).
    selected = selected.clone()
    selected[:, :, 0, -1] = -1
    selected[:, :, 1, :] = -1
    scale = head_dim**-0.5

    out, lse = block_sparse_attention(q, k, v, selected, block_size, scale=scale, return_lse=True)
    ref_out, ref_lse = _block_sparse_attention_pytorch(q, k, v, selected, block_size, scale)

    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(out.float(), ref_out.float(), atol=atol, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=1e-2)
    assert torch.count_nonzero(out[:, 1]) == 0 and torch.isneginf(lse[:, :, 1]).all()


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_paged_sparse_attention_cuda_triton_matches_pytorch(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(44)
    block_size = 64
    num_q, num_k, num_heads = 71, 5 * block_size + 19, 4
    q = torch.randn(num_q, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    k = torch.randn(num_k, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    v = torch.randn(num_k, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    means = compute_block_means(k.unsqueeze(0), block_size)
    selected = select_topk_blocks(q.unsqueeze(0), means, topk=3)[0].clone()
    selected[:, 0, -1] = -1
    selected[:, 2, :] = -1
    cached, scratch, page_table, lengths = _pack_contiguous_to_paged(
        k, v, block_size, cache_fraction=0.5
    )
    scale = head_dim**-0.5

    out, lse = paged_block_sparse_attention(
        q, selected, page_table, lengths, cached, scratch, scale=scale, return_lse=True
    )
    ref_out, ref_lse = _paged_block_sparse_attention_pytorch(
        q, selected, page_table, lengths, cached, scratch, scale
    )

    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(out.float(), ref_out.float(), atol=atol, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=1e-2)
    assert torch.count_nonzero(out[2]) == 0 and torch.isneginf(lse[2]).all()


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_paged_equals_contiguous_sparse_attention_bitwise_cuda(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(46)
    block_size = 64
    num_q, num_k, num_heads = 97, 6 * block_size + 11, 4
    q = torch.randn(1, num_q, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    k = torch.randn(1, num_k, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    v = torch.randn(1, num_k, num_heads, head_dim, device="cuda", dtype=dtype, generator=gen)
    means = compute_block_means(k, block_size)
    selected = select_topk_blocks(q, means, topk=4).clone()
    selected[:, :, 3, -1] = -1
    selected[:, :, 5, :] = -1
    scale = head_dim**-0.5

    contig_out, contig_lse = block_sparse_attention(
        q, k, v, selected, block_size, scale=scale, return_lse=True
    )
    cached, scratch, page_table, lengths = _pack_contiguous_to_paged(
        k[0], v[0], block_size, cache_fraction=0.5
    )
    paged_out, paged_lse = paged_block_sparse_attention(
        q[0], selected[0], page_table, lengths, cached, scratch, scale=scale, return_lse=True
    )

    assert torch.equal(paged_out, contig_out[0])
    assert torch.equal(paged_lse, contig_lse[0].transpose(0, 1))


def test_sparse_heads_per_call_caps_packed_workspace_bytes() -> None:
    """Verify transient packed partial workspace stays <= 2 GiB even at Q=32K, topk=128."""
    from memor.kernels.sparse_attention import _MAX_PACKED_WORKSPACE_BYTES, _sparse_heads_per_call

    # N=1024 regime: Q=32,768, topk=128, D=128, BF16 -> 1 GiB/head -> 2 heads/call (<= 2 GiB).
    heads_1024 = _sparse_heads_per_call(1, 32_768, 32, 128, 128, torch.bfloat16)
    assert heads_1024 == 2
    assert heads_1024 * 32_768 * 128 * 128 * 2 <= _MAX_PACKED_WORKSPACE_BYTES

    # N=128 regime: Q=32,768, topk=64, D=128, BF16 -> 0.5 GiB/head -> 4 heads/call (<= 2 GiB).
    heads_128 = _sparse_heads_per_call(1, 32_768, 32, 64, 128, torch.bfloat16)
    assert heads_128 == 4
    assert heads_128 * 32_768 * 64 * 128 * 2 <= _MAX_PACKED_WORKSPACE_BYTES

    # Small query count (< 512) processes all heads in one call when within workspace budget.
    assert _sparse_heads_per_call(1, 128, 32, 64, 128, torch.bfloat16) == 32

    # Extreme single-head overflow clamps cleanly to 1 head rather than 0.
    assert _sparse_heads_per_call(1, 262_144, 32, 128, 128, torch.bfloat16) == 1


# ---------------------------------------------------------------------------
# Fused KV page projection tests
# ---------------------------------------------------------------------------


def _make_exporter_spec(
    *,
    num_heads: int,
    head_dim: int,
    embed_dim: int,
    device: str,
    mode: str,
    grid_hw: tuple[int, int] = (4, 6),
) -> ExporterSpec:
    gen = torch.Generator(device=device).manual_seed(50 if mode == "aat" else 51)
    k_w = torch.randn(num_heads, head_dim, embed_dim, device=device, generator=gen) / (
        embed_dim**0.5
    )
    v_w = torch.randn(num_heads, head_dim, embed_dim, device=device, generator=gen) / (
        embed_dim**0.5
    )
    if mode == "aat":
        # AAT exporter: LayerNorm affine + patch-first 2D RoPE on K, no key RMSNorm.
        tokens_per_view = grid_hw[0] * grid_hw[1] + 1
        return ExporterSpec(
            norm_weight=1.0 + 0.2 * torch.randn(embed_dim, device=device, generator=gen),
            norm_bias=0.1 * torch.randn(embed_dim, device=device, generator=gen),
            key_weight=k_w,
            value_weight=v_w,
            key_bias=None,
            value_bias=None,
            key_gain=None,
            key_norm_eps=0.0,
            rope=PatchRoPESpec(
                periods=make_rope_periods(head_dim, base=100.0, device=device),
                grid_hw=grid_hw,
                tokens_per_view=tokens_per_view,
            ),
        )
    assert mode == "vct"
    # VCT exporter: folded norm affine -> explicit key/value biases + ZeroCenteredHeadwiseRMSNorm.
    return ExporterSpec(
        norm_weight=None,
        norm_bias=None,
        key_weight=k_w,
        value_weight=v_w,
        key_bias=0.1 * torch.randn(num_heads, head_dim, device=device, generator=gen),
        value_bias=0.1 * torch.randn(num_heads, head_dim, device=device, generator=gen),
        key_gain=1.0 + 0.1 * torch.randn(num_heads, head_dim, device=device, generator=gen),
        key_norm_eps=1e-6,
        rope=None,
    )


@pytest.mark.parametrize("mode", ["aat", "vct"])
def test_project_kv_pages_aat_and_vct_cpu(mode: str) -> None:
    num_heads, head_dim, embed_dim, block_size = 3, 16, 48, 32
    num_tokens = 75  # 3 blocks: lengths 32, 32, 11
    gen = torch.Generator().manual_seed(55)
    raw = torch.randn(num_tokens, embed_dim, generator=gen)
    embeddings = F.layer_norm(raw, (embed_dim,), eps=1e-5)
    spec = _make_exporter_spec(
        num_heads=num_heads, head_dim=head_dim, embed_dim=embed_dim, device="cpu", mode=mode
    )

    heads = torch.tensor([0, 2, 1, 0])
    blocks = torch.tensor([0, 1, 2, 2])
    pages = project_kv_pages(
        embeddings, heads, blocks, spec, block_size=block_size, compute_dtype=torch.float32
    )
    assert pages.shape == (4, 2, block_size, head_dim)

    # Full unfolded reference over all tokens.
    operand = (
        embeddings * spec.norm_weight + spec.norm_bias
        if spec.norm_weight is not None and spec.norm_bias is not None
        else embeddings
    )
    ref_k = F.linear(
        operand,
        spec.key_weight.flatten(0, 1),
        None if spec.key_bias is None else spec.key_bias.flatten(),
    ).view(num_tokens, num_heads, head_dim)
    ref_v = F.linear(
        operand,
        spec.value_weight.flatten(0, 1),
        None if spec.value_bias is None else spec.value_bias.flatten(),
    ).view(num_tokens, num_heads, head_dim)
    if spec.key_gain is not None:
        inv_rms = torch.rsqrt(ref_k.square().mean(dim=-1, keepdim=True) + spec.key_norm_eps)
        ref_k = ref_k * inv_rms * spec.key_gain
    if spec.rope is not None:
        ref_k = rotate_keys_at_token_ids(
            ref_k,
            torch.arange(num_tokens)[:, None],
            spec.rope.periods,
            spec.rope.grid_hw,
            spec.rope.tokens_per_view,
        )

    for idx, (h, b) in enumerate(zip(heads.tolist(), blocks.tolist(), strict=True)):
        length = min(block_size, num_tokens - b * block_size)
        torch.testing.assert_close(
            pages[idx, 0, :length],
            ref_k[b * block_size : b * block_size + length, h],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            pages[idx, 1, :length],
            ref_v[b * block_size : b * block_size + length, h],
            atol=1e-5,
            rtol=1e-5,
        )
        assert torch.count_nonzero(pages[idx, :, length:]) == 0

    # keys_only + preallocated out matches bank 0 exactly.
    prealloc = torch.empty((4, block_size, head_dim), dtype=torch.float32)
    keys_only = project_kv_pages(
        embeddings, heads, blocks, spec, block_size=block_size, keys_only=True, out=prealloc
    )
    assert keys_only.data_ptr() == prealloc.data_ptr()
    assert torch.equal(keys_only, pages[:, 0])


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["aat", "vct"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_project_kv_pages_cuda_triton_matches_pytorch(
    mode: str,
    head_dim: int,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skip_if_no_cuda()
    num_heads, embed_dim, block_size = 2, 256, 64
    num_tokens = 141  # 3 blocks: lengths 64, 64, 13
    gen = torch.Generator(device="cuda").manual_seed(58)
    embeddings = F.layer_norm(
        torch.randn(num_tokens, embed_dim, device="cuda", generator=gen), (embed_dim,), eps=1e-5
    )
    spec = _make_exporter_spec(
        num_heads=num_heads, head_dim=head_dim, embed_dim=embed_dim, device="cuda", mode=mode
    )
    heads = torch.tensor([0, 1, 0, 1], device="cuda")
    blocks = torch.tensor([0, 1, 2, 2], device="cuda")

    triton_pages = project_kv_pages(
        embeddings, heads, blocks, spec, block_size=block_size, compute_dtype=dtype
    )
    triton_keys = project_kv_pages(
        embeddings, heads, blocks, spec, block_size=block_size, keys_only=True, compute_dtype=dtype
    )
    assert torch.equal(triton_keys, triton_pages[:, 0])

    # Compare against the exact PyTorch fallback on the same CUDA tensors.
    monkeypatch.setattr(kv_proj_module, "_can_use_triton_projection", lambda *_a, **_kw: False)
    ref_pages = project_kv_pages(
        embeddings, heads, blocks, spec, block_size=block_size, compute_dtype=dtype
    )

    # Zero padding on the partial tail block (block 2, length 13) must be exact.
    assert torch.count_nonzero(triton_pages[2:, :, 13:]) == 0
    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(triton_pages.float(), ref_pages.float(), atol=atol, rtol=2e-2)

    # Also verify non-tensor spec fields stay intact on replace sanity.
    assert replace(spec).key_weight.shape == (num_heads, head_dim, embed_dim)
