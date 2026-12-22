# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fused head/block KV reprojection kernel from standardized embeddings.

Projects selected ``(head, block)`` pages directly from a standardized
``(num_tokens, embed_dim)`` embedding bank into ``(P, 2, block_size, head_dim)``
(or K-only ``(P, block_size, head_dim)``) pages, preserving the exact Memor
operation order:

    standardized embedding (FP32)
      -> optional LayerNorm affine (skipped when folded into the weights)
      -> cast to compute_dtype
      -> head projection + optional bias -> round to compute_dtype
      -> optional key post-projection RMSNorm (VCT exporter) -> round
      -> optional patch-first 2D axial RoPE on K (AAT exporter)
      -> zero padding beyond num_tokens
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from memor._device import resolve_triton_libdevice
from memor.kernels.quantization import triton_is_usable

from .rope import rotate_keys_at_token_ids

try:
    import triton
    import triton.language as tl

    libdevice = resolve_triton_libdevice()
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs without Triton
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

if _HAS_TRITON:
    if libdevice is not None and hasattr(libdevice, "sin") and hasattr(libdevice, "cos"):

        @triton.jit
        def _triton_sin(x):
            return libdevice.sin(x)

        @triton.jit
        def _triton_cos(x):
            return libdevice.cos(x)
    else:

        @triton.jit
        def _triton_sin(x):
            return tl.sin(x)

        @triton.jit
        def _triton_cos(x):
            return tl.cos(x)


@dataclass(frozen=True)
class PatchRoPESpec:
    """Patch-first 2D RoPE geometry for AAT KV page projection."""

    periods: Tensor
    grid_hw: tuple[int, int]
    tokens_per_view: int


@dataclass(frozen=True)
class ExporterSpec:
    """Head-major projection parameters for one KV exporter site."""

    norm_weight: Tensor | None
    norm_bias: Tensor | None
    key_weight: Tensor  # (H, D, C)
    value_weight: Tensor  # (H, D, C)
    key_bias: Tensor | None = None  # (H, D)
    value_bias: Tensor | None = None  # (H, D)
    key_gain: Tensor | None = None  # (H, D) FP32 effective gain (1 + weight)
    key_norm_eps: float = 0.0
    rope: PatchRoPESpec | None = None


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["TOKENS", "HEIGHT", "WIDTH", "VIEW"])
    def _project_kv_pages_kernel(
        Embeddings,
        TokenMean,
        TokenInvStd,
        Heads,
        Blocks,
        Gamma,
        Beta,
        Weight,
        Bias,
        Gain,
        Periods,
        Output,
        TOKENS,
        HEIGHT,
        WIDTH,
        VIEW,
        INPUT_DIM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_BANKS: tl.constexpr,
        BANK_IDX: tl.constexpr,
        HAS_STANDARDIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_KEY_NORM: tl.constexpr,
        HAS_AFFINE: tl.constexpr,
        KEY_NORM_EPS: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        page = tl.program_id(0).to(tl.int64)
        head = tl.load(Heads + page).to(tl.int64)
        block = tl.load(Blocks + page).to(tl.int64)
        rows = tl.program_id(1) * TILE_M + tl.arange(0, TILE_M)
        token = block * BLOCK_SIZE + rows
        columns = tl.arange(0, HEAD_DIM)
        inner = tl.arange(0, TILE_K)

        if HAS_STANDARDIZE:
            row_mask = token < TOKENS
            tok_mean = tl.load(TokenMean + token, mask=row_mask, other=0.0).to(tl.float32)
            tok_inv_std = tl.load(TokenInvStd + token, mask=row_mask, other=0.0).to(tl.float32)

        accumulator = tl.zeros((TILE_M, HEAD_DIM), dtype=tl.float32)
        for first in range(tl.cdiv(INPUT_DIM, TILE_K)):
            channel = first * TILE_K + inner
            h = tl.load(
                Embeddings + token[:, None] * INPUT_DIM + channel[None, :],
                mask=(token[:, None] < TOKENS) & (channel[None, :] < INPUT_DIM),
                other=0.0,
            ).to(tl.float32)
            if HAS_STANDARDIZE:
                h = (h - tok_mean[:, None]) * tok_inv_std[:, None]
            if HAS_AFFINE:
                gamma = tl.load(Gamma + channel, mask=channel < INPUT_DIM, other=0.0).to(tl.float32)
                beta = tl.load(Beta + channel, mask=channel < INPUT_DIM, other=0.0).to(tl.float32)
                operand = (h * gamma[None, :] + beta[None, :]).to(Output.dtype.element_ty)
            else:
                operand = h.to(Output.dtype.element_ty)
            weights = tl.load(
                Weight + (head * HEAD_DIM + columns[None, :]) * INPUT_DIM + channel[:, None],
                mask=channel[:, None] < INPUT_DIM,
                other=0.0,
            ).to(Output.dtype.element_ty)
            accumulator += tl.dot(operand, weights)

        if HAS_BIAS:
            bias = (
                tl.load(Bias + head * HEAD_DIM + columns).to(Output.dtype.element_ty).to(tl.float32)
            )
            accumulator += bias[None, :]

        projected = accumulator.to(Output.dtype.element_ty).to(tl.float32)

        if HAS_KEY_NORM:
            inv_rms = tl.rsqrt(tl.sum(projected * projected, axis=1) / HEAD_DIM + KEY_NORM_EPS)
            gain = tl.load(Gain + head * HEAD_DIM + columns).to(tl.float32)
            projected = (
                (projected * inv_rms[:, None] * gain[None, :])
                .to(Output.dtype.element_ty)
                .to(tl.float32)
            )

        if HAS_ROPE:
            half_dim: tl.constexpr = HEAD_DIM // 2
            quarter_dim: tl.constexpr = HEAD_DIM // 4
            channel_half = columns % half_dim
            frequency = channel_half % quarter_dim
            period = tl.load(Periods + frequency).to(tl.float32)
            position = token % VIEW
            y = ((position // WIDTH).to(tl.float32) + 0.5) / HEIGHT * 2.0 - 1.0
            x = ((position % WIDTH).to(tl.float32) + 0.5) / WIDTH * 2.0 - 1.0
            coordinate = tl.where(channel_half[None, :] < quarter_dim, y[:, None], x[:, None])
            angle = coordinate * 6.283185307179586 / period[None, :]
            cosine, sine = _triton_cos(angle), _triton_sin(angle)
            partner_columns = tl.broadcast_to(
                ((columns + half_dim) % HEAD_DIM)[None, :], (TILE_M, HEAD_DIM)
            )
            partner = tl.gather(projected, partner_columns, axis=1)
            rotated = tl.where(
                columns[None, :] < half_dim,
                projected * cosine - partner * sine,
                projected * cosine + partner * sine,
            )
            projected = tl.where(position[:, None] < HEIGHT * WIDTH, rotated, projected)

        destination = (
            (page * NUM_BANKS + BANK_IDX) * BLOCK_SIZE + rows[:, None]
        ) * HEAD_DIM + columns[None, :]
        tl.store(
            Output + destination,
            tl.where(token[:, None] < TOKENS, projected, 0.0).to(Output.dtype.element_ty),
            mask=rows[:, None] < BLOCK_SIZE,
        )


def _can_use_triton_projection(
    embeddings: Tensor,
    out: Tensor,
    spec: ExporterSpec,
    block_size: int,
) -> bool:
    head_dim = spec.key_weight.shape[1]
    return (
        _HAS_TRITON
        and embeddings.device.type in ("cuda", "xpu")
        and out.device == embeddings.device
        and triton_is_usable(embeddings.device)
        and out.is_contiguous()
        and out.dtype in (torch.float16, torch.bfloat16)
        and spec.key_weight.is_contiguous()
        and spec.value_weight.is_contiguous()
        and head_dim >= 16
        and (head_dim & (head_dim - 1)) == 0
        and block_size >= 16
    )


@torch.no_grad()
def project_kv_pages(
    embeddings: Tensor,
    heads: Tensor,
    blocks: Tensor,
    spec: ExporterSpec,
    *,
    block_size: int,
    keys_only: bool = False,
    out: Tensor | None = None,
    compute_dtype: torch.dtype | None = None,
    token_mean: Tensor | None = None,
    token_inv_std: Tensor | None = None,
) -> Tensor:
    """Project paired ``(head, block)`` IDs into ``(P, 2, S, D)`` (or K-only ``(P, S, D)``).

    Args:
        embeddings: ``(num_tokens, C)`` standardized or raw embeddings. When
            ``token_mean`` and ``token_inv_std`` are provided, raw embeddings are
            standardized on the fly in FP32 without modifying ``embeddings``.
        heads: ``(P,)`` int64/int32 head indices.
        blocks: ``(P,)`` int64/int32 block indices.
        spec: Exporter parameters for one site.
        block_size: Tokens per block ``S``.
        keys_only: When True, compute only K into ``(P, S, D)``.
        out: Optional preallocated destination tensor.
        compute_dtype: Output/projection dtype when ``out`` is omitted.
        token_mean: Optional ``(num_tokens,)`` FP32 per-token means for on-the-fly LayerNorm.
        token_inv_std: Optional ``(num_tokens,)`` FP32 per-token inverse stds for LayerNorm.
    """
    if (token_mean is None) != (token_inv_std is None):
        raise ValueError("token_mean and token_inv_std must either both be set or both be None.")
    has_standardize = token_mean is not None and token_inv_std is not None

    num_pages = heads.numel()
    head_dim = spec.key_weight.shape[1]
    target_dtype = out.dtype if out is not None else (compute_dtype or embeddings.dtype)
    expected_shape = (
        (num_pages, block_size, head_dim) if keys_only else (num_pages, 2, block_size, head_dim)
    )
    if out is None:
        out = torch.empty(expected_shape, device=embeddings.device, dtype=target_dtype)
    if tuple(out.shape) != expected_shape:
        raise ValueError(f"Expected output shape {expected_shape}, got {tuple(out.shape)}.")
    if num_pages == 0:
        return out

    if _can_use_triton_projection(embeddings, out, spec, block_size):
        input_dim = spec.key_weight.shape[2]
        rope = spec.rope
        grid_hw = (1, 1) if rope is None else rope.grid_hw
        heads_c = heads.contiguous()
        blocks_c = blocks.contiguous()
        embeddings_c = embeddings.contiguous()
        mean_c = token_mean.contiguous() if token_mean is not None else embeddings_c
        inv_std_c = token_inv_std.contiguous() if token_inv_std is not None else embeddings_c
        tile_m = 16
        tile_k = 32
        for bank_idx, weight, bias in (
            (0, spec.key_weight, spec.key_bias),
            (1, spec.value_weight, spec.value_bias),
        ):
            if bank_idx == 1 and keys_only:
                break
            _project_kv_pages_kernel[(num_pages, triton.cdiv(block_size, tile_m))](
                embeddings_c,
                mean_c,
                inv_std_c,
                heads_c,
                blocks_c,
                spec.norm_weight if spec.norm_weight is not None else weight,
                spec.norm_bias if spec.norm_bias is not None else weight,
                weight,
                bias if bias is not None else weight,
                spec.key_gain if spec.key_gain is not None else weight,
                rope.periods.contiguous() if rope is not None else weight,
                out,
                embeddings_c.shape[0],
                grid_hw[0],
                grid_hw[1],
                1 if rope is None else rope.tokens_per_view,
                INPUT_DIM=input_dim,
                HEAD_DIM=head_dim,
                BLOCK_SIZE=block_size,
                NUM_BANKS=1 if keys_only else 2,
                BANK_IDX=bank_idx,
                HAS_STANDARDIZE=has_standardize,
                HAS_BIAS=bias is not None,
                HAS_KEY_NORM=bank_idx == 0 and spec.key_gain is not None,
                HAS_AFFINE=spec.norm_weight is not None,
                KEY_NORM_EPS=spec.key_norm_eps,
                HAS_ROPE=bank_idx == 0 and rope is not None,
                TILE_M=tile_m,
                TILE_K=tile_k,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out

    # Exact PyTorch fallback (CPU, FP32, or small test shapes).
    device = embeddings.device
    offsets = torch.arange(block_size, device=device)
    for first in range(0, num_pages, 16):
        last = min(first + 16, num_pages)
        head_ids = heads[first:last].long()
        token_ids = blocks[first:last, None].long() * block_size + offsets[None, :]
        valid = token_ids < embeddings.shape[0]
        safe_ids = token_ids.clamp_max(max(embeddings.shape[0] - 1, 0))
        normalized = embeddings[safe_ids].float()
        with torch.autocast(device_type=device.type, enabled=False):
            if has_standardize:
                assert token_mean is not None and token_inv_std is not None
                normalized = (normalized - token_mean[safe_ids].float()[..., None]) * token_inv_std[
                    safe_ids
                ].float()[..., None]
            if spec.norm_weight is None:
                operand = normalized.to(target_dtype)
            else:
                assert spec.norm_bias is not None
                operand = (normalized * spec.norm_weight.float() + spec.norm_bias.float()).to(
                    target_dtype
                )

            k_weight = spec.key_weight[head_ids].to(target_dtype).transpose(1, 2)
            if spec.key_bias is None:
                keys = torch.bmm(operand, k_weight)
            else:
                keys = torch.baddbmm(
                    spec.key_bias[head_ids, None].to(target_dtype), operand, k_weight
                )
            if spec.key_gain is not None:
                k32 = keys.float()
                inv_rms = torch.rsqrt(k32.square().mean(dim=-1, keepdim=True) + spec.key_norm_eps)
                keys = (k32 * inv_rms * spec.key_gain[head_ids, None].float()).to(target_dtype)
            if spec.rope is not None:
                keys = rotate_keys_at_token_ids(
                    keys,
                    token_ids,
                    spec.rope.periods,
                    spec.rope.grid_hw,
                    spec.rope.tokens_per_view,
                )
            keys.masked_fill_(~valid[..., None], 0)
            if keys_only:
                out[first:last].copy_(keys)
                continue

            v_weight = spec.value_weight[head_ids].to(target_dtype).transpose(1, 2)
            if spec.value_bias is None:
                values = torch.bmm(operand, v_weight)
            else:
                values = torch.baddbmm(
                    spec.value_bias[head_ids, None].to(target_dtype), operand, v_weight
                )
            values.masked_fill_(~valid[..., None], 0)
            out[first:last, 0].copy_(keys)
            out[first:last, 1].copy_(values)
    return out
