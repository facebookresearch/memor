# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared transformer building blocks for Memor inference."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memor.kernels.attention import dense_attention
from memor.kernels.rope import apply_rope_2d

# Signature of a VCT cross-attention KV reader:
# (query: [Q, H, D], softmax_scale: float) -> attended [Q, H, D].
KVReadFn = Callable[[Tensor, float], Tensor]


def linear_in_dtype(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    compute_dtype: torch.dtype,
) -> Tensor:
    """Apply ``F.linear`` with explicit operand rounding to ``compute_dtype``."""
    w = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
    b = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))
    x_in = x if x.dtype == compute_dtype else x.to(compute_dtype)
    return F.linear(x_in, w, b)


def apply_linear(
    x: Tensor,
    linear: nn.Linear,
    compute_dtype: torch.dtype,
    *,
    row_slice: slice | None = None,
) -> Tensor:
    """Apply ``linear`` (plain ``nn.Linear`` or dequantizing subclass) in ``compute_dtype``."""
    dequantize = getattr(linear, "dequantize_weight", None)
    if dequantize is not None:
        w = dequantize(compute_dtype, row_slice=row_slice)
        eff_bias = getattr(linear, "effective_bias", None)
        if eff_bias is not None:
            b = eff_bias(compute_dtype, row_slice=row_slice)
        else:
            raw_b = linear.bias
            b = None if raw_b is None else (raw_b if row_slice is None else raw_b[row_slice])
            if b is not None and b.dtype != compute_dtype:
                b = b.to(compute_dtype)
        x_in = x if x.dtype == compute_dtype else x.to(compute_dtype)
        return F.linear(x_in, w, b)
    weight = linear.weight if row_slice is None else linear.weight[row_slice]
    bias = (
        None
        if linear.bias is None
        else (linear.bias if row_slice is None else linear.bias[row_slice])
    )
    return linear_in_dtype(x, weight, bias, compute_dtype)


class LayerScale(nn.Module):
    """Per-channel LayerScale multiplication (``x * gamma`` in FP32)."""

    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_values)))

    def forward(self, x: Tensor) -> Tensor:
        return x.float() * self.gamma.float()


class ZeroCenteredHeadwiseRMSNorm(nn.Module):
    """Head-wise RMSNorm with zero-centered gain ``1 + weight`` computed in FP32.

    Statistics and gain multiplication run in FP32, then cast back to the
    input dtype to preserve BF16/FP16 attention operands.
    """

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(head_dim))

    def forward(self, value: Tensor) -> Tensor:
        with torch.autocast(device_type=value.device.type, enabled=False):
            work = value.float()
            inv_rms = torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + self.eps)
            scaled = work * inv_rms * (1.0 + self.weight.float())
            return scaled.to(value.dtype)


class SwiGLU(nn.Module):
    """Fused SwiGLU FFN: ``w3(silu(gate) * value)`` where ``w12`` packs ``[gate, value]``."""

    def __init__(self, dim: int, hidden_dim: int, *, bias: bool = True) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor, *, compute_dtype: torch.dtype | None = None) -> Tensor:
        if compute_dtype is None:
            gate_val = self.w12(x)
            gate, value = gate_val.chunk(2, dim=-1)
            hidden = F.silu(gate)
            hidden.mul_(value)
            del gate_val, gate, value
            return self.w3(hidden)
        gate_val = apply_linear(x, self.w12, compute_dtype)
        gate, value = gate_val.chunk(2, dim=-1)
        hidden = F.silu(gate)
        hidden.mul_(value)
        del gate_val, gate, value
        return apply_linear(hidden, self.w3, compute_dtype)


class SelfAttention(nn.Module):
    """Multi-head self-attention with fused QKV projection and optional 2D axial RoPE."""

    def __init__(self, dim: int, num_heads: int, *, qkv_bias: bool = False) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        x: Tensor,
        *,
        compute_dtype: torch.dtype,
        rope_periods: Tensor | None = None,
        grid_hw: tuple[int, int] | None = None,
        tokens_per_view: int | None = None,
        specials_first: bool = False,
    ) -> Tensor:
        batch, num_tokens, _ = x.shape
        qkv = apply_linear(x, self.qkv, compute_dtype)
        q, k, v = qkv.reshape(batch, num_tokens, 3, self.num_heads, self.head_dim).unbind(dim=2)
        if rope_periods is not None:
            assert grid_hw is not None and tokens_per_view is not None
            q, k = apply_rope_2d(
                q,
                k,
                rope_periods,
                grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=specials_first,
            )
        attended = dense_attention(q, k, v, scale=self.scale).reshape(batch, num_tokens, self.dim)
        return apply_linear(attended, self.proj, compute_dtype)


class SelfAttentionBlock(nn.Module):
    """Pre-norm self-attention + SwiGLU block with LayerScale and FP32 residual stream."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        *,
        qkv_bias: bool = False,
        layer_scale_init: float = 1e-5,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = SelfAttention(dim, num_heads, qkv_bias=qkv_bias)
        self.ls1 = LayerScale(dim, init_values=layer_scale_init)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, mlp_hidden_dim, bias=True)
        self.ls2 = LayerScale(dim, init_values=layer_scale_init)

    def forward(
        self,
        x: Tensor,
        *,
        compute_dtype: torch.dtype,
        rope_periods: Tensor | None = None,
        grid_hw: tuple[int, int] | None = None,
        tokens_per_view: int | None = None,
        specials_first: bool = False,
        layer_scale_folded: bool = False,
    ) -> Tensor:
        residual = x.to(dtype=torch.float32, copy=True)
        with torch.autocast(device_type=x.device.type, enabled=False):
            ln1 = F.layer_norm(
                residual,
                (self.norm1.weight.numel(),),
                self.norm1.weight.float(),
                self.norm1.bias.float(),
                self.norm1.eps,
            )
            ln1_in = ln1 if ln1.dtype == compute_dtype else ln1.to(compute_dtype)
            del ln1
            attn_out = self.attn(
                ln1_in,
                compute_dtype=compute_dtype,
                rope_periods=rope_periods,
                grid_hw=grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=specials_first,
            )
            del ln1_in
            residual.add_(attn_out if layer_scale_folded else self.ls1(attn_out))
            del attn_out

            ln2 = F.layer_norm(
                residual,
                (self.norm2.weight.numel(),),
                self.norm2.weight.float(),
                self.norm2.bias.float(),
                self.norm2.eps,
            )
            ln2_in = ln2 if ln2.dtype == compute_dtype else ln2.to(compute_dtype)
            del ln2
            mlp_out = self.mlp(ln2_in, compute_dtype=compute_dtype)
            del ln2_in
            residual.add_(mlp_out if layer_scale_folded else self.ls2(mlp_out))
            del mlp_out
            return residual


class CrossAttentionReader(nn.Module):
    """Cross-attention reader block reading pre-projected K/V from a shared exporter cache."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool = False,
        qk_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.projq = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = ZeroCenteredHeadwiseRMSNorm(self.head_dim, eps=qk_norm_eps)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        x: Tensor,
        kv_read: KVReadFn,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        batch, num_q, _ = x.shape
        q = apply_linear(x, self.projq, compute_dtype)
        q = q.reshape(batch * num_q, self.num_heads, self.head_dim)
        q = self.q_norm(q)
        attended = kv_read(q, self.scale).reshape(batch, num_q, self.dim)
        return apply_linear(attended, self.proj, compute_dtype)


class VCTBlock(nn.Module):
    """View-Context Transformer block (either CA-only or CA-then-SA) with FP32 residual."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        *,
        with_self_attention: bool,
        qkv_bias: bool = False,
        layer_scale_init: float = 1e-5,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.with_self_attention = bool(with_self_attention)
        if self.with_self_attention:
            self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
            self.attn = SelfAttention(dim, num_heads, qkv_bias=qkv_bias)
            self.ls1 = LayerScale(dim, init_values=layer_scale_init)

        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.cross_attn = CrossAttentionReader(
            dim,
            num_heads,
            qkv_bias=qkv_bias,
            qk_norm_eps=qk_norm_eps,
        )
        self.ls2 = LayerScale(dim, init_values=layer_scale_init)

        self.norm3 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, mlp_hidden_dim, bias=True)
        self.ls3 = LayerScale(dim, init_values=layer_scale_init)

    def forward(
        self,
        x: Tensor,
        kv_read: KVReadFn,
        *,
        compute_dtype: torch.dtype,
        layer_scale_folded: bool = False,
    ) -> Tensor:
        residual = x.to(dtype=torch.float32, copy=True)
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Cross-attention runs first (both CA-only and Pose CA-then-SA decoders).
            ln2 = F.layer_norm(
                residual,
                (self.norm2.weight.numel(),),
                self.norm2.weight.float(),
                self.norm2.bias.float(),
                self.norm2.eps,
            )
            ln2_in = ln2 if ln2.dtype == compute_dtype else ln2.to(compute_dtype)
            del ln2
            cross_out = self.cross_attn(ln2_in, kv_read, compute_dtype=compute_dtype)
            del ln2_in
            residual.add_(cross_out if layer_scale_folded else self.ls2(cross_out))
            del cross_out

            if self.with_self_attention:
                ln1 = F.layer_norm(
                    residual,
                    (self.norm1.weight.numel(),),
                    self.norm1.weight.float(),
                    self.norm1.bias.float(),
                    self.norm1.eps,
                )
                ln1_in = ln1 if ln1.dtype == compute_dtype else ln1.to(compute_dtype)
                del ln1
                sa_out = self.attn(ln1_in, compute_dtype=compute_dtype)
                del ln1_in
                residual.add_(sa_out if layer_scale_folded else self.ls1(sa_out))
                del sa_out

            ln3 = F.layer_norm(
                residual,
                (self.norm3.weight.numel(),),
                self.norm3.weight.float(),
                self.norm3.bias.float(),
                self.norm3.eps,
            )
            ln3_in = ln3 if ln3.dtype == compute_dtype else ln3.to(compute_dtype)
            del ln3
            mlp_out = self.mlp(ln3_in, compute_dtype=compute_dtype)
            del ln3_in
            residual.add_(mlp_out if layer_scale_folded else self.ls3(mlp_out))
            del mlp_out
            return residual
