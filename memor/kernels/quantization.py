# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone symmetric 8-bit quantization kernels (Triton on CUDA, PyTorch on CPU).

Provides per-output-channel ``int8`` weight quantization/dequantization for W8A16
linear projections and per-(head, token) ``int8`` KV quantization/dequantization
for head-major ``[H, N, D]`` memory banks.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor

from memor._device import (
    device_context,
    device_supports_bf16,
    device_supports_fp16,
    is_xpu_available,
    resolve_triton_libdevice,
)


def triton_is_available() -> bool:
    """Return whether the ``triton`` package is importable."""
    return importlib.util.find_spec("triton") is not None


@lru_cache(maxsize=16)
def _probe_triton_device(device_type: str, device_index: int) -> bool:
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _probe_kernel(OUT):
            tl.store(OUT, 1)

        dev = torch.device(device_type, device_index)
        with device_context(dev):
            probe = torch.zeros(1, device=dev, dtype=torch.int32)
            _probe_kernel[(1,)](probe)
        return True
    except Exception:
        return False


def triton_is_usable(device: torch.device | None = None) -> bool:
    """Return whether Triton is importable and can launch kernels on ``device``."""
    if not triton_is_available() or device is None:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        index = torch.cuda.current_device() if device.index is None else device.index
        return _probe_triton_device("cuda", int(index))
    if device.type == "xpu":
        if not is_xpu_available():
            return False
        index = torch.xpu.current_device() if device.index is None else device.index
        return _probe_triton_device("xpu", int(index))
    return False


def _triton_supports_dtype(device: torch.device, dtype: torch.dtype) -> bool:
    if dtype == torch.bfloat16:
        return device_supports_bf16(device)
    if dtype == torch.float16:
        return device_supports_fp16(device)
    return False


@lru_cache(maxsize=1)
def _get_triton_quant_kernels() -> tuple[Any, Any, Any, Any]:
    import triton
    import triton.language as tl

    _libdevice = resolve_triton_libdevice()
    _has_libdevice_rint = _libdevice is not None and hasattr(_libdevice, "rint")

    if _has_libdevice_rint:

        @triton.jit
        def _rint(x):
            return _libdevice.rint(x)
    else:

        @triton.jit
        def _rint(x):
            return tl.floor(x + 0.5)

    @triton.jit
    def _dequant_w8_2d_kernel(
        W_Q,
        W_SCALE,
        W_OUT,
        N,
        K,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        mn = rn < N
        mk = rk < K
        mask = mn[:, None] & mk[None, :]
        offs = rn[:, None].to(tl.int64) * K + rk[None, :].to(tl.int64)
        wq = tl.load(W_Q + offs, mask=mask, other=0).to(tl.float32)
        ws = tl.load(W_SCALE + rn.to(tl.int64), mask=mn, other=0.0).to(tl.float32)
        tl.store(W_OUT + offs, (wq * ws[:, None]).to(W_OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _quant_kv_per_token_int8_kernel(
        X,
        OUT_Q,
        OUT_S,
        stride_xh: tl.int64,
        stride_xn: tl.int64,
        stride_qh: tl.int64,
        stride_qn: tl.int64,
        stride_sh: tl.int64,
        N,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = rows < N
        dims = tl.arange(0, D)
        x = tl.load(
            X + h * stride_xh + rows[:, None].to(tl.int64) * stride_xn + dims[None, :],
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-8)
        scale = absmax / 127.0
        q = _rint(x / scale[:, None])
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(
            OUT_Q + h * stride_qh + rows[:, None].to(tl.int64) * stride_qn + dims[None, :],
            q,
            mask=mask[:, None],
        )
        tl.store(
            OUT_S + h * stride_sh + rows.to(tl.int64),
            scale.to(OUT_S.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _dequant_kv_per_token_int8_kernel(
        Q_KV,
        S_KV,
        OUT,
        stride_qh: tl.int64,
        stride_qn: tl.int64,
        stride_sh: tl.int64,
        stride_oh: tl.int64,
        stride_on: tl.int64,
        N,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = rows < N
        dims = tl.arange(0, D)
        q = tl.load(
            Q_KV + h * stride_qh + rows[:, None].to(tl.int64) * stride_qn + dims[None, :],
            mask=mask[:, None],
            other=0,
        ).to(tl.float32)
        s = tl.load(S_KV + h * stride_sh + rows.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
        tl.store(
            OUT + h * stride_oh + rows[:, None].to(tl.int64) * stride_on + dims[None, :],
            (q * s[:, None]).to(OUT.dtype.element_ty),
            mask=mask[:, None],
        )

    return (
        triton,
        _dequant_w8_2d_kernel,
        _quant_kv_per_token_int8_kernel,
        _dequant_kv_per_token_int8_kernel,
    )


def quantize_per_channel_int8(
    weight: Tensor,
    *,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Quantize a 2-D ``[N, K]`` weight tensor to symmetric per-row ``(int8, float32_scale)``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2-D weight matrix, got shape {tuple(weight.shape)}.")
    target_device = weight.device if device is None else device
    with torch.no_grad(), torch.autocast(device_type=target_device.type, enabled=False):
        w_f32 = weight.detach().to(device=target_device, dtype=torch.float32)
        absmax = w_f32.abs().amax(dim=1).clamp_min(1e-8)
        scale = (absmax / 127.0).contiguous()
        quantized = (
            torch.round(w_f32 * (127.0 / absmax[:, None]))
            .clamp_(-127.0, 127.0)
            .to(torch.int8)
            .contiguous()
        )
        del w_f32, absmax
    return quantized, scale


def dequantize_per_channel_int8(w_q: Tensor, w_scale: Tensor, dtype: torch.dtype) -> Tensor:
    """Dequantize ``[N, K]`` ``int8`` weights and ``[N]`` FP32 scales into ``dtype``."""
    rows, cols = w_q.shape
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols), device=w_q.device, dtype=dtype)
    if (
        dtype in (torch.bfloat16, torch.float16)
        and w_q.device.type in ("cuda", "xpu")
        and w_q.is_contiguous()
        and w_scale.is_contiguous()
        and triton_is_usable(w_q.device)
        and _triton_supports_dtype(w_q.device, dtype)
    ):
        triton_mod, kernel, _, _ = _get_triton_quant_kernels()
        with device_context(w_q.device):
            out = torch.empty((rows, cols), device=w_q.device, dtype=dtype)
            block_n, block_k = 16, 256
            grid = (triton_mod.cdiv(rows, block_n), triton_mod.cdiv(cols, block_k))
            kernel[grid](
                w_q, w_scale, out, rows, cols, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=4
            )
            return out
    return (w_q.to(torch.float32) * w_scale.to(torch.float32).unsqueeze(1)).to(dtype)


def quantize_kv_per_token_int8(
    x: Tensor,
    out_q: Tensor | None = None,
    out_s: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Quantize head-major ``[H, N, D]`` K or V tensors to ``(int8 [H, N, D], float16 [H, N])``."""
    if x.ndim != 3:
        raise ValueError(f"Expected head-major [H, N, D] tensor, got shape {tuple(x.shape)}.")
    heads, tokens, head_dim = x.shape
    if out_q is None:
        out_q = torch.empty((heads, tokens, head_dim), device=x.device, dtype=torch.int8)
    if out_s is None:
        out_s = torch.empty((heads, tokens), device=x.device, dtype=torch.float16)
    if tokens == 0:
        return out_q, out_s
    if (
        x.device.type in ("cuda", "xpu")
        and head_dim >= 1
        and (head_dim & (head_dim - 1)) == 0
        and head_dim <= 256
        and x.stride(-1) == 1
        and out_q.stride(-1) == 1
        and out_s.stride(-1) == 1
        and triton_is_usable(x.device)
    ):
        triton_mod, _, quant_kernel, _ = _get_triton_quant_kernels()
        block_n = 64
        with device_context(x.device):
            quant_kernel[(triton_mod.cdiv(tokens, block_n), heads)](
                x,
                out_q,
                out_s,
                x.stride(0),
                x.stride(1),
                out_q.stride(0),
                out_q.stride(1),
                out_s.stride(0),
                tokens,
                D=head_dim,
                BLOCK_N=block_n,
                num_warps=4,
            )
        return out_q, out_s
    with torch.autocast(device_type=x.device.type, enabled=False):
        x_f32 = x.to(torch.float32)
        absmax = x_f32.abs().amax(dim=-1).clamp_min(1e-8)
        scale = absmax / 127.0
        out_q.copy_(torch.round(x_f32 / scale.unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8))
        out_s.copy_(scale.to(out_s.dtype))
    return out_q, out_s


def dequantize_kv_per_token_int8(q_kv: Tensor, s_kv: Tensor, dtype: torch.dtype) -> Tensor:
    """Dequantize head-major ``[H, N, D]`` ``int8`` K/V slices to ``dtype``."""
    if q_kv.ndim == 3 and s_kv.ndim == 2:
        heads, tokens, head_dim = q_kv.shape
        if tokens == 0:
            return torch.empty((heads, 0, head_dim), device=q_kv.device, dtype=dtype)
        if (
            dtype in (torch.bfloat16, torch.float16)
            and q_kv.device.type in ("cuda", "xpu")
            and s_kv.device == q_kv.device
            and head_dim >= 1
            and (head_dim & (head_dim - 1)) == 0
            and head_dim <= 256
            and q_kv.stride(-1) == 1
            and s_kv.stride(-1) == 1
            and triton_is_usable(q_kv.device)
            and _triton_supports_dtype(q_kv.device, dtype)
        ):
            triton_mod, _, _, dequant_kernel = _get_triton_quant_kernels()
            block_n = 64
            with device_context(q_kv.device):
                out = torch.empty((heads, tokens, head_dim), device=q_kv.device, dtype=dtype)
                dequant_kernel[(triton_mod.cdiv(tokens, block_n), heads)](
                    q_kv,
                    s_kv,
                    out,
                    q_kv.stride(0),
                    q_kv.stride(1),
                    s_kv.stride(0),
                    out.stride(0),
                    out.stride(1),
                    tokens,
                    D=head_dim,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
                return out
    return (q_kv.to(torch.float32) * s_kv.to(torch.float32).unsqueeze(-1)).to(dtype)
