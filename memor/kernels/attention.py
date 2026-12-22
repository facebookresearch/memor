# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dense scaled dot-product attention and exact LSE merging for chunked KV reads."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from memor.kernels.quantization import triton_is_usable

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

if _HAS_TRITON:
    _LOG2E = tl.constexpr(1.4426950408889634)

    @triton.jit(do_not_specialize=["NUM_Q", "NUM_K"])
    def _dense_attn_lse_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        OUT_ptr,
        LSE_ptr,
        NUM_Q,
        NUM_K,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        D_BLOCK: tl.constexpr,
        QB_stride: tl.int64,
        QN_stride: tl.int64,
        QH_stride: tl.int64,
        KB_stride: tl.int64,
        KN_stride: tl.int64,
        KH_stride: tl.int64,
        VB_stride: tl.int64,
        VN_stride: tl.int64,
        VH_stride: tl.int64,
        OB_stride: tl.int64,
        ON_stride: tl.int64,
        OH_stride: tl.int64,
        softmax_scale: tl.float32,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """FlashAttention-2 online-softmax forward returning output and natural-log LSE."""
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        batch = bh // NUM_HEADS
        head = bh % NUM_HEADS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < NUM_Q
        offs_d = tl.arange(0, D_BLOCK)
        d_mask = offs_d < HEAD_DIM

        q_base = Q_ptr + batch.to(tl.int64) * QB_stride + head.to(tl.int64) * QH_stride
        q = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * QN_stride + offs_d[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        k_base = K_ptr + batch.to(tl.int64) * KB_stride + head.to(tl.int64) * KH_stride
        v_base = V_ptr + batch.to(tl.int64) * VB_stride + head.to(tl.int64) * VH_stride

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D_BLOCK], dtype=tl.float32)

        for start_n in range(0, NUM_K, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < NUM_K
            k = tl.load(
                k_base + offs_n[None, :].to(tl.int64) * KN_stride + offs_d[:, None],
                mask=n_mask[None, :] & d_mask[:, None],
                other=0.0,
            )
            scores = tl.dot(q, k) * softmax_scale
            scores = tl.where(n_mask[None, :], scores, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
            safe_max = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            probs = tl.math.exp2((scores - safe_max[:, None]) * _LOG2E)
            alpha = tl.math.exp2((m_i - safe_max) * _LOG2E)
            l_i = l_i * alpha + tl.sum(probs, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * VN_stride + offs_d[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(probs.to(v.dtype), v)
            m_i = m_ij

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        acc = acc / l_safe[:, None]
        lse = tl.where(l_i == 0.0, float("-inf"), m_i + tl.math.log2(l_safe) / _LOG2E)

        out_base = OUT_ptr + batch.to(tl.int64) * OB_stride + head.to(tl.int64) * OH_stride
        tl.store(
            out_base + offs_m[:, None].to(tl.int64) * ON_stride + offs_d[None, :],
            acc.to(OUT_ptr.dtype.element_ty),
            mask=m_mask[:, None] & d_mask[None, :],
        )
        lse_base = LSE_ptr + (batch.to(tl.int64) * NUM_HEADS + head.to(tl.int64)) * NUM_Q
        tl.store(lse_base + offs_m, lse, mask=m_mask)


def dense_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
) -> Tensor:
    """Dense scaled dot-product attention on ``(B, N, H, D)`` tensors."""
    if q.shape[1] == 0:
        return torch.empty_like(q)
    scale_value = q.shape[-1] ** -0.5 if scale is None else float(scale)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        scale=scale_value,
    )
    return out.transpose(1, 2).contiguous()


def _dense_attention_with_lse_pytorch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float,
    kv_chunk_size: int = 1024,
) -> tuple[Tensor, Tensor]:
    """Exact FP32 chunked online-softmax fallback returning ``(out, lse)``."""
    batch, num_q, num_heads, head_dim = q.shape
    num_k = k.shape[1]
    if num_q == 0 or num_k == 0:
        out = torch.zeros_like(q)
        lse = torch.full(
            (batch, num_heads, num_q), float("-inf"), device=q.device, dtype=torch.float32
        )
        return out, lse

    with torch.autocast(device_type=q.device.type, enabled=False):
        q_f = q.transpose(1, 2).float() * scale  # (B, H, Nq, D)
        running_max = torch.full(
            (batch, num_heads, num_q), float("-inf"), device=q.device, dtype=torch.float32
        )
        running_sum = torch.zeros((batch, num_heads, num_q), device=q.device, dtype=torch.float32)
        running_acc = torch.zeros(
            (batch, num_heads, num_q, head_dim), device=q.device, dtype=torch.float32
        )
        for start in range(0, num_k, kv_chunk_size):
            end = min(start + kv_chunk_size, num_k)
            k_chunk = k[:, start:end].transpose(1, 2).float()
            v_chunk = v[:, start:end].transpose(1, 2).float()
            scores = torch.matmul(q_f, k_chunk.transpose(-1, -2))  # (B, H, Nq, chunk)
            chunk_max = scores.max(dim=-1).values
            new_max = torch.maximum(running_max, chunk_max)
            safe_max = torch.where(torch.isneginf(new_max), torch.zeros_like(new_max), new_max)
            alpha = torch.exp(running_max - safe_max)
            weights = torch.exp(scores - safe_max.unsqueeze(-1))
            running_sum = running_sum * alpha + weights.sum(dim=-1)
            running_acc = running_acc * alpha.unsqueeze(-1) + torch.matmul(weights, v_chunk)
            running_max = new_max

        safe_sum = torch.where(running_sum == 0.0, torch.ones_like(running_sum), running_sum)
        out = (running_acc / safe_sum.unsqueeze(-1)).transpose(1, 2).to(q.dtype).contiguous()
        lse = torch.where(
            running_sum == 0.0,
            torch.full_like(running_max, float("-inf")),
            running_max + torch.log(safe_sum),
        )
        return out, lse


def dense_attention_with_lse(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    scale: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Dense attention returning ``(output [B, Nq, H, D], lse [B, H, Nq] FP32)``.

    Uses PyTorch's built-in FlashAttention-2 CUDA op on SM >= 8.0 FP16/BF16
    inputs with ``head_dim <= 256`` divisible by 8, falls back to a Triton
    FlashAttention-2 kernel for other CUDA FP16/BF16 shapes, and uses exact
    chunked FP32 online softmax on CPU or FP32 inputs.
    """
    batch, num_q, num_heads, head_dim = q.shape
    num_k = k.shape[1]
    scale_value = head_dim**-0.5 if scale is None else float(scale)

    if num_q == 0 or num_k == 0:
        out = torch.zeros_like(q)
        lse = torch.full(
            (batch, num_heads, num_q), float("-inf"), device=q.device, dtype=torch.float32
        )
        return out, lse

    if (
        q.is_cuda
        and torch.version.hip is None
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
        and 0 < head_dim <= 256
        and head_dim % 8 == 0
        and batch > 0
        and num_heads > 0
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        q_bhnd = q.transpose(1, 2).contiguous()
        k_bhnd = k.transpose(1, 2).contiguous()
        v_bhnd = v.transpose(1, 2).contiguous()
        out_bhnd, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_bhnd,
            k_bhnd,
            v_bhnd,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            scale=scale_value,
        )
        del q_bhnd, k_bhnd, v_bhnd
        out = out_bhnd.transpose(1, 2).contiguous()
        del out_bhnd
        return out, lse.float()

    if (
        _HAS_TRITON
        and q.device.type in ("cuda", "xpu")
        and triton_is_usable(q.device)
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and head_dim >= 16
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    ):
        d_block = triton.next_power_of_2(head_dim)
        block_m = 64 if d_block <= 64 else 32
        block_n = 64 if d_block <= 64 else 32
        out = torch.empty((batch, num_q, num_heads, head_dim), device=q.device, dtype=q.dtype)
        lse = torch.empty((batch, num_heads, num_q), device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(num_q, block_m), batch * num_heads)
        _dense_attn_lse_kernel[grid](
            q,
            k,
            v,
            out,
            lse,
            num_q,
            num_k,
            num_heads,
            head_dim,
            d_block,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale_value,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        return out, lse

    return _dense_attention_with_lse_pytorch(q, k, v, scale=scale_value)


def combine_attention_outputs(
    out1: Tensor,
    lse1: Tensor,
    out2: Tensor,
    lse2: Tensor,
) -> tuple[Tensor, Tensor]:
    """Merge two attention partials ``(..., Q, H, D)`` via FP32 natural-log LSE ``(..., H, Q)``.

    Handles ``-inf`` LSE rows (empty/masked sources) without NaNs. Returns an
    FP32 combined output tensor and FP32 combined LSE so callers streaming over
    many chunks accumulate in FP32 and cast once at the end.
    """
    with torch.autocast(device_type=out1.device.type, enabled=False):
        lse1_f = lse1.float()
        lse2_f = lse2.float()
        lse_max = torch.maximum(lse1_f, lse2_f)
        safe_max = torch.where(torch.isneginf(lse_max), torch.zeros_like(lse_max), lse_max)
        w1 = torch.exp(lse1_f - safe_max)
        w2 = torch.exp(lse2_f - safe_max)
        denom = w1 + w2
        empty = denom <= 0.0
        safe_denom = torch.where(empty, torch.ones_like(denom), denom)
        s1 = (
            torch.where(empty, torch.zeros_like(w1), w1 / safe_denom)
            .transpose(-1, -2)
            .unsqueeze(-1)
        )
        s2 = (
            torch.where(empty, torch.zeros_like(w2), w2 / safe_denom)
            .transpose(-1, -2)
            .unsqueeze(-1)
        )
        combined_out = out1.float() * s1 + out2.float() * s2
        combined_lse = torch.where(
            empty,
            torch.full_like(lse_max, float("-inf")),
            lse_max + torch.log(safe_denom),
        )
        return combined_out, combined_lse
