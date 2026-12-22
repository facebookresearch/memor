# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""2D axial rotary position embeddings (DINOv3 special-first and patch-first).

Coordinates use separate height/width bin centers in ``[-1, 1]``:

    y = ((row + 0.5) / height) * 2 - 1
    x = ((col + 0.5) / width) * 2 - 1

The first quarter of channels uses ``y`` frequencies, the second quarter uses
``x`` frequencies, and the second half of ``head_dim`` pairs with the first
half under standard rotary pairing ``(a*cos - b*sin, a*sin + b*cos)``.
Special tokens (leading CLS/storage in the encoder, trailing CLS in the AAT)
remain unrotated.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from memor._device import resolve_triton_libdevice
from memor.kernels.quantization import triton_is_usable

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


_TWO_PI = 2.0 * math.pi


def make_rope_periods(
    head_dim: int,
    base: float = 100.0,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """Construct the FP32 DINOv3 rotary periods buffer of shape ``(head_dim // 4,)``."""
    if head_dim <= 0 or head_dim % 4 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 4, got {head_dim}.")
    exponents = (
        2.0 * torch.arange(head_dim // 4, device=device, dtype=torch.float32) / (head_dim // 2)
    )
    return float(base) ** exponents


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["NUM_TOKENS", "HEIGHT", "WIDTH", "TOKENS_PER_VIEW", "NUM_HEADS"])
    def _rope_2d_kernel(
        Q_ptr,
        K_ptr,
        OQ_ptr,
        OK_ptr,
        PERIODS_ptr,
        NUM_TOKENS,
        NUM_HEADS,
        HEAD_DIM: tl.constexpr,
        QB_stride: tl.int64,
        QN_stride: tl.int64,
        QH_stride: tl.int64,
        KB_stride: tl.int64,
        KN_stride: tl.int64,
        KH_stride: tl.int64,
        HEIGHT,
        WIDTH,
        TOKENS_PER_VIEW,
        SPECIALS_FIRST: tl.constexpr,
        PAIRED: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head_group = tl.program_id(1).to(tl.int64)
        source = tl.program_id(2) if PAIRED else 0

        batch = row // NUM_TOKENS
        token = row % NUM_TOKENS
        position = token % TOKENS_PER_VIEW
        patch_count = HEIGHT * WIDTH

        if SPECIALS_FIRST:
            special_len = TOKENS_PER_VIEW - patch_count
            is_patch = position >= special_len
            patch_idx = tl.where(is_patch, position - special_len, 0)
        else:
            is_patch = position < patch_count
            patch_idx = tl.where(is_patch, position, 0)

        half_dim: tl.constexpr = HEAD_DIM // 2
        quarter_dim: tl.constexpr = HEAD_DIM // 4
        offsets = tl.arange(0, BLOCK)
        local_head = offsets // half_dim
        channel = offsets % half_dim
        head = head_group * HEAD_TILE + local_head
        mask = (local_head < HEAD_TILE) & (head < NUM_HEADS) & (channel < half_dim)

        frequency = channel % quarter_dim
        period = tl.load(PERIODS_ptr + frequency, mask=mask, other=1.0).to(tl.float32)

        y = ((patch_idx // WIDTH).to(tl.float32) + 0.5) / HEIGHT * 2.0 - 1.0
        x = ((patch_idx % WIDTH).to(tl.float32) + 0.5) / WIDTH * 2.0 - 1.0
        coordinate = tl.where(channel < quarter_dim, y, x)
        angle = coordinate * 6.283185307179586 / period
        sine = tl.where(is_patch, _triton_sin(angle), 0.0)
        cosine = tl.where(is_patch, _triton_cos(angle), 1.0)

        if PAIRED and source == 1:
            base = K_ptr + batch * KB_stride + token * KN_stride
            head_stride = KH_stride
            out_base = OK_ptr
        else:
            base = Q_ptr + batch * QB_stride + token * QN_stride
            head_stride = QH_stride
            out_base = OQ_ptr

        first = tl.load(base + head * head_stride + channel, mask=mask, other=0.0).to(tl.float32)
        second = tl.load(base + head * head_stride + channel + half_dim, mask=mask, other=0.0).to(
            tl.float32
        )

        out_first = tl.where(is_patch, first * cosine - second * sine, first)
        out_second = tl.where(is_patch, first * sine + second * cosine, second)

        out_offset = row * NUM_HEADS * HEAD_DIM + head * HEAD_DIM + channel
        tl.store(out_base + out_offset, out_first, mask=mask)
        tl.store(out_base + out_offset + half_dim, out_second, mask=mask)


def _can_use_triton_rope(tensor: Tensor, periods: Tensor) -> bool:
    if not (
        _HAS_TRITON
        and tensor.device.type in ("cuda", "xpu")
        and periods.device == tensor.device
        and triton_is_usable(tensor.device)
    ):
        return False
    head_dim = tensor.shape[-1]
    return (
        tensor.stride(-1) == 1
        and head_dim >= 8
        and (head_dim & (head_dim - 1)) == 0
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def _rope_2d_pytorch(
    tensor: Tensor,
    periods: Tensor,
    grid_hw: tuple[int, int],
    *,
    tokens_per_view: int,
    specials_first: bool,
) -> Tensor:
    """Exact FP32 PyTorch implementation of 2D axial RoPE on ``(B, N, H, D)``."""
    height, width = grid_hw
    patch_count = height * width
    head_dim = tensor.shape[-1]
    num_tokens = tensor.shape[1]
    num_views = num_tokens // tokens_per_view
    special_len = tokens_per_view - patch_count

    with torch.autocast(device_type=tensor.device.type, enabled=False):
        coords_h = (torch.arange(height, device=tensor.device, dtype=torch.float32) + 0.5) / height
        coords_w = (torch.arange(width, device=tensor.device, dtype=torch.float32) + 0.5) / width
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(
            0, 1
        )
        coords = 2.0 * coords - 1.0  # (H*W, 2)
        angles = (_TWO_PI * coords[:, :, None] / periods.float()[None, None, :]).flatten(1, 2)
        sine = torch.sin(angles)  # (H*W, D//2)
        cosine = torch.cos(angles)  # (H*W, D//2)

        if special_len > 0:
            zero_sin = sine.new_zeros((special_len, head_dim // 2))
            one_cos = cosine.new_ones((special_len, head_dim // 2))
            if specials_first:
                sine = torch.cat([zero_sin, sine], dim=0)
                cosine = torch.cat([one_cos, cosine], dim=0)
            else:
                sine = torch.cat([sine, zero_sin], dim=0)
                cosine = torch.cat([cosine, one_cos], dim=0)

        if num_views > 1:
            sine = sine.repeat(num_views, 1)
            cosine = cosine.repeat(num_views, 1)

        sine = sine[None, :, None, :]
        cosine = cosine[None, :, None, :]
        first, second = tensor.float().chunk(2, dim=-1)
        rotated = torch.cat(
            [first * cosine - second * sine, first * sine + second * cosine],
            dim=-1,
        )
        return rotated.to(tensor.dtype)


def _validate_rope_args(
    tensor: Tensor,
    periods: Tensor,
    grid_hw: tuple[int, int],
    tokens_per_view: int,
) -> None:
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D (B, N, H, D) tensor, got shape {tuple(tensor.shape)}.")
    head_dim = tensor.shape[-1]
    if head_dim % 4 != 0 or periods.numel() != head_dim // 4:
        raise ValueError(
            f"Incompatible head_dim {head_dim} and periods shape {tuple(periods.shape)}."
        )
    if tensor.shape[1] % tokens_per_view != 0:
        raise ValueError(
            f"Token count {tensor.shape[1]} is not divisible by tokens_per_view={tokens_per_view}."
        )
    height, width = grid_hw
    if height <= 0 or width <= 0 or height * width > tokens_per_view:
        raise ValueError(f"Invalid patch grid {grid_hw} for tokens_per_view={tokens_per_view}.")


def apply_rope_2d(
    q: Tensor,
    k: Tensor,
    periods: Tensor,
    grid_hw: tuple[int, int],
    *,
    tokens_per_view: int,
    specials_first: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply 2D axial RoPE to paired ``(B, N, H, D)`` Q and K tensors."""
    if q.shape != k.shape or q.dtype != k.dtype:
        raise ValueError(
            f"q and k must share shape and dtype, got {tuple(q.shape)}/{q.dtype} "
            f"and {tuple(k.shape)}/{k.dtype}."
        )
    _validate_rope_args(q, periods, grid_hw, tokens_per_view)

    batch, num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return q.clone(), k.clone()

    if _can_use_triton_rope(q, periods) and k.stride(-1) == 1:
        height, width = grid_hw
        out_q = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        out_k = torch.empty(k.shape, device=k.device, dtype=k.dtype)
        half_dim = head_dim // 2
        head_tile = max(1, min(num_heads, 256 // half_dim))
        # Ensure head_tile is a power of 2 so BLOCK = head_tile * half_dim is a power of 2.
        head_tile = 1 << (head_tile.bit_length() - 1)
        block = head_tile * half_dim
        grid = (batch * num_tokens, triton.cdiv(num_heads, head_tile), 2)
        _rope_2d_kernel[grid](
            q,
            k,
            out_q,
            out_k,
            periods.contiguous(),
            num_tokens,
            num_heads,
            head_dim,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            height,
            width,
            tokens_per_view,
            SPECIALS_FIRST=specials_first,
            PAIRED=True,
            HEAD_TILE=head_tile,
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out_q, out_k

    return (
        _rope_2d_pytorch(
            q, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
        ),
        _rope_2d_pytorch(
            k, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
        ),
    )


def apply_rope_2d_single(
    x: Tensor,
    periods: Tensor,
    grid_hw: tuple[int, int],
    *,
    tokens_per_view: int,
    specials_first: bool = False,
) -> Tensor:
    """Apply 2D axial RoPE to a single ``(B, N, H, D)`` tensor (Q-only or K-only)."""
    _validate_rope_args(x, periods, grid_hw, tokens_per_view)

    batch, num_tokens, num_heads, head_dim = x.shape
    if num_tokens == 0:
        return x.clone()

    if _can_use_triton_rope(x, periods):
        height, width = grid_hw
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        half_dim = head_dim // 2
        head_tile = max(1, min(num_heads, 256 // half_dim))
        head_tile = 1 << (head_tile.bit_length() - 1)
        block = head_tile * half_dim
        grid = (batch * num_tokens, triton.cdiv(num_heads, head_tile), 1)
        _rope_2d_kernel[grid](
            x,
            x,
            out,
            out,
            periods.contiguous(),
            num_tokens,
            num_heads,
            head_dim,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            height,
            width,
            tokens_per_view,
            SPECIALS_FIRST=specials_first,
            PAIRED=False,
            HEAD_TILE=head_tile,
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    return _rope_2d_pytorch(
        x, periods, grid_hw, tokens_per_view=tokens_per_view, specials_first=specials_first
    )


def rotate_keys_at_token_ids(
    keys: Tensor,
    token_ids: Tensor,
    periods: Tensor,
    grid_hw: tuple[int, int],
    tokens_per_view: int,
) -> Tensor:
    """Rotate patch-first projected keys ``(..., D)`` at absolute ``token_ids``."""
    height, width = grid_hw
    head_dim = keys.shape[-1]
    if head_dim % 4 != 0 or periods.numel() != head_dim // 4:
        raise ValueError(
            f"Incompatible head_dim {head_dim} and periods shape {tuple(periods.shape)}."
        )
    position = token_ids % tokens_per_view
    with torch.autocast(device_type=keys.device.type, enabled=False):
        y = ((position // width).float() + 0.5) / height * 2.0 - 1.0
        x = ((position % width).float() + 0.5) / width * 2.0 - 1.0
        coordinates = torch.stack((y, x), dim=-1)[..., :, None]
        angles = (coordinates * _TWO_PI / periods.float()).flatten(-2)
        sine, cosine = angles.sin(), angles.cos()
        first, second = keys.float().chunk(2, dim=-1)
        rotated = torch.cat(
            (first * cosine - second * sine, first * sine + second * cosine),
            dim=-1,
        )
        return torch.where((position < height * width)[..., None], rotated, keys.float()).to(
            keys.dtype
        )
