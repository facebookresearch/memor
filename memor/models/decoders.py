# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared VCT KV exporter and the three native Memor decoders (Pointmap, Pose, Scale).

All three decoders run dense VCT cross-attention over the single shared VCT KV
cache. Their physical prediction heads (linear or ``mogev2_conv``
DPT pointmap/mask, camera pose MLP + FP64 quaternion normalization, and metric
scale MLP + exp) always execute in IEEE FP32 with autocast disabled.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Literal, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memor._device import to_fp64
from memor.config import MemorConfig, TrackHeadConfig
from memor.kernels.kv_projection import ExporterSpec
from memor.models.blocks import (
    KVReadFn,
    VCTBlock,
    ZeroCenteredHeadwiseRMSNorm,
    apply_linear,
)

# Cap per-chunk output pixels for full-resolution conv pointmap heads (mogev2_conv) to avoid
# 32-bit index overflow and excessive peak activation memory on high view counts. Views are
# independent inside the head, so chunking does not change outputs.
INFERENCE_HEAD_MAX_PIXELS_PER_CHUNK = 2_097_152

DEFAULT_TRACK_HEAD_FILENAME = "track_head.safetensors"
DEFAULT_TRACK_HEAD_CONFIG_FILENAME = "track_head_config.json"

_ConvNormType = Literal["group_norm", "layer_norm", "instance_norm", "none"]
_ConvActType = Literal["relu", "leaky_relu", "silu", "elu"]
_ResamplerType = Literal[
    "pixel_shuffle",
    "nearest",
    "bilinear",
    "conv_transpose",
    "pixel_unshuffle",
    "avg_pool",
    "max_pool",
]


class _VCTExporterConfig(Protocol):
    """Minimal config interface accepted by :class:`VCTKVExporter`."""

    embed_dim: int
    num_heads: int
    norm_eps: float
    qkv_bias: bool
    qk_norm_eps: float

    @property
    def head_dim(self) -> int: ...


class VCTKVExporter(nn.Module):
    """Single shared KV exporter serving VCT decoders across all VCT layers."""

    def __init__(self, config: MemorConfig | _VCTExporterConfig) -> None:
        super().__init__()
        self.dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.norm_y = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
        self.projk = nn.Linear(config.embed_dim, config.embed_dim, bias=config.qkv_bias)
        self.projv = nn.Linear(config.embed_dim, config.embed_dim, bias=config.qkv_bias)
        self.k_norm = ZeroCenteredHeadwiseRMSNorm(config.head_dim, eps=config.qk_norm_eps)
        self.norm_folded = False

    @torch.no_grad()
    def forward(
        self,
        embeddings: Tensor,
        *,
        compute_dtype: torch.dtype,
        is_standardized: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Project final AAT embeddings ``(N, C)`` into shared VCT ``(k, v)`` ``(N, H, D)``.

        When ``is_standardized=True``, ``embeddings`` are already zero-mean unit-variance
        (e.g. from ``EmbeddingBank.standardized_view()``), so only the ``norm_y`` affine
        (or identity when folded) is applied, avoiding double-LayerNorm ``eps`` distortion.
        """
        num_tokens = embeddings.shape[0]
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            if is_standardized:
                emb_f32 = embeddings.float()
                normed = (
                    emb_f32
                    if self.norm_folded
                    else emb_f32 * self.norm_y.weight.float() + self.norm_y.bias.float()
                )
            else:
                weight = None if self.norm_folded else self.norm_y.weight.float()
                bias = None if self.norm_folded else self.norm_y.bias.float()
                normed = F.layer_norm(
                    embeddings.float(), (self.dim,), weight, bias, self.norm_y.eps
                )
            k = apply_linear(normed, self.projk, compute_dtype)
            v = apply_linear(normed, self.projv, compute_dtype)
            k = self.k_norm(k.reshape(num_tokens, self.num_heads, self.head_dim))
            v = v.reshape(num_tokens, self.num_heads, self.head_dim)
        return k, v

    def exporter_spec(self, *, compute_dtype: torch.dtype | None = None) -> ExporterSpec:
        """Return the head-major :class:`ExporterSpec` for page-wise KV projection."""
        gain = (
            (1.0 + self.k_norm.weight.detach().float())
            .expand(self.num_heads, self.head_dim)
            .contiguous()
        )
        target_dtype = compute_dtype if compute_dtype is not None else torch.float32
        deq_k = getattr(self.projk, "dequantize_weight", None)
        deq_v = getattr(self.projv, "dequantize_weight", None)
        k_weight = (deq_k(target_dtype) if deq_k is not None else self.projk.weight.detach()).view(
            self.num_heads, self.head_dim, self.dim
        )
        v_weight = (deq_v(target_dtype) if deq_v is not None else self.projv.weight.detach()).view(
            self.num_heads, self.head_dim, self.dim
        )
        eff_k_bias = getattr(self.projk, "effective_bias", None)
        eff_v_bias = getattr(self.projv, "effective_bias", None)
        raw_kb = (
            eff_k_bias(target_dtype)
            if eff_k_bias is not None
            else (None if self.projk.bias is None else self.projk.bias.detach())
        )
        raw_vb = (
            eff_v_bias(target_dtype)
            if eff_v_bias is not None
            else (None if self.projv.bias is None else self.projv.bias.detach())
        )
        return ExporterSpec(
            norm_weight=None if self.norm_folded else self.norm_y.weight.detach(),
            norm_bias=None if self.norm_folded else self.norm_y.bias.detach(),
            key_weight=k_weight,
            value_weight=v_weight,
            key_bias=None if raw_kb is None else raw_kb.view(self.num_heads, self.head_dim),
            value_bias=None if raw_vb is None else raw_vb.view(self.num_heads, self.head_dim),
            key_gain=gain,
            key_norm_eps=self.k_norm.eps,
            rope=None,
        )


def _uniform_grid_indices(input_size: int, output_size: int, device: torch.device) -> Tensor:
    """Bin-center sample indices ``floor((i + 0.5) * input_size / output_size)``."""
    indices = (
        (torch.arange(output_size, device=device, dtype=torch.float32) + 0.5)
        * input_size
        / output_size
    ).floor()
    return indices.to(dtype=torch.long).clamp(max=input_size - 1)


def normalized_view_plane_uv(
    width: int,
    height: int,
    aspect_ratio: float | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """Create MoGe v2 normalized image-plane UV coordinates in ``(H, W, 2)`` layout."""
    if aspect_ratio is None:
        aspect_ratio = width / height

    span_x = aspect_ratio / (1 + aspect_ratio**2) ** 0.5
    span_y = 1 / (1 + aspect_ratio**2) ** 0.5

    u = torch.linspace(
        -span_x * (width - 1) / width,
        span_x * (width - 1) / width,
        width,
        dtype=dtype,
        device=device,
    )
    v = torch.linspace(
        -span_y * (height - 1) / height,
        span_y * (height - 1) / height,
        height,
        dtype=dtype,
        device=device,
    )
    u, v = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([u, v], dim=-1)


def _make_conv_norm(norm_type: _ConvNormType, channels: int) -> nn.Module:
    if norm_type == "group_norm":
        return nn.GroupNorm(channels // 32, channels)
    if norm_type == "layer_norm":
        return nn.GroupNorm(1, channels)
    if norm_type == "instance_norm":
        return nn.InstanceNorm2d(channels)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported conv norm type: {norm_type!r}.")


class ResidualConvBlock(nn.Module):
    """MoGe v2 pre-activation residual convolution block over BCHW feature maps."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        padding_mode: str = "replicate",
        activation: _ConvActType = "relu",
        in_norm: _ConvNormType = "layer_norm",
        hidden_norm: _ConvNormType = "group_norm",
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        if hidden_channels is None:
            hidden_channels = in_channels

        if activation == "relu":
            activation_cls: type[nn.Module] | functools.partial[nn.Module] = nn.ReLU
        elif activation == "leaky_relu":
            activation_cls = functools.partial(nn.LeakyReLU, negative_slope=0.2)
        elif activation == "silu":
            activation_cls = nn.SiLU
        elif activation == "elu":
            activation_cls = nn.ELU
        else:
            raise ValueError(f"Unsupported activation function: {activation!r}.")

        self.layers = nn.Sequential(
            _make_conv_norm(in_norm, in_channels),
            activation_cls(),
            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                padding_mode=padding_mode,
            ),
            _make_conv_norm(hidden_norm, hidden_channels),
            activation_cls(),
            nn.Conv2d(
                hidden_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                padding_mode=padding_mode,
            ),
        )
        self.skip_connection: nn.Module = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        skip = self.skip_connection(x)
        x = self.layers(x)
        return x + skip


class Resampler(nn.Sequential):
    """MoGe v2 resampling block between ``ConvStack`` levels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        type_: _ResamplerType,
        scale_factor: int = 2,
    ) -> None:
        if type_ == "pixel_shuffle":
            super().__init__(
                nn.Conv2d(
                    in_channels,
                    out_channels * (scale_factor**2),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
                nn.PixelShuffle(scale_factor),
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
            )
            conv0 = self[0]
            assert isinstance(conv0, nn.Conv2d)
            with torch.no_grad():
                if not conv0.weight.is_meta:
                    for i in range(1, scale_factor**2):
                        conv0.weight[i :: scale_factor**2].copy_(conv0.weight[0 :: scale_factor**2])
                        if conv0.bias is not None:
                            conv0.bias[i :: scale_factor**2].copy_(conv0.bias[0 :: scale_factor**2])
        elif type_ in ("nearest", "bilinear"):
            super().__init__(
                nn.Upsample(
                    scale_factor=scale_factor,
                    mode=type_,
                    align_corners=False if type_ == "bilinear" else None,
                ),
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
            )
        elif type_ == "conv_transpose":
            super().__init__(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=scale_factor,
                    stride=scale_factor,
                ),
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
            )
            deconv = self[0]
            assert isinstance(deconv, nn.ConvTranspose2d)
            with torch.no_grad():
                if not deconv.weight.is_meta:
                    deconv.weight.copy_(deconv.weight[:, :, :1, :1].expand_as(deconv.weight))
        elif type_ == "pixel_unshuffle":
            super().__init__(
                nn.PixelUnshuffle(scale_factor),
                nn.Conv2d(
                    in_channels * (scale_factor**2),
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
            )
        elif type_ == "avg_pool":
            super().__init__(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
                nn.AvgPool2d(kernel_size=scale_factor, stride=scale_factor),
            )
        elif type_ == "max_pool":
            super().__init__(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    padding_mode="replicate",
                ),
                nn.MaxPool2d(kernel_size=scale_factor, stride=scale_factor),
            )
        else:
            raise ValueError(f"Unsupported resampler type: {type_!r}.")


class ConvStack(nn.Module):
    """MoGe v2 multi-level convolutional pyramid stack."""

    def __init__(
        self,
        dim_in: int | Sequence[int | None],
        dim_res_blocks: Sequence[int],
        dim_out: int | None | Sequence[int | None],
        resamplers: _ResamplerType | Sequence[_ResamplerType],
        dim_times_res_block_hidden: int = 1,
        num_res_blocks: int | Sequence[int] = 1,
        res_block_in_norm: _ConvNormType = "layer_norm",
        res_block_hidden_norm: _ConvNormType = "group_norm",
        activation: _ConvActType = "relu",
    ) -> None:
        super().__init__()
        dim_res_list = list(dim_res_blocks)
        num_levels = len(dim_res_list)
        dim_in_list: list[int | None] = (
            [dim_in] * num_levels if isinstance(dim_in, int) else list(dim_in)
        )
        dim_out_list: list[int | None] = (
            [dim_out] * num_levels
            if (dim_out is None or isinstance(dim_out, int))
            else list(dim_out)
        )
        num_res_list = list(num_res_blocks) if isinstance(num_res_blocks, Sequence) else None
        resamplers_list: list[_ResamplerType] = (
            [resamplers] * max(0, num_levels - 1)
            if isinstance(resamplers, str)
            else list(resamplers)
        )

        self.input_blocks = nn.ModuleList(
            [
                nn.Conv2d(dim_in_, dim_res_block_, kernel_size=1, stride=1, padding=0)
                if dim_in_ is not None
                else nn.Identity()
                for dim_in_, dim_res_block_ in zip(dim_in_list, dim_res_list, strict=True)
            ]
        )
        self.resamplers = nn.ModuleList(
            [
                Resampler(dim_prev, dim_succ, scale_factor=2, type_=resampler)
                for dim_prev, dim_succ, resampler in zip(
                    dim_res_list[:-1],
                    dim_res_list[1:],
                    resamplers_list,
                    strict=True,
                )
            ]
        )
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    *(
                        ResidualConvBlock(
                            dim_res_block_,
                            dim_res_block_,
                            dim_times_res_block_hidden * dim_res_block_,
                            activation=activation,
                            in_norm=res_block_in_norm,
                            hidden_norm=res_block_hidden_norm,
                        )
                        for _ in range(
                            num_res_list[i] if num_res_list is not None else num_res_blocks
                        )
                    )
                )
                for i, dim_res_block_ in enumerate(dim_res_list)
            ]
        )
        self.output_blocks = nn.ModuleList(
            [
                nn.Conv2d(dim_res_block_, dim_out_, kernel_size=1, stride=1, padding=0)
                if dim_out_ is not None
                else nn.Identity()
                for dim_out_, dim_res_block_ in zip(dim_out_list, dim_res_list, strict=True)
            ]
        )

    def _forward_hidden_features(self, in_features: Sequence[Tensor | None]) -> list[Tensor]:
        hidden_features: list[Tensor] = []
        x: Tensor | None = None
        for i in range(len(self.res_blocks)):
            raw = in_features[i]
            feature = self.input_blocks[i](raw) if raw is not None else None
            if i == 0:
                assert feature is not None
                x = feature
            elif feature is not None:
                assert x is not None
                x = x + feature
            assert x is not None
            x = self.res_blocks[i](x)
            hidden_features.append(x)
            if i < len(self.res_blocks) - 1:
                x = self.resamplers[i](x)
        return hidden_features

    def forward(self, in_features: Sequence[Tensor | None]) -> list[Tensor]:
        return [
            output_block(hidden_feature)
            for output_block, hidden_feature in zip(
                self.output_blocks,
                self._forward_hidden_features(in_features),
                strict=True,
            )
        ]

    def forward_last_at_shape(
        self,
        in_features: Sequence[Tensor | None],
        target_output_shape: tuple[int, int],
    ) -> Tensor:
        """Project the finest hidden feature after resizing to ``target_output_shape``."""
        last_hidden_feature = self._forward_hidden_features(in_features)[-1]
        if tuple(last_hidden_feature.shape[-2:]) != tuple(target_output_shape):
            last_hidden_feature = F.interpolate(
                last_hidden_feature,
                target_output_shape,
                mode="bilinear",
                align_corners=True,
            )
        return self.output_blocks[-1](last_hidden_feature)


class MoGeV2ConvHead(nn.Module):
    """Standalone MoGe v2 DPT convolutional head for Memor pointmaps and masks.

    Preserves the exact submodule/parameter layout (``neck.*``, ``sub_heads.points.*``,
    ``sub_heads.mask.*``) and IEEE FP32 view-chunked inference semantics.
    """

    def __init__(
        self,
        embed_dim: int,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"MoGeV2ConvHead embed_dim must be positive, got {embed_dim}.")
        if patch_size <= 0:
            raise ValueError(f"MoGeV2ConvHead patch_size must be positive, got {patch_size}.")
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)

        dim_res_blocks = [1024, 256, 128, 64, 32]
        resamplers: list[_ResamplerType] = [
            "conv_transpose",
            "conv_transpose",
            "conv_transpose",
            "bilinear",
        ]
        self.neck = ConvStack(
            dim_in=[self.embed_dim + 2, 2, 2, 2, 2],
            dim_res_blocks=dim_res_blocks,
            dim_out=None,
            resamplers=resamplers,
            num_res_blocks=[0, 2, 2, 2, 0],
            res_block_in_norm="none",
            res_block_hidden_norm="none",
        )
        self.sub_heads = nn.ModuleDict(
            {
                "points": ConvStack(
                    dim_in=dim_res_blocks,
                    dim_res_blocks=dim_res_blocks,
                    dim_out=[None, None, None, None, 3],
                    resamplers=resamplers,
                    num_res_blocks=[0, 1, 1, 1, 0],
                    res_block_in_norm="none",
                    res_block_hidden_norm="none",
                ),
                "mask": ConvStack(
                    dim_in=dim_res_blocks,
                    dim_res_blocks=dim_res_blocks,
                    dim_out=[None, None, None, None, 1],
                    resamplers=resamplers,
                    num_res_blocks=[0, 1, 1, 1, 0],
                    res_block_in_norm="none",
                    res_block_hidden_norm="none",
                ),
            }
        )
        self.output_order: tuple[str, ...] = ("points", "mask")

    def _build_moge_feature_pyramid(
        self,
        base_feature: Tensor,
        target_output_shape: tuple[int, int],
    ) -> list[Tensor]:
        """Build the five-level MoGe v2 input list with normalized UV coordinates appended."""
        batch_size, _, base_h, base_w = base_feature.shape
        target_h, target_w = target_output_shape
        aspect_ratio = target_w / target_h

        features: list[Tensor] = []
        for level in range(5):
            uv = normalized_view_plane_uv(
                width=base_w * (2**level),
                height=base_h * (2**level),
                aspect_ratio=aspect_ratio,
                dtype=base_feature.dtype,
                device=base_feature.device,
            )
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            if level == 0:
                features.append(torch.cat([base_feature, uv], dim=1))
            else:
                features.append(uv)
        return features

    def _forward_chunk(
        self,
        base_feature: Tensor,
        target_output_shape: tuple[int, int],
        *,
        points_only: bool = False,
    ) -> Tensor:
        neck_inputs = self._build_moge_feature_pyramid(base_feature, target_output_shape)
        neck_features = self.neck(neck_inputs)
        heads = ("points",) if points_only else self.output_order
        decoded_features = [
            self.sub_heads[head_name].forward_last_at_shape(neck_features, target_output_shape)
            for head_name in heads
        ]
        decoded_channels = (
            decoded_features[0]
            if len(decoded_features) == 1
            else torch.cat(decoded_features, dim=1)
        )
        if tuple(decoded_channels.shape[-2:]) != target_output_shape:
            raise RuntimeError(
                "MoGeV2ConvHead output shape must match target_output_shape; "
                f"got {tuple(decoded_channels.shape[-2:])}, expected {target_output_shape}."
            )
        return decoded_channels

    def forward(
        self,
        base_feature: Tensor,
        target_output_shape: tuple[int, int] | None = None,
        *,
        points_only: bool = False,
    ) -> Tensor:
        """Decode ``(V, C, H_p, W_p)`` features into FP32 ``(V, 3|4, H, W)`` channels."""
        if base_feature.ndim != 4 or base_feature.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected base_feature of shape (V, {self.embed_dim}, H_p, W_p), "
                f"got {tuple(base_feature.shape)}."
            )
        if target_output_shape is None:
            resolved_shape = (
                base_feature.shape[-2] * self.patch_size,
                base_feature.shape[-1] * self.patch_size,
            )
        else:
            target_h, target_w = int(target_output_shape[0]), int(target_output_shape[1])
            if target_h <= 0 or target_w <= 0:
                raise ValueError(
                    "MoGeV2ConvHead target_output_shape dimensions must be positive, "
                    f"got {target_output_shape}."
                )
            resolved_shape = (target_h, target_w)

        out_ch = 3 if points_only else 4
        if base_feature.shape[0] == 0:
            return base_feature.new_empty(
                (0, out_ch, resolved_shape[0], resolved_shape[1]), dtype=torch.float32
            )

        views_per_chunk = max(
            1, INFERENCE_HEAD_MAX_PIXELS_PER_CHUNK // (resolved_shape[0] * resolved_shape[1])
        )
        with torch.autocast(device_type=base_feature.device.type, enabled=False):
            features_fp32 = base_feature.float()
            if features_fp32.shape[0] <= views_per_chunk:
                return self._forward_chunk(features_fp32, resolved_shape, points_only=points_only)
            chunks = [
                self._forward_chunk(chunk, resolved_shape, points_only=points_only)
                for chunk in features_fp32.split(views_per_chunk, dim=0)
            ]
            return torch.cat(chunks, dim=0)


class PointmapDecoder(nn.Module):
    """4-layer CA-only VCT + FP32 linear or ``mogev2_conv`` head -> up-to-scale pointmap & mask."""

    def __init__(self, config: MemorConfig) -> None:
        super().__init__()
        self.embed_dim = config.embed_dim
        self.patch_size = config.patch_size
        self.head_type = config.pointmap_head_type
        self.layer_scale_folded = False
        self.blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden_dim=config.resolved_mlp_hidden_dim,
                    with_self_attention=False,
                    qkv_bias=config.qkv_bias,
                    layer_scale_init=config.layer_scale_init,
                    norm_eps=config.norm_eps,
                    qk_norm_eps=config.qk_norm_eps,
                )
                for _ in range(config.vct_depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
        self.head: nn.Module
        if config.pointmap_head_type == "mogev2_conv":
            self.head = MoGeV2ConvHead(
                embed_dim=config.embed_dim,
                patch_size=config.patch_size,
            )
        else:
            self.head = nn.Linear(config.embed_dim, 4 * (config.patch_size**2), bias=True)

    @torch.no_grad()
    def forward(
        self,
        patch_features: Tensor,
        kv_read: KVReadFn,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Decode ``(V, C, H_p, W_p)`` query patches into ``(V, H, W, 3)`` FP32 camera-frame XYZ."""
        num_views, channels, patch_h, patch_w = patch_features.shape
        tokens = (
            patch_features.permute(0, 2, 3, 1)
            .reshape(num_views, patch_h * patch_w, channels)
            .contiguous()
        )
        for block in self.blocks:
            tokens = block(
                tokens,
                kv_read,
                compute_dtype=compute_dtype,
                layer_scale_folded=self.layer_scale_folded,
            )

        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = F.layer_norm(
                tokens.float(),
                (self.embed_dim,),
                self.norm.weight.float(),
                self.norm.bias.float(),
                self.norm.eps,
            )
            if isinstance(self.head, MoGeV2ConvHead):
                features_bchw = (
                    tokens.reshape(num_views, patch_h, patch_w, channels)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                decoded_bchw = self.head(
                    features_bchw,
                    target_output_shape=(patch_h * self.patch_size, patch_w * self.patch_size),
                    points_only=True,
                )
                local_points = decoded_bchw.permute(0, 2, 3, 1).contiguous()
            else:
                # (V, H_p, W_p, 4 * P^2) -> pixel_shuffle -> (V, H, W, 4); drop untrained 4th ch.
                decoded = self.head(tokens.reshape(num_views, patch_h, patch_w, channels))
                decoded = F.pixel_shuffle(decoded.permute(0, 3, 1, 2), self.patch_size)
                local_points = decoded[:, :3].permute(0, 2, 3, 1).contiguous()
        return local_points


class CameraHead(nn.Module):
    """MeanPool -> MLP -> FP64 unit quaternion normalization producing ``(V, 7)`` c2w poses."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_mlp_layers: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_mlp_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        final = nn.Linear(hidden_dim, 7)
        with torch.no_grad():
            final.bias[3:].zero_()
            final.bias[-1] = 1.0  # identity XYZW quaternion (0, 0, 0, 1)
        layers.append(final)
        self.mlp = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        """Map ``(V, C, h_q, w_q)`` or ``(V, L_q, C)`` features to ``(V, 7)`` FP32 poses."""
        with torch.autocast(device_type=features.device.type, enabled=False):
            pooled = (
                features.float().mean(dim=1)
                if features.ndim == 3
                else features.float().mean(dim=(2, 3))
            )
            raw = self.mlp(pooled)
            raw_f64 = to_fp64(raw)
            trans = raw_f64[:, :3]
            quat = raw_f64[:, 3:]
            unit_quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return torch.cat([trans, unit_quat], dim=-1).to(device=raw.device, dtype=torch.float32)


class PoseDecoder(nn.Module):
    """Uniform-grid patch subsampling + 4-layer CA-then-SA VCT + FP32 CameraHead."""

    def __init__(self, config: MemorConfig) -> None:
        super().__init__()
        self.embed_dim = config.embed_dim
        self.query_downsample = config.pose_query_downsample
        self.layer_scale_folded = False
        self.blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden_dim=config.resolved_mlp_hidden_dim,
                    with_self_attention=True,
                    qkv_bias=config.qkv_bias,
                    layer_scale_init=config.layer_scale_init,
                    norm_eps=config.norm_eps,
                    qk_norm_eps=config.qk_norm_eps,
                )
                for _ in range(config.vct_depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
        self.camera_head = CameraHead(
            input_dim=config.embed_dim,
            hidden_dim=config.pose_head_hidden_dim,
            num_mlp_layers=config.pose_head_num_mlp_layers,
        )

    def _subsample_queries(self, patch_features: Tensor) -> Tensor:
        """Subsample ``(V, C, H_p, W_p)`` patches on a uniform bin-center grid."""
        patch_h, patch_w = patch_features.shape[2], patch_features.shape[3]
        out_h = max(1, patch_h // self.query_downsample)
        out_w = max(1, patch_w // self.query_downsample)
        h_idx = _uniform_grid_indices(patch_h, out_h, patch_features.device)
        w_idx = _uniform_grid_indices(patch_w, out_w, patch_features.device)
        sampled = patch_features.index_select(2, h_idx).index_select(3, w_idx)
        return (
            sampled.permute(0, 2, 3, 1)
            .reshape(patch_features.shape[0], out_h * out_w, -1)
            .contiguous()
        )

    @torch.no_grad()
    def forward(
        self,
        patch_features: Tensor,
        kv_read: KVReadFn,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Decode ``(V, C, H_p, W_p)`` query patches into ``(V, 7)`` up-to-scale c2w poses."""
        tokens = self._subsample_queries(patch_features)
        for block in self.blocks:
            tokens = block(
                tokens,
                kv_read,
                compute_dtype=compute_dtype,
                layer_scale_folded=self.layer_scale_folded,
            )

        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = F.layer_norm(
                tokens.float(),
                (self.embed_dim,),
                self.norm.weight.float(),
                self.norm.bias.float(),
                self.norm.eps,
            )
            return self.camera_head(tokens)


class ScaleMLPHead(nn.Module):
    """Scale MLP head layout: ``proj (no ReLU) -> N x (Linear + ReLU) -> output_proj``."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_mlp_layers: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.mlp = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
                for _ in range(num_mlp_layers)
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, 1)

    def forward(self, features: Tensor) -> Tensor:
        x = self.proj(features)
        for layer in self.mlp:
            x = layer(x)
        return self.output_proj(x)


class ScaleDecoder(nn.Module):
    """Learnable scale token + 4-layer CA-only VCT + FP32 MLP -> positive scalar metric scale."""

    def __init__(self, config: MemorConfig) -> None:
        super().__init__()
        self.embed_dim = config.embed_dim
        self.layer_scale_folded = False
        self.scale_token = nn.Parameter(torch.zeros(config.embed_dim))
        self.blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden_dim=config.resolved_mlp_hidden_dim,
                    with_self_attention=False,
                    qkv_bias=config.qkv_bias,
                    layer_scale_init=config.layer_scale_init,
                    norm_eps=config.norm_eps,
                    qk_norm_eps=config.qk_norm_eps,
                )
                for _ in range(config.vct_depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
        self.mlp = ScaleMLPHead(
            input_dim=config.embed_dim,
            hidden_dim=config.scale_head_hidden_dim,
            num_mlp_layers=config.scale_head_num_mlp_layers,
        )

    @torch.no_grad()
    def forward(
        self,
        kv_read: KVReadFn,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Decode one scalar FP32 metric scale factor for the scene memory."""
        tokens = self.scale_token.view(1, 1, self.embed_dim)
        for block in self.blocks:
            tokens = block(
                tokens,
                kv_read,
                compute_dtype=compute_dtype,
                layer_scale_folded=self.layer_scale_folded,
            )

        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = F.layer_norm(
                tokens.float(),
                (self.embed_dim,),
                self.norm.weight.float(),
                self.norm.bias.float(),
                self.norm.eps,
            )
            raw_scale = self.mlp(tokens.reshape(1, self.embed_dim))
            return torch.exp(raw_scale).clamp(min=0.0).reshape(())


def invert_radial_log_displacement(rho: Tensor, eps: float = 1e-4) -> Tensor:
    """Invert the 4D track head's radial-log 3D displacement into Euclidean 3D space.

    The track head predicts ``rho(d) = (d / ||d||) * log1p(||d|| / eps)``.
    The exact inverse is ``d = (rho / ||rho||) * eps * expm1(||rho||)``,
    reducing smoothly to ``eps * rho`` near zero without division singularities.
    """
    rho_f32 = rho.float()
    radius = torch.linalg.norm(rho_f32, dim=-1, keepdim=True)
    small = radius < 1e-4
    safe_radius = torch.where(small, torch.ones_like(radius), radius).clamp_max(20.0)
    scale = torch.where(
        small, torch.full_like(radius, eps), eps * torch.expm1(safe_radius) / safe_radius
    )
    return rho_f32 * scale


class TrackDecoder(nn.Module):
    """4D point-tracking decoder: query conditioning + 4-layer CA-only VCT + FP32 linear head.

    Reads the exact same shared VCT KV bank as :class:`PointmapDecoder`,
    :class:`PoseDecoder`, and :class:`ScaleDecoder`. Because its 4 VCT blocks
    have no self-attention across query slots, decoding a sparse subset of unique
    patches produces identical per-pixel predictions to decoding the full patch grid.
    """

    def __init__(
        self,
        config: MemorConfig,
        track_config: TrackHeadConfig | None = None,
    ) -> None:
        super().__init__()
        resolved_track = track_config if track_config is not None else config.track_head
        if resolved_track is None:
            resolved_track = TrackHeadConfig()
        self.track_config = resolved_track
        self.embed_dim = config.embed_dim
        self.patch_size = config.patch_size
        self.head_channels = resolved_track.head_channels
        self.frame_token = resolved_track.frame_token
        self.conditioning_frames = resolved_track.conditioning_frames
        self.conditioning_combine = resolved_track.conditioning_combine
        self.conditioning_roles = resolved_track.conditioning_roles
        self.layer_scale_folded = False

        depth = config.vct_depth if resolved_track.depth is None else resolved_track.depth
        self.blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden_dim=config.resolved_mlp_hidden_dim,
                    with_self_attention=False,
                    qkv_bias=config.qkv_bias,
                    layer_scale_init=config.layer_scale_init,
                    norm_eps=config.norm_eps,
                    qk_norm_eps=config.qk_norm_eps,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
        self.head = nn.Linear(
            config.embed_dim,
            self.head_channels * (config.patch_size**2),
            bias=True,
        )

        if self.conditioning_combine == "concat_mlp":
            self.conditioning_norm = nn.LayerNorm(config.embed_dim, eps=config.norm_eps)
            mlp_in = nn.Linear(len(self.conditioning_roles) * config.embed_dim, config.embed_dim)
            mlp_out = nn.Linear(config.embed_dim, config.embed_dim)
            nn.init.zeros_(mlp_out.weight)
            nn.init.zeros_(mlp_out.bias)
            self.conditioning_mlp = nn.Sequential(mlp_in, nn.GELU(), mlp_out)
        else:
            for role in self.conditioning_roles:
                proj = nn.Linear(config.embed_dim, config.embed_dim)
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
                setattr(self, f"{role}_time_projection", proj)

    @property
    def device(self) -> torch.device:
        return self.head.weight.device

    @torch.no_grad()
    def compute_conditioning(
        self,
        frame_tokens: Tensor,
        *,
        source_indices: Tensor,
        target_indices: Tensor,
        camera_indices: Tensor | None = None,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Compute ``(..., C)`` query conditioning from ``(V, C)`` per-view frame tokens.

        ``source_indices``, ``target_indices``, and optional ``camera_indices`` must
        be broadcastable integer index tensors (e.g. ``(R, 1)`` or ``(R, Q)``).
        """
        role_indices: dict[str, Tensor] = {
            "source": source_indices,
            "target": target_indices,
        }
        if "cam" in self.conditioning_roles:
            if camera_indices is None:
                raise ValueError(
                    "TrackDecoder with conditioning_frames='src_tgt_cam' requires camera_indices."
                )
            role_indices["cam"] = camera_indices

        active_indices = [role_indices[role] for role in self.conditioning_roles]
        broadcast_indices = torch.broadcast_tensors(*active_indices)

        with torch.autocast(device_type=frame_tokens.device.type, enabled=False):
            if self.conditioning_combine == "concat_mlp":
                normed_tokens = F.layer_norm(
                    frame_tokens.float(),
                    (self.embed_dim,),
                    self.conditioning_norm.weight.float(),
                    self.conditioning_norm.bias.float(),
                    self.conditioning_norm.eps,
                )
                normed_cast = (
                    normed_tokens
                    if normed_tokens.dtype == compute_dtype
                    else normed_tokens.to(compute_dtype)
                )
                parts = [normed_cast[idx] for idx in broadcast_indices]
                concat = torch.cat(parts, dim=-1)
                hidden = F.gelu(apply_linear(concat, self.conditioning_mlp[0], compute_dtype))
                return apply_linear(hidden, self.conditioning_mlp[2], compute_dtype)

            tokens_cast = (
                frame_tokens
                if frame_tokens.dtype == compute_dtype
                else frame_tokens.to(compute_dtype)
            )
            total: Tensor | None = None
            for role, idx in zip(self.conditioning_roles, broadcast_indices, strict=True):
                proj = getattr(self, f"{role}_time_projection")
                term = apply_linear(tokens_cast[idx], proj, compute_dtype)
                total = term if total is None else total + term
            assert total is not None
            return total

    @torch.no_grad()
    def forward(
        self,
        source_patches: Tensor,
        conditioning: Tensor,
        kv_read: KVReadFn,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Decode ``(R, Q, C)`` conditioned patches into ``(R, Q, P, P, C_out)`` FP32 blocks."""
        if source_patches.ndim != 3:
            raise ValueError(
                f"Expected 3D source_patches (R, Q, C), got {tuple(source_patches.shape)}."
            )
        num_rows, num_slots, channels = source_patches.shape
        tokens = source_patches.to(compute_dtype) + conditioning.to(compute_dtype)
        for block in self.blocks:
            tokens = block(
                tokens,
                kv_read,
                compute_dtype=compute_dtype,
                layer_scale_folded=self.layer_scale_folded,
            )

        with torch.autocast(device_type=tokens.device.type, enabled=False):
            tokens = F.layer_norm(
                tokens.float(),
                (channels,),
                self.norm.weight.float(),
                self.norm.bias.float(),
                self.norm.eps,
            )
            raw = self.head(tokens)  # (R, Q, C_out * P * P)
            # Matches F.pixel_shuffle channel ordering: (C_out, P_y, P_x) -> (P_y, P_x, C_out).
            patch_size = self.patch_size
            return (
                raw.reshape(num_rows, num_slots, self.head_channels, patch_size, patch_size)
                .permute(0, 1, 3, 4, 2)
                .contiguous()
            )
