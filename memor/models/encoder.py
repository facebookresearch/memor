# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone DINOv3 ViT image encoder (first 20 layers of ViT-7B/16)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from memor.config import MemorConfig
from memor.kernels.rope import make_rope_periods
from memor.models.blocks import SelfAttentionBlock


class PatchEmbed(nn.Module):
    """2D image patch embedding: ``(B, 3, H, W) -> (B, H_p * W_p, C)``."""

    def __init__(self, patch_size: int, embed_dim: int, in_chans: int = 3) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: Tensor) -> tuple[Tensor, tuple[int, int]]:
        projected = self.proj(images)  # (B, C, H_p, W_p)
        grid_hw = (projected.shape[2], projected.shape[3])
        tokens = projected.flatten(2).transpose(1, 2).contiguous()  # (B, H_p*W_p, C)
        return tokens, grid_hw


class DINOv3Encoder(nn.Module):
    """Inference-only DINOv3 ViT image encoder (no final norm, special-first 2D RoPE).

    Accepts ``(B, 3, H, W)`` RGB images in ``[0, 1]`` and applies ImageNet
    normalization internally before patch embedding. Returns spatial patch
    features ``(B, C, H_p, W_p)`` and the CLS token ``(B, 1, C)`` (storage
    tokens participate inside the encoder blocks and are not returned).
    """

    def __init__(self, config: MemorConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.num_storage_tokens = config.num_storage_tokens
        self.layer_scale_folded = False

        self.patch_embed = PatchEmbed(config.patch_size, config.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        if config.num_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(
                torch.zeros(1, config.num_storage_tokens, config.embed_dim)
            )
        else:
            self.register_parameter("storage_tokens", None)

        self.register_buffer(
            "rope_periods",
            make_rope_periods(config.head_dim, config.rope_base),
            persistent=True,
        )
        self.register_buffer(
            "_image_mean",
            torch.tensor(config.image_mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor(config.image_std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden_dim=config.resolved_mlp_hidden_dim,
                    qkv_bias=config.qkv_bias,
                    layer_scale_init=config.layer_scale_init,
                    norm_eps=config.norm_eps,
                )
                for _ in range(config.encoder_depth)
            ]
        )

    def normalize_images(self, images: Tensor) -> Tensor:
        """Apply ImageNet RGB normalization to ``(B, 3, H, W)`` inputs in ``[0, 1]``."""
        with torch.autocast(device_type=images.device.type, enabled=False):
            return (images.float() - self._image_mean) / self._image_std

    @torch.no_grad()
    def forward(
        self,
        images: Tensor,
        *,
        compute_dtype: torch.dtype,
        already_normalized: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Encode ``(B, 3, H, W)`` RGB images into ``(patch_features, cls_token)``.

        Returns ``patch_features`` of shape ``(B, C, H_p, W_p)`` and ``cls_token``
        of shape ``(B, 1, C)``.
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images of shape (B, 3, H, W), got {tuple(images.shape)}.")
        height, width = images.shape[2], images.shape[3]
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Image dimensions ({height}, {width}) must be divisible by "
                f"patch_size={self.patch_size}."
            )

        batch_size = images.shape[0]
        normalized = images if already_normalized else self.normalize_images(images)

        # Match AMP: Conv2d patch embedding runs in compute_dtype on CUDA (or BF16 on CPU).
        use_autocast = compute_dtype != torch.float32 and (
            images.device.type == "cuda" or compute_dtype == torch.bfloat16
        )
        with torch.autocast(
            device_type=images.device.type,
            dtype=compute_dtype,
            enabled=use_autocast,
        ):
            patch_tokens, grid_hw = self.patch_embed(normalized)

        special_parts = [self.cls_token.expand(batch_size, -1, -1).to(patch_tokens.dtype)]
        if self.storage_tokens is not None:
            special_parts.append(
                self.storage_tokens.expand(batch_size, -1, -1).to(patch_tokens.dtype)
            )
        tokens = torch.cat([*special_parts, patch_tokens], dim=1)
        special_count = 1 + self.num_storage_tokens
        tokens_per_view = tokens.shape[1]

        for block in self.blocks:
            tokens = block(
                tokens,
                compute_dtype=compute_dtype,
                rope_periods=self.rope_periods,
                grid_hw=grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=True,
                layer_scale_folded=self.layer_scale_folded,
            )

        cls_token = tokens[:, :1]  # (B, 1, C)
        patches = tokens[:, special_count:]  # (B, H_p*W_p, C)
        patch_features = (
            patches.transpose(1, 2)
            .reshape(batch_size, self.embed_dim, grid_hw[0], grid_hw[1])
            .contiguous()
        )
        return patch_features, cls_token
