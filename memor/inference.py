# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""High-level Memor inference API and image-loading utilities.

Example::

    from pathlib import Path
    from memor import MemorInference, load_images

    runner = MemorInference.from_checkpoint("model.safetensors", device="cuda")
    images = load_images(sorted(Path("frames").glob("*.jpg")))

    with runner.build_memory(images) as memory:
        poses = runner.geometry_decoder.decode_poses(memory)
        geom = runner.geometry_decoder.decode(memory)

Conventions:
- Images are ``(V, 3, H, W)`` float RGB in ``[0, 1]``; image-size tuples are ``(H, W)``.
- Camera coordinates use OpenCV axes (+X right, +Y down, +Z forward).
- Absolute poses are camera-to-world (``c2w``), anchored to frame 0 by default;
  metric scale is in meters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from memor.config import (
    ACCELERATED_BACKENDS,
    BackendMode,
    InferenceConfig,
    MemorConfig,
    PointmapHeadChoice,
    QuantizeMode,
    RoutingMode,
)
from memor.decoders.geometry import GeometryDecoder, GeometryPrediction
from memor.engine.quantization import has_w8a16_weights, quantize_model_weights
from memor.memory import SceneMemory
from memor.models.memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_HUB_REPO_ID,
    Memor,
    resolve_pretrained_checkpoint,
)

ResizePolicy = Literal["strict", "stretch"]


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def inference_size_hw(
    height: int,
    width: int,
    *,
    long_side: int = 512,
    patch_size: int = 16,
) -> tuple[int, int]:
    """Choose a patch-aligned ``(height, width)`` preserving aspect ratio up to rounding."""
    height = _positive_int(height, "height")
    width = _positive_int(width, "width")
    patch_size = _positive_int(patch_size, "patch_size")
    long_side = _positive_int(long_side, "long_side")
    if long_side % patch_size != 0:
        raise ValueError("long_side must be a multiple of patch_size.")
    scale = long_side / max(height, width)
    out_h = max(patch_size, math.floor(height * scale / patch_size + 0.5) * patch_size)
    out_w = max(patch_size, math.floor(width * scale / patch_size + 0.5) * patch_size)
    return (out_h, out_w)


@dataclass(frozen=True)
class ImageTransform:
    """Mapping from an EXIF-oriented source image to the inference pixel grid."""

    path: Path
    source_hw: tuple[int, int]
    inference_hw: tuple[int, int]
    exif_orientation: int

    @property
    def source_to_inference(self) -> np.ndarray:
        """Homogeneous 3x3 pixel-center transform including resize offsets."""
        sy, sx = (out / src for out, src in zip(self.inference_hw, self.source_hw, strict=True))
        return np.array(
            [[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class ImageSequence:
    """Loaded ``(V, 3, H, W)`` float RGB tensor in ``[0, 1]`` plus per-frame resize metadata."""

    images: Tensor
    transforms: tuple[ImageTransform, ...]


def load_image_sequence(
    paths: Sequence[str | Path],
    *,
    long_side: int = 512,
    patch_size: int = 16,
    resize_policy: ResizePolicy = "strict",
) -> ImageSequence:
    """Load EXIF-oriented RGB images onto a shared patch-aligned inference grid.

    All frames share the first frame's inference grid. Under ``"strict"``,
    aspect ratios (``height / width``) must match within 1%; pass ``"stretch"``
    to allow differing aspect ratios explicitly.
    """
    from PIL import Image, ImageOps

    if not paths:
        raise ValueError("paths must contain at least one image path.")
    if resize_policy not in ("strict", "stretch"):
        raise ValueError(f"resize_policy must be 'strict' or 'stretch', got {resize_policy!r}.")

    transforms: list[ImageTransform] = []
    frames: list[np.ndarray] = []
    size_hw: tuple[int, int] | None = None
    ref_ratio = 0.0

    for path in map(Path, paths):
        with Image.open(path) as source:
            exif_orientation = int(source.getexif().get(274, 1))
            image = ImageOps.exif_transpose(source).convert("RGB")
            ratio_hw = image.height / image.width
            if size_hw is None:
                ref_ratio = ratio_hw
                size_hw = inference_size_hw(
                    image.height,
                    image.width,
                    long_side=long_side,
                    patch_size=patch_size,
                )
            elif resize_policy == "strict" and not math.isclose(ref_ratio, ratio_hw, rel_tol=0.01):
                raise ValueError(
                    f"{path} differs in aspect ratio (H/W={ratio_hw:.4f}) from the first image "
                    f"(H/W={ref_ratio:.4f}); prepare a common crop or set resize_policy='stretch'."
                )
            transforms.append(
                ImageTransform(
                    path=path,
                    source_hw=(image.height, image.width),
                    inference_hw=size_hw,
                    exif_orientation=exif_orientation,
                )
            )
            resized = image.resize((size_hw[1], size_hw[0]), Image.Resampling.BICUBIC)
            frames.append(np.asarray(resized, dtype=np.float32) / 255.0)

    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    return ImageSequence(images=images, transforms=tuple(transforms))


def load_images(
    paths: Sequence[str | Path],
    *,
    long_side: int = 512,
    patch_size: int = 16,
    resize_policy: ResizePolicy = "strict",
) -> Tensor:
    """Load ``(V, 3, H, W)`` float RGB images in ``[0, 1]``."""
    return load_image_sequence(
        paths,
        long_side=long_side,
        patch_size=patch_size,
        resize_policy=resize_policy,
    ).images


class MemorInference:
    """High-level inference runner pairing a :class:`Memor` trunk and :class:`GeometryDecoder`."""

    def __init__(
        self,
        model: Memor,
        *,
        geometry_decoder: GeometryDecoder | None = None,
        device: str | torch.device | None = None,
        inference_config: InferenceConfig | None = None,
        fold_weights: bool = False,
        store_weights_in_compute_dtype: bool = False,
        quantize: QuantizeMode | None = None,
    ) -> None:
        if device is not None:
            model = model.to(device)
        self.model = model.eval().requires_grad_(False)
        self.device = self.model.device

        if geometry_decoder is None and self.model._checkpoint_path is not None:
            geometry_decoder = GeometryDecoder.from_checkpoint(
                self.model._checkpoint_path,
                model_config=self.model.config,
                device=self.device,
                compute_dtype=self.model.reduced_weight_dtype,
                fold_weights=self.model.is_folded and self.model.reduced_weight_dtype is None,
                store_weights_in_compute_dtype=self.model.reduced_weight_dtype is not None,
                quantize=has_w8a16_weights(self.model),
            )
        if geometry_decoder is not None:
            geometry_decoder.to(self.device).eval().requires_grad_(False)
        self._geometry_decoder: GeometryDecoder | None = geometry_decoder

        cfg = inference_config or InferenceConfig()
        if quantize is not None:
            cfg = replace(cfg, quantize=quantize)
        self.inference_config = cfg

        resolved_backend = cfg.resolve_backend(self.device)
        uses_w8a16, _ = cfg.resolve_quantization(resolved_backend)
        if fold_weights or (
            uses_w8a16
            and resolved_backend in ACCELERATED_BACKENDS
            and not has_w8a16_weights(self.model)
        ):
            self.model.fold_weights_()
            if self._geometry_decoder is not None and not self._geometry_decoder.is_quantized:
                self._geometry_decoder.fold_weights_()

        if uses_w8a16:
            if not has_w8a16_weights(self.model):
                quantize_model_weights(self.model)
            if self._geometry_decoder is not None and not self._geometry_decoder.is_quantized:
                self._geometry_decoder.quantize_w8a16_()
        elif store_weights_in_compute_dtype:
            eff_dtype = cfg.resolve_compute_dtype(self.device)
            if eff_dtype in (torch.bfloat16, torch.float16):
                self.model.store_weights_in_compute_dtype_(eff_dtype)
                if self._geometry_decoder is not None:
                    self._geometry_decoder.store_weights_in_compute_dtype_(eff_dtype)

    @property
    def geometry_decoder(self) -> GeometryDecoder:
        """The :class:`GeometryDecoder` bound to this runner."""
        if self._geometry_decoder is None:
            raise RuntimeError(
                "This MemorInference runner has no GeometryDecoder attached. Pass "
                "geometry_decoder=GeometryDecoder(...) or load via "
                "MemorInference.from_checkpoint(...)."
            )
        return self._geometry_decoder

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        pointmap_head: PointmapHeadChoice | None = None,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool = False,
        store_weights_in_compute_dtype: bool = False,
        inference_config: InferenceConfig | None = None,
        quantize: QuantizeMode | None = None,
    ) -> MemorInference:
        """Load :class:`Memor` and :class:`GeometryDecoder` from a ``.safetensors`` checkpoint."""
        model = Memor.from_checkpoint(
            checkpoint_path,
            model_config=model_config,
            device=device,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
        )
        geometry = GeometryDecoder.from_checkpoint(
            checkpoint_path,
            pointmap_head=pointmap_head,
            model_config=model.config,
            device=device,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
        )
        cfg = inference_config or InferenceConfig(compute_dtype=compute_dtype)
        return cls(model, geometry_decoder=geometry, inference_config=cfg, quantize=quantize)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        device: str | torch.device = "cuda",
        pointmap_head: PointmapHeadChoice | None = None,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool = False,
        store_weights_in_compute_dtype: bool = False,
        inference_config: InferenceConfig | None = None,
        quantize: QuantizeMode | None = None,
    ) -> MemorInference:
        """Load a :class:`MemorInference` runner from Hugging Face Hub or a local path."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        merged: MemorConfig | Mapping[str, Any] | None = model_config
        if merged is None and resolved_config is not None:
            merged = resolved_config
        elif isinstance(model_config, Mapping) and resolved_config is not None:
            merged = {**resolved_config, **model_config}

        return cls.from_checkpoint(
            checkpoint_path,
            device=device,
            pointmap_head=pointmap_head,
            model_config=merged,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
            inference_config=inference_config,
            quantize=quantize,
        )

    @torch.inference_mode()
    def build_memory(
        self,
        images: Tensor,
        *,
        config: InferenceConfig | None = None,
        backend: BackendMode | None = None,
        routing: RoutingMode | None = None,
        compute_dtype: torch.dtype | None = None,
        embedding_dtype: torch.dtype | None = None,
        host_residual_above_tokens: int | None = None,
        quantize: QuantizeMode | None = None,
    ) -> SceneMemory:
        """Consolidate ``(V, 3, H, W)`` RGB images into a minimal :class:`SceneMemory`."""
        return self.model.build_memory(
            images,
            config=config or self.inference_config,
            backend=backend,
            routing=routing,
            compute_dtype=compute_dtype,
            embedding_dtype=embedding_dtype,
            host_residual_above_tokens=host_residual_above_tokens,
            quantize=quantize,
        )

    @torch.inference_mode()
    def reconstruct(
        self,
        images: Tensor,
        *,
        metric: bool = True,
        relative_to_first_view: bool = True,
        chunk_views: int | None = None,
        config: InferenceConfig | None = None,
        backend: BackendMode | None = None,
        routing: RoutingMode | None = None,
        compute_dtype: torch.dtype | None = None,
        embedding_dtype: torch.dtype | None = None,
        host_residual_above_tokens: int | None = None,
        quantize: QuantizeMode | None = None,
    ) -> GeometryPrediction:
        """Build scene memory, decode full 3D geometry, and release GPU memory."""
        with self.build_memory(
            images,
            config=config,
            backend=backend,
            routing=routing,
            compute_dtype=compute_dtype,
            embedding_dtype=embedding_dtype,
            host_residual_above_tokens=host_residual_above_tokens,
            quantize=quantize,
        ) as memory:
            return self.geometry_decoder.decode(
                memory,
                metric=metric,
                relative_to_first_view=relative_to_first_view,
                chunk_views=chunk_views,
            )
