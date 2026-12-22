# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sky segmentation following VGGT / VGGT-Omega / LoopMap (``skyseg.onnx``).

The model is ``skyseg.onnx`` (Hugging Face ``JianyuanWang/skyseg``, MIT license;
from https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing), run
with ONNX Runtime on CPU. Pre- and post-processing follow VGGT's ``run_skyseg``
/ ``segment_sky``: RGB images are resized to 320x320, ImageNet-standardized,
min-max normalized to ``[0, 255]`` uint8, resized back to ``(H, W)``, and pixels
below ``32`` are non-sky.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch import Tensor

SKYSEG_REPO = "JianyuanWang/skyseg"
SKYSEG_FILE = "skyseg.onnx"
SKYSEG_REVISION = "3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f"
_INPUT_SIZE = (320, 320)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resize_u8(array: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Resize a 2D or 3D uint8 array to ``(width, height)`` using cv2 if installed else Pillow."""
    try:
        import cv2

        return cv2.resize(array, dsize=size_wh)
    except ImportError:
        return np.asarray(
            Image.fromarray(array).resize(size_wh, resample=Image.Resampling.BILINEAR)
        )


def resolve_sky_model(path: str | Path | None = None) -> Path:
    """Return ``path``, else ``$MEMOR_SKYSEG_MODEL``, else download ``skyseg.onnx`` from HF Hub."""
    resolved = path or os.environ.get("MEMOR_SKYSEG_MODEL")
    if resolved:
        model_path = Path(resolved).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"Sky segmentation model is not a regular file: {model_path}")
        return model_path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(SKYSEG_REPO, SKYSEG_FILE, revision=SKYSEG_REVISION))


def run_skyseg(session: Any, image_rgb_u8: np.ndarray) -> np.ndarray:
    """Return ``(320, 320)`` uint8 sky response for one ``(H, W, 3)`` RGB uint8 image."""
    if image_rgb_u8.ndim != 3 or image_rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {image_rgb_u8.shape}.")
    resized = _resize_u8(np.ascontiguousarray(image_rgb_u8), _INPUT_SIZE)
    x = resized.astype(np.float32)
    x = (x / 255.0 - _MEAN) / _STD
    x = x.transpose(2, 0, 1).reshape(1, 3, _INPUT_SIZE[1], _INPUT_SIZE[0]).astype(np.float32)

    output = np.asarray(
        session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: x})
    ).squeeze()
    if output.shape != (_INPUT_SIZE[1], _INPUT_SIZE[0]):
        raise ValueError(f"Unexpected sky model response shape: {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError("Sky model response contains non-finite values.")

    # A constant response cannot separate sky from scene: preserve the scene.
    low, high = float(output.min()), float(output.max())
    if low == high:
        return np.zeros(output.shape, dtype=np.uint8)
    norm = (output.astype(np.float64) - low) / (high - low)
    return (norm * 255.0).astype(np.uint8)


def non_sky_mask_from_response(response: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Return ``(H, W)`` boolean non-sky mask from ``run_skyseg`` response (VGGT: ``< 32``)."""
    return _resize_u8(response, (size_hw[1], size_hw[0])) < 32


class SkySegmenter:
    """Compute boolean non-sky masks using VGGT-Omega / LoopMap's ``skyseg.onnx``."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        try:
            import onnxruntime
        except ImportError as error:
            raise ImportError(
                "Sky filtering requires `onnxruntime`. Install it with "
                "`pip install onnxruntime` or `pip install 'memor[sky]'`."
            ) from error

        self.model_path = resolve_sky_model(model_path)
        self.session = onnxruntime.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )

    def non_sky_masks(self, images: Tensor | np.ndarray) -> np.ndarray:
        """Return ``(V, H, W)`` bool (True where non-sky) for ``(V, 3, H, W)`` RGB images.

        Accepts either float RGB in ``[0, 1]`` or uint8 RGB in ``[0, 255]``.
        """
        arr = images.detach().cpu().numpy() if isinstance(images, Tensor) else np.asarray(images)
        if arr.ndim != 4 or arr.shape[1] != 3:
            raise ValueError(f"Expected images of shape (V, 3, H, W), got {arr.shape}.")
        if arr.shape[0] == 0:
            return np.empty((0, arr.shape[2], arr.shape[3]), dtype=bool)

        masks: list[np.ndarray] = []
        is_u8 = arr.dtype == np.uint8
        for view in arr:
            hwc = np.transpose(view, (1, 2, 0))
            if is_u8:
                rgb_u8 = np.ascontiguousarray(hwc)
            else:
                rgb_u8 = (np.clip(hwc, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            response = run_skyseg(self.session, rgb_u8)
            masks.append(non_sky_mask_from_response(response, (arr.shape[2], arr.shape[3])))
        return np.stack(masks, axis=0)
