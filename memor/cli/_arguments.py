# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared argument parsing, input/output validation, and model loading for Memor CLIs."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from memor._device import is_mps_available, is_xpu_available
from memor.config import (
    BackendMode,
    InferenceConfig,
    PointmapHeadChoice,
    QuantizeMode,
    RoutingMode,
)
from memor.inference import MemorInference
from memor.utils.edges import non_edge_masks

GIB = 1024**3
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RESIZE_POLICIES = ("strict", "stretch")
BACKEND_MODES: tuple[BackendMode, ...] = (
    "auto",
    "exact_optimized",
    "exact_eager",
    "accelerated",
    "accelerated_w8a16_kv8",
)
QUANTIZE_MODES: tuple[QuantizeMode, ...] = ("auto", "off", "w8a16", "kv_int8", "w8a16_kv8")
ROUTING_MODES: tuple[RoutingMode, ...] = ("auto", "sparse", "dense")
COMPUTE_DTYPES = ("auto", "float32", "bfloat16", "float16")
EMBEDDING_DTYPES = ("bfloat16", "float32", "float16")
DECODE_TARGETS = ("geometry", "poses", "scale")
POINTMAP_HEAD_CHOICES = ("auto", "dpt", "linear")


def validate_device(device: str) -> str:
    """Validate a PyTorch device specifier string (CUDA/ROCm, XPU, MPS, or CPU)."""
    try:
        parsed = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid device: {device!r}") from error
    if parsed.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA/ROCm device requested ({device!r}), but CUDA/ROCm is not available")
    if parsed.type == "xpu" and not is_xpu_available():
        raise ValueError(f"Intel XPU device requested ({device!r}), but XPU is not available")
    if parsed.type == "mps" and not is_mps_available():
        raise ValueError(f"Apple MPS device requested ({device!r}), but MPS is not available")
    return device


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return value


def patch_multiple(text: str) -> int:
    value = positive_int(text)
    if value % 16:
        raise argparse.ArgumentTypeError("must be a positive multiple of 16")
    return value


def unit_interval_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be a finite number in [0, 1]")
    return value


def nonnegative_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return value


def optional_nonnegative_float(text: str) -> float | None:
    if text.strip().lower() in ("auto", "none"):
        return None
    return nonnegative_float(text)


def parse_compute_dtype(name: str) -> torch.dtype | None:
    """Convert CLI compute dtype names to ``torch.dtype`` (or ``None`` for auto)."""
    mapping: dict[str, torch.dtype | None] = {
        "auto": None,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if name not in mapping:
        raise ValueError(f"unsupported compute dtype: {name!r}")
    return mapping[name]


def parse_embedding_dtype(name: str) -> torch.dtype:
    """Convert CLI EmbeddingBank dtype names to ``torch.dtype``."""
    mapping: dict[str, torch.dtype] = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
    }
    if name not in mapping:
        raise ValueError(f"unsupported embedding dtype: {name!r}")
    return mapping[name]


def gib_to_bytes(gib: float | None) -> int | None:
    """Convert an optional GiB budget to integer bytes."""
    return None if gib is None else int(gib * GIB)


def image_paths(directory: Path) -> list[Path]:
    """Return sorted supported image files directly under ``directory``."""
    if not directory.is_dir():
        raise ValueError(f"not an image directory: {directory}")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )
    if not paths:
        raise ValueError(f"no supported images in {directory}")
    return paths


def video_frames(video: Path, every: int, directory: Path) -> list[Path]:
    """Extract every ``every``-th frame from ``video`` into ``directory`` using OpenCV."""
    try:
        import cv2
    except ImportError as error:
        raise ValueError(
            "Loading video files requires opencv-python-headless "
            "(install with `pip install 'memor[demo]'` or `pip install opencv-python-headless`)."
        ) from error

    if every < 1:
        raise ValueError("video sampling interval must be positive")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {video}")
        paths: list[Path] = []
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                path = directory / f"{index:06d}.png"
                try:
                    written = cv2.imwrite(str(path), frame)
                except cv2.error as error:
                    raise OSError(f"could not write video frame {path}") from error
                if not written:
                    raise OSError(f"could not write video frame {path}")
                paths.append(path)
            index += 1
        if not paths:
            raise ValueError(f"video has no decodable frames: {video}")
        return paths
    finally:
        capture.release()


def output_file(path: Path) -> None:
    """Validate that ``path`` can be written as a regular file without broken symlinks."""
    if path.is_symlink() and not path.exists():
        raise ValueError(f"output is a broken symlink: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"output is not a regular file: {path}")
    for parent in path.parents:
        if parent.is_symlink() and not parent.exists():
            raise ValueError(f"output parent is a broken symlink: {parent}")
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"output parent is not a directory: {parent}")


def empty_output_directory(path: Path) -> None:
    """Validate that ``path`` does not exist yet or is an empty directory."""
    if path.is_symlink() and not path.exists():
        raise ValueError(f"output is a broken symlink: {path}")
    if not path.exists():
        output_file(path)
    elif not path.is_dir() or any(path.iterdir()):
        raise ValueError(f"output must be a new or empty directory: {path}")


def _looks_like_hub_repo_id(spec: str) -> bool:
    if spec.startswith(("/", ".", "~")) or "\\" in spec:
        return False
    parts = spec.split("/")
    if len(parts) != 2 or not all(parts):
        return False
    return Path(spec).suffix.lower() not in {".safetensors", ".pth", ".pt", ".bin", ".json"}


def load_runner(
    checkpoint: str,
    *,
    device: str,
    pointmap_head: PointmapHeadChoice | None = None,
    compute_dtype: torch.dtype | None = None,
    fold_weights: bool = False,
    store_weights_in_compute_dtype: bool = False,
    inference_config: InferenceConfig | None = None,
    quantize: QuantizeMode | None = None,
) -> MemorInference:
    """Load :class:`MemorInference` from a local file, model directory, or Hub repo ID."""
    candidate = Path(checkpoint).expanduser()
    if candidate.is_file():
        return MemorInference.from_checkpoint(
            candidate,
            device=device,
            pointmap_head=pointmap_head,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
            inference_config=inference_config,
            quantize=quantize,
        )
    if candidate.is_dir() or _looks_like_hub_repo_id(checkpoint):
        return MemorInference.from_pretrained(
            candidate if candidate.is_dir() else checkpoint,
            device=device,
            pointmap_head=pointmap_head,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
            inference_config=inference_config,
            quantize=quantize,
        )
    raise FileNotFoundError(f"checkpoint path not found: {checkpoint}")


def build_inference_config(
    *,
    backend: BackendMode = "auto",
    quantize: QuantizeMode = "auto",
    routing: RoutingMode = "auto",
    compute_dtype: torch.dtype | None = None,
    embedding_dtype: torch.dtype = torch.bfloat16,
    chunk_views: int | None = None,
    encode_chunk_views: int | None = None,
    projection_chunk_views: int | None = None,
    query_chunk_tokens: int | None = None,
    decode_chunk_views: int | None = None,
    host_residual_above_tokens: int | None = None,
    aat_cache_bytes: int | None = None,
    aat_cache_free_fraction: float | None = None,
    vct_cache_bytes: int | None = None,
    cache_reserve_bytes: int | None = None,
) -> InferenceConfig:
    """Construct an :class:`InferenceConfig` from CLI flags."""
    defaults = InferenceConfig()
    return InferenceConfig(
        backend=backend,
        quantize=quantize,
        routing=routing,
        compute_dtype=compute_dtype,
        embedding_dtype=embedding_dtype,
        encode_chunk_views=(
            encode_chunk_views
            if encode_chunk_views is not None
            else (chunk_views if chunk_views is not None else defaults.encode_chunk_views)
        ),
        projection_chunk_views=(
            projection_chunk_views
            if projection_chunk_views is not None
            else (chunk_views if chunk_views is not None else defaults.projection_chunk_views)
        ),
        query_chunk_tokens=(
            query_chunk_tokens if query_chunk_tokens is not None else defaults.query_chunk_tokens
        ),
        decode_chunk_views=(
            decode_chunk_views
            if decode_chunk_views is not None
            else (chunk_views if chunk_views is not None else defaults.decode_chunk_views)
        ),
        host_residual_above_tokens=host_residual_above_tokens,
        aat_cache_bytes=(
            aat_cache_bytes if aat_cache_bytes is not None else defaults.aat_cache_bytes
        ),
        aat_cache_free_fraction=(
            aat_cache_free_fraction
            if aat_cache_free_fraction is not None
            else defaults.aat_cache_free_fraction
        ),
        vct_cache_bytes=(
            vct_cache_bytes if vct_cache_bytes is not None else defaults.vct_cache_bytes
        ),
        cache_reserve_bytes=cache_reserve_bytes,
    )


def npz_payload(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """Filter out ``None`` entries so saved ``.npz`` files load with ``allow_pickle=False``."""
    return {key: value for key, value in arrays.items() if value is not None}


def build_point_cloud_mask(
    points: np.ndarray,
    camera_to_world: np.ndarray | None,
    validity_mask: np.ndarray | None,
    *,
    mask_threshold: float = 0.0,
    filter_edges: bool = False,
) -> np.ndarray | None:
    """Build an optional ``(V, H, W)`` boolean point keep mask from validity and edge filters."""
    keep: np.ndarray | None = None
    if validity_mask is not None:
        arr = np.asarray(validity_mask)
        if arr.dtype == np.bool_:
            keep = arr.copy()
        elif mask_threshold > 0.0:
            keep = arr >= mask_threshold
    elif mask_threshold > 0.0:
        raise ValueError("--mask-threshold > 0 requires a 'mask' array")
    if filter_edges:
        poses = camera_to_world
        if poses is None:
            poses = np.broadcast_to(np.eye(4, dtype=np.float32), (points.shape[0], 4, 4)).copy()
        edges = non_edge_masks(points, poses)
        keep = edges if keep is None else (keep & edges)
    return keep
