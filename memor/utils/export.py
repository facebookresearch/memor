# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Point-cloud extraction and binary PLY export."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write ``(N, 3)`` float points with ``(N, 3)`` uint8 RGB colors as a binary PLY file."""
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points must be (N, 3)")
    if colors.shape != points.shape or colors.dtype != np.uint8:
        raise ValueError("colors must be (N, 3) uint8 and match points")
    with np.errstate(over="ignore", invalid="ignore"):
        points = points.astype(np.float32, copy=False)
    if not np.isfinite(points).all():
        raise ValueError("points must be finite float32 coordinates")

    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex "
        f"{len(points)}\nproperty float x\nproperty float y\nproperty float "
        "z\nproperty uchar red\nproperty uchar green\nproperty uchar "
        "blue\nend_header\n"
    )
    vertex = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ],
    )
    vertex["x"], vertex["y"], vertex["z"] = np.asarray(points, dtype=np.float32).T
    vertex["r"], vertex["g"], vertex["b"] = np.asarray(colors, dtype=np.uint8).T
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header.encode())
        handle.write(vertex.tobytes())


def point_cloud(
    points: np.ndarray,
    images: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite ``(N, 3)`` float32 points and ``(N, 3)`` uint8 RGB colors.

    Args:
        points: ``(V, H, W, 3)`` world coordinates.
        images: ``(V, 3, H, W)`` float RGB images in ``[0, 1]``.
        mask: Optional ``(V, H, W)`` boolean keep mask.
    """
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("points must be (V, H, W, 3)")
    views, height, width, _ = points.shape
    if images.shape != (views, 3, height, width):
        raise ValueError("images must be (V, 3, H, W) and match points")
    if mask is not None and (mask.shape != (views, height, width) or mask.dtype != np.bool_):
        raise ValueError("mask must be boolean with shape (V, H, W)")

    with np.errstate(over="ignore", invalid="ignore"):
        xyz = points.reshape(-1, 3).astype(np.float32, copy=False)
    rgb = images.transpose(0, 2, 3, 1).reshape(-1, 3)
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb).all(axis=1)
    if mask is not None:
        valid &= mask.reshape(-1)
    if not valid.any():
        return xyz[:0], np.empty((0, 3), dtype=np.uint8)
    return xyz[valid], (np.clip(rgb[valid], 0.0, 1.0) * 255.0).round().astype(np.uint8)
