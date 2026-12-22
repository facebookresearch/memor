# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared decoder protocol and coordinate helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from torch import Tensor

if TYPE_CHECKING:
    from memor.memory import SceneMemory

# Well-known epoch-scoped SceneMemory cache key published by GeometryDecoder.scale()
# so downstream decoders (e.g. TrackingDecoder) can reuse already-decoded metric scale.
METRIC_SCALE_CACHE_KEY = "memor.geometry.scale"


@runtime_checkable
class MemoryDecoder(Protocol):
    """Runtime-checkable protocol for built-in and external third-party Memor decoders.

    Any class implementing ``decode(self, memory: SceneMemory, ...)`` satisfies
    ``MemoryDecoder`` without inheriting from or registering inside ``memor``.
    """

    def decode(self, memory: SceneMemory, *args: Any, **kwargs: Any) -> Any: ...


def _transform_points_se3(points: Tensor, se3: Tensor) -> Tensor:
    """Apply a single ``(4, 4)`` SE(3) rigid transform to ``(..., 3)`` points in FP32."""
    rot = se3[:3, :3].float()
    trans = se3[:3, 3].float()
    return torch.matmul(points.float(), rot.transpose(0, 1)) + trans


def _load_config_json(config_path: Path) -> dict[str, Any]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config_path} must contain a JSON object of config fields.")
    return dict(raw)
