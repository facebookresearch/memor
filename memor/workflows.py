# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Concise external orchestration helpers composing :class:`GeometryDecoder` with task decoders.

Each decoder in :mod:`memor.decoders` is standalone and holds no references to other decoders.
The helpers here compose :class:`~memor.decoders.geometry.GeometryDecoder` with
:class:`~memor.decoders.tracking.TrackingDecoder`,
:class:`~memor.decoders.grounding.GroundingDecoder`, and
:class:`~memor.decoders.navigation.NavigationDecoder` when a workflow needs predicted poses,
3D pointmaps, metric scale, or shared VCT KV sessions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from memor.config import CoordinateFrame
from memor.decoders.geometry import GeometryDecoder, GeometryPrediction, PosePrediction
from memor.decoders.grounding import GroundingDecoder, GroundingPrediction
from memor.decoders.navigation import (
    NavigationDecoder,
    NavigationGoalFrame,
    NavigationPrediction,
)
from memor.decoders.tracking import TrackCameraFrame, TrackingDecoder, TrackPrediction
from memor.models.navigation import DEFAULT_MEMOR_FLOOR, DEFAULT_SOURCE_FLOOR_M

if TYPE_CHECKING:
    from memor.memory import SceneMemory


@torch.no_grad()
def track_points(
    memory: SceneMemory,
    query_points: Tensor | Sequence[Sequence[float]] | None = None,
    *,
    tracker: TrackingDecoder,
    geometry: GeometryDecoder,
    source_view: int = 0,
    target_views: Sequence[int] | Tensor | None = None,
    camera_view: TrackCameraFrame = "source",
    metric: bool = True,
    scale: Tensor | float | None = None,
    chunk_views: int | None = None,
) -> TrackPrediction:
    """Decode 4D point tracks while reusing ``geometry``'s metric scale and VCT KV bank."""
    eff_scale = (geometry.scale(memory) if scale is None else scale) if metric else None
    with geometry.vct_kv_session(memory, category="tracks", view_indices=None) as kv_read:
        return tracker.decode(
            memory,
            query_points,
            source_view=source_view,
            target_views=target_views,
            camera_view=camera_view,
            metric=metric,
            scale=eff_scale,
            kv_read=kv_read,
            chunk_views=chunk_views,
        )


@torch.no_grad()
def ground_scene(
    memory: SceneMemory,
    prompts: str | Sequence[str],
    *,
    grounder: GroundingDecoder,
    geometry: GeometryDecoder,
    points: GeometryPrediction | Tensor | np.ndarray | None = None,
    points_frame: CoordinateFrame = "first_view",
    view_indices: Sequence[int] | Tensor | None = None,
    camera_index: int | None = None,
    camera_pose: PosePrediction | Tensor | np.ndarray | None = None,
    camera_pose_frame: CoordinateFrame = "first_view",
    use_translation: bool = True,
    point_batch_size: int = 4096,
    prompt_batch_size: int = 8,
    chunk_views: int | None = None,
    max_ephemeral_kv_bytes: int | None = None,
) -> GroundingPrediction:
    """Ground text prompts over scene points with optional input or arbitrary freespace camera.

    Bridges view-0 (default) or Memor-coordinate points and camera poses into Memor's internal
    metric grounding coordinates using ``geometry``, then runs pure :meth:`GroundingDecoder.decode`.
    """
    if points_frame not in ("memor", "first_view"):
        raise ValueError(f"points_frame must be 'memor' or 'first_view', got {points_frame!r}.")
    if camera_pose_frame not in ("memor", "first_view"):
        raise ValueError(
            f"camera_pose_frame must be 'memor' or 'first_view', got {camera_pose_frame!r}."
        )
    if camera_index is not None and camera_pose is not None:
        raise ValueError("Provide either camera_index or camera_pose, not both.")
    if view_indices is not None and points is not None:
        raise ValueError("view_indices can only be used when points is None.")
    if camera_index is not None:
        if isinstance(camera_index, bool) or not isinstance(camera_index, int):
            raise ValueError(f"camera_index must be an int or None, got {camera_index!r}.")
        if not (0 <= camera_index < memory.num_views):
            raise IndexError(
                f"camera_index {camera_index} out of range for SceneMemory "
                f"with {memory.num_views} views."
            )

    geom_memor: GeometryPrediction | None = None
    points_memor: GeometryPrediction | Tensor | np.ndarray
    if points is None:
        geom_memor = geometry.decode(
            memory,
            view_indices=view_indices,
            metric=True,
            relative_to_first_view=False,
            chunk_views=chunk_views,
        )
        points_memor = geom_memor
    elif isinstance(points, GeometryPrediction):
        geom_memor = (
            points
            if (points.metric and not points.relative_to_first_view)
            else geometry.to_memor_coordinate(memory, points)
        )
        points_memor = geom_memor
    elif points_frame == "first_view":
        points_memor = geometry.to_memor_coordinate(
            memory, points, metric=True, relative_to_first_view=True
        )
    else:
        points_memor = points

    cam_memor: PosePrediction | Tensor | np.ndarray | None = None
    if camera_index is not None:
        if (
            geom_memor is not None
            and view_indices is None
            and geom_memor.camera_to_world.shape[0] == memory.num_views
        ):
            cam_memor = geom_memor.camera_to_world[camera_index : camera_index + 1]
        else:
            cam_memor = geometry.decode_poses(
                memory,
                [camera_index],
                metric=True,
                relative_to_first_view=False,
                chunk_views=chunk_views,
            )
    elif camera_pose is not None:
        if isinstance(camera_pose, PosePrediction):
            cam_memor = (
                camera_pose
                if (camera_pose.metric and not camera_pose.relative_to_first_view)
                else geometry.to_memor_coordinate(memory, camera_pose)
            )
        elif camera_pose_frame == "first_view":
            cam_memor = geometry.to_memor_coordinate(
                memory, camera_pose, metric=True, relative_to_first_view=True
            )
        else:
            cam_memor = camera_pose

    pred = grounder.decode(
        memory,
        prompts,
        points=points_memor,
        camera_pose=cam_memor,
        use_translation=use_translation,
        point_batch_size=point_batch_size,
        prompt_batch_size=prompt_batch_size,
        max_ephemeral_kv_bytes=max_ephemeral_kv_bytes,
    )
    if camera_index is not None:
        pred = replace(pred, camera_index=camera_index)
    return pred


@torch.no_grad()
def navigate_scene(
    memory: SceneMemory,
    *,
    navigator: NavigationDecoder,
    geometry: GeometryDecoder,
    goal: Tensor | Sequence[float] | Sequence[Sequence[float]] | None = None,
    goal_frame: NavigationGoalFrame = "memor",
    history_view_indices: Sequence[int] | Tensor | None = None,
    capture_times: Sequence[float] | Tensor | None = None,
    metric: bool = True,
    history_poses: Tensor | None = None,
    source_translation_floor: float = DEFAULT_SOURCE_FLOOR_M,
    memor_translation_floor: float = DEFAULT_MEMOR_FLOOR,
    num_samples: int | None = None,
    steps: int | None = None,
    min_sigma: float | None = None,
    terminal_clean_projection: bool = False,
    seed: int | Sequence[int] | None = None,
    persist_kv: bool | None = None,
) -> NavigationPrediction:
    """Decode future SE(3) navigation paths using history poses and scale from ``geometry``."""
    num_views = memory.num_views
    nav_cfg = navigator.config
    if num_views < nav_cfg.min_history_views:
        raise ValueError(
            f"Navigation requires at least {nav_cfg.min_history_views} views in SceneMemory, "
            f"got {num_views}."
        )
    if history_view_indices is None:
        num_hist = min(num_views, nav_cfg.default_history_views)
        hist_idx = list(range(num_views - num_hist, num_views))
    else:
        hist_idx = memory.resolve_view_indices(history_view_indices)
    if not (nav_cfg.min_history_views <= len(hist_idx) <= nav_cfg.max_history_views):
        raise ValueError(
            f"history_view_indices length ({len(hist_idx)}) must lie in "
            f"[{nav_cfg.min_history_views}, {nav_cfg.max_history_views}]."
        )

    memor_hist_poses = geometry.decode_poses(
        memory,
        view_indices=hist_idx,
        metric=False,
        relative_to_first_view=False,
    ).camera_to_world
    eff_scale = geometry.scale(memory) if (metric and history_poses is None) else None
    first_view_to_memor = (
        geometry.view0_anchor_c2w(memory, effective_scale=eff_scale).contiguous()
        if history_poses is None
        else None
    )

    return navigator.decode(
        memory,
        memor_history_poses=memor_hist_poses,
        scale=eff_scale,
        first_view_to_memor=first_view_to_memor,
        goal=goal,
        goal_frame=goal_frame,
        history_view_indices=hist_idx,
        capture_times=capture_times,
        metric=metric,
        history_poses=history_poses,
        source_translation_floor=source_translation_floor,
        memor_translation_floor=memor_translation_floor,
        num_samples=num_samples,
        steps=steps,
        min_sigma=min_sigma,
        terminal_clean_projection=terminal_clean_projection,
        seed=seed,
        persist_kv=persist_kv,
    )


__all__ = [
    "ground_scene",
    "navigate_scene",
    "track_points",
]
