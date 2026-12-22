# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Geometry, point-cloud export, COLMAP, edge, sky, and multi-view consistency utilities."""

from .colmap import write_colmap_zip
from .consistency import (
    compute_multiview_depth_confidence,
    consistency_mask_from_confidence,
    create_frustum_from_intrinsics,
    frustum_intersection_check,
)
from .edges import non_edge_masks
from .export import point_cloud, write_ply
from .geometry import (
    closed_form_pose_inverse,
    compose_relative_pose,
    convert_camera_pose_frame,
    look_at_camera_to_world,
    pose_7d_to_matrix,
    pose_matrix_to_7d,
    quaternion_inverse,
    quaternion_multiply,
    quaternion_to_rotation_matrix,
    recover_pinhole_intrinsics_from_ray_directions,
    rotation_matrix_to_quaternion,
    standardize_quaternion,
    transform_points,
)
from .sky import (
    SKYSEG_FILE,
    SKYSEG_REPO,
    SkySegmenter,
    non_sky_mask_from_response,
    resolve_sky_model,
    run_skyseg,
)

__all__ = [
    "SKYSEG_FILE",
    "SKYSEG_REPO",
    "SkySegmenter",
    "closed_form_pose_inverse",
    "compose_relative_pose",
    "compute_multiview_depth_confidence",
    "consistency_mask_from_confidence",
    "convert_camera_pose_frame",
    "create_frustum_from_intrinsics",
    "frustum_intersection_check",
    "look_at_camera_to_world",
    "non_edge_masks",
    "non_sky_mask_from_response",
    "point_cloud",
    "pose_7d_to_matrix",
    "pose_matrix_to_7d",
    "quaternion_inverse",
    "quaternion_multiply",
    "quaternion_to_rotation_matrix",
    "recover_pinhole_intrinsics_from_ray_directions",
    "resolve_sky_model",
    "rotation_matrix_to_quaternion",
    "run_skyseg",
    "standardize_quaternion",
    "transform_points",
    "write_colmap_zip",
    "write_ply",
]
