# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Camera and 3D geometry helpers.

Conventions:
- Camera coordinates use OpenCV axes (+X right, +Y down, +Z forward).
- Absolute poses are camera-to-world (c2w): ``p_world = R @ p_camera + t``.
- Relative transforms ``i -> j`` are ``inverse(c2w_j) @ c2w_i``.
- Quaternions use scalar-last ``(x, y, z, w)`` order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def quaternion_to_rotation_matrix(quat: Tensor) -> Tensor:
    """Convert ``(..., 4)`` XYZW quaternions to ``(..., 3, 3)`` rotation matrices."""
    if quat.shape[-1] != 4:
        raise ValueError(f"Expected quaternions with last dim 4, got shape {tuple(quat.shape)}.")
    unit = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = unit.unbind(dim=-1)

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    matrix = torch.stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ],
        dim=-1,
    )
    return matrix.reshape(*quat.shape[:-1], 3, 3)


def _sqrt_positive_part(x: Tensor) -> Tensor:
    positive = x > 0
    safe_x = torch.where(positive, x, torch.ones_like(x))
    return torch.where(positive, torch.sqrt(safe_x), torch.zeros_like(x))


def rotation_matrix_to_quaternion(matrix: Tensor) -> Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices to canonical ``(..., 4)`` XYZW unit quaternions."""
    if matrix.ndim < 2 or matrix.shape[-2:] != (3, 3):
        raise ValueError(
            f"Expected (..., 3, 3) rotation matrices, got shape {tuple(matrix.shape)}."
        )
    batch_shape = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = matrix.reshape(*batch_shape, 9).unbind(dim=-1)

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )
    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )
    candidates = quat_by_rijk / (2.0 * q_abs.clamp_min(0.1)[..., None])
    best = q_abs.argmax(dim=-1)
    gather_index = best[..., None, None].expand(*batch_shape, 1, 4)
    wxyz = candidates.gather(dim=-2, index=gather_index).squeeze(-2)
    xyzw = torch.stack((wxyz[..., 1], wxyz[..., 2], wxyz[..., 3], wxyz[..., 0]), dim=-1)
    xyzw = xyzw / xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(xyzw[..., 3:4] < 0, -xyzw, xyzw)


def standardize_quaternion(quat: Tensor) -> Tensor:
    """Canonicalize ``(..., 4)`` XYZW quaternions so the scalar component ``w >= 0``."""
    return torch.where(quat[..., 3:4] < 0, -quat, quat)


def quaternion_inverse(quat: Tensor) -> Tensor:
    """Invert ``(..., 4)`` XYZW quaternions."""
    conj = quat.clone()
    conj[..., :3] = -conj[..., :3]
    norm_sq = (quat * quat).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return conj / norm_sq


def quaternion_multiply(q1: Tensor, q2: Tensor) -> Tensor:
    """Hamilton product of ``(..., 4)`` XYZW quaternions."""
    x1, y1, z1, w1 = q1.unbind(dim=-1)
    x2, y2, z2, w2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dim=-1,
    )


def pose_7d_to_matrix(pose_7d: Tensor) -> Tensor:
    """Convert ``(..., 7)`` ``[tx, ty, tz, qx, qy, qz, qw]`` poses to ``(..., 4, 4)`` SE(3)."""
    if pose_7d.shape[-1] != 7:
        raise ValueError(f"Expected 7D poses [t(3), q_xyzw(4)], got shape {tuple(pose_7d.shape)}.")
    batch_shape = pose_7d.shape[:-1]
    rotations = quaternion_to_rotation_matrix(pose_7d[..., 3:])
    matrices = (
        torch.eye(4, device=pose_7d.device, dtype=pose_7d.dtype)
        .view(*((1,) * len(batch_shape)), 4, 4)
        .repeat(*batch_shape, 1, 1)
    )
    matrices[..., :3, :3] = rotations
    matrices[..., :3, 3] = pose_7d[..., :3]
    return matrices


def closed_form_pose_inverse(se3: Tensor | np.ndarray) -> Tensor | np.ndarray:
    """Closed-form SE(3) inverse for ``(..., 4, 4)`` rigid transforms (torch or numpy)."""
    if se3.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) SE(3) matrices, got shape {tuple(se3.shape)}.")
    if isinstance(se3, np.ndarray):
        rot = se3[..., :3, :3]
        trans = se3[..., :3, 3:]
        rot_t = np.swapaxes(rot, -1, -2)
        inv = np.zeros_like(se3)
        inv[..., :3, :3] = rot_t
        inv[..., :3, 3:] = -np.matmul(rot_t, trans)
        inv[..., 3, 3] = 1.0
        return inv

    rot = se3[..., :3, :3]
    trans = se3[..., :3, 3:]
    rot_t = rot.transpose(-1, -2)
    inv = torch.zeros_like(se3)
    inv[..., :3, :3] = rot_t
    inv[..., :3, 3:] = -torch.matmul(rot_t, trans)
    inv[..., 3, 3] = 1.0
    return inv


def compose_relative_pose(source_c2w: Tensor, target_c2w: Tensor) -> Tensor:
    """Compute camera ``source -> target`` transform ``inverse(target_c2w) @ source_c2w``."""
    return torch.matmul(closed_form_pose_inverse(target_c2w), source_c2w)


def transform_points(local_points: Tensor, camera_to_world: Tensor) -> Tensor:
    """Transform ``(V, H, W, 3)`` camera-frame points to world space via ``(V, 4, 4)`` c2w."""
    rotations = camera_to_world[:, :3, :3]
    translations = camera_to_world[:, :3, 3]
    return torch.einsum("vij,vhwj->vhwi", rotations, local_points) + translations[:, None, None, :]


def recover_pinhole_intrinsics_from_ray_directions(ray_directions: Tensor) -> Tensor:
    """Estimate zero-skew pinhole intrinsics ``(V, 3, 3)`` from ``(V, H, W, 3)`` camera rays.

    Uses integer pixel centers ``(0..W-1, 0..H-1)`` and solves the decoupled
    normal equations ``u = cx + fx * (dx / dz)`` and ``v = cy + fy * (dy / dz)``
    in FP32 over a subsampled spatial grid.
    """
    squeeze = ray_directions.ndim == 3
    if squeeze:
        ray_directions = ray_directions.unsqueeze(0)
    if ray_directions.ndim != 4 or ray_directions.shape[-1] != 3:
        raise ValueError(
            f"Expected ray_directions of shape (V, H, W, 3), got {tuple(ray_directions.shape)}."
        )

    batch_size, height, width, _ = ray_directions.shape
    device = ray_directions.device
    with torch.autocast(device_type=device.type, enabled=False):
        rays = ray_directions.float()
        step_h = max(1, height // 50)
        step_w = max(1, width // 50)
        h_idx = torch.arange(0, height, step_h, device=device)
        w_idx = torch.arange(0, width, step_w, device=device)

        x_grid, y_grid = torch.meshgrid(
            w_idx.float(),
            h_idx.float(),
            indexing="xy",
        )
        x_flat = x_grid.reshape(1, -1).expand(batch_size, -1)
        y_flat = y_grid.reshape(1, -1).expand(batch_size, -1)

        sampled = rays[:, h_idx[:, None], w_idx[None, :], :]
        dx = sampled[..., 0].reshape(batch_size, -1)
        dy = sampled[..., 1].reshape(batch_size, -1)
        dz = sampled[..., 2].reshape(batch_size, -1).clamp_min(1e-6)
        ratio_x = dx / dz
        ratio_y = dy / dz

        ones = torch.ones_like(x_flat)
        reg = torch.eye(2, device=device, dtype=torch.float32).unsqueeze(0) * 1e-6

        design_x = torch.stack([ones, ratio_x], dim=2)
        sol_x = torch.linalg.solve(
            torch.bmm(design_x.transpose(1, 2), design_x) + reg,
            torch.bmm(design_x.transpose(1, 2), x_flat.unsqueeze(2)),
        ).squeeze(2)
        cx, fx = sol_x[:, 0], sol_x[:, 1]

        design_y = torch.stack([ones, ratio_y], dim=2)
        sol_y = torch.linalg.solve(
            torch.bmm(design_y.transpose(1, 2), design_y) + reg,
            torch.bmm(design_y.transpose(1, 2), y_flat.unsqueeze(2)),
        ).squeeze(2)
        cy, fy = sol_y[:, 0], sol_y[:, 1]

        intrinsics = torch.zeros((batch_size, 3, 3), device=device, dtype=torch.float32)
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy
        intrinsics[:, 2, 2] = 1.0

    return intrinsics[0] if squeeze else intrinsics


def pose_matrix_to_7d(camera_to_world: Tensor) -> Tensor:
    """Convert ``(..., 4, 4)`` c2w SE(3) matrices to ``(..., 7)`` FP32 ``[t, q_xyzw]`` poses.

    Quaternions are unit-normalized and sign-canonicalized (scalar-last ``(x, y, z, w)``).
    """
    if camera_to_world.ndim < 2 or camera_to_world.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected camera_to_world of shape (..., 4, 4), got {tuple(camera_to_world.shape)}."
        )
    with torch.autocast(device_type=camera_to_world.device.type, enabled=False):
        mat = camera_to_world.float()
        quat = standardize_quaternion(
            F.normalize(rotation_matrix_to_quaternion(mat[..., :3, :3]), dim=-1)
        )
        return torch.cat((mat[..., :3, 3], quat), dim=-1)


def look_at_camera_to_world(
    eye: Tensor | Sequence[float],
    target: Tensor | Sequence[float],
    up: Tensor | Sequence[float] = (0.0, -1.0, 0.0),
) -> Tensor:
    """Construct right-handed OpenCV ``c2w`` ``(..., 4, 4)`` FP32 pose(s) looking at ``target``.

    Follows Memor's OpenCV camera convention (``+X`` right, ``+Y`` down, ``+Z`` forward).
    ``up`` points toward the desired top of the image (e.g. ``(0, -1, 0)`` in OpenCV view-0
    coordinates, or ``(0, 0, 1)`` in a Z-up world frame).
    """
    ref_device = (
        eye.device
        if isinstance(eye, Tensor)
        else (
            target.device
            if isinstance(target, Tensor)
            else (up.device if isinstance(up, Tensor) else torch.device("cpu"))
        )
    )
    eye_t = torch.as_tensor(eye, device=ref_device, dtype=torch.float32)
    target_t = torch.as_tensor(target, device=ref_device, dtype=torch.float32)
    up_t = torch.as_tensor(up, device=ref_device, dtype=torch.float32)
    if eye_t.shape[-1] != 3 or target_t.shape[-1] != 3 or up_t.shape[-1] != 3:
        raise ValueError(
            "eye, target, and up must have trailing dimension 3, got "
            f"{tuple(eye_t.shape)}, {tuple(target_t.shape)}, {tuple(up_t.shape)}."
        )
    eye_b, target_b, up_b = torch.broadcast_tensors(eye_t, target_t, up_t)
    if not (
        torch.isfinite(eye_b).all()
        and torch.isfinite(target_b).all()
        and torch.isfinite(up_b).all()
    ):
        raise ValueError("eye, target, and up must contain only finite values.")

    with torch.autocast(device_type=ref_device.type, enabled=False):
        fwd = target_b - eye_b
        fwd_norm = fwd.norm(dim=-1, keepdim=True)
        if bool((fwd_norm < 1e-6).any()):
            raise ValueError("eye and target must be distinct points (norm >= 1e-6).")
        z_axis = fwd / fwd_norm

        # OpenCV +X right = normalize(z_forward x up_world); +Y down = z_forward x x_right.
        x_raw = torch.cross(z_axis, up_b, dim=-1)
        x_norm = x_raw.norm(dim=-1, keepdim=True)
        if bool((x_norm < 1e-6).any()):
            raise ValueError("Viewing direction (target - eye) must not be parallel to up.")
        x_axis = x_raw / x_norm
        y_axis = torch.cross(z_axis, x_axis, dim=-1)
        y_axis = F.normalize(y_axis, dim=-1)

        rot = torch.stack((x_axis, y_axis, z_axis), dim=-1)
        c2w = torch.zeros((*eye_b.shape[:-1], 4, 4), device=ref_device, dtype=torch.float32)
        c2w[..., :3, :3] = rot
        c2w[..., :3, 3] = eye_b
        c2w[..., 3, 3] = 1.0
        return c2w


def convert_camera_pose_frame(
    camera_pose: Tensor,
    source_to_target: Tensor,
    *,
    scale: float | Tensor = 1.0,
) -> Tensor:
    """Transform OpenCV ``c2w`` pose(s) ``(..., 4, 4)`` or ``(..., 7)`` into a target frame.

    Applies the rigid or similarity transform ``x_target = scale * (R_tf @ x_source) + t_tf``
    to camera-to-world poses:

    - ``R_target = R_tf @ R_source``
    - ``t_target = scale * (R_tf @ t_source) + t_tf``

    Preserves the input pose representation (``(..., 4, 4)`` returns ``(..., 4, 4)``;
    ``(..., 7)`` returns ``(..., 7)`` ``[t, standardized q_xyzw]``).
    """
    if source_to_target.shape != (4, 4):
        raise ValueError(
            f"source_to_target must have shape (4, 4), got {tuple(source_to_target.shape)}."
        )
    device = camera_pose.device
    with torch.autocast(device_type=device.type, enabled=False):
        tf = source_to_target.detach().to(device=device, dtype=torch.float32)
        if not torch.isfinite(tf).all():
            raise ValueError("source_to_target must contain only finite values.")
        scale_t = (
            scale.detach().to(device=device, dtype=torch.float32)
            if isinstance(scale, Tensor)
            else torch.tensor(float(scale), device=device, dtype=torch.float32)
        )
        if not torch.isfinite(scale_t).all() or bool((scale_t <= 0.0).any()):
            raise ValueError(f"scale must be finite and positive, got {scale!r}.")

        pose_f = camera_pose.detach().float()
        if not torch.isfinite(pose_f).all():
            raise ValueError("camera_pose must contain only finite values.")

        r_tf = tf[:3, :3]
        t_tf = tf[:3, 3]
        if pose_f.ndim >= 2 and pose_f.shape[-2:] == (4, 4):
            out = torch.zeros_like(pose_f)
            out[..., :3, :3] = torch.matmul(r_tf, pose_f[..., :3, :3])
            out[..., :3, 3] = (
                torch.matmul(pose_f[..., :3, 3], r_tf.transpose(-1, -2)) * scale_t + t_tf
            )
            out[..., 3, 3] = 1.0
            return out

        if pose_f.ndim >= 1 and pose_f.shape[-1] == 7:
            quat_norms = pose_f[..., 3:].norm(dim=-1)
            if bool((quat_norms < 1e-8).any()):
                raise ValueError("camera_pose quaternions must be nonzero.")
            r_in = quaternion_to_rotation_matrix(pose_f[..., 3:] / quat_norms.unsqueeze(-1))
            r_out = torch.matmul(r_tf, r_in)
            q_out = standardize_quaternion(
                F.normalize(rotation_matrix_to_quaternion(r_out), dim=-1)
            )
            t_out = torch.matmul(pose_f[..., :3], r_tf.transpose(-1, -2)) * scale_t + t_tf
            return torch.cat((t_out, q_out), dim=-1)

        raise ValueError(
            f"camera_pose must have shape (..., 4, 4) or (..., 7), got {tuple(pose_f.shape)}."
        )
