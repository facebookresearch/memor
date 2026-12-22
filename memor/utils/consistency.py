# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""MapAnything-style multi-view geometric depth consistency confidence & masking.

Pure-PyTorch implementation following MapAnything's ``multiview_confidence`` and
``intersection_check`` modules (with zero extra dependencies):

1. Build each view's 8-corner camera frustum from estimated pinhole intrinsics and
   ``[near, far]`` depth bounds, transformed into world coordinates.
2. Compute the ``(V, V)`` boolean frustum-intersection matrix via chunked
   frustum-containment + Möller-Trumbore triangle-triangle checks.
3. For each source view, project its world 3D points into every overlapping target
   view, sample target Z-depth with nearest-neighbor ``grid_sample``, and count
   inliers where ``|z_expected - z_sampled| < abs_thresh + rel_thresh * z_expected``.
4. Return per-pixel confidence ``inliers / (inliers + outliers + 1e-10)`` in ``[0, 1]``
   and convert it to a boolean mask via MapAnything's per-view percentile rule (or an
   explicit confidence threshold).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from memor.utils.geometry import closed_form_pose_inverse

_FRUSTUM_TRIANGLE_INDS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 3),
    (0, 3, 7),
    (0, 7, 4),
    (1, 2, 6),
    (1, 6, 5),
    (1, 4, 5),
    (1, 0, 4),
    (2, 6, 7),
    (2, 3, 7),
    (6, 7, 4),
    (6, 5, 4),
)
_FRUSTUM_PLANE_INDS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 3),
    (1, 6, 2),
    (0, 3, 7),
    (2, 6, 3),
    (0, 5, 1),
    (6, 5, 4),
)


def create_frustum_from_intrinsics(
    intrinsics: Tensor,
    near: Tensor,
    far: Tensor,
) -> Tensor:
    """Create ``(V, 8, 3)`` camera-frame frustum corner coordinates from pinhole intrinsics."""
    fx, fy = intrinsics[:, 0, 0], intrinsics[:, 1, 1]
    cx, cy = intrinsics[:, 0, 2], intrinsics[:, 1, 2]

    near_x = near * (cx / fx.clamp(min=1e-6))
    near_y = near * (cy / fy.clamp(min=1e-6))
    far_x = far * (cx / fx.clamp(min=1e-6))
    far_y = far * (cy / fy.clamp(min=1e-6))

    near_z = near
    far_z = far
    near_plane = torch.stack(
        [
            torch.stack([near_x, near_y, near_z], dim=-1),
            torch.stack([-near_x, near_y, near_z], dim=-1),
            torch.stack([-near_x, -near_y, near_z], dim=-1),
            torch.stack([near_x, -near_y, near_z], dim=-1),
        ],
        dim=1,
    )
    far_plane = torch.stack(
        [
            torch.stack([far_x, far_y, far_z], dim=-1),
            torch.stack([-far_x, far_y, far_z], dim=-1),
            torch.stack([-far_x, -far_y, far_z], dim=-1),
            torch.stack([far_x, -far_y, far_z], dim=-1),
        ],
        dim=1,
    )
    return torch.cat([near_plane, far_plane], dim=1)


def _frustum_to_planes(frustums: Tensor) -> Tensor:
    """Convert ``(B, 8, 3)`` frustums to ``(B, 6, 4)`` inward plane equations ``[a, b, c, d]``."""
    planes: list[Tensor] = []
    for i0, i1, i2 in _FRUSTUM_PLANE_INDS:
        normal = torch.linalg.cross(
            frustums[:, i1] - frustums[:, i0],
            frustums[:, i2] - frustums[:, i0],
            dim=1,
        )
        normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=1e-8)
        d = -(normal * frustums[:, i0]).sum(dim=1, keepdim=True)
        planes.append(torch.cat([normal, d], dim=-1))
    return torch.stack(planes, dim=1)


def _frustums_in_frustum_check(frustums: Tensor, *, chunk_size: int) -> Tensor:
    """Check whether any frustum vertex lies inside another frustum -> ``(V, V)`` bool."""
    num_views = frustums.shape[0]
    device = frustums.device
    planes = _frustum_to_planes(frustums)  # (V, 6, 4)
    ref_vertex = frustums[:, 0, :]  # (V, 3) — exact MapAnything vertex check
    contained = torch.zeros((num_views, num_views), dtype=torch.bool, device=device)

    for i in range(0, num_views, chunk_size):
        i_end = min(i + chunk_size, num_views)
        pi_n = planes[i:i_end, :, :3]  # (Ci, 6, 3)
        pi_d = planes[i:i_end, :, 3]  # (Ci, 6)
        for j in range(0, num_views, chunk_size):
            j_end = min(j + chunk_size, num_views)
            vj = ref_vertex[j:j_end]  # (Cj, 3)
            # (Ci, Cj, 6)
            signed = torch.einsum("ipk,jk->ijp", pi_n, vj) + pi_d.unsqueeze(1)
            inside = (signed >= 0).all(dim=-1)
            contained[i:i_end, j:j_end] |= inside
            contained[j:j_end, i:i_end] |= inside.transpose(0, 1)
    return contained


def _segment_triangle_intersection(
    start_points: Tensor,
    end_points: Tensor,
    triangles: Tensor,
) -> Tensor:
    """Möller-Trumbore segment-triangle intersection for ``(N, 3)`` segments and tris."""
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    edge1 = v1 - v0
    edge2 = v2 - v0
    ray_vec = end_points - start_points
    max_len = ray_vec.norm(dim=1)
    ray_dir = ray_vec / max_len.clamp(min=1e-12).unsqueeze(1)
    h = torch.linalg.cross(ray_dir, edge2, dim=1)
    a = (edge1 * h).sum(dim=1)

    eps = 1e-6
    valid = a.abs() > eps
    inv_a = torch.zeros_like(a)
    inv_a[valid] = 1.0 / a[valid]

    s = start_points - v0
    u = inv_a * (s * h).sum(dim=1)
    q = torch.linalg.cross(s, edge1, dim=1)
    v = inv_a * (ray_dir * q).sum(dim=1)
    t = inv_a * (edge2 * q).sum(dim=1)
    return (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t >= eps) & (t <= max_len)


def _triangle_pair_intersection(triangles1: Tensor, triangles2: Tensor) -> Tensor:
    """Return ``(N,)`` bool indicating whether paired 3D triangles ``(N, 3, 3)`` intersect."""
    n_pairs = triangles1.shape[0]
    next_idx = (1, 2, 0)

    s1 = triangles1.reshape(n_pairs * 3, 3)
    e1 = triangles1[:, next_idx, :].reshape(n_pairs * 3, 3)
    t2_rep = triangles2.unsqueeze(1).expand(n_pairs, 3, 3, 3).reshape(n_pairs * 3, 3, 3)
    hit_12 = _segment_triangle_intersection(s1, e1, t2_rep).reshape(n_pairs, 3).any(dim=1)

    s2 = triangles2.reshape(n_pairs * 3, 3)
    e2 = triangles2[:, next_idx, :].reshape(n_pairs * 3, 3)
    t1_rep = triangles1.unsqueeze(1).expand(n_pairs, 3, 3, 3).reshape(n_pairs * 3, 3, 3)
    hit_21 = _segment_triangle_intersection(s2, e2, t1_rep).reshape(n_pairs, 3).any(dim=1)
    return hit_12 | hit_21


def frustum_intersection_check(
    frustums: Tensor,
    *,
    check_inside: bool = True,
    chunk_size: int = 32,
) -> Tensor:
    """Return ``(V, V)`` boolean overlap matrix for ``(V, 8, 3)`` world-frame frustums."""
    num_views = frustums.shape[0]
    device = frustums.device
    tri_idx = torch.tensor(_FRUSTUM_TRIANGLE_INDS, device=device, dtype=torch.long)
    frustum_tris = frustums[:, tri_idx, :]  # (V, 12, 3, 3)
    num_tris = frustum_tris.shape[1]

    if check_inside:
        overlap = _frustums_in_frustum_check(frustums, chunk_size=max(1, chunk_size))
    else:
        overlap = torch.zeros((num_views, num_views), dtype=torch.bool, device=device)

    # AABB pre-filter skips clearly disjoint frustum pairs before triangle intersection.
    mins = frustums.amin(dim=1)  # (V, 3)
    maxs = frustums.amax(dim=1)  # (V, 3)
    aabb_overlap = (
        (mins.unsqueeze(1) <= maxs.unsqueeze(0)) & (maxs.unsqueeze(1) >= mins.unsqueeze(0))
    ).all(dim=-1)

    # Only test upper-triangular pairs not already confirmed inside and passing AABB overlap.
    cand_i, cand_j = torch.triu(aabb_overlap & ~overlap, diagonal=1).nonzero(as_tuple=True)
    if cand_i.numel() == 0:
        overlap.fill_diagonal_(True)
        return overlap

    # Chunk candidate view pairs so peak temporary tensors stay small even for 500+ views.
    pair_chunk = max(1, (chunk_size * chunk_size) // 4)
    for start in range(0, cand_i.numel(), pair_chunk):
        end = min(start + pair_chunk, cand_i.numel())
        pi = cand_i[start:end]
        pj = cand_j[start:end]
        ti = frustum_tris[pi]  # (P, 12, 3, 3)
        tj = frustum_tris[pj]  # (P, 12, 3, 3)
        p_cnt = pi.numel()
        ti_exp = ti.unsqueeze(2).expand(p_cnt, num_tris, num_tris, 3, 3).reshape(-1, 3, 3)
        tj_exp = tj.unsqueeze(1).expand(p_cnt, num_tris, num_tris, 3, 3).reshape(-1, 3, 3)
        hits = (
            _triangle_pair_intersection(ti_exp, tj_exp)
            .reshape(p_cnt, num_tris, num_tris)
            .any(dim=(1, 2))
        )
        if hits.any():
            hi = pi[hits]
            hj = pj[hits]
            overlap[hi, hj] = True
            overlap[hj, hi] = True

    overlap.fill_diagonal_(True)
    return overlap


@torch.no_grad()
def compute_multiview_depth_confidence(
    points: Tensor,
    depth: Tensor,
    intrinsics: Tensor,
    camera_to_world: Tensor,
    *,
    depth_assoc_abs_thresh: float = 0.02,
    depth_assoc_rel_thresh: float = 0.02,
    frustum_chunk_size: int = 32,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Compute MapAnything-style multi-view depth consistency confidence in ``[0, 1]``.

    Args:
        points: ``(V, H, W, 3)`` world-frame 3D points (OpenCV axes).
        depth: ``(V, H, W)`` camera-frame Z-depth per view.
        intrinsics: ``(V, 3, 3)`` pinhole camera intrinsics per view.
        camera_to_world: ``(V, 4, 4)`` camera-to-world SE(3) poses per view.
        depth_assoc_abs_thresh: Absolute depth tolerance for inlier matching (default ``0.02``).
        depth_assoc_rel_thresh: Relative depth tolerance for inlier matching (default ``0.02``).
        frustum_chunk_size: Chunk size for frustum intersection checks (default ``32``).
        valid_mask: Optional ``(V, H, W)`` boolean mask of valid source pixels.

    Returns:
        ``(V, H, W)`` FP32 multi-view consistency confidence in ``[0, 1]``.
    """
    device = points.device
    with torch.autocast(device_type=device.type, enabled=False):
        pts_w = points.float()
        dep = depth.float()
        intr = intrinsics.float()
        c2w = camera_to_world.float()

        num_views, height, width, _ = pts_w.shape
        if num_views < 2:
            return torch.ones((num_views, height, width), device=device, dtype=torch.float32)

        # Frustum near/far planes per view from valid positive depths.
        near_vals = torch.empty((num_views,), device=device, dtype=torch.float32)
        far_vals = torch.empty((num_views,), device=device, dtype=torch.float32)
        for v in range(num_views):
            v_valid = dep[v] > 0
            if valid_mask is not None:
                v_valid = v_valid & valid_mask[v].to(device=device, dtype=torch.bool)
            if v_valid.any():
                valid_d = dep[v][v_valid]
                near_vals[v] = valid_d.min().clamp(min=1e-3)
                far_vals[v] = valid_d.max().clamp(min=near_vals[v] + 1e-3)
            else:
                near_vals[v] = 0.1
                far_vals[v] = 100.0

        frustums_cam = create_frustum_from_intrinsics(intr, near_vals, far_vals)  # (V, 8, 3)
        frustums_world = torch.einsum("vij,vkj->vki", c2w[:, :3, :3], frustums_cam) + c2w[
            :, :3, 3
        ].unsqueeze(1)
        overlap = frustum_intersection_check(frustums_world, chunk_size=frustum_chunk_size)

        w2c = closed_form_pose_inverse(c2w)  # (V, 4, 4)
        denom_wh = torch.tensor(
            [max(width - 1, 1), max(height - 1, 1)], device=device, dtype=torch.float32
        )
        confidence = torch.ones((num_views, height, width), device=device, dtype=torch.float32)

        for src in range(num_views):
            ov_inds = overlap[src].nonzero(as_tuple=True)[0]
            ov_inds = ov_inds[ov_inds != src]
            if ov_inds.numel() == 0:
                continue

            valid_src = (dep[src] > 0) & torch.isfinite(pts_w[src]).all(dim=-1)
            if valid_mask is not None:
                valid_src = valid_src & valid_mask[src].to(device=device, dtype=torch.bool)

            inliers = torch.zeros((height, width), device=device, dtype=torch.float32)
            outliers = torch.zeros((height, width), device=device, dtype=torch.float32)
            src_pts = pts_w[src]  # (H, W, 3)

            for tgt_t in ov_inds.tolist():
                rot_t = w2c[tgt_t, :3, :3]
                trans_t = w2c[tgt_t, :3, 3]
                pts_tgt = torch.matmul(src_pts, rot_t.transpose(0, 1)) + trans_t
                proj = torch.matmul(pts_tgt, intr[tgt_t].transpose(0, 1))
                exp_z = proj[..., 2]
                xy = proj[..., :2] / exp_z.clamp(min=1e-6).unsqueeze(-1)

                in_img = (
                    (xy[..., 0] >= 0)
                    & (xy[..., 0] < width)
                    & (xy[..., 1] >= 0)
                    & (xy[..., 1] < height)
                    & (exp_z > 0.04)
                    & valid_src
                )
                grid = (2.0 * xy / denom_wh - 1.0).clamp(-1.0, 1.0).unsqueeze(0)
                tgt_depth = dep[tgt_t].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                sampled_z = F.grid_sample(
                    tgt_depth,
                    grid,
                    mode="nearest",
                    align_corners=True,
                    padding_mode="zeros",
                )[0, 0]

                thresh = depth_assoc_abs_thresh + depth_assoc_rel_thresh * exp_z
                reproj_err = (exp_z - sampled_z).abs()
                inliers += ((reproj_err < thresh) & in_img).float()
                outliers += ((reproj_err >= thresh) & in_img).float()

            confidence[src] = inliers / (inliers + outliers + 1e-10)

        return confidence


@torch.no_grad()
def consistency_mask_from_confidence(
    confidence: Tensor,
    *,
    valid_mask: Tensor | None = None,
    percentile: float = 10.0,
    threshold: float | None = None,
) -> Tensor:
    """Convert ``(V, H, W)`` confidence scores into a boolean mask (MapAnything percentile rule).

    Args:
        confidence: ``(V, H, W)`` confidence scores in ``[0, 1]``.
        valid_mask: Optional ``(V, H, W)`` boolean mask restricting quantile estimation.
        percentile: Bottom percentile to drop per view when ``threshold`` is ``None``
            (MapAnything default: ``10.0``).
        threshold: Optional explicit minimum confidence cutoff in ``[0, 1]`` (overrides
            ``percentile`` when provided).
    """
    if threshold is not None:
        if not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"consistency_threshold must be in [0, 1], got {threshold!r}.")
        return confidence >= float(threshold)

    if not (0.0 <= float(percentile) < 100.0):
        raise ValueError(f"consistency_percentile must be in [0, 100), got {percentile!r}.")
    if float(percentile) == 0.0:
        return torch.ones_like(confidence, dtype=torch.bool)

    q = float(percentile) / 100.0
    num_views = confidence.shape[0]
    out = torch.ones_like(confidence, dtype=torch.bool)
    for v in range(num_views):
        conf_v = confidence[v].float()
        if valid_mask is not None:
            vm = valid_mask[v].to(device=conf_v.device, dtype=torch.bool)
            vals = conf_v[vm]
        else:
            vals = conf_v.reshape(-1)
        if vals.numel() == 0:
            continue
        cutoff = torch.quantile(vals, q)
        # Preserve constant-confidence views (e.g. single view where conf == 1.0 everywhere).
        if float(cutoff.item()) >= float(vals.max().item()):
            out[v] = conf_v >= cutoff
        else:
            out[v] = conf_v > cutoff
    return out
