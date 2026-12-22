# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Geometry, edge filtering, point-cloud PLY export, and COLMAP bundle tests.

Summary of tests in this file:
- test_closed_form_pose_inverse_torch_and_numpy: SE(3) inversion works on both
  torch tensors and numpy arrays, satisfies ``T @ inv(T) == I`` and
  ``inv(T) @ T == I``, and rejects non-(4, 4) inputs.
- test_quaternion_and_rotation_matrix_roundtrip: XYZW quaternion <-> SO(3)
  matrix conversions roundtrip across identity, 90/180-degree axis rotations,
  and random batched rotations with canonical ``qw >= 0``.
- test_quaternion_inverse_and_multiply: Hamilton product matches SO(3) matrix
  multiplication and ``q * inv(q) == identity``.
- test_compose_relative_pose_and_transform_points: ``compose_relative_pose``
  matches ``inv(c2w_j) @ c2w_i`` and satisfies chain transitivity, and
  ``transform_points`` matches ``R @ p + t`` and roundtrips under inversion.
- test_recover_pinhole_intrinsics_from_ray_directions: recovers exact zero-skew
  pinhole intrinsics ``(fx, fy, cx, cy)`` from synthetic landscape and portrait
  ray grids for both 3D single-view and 4D batched inputs.
- test_non_edge_masks_flat_and_step_discontinuity: keeps all pixels on a smooth
  plane, flags sharp depth+normal discontinuities as False, handles non-finite
  points gracefully, and rejects invalid shapes.
- test_point_cloud_and_write_ply_roundtrip: extracts finite masked points and
  uint8 RGB colors, writes a valid binary little-endian PLY file, verifies
  exact binary readback, and rejects non-finite coordinates or bad color dtypes.
- test_write_colmap_zip_binary_bundle: writes a valid COLMAP ZIP archive with
  matching cameras/images/rigs/frames/points3D binaries and PNG images, with
  sub-1e-8 reprojection error.
- test_write_colmap_zip_pycolmap_readback: when ``pycolmap`` is installed,
  loads the exported binary reconstruction and validates poses and projections.
- test_write_colmap_zip_budgets_filters_and_validation: verifies fair quota
  redistribution, zero-point cap, black/white pixel filters, extreme coordinate
  skipping, and rejection of non-rigid poses or skewed intrinsics.
- test_geometry_prediction_end_to_end_export: runs ``MemorInference.reconstruct``
  into ``GeometryPrediction`` and exports valid binary PLY and COLMAP ZIP
  bundles using ``non_edge_masks``, ``point_cloud``, ``write_ply``, and
  ``write_colmap_zip``.
"""

from __future__ import annotations

import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image

from memor import (
    GeometryDecoder,
    GeometryPrediction,
    InferenceConfig,
    Memor,
    MemorInference,
    PosePrediction,
)
from memor.utils import (
    closed_form_pose_inverse,
    compose_relative_pose,
    non_edge_masks,
    point_cloud,
    pose_7d_to_matrix,
    quaternion_inverse,
    quaternion_multiply,
    quaternion_to_rotation_matrix,
    recover_pinhole_intrinsics_from_ray_directions,
    rotation_matrix_to_quaternion,
    transform_points,
    write_colmap_zip,
    write_ply,
)


def _random_se3(count: int, seed: int = 0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    trans = torch.randn(count, 3, generator=gen, dtype=dtype)
    quats = torch.randn(count, 4, generator=gen, dtype=dtype)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    return pose_7d_to_matrix(torch.cat([trans, quats], dim=-1))


def test_closed_form_pose_inverse_torch_and_numpy() -> None:
    se3 = _random_se3(5, seed=1)
    inv_torch = closed_form_pose_inverse(se3)
    eye = torch.eye(4).expand(5, 4, 4)
    torch.testing.assert_close(se3 @ inv_torch, eye, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(inv_torch @ se3, eye, atol=1e-5, rtol=1e-5)

    # Single unbatched 4x4 matrix
    inv_single = closed_form_pose_inverse(se3[0])
    torch.testing.assert_close(se3[0] @ inv_single, torch.eye(4), atol=1e-5, rtol=1e-5)

    # NumPy FP64 path (exact FP64 SO(3) rotation)
    se3_np = _random_se3(5, seed=1, dtype=torch.float64).numpy()
    inv_np = closed_form_pose_inverse(se3_np)
    assert isinstance(inv_np, np.ndarray)
    np.testing.assert_allclose(se3_np @ inv_np, np.broadcast_to(np.eye(4), (5, 4, 4)), atol=1e-12)
    np.testing.assert_allclose(inv_np @ se3_np, np.broadcast_to(np.eye(4), (5, 4, 4)), atol=1e-12)

    with pytest.raises(ValueError, match="4, 4"):
        closed_form_pose_inverse(torch.eye(3))


def test_quaternion_and_rotation_matrix_roundtrip() -> None:
    gen = torch.Generator().manual_seed(2)
    special = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],  # identity
            [1.0, 0.0, 0.0, 0.0],  # 180 deg about X
            [0.0, 1.0, 0.0, 0.0],  # 180 deg about Y
            [0.0, 0.0, 1.0, 0.0],  # 180 deg about Z
            [0.5, 0.5, 0.5, 0.5],  # 120 deg about (1, 1, 1)
            [0.0, 0.0, 0.70710678, 0.70710678],  # 90 deg about Z
        ],
        dtype=torch.float32,
    )
    random_q = torch.randn(32, 4, generator=gen)
    quats = torch.cat([special, random_q], dim=0)
    quats = quats / quats.norm(dim=-1, keepdim=True)

    mats = quaternion_to_rotation_matrix(quats)
    assert mats.shape == (quats.shape[0], 3, 3)
    eye = torch.eye(3).expand(quats.shape[0], 3, 3)
    torch.testing.assert_close(mats @ mats.transpose(-1, -2), eye, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.linalg.det(mats), torch.ones(quats.shape[0]), atol=1e-5, rtol=1e-5
    )

    recovered_q = rotation_matrix_to_quaternion(mats)
    assert (recovered_q[:, 3] >= -1e-6).all()
    torch.testing.assert_close(
        recovered_q.norm(dim=-1), torch.ones(quats.shape[0]), atol=1e-5, rtol=1e-5
    )
    recovered_mats = quaternion_to_rotation_matrix(recovered_q)
    torch.testing.assert_close(recovered_mats, mats, atol=1e-5, rtol=1e-5)

    # Check antipodal equivalence |dot(q, recovered_q)| == 1.
    dots = (quats * recovered_q).sum(dim=-1).abs()
    torch.testing.assert_close(dots, torch.ones_like(dots), atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="last dim 4"):
        quaternion_to_rotation_matrix(torch.zeros(2, 3))
    with pytest.raises(ValueError, match="3, 3"):
        rotation_matrix_to_quaternion(torch.zeros(2, 4, 4))


def test_quaternion_inverse_and_multiply() -> None:
    gen = torch.Generator().manual_seed(3)
    q1 = torch.randn(10, 4, generator=gen)
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    q2 = torch.randn(10, 4, generator=gen)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)

    ident = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(10, 4)
    torch.testing.assert_close(
        quaternion_multiply(q1, quaternion_inverse(q1)), ident, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        quaternion_multiply(quaternion_inverse(q1), q1), ident, atol=1e-5, rtol=1e-5
    )

    r1 = quaternion_to_rotation_matrix(q1)
    r2 = quaternion_to_rotation_matrix(q2)
    r12 = quaternion_to_rotation_matrix(quaternion_multiply(q1, q2))
    torch.testing.assert_close(r12, r1 @ r2, atol=1e-5, rtol=1e-5)


def test_compose_relative_pose_and_transform_points() -> None:
    c2w = _random_se3(3, seed=4)
    rel_0_to_1 = compose_relative_pose(c2w[0], c2w[1])
    rel_1_to_2 = compose_relative_pose(c2w[1], c2w[2])
    rel_0_to_2 = compose_relative_pose(c2w[0], c2w[2])
    torch.testing.assert_close(rel_1_to_2 @ rel_0_to_1, rel_0_to_2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        compose_relative_pose(c2w[0], c2w[0]), torch.eye(4), atol=1e-5, rtol=1e-5
    )

    gen = torch.Generator().manual_seed(5)
    local_pts = torch.randn(3, 8, 10, 3, generator=gen)
    world_pts = transform_points(local_pts, c2w)
    manual = (
        torch.matmul(local_pts.reshape(3, -1, 3), c2w[:, :3, :3].transpose(-1, -2)).reshape(
            3, 8, 10, 3
        )
        + c2w[:, None, None, :3, 3]
    )
    torch.testing.assert_close(world_pts, manual, atol=1e-5, rtol=1e-5)

    w2c = closed_form_pose_inverse(c2w)
    roundtrip = transform_points(world_pts, w2c)
    torch.testing.assert_close(roundtrip, local_pts, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("hw", [(64, 96), (96, 64), (120, 80)])
def test_recover_pinhole_intrinsics_from_ray_directions(hw: tuple[int, int]) -> None:
    height, width = hw
    k_true = torch.tensor(
        [
            [[92.5, 0.0, width * 0.48], [0.0, 105.0, height * 0.52], [0.0, 0.0, 1.0]],
            [[68.0, 0.0, width * 0.51], [0.0, 72.5, height * 0.47], [0.0, 0.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    u = torch.arange(width, dtype=torch.float32)
    v = torch.arange(height, dtype=torch.float32)
    x_grid, y_grid = torch.meshgrid(u, v, indexing="xy")  # (H, W)

    rays_list = []
    for view in range(2):
        fx, fy = k_true[view, 0, 0], k_true[view, 1, 1]
        cx, cy = k_true[view, 0, 2], k_true[view, 1, 2]
        raw = torch.stack([(x_grid - cx) / fx, (y_grid - cy) / fy, torch.ones_like(x_grid)], dim=-1)
        rays_list.append(raw / raw.norm(dim=-1, keepdim=True))
    rays = torch.stack(rays_list, dim=0)

    recovered = recover_pinhole_intrinsics_from_ray_directions(rays)
    assert recovered.shape == (2, 3, 3) and recovered.dtype == torch.float32
    torch.testing.assert_close(recovered, k_true, atol=1e-3, rtol=1e-4)

    # Single-view 3D input returns unbatched (3, 3).
    recovered_single = recover_pinhole_intrinsics_from_ray_directions(rays[0])
    assert recovered_single.shape == (3, 3)
    torch.testing.assert_close(recovered_single, k_true[0], atol=1e-3, rtol=1e-4)

    with pytest.raises(ValueError, match="ray_directions"):
        recover_pinhole_intrinsics_from_ray_directions(torch.zeros(2, 3))


def test_non_edge_masks_flat_and_step_discontinuity() -> None:
    height, width = 16, 16
    y, x = np.indices((height, width), dtype=np.float32)
    # Smooth frontal plane at z = 5.0: zero edges.
    flat = np.stack([(x - 8.0) * 0.1, (y - 8.0) * 0.1, np.full_like(x, 5.0)], axis=-1)[None]
    poses = np.eye(4, dtype=np.float32)[None]
    assert non_edge_masks(flat, poses).all()

    # Step discontinuity in depth + slanted half-plane: creates both normal and depth edge.
    stepped = flat.copy()
    stepped[0, :, width // 2 :, 2] = 10.0
    stepped[0, :, width // 2 :, 0] += 0.05 * stepped[0, :, width // 2 :, 1]
    keep = non_edge_masks(stepped, poses, normal_tol=5.0, depth_rtol=0.03)
    assert keep.shape == (1, height, width) and keep.dtype == np.bool_
    assert not keep[0, 4:-4, width // 2].any()
    assert keep[0, 4:-4, 2].all() and keep[0, 4:-4, -3].all()

    # All-nonfinite view does not raise and keeps True.
    nan_pts = np.full_like(flat, np.nan)
    assert non_edge_masks(nan_pts, poses).all()

    with pytest.raises(ValueError, match="points"):
        non_edge_masks(np.zeros((2, 3)), poses)
    with pytest.raises(ValueError, match="camera_to_world"):
        non_edge_masks(flat, np.zeros((2, 4, 4)))


def test_point_cloud_and_write_ply_roundtrip(tmp_path: Path) -> None:
    points = np.array(
        [[[[1.0, 2.0, 3.0], [np.nan, 0.0, 1.0]], [[-1.5, 0.5, 4.0], [2.0, -2.0, 5.0]]]],
        dtype=np.float32,
    )
    images = np.zeros((1, 3, 2, 2), dtype=np.float32)
    images[0, :, 0, 0] = [1.0, 0.0, 0.5]
    images[0, :, 1, 0] = [0.0, 1.0, 0.0]
    images[0, :, 1, 1] = [0.25, 0.5, 1.0]
    mask = np.array([[[True, True], [True, False]]], dtype=bool)

    xyz, rgb = point_cloud(points, images, mask=mask)
    assert xyz.shape == (2, 3) and xyz.dtype == np.float32
    assert rgb.shape == (2, 3) and rgb.dtype == np.uint8
    np.testing.assert_allclose(xyz, [[1.0, 2.0, 3.0], [-1.5, 0.5, 4.0]])
    np.testing.assert_array_equal(rgb, [[255, 0, 128], [0, 255, 0]])

    # Empty valid mask returns (0, 3) arrays.
    empty_xyz, empty_rgb = point_cloud(points, images, mask=np.zeros((1, 2, 2), dtype=bool))
    assert empty_xyz.shape == (0, 3) and empty_rgb.shape == (0, 3)

    ply_path = tmp_path / "nested" / "cloud.ply"
    write_ply(ply_path, xyz, rgb)
    raw = ply_path.read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:header_end].decode("ascii")
    assert "format binary_little_endian 1.0" in header
    assert "element vertex 2" in header
    vertex_dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    parsed = np.frombuffer(raw[header_end:], dtype=vertex_dtype)
    assert len(parsed) == 2
    np.testing.assert_allclose(np.column_stack([parsed["x"], parsed["y"], parsed["z"]]), xyz)
    np.testing.assert_array_equal(np.column_stack([parsed["r"], parsed["g"], parsed["b"]]), rgb)

    with pytest.raises(ValueError, match="finite"):
        write_ply(tmp_path / "bad.ply", np.array([[np.nan, 0.0, 1.0]], dtype=np.float32), rgb[:1])
    with pytest.raises(ValueError, match="uint8"):
        write_ply(tmp_path / "bad2.ply", xyz, rgb.astype(np.float32))


@pytest.fixture
def colmap_bundle_data() -> dict:
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    poses[1, :3, 3] = [1, 2, 3]
    k = np.repeat(np.array([[[4.0, 0.0, 1.0], [0.0, 5.0, 0.5], [0.0, 0.0, 1.0]]]), 2, axis=0)
    y, x = np.indices((2, 3))
    camera = np.stack(
        [(x - 1.0) / 2.0, (y - 0.5) / 2.5, np.full_like(x, 2.0, dtype=float)], axis=-1
    )
    points = camera @ poses[:, None, :3, :3].transpose(0, 1, 3, 2) + poses[:, None, None, :3, 3]
    points[0, 0, 0] = np.nan
    images = np.full((2, 3, 2, 3), 0.5)
    images[0, :, 1, 1] = 0.0
    keep = np.ones((2, 2, 3), dtype=bool)
    keep[1, 0, :] = False
    return {
        "camera_to_world": poses,
        "intrinsics": k,
        "points": points,
        "images": images,
        "keep_mask": keep,
        "filter_black": True,
        "max_points": 6,
    }


def test_write_colmap_zip_binary_bundle(tmp_path: Path, colmap_bundle_data: dict) -> None:
    output = tmp_path / "scene.zip"
    write_colmap_zip(output, **colmap_bundle_data)
    with ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            "sparse/0/rigs.bin",
            "sparse/0/frames.bin",
            "sparse/0/cameras.bin",
            "sparse/0/images.bin",
            "sparse/0/points3D.bin",
            "images/frame_000001.png",
            "images/frame_000002.png",
        }
        with archive.open("images/frame_000001.png") as img_handle:
            assert Image.open(img_handle).size == (3, 2)

        cameras = archive.read("sparse/0/cameras.bin")
        assert struct.unpack_from("<Q", cameras) == (2,)
        assert struct.unpack_from("<iiQQ4d", cameras, 8) == (1, 1, 3, 2, 4.0, 5.0, 1.5, 1.0)

        rigs = archive.read("sparse/0/rigs.bin")
        assert struct.unpack_from("<Q", rigs) == (2,)
        assert list(struct.iter_unpack("<IIiI", rigs[8:])) == [(1, 1, 0, 1), (2, 1, 0, 2)]

        frames = archive.read("sparse/0/frames.bin")
        assert struct.unpack_from("<Q", frames) == (2,)

        pts = archive.read("sparse/0/points3D.bin")
        assert struct.unpack_from("<Q", pts) == (6,)
        for idx, rec in enumerate(struct.iter_unpack("<Q3d3BdQii", pts[8:])):
            point_id, _, _, _, r, g, b, error, track, image_id, pixel = rec
            assert point_id == idx + 1 and (r, g, b) == (128, 128, 128)
            assert error < 1e-8 and track == 1
            assert (image_id, pixel) == (1 + idx // 3, idx % 3)


def test_write_colmap_zip_pycolmap_readback(tmp_path: Path, colmap_bundle_data: dict) -> None:
    pycolmap = pytest.importorskip("pycolmap")
    output = tmp_path / "scene.zip"
    write_colmap_zip(output, **colmap_bundle_data)
    with ZipFile(output) as archive:
        archive.extractall(tmp_path)
    recon = pycolmap.Reconstruction(tmp_path / "sparse" / "0")
    assert recon.num_reg_images() == 2 and recon.num_points3D() == 6
    for image_id, image in recon.images.items():
        expected = colmap_bundle_data["camera_to_world"][image_id - 1]
        np.testing.assert_allclose(image.projection_center(), expected[:3, 3], atol=1e-6)


@pytest.mark.parametrize(("cap", "expected"), [(0, 0), (6, 4), (2, 2)])
def test_write_colmap_zip_budgets_filters_and_validation(
    tmp_path: Path,
    colmap_bundle_data: dict,
    cap: int,
    expected: int,
) -> None:
    data = {**colmap_bundle_data, "keep_mask": colmap_bundle_data["keep_mask"].copy()}
    data["keep_mask"][1] = False
    output = tmp_path / f"scene_{cap}.zip"
    write_colmap_zip(output, **{**data, "max_points": cap})
    with ZipFile(output) as archive:
        assert struct.unpack_from("<Q", archive.read("sparse/0/points3D.bin")) == (expected,)

    # White filtering excludes bright pixels.
    white_data = {**colmap_bundle_data, "images": np.ones((2, 3, 2, 3)), "filter_white": True}
    white_out = tmp_path / "white.zip"
    write_colmap_zip(white_out, **white_data)
    with ZipFile(white_out) as archive:
        assert struct.unpack_from("<Q", archive.read("sparse/0/points3D.bin")) == (0,)

    # Extreme overflowing coordinate is skipped rather than failing.
    extreme = {**colmap_bundle_data, "points": colmap_bundle_data["points"].astype(np.float64)}
    extreme["points"][0, 0, 0] = [1e200, 1e200, 1e-200]
    extreme["max_points"] = 100
    ext_out = tmp_path / "extreme.zip"
    write_colmap_zip(ext_out, **extreme)
    with ZipFile(ext_out) as archive:
        assert struct.unpack_from("<Q", archive.read("sparse/0/points3D.bin")) == (7,)

    # Non-rigid pose & skewed intrinsics rejected cleanly.
    bad_pose = {
        **colmap_bundle_data,
        "camera_to_world": colmap_bundle_data["camera_to_world"].copy(),
    }
    bad_pose["camera_to_world"][0, 0, 0] = 2.0
    with pytest.raises(ValueError, match="rigid SE"):
        write_colmap_zip(tmp_path / "bad_pose.zip", **bad_pose)

    bad_k = {**colmap_bundle_data, "intrinsics": colmap_bundle_data["intrinsics"].copy()}
    bad_k["intrinsics"][0, 0, 1] = 1.0
    with pytest.raises(ValueError, match="zero-skew pinhole"):
        write_colmap_zip(tmp_path / "bad_k.zip", **bad_k)


def test_geometry_prediction_end_to_end_export(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
) -> None:
    gen = torch.Generator().manual_seed(111)
    images = torch.rand(2, 3, 32, 48, generator=gen)
    runner = MemorInference(
        tiny_model,
        geometry_decoder=tiny_geometry,
        device="cpu",
        inference_config=InferenceConfig(backend="exact_eager", routing="dense"),
    )
    with runner.build_memory(images) as memory:
        poses = runner.geometry_decoder.decode_poses(memory)
        geom = runner.geometry_decoder.decode(memory)

    assert isinstance(poses, PosePrediction)
    assert isinstance(geom, GeometryPrediction)
    np_geom = geom.to_numpy()
    imgs_np = images.numpy()
    keep = (np_geom["mask"] > 0.0) & non_edge_masks(
        np_geom["points"], np_geom["camera_to_world"], normal_tol=85.0, depth_rtol=0.5
    )

    xyz, rgb = point_cloud(np_geom["points"], imgs_np, mask=keep)
    assert xyz.ndim == 2 and xyz.shape[1] == 3 and rgb.shape == xyz.shape
    ply_path = tmp_path / "memor_scene.ply"
    write_ply(ply_path, xyz, rgb)
    assert ply_path.is_file() and ply_path.stat().st_size > 0

    # Combine predicted SE(3) poses with a pinhole frustum GeometryPrediction to verify COLMAP ZIP.
    height, width = 32, 48
    u = torch.arange(width, dtype=torch.float32)
    v = torch.arange(height, dtype=torch.float32)
    x_grid, y_grid = torch.meshgrid(u, v, indexing="xy")
    depth = torch.full((2, height, width), 3.0)
    local_frustum = torch.stack(
        [
            ((x_grid - (width - 1) / 2.0) / 40.0).expand(2, -1, -1) * depth,
            ((y_grid - (height - 1) / 2.0) / 40.0).expand(2, -1, -1) * depth,
            depth,
        ],
        dim=-1,
    )
    pinhole_geom = GeometryPrediction(
        camera_to_world=poses.camera_to_world,
        local_points=local_frustum,
        points=transform_points(local_frustum, poses.camera_to_world),
        mask=torch.ones((2, height, width), dtype=torch.float32),
        scale=poses.scale,
        metric=poses.metric,
        relative_to_first_view=poses.relative_to_first_view,
    )
    pinhole_np = pinhole_geom.to_numpy()
    zip_path = tmp_path / "memor_colmap.zip"
    write_colmap_zip(
        zip_path,
        camera_to_world=pinhole_np["camera_to_world"],
        intrinsics=pinhole_np["intrinsics"],
        points=pinhole_np["points"],
        images=imgs_np,
        keep_mask=pinhole_np["mask"] > 0.5,
        max_points=128,
    )
    with ZipFile(zip_path) as archive:
        assert "sparse/0/cameras.bin" in archive.namelist()
        assert "sparse/0/points3D.bin" in archive.namelist()
        assert struct.unpack_from("<Q", archive.read("sparse/0/cameras.bin")) == (2,)
