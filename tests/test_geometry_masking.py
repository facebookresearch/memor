# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for GeometryDecoder validity masking (edges, skyseg.onnx, and MapAnything consistency)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from memor import GeometryDecoder, Memor, MemorConfig
from memor.utils.consistency import (
    compute_multiview_depth_confidence,
    consistency_mask_from_confidence,
)
from memor.utils.sky import SkySegmenter, non_sky_mask_from_response, run_skyseg
from tests.conftest import make_tiny_config, make_tiny_model_and_geometry


class _FakeOnnxMeta:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSkySession:
    """Deterministic fake ONNX session marking the top half of the 320x320 input as sky."""

    def __init__(self) -> None:
        self.calls = 0

    def get_inputs(self) -> list[_FakeOnnxMeta]:
        return [_FakeOnnxMeta("input")]

    def get_outputs(self) -> list[_FakeOnnxMeta]:
        return [_FakeOnnxMeta("output")]

    def run(self, _output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        x = feed["input"]
        assert x.shape == (1, 3, 320, 320) and x.dtype == np.float32
        resp = np.zeros((1, 1, 320, 320), dtype=np.float32)
        # Top half has high response (sky -> >= 32 after min-max scaling); bottom half is scene.
        resp[:, :, :160, :] = 10.0
        return [resp]


def _make_calibrated_plane_scene(
    *,
    height: int = 32,
    width: int = 48,
    plane_z: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two cameras observing a fronto-parallel plane at world z = plane_z."""
    fx = fy = 40.0
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    k_mat = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
    intrinsics = k_mat.unsqueeze(0).repeat(2, 1, 1)

    c2w0 = torch.eye(4, dtype=torch.float32)
    c2w1 = torch.eye(4, dtype=torch.float32)
    c2w1[0, 3] = 0.25  # camera 1 shifted +0.25 m along +X
    c2w = torch.stack([c2w0, c2w1], dim=0)

    ys = torch.arange(height, dtype=torch.float32)
    xs = torch.arange(width, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    depth = torch.full((2, height, width), plane_z, dtype=torch.float32)

    pts_world_list = []
    for v in range(2):
        x_cam = (xx - cx) / fx * depth[v]
        y_cam = (yy - cy) / fy * depth[v]
        z_cam = depth[v]
        p_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)
        p_w = p_cam @ c2w[v, :3, :3].T + c2w[v, :3, 3]
        pts_world_list.append(p_w)
    points = torch.stack(pts_world_list, dim=0)
    return points, depth, intrinsics, c2w


def test_geometry_mask_ignores_untrained_fourth_channel_for_linear_and_dpt() -> None:
    """GeometryPrediction.mask is a computed bool validity mask independent of channel 4."""
    images = torch.rand(2, 3, 32, 48, generator=torch.Generator().manual_seed(11))

    for head_type in ("linear", "mogev2_conv"):
        cfg: MemorConfig = make_tiny_config(pointmap_head_type=head_type)
        model, geom_a = make_tiny_model_and_geometry(seed=13, config=cfg)
        geom_b = copy.deepcopy(geom_a)

        # Perturb ONLY the untrained 4th mask channel weights wildly.
        with torch.no_grad():
            if head_type == "linear":
                p2 = cfg.patch_size**2
                geom_b.pointmap_decoder.head.weight[3 * p2 :].fill_(99.0)
                geom_b.pointmap_decoder.head.bias[3 * p2 :].fill_(-99.0)
            else:
                for p in geom_b.pointmap_decoder.head.sub_heads["mask"].parameters():
                    p.fill_(99.0)

        with model.build_memory(images, backend="exact_eager") as mem:
            out_a = geom_a.decode(mem)
            out_b = geom_b.decode(mem)

        assert out_a.mask.dtype == torch.bool and out_a.mask.shape == (2, 32, 48)
        assert out_a.confidence is None
        assert torch.equal(out_a.points, out_b.points)
        assert torch.equal(out_a.mask, out_b.mask)
        expected_valid = (
            torch.isfinite(out_a.points).all(dim=-1)
            & torch.isfinite(out_a.local_points).all(dim=-1)
            & (out_a.depth > 0.0)
        )
        assert torch.equal(out_a.mask, expected_valid)


def test_multiview_depth_consistency_confidence_and_masking() -> None:
    """MapAnything multi-view confidence scores consistent pixels ~1 and depth outliers ~0."""
    points, depth, intrinsics, c2w = _make_calibrated_plane_scene()

    # Pure consistent scene: overlapping region has confidence == 1.0.
    conf_clean = compute_multiview_depth_confidence(points, depth, intrinsics, c2w)
    assert conf_clean.shape == (2, 32, 48) and conf_clean.dtype == torch.float32
    assert float(conf_clean[:, 8:24, 14:34].min().item()) >= 0.99

    # Inject a 1.0 m depth outlier patch in view 0's center (reprojects cleanly into view 1).
    depth_bad = depth.clone()
    points_bad = points.clone()
    depth_bad[0, 12:20, 20:28] = 2.0
    points_bad[0, 12:20, 20:28, 2] = 2.0
    conf_bad = compute_multiview_depth_confidence(
        points_bad,
        depth_bad,
        intrinsics,
        c2w,
        depth_assoc_abs_thresh=0.02,
        depth_assoc_rel_thresh=0.02,
    )
    assert float(conf_bad[0, 12:20, 20:28].max().item()) < 0.01
    assert float(conf_bad[0, 4:10, 20:28].min().item()) > 0.99

    # Both explicit threshold and percentile rule drop the inconsistent patch cleanly.
    mask_thresh = consistency_mask_from_confidence(conf_bad, threshold=0.5)
    assert not mask_thresh[0, 12:20, 20:28].any()
    assert mask_thresh[0, 4:10, 20:28].all()

    mask_pct = consistency_mask_from_confidence(conf_bad, percentile=10.0)
    assert not mask_pct[0, 12:20, 20:28].any()
    assert mask_pct[0, 4:10, 20:28].all()

    # Single view returns all-ones confidence and keeps all pixels under percentile rule.
    conf_1v = compute_multiview_depth_confidence(points[:1], depth[:1], intrinsics[:1], c2w[:1])
    assert torch.equal(conf_1v, torch.ones((1, 32, 48), dtype=torch.float32))
    mask_1v = consistency_mask_from_confidence(conf_1v, percentile=10.0)
    assert mask_1v.all()


def test_skyseg_response_and_geometry_decoder_mask_options(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GeometryDecoder.decode supports filter_sky (cached across extend), consistency, and edges."""
    fake_sess = _FakeSkySession()

    # Direct skyseg pre/post-processing verification (VGGT / LoopMap convention: < 32 is non-sky).
    rgb_u8 = np.full((32, 48, 3), 128, dtype=np.uint8)
    resp = run_skyseg(fake_sess, rgb_u8)
    assert resp.shape == (320, 320) and resp.dtype == np.uint8
    non_sky = non_sky_mask_from_response(resp, (32, 48))
    assert non_sky.shape == (32, 48) and non_sky.dtype == np.bool_
    assert not non_sky[:15, :].any()
    assert non_sky[17:, :].all()

    # Wire fake SkySegmenter into GeometryDecoder so tests run offline without onnxruntime/HF.
    fake_seg = object.__new__(SkySegmenter)
    fake_seg.model_path = Path("/fake/skyseg.onnx")
    fake_seg.session = fake_sess
    monkeypatch.setattr(tiny_geometry, "_get_sky_segmenter", lambda _path: fake_seg)

    gen = torch.Generator().manual_seed(42)
    images = torch.rand(3, 3, 32, 48, generator=gen)

    # Shift linear pointmap bias positive in Z so tiny untrained model has positive depth.
    geom = copy.deepcopy(tiny_geometry)
    p2 = geom.pointmap_decoder.patch_size**2
    with torch.no_grad():
        geom.pointmap_decoder.head.bias[2 * p2 : 3 * p2].fill_(5.0)
    monkeypatch.setattr(geom, "_get_sky_segmenter", lambda _path: fake_seg)

    fake_sess.calls = 0
    with tiny_model.build_memory(images[:2], backend="exact_eager") as mem:
        out_base = geom.decode(mem)
        assert out_base.mask.dtype == torch.bool
        assert out_base.confidence is None

        # filter_sky=True uses SceneMemory's archived CPU uint8 RGB images & caches per view.
        out_sky = geom.decode(mem, filter_sky=True)
        assert fake_sess.calls == 2
        assert not out_sky.mask[:, :15, :].any()
        assert out_sky.mask[:, 17:, :].any()

        # Re-decoding reuses cached per-view sky masks (0 extra ONNX calls).
        _ = geom.decode(mem, filter_sky=True)
        assert fake_sess.calls == 2

        # Streaming extend(1 view) computes sky mask ONLY for the new view (1 extra ONNX call).
        mem.extend(images[2:3])
        out_all = geom.decode(
            mem,
            filter_sky=True,
            filter_consistency=True,
            consistency_percentile=10.0,
            filter_edges=True,
        )
        assert fake_sess.calls == 3
        assert out_all.mask.shape == (3, 32, 48) and out_all.mask.dtype == torch.bool
        assert out_all.confidence is not None
        assert out_all.confidence.shape == (3, 32, 48) and out_all.confidence.dtype == torch.float32
        assert float(out_all.confidence.min().item()) >= 0.0
        assert float(out_all.confidence.max().item()) <= 1.0
        # Sky rows stay strictly False after combining all 3 filters.
        assert not out_all.mask[:, :15, :].any()
        # Exporting to numpy preserves bool mask and float32 confidence cleanly.
        np_out: dict[str, Any] = out_all.to_numpy()
        assert np_out["mask"].dtype == np.bool_
        assert np_out["confidence"].dtype == np.float32
        # Coordinate conversion preserves mask and confidence.
        mem_coord = out_all.to_memor_coordinate()
        assert torch.equal(mem_coord.mask, out_all.mask)
        assert mem_coord.confidence is not None and torch.equal(
            mem_coord.confidence, out_all.confidence
        )
