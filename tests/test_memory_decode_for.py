# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exhaustive tests for minimal SceneMemory and decoupled GeometryDecoder.

Summary of tests in this file:
- test_scale_read_through_cache_and_extend_invalidation: verifies
  ``geometry.scale(memory) is geometry.decode_scale(memory).scale``, proves via a
  spy that ``scale_decoder`` runs once across repeated ``scale``, ``decode_scale``,
  ``decode_poses``, and ``decode`` calls, and re-runs once after ``extend()``
  invalidates the epoch cache (both ``exact_eager`` and ``exact_optimized``).
- test_decode_poses_anchor_subsets_gauge_and_options: verifies default
  ``relative_to_first_view=True`` anchors view 0 to identity, subset
  ``view_indices=[2, 3]`` (both cold and warm view-0 anchor cache) matches full
  decode in frame 0's coordinate frame, ``extend()`` invalidates the cached
  view-0 anchor pose, ``relative_to_first_view=False`` exposes native model
  gauge, ``metric=False`` skips ``scale_decoder``, ``chunk_views=1`` matches
  unchunked, and ``query_images`` is rejected with ``TypeError``.
- test_pose_prediction_relative_and_npz_roundtrip: verifies
  ``PosePrediction.relative(pairs)`` computes exact ``inv(c2w_dst) @ c2w_src``,
  identity on ``(i, i)``, gauge invariance, invalid-pair guards, and clean
  ``np.savez`` / ``np.load(..., allow_pickle=False)`` roundtrips on
  ``ScalePrediction``, ``PosePrediction``, and ``RelativePose``.
- test_decode_geometry_anchor_gauge_properties_and_npz_roundtrip: verifies
  default ``relative_to_first_view=True`` (view 0 identity,
  ``points[0] == local_points[0]``, cold/warm subset ``view_indices=[2, 3]``
  matches full decode on both ``camera_to_world`` and world ``points``),
  ``relative_to_first_view=False`` (raw model-gauge world points, invariant
  ``local_points``), derived properties (``depth``, ``depth_along_ray``,
  ``ray_directions``, ``intrinsics``, ``translation``, ``quaternion``),
  ``metric=False`` skipping ``scale_decoder``, ``query_images`` rejection, and
  ``np.savez`` / ``allow_pickle=False`` roundtrip for ``metric=True`` and
  ``metric=False``.
- test_scene_memory_minimal_protocol_and_generic_cache: verifies ``SceneMemory``
  exposes no ``decode_for*`` methods, preserves raw un-clobbered AAT tokens across
  ``extend()``, increments ``version`` on ``extend()``, manages epoch vs persistent
  generic caches cleanly, and supports ``geometry.free_cache(memory)``.
- test_model_reconstruct_matches_build_and_decode: verifies ``model.reconstruct``
  matches ``with model.build_memory(...) as m: geometry.decode(m, ...)`` across
  both backends and gauge/metric options.
- test_projected_kv_cache_resize_eviction_priority_holes_and_guards: verifies
  ``ProjectedKVCache.resize(...)`` slot compaction across holes, priority-based
  eviction when shrinking below resident count, expansion, freeing to zero,
  repopulation, pending-resolve RuntimeError, and invalid-budget ValueError.
- test_scene_memory_resize_and_free_aat_cache_cpu: verifies
  ``SceneMemory.resize_aat_cache`` and ``free_aat_cache`` across
  ``exact_optimized``, ``accelerated``, and ``exact_eager``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from memor import (
    AcceleratedConfig,
    GeometryDecoder,
    GeometryPrediction,
    InferenceConfig,
    Memor,
    MemoryDecoder,
    PosePrediction,
    RelativePose,
    ScalePrediction,
)
from memor.engine import EmbeddingBank, KVProjector, ProjectedKVCache
from memor.utils.geometry import (
    closed_form_pose_inverse,
    rotation_matrix_to_quaternion,
    transform_points,
)
from tests.conftest import make_tiny_config, make_tiny_model_and_geometry


def _synthetic_views(
    num_views: int, hw: tuple[int, int] = (32, 48), seed: int = 70
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(num_views, 3, hw[0], hw[1], generator=gen)


def _assert_npz_roundtrip(data: dict, path: Path) -> None:
    """Save ``data`` via ``np.savez`` and reload with ``allow_pickle=False``."""
    for key, value in data.items():
        assert not isinstance(value, torch.Tensor), f"Tensor leaked into to_numpy(): {key}"
        assert value is not None, f"None leaked into to_numpy(): {key}"
        if isinstance(value, np.ndarray):
            assert np.isfinite(value).all(), f"Non-finite values in {key}"
    np.savez(path, **data)
    with np.load(path, allow_pickle=False) as loaded:
        assert set(loaded.files) == set(data.keys())
        for key, expected in data.items():
            np.testing.assert_array_equal(loaded[key], np.asarray(expected))


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_scale_read_through_cache_and_extend_invalidation(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    images = _synthetic_views(4, seed=71)

    calls = 0
    original_forward = tiny_geometry.scale_decoder.forward

    def counted_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(tiny_geometry.scale_decoder, "forward", counted_forward)

    with tiny_model.build_memory(
        images[:2],
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
    ) as memory:
        assert calls == 0
        direct_scale = tiny_geometry.scale(memory)
        scale_pred = tiny_geometry.decode_scale(memory)
        assert isinstance(scale_pred, ScalePrediction)
        assert direct_scale is scale_pred.scale
        assert direct_scale.shape == () and direct_scale.dtype == torch.float32
        assert float(direct_scale.item()) > 0.0
        assert calls == 1

        # Repeated scale, decode_scale, decode_poses, decode reuse cache.
        assert tiny_geometry.scale(memory) is direct_scale
        assert tiny_geometry.decode_scale(memory).scale is direct_scale
        poses = tiny_geometry.decode_poses(memory)
        geom = tiny_geometry.decode(memory)
        assert poses.scale is direct_scale
        assert geom.scale is direct_scale
        assert calls == 1

        # extend() invalidates the cached scale; next read runs scale_decoder once more.
        memory.extend(images[2:4])
        assert calls == 1  # lazy: not decoded until requested
        updated_scale = tiny_geometry.scale(memory)
        assert calls == 2
        assert updated_scale is not direct_scale
        assert updated_scale is tiny_geometry.decode_scale(memory).scale
        assert float(updated_scale.item()) > 0.0
        assert tiny_geometry.decode_poses(memory).scale is updated_scale
        assert tiny_geometry.decode(memory).scale is updated_scale
        assert calls == 2


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_decode_poses_anchor_subsets_gauge_and_options(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    images = _synthetic_views(4, hw=(32, 48), seed=72)

    with tiny_model.build_memory(
        images,
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
    ) as memory:
        poses = tiny_geometry.decode_poses(memory)
        assert isinstance(poses, PosePrediction)
        assert poses.metric is True and poses.scale is not None
        assert poses.relative_to_first_view is True
        assert poses.camera_to_world.shape == (4, 4, 4)
        assert poses.translation.shape == (4, 3)
        assert poses.quaternion.shape == (4, 4)

        eye3 = torch.eye(3).expand(4, 3, 3)
        rots = poses.camera_to_world[:, :3, :3]
        torch.testing.assert_close(rots @ rots.transpose(-1, -2), eye3, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(torch.linalg.det(rots), torch.ones(4), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            poses.camera_to_world[:, 3], torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 4)
        )
        torch.testing.assert_close(
            poses.quaternion.norm(dim=-1), torch.ones(4), atol=1e-6, rtol=1e-6
        )

        # Default relative_to_first_view=True anchors frame 0 to exact identity.
        torch.testing.assert_close(poses.camera_to_world[0], torch.eye(4), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(poses.translation[0], torch.zeros(3), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            poses.quaternion[0], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-5, rtol=1e-5
        )

        # Warm-cache subset view_indices=[2, 3] and tensor [2, 3] match full decode in frame 0.
        sub_warm = tiny_geometry.decode_poses(memory, [2, 3])
        sub_tensor = tiny_geometry.decode_poses(memory, torch.tensor([2, 3]))
        torch.testing.assert_close(
            sub_warm.camera_to_world, poses.camera_to_world[[2, 3]], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            sub_warm.translation, poses.translation[[2, 3]], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            sub_warm.quaternion, poses.quaternion[[2, 3]], atol=1e-5, rtol=1e-5
        )
        assert torch.equal(sub_warm.camera_to_world, sub_tensor.camera_to_world)

        # chunk_views=1 matches unchunked.
        chunked = tiny_geometry.decode_poses(memory, chunk_views=1)
        torch.testing.assert_close(
            chunked.camera_to_world, poses.camera_to_world, atol=1e-5, rtol=1e-5
        )

        # Opt-in relative_to_first_view=False exposes native model gauge (non-identity view 0).
        native = tiny_geometry.decode_poses(memory, relative_to_first_view=False)
        assert native.relative_to_first_view is False
        assert not torch.allclose(native.camera_to_world[0], torch.eye(4), atol=1e-2)
        expected_anchored = (
            closed_form_pose_inverse(native.camera_to_world[:1]) @ native.camera_to_world
        )
        torch.testing.assert_close(poses.camera_to_world, expected_anchored, atol=1e-5, rtol=1e-5)

        # Unscaled vs metric scaling relationship.
        unscaled = tiny_geometry.decode_poses(memory, metric=False)
        assert unscaled.metric is False and unscaled.scale is None
        torch.testing.assert_close(
            unscaled.translation * poses.scale, poses.translation, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(unscaled.quaternion, poses.quaternion, atol=1e-6, rtol=1e-6)

        # query_images is NOT accepted on decode_poses.
        with pytest.raises(TypeError, match="query_images"):
            tiny_geometry.decode_poses(memory, query_images=images[:1])  # type: ignore[call-arg]

        # Argument guards.
        with pytest.raises(ValueError, match="at least one"):
            tiny_geometry.decode_poses(memory, [])
        with pytest.raises(IndexError, match="out of range"):
            tiny_geometry.decode_poses(memory, [4])
        with pytest.raises(IndexError, match="out of range"):
            tiny_geometry.decode_poses(memory, [-1])
        with pytest.raises(ValueError, match="chunk_views"):
            tiny_geometry.decode_poses(memory, chunk_views=0)

    # Fresh memory: verify cold-cache subset [2, 3], metric=False skipping scale_decoder,
    # and extend() invalidating the cached view-0 anchor pose!
    scale_calls = 0
    pose_calls = 0
    orig_scale = tiny_geometry.scale_decoder.forward
    orig_pose = tiny_geometry.pose_decoder.forward

    def spy_scale(*args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scale(*args, **kwargs)

    def spy_pose(*args, **kwargs):
        nonlocal pose_calls
        pose_calls += 1
        return orig_pose(*args, **kwargs)

    monkeypatch.setattr(tiny_geometry.scale_decoder, "forward", spy_scale)
    monkeypatch.setattr(tiny_geometry.pose_decoder, "forward", spy_pose)

    with tiny_model.build_memory(
        images,
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
    ) as cold_mem:
        # metric=False must NOT invoke scale_decoder.
        cold_sub_unscaled = tiny_geometry.decode_poses(
            cold_mem, [2, 3], metric=False, chunk_views=1
        )
        assert scale_calls == 0
        # 2 calls for views [2, 3] + 1 call for view-0 anchor on cold cache = 3 calls.
        assert pose_calls == 3

        # Warm read-through pose cache reuses views [2, 3] AND view-0 anchor -> 0 new calls!
        warm_sub_unscaled = tiny_geometry.decode_poses(
            cold_mem, [2, 3], metric=False, chunk_views=1
        )
        assert scale_calls == 0
        assert pose_calls == 3
        assert torch.equal(cold_sub_unscaled.camera_to_world, warm_sub_unscaled.camera_to_world)

        # Full decode (chunk_views=1) only decodes the 1 remaining uncached view [1]!
        full_unscaled = tiny_geometry.decode_poses(cold_mem, metric=False, chunk_views=1)
        assert scale_calls == 0
        assert pose_calls == 4
        assert torch.equal(cold_sub_unscaled.camera_to_world, full_unscaled.camera_to_world[[2, 3]])

        # Clearing the pose cache re-runs batch [2, 3] + view-0 anchor cleanly.
        cold_mem.clear_cached(tiny_geometry._poses_cache_key)
        pose_calls_before = pose_calls
        cold_sub_metric = tiny_geometry.decode_poses(cold_mem, [2, 3])
        assert scale_calls == 1
        assert pose_calls - pose_calls_before == 2  # 1 batch [2, 3] + 1 anchor view 0
        full_metric = tiny_geometry.decode_poses(cold_mem)
        torch.testing.assert_close(
            cold_sub_metric.camera_to_world,
            full_metric.camera_to_world[[2, 3]],
            atol=1e-5,
            rtol=1e-5,
        )

        # extend() must invalidate the entire read-through pose cache (including view-0 anchor)!
        assert cold_mem.get_cached(tiny_geometry._poses_cache_key) is not None
        extra = _synthetic_views(2, hw=(32, 48), seed=73)
        cold_mem.extend(extra)
        assert cold_mem.get_cached(tiny_geometry._poses_cache_key) is None

        pose_calls_before = pose_calls
        ext_sub = tiny_geometry.decode_poses(cold_mem, [2, 3])
        assert pose_calls - pose_calls_before == 2  # view-0 anchor re-decoded against new memory
        ext_full = tiny_geometry.decode_poses(cold_mem)
        torch.testing.assert_close(
            ext_sub.camera_to_world, ext_full.camera_to_world[[2, 3]], atol=1e-5, rtol=1e-5
        )


def test_pose_prediction_relative_and_npz_roundtrip(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
) -> None:
    images = _synthetic_views(4, hw=(32, 32), seed=76)
    with tiny_model.build_memory(images, routing="dense") as memory:
        scale_pred = tiny_geometry.decode_scale(memory)
        anchored = tiny_geometry.decode_poses(memory, relative_to_first_view=True)
        native = tiny_geometry.decode_poses(memory, relative_to_first_view=False)
        unscaled = tiny_geometry.decode_poses(memory, metric=False)

    pairs = [(0, 1), (2, 0), (1, 1), (3, 2)]
    rel = anchored.relative(pairs)
    assert isinstance(rel, RelativePose)
    assert rel.pairs.tolist() == [[0, 1], [2, 0], [1, 1], [3, 2]]
    assert rel.source_to_target.shape == (4, 4, 4)
    assert rel.translation.shape == (4, 3)
    assert rel.quaternion.shape == (4, 4)
    assert rel.metric is True and rel.scale is anchored.scale

    for edge_idx, (src, dst) in enumerate(pairs):
        expected = (
            closed_form_pose_inverse(anchored.camera_to_world[dst]) @ anchored.camera_to_world[src]
        )
        torch.testing.assert_close(rel.source_to_target[edge_idx], expected, atol=1e-5, rtol=1e-5)

    # Self-pair (1, 1) must be exact identity.
    torch.testing.assert_close(rel.source_to_target[2], torch.eye(4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rel.translation[2], torch.zeros(3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        rel.quaternion[2], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-5, rtol=1e-5
    )

    # Relative poses are invariant to the global anchor gauge!
    rel_native = native.relative(pairs)
    torch.testing.assert_close(
        rel.source_to_target, rel_native.source_to_target, atol=1e-5, rtol=1e-5
    )

    # Tensor pairs input matches list input bitwise.
    rel_tensor = anchored.relative(torch.tensor(pairs))
    assert torch.equal(rel_tensor.source_to_target, rel.source_to_target)

    # metric=False preserves scale=None, metric=False and scales linearly.
    rel_unscaled = unscaled.relative(pairs)
    assert rel_unscaled.metric is False and rel_unscaled.scale is None
    assert anchored.scale is not None
    torch.testing.assert_close(
        rel_unscaled.translation * anchored.scale, rel.translation, atol=1e-5, rtol=1e-5
    )

    # Validation guards.
    with pytest.raises(ValueError, match="pairs"):
        anchored.relative([])
    with pytest.raises(ValueError, match="pairs"):
        anchored.relative(torch.zeros((2, 3), dtype=torch.long))
    with pytest.raises(IndexError, match="out of range"):
        anchored.relative([(0, 4)])
    with pytest.raises(IndexError, match="out of range"):
        anchored.relative([(-1, 0)])

    # .to_numpy() roundtrips cleanly through np.savez + np.load(allow_pickle=False).
    _assert_npz_roundtrip(scale_pred.to_numpy(), tmp_path / "scale.npz")
    _assert_npz_roundtrip(anchored.to_numpy(), tmp_path / "poses_metric.npz")
    _assert_npz_roundtrip(unscaled.to_numpy(), tmp_path / "poses_unscaled.npz")
    _assert_npz_roundtrip(rel.to_numpy(), tmp_path / "rel_metric.npz")
    _assert_npz_roundtrip(rel_unscaled.to_numpy(), tmp_path / "rel_unscaled.npz")


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_decode_geometry_anchor_gauge_properties_and_npz_roundtrip(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
) -> None:
    images = _synthetic_views(4, hw=(32, 48), seed=80)

    with tiny_model.build_memory(
        images,
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
    ) as memory:
        poses = tiny_geometry.decode_poses(memory)
        geom = tiny_geometry.decode(memory)

        assert isinstance(geom, GeometryPrediction)
        assert geom.metric is True and geom.scale is tiny_geometry.scale(memory)
        assert geom.relative_to_first_view is True
        assert geom.camera_to_world.shape == (4, 4, 4)
        assert geom.local_points.shape == (4, 32, 48, 3)
        assert geom.points.shape == (4, 32, 48, 3)
        assert geom.mask.shape == (4, 32, 48) and geom.mask.dtype == torch.bool

        # Default relative_to_first_view=True: view 0 c2w == I and points[0] == local_points[0].
        torch.testing.assert_close(geom.camera_to_world[0], torch.eye(4), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(geom.points[0], geom.local_points[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            geom.points,
            transform_points(geom.local_points, geom.camera_to_world),
            atol=1e-5,
            rtol=1e-5,
        )

        # Derived properties.
        assert torch.equal(geom.depth, geom.local_points[..., 2])
        torch.testing.assert_close(
            geom.depth_along_ray,
            torch.linalg.norm(geom.local_points, dim=-1),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            geom.ray_directions,
            F.normalize(geom.local_points, dim=-1, eps=1e-6),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            geom.ray_directions.norm(dim=-1),
            torch.ones_like(geom.depth),
            atol=1e-5,
            rtol=1e-5,
        )
        assert geom.intrinsics.shape == (4, 3, 3) and torch.isfinite(geom.intrinsics).all()
        torch.testing.assert_close(
            geom.intrinsics[:, 2], torch.tensor([0.0, 0.0, 1.0]).expand(4, 3)
        )
        torch.testing.assert_close(geom.translation, poses.translation, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(geom.quaternion, poses.quaternion, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            geom.quaternion,
            rotation_matrix_to_quaternion(geom.camera_to_world[:, :3, :3]),
            atol=1e-6,
            rtol=1e-6,
        )

        # Warm-cache subset [2, 3] matches full decode on both camera_to_world and world points.
        sub_warm = tiny_geometry.decode(memory, [2, 3])
        torch.testing.assert_close(
            sub_warm.camera_to_world, geom.camera_to_world[[2, 3]], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            sub_warm.local_points, geom.local_points[[2, 3]], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(sub_warm.points, geom.points[[2, 3]], atol=1e-5, rtol=1e-5)
        assert torch.equal(sub_warm.mask, geom.mask[[2, 3]])

        # Opt-in relative_to_first_view=False keeps local_points invariant and uses raw gauge c2w.
        geom_native = tiny_geometry.decode(memory, relative_to_first_view=False)
        assert geom_native.relative_to_first_view is False
        assert not torch.allclose(geom_native.camera_to_world[0], torch.eye(4), atol=1e-2)
        torch.testing.assert_close(
            geom_native.local_points, geom.local_points, atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            geom_native.points,
            transform_points(geom_native.local_points, geom_native.camera_to_world),
            atol=1e-5,
            rtol=1e-5,
        )

        # chunk_views=1 matches unchunked.
        geom_chunked = tiny_geometry.decode(memory, chunk_views=1)
        torch.testing.assert_close(
            geom_chunked.camera_to_world, geom.camera_to_world, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(geom_chunked.points, geom.points, atol=1e-5, rtol=1e-5)

        # query_images is NOT accepted on GeometryDecoder.decode.
        with pytest.raises(TypeError, match="query_images"):
            tiny_geometry.decode(memory, query_images=images[:1])  # type: ignore[call-arg]

    # Fresh memory: verify cold-cache subset [2, 3] and metric=False skipping scale_decoder.
    scale_calls = 0
    orig_scale = tiny_geometry.scale_decoder.forward

    def spy_scale(*args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scale(*args, **kwargs)

    monkeypatch.setattr(tiny_geometry.scale_decoder, "forward", spy_scale)

    with tiny_model.build_memory(
        images,
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
    ) as cold_mem:
        geom_unscaled = tiny_geometry.decode(cold_mem, metric=False)
        assert scale_calls == 0
        assert geom_unscaled.metric is False and geom_unscaled.scale is None
        assert geom.scale is not None
        torch.testing.assert_close(
            geom_unscaled.local_points * geom.scale, geom.local_points, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            geom_unscaled.points * geom.scale, geom.points, atol=1e-5, rtol=1e-5
        )
        assert torch.equal(geom_unscaled.mask, geom.mask)

        # Cold-cache subset [2, 3] on fresh anchor cache matches full decode tightly.
        cold_mem.clear_cached(tiny_geometry._poses_cache_key)
        sub_cold = tiny_geometry.decode(cold_mem, [2, 3])
        assert scale_calls == 1
        torch.testing.assert_close(
            sub_cold.camera_to_world, geom.camera_to_world[[2, 3]], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(sub_cold.points, geom.points[[2, 3]], atol=1e-5, rtol=1e-5)

    # .to_numpy() roundtrips cleanly through np.savez + np.load(allow_pickle=False).
    _assert_npz_roundtrip(geom.to_numpy(), tmp_path / f"geom_metric_{backend}.npz")
    _assert_npz_roundtrip(geom_unscaled.to_numpy(), tmp_path / f"geom_unscaled_{backend}.npz")
    assert "scale" in geom.to_numpy()
    assert "scale" not in geom_unscaled.to_numpy()


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized", "accelerated"])
def test_scene_memory_minimal_protocol_and_generic_cache(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    backend: str,
) -> None:
    """SceneMemory is minimal (no decode_for_*), preserves raw tokens, and manages generic cache."""
    assert isinstance(tiny_geometry, MemoryDecoder)
    images = _synthetic_views(4, hw=(32, 32), seed=81)

    with tiny_model.build_memory(
        images[:2],
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
        embedding_dtype=torch.float32,
    ) as memory:
        # Zero monolithic decode_for_* methods on SceneMemory.
        assert not any(name.startswith("decode_for") for name in dir(memory))
        assert not hasattr(memory, "vct_kv_read")
        assert not hasattr(memory, "read_vct_kv")
        assert memory.version == 0
        assert memory.patch_size == tiny_model.patch_size
        assert memory.embed_dim == tiny_model.config.embed_dim

        # Raw AAT tokens are immediately readable before any decoder runs (zero VCT projection!).
        assert tiny_geometry.vct_stats(memory)["vct_tokens"] == 0
        raw_before = memory.memory_tokens_slice(0, memory.total_memory_tokens).clone()
        chunks = list(memory.iter_memory_embeddings(chunk_tokens=3))
        assert all(is_std is False for _, is_std in chunks)
        torch.testing.assert_close(torch.cat([c for c, _ in chunks], dim=0), raw_before)

        # Generic epoch vs persistent cache behavior across extend().
        memory.set_cached("epoch_key", 123)
        memory.set_cached("persist_key", {"count": 1}, clear_on_extend=False)
        assert memory.get_cached("epoch_key") == 123
        assert memory.get_cached("persist_key") == {"count": 1}

        geom_init = tiny_geometry.decode(memory)
        assert tiny_geometry.vct_stats(memory)["vct_tokens"] == memory.total_memory_tokens

        memory.extend(images[2:])
        assert memory.version == 1
        assert memory.get_cached("epoch_key") is None
        assert memory.get_cached("persist_key") == {"count": 1}

        # Raw tokens from views 0..1 remain UN-CLOBBERED after causal EmbeddingBank promotion!
        raw_prefix_after = memory.memory_tokens_slice(0, raw_before.shape[0])
        torch.testing.assert_close(raw_prefix_after, raw_before, atol=0.0, rtol=0.0)

        # GeometryDecoder incrementally appends to its VCT bank and supports free_cache().
        geom_ext = tiny_geometry.decode(memory)
        assert geom_ext.points.shape == (4, 32, 32, 3)
        assert tiny_geometry.vct_stats(memory)["vct_tokens"] == memory.total_memory_tokens

        tiny_geometry.free_cache(memory)
        assert tiny_geometry.vct_stats(memory)["vct_tokens"] == 0
        geom_rebuilt = tiny_geometry.decode(memory)
        torch.testing.assert_close(geom_rebuilt.points, geom_ext.points, atol=1e-5, rtol=1e-5)
        assert geom_init.points.shape == (2, 32, 32, 3)


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_model_reconstruct_matches_build_and_decode(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    backend: str,
) -> None:
    images = _synthetic_views(3, hw=(32, 48), seed=84)
    for metric, rel_first in ((True, True), (True, False), (False, True)):
        direct = tiny_model.reconstruct(
            images,
            geometry=tiny_geometry,
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
            metric=metric,
            relative_to_first_view=rel_first,
        )
        with tiny_model.build_memory(
            images,
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
        ) as mem:
            via_mem = tiny_geometry.decode(mem, metric=metric, relative_to_first_view=rel_first)

        assert isinstance(direct, GeometryPrediction)
        assert torch.equal(direct.camera_to_world, via_mem.camera_to_world)
        assert torch.equal(direct.local_points, via_mem.local_points)
        assert torch.equal(direct.points, via_mem.points)
        assert torch.equal(direct.mask, via_mem.mask)
        if metric:
            assert direct.scale is not None and via_mem.scale is not None
            assert torch.equal(direct.scale, via_mem.scale)
        else:
            assert direct.scale is None and via_mem.scale is None


def _assert_projected_cache_invariants(cache: ProjectedKVCache) -> None:
    total_items = cache.num_sites * cache.num_heads * cache.max_blocks
    assert cache.cached_bank.shape == (cache.capacity, 2, cache.block_size, cache.head_dim)
    assert cache.slot_to_key.shape == (cache.capacity,)
    assert cache.key_to_slot.shape == (total_items,)
    n_res = cache.resident_keys.numel()
    assert n_res <= cache.capacity
    if n_res > 0:
        assert torch.unique(cache.resident_keys).numel() == n_res
        slots = cache.key_to_slot[cache.resident_keys]
        assert int(slots.min().item()) >= 0 and int(slots.max().item()) < cache.capacity
        assert torch.equal(cache.slot_to_key[slots], cache.resident_keys)
    valid_mask = cache.slot_to_key >= 0
    assert int(valid_mask.sum().item()) == n_res
    if n_res > 0:
        assert torch.equal(
            cache.slot_to_key[valid_mask].sort().values, cache.resident_keys.sort().values
        )
    non_res_mask = torch.ones(total_items, dtype=torch.bool, device=cache.device)
    if n_res > 0:
        non_res_mask[cache.resident_keys] = False
    assert bool((cache.key_to_slot[non_res_mask] == -1).all().item())


@pytest.mark.parametrize("policy", ["lru", "ewma", "reader_ewma"])
def test_projected_kv_cache_resize_eviction_priority_holes_and_guards(policy: str) -> None:
    model, geometry = make_tiny_model_and_geometry(seed=88)
    bank = EmbeddingBank(
        initial_capacity=48,
        embedding_dim=model.config.embed_dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
        norm_eps=model.config.norm_eps,
    )
    projector = KVProjector(
        (geometry.vct_kv_exporter.exporter_spec(),),
        norm_eps=model.config.norm_eps,
        compute_dtype=torch.float32,
    )
    page_bytes = 2 * 16 * model.config.head_dim * 4
    cache = ProjectedKVCache(
        bank,
        projector,
        block_size=16,
        budget_bytes=12 * page_bytes,
        policy=policy,  # type: ignore[arg-type]
        half_life_steps=4.0,
        compute_representatives=True,
    )

    gen = torch.Generator().manual_seed(88)
    # 36 tokens -> 3 blocks (block 2 is partial: 4 tokens), 4 heads -> 12 distinct keys.
    bank.append(torch.randn(36, model.config.embed_dim, generator=gen))
    cache.refresh()
    assert cache.num_blocks == 3

    # Populate all 3 blocks into resident pool.
    cache.begin_step()
    all_sel = torch.arange(3, dtype=torch.int32).expand(model.config.num_heads, 1, 3).contiguous()
    resolved = cache.resolve(0, all_sel)
    # Pending resolve guard: resizing before commit() must raise RuntimeError!
    with pytest.raises(RuntimeError, match="pending"):
        cache.resize(2 * page_bytes)
    cache.commit(resolved)
    cache.end_step()
    assert cache.resident_keys.numel() == 3 * model.config.num_heads
    _assert_projected_cache_invariants(cache)

    # Append 16 more tokens -> invalidates partial tail block 2, creating slot holes!
    bank.append(torch.randn(16, model.config.embed_dim, generator=gen))
    cache.refresh()
    assert cache.resident_keys.numel() == 2 * model.config.num_heads  # blocks 0 & 1 remain
    assert int((cache.slot_to_key < 0).sum().item()) > 0  # holes exist in slot_to_key
    _assert_projected_cache_invariants(cache)

    # Snapshot exact page payloads for all currently resident keys.
    saved_pages = {
        int(k.item()): cache.cached_bank[int(cache.key_to_slot[k].item())].clone()
        for k in cache.resident_keys
    }

    # 1. Shrink empty slack (still >= n_res) -> compacts non-contiguous slots without losing data!
    n_res = cache.resident_keys.numel()
    assert cache.resize((n_res + 1) * page_bytes) == n_res + 1
    _assert_projected_cache_invariants(cache)
    assert cache.resident_keys.numel() == n_res
    for k, expected_page in saved_pages.items():
        slot = int(cache.key_to_slot[k].item())
        assert 0 <= slot < n_res
        assert torch.equal(cache.cached_bank[slot], expected_page)

    # 2. Assign distinct priorities and shrink BELOW n_res -> keeps exact top-K sorted by key!
    keep_count = 3
    ranked_keys = cache.resident_keys.sort().values
    for idx, key in enumerate(ranked_keys):
        cache._scores[key] = float(idx + 1) * 10.0  # highest keys have highest priority
    expected_kept = ranked_keys[-keep_count:]

    assert cache.resize(keep_count * page_bytes) == keep_count
    _assert_projected_cache_invariants(cache)
    assert torch.equal(cache.resident_keys, expected_kept)
    for k in expected_kept.tolist():
        assert torch.equal(cache.cached_bank[int(cache.key_to_slot[k].item())], saved_pages[k])

    # 3. Expand pool -> preserves all kept pages and leaves new tail slots free (-1).
    assert cache.resize(6 * page_bytes) == 6
    _assert_projected_cache_invariants(cache)
    assert torch.equal(cache.resident_keys, expected_kept)
    for k in expected_kept.tolist():
        assert torch.equal(cache.cached_bank[int(cache.key_to_slot[k].item())], saved_pages[k])

    # 4. Free to 0 (and idempotent second call), then expand back and repopulate.
    assert cache.resize(0) == 0
    _assert_projected_cache_invariants(cache)
    assert cache.capacity == 0 and cache.cached_bank.shape[0] == 0
    assert cache.resize(0) == 0  # idempotent

    assert cache.resize(4 * page_bytes) == 4
    _assert_projected_cache_invariants(cache)
    cache.begin_step()
    repop = cache.resolve(0, torch.zeros((model.config.num_heads, 1, 1), dtype=torch.int32))
    assert repop.miss_keys.numel() == model.config.num_heads
    cache.commit(repop)
    cache.end_step()
    assert cache.resident_keys.numel() == min(4, model.config.num_heads)
    _assert_projected_cache_invariants(cache)

    # 5. Invalid budgets raise ValueError.
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="budget_bytes"):
            cache.resize(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("backend", ["exact_optimized", "accelerated", "exact_eager"])
@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_scene_memory_resize_and_free_aat_cache_cpu(backend: str, routing: str) -> None:
    """Verify SceneMemory.resize_aat_cache / free_aat_cache lifecycle, guards, and exact parity."""
    cfg = make_tiny_config(
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=89, config=cfg)
    images = _synthetic_views(9, hw=(32, 32), seed=89)
    page_bytes = 2 * cfg.sparse_block_size * cfg.head_dim * 4  # fp32 CPU pages

    inf_cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        routing=routing,  # type: ignore[arg-type]
        embedding_dtype=torch.float32,
        quantize="off",
        accelerated=(
            AcceleratedConfig.from_preset("accelerated", vct_dense_token_threshold=100_000)
            if backend == "accelerated"
            else None
        ),
    )

    # 1. Reference unresized streaming run.
    with model.build_memory(images[:3], config=inf_cfg) as ref_mem:
        ref_mem.extend(images[3:5])
        ref_mid = geometry.decode(ref_mem)
        ref_mem.extend(images[5:7]).extend(images[7:9])
        ref_final = geometry.decode(ref_mem)

    # 2. Full resize / free lifecycle (also exercises torch.inference_mode()).
    with torch.inference_mode():
        with model.build_memory(images[:3], config=inf_cfg) as mem:
            assert mem.has_causal_cache is False
            # Pre-extend resize records override without eagerly creating AAT cache.
            assert mem.resize_aat_cache(3 * page_bytes) == 0
            assert mem.has_causal_cache is False

            mem.extend(images[3:5])
            assert mem.has_causal_cache is True
            if backend != "exact_eager":
                assert mem.backend_stats()["aat_cache_capacity"] == 3
                assert mem.backend_stats()["aat_cache_bytes"] == 3 * page_bytes

            # Free AAT cache -> capacity 0, memory still decodes identically!
            mem.free_aat_cache()
            assert mem.has_causal_cache is True
            if backend != "exact_eager":
                assert mem.backend_stats()["aat_cache_capacity"] == 0
                assert mem.backend_stats()["aat_cache_bytes"] == 0
            mid_geom = geometry.decode(mem)
            torch.testing.assert_close(
                mid_geom.camera_to_world, ref_mid.camera_to_world, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(mid_geom.points, ref_mid.points, atol=2e-5, rtol=2e-5)

            # Resize to small budget -> extend -> resize to larger budget -> extend!
            cap_small = mem.resize_aat_cache(2 * page_bytes)
            assert cap_small == (0 if backend == "exact_eager" else 2)
            mem.extend(images[5:7])

            cap_large = mem.resize_aat_cache(6 * page_bytes)
            assert cap_large == (0 if backend == "exact_eager" else 6)
            if backend != "exact_eager":
                assert mem.backend_stats()["aat_cache_capacity"] == 6
                assert mem.backend_stats()["aat_cache_bytes"] == 6 * page_bytes
            mem.extend(images[7:9])

            got_final = geometry.decode(mem)
            torch.testing.assert_close(
                got_final.camera_to_world, ref_final.camera_to_world, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                got_final.local_points, ref_final.local_points, atol=2e-5, rtol=2e-5
            )
            torch.testing.assert_close(got_final.points, ref_final.points, atol=2e-5, rtol=2e-5)
            assert got_final.scale is not None and ref_final.scale is not None
            torch.testing.assert_close(got_final.scale, ref_final.scale, atol=1e-5, rtol=1e-5)

            # Invalid budget_bytes guards.
            for bad in (-1, True, 1.5):
                with pytest.raises(ValueError, match="budget_bytes"):
                    mem.resize_aat_cache(bad)  # type: ignore[arg-type]

        # Post-close guards.
        with pytest.raises(RuntimeError, match="closed"):
            mem.resize_aat_cache(0)
        with pytest.raises(RuntimeError, match="closed"):
            mem.free_aat_cache()
