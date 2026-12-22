# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for decoupled 4D tracking (:class:`TrackingDecoder`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from memor import (
    GeometryDecoder,
    Memor,
    TrackHeadConfig,
    TrackingDecoder,
    TrackPrediction,
    has_w8a16_weights,
)
from memor.models.decoders import TrackDecoder, invert_radial_log_displacement
from tests.conftest import (
    load_convert_checkpoint_module,
    make_tiny_config,
    make_tiny_model_and_geometry,
    save_standalone_checkpoint,
)


def _make_tiny_track_bundle(
    seed: int = 11,
    *,
    track_config: TrackHeadConfig | None = None,
) -> tuple[Memor, GeometryDecoder, TrackingDecoder]:
    tcfg = track_config if track_config is not None else TrackHeadConfig()
    cfg = make_tiny_config(track_head=tcfg)
    model, geometry = make_tiny_model_and_geometry(seed=seed, config=cfg)
    torch.manual_seed(seed + 50)
    head = TrackDecoder(cfg, tcfg)
    gen = torch.Generator().manual_seed(seed + 101)
    with torch.no_grad():
        for name, param in head.named_parameters():
            if "conditioning" in name or "time_projection" in name or name.startswith("head."):
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
    head.eval().requires_grad_(False)
    tracker = TrackingDecoder(head, model_config=cfg)
    return model, geometry, tracker


def _save_combined_checkpoint(
    model: Memor,
    geometry: GeometryDecoder,
    tracker: TrackingDecoder,
    directory: Path,
    *,
    include_track: bool = True,
    write_config: bool = True,
) -> Path:
    assert tracker.track_decoder is not None
    extra = (
        {f"track_decoder.{k}": v for k, v in tracker.track_decoder.state_dict().items()}
        if include_track
        else None
    )
    weights_path = save_standalone_checkpoint(
        model,
        directory,
        geometry=geometry,
        extra_state=extra,
        write_config=write_config,
    )
    if write_config and not include_track:
        cfg_path = directory / "config.json"
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        payload.pop("track_head", None)
        cfg_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return weights_path


def _save_track_head_only(
    tracker: TrackingDecoder,
    directory: Path,
    *,
    prefixed: bool = True,
    write_config: bool = True,
) -> Path:
    assert tracker.track_decoder is not None
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / "track_head.safetensors"
    prefix = "track_decoder." if prefixed else ""
    state_dict = {
        f"{prefix}{k}": v.detach().cpu().contiguous()
        for k, v in tracker.track_decoder.state_dict().items()
    }
    save_file(state_dict, str(weights_path))
    if write_config:
        (directory / "track_head_config.json").write_text(
            json.dumps(tracker.track_config.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return weights_path


def test_radial_log_displacement_exact_inverse() -> None:
    eps = 1e-4
    gen = torch.Generator().manual_seed(3)
    vectors = torch.randn((32, 3), generator=gen, dtype=torch.float32) * 0.5
    vectors[0].zero_()
    vectors[1] = torch.tensor([1e-9, -2e-9, 5e-10])
    norms = torch.linalg.norm(vectors, dim=-1, keepdim=True)
    safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
    rho = vectors / safe_norms * torch.log1p(norms / eps)
    recovered = invert_radial_log_displacement(rho, eps=eps)
    torch.testing.assert_close(recovered, vectors, rtol=1e-5, atol=1e-6)


def test_track_load_unload_reload_from_combined_checkpoint(tmp_path: Path) -> None:
    model_ref, geom_ref, tracker_ref = _make_tiny_track_bundle(seed=17)
    weights_path = _save_combined_checkpoint(
        model_ref, geom_ref, tracker_ref, tmp_path / "combined", include_track=True
    )

    from memor import track_points

    loaded_model = Memor.from_checkpoint(weights_path, device="cpu")
    loaded_geom = GeometryDecoder.from_checkpoint(weights_path, device="cpu")
    loaded_tracker = TrackingDecoder.from_checkpoint(weights_path, device="cpu")
    assert loaded_tracker.is_loaded is True

    gen = torch.Generator().manual_seed(5)
    images = torch.rand((3, 3, 16, 16), generator=gen)
    with loaded_model.build_memory(images, backend="exact_eager") as memory:
        _ = loaded_geom.decode(memory)
        pred_first = track_points(
            memory, tracker=loaded_tracker, geometry=loaded_geom, metric=False
        )
        assert isinstance(pred_first, TrackPrediction)

        # Unload and re-decode -> reloads cleanly with bitwise identical outputs.
        loaded_tracker.unload()
        assert loaded_tracker.is_loaded is False

        pred_reloaded = track_points(
            memory, tracker=loaded_tracker, geometry=loaded_geom, metric=False
        )
        assert loaded_tracker.is_loaded is True
        torch.testing.assert_close(pred_reloaded.points, pred_first.points, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            pred_reloaded.visibility, pred_first.visibility, rtol=0.0, atol=0.0
        )

    # Also works standalone from combined checkpoint without track_points (metric=False).
    standalone_tracker = TrackingDecoder.from_checkpoint(weights_path, device="cpu")
    assert standalone_tracker.vct_kv_exporter is not None
    with loaded_model.build_memory(images, backend="exact_eager") as mem_solo:
        pred_solo = standalone_tracker.decode(mem_solo, metric=False)
        torch.testing.assert_close(pred_solo.points, pred_first.points, rtol=1e-6, atol=1e-6)
        standalone_tracker.free_cache(mem_solo)

    # Compare against eagerly constructed reference bundle.
    with model_ref.build_memory(images, backend="exact_eager") as ref_mem:
        ref = track_points(ref_mem, tracker=tracker_ref, geometry=geom_ref, metric=False)
    torch.testing.assert_close(pred_first.points, ref.points, rtol=1e-6, atol=1e-6)
    assert pred_first.confidence is not None and ref.confidence is not None
    torch.testing.assert_close(pred_first.confidence, ref.confidence, rtol=1e-6, atol=1e-6)
    assert pred_first.uv is not None and ref.uv is not None
    torch.testing.assert_close(pred_first.uv, ref.uv, rtol=1e-6, atol=1e-6)
    assert pred_first.displacement is not None and ref.displacement is not None
    torch.testing.assert_close(pred_first.displacement, ref.displacement, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("prefixed", [True, False])
def test_track_standalone_head_checkpoint_and_scale_resolution(
    tmp_path: Path, prefixed: bool
) -> None:
    from memor import track_points

    model_full, geom_full, tracker_full = _make_tiny_track_bundle(seed=23)
    base_path = _save_combined_checkpoint(
        model_full, geom_full, tracker_full, tmp_path / "base", include_track=False
    )
    head_dir = tmp_path / f"head_{prefixed}"
    _save_track_head_only(tracker_full, head_dir, prefixed=prefixed, write_config=prefixed)

    loaded_model = Memor.from_checkpoint(base_path, device="cpu")
    loaded_geom = GeometryDecoder.from_checkpoint(base_path, device="cpu")
    loaded_tracker = TrackingDecoder.from_checkpoint(
        head_dir, model_config=loaded_model.config, device="cpu"
    )

    gen = torch.Generator().manual_seed(9)
    images = torch.rand((3, 3, 16, 16), generator=gen)
    with loaded_model.build_memory(images, backend="exact_eager") as memory:
        pred = track_points(
            memory, [(2.0, 5.0), (11.0, 9.0)], tracker=loaded_tracker, geometry=loaded_geom
        )

    with model_full.build_memory(images, backend="exact_eager") as ref_mem:
        ref = track_points(
            ref_mem, [(2.0, 5.0), (11.0, 9.0)], tracker=tracker_full, geometry=geom_full
        )
    torch.testing.assert_close(pred.points, ref.points, rtol=1e-6, atol=1e-6)

    # Without cached scale or explicit scale=, metric=True raises a clear ValueError until
    # explicit scale= is passed or geometry.scale(memory) caches it.
    unbound_tracker = TrackingDecoder.from_checkpoint(
        head_dir,
        model_config=loaded_model.config,
        vct_kv_exporter=loaded_geom.vct_kv_exporter,
        device="cpu",
    )
    with loaded_model.build_memory(images, backend="exact_eager") as mem2:
        with pytest.raises(ValueError, match="metric scale"):
            unbound_tracker.decode(mem2, [(2.0, 5.0)], metric=True)
        # Explicit scale= works without GeometryDecoder.
        pred_explicit = unbound_tracker.decode(mem2, [(2.0, 5.0)], metric=True, scale=2.0)
        assert pred_explicit.scale is not None and float(pred_explicit.scale.item()) == 2.0
        # Once GeometryDecoder caches scale on memory, metric=True picks it up automatically!
        _ = loaded_geom.scale(mem2)
        pred_cached = unbound_tracker.decode(mem2, [(2.0, 5.0), (11.0, 9.0)], metric=True)
        torch.testing.assert_close(pred_cached.points, ref.points, rtol=1e-6, atol=1e-6)


def test_dense_vs_sparse_exact_parity_and_camera_modes(tmp_path: Path) -> None:
    from memor import track_points

    model, geometry, tracker = _make_tiny_track_bundle(seed=31)
    gen = torch.Generator().manual_seed(13)
    images = torch.rand((4, 3, 32, 48), generator=gen)

    with model.build_memory(images, backend="exact_eager") as memory:
        for cam_mode in ("source", "target", 0, 2):
            dense = track_points(
                memory,
                tracker=tracker,
                geometry=geometry,
                source_view=1,
                target_views=[0, 2, 3],
                camera_view=cam_mode,
                metric=True,
                chunk_views=2,
            )
            assert dense.is_dense
            assert dense.points.shape == (3, 32, 48, 3)
            assert dense.visibility.shape == (3, 32, 48)
            assert dense.visible.dtype == torch.bool
            assert dense.confidence is not None and dense.confidence.shape == (3, 32, 48)
            assert dense.uv is not None and dense.uv.shape == (3, 32, 48, 2)
            assert dense.displacement is not None and dense.displacement.shape == (3, 32, 48, 3)

            # Query duplicate pixels inside the same patch + multiple patches + fractional uv.
            query_uv = torch.tensor(
                [[0.2, 0.4], [1.1, 2.9], [1.4, 2.6], [35.8, 19.1], [47.9, 31.8]],
                dtype=torch.float32,
            )
            sparse = track_points(
                memory,
                query_uv,
                tracker=tracker,
                geometry=geometry,
                source_view=1,
                target_views=[0, 2, 3],
                camera_view=cam_mode,
                metric=True,
                chunk_views=2,
            )
            assert not sparse.is_dense
            assert sparse.points.shape == (3, 5, 3)
            px_u = torch.round(query_uv[:, 0]).long().clamp(0, 47)
            px_v = torch.round(query_uv[:, 1]).long().clamp(0, 31)
            torch.testing.assert_close(
                sparse.points, dense.points[:, px_v, px_u, :], rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(
                sparse.visibility, dense.visibility[:, px_v, px_u], rtol=1e-5, atol=1e-5
            )
            assert sparse.confidence is not None and sparse.uv is not None
            assert sparse.displacement is not None
            torch.testing.assert_close(
                sparse.confidence, dense.confidence[:, px_v, px_u], rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(sparse.uv, dense.uv[:, px_v, px_u, :], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                sparse.displacement, dense.displacement[:, px_v, px_u, :], rtol=1e-5, atol=1e-5
            )

        # Multi-source (K, 3) queries match each source view's dense prediction in camera_view=0.
        dense_v0 = track_points(
            memory, tracker=tracker, geometry=geometry, source_view=0, camera_view=0, metric=False
        )
        dense_v2 = track_points(
            memory, tracker=tracker, geometry=geometry, source_view=2, camera_view=0, metric=False
        )
        multi = track_points(
            memory,
            [(0, 3.0, 4.0), (2, 34.0, 21.0), (0, 40.0, 17.0)],
            tracker=tracker,
            geometry=geometry,
            camera_view=0,
            metric=False,
        )
        assert multi.source_view is None
        assert multi.query_views is not None and multi.query_views.tolist() == [0, 2, 0]
        torch.testing.assert_close(
            multi.points[:, 0], dense_v0.points[:, 4, 3], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            multi.points[:, 1], dense_v2.points[:, 21, 34], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            multi.points[:, 2], dense_v0.points[:, 17, 40], rtol=1e-5, atol=1e-5
        )

        # Metric scaling scales points & displacement by geometry.scale(memory).
        metric_pred = track_points(
            memory, tracker=tracker, geometry=geometry, source_view=0, camera_view=0, metric=True
        )
        assert metric_pred.scale is not None
        torch.testing.assert_close(
            metric_pred.points, dense_v0.points * metric_pred.scale, rtol=1e-5, atol=1e-5
        )
        assert metric_pred.displacement is not None and dense_v0.displacement is not None
        torch.testing.assert_close(
            metric_pred.displacement,
            dense_v0.displacement * metric_pred.scale,
            rtol=1e-5,
            atol=1e-5,
        )

        # npz export round-trip (no None values, allow_pickle=False).
        npz_path = tmp_path / "tracks.npz"
        np.savez(npz_path, **multi.to_numpy())
        reloaded = np.load(npz_path, allow_pickle=False)
        assert "points" in reloaded and "visibility" in reloaded and "uv" in reloaded
        assert reloaded["points"].shape == (4, 3, 3)


def test_four_channel_linear_sum_cls_variant() -> None:
    from memor import track_points

    tcfg = TrackHeadConfig(
        head_channels=4,
        frame_token="cls",
        conditioning_frames="src_tgt",
        conditioning_combine="linear_sum",
    )
    model, geom, tracker = _make_tiny_track_bundle(seed=41, track_config=tcfg)
    images = torch.rand((3, 3, 16, 16))
    with model.build_memory(images, backend="exact_eager") as memory:
        pred = track_points(memory, [(4.0, 4.0)], tracker=tracker, geometry=geom, metric=False)
        assert pred.points.shape == (3, 1, 3)
        assert pred.visibility.shape == (3, 1)
        assert pred.confidence is None
        assert pred.uv is None
        assert pred.displacement is None


@pytest.mark.parametrize(
    "backend",
    ["exact_eager", "exact_optimized", "accelerated", "accelerated_w8a16_kv8"],
)
def test_track_all_four_backends_and_streaming_extend(backend: str) -> None:
    from memor import track_points

    model, geom, tracker = _make_tiny_track_bundle(seed=53)
    gen = torch.Generator().manual_seed(19)
    images_init = torch.rand((3, 3, 16, 16), generator=gen)
    images_ext = torch.rand((2, 3, 16, 16), generator=gen)

    with model.build_memory(images_init, backend=backend) as memory:  # type: ignore[arg-type]
        pred_init = track_points(memory, [(2.0, 3.0), (10.0, 12.0)], tracker=tracker, geometry=geom)
        assert pred_init.points.shape == (3, 2, 3)
        assert torch.isfinite(pred_init.points).all()

        memory.extend(images_ext)
        pred_ext = track_points(
            memory,
            [(2.0, 3.0), (10.0, 12.0)],
            tracker=tracker,
            geometry=geom,
            target_views=[0, 2, 4],
            camera_view=0,
        )
        assert pred_ext.points.shape == (3, 2, 3)
        assert pred_ext.target_views.tolist() == [0, 2, 4]
        assert torch.isfinite(pred_ext.points).all()


def test_track_weight_folding_and_w8a16_shared_config(tmp_path: Path) -> None:
    from memor import track_points

    model_ref, geom_ref, tracker_ref = _make_tiny_track_bundle(seed=67)
    weights_path = _save_combined_checkpoint(
        model_ref, geom_ref, tracker_ref, tmp_path / "fold_test", include_track=True
    )
    gen = torch.Generator().manual_seed(29)
    images = torch.rand((3, 3, 16, 16), generator=gen)

    unfolded_opts = {"device": "cpu", "fold_weights": False}
    unfolded_m = Memor.from_checkpoint(weights_path, config=unfolded_opts)
    unfolded_g = GeometryDecoder.from_checkpoint(weights_path, config=unfolded_opts)
    unfolded_t = TrackingDecoder.from_checkpoint(weights_path, config=unfolded_opts)

    folded_opts = {"device": "cpu", "fold_weights": True}
    folded_m = Memor.from_checkpoint(weights_path, config=folded_opts)
    folded_g = GeometryDecoder.from_checkpoint(weights_path, config=folded_opts)
    folded_t = TrackingDecoder.from_checkpoint(weights_path, config=folded_opts)
    assert folded_t.track_decoder is not None and folded_t.track_decoder.layer_scale_folded is True

    with unfolded_m.build_memory(images, backend="exact_eager") as m_u:
        p_u = track_points(m_u, [(5.0, 7.0)], tracker=unfolded_t, geometry=unfolded_g, metric=False)
    with folded_m.build_memory(images, backend="exact_eager") as m_f:
        p_f = track_points(m_f, [(5.0, 7.0)], tracker=folded_t, geometry=folded_g, metric=False)
    torch.testing.assert_close(p_f.points, p_u.points, rtol=1e-5, atol=1e-5)

    # Shared backend/quantization dict applies W8A16 consistently to Memor & TrackingDecoder.
    quant_opts = {"device": "cpu", "backend": "accelerated_w8a16_kv8"}
    quant_model = Memor.from_checkpoint(weights_path, config=quant_opts)
    assert has_w8a16_weights(quant_model) is True
    quant_tracker = TrackingDecoder.from_checkpoint(weights_path, config=quant_opts)
    assert quant_tracker.track_decoder is not None
    assert has_w8a16_weights(quant_tracker.track_decoder) is True


def test_convert_checkpoint_with_track_head_full_and_extract(tmp_path: Path) -> None:
    conv = load_convert_checkpoint_module()
    model, geometry, tracker = _make_tiny_track_bundle(seed=79)
    assert tracker.track_decoder is not None

    sd = {
        **model.state_dict(),
        **geometry.state_dict(),
        **{f"track_decoder.{k}": v for k, v in tracker.track_decoder.state_dict().items()},
    }
    train_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("encoder."):
            if k == "encoder.rope_periods":
                train_sd["encoder.model.rope_embed.periods"] = v
            else:
                train_sd[f"encoder.model.{k.removeprefix('encoder.')}"] = v
        elif k.startswith("consolidator.blocks."):
            train_sd[
                f"info_sharing.reencoding_transformer.self_attention_blocks.{k.removeprefix('consolidator.blocks.')}"
            ] = v
        elif k == "consolidator.rope_periods":
            train_sd["info_sharing.reencoding_transformer.rope_periods"] = v
        elif k.startswith("consolidator.kv_exporter."):
            train_sd[f"info_sharing.reencoding_transformer.{k.removeprefix('consolidator.')}"] = v
        elif k.startswith("vct_kv_exporter."):
            train_sd[
                f"monocular_decoder.info_sharing.kv_exporters.layer_0.{k.removeprefix('vct_kv_exporter.')}"
            ] = v
        elif k.startswith("pointmap_decoder.blocks."):
            train_sd[
                f"monocular_decoder.info_sharing.multi_view_branches.0.{k.removeprefix('pointmap_decoder.blocks.')}"
            ] = v
        elif k.startswith("pointmap_decoder.norm."):
            train_sd[
                f"monocular_decoder.info_sharing.norm.{k.removeprefix('pointmap_decoder.norm.')}"
            ] = v
        elif k.startswith("pointmap_decoder.head."):
            train_sd[
                f"monocular_decoder.output_head.0.linear.{k.removeprefix('pointmap_decoder.head.')}"
            ] = v
        elif k.startswith("pose_decoder.blocks."):
            train_sd[
                f"pose_decoder.info_sharing.multi_view_branches.0.{k.removeprefix('pose_decoder.blocks.')}"
            ] = v
        elif k.startswith("pose_decoder.norm."):
            train_sd[f"pose_decoder.info_sharing.norm.{k.removeprefix('pose_decoder.norm.')}"] = v
        elif k.startswith("scale_decoder.blocks."):
            train_sd[
                f"scale_decoder.info_sharing.multi_view_branches.0.{k.removeprefix('scale_decoder.blocks.')}"
            ] = v
        elif k.startswith("scale_decoder.norm."):
            train_sd[f"scale_decoder.info_sharing.norm.{k.removeprefix('scale_decoder.norm.')}"] = v
        elif k.startswith("track_decoder.blocks."):
            train_sd[
                f"track_decoder.info_sharing.multi_view_branches.0.{k.removeprefix('track_decoder.blocks.')}"
            ] = v
        elif k.startswith("track_decoder.norm."):
            train_sd[f"track_decoder.info_sharing.norm.{k.removeprefix('track_decoder.norm.')}"] = v
        elif k.startswith("track_decoder.head."):
            train_sd[
                f"track_decoder.output_head.0.linear.{k.removeprefix('track_decoder.head.')}"
            ] = v
        else:
            train_sd[k] = v

    train_sd["track_decoder.output_head.1.adaptors.track_uv_offset.flow_mean"] = torch.zeros(
        1, 2, 1, 1
    )
    train_sd["track_decoder.output_head.1.adaptors.track_uv_offset.flow_std"] = torch.ones(
        1, 2, 1, 1
    )

    src_pth = tmp_path / "train_4d.pth"
    torch.save({"model": train_sd}, src_pth)

    # 1. Full combined checkpoint conversion.
    full_dir = tmp_path / "out_full"
    weights_full, cfg_full = conv.convert_checkpoint_file(src_pth, full_dir)
    assert weights_full.is_file() and cfg_full.is_file()
    from memor import track_points

    loaded_full_m = Memor.from_checkpoint(weights_full, device="cpu")
    loaded_full_g = GeometryDecoder.from_checkpoint(weights_full, device="cpu")
    loaded_full_t = TrackingDecoder.from_checkpoint(weights_full, device="cpu")

    # 2. Standalone track-head-only extraction.
    head_dir = tmp_path / "out_head"
    weights_head, cfg_head = conv.convert_checkpoint_file(
        src_pth, head_dir, extract_track_head=True
    )
    assert weights_head.name == "track_head.safetensors"
    assert cfg_head.name == "track_head_config.json"

    base_path = _save_combined_checkpoint(
        model, geometry, tracker, tmp_path / "base_only", include_track=False
    )
    loaded_split_m = Memor.from_checkpoint(base_path, device="cpu")
    loaded_split_g = GeometryDecoder.from_checkpoint(base_path, device="cpu")
    loaded_split_t = TrackingDecoder.from_checkpoint(
        head_dir, model_config=loaded_split_m.config, device="cpu"
    )

    images = torch.rand((3, 3, 16, 16))
    with loaded_full_m.build_memory(images, backend="exact_eager") as m1:
        p1 = track_points(
            m1, [(4.0, 6.0)], tracker=loaded_full_t, geometry=loaded_full_g, metric=False
        )
    with loaded_split_m.build_memory(images, backend="exact_eager") as m2:
        p2 = track_points(
            m2, [(4.0, 6.0)], tracker=loaded_split_t, geometry=loaded_split_g, metric=False
        )
    torch.testing.assert_close(p1.points, p2.points, rtol=0.0, atol=0.0)
    torch.testing.assert_close(p1.visibility, p2.visibility, rtol=0.0, atol=0.0)
