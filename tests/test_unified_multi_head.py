# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unified multi-decoder integration tests: all 4 decoupled decoders on ONE minimal SceneMemory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from memor import (
    GeometryDecoder,
    GroundingConfig,
    GroundingDecoder,
    InferenceConfig,
    Memor,
    MemorConfig,
    MemoryDecoder,
    NavigationConfig,
    NavigationDecoder,
    TrackHeadConfig,
    TrackingDecoder,
    has_w8a16_weights,
)
from memor.models.decoders import TrackDecoder
from memor.models.grounding import GroundingHead
from memor.models.grounding_text import GROUNDING_VOCAB_METADATA_KEY, BertWordPieceTokenizer
from memor.models.navigation import NavigationHead


def _tiny_vocab_text() -> str:
    return "\n".join(
        [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "the",
            "red",
            "chair",
            "near",
            "table",
            "door",
            "##s",
        ]
    )


def _make_decoupled_tiny_suite() -> tuple[
    Memor,
    GeometryDecoder,
    TrackingDecoder,
    GroundingDecoder,
    NavigationDecoder,
]:
    embed_dim = 64
    num_heads = 4
    track_cfg = TrackHeadConfig(head_channels=10, depth=2)
    ground_cfg = GroundingConfig(
        dim=embed_dim,
        depth=2,
        num_heads=num_heads,
        mlp_ratio=2.0,
        text_dim=32,
        text_vocab_size=12,
        text_type_vocab_size=2,
        text_num_layers=1,
        text_num_heads=2,
        text_intermediate_size=64,
        text_max_length=32,
    )
    nav_cfg = NavigationConfig(
        embed_dim=embed_dim,
        num_heads=num_heads,
        vct_depth=2,
        mlp_ratio=2.0,
        horizon=4,
        readout_hidden_dim=32,
        goal_intermediate_dims=(16, 32),
        default_history_views=3,
        min_history_views=2,
        max_history_views=8,
        default_steps=2,
        default_num_samples=2,
    )
    cfg = MemorConfig(
        embed_dim=embed_dim,
        num_heads=num_heads,
        patch_size=16,
        encoder_depth=1,
        consolidator_depth=2,
        vct_depth=2,
        mlp_ratio=2.0,
        pose_query_downsample=2,
        pose_head_hidden_dim=32,
        scale_head_hidden_dim=32,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    torch.manual_seed(42)
    model = Memor(cfg).eval().requires_grad_(False)
    geometry = GeometryDecoder.from_config(cfg).eval().requires_grad_(False)
    with torch.no_grad():
        p2 = cfg.patch_size * cfg.patch_size
        geometry.pointmap_decoder.head.bias[2 * p2 : 3 * p2].add_(10.0)

    track_head = TrackDecoder(cfg, track_cfg).eval().requires_grad_(False)
    tracker = TrackingDecoder(track_head, model_config=cfg)

    g_head = GroundingHead(ground_cfg).eval().requires_grad_(False)
    g_head.text_encoder.set_tokenizer(BertWordPieceTokenizer.from_vocab_text(_tiny_vocab_text()))
    grounder = GroundingDecoder(g_head)

    nav_head = NavigationHead(nav_cfg).eval().requires_grad_(False)
    nav = NavigationDecoder(nav_head)

    return model, geometry, tracker, grounder, nav


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_all_four_decoders_on_one_minimal_scene_memory_bidir_and_streaming(backend: str) -> None:
    """Decode geometry, tracking, grounding, and navigation from ONE minimal SceneMemory."""
    from memor import ground_scene, navigate_scene, track_points

    model, geometry, tracker, grounder, nav = _make_decoupled_tiny_suite()
    for dec in (geometry, tracker, grounder, nav):
        assert isinstance(dec, MemoryDecoder)

    gen = torch.Generator().manual_seed(11)
    imgs_init = torch.rand(3, 3, 32, 32, generator=gen)
    imgs_ext = torch.rand(2, 3, 32, 32, generator=gen)
    cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        compute_dtype=torch.float32,
        quantize="off",
    )

    with model.build_memory(imgs_init, config=cfg) as mem:
        # 1. Core geometry (view-0 metric default + transform to Memor metric gauge)
        scale_pred = geometry.decode_scale(mem)
        poses_pred = geometry.decode_poses(mem)
        geom_pred = geometry.decode(mem)
        assert scale_pred.scale.shape == ()
        assert poses_pred.camera_to_world.shape == (3, 4, 4)
        assert poses_pred.first_view_to_memor is not None
        assert geom_pred.points.shape == (3, 32, 32, 3)

        # 2. 4D tracking (sparse & dense via track_points, sharing GeometryDecoder's VCT bank!)
        tracks_sparse = track_points(
            mem, [[4.0, 5.0], [20.0, 18.0]], tracker=tracker, geometry=geometry
        )
        tracks_dense = track_points(mem, target_views=[0, 2], tracker=tracker, geometry=geometry)
        assert tracks_sparse.points.shape == (3, 2, 3)
        assert tracks_dense.points.shape == (2, 32, 32, 3)
        assert torch.isfinite(tracks_sparse.points).all()

        # 3. Language grounding (direct Memor-coordinate decode & ground_scene helper)
        geom_memor = geom_pred.to_memor_coordinate()
        assert geom_memor.relative_to_first_view is False and geom_memor.metric is True
        g_pred = ground_scene(
            mem,
            ["the red chair", "near table"],
            grounder=grounder,
            geometry=geometry,
            points=geom_memor,
            camera_index=0,
        )
        assert g_pred.scores.shape == (3, 32, 32, 2)
        assert g_pred.valid_mask is not None
        assert torch.isfinite(g_pred.scores[g_pred.valid_mask]).all()

        # 4. Navigation (Memor metric gauge + round-trip to view-0 coordinate)
        nav_pred = navigate_scene(
            mem, navigator=nav, geometry=geometry, goal=[1.0, 0.0, 2.0], seed=7
        )
        assert nav_pred.trajectories.shape == (2, 4, 4, 4)
        assert nav_pred.goal_frame == "memor"
        nav_v0 = nav_pred.to_first_view_coordinate()
        assert nav_v0.goal_frame == "first_view"
        nav_back = geometry.to_memor_coordinate(mem, nav_v0)
        torch.testing.assert_close(
            nav_back.trajectories, nav_pred.trajectories, atol=1e-4, rtol=1e-4
        )

        # 5. Extend causally -> all 4 decoupled decoders remain valid across 5 views!
        mem.extend(imgs_ext)
        assert mem.num_views == 5 and mem.has_causal_cache is True and mem.version == 1
        geom_5 = geometry.decode(mem)
        tracks_5 = track_points(mem, [[6.0, 7.0]], tracker=tracker, geometry=geometry)
        g_5 = grounder.decode(mem, "the door", points=geom_5.to_memor_coordinate())
        nav_5 = navigate_scene(mem, navigator=nav, geometry=geometry, goal=[0.5, 0.0, 1.5], seed=3)
        assert geom_5.points.shape == (5, 32, 32, 3)
        assert tracks_5.points.shape == (5, 1, 3)
        assert g_5.scores.shape == (5, 32, 32, 1)
        assert nav_5.trajectories.shape == (2, 4, 4, 4)


def test_single_trunk_pairs_with_independent_standalone_decoders(tmp_path: Path) -> None:
    """One pure core trunk checkpoint pairs with independently loaded Geometry/4D/Grounding/Nav."""
    model_ref, geom_ref, track_ref, ground_ref, nav_ref = _make_decoupled_tiny_suite()
    assert track_ref.track_decoder is not None
    assert ground_ref.grounding_head is not None
    assert nav_ref.head is not None

    core_dir = tmp_path / "trunk"
    track_dir = tmp_path / "track"
    ground_dir = tmp_path / "grounding"
    nav_dir = tmp_path / "nav"
    for d in (core_dir, track_dir, ground_dir, nav_dir):
        d.mkdir()

    (core_dir / "config.json").write_text(json.dumps(model_ref.config.to_dict()), encoding="utf-8")
    save_file(
        {
            **{k: v.contiguous() for k, v in model_ref.state_dict().items()},
            **{k: v.contiguous() for k, v in geom_ref.state_dict().items()},
        },
        str(core_dir / "model.safetensors"),
    )

    (track_dir / "track_head_config.json").write_text(
        json.dumps(track_ref.track_config.to_dict()), encoding="utf-8"
    )
    save_file(
        {k: v.contiguous() for k, v in track_ref.track_decoder.state_dict().items()},
        str(track_dir / "track_head.safetensors"),
    )

    (ground_dir / "grounding_head_config.json").write_text(
        json.dumps(ground_ref.config.to_dict()), encoding="utf-8"
    )
    save_file(
        {k: v.contiguous() for k, v in ground_ref.grounding_head.state_dict().items()},
        str(ground_dir / "grounding_head.safetensors"),
        metadata={GROUNDING_VOCAB_METADATA_KEY: _tiny_vocab_text()},
    )

    (nav_dir / "config.json").write_text(json.dumps(nav_ref.config.to_dict()), encoding="utf-8")
    save_file(
        {k: v.contiguous() for k, v in nav_ref.head.state_dict().items()},
        str(nav_dir / "navigation.safetensors"),
    )

    # Load pure Memor trunk + 4 independent folded decoders from ONE shared backend/options dict!
    from memor import navigate_scene, track_points

    load_opts = {"device": "cpu", "fold_weights": True}
    loaded_m = Memor.from_checkpoint(core_dir / "model.safetensors", config=load_opts)
    loaded_g = GeometryDecoder.from_checkpoint(core_dir / "model.safetensors", config=load_opts)
    loaded_t = TrackingDecoder.from_checkpoint(track_dir, config=load_opts)
    loaded_l = GroundingDecoder.from_checkpoint(ground_dir, config=load_opts)
    loaded_n = NavigationDecoder.from_checkpoint(nav_dir, config=load_opts)

    imgs = torch.rand(3, 3, 32, 32, generator=torch.Generator().manual_seed(99))
    cfg = InferenceConfig(backend="exact_eager", compute_dtype=torch.float32, quantize="off")
    with (
        model_ref.build_memory(imgs, config=cfg) as ref_mem,
        loaded_m.build_memory(imgs, config=cfg) as mem,
    ):
        g_ref = geom_ref.decode(ref_mem)
        g_got = loaded_g.decode(mem)
        torch.testing.assert_close(g_got.points, g_ref.points, atol=1e-4, rtol=1e-4)

        t_ref = track_points(ref_mem, [[3.0, 4.0]], tracker=track_ref, geometry=geom_ref)
        t_got = track_points(mem, [[3.0, 4.0]], tracker=loaded_t, geometry=loaded_g)
        torch.testing.assert_close(t_got.points, t_ref.points, atol=1e-4, rtol=1e-4)

        l_ref = ground_ref.decode(ref_mem, "the red chair", points=g_ref.to_memor_coordinate())
        l_got = loaded_l.decode(mem, "the red chair", points=g_got.to_memor_coordinate())
        torch.testing.assert_close(l_got.logits, l_ref.logits, atol=1e-4, rtol=1e-4)

        n_ref = navigate_scene(
            ref_mem, navigator=nav_ref, geometry=geom_ref, goal=[1.0, 0.0, 2.0], seed=5
        )
        n_got = navigate_scene(
            mem, navigator=loaded_n, geometry=loaded_g, goal=[1.0, 0.0, 2.0], seed=5
        )
        torch.testing.assert_close(n_got.trajectories, n_ref.trajectories, atol=1e-4, rtol=1e-4)

    # Unload and reload each optional decoder independently!
    loaded_t.unload()
    loaded_l.unload()
    loaded_n.unload()
    assert not loaded_t.is_loaded and not loaded_l.is_loaded and not loaded_n.is_loaded
    loaded_t.reload()
    loaded_l.reload()
    loaded_n.reload()
    assert loaded_t.is_loaded and loaded_l.is_loaded and loaded_n.is_loaded


@pytest.mark.cuda
def test_decoupled_multi_head_w8a16_kv8_decodes_all_cuda() -> None:
    """On CUDA W8A16+KV8, trunk and Geometry/4D/Grounding/Nav quantize and decode cleanly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from memor import navigate_scene, track_points

    model, geometry, tracker, grounder, nav = _make_decoupled_tiny_suite()
    model.to("cuda")
    geometry.to("cuda")
    tracker.to("cuda")
    grounder.to("cuda")
    nav.to("cuda")

    imgs = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(7))
    cfg = InferenceConfig(
        backend="accelerated_w8a16_kv8",
        compute_dtype=torch.bfloat16,
        quantize="auto",
    )
    with model.build_memory(imgs, config=cfg) as mem:
        tracker.fold_weights_().quantize_w8a16_()
        grounder.fold_weights_().quantize_w8a16_()
        nav.fold_weights_().quantize_w8a16_()

        assert has_w8a16_weights(model)
        assert tracker.track_decoder is not None and has_w8a16_weights(tracker.track_decoder)
        assert grounder.grounding_head is not None and has_w8a16_weights(grounder.grounding_head)
        assert nav.head is not None and has_w8a16_weights(nav.head)

        geom = geometry.decode(mem)
        assert geometry.is_quantized
        tracks = track_points(mem, [[5.0, 6.0]], tracker=tracker, geometry=geometry)
        grounding = grounder.decode(mem, "the red chair", points=geom.to_memor_coordinate())
        nav_out = navigate_scene(
            mem, navigator=nav, geometry=geometry, goal=[0.5, 0.0, 1.0], seed=1
        )
        assert torch.isfinite(geom.points).all()
        assert torch.isfinite(tracks.points).all()
        assert grounding.valid_mask is not None
        assert torch.isfinite(grounding.scores[grounding.valid_mask]).all()
        assert torch.isfinite(nav_out.trajectories).all()
