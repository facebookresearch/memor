# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for decoupled 3D referring language grounding (:class:`GroundingDecoder`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from memor import (
    GeometryDecoder,
    GroundingConfig,
    GroundingDecoder,
    GroundingPrediction,
    Memor,
    has_w8a16_weights,
)
from memor.models.folding import fold_grounding_head, fold_model_weights
from memor.models.grounding import GroundingHead
from memor.models.grounding_text import (
    GROUNDING_VOCAB_METADATA_KEY,
    BertWordPieceTokenizer,
)
from tests.conftest import (
    load_convert_checkpoint_module,
    make_tiny_config,
    make_tiny_model_and_geometry,
    save_standalone_checkpoint,
)

_MINI_VOCAB_LINES = [
    "[PAD]",
    *[f"[unused{i}]" for i in range(1, 100)],
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "the",
    "right",
    "##most",
    "monitor",
    "door",
    "red",
    "table",
    "cafe",
    "furthest",
    "from",
    "left",
    "chair",
    ",",
    ".",
    "-",
    "中",
    "文",
]
_MINI_VOCAB_TEXT = "\n".join(_MINI_VOCAB_LINES) + "\n"


def _make_tiny_grounding_config(
    *, camera_encoding: str = "rotation_translation"
) -> GroundingConfig:
    return GroundingConfig(
        dim=64,
        depth=2,
        num_heads=4,
        mlp_ratio=3.0,
        qkv_bias=False,
        layer_scale_init=0.2,
        norm_eps=1e-5,
        qk_norm=True,
        qk_norm_eps=1e-6,
        camera_encoding=camera_encoding,  # type: ignore[arg-type]
        text_dim=32,
        text_vocab_size=len(_MINI_VOCAB_LINES),
        text_type_vocab_size=2,
        text_num_layers=2,
        text_num_heads=4,
        text_intermediate_size=64,
        text_layer_norm_eps=1e-12,
        text_max_length=64,
    )


def _make_tiny_grounding_bundle(
    seed: int = 7,
    *,
    camera_encoding: str = "rotation_translation",
) -> tuple[Memor, GeometryDecoder, GroundingDecoder]:
    gcfg = _make_tiny_grounding_config(camera_encoding=camera_encoding)
    cfg = make_tiny_config(grounding=gcfg)
    model, geometry = make_tiny_model_and_geometry(seed=seed, config=cfg)
    torch.manual_seed(seed + 70)
    head = GroundingHead(gcfg)
    head.text_encoder.set_tokenizer(BertWordPieceTokenizer.from_vocab_text(_MINI_VOCAB_TEXT))
    head.eval().requires_grad_(False)
    grounder = GroundingDecoder(head)
    return model, geometry, grounder


def _save_grounding_checkpoint(
    model: Memor,
    geometry: GeometryDecoder,
    grounder: GroundingDecoder,
    directory: Path,
    *,
    write_config: bool = True,
    embed_vocab: bool = True,
) -> Path:
    assert grounder.grounding_head is not None
    extra = {f"grounding_head.{k}": v for k, v in grounder.grounding_head.state_dict().items()}
    metadata = {GROUNDING_VOCAB_METADATA_KEY: _MINI_VOCAB_TEXT} if embed_vocab else None
    weights_path = save_standalone_checkpoint(
        model,
        directory,
        geometry=geometry,
        extra_state=extra,
        metadata=metadata,
        write_config=write_config,
    )
    if not embed_vocab:
        (directory / "vocab.txt").write_text(_MINI_VOCAB_TEXT, encoding="utf-8")
    return weights_path


def test_bert_wordpiece_tokenizer_basics() -> None:
    tok = BertWordPieceTokenizer.from_vocab_text(_MINI_VOCAB_TEXT)
    assert tok.tokenize("The Rightmost café-table, 中文 xyz!") == [
        "the",
        "right",
        "##most",
        "cafe",
        "-",
        "table",
        ",",
        "中",
        "文",
        "[UNK]",
        "[UNK]",
    ]
    ids, mask, lengths = tok.encode_batch(["the door", "the rightmost monitor"], max_length=16)
    assert lengths == [4, 6]
    assert ids.shape == (2, 6)
    assert mask.tolist() == [
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
    ]
    assert ids[0, 0].item() == tok.cls_token_id
    assert ids[0, 3].item() == tok.sep_token_id
    assert ids[0, 4:].tolist() == [tok.pad_token_id, tok.pad_token_id]

    trunc = tok.encode("the rightmost monitor from the red table", max_length=5)
    assert len(trunc) == 5 and trunc[0] == tok.cls_token_id and trunc[-1] == tok.sep_token_id


def test_grounding_load_unload_reload_and_zero_geometry_requirement(tmp_path: Path) -> None:
    model_ref, geom_ref, grounder_ref = _make_tiny_grounding_bundle(seed=13)
    ckpt_path = _save_grounding_checkpoint(
        model_ref, geom_ref, grounder_ref, tmp_path / "ckpt_with_cfg"
    )
    ckpt_no_cfg = _save_grounding_checkpoint(
        model_ref,
        geom_ref,
        grounder_ref,
        tmp_path / "ckpt_no_cfg",
        write_config=False,
        embed_vocab=False,
    )

    gen = torch.Generator().manual_seed(101)
    images = torch.rand(2, 3, 32, 32, generator=gen)
    prompts = ["the rightmost monitor", "the door"]

    with model_ref.build_memory(images, backend="exact_eager", routing="dense") as eager_mem:
        geom = geom_ref.decode(eager_mem)
        geom_m = geom.to_memor_coordinate()
        ref = grounder_ref.decode(
            eager_mem, prompts, points=geom_m, camera_pose=geom_m.camera_to_world[0]
        )

    for path, explicit_cfg in ((ckpt_path, None), (ckpt_no_cfg, make_tiny_config())):
        loaded_m = Memor.from_checkpoint(path, model_config=explicit_cfg, device="cpu")
        loaded_g = GeometryDecoder.from_checkpoint(path, model_config=explicit_cfg, device="cpu")
        # GroundingDecoder is completely standalone — zero Memor or GeometryDecoder reference!
        loaded_grounder = GroundingDecoder.from_checkpoint(
            path,
            grounding_config=(_make_tiny_grounding_config() if explicit_cfg is not None else None),
            device="cpu",
        )
        assert loaded_grounder.is_loaded is True

        with loaded_m.build_memory(images, backend="exact_eager", routing="dense") as mem:
            geom_loaded = loaded_g.decode(mem)
            geom_loaded_m = geom_loaded.to_memor_coordinate()

            # Passing view-0 GeometryPrediction directly fails loudly.
            with pytest.raises(ValueError, match="to_memor_coordinate"):
                loaded_grounder.decode(mem, prompts, points=geom_loaded)

            # Works standalone with Memor-coordinate GeometryPrediction + camera pose.
            pred = loaded_grounder.decode(
                mem,
                prompts,
                points=geom_loaded_m,
                camera_pose=geom_loaded_m.camera_to_world[0],
            )
            assert pred.prompts == tuple(prompts)
            assert pred.logits.shape == (2, 32, 32, 2)
            assert pred.scores.shape == (2, 32, 32, 2)
            torch.testing.assert_close(pred.logits, ref.logits, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(pred.scores, ref.scores, atol=1e-6, rtol=1e-6)

            # Unload frees the head; next decode() reloads identically from checkpoint!
            loaded_grounder.unload()
            assert loaded_grounder.is_loaded is False
            pred2 = loaded_grounder.decode(
                mem,
                prompts,
                points=geom_loaded_m,
                camera_pose=geom_loaded_m.camera_to_world[0],
            )
            assert loaded_grounder.is_loaded is True
            torch.testing.assert_close(pred2.logits, ref.logits, atol=1e-6, rtol=1e-6)


def test_resident_vs_low_vram_ephemeral_kv_parity() -> None:
    from memor import ground_scene

    model, geom, grounder = _make_tiny_grounding_bundle(seed=21)
    images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(22))
    prompts = ["the door", "the rightmost monitor from the red table"]

    with model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        pts = torch.randn(37, 3, generator=torch.Generator().manual_seed(23))
        # Path 1: all 2 layers resident ephemerally
        pred_all = ground_scene(
            mem,
            prompts,
            grounder=grounder,
            geometry=geom,
            points=pts,
            points_frame="memor",
            camera_index=1,
            point_batch_size=13,
            prompt_batch_size=2,
            max_ephemeral_kv_bytes=1 << 30,
        )
        # Path 2a: strictly 1 layer resident at a time
        one_layer_bytes = 2 * mem.total_memory_tokens * model.config.embed_dim * 4
        pred_one_layer = ground_scene(
            mem,
            prompts,
            grounder=grounder,
            geometry=geom,
            points=pts,
            points_frame="memor",
            camera_index=1,
            point_batch_size=13,
            prompt_batch_size=2,
            max_ephemeral_kv_bytes=one_layer_bytes,
        )
        # Path 2b: chunk-streamed memory projection (budget = 0)
        pred_streamed = ground_scene(
            mem,
            prompts,
            grounder=grounder,
            geometry=geom,
            points=pts,
            points_frame="memor",
            camera_index=1,
            point_batch_size=13,
            prompt_batch_size=1,
            max_ephemeral_kv_bytes=0,
        )
        torch.testing.assert_close(pred_one_layer.logits, pred_all.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pred_streamed.logits, pred_all.logits, atol=1e-5, rtol=1e-5)


def test_grounding_all_four_backends_bidir_extend_and_no_persistent_kv(tmp_path: Path) -> None:
    from memor import ground_scene

    base_model, base_geom, base_grounder = _make_tiny_grounding_bundle(seed=31)
    ckpt_path = _save_grounding_checkpoint(
        base_model, base_geom, base_grounder, tmp_path / "ckpt_4b"
    )
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(32))
    prompts = ["the red table", "the door"]
    pts = torch.randn(19, 3, generator=torch.Generator().manual_seed(33))

    bidir_logits: dict[str, torch.Tensor] = {}
    ext_logits: dict[str, torch.Tensor] = {}

    for backend in ("exact_eager", "exact_optimized", "accelerated", "accelerated_w8a16_kv8"):
        load_opts = {"device": "cpu", "backend": backend}
        model = Memor.from_checkpoint(ckpt_path, config=load_opts)
        geom = GeometryDecoder.from_checkpoint(ckpt_path, config=load_opts)
        with model.build_memory(
            images[:2],
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
            embedding_dtype=torch.float32,
        ) as mem:
            grounder = GroundingDecoder.from_checkpoint(ckpt_path, config=load_opts)
            stats_before = mem.backend_stats()
            pred = ground_scene(
                mem,
                prompts,
                grounder=grounder,
                geometry=geom,
                points=pts,
                points_frame="memor",
                camera_index=0,
                point_batch_size=7,
            )
            assert grounder.grounding_head is not None
            assert has_w8a16_weights(grounder.grounding_head) is (
                backend == "accelerated_w8a16_kv8"
            )
            # Zero persistent grounding KV added to backend stats or SceneMemory cache.
            assert mem.backend_stats() == stats_before
            assert not hasattr(mem, "_grounding_kv")
            bidir_logits[backend] = pred.logits

            # Extend scene memory causally and re-query (reconstructed from updated raw AAT tokens).
            mem.extend(images[2:])
            pred_ext = ground_scene(
                mem,
                prompts,
                grounder=grounder,
                geometry=geom,
                points=pts,
                points_frame="memor",
                camera_index=3,
                point_batch_size=7,
            )
            assert torch.isfinite(pred_ext.logits).all()
            ext_logits[backend] = pred_ext.logits

    for backend in ("exact_optimized", "accelerated"):
        torch.testing.assert_close(
            bidir_logits[backend], bidir_logits["exact_eager"], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            ext_logits[backend], ext_logits["exact_eager"], atol=1e-4, rtol=1e-4
        )
    # W8A16 stays close to FP32 reference.
    assert (bidir_logits["accelerated_w8a16_kv8"] - bidir_logits["exact_eager"]).abs().max() < 0.1
    assert (ext_logits["accelerated_w8a16_kv8"] - ext_logits["exact_eager"]).abs().max() < 0.1


def test_grounding_coordinate_frame_camera_modes_and_export(tmp_path: Path) -> None:
    model, geometry, grounder = _make_tiny_grounding_bundle(seed=41)
    images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(42))
    prompts = ["the rightmost monitor", "the door"]

    with model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        geom_rel = geometry.decode(mem, relative_to_first_view=True)
        geom_nat = geometry.decode(mem, relative_to_first_view=False)
        geom_uptoscale = geometry.decode(mem, metric=False, relative_to_first_view=True)
        poses_rel = geometry.decode_poses(mem, relative_to_first_view=True)
        poses_nat = geometry.decode_poses(mem, relative_to_first_view=False)

        assert geom_rel.first_view_to_memor is not None
        assert poses_rel.first_view_to_memor is not None

        # Passing view-0 or up-to-scale GeometryPrediction directly raises ValueError.
        with pytest.raises(ValueError, match="to_memor_coordinate"):
            grounder.decode(mem, prompts, points=geom_rel)
        with pytest.raises(ValueError, match="to_memor_coordinate"):
            grounder.decode(mem, prompts, points=geom_uptoscale)

        # geom.to_memor_coordinate() & geometry.to_memor_coordinate() match native geometry exactly.
        geom_converted = geom_rel.to_memor_coordinate()
        geom_from_uptoscale = geometry.to_memor_coordinate(mem, geom_uptoscale)
        poses_converted = poses_rel.to_memor_coordinate()
        assert geom_converted.relative_to_first_view is False and geom_converted.metric is True
        torch.testing.assert_close(geom_converted.points, geom_nat.points, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            geom_converted.camera_to_world, geom_nat.camera_to_world, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            geom_from_uptoscale.points, geom_nat.points, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            poses_converted.camera_to_world, poses_nat.camera_to_world, atol=1e-5, rtol=1e-5
        )

        # Raw points & SE(3) poses converted via to_memor_coordinate().
        pts_from_geom = geom_rel.to_memor_coordinate(geom_rel.points)
        cam_from_geom = geom_rel.to_memor_coordinate(geom_rel.camera_to_world[1])
        pts_from_dec = geometry.to_memor_coordinate(mem, geom_rel.points)
        pts_from_upto = geometry.to_memor_coordinate(mem, geom_uptoscale.points, metric=False)
        torch.testing.assert_close(pts_from_geom, geom_nat.points, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pts_from_dec, geom_nat.points, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pts_from_upto, geom_nat.points, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cam_from_geom, geom_nat.camera_to_world[1], atol=1e-5, rtol=1e-5)

        pred_rel = grounder.decode(
            mem,
            prompts,
            points=pts_from_geom,
            camera_pose=cam_from_geom,
        )
        pred_nat = grounder.decode(
            mem,
            prompts,
            points=geom_nat,
            camera_pose=geom_nat.camera_to_world[1],
        )
        torch.testing.assert_close(pred_rel.logits, pred_nat.logits, atol=1e-5, rtol=1e-5)

        # camera_index=0 is a real conditioning camera (differs from camera_index=None).
        from memor import ground_scene

        pred_cam0 = ground_scene(
            mem,
            prompts,
            grounder=grounder,
            geometry=geometry,
            points=geom_nat.points[:1],
            points_frame="memor",
            camera_index=0,
        )
        pred_nocam = grounder.decode(mem, prompts, points=geom_nat.points[:1])
        pred_rot = ground_scene(
            mem,
            prompts,
            grounder=grounder,
            geometry=geometry,
            points=geom_nat.points[:1],
            points_frame="memor",
            camera_index=0,
            use_translation=False,
        )
        assert not torch.allclose(pred_cam0.logits, pred_nocam.logits)
        assert not torch.allclose(pred_cam0.logits, pred_rot.logits)

        # Per-prompt explicit 7D camera poses.
        per_prompt_7d = torch.cat((poses_nat.translation, poses_nat.quaternion), dim=-1)
        pred_per_prompt = grounder.decode(
            mem,
            prompts,
            points=geom_nat.points[0, :4, :4],
            camera_pose=per_prompt_7d,
        )
        assert isinstance(pred_per_prompt, GroundingPrediction)
        assert pred_per_prompt.logits.shape == (4, 4, 2)

        # points=None in ground_scene decodes dense geometry (with optional view_indices).
        pred_auto = ground_scene(mem, "the door", grounder=grounder, geometry=geometry)
        assert pred_auto.logits.shape == (2, 32, 32, 1)
        assert pred_auto.valid_mask is not None and pred_auto.valid_mask.shape == (2, 32, 32)
        pred_sub = ground_scene(
            mem, "the door", grounder=grounder, geometry=geometry, view_indices=[1]
        )
        assert pred_sub.logits.shape == (1, 32, 32, 1)
        torch.testing.assert_close(pred_sub.logits[0], pred_auto.logits[1], atol=1e-5, rtol=1e-5)

        # Non-finite points yield NaN logits/scores while finite rows stay valid.
        pts_nan = torch.tensor([[0.1, 0.2, 1.0], [float("nan"), 0.0, 1.0], [0.3, -0.1, 2.0]])
        pred_nan = grounder.decode(mem, "the door", points=pts_nan)
        assert pred_nan.valid_mask is not None
        assert pred_nan.valid_mask.tolist() == [True, False, True]
        assert torch.isfinite(pred_nan.logits[0]).all() and torch.isfinite(pred_nan.logits[2]).all()
        assert torch.isnan(pred_nan.logits[1]).all() and torch.isnan(pred_nan.scores[1]).all()

        # .to_numpy() saves cleanly with allow_pickle=False.
        npz_path = tmp_path / "grounding.npz"
        np.savez(npz_path, **pred_cam0.to_numpy())
        loaded_npz = np.load(npz_path, allow_pickle=False)
        assert loaded_npz["logits"].shape == (1, 32, 32, 2)


def test_grounding_weight_folding_parity() -> None:
    from memor import ground_scene

    model_ref, geom_ref, grounder_ref = _make_tiny_grounding_bundle(seed=51)
    model_folded, geom_folded, grounder_folded = _make_tiny_grounding_bundle(seed=51)
    assert fold_model_weights(model_folded) > 0
    assert geom_folded.fold_weights_() > 0
    assert grounder_folded.grounding_head is not None
    assert fold_grounding_head(grounder_folded.grounding_head) > 0
    assert grounder_folded.grounding_head.layer_scale_folded is True
    assert all(exp.norm_folded for exp in grounder_folded.grounding_head.kv_exporters)

    images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(52))
    pts = torch.randn(15, 3, generator=torch.Generator().manual_seed(53))
    with (
        model_ref.build_memory(images, backend="exact_eager", routing="dense") as mem_ref,
        model_folded.build_memory(images, backend="exact_eager", routing="dense") as mem_fold,
    ):
        p_ref = ground_scene(
            mem_ref,
            ["the door", "the red table"],
            grounder=grounder_ref,
            geometry=geom_ref,
            points=pts,
            points_frame="memor",
            camera_index=0,
        )
        p_fold = ground_scene(
            mem_fold,
            ["the door", "the red table"],
            grounder=grounder_folded,
            geometry=geom_folded,
            points=pts,
            points_frame="memor",
            camera_index=0,
        )
        torch.testing.assert_close(p_fold.logits, p_ref.logits, atol=1e-5, rtol=1e-5)


def _standalone_to_training_state_dict(
    model: Memor,
    geometry: GeometryDecoder,
    grounder: GroundingDecoder,
    *,
    relocated_grounding: bool,
) -> dict[str, torch.Tensor]:
    """Synthesize an upstream Memor + grounding training state dict from a tiny bundle."""
    assert grounder.grounding_head is not None
    src = {
        **model.state_dict(),
        **geometry.state_dict(),
        **{f"grounding_head.{k}": v for k, v in grounder.grounding_head.state_dict().items()},
    }
    cfg = model.config
    out: dict[str, torch.Tensor] = {}

    # 1. Encoder
    out["encoder.model.cls_token"] = src["encoder.cls_token"]
    if cfg.num_storage_tokens > 0:
        out["encoder.model.storage_tokens"] = src["encoder.storage_tokens"]
    out["encoder.model.patch_embed.proj.weight"] = src["encoder.patch_embed.proj.weight"]
    out["encoder.model.patch_embed.proj.bias"] = src["encoder.patch_embed.proj.bias"]
    out["encoder.model.rope_embed.periods"] = src["encoder.rope_periods"]
    for key, val in src.items():
        if key.startswith("encoder.blocks."):
            out["encoder.model." + key.removeprefix("encoder.")] = val

    # 2. Consolidator (compiled packed AAT exporter)
    aat_p = "info_sharing.reencoding_transformer."
    out[f"{aat_p}rope_periods"] = src["consolidator.rope_periods"]
    for key, val in src.items():
        if key.startswith("consolidator.blocks."):
            out[f"{aat_p}self_attention_blocks." + key.removeprefix("consolidator.blocks.")] = val
        elif key.startswith("consolidator.kv_exporter."):
            out[f"{aat_p}kv_exporter." + key.removeprefix("consolidator.kv_exporter.")] = val

    # 3. Shared VCT KV Exporter
    vct_p = "monocular_decoder.info_sharing.kv_exporters.layer_0."
    for key, val in src.items():
        if key.startswith("vct_kv_exporter."):
            out[vct_p + key.removeprefix("vct_kv_exporter.")] = val

    # 4. Decoders
    for dst_head, src_head in (
        ("monocular_decoder", "pointmap_decoder"),
        ("pose_decoder", "pose_decoder"),
        ("scale_decoder", "scale_decoder"),
    ):
        for key, val in src.items():
            if key.startswith(f"{src_head}.blocks."):
                rest = key.removeprefix(f"{src_head}.blocks.")
                out[f"{dst_head}.info_sharing.multi_view_branches.0.{rest}"] = val
            elif key in (f"{src_head}.norm.weight", f"{src_head}.norm.bias"):
                out[f"{dst_head}.info_sharing." + key.removeprefix(f"{src_head}.")] = val
    out["monocular_decoder.output_head.0.linear.weight"] = src["pointmap_decoder.head.weight"]
    out["monocular_decoder.output_head.0.linear.bias"] = src["pointmap_decoder.head.bias"]
    for key, val in src.items():
        if key.startswith("pose_decoder.camera_head.") or key.startswith("scale_decoder.mlp."):
            out[key] = val
    out["scale_decoder.scale_token"] = src["scale_decoder.scale_token"]

    # 5. Grounding head
    assert cfg.grounding is not None
    out["grounding_decoder.language.norm.weight"] = torch.ones(cfg.embed_dim)
    out["grounding_decoder.language.norm.bias"] = torch.zeros(cfg.embed_dim)
    out["grounding_decoder.points.norm.weight"] = src["grounding_head.points_norm.weight"]
    out["grounding_decoder.points.norm.bias"] = src["grounding_head.points_norm.bias"]
    for suffix in (
        "text_projection.weight",
        "text_projection.bias",
        "readout.weight",
        "readout.bias",
        "point_projection.0.weight",
        "point_projection.0.bias",
        "point_projection.2.weight",
        "point_projection.2.bias",
        "rotation_projection.0.weight",
        "rotation_projection.0.bias",
        "rotation_projection.2.weight",
        "rotation_projection.2.bias",
        "translation_projection.0.weight",
        "translation_projection.0.bias",
        "translation_projection.2.weight",
        "translation_projection.2.bias",
    ):
        out[f"grounding_decoder.{suffix}"] = src[f"grounding_head.{suffix}"]

    text_dst_prefix = (
        "grounding_decoder.text_encoder.transformer."
        if relocated_grounding
        else "text_encoder.transformer."
    )
    for key, val in src.items():
        if key.startswith("grounding_head.text_encoder."):
            out[text_dst_prefix + key.removeprefix("grounding_head.text_encoder.")] = val

    for layer in range(cfg.grounding.depth):
        if relocated_grounding:
            for key, val in src.items():
                if key.startswith(f"grounding_head.kv_exporters.{layer}."):
                    rest = key.removeprefix(f"grounding_head.kv_exporters.{layer}.")
                    out[f"grounding_decoder.layers.{layer}.exporter.{rest}"] = val
                elif key.startswith(f"grounding_head.language_blocks.{layer}."):
                    rest = key.removeprefix(f"grounding_head.language_blocks.{layer}.")
                    out[f"grounding_decoder.layers.{layer}.language.{rest}"] = val
                elif key.startswith(f"grounding_head.point_blocks.{layer}."):
                    rest = key.removeprefix(f"grounding_head.point_blocks.{layer}.")
                    out[f"grounding_decoder.layers.{layer}.points.{rest}"] = val
        else:
            for key, val in src.items():
                if key.startswith(f"grounding_head.kv_exporters.{layer}."):
                    rest = key.removeprefix(f"grounding_head.kv_exporters.{layer}.")
                    if rest.startswith("norm_y."):
                        out[f"grounding_decoder.language.multi_view_branches.0.{layer}.{rest}"] = (
                            val
                        )
                    else:
                        out[
                            f"grounding_decoder.language.multi_view_branches.0.{layer}.cross_attn.{rest}"
                        ] = val
                elif key.startswith(f"grounding_head.language_blocks.{layer}."):
                    rest = key.removeprefix(f"grounding_head.language_blocks.{layer}.")
                    out[f"grounding_decoder.language.multi_view_branches.0.{layer}.{rest}"] = val
                elif key.startswith(f"grounding_head.point_blocks.{layer}."):
                    rest = key.removeprefix(f"grounding_head.point_blocks.{layer}.")
                    out[f"grounding_decoder.points.multi_view_branches.0.{layer}.{rest}"] = val
    return out


@pytest.mark.parametrize("relocated_grounding", [True, False])
def test_convert_checkpoint_with_grounding(tmp_path: Path, relocated_grounding: bool) -> None:
    converter = load_convert_checkpoint_module()
    ref_model, ref_geom, ref_grounder = _make_tiny_grounding_bundle(seed=61)
    train_sd = _standalone_to_training_state_dict(
        ref_model, ref_geom, ref_grounder, relocated_grounding=relocated_grounding
    )
    pth_path = tmp_path / f"train_reloc_{int(relocated_grounding)}.pth"
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text(_MINI_VOCAB_TEXT, encoding="utf-8")
    torch.save({"model": train_sd}, pth_path)

    out_dir = tmp_path / f"converted_{int(relocated_grounding)}"
    weights_path, config_path = converter.convert_checkpoint_file(
        pth_path,
        out_dir,
        grounding_vocab_path=vocab_path,
    )
    assert weights_path.is_file() and config_path.is_file()

    loaded_m = Memor.from_checkpoint(weights_path, device="cpu")
    loaded_g = GeometryDecoder.from_checkpoint(weights_path, device="cpu")
    loaded_grounder = GroundingDecoder.from_checkpoint(weights_path, device="cpu")

    images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(62))
    pts = torch.randn(11, 3, generator=torch.Generator().manual_seed(63))
    from memor import ground_scene

    with (
        ref_model.build_memory(images, backend="exact_eager", routing="dense") as mem_ref,
        loaded_m.build_memory(images, backend="exact_eager", routing="dense") as mem_new,
    ):
        p_ref = ground_scene(
            mem_ref,
            ["the door", "the rightmost monitor"],
            grounder=ref_grounder,
            geometry=ref_geom,
            points=pts,
            points_frame="memor",
            camera_index=1,
        )
        p_new = ground_scene(
            mem_new,
            ["the door", "the rightmost monitor"],
            grounder=loaded_grounder,
            geometry=loaded_g,
            points=pts,
            points_frame="memor",
            camera_index=1,
        )
        torch.testing.assert_close(p_new.logits, p_ref.logits, atol=1e-6, rtol=1e-6)


def test_arbitrary_camera_grounding_and_coordinate_converters() -> None:
    """Verify freespace cameras, bidirectional converters, and ground_scene frame parity."""
    from memor import (
        convert_camera_pose_frame,
        ground_scene,
        look_at_camera_to_world,
        pose_matrix_to_7d,
    )
    from memor.utils.geometry import pose_7d_to_matrix

    # 1. look_at_camera_to_world builds proper right-handed OpenCV c2w (+X right, +Y down, +Z fwd).
    cam_id = look_at_camera_to_world([0.0, 0.0, 0.0], [0.0, 0.0, 2.0], up=[0.0, -1.0, 0.0])
    torch.testing.assert_close(cam_id, torch.eye(4), atol=1e-6, rtol=1e-6)

    cams_batch = look_at_camera_to_world(
        [[1.0, -0.5, 0.0], [-1.0, -0.5, 2.0]],
        [[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]],
        up=[0.0, -1.0, 0.0],
    )
    assert cams_batch.shape == (2, 4, 4)
    dets = torch.linalg.det(cams_batch[:, :3, :3])
    torch.testing.assert_close(dets, torch.ones(2), atol=1e-6, rtol=1e-6)
    p7 = pose_matrix_to_7d(cams_batch)
    assert p7.shape == (2, 7)
    torch.testing.assert_close(pose_7d_to_matrix(p7), cams_batch, atol=1e-5, rtol=1e-5)

    # 2. Bidirectional GeometryDecoder converters & ground_scene arbitrary camera frames.
    model, geometry, grounder = _make_tiny_grounding_bundle(seed=77)
    images = torch.rand(3, 3, 32, 32, generator=torch.Generator().manual_seed(78))

    with model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        geom_v0 = geometry.decode(mem, metric=True, relative_to_first_view=True)
        geom_memor = geom_v0.to_memor_coordinate()
        poses_v0 = geometry.decode_poses(mem, metric=True, relative_to_first_view=True)
        poses_memor = geometry.decode_poses(mem, metric=True, relative_to_first_view=False)
        anchor = geometry.first_view_to_memor(mem, metric=True)
        assert geom_v0.first_view_to_memor is not None
        torch.testing.assert_close(anchor, geom_v0.first_view_to_memor, atol=1e-6, rtol=1e-6)

        # Round-trip (4, 4), (7,), (3,), PosePrediction, and GeometryPrediction.
        c2w_m = geometry.to_memor_coordinate(mem, poses_v0.camera_to_world)
        torch.testing.assert_close(c2w_m, poses_memor.camera_to_world, atol=1e-5, rtol=1e-5)
        c2w_back = geometry.from_memor_coordinate(mem, c2w_m)
        torch.testing.assert_close(c2w_back, poses_v0.camera_to_world, atol=1e-5, rtol=1e-5)

        p7_v0 = pose_matrix_to_7d(poses_v0.camera_to_world)
        p7_m = geometry.to_memor_coordinate(mem, p7_v0)
        torch.testing.assert_close(
            pose_7d_to_matrix(p7_m), poses_memor.camera_to_world, atol=1e-5, rtol=1e-5
        )
        p7_back = geometry.from_memor_coordinate(mem, p7_m)
        torch.testing.assert_close(
            pose_7d_to_matrix(p7_back), poses_v0.camera_to_world, atol=1e-5, rtol=1e-5
        )

        pts_back = geometry.from_memor_coordinate(mem, geom_memor.points)
        torch.testing.assert_close(pts_back, geom_v0.points, atol=1e-5, rtol=1e-5)

        pose_pred_back = geometry.from_memor_coordinate(mem, poses_memor)
        torch.testing.assert_close(
            pose_pred_back.camera_to_world, poses_v0.camera_to_world, atol=1e-5, rtol=1e-5
        )
        geom_pred_back = geometry.from_memor_coordinate(mem, geom_memor)
        torch.testing.assert_close(geom_pred_back.points, geom_v0.points, atol=1e-5, rtol=1e-5)

        # Sim(3) convert_camera_pose_frame matches manual transform.
        sim3_m = convert_camera_pose_frame(poses_v0.camera_to_world[2], anchor, scale=1.0)
        torch.testing.assert_close(sim3_m, poses_memor.camera_to_world[2], atol=1e-5, rtol=1e-5)

        # 3. Exact grounding parity across ALL ways of supplying view 2's camera pose:
        pts_v0 = geom_v0.points.reshape(-1, 3)[:25]
        pts_m = geom_memor.points.reshape(-1, 3)[:25]
        pose_v0_single = geometry.decode_poses(mem, [2], metric=True, relative_to_first_view=True)

        g_idx = ground_scene(
            mem,
            "the red chair",
            grounder=grounder,
            geometry=geometry,
            points=pts_m,
            points_frame="memor",
            camera_index=2,
        )
        g_v0_mat = ground_scene(
            mem,
            "the red chair",
            grounder=grounder,
            geometry=geometry,
            points=pts_m,
            points_frame="memor",
            camera_pose=poses_v0.camera_to_world[2],
            camera_pose_frame="first_view",
        )
        g_v0_pred = ground_scene(
            mem,
            "the red chair",
            grounder=grounder,
            geometry=geometry,
            points=pts_m,
            points_frame="memor",
            camera_pose=pose_v0_single,
        )
        g_mem_direct = grounder.decode(
            mem,
            "the red chair",
            points=pts_m,
            camera_pose=poses_memor.camera_to_world[2],
        )
        g_both_v0 = ground_scene(
            mem,
            "the red chair",
            grounder=grounder,
            geometry=geometry,
            points=pts_v0,
            points_frame="first_view",
            camera_pose=poses_v0.camera_to_world[2],
            camera_pose_frame="first_view",
        )
        for other in (g_v0_mat, g_v0_pred, g_mem_direct, g_both_v0):
            assert g_idx.camera_pose is not None and other.camera_pose is not None
            torch.testing.assert_close(other.camera_pose, g_idx.camera_pose, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(other.logits, g_idx.logits, atol=1e-5, rtol=1e-5)

        # 4. Two distinct freespace virtual cameras in view-0 coordinates produce distinct poses
        #    and distinct grounding logits.
        cam_left_v0 = look_at_camera_to_world([-1.5, -0.3, 1.0], [0.0, 0.0, 2.5])
        cam_right_v0 = look_at_camera_to_world([1.5, -0.3, 1.0], [0.0, 0.0, 2.5])
        expected_left = pose_matrix_to_7d(anchor @ cam_left_v0).unsqueeze(0)
        g_left = ground_scene(
            mem,
            "the red chair",
            grounder=grounder,
            geometry=geometry,
            points=geom_v0,
            camera_pose=cam_left_v0,
            camera_pose_frame="first_view",
        )
        g_right = ground_scene(
            mem,
            "the red chair",
            grounder=grounder,
            geometry=geometry,
            points=geom_v0,
            camera_pose=cam_right_v0,
            camera_pose_frame="first_view",
        )
        assert g_left.camera_pose is not None and g_right.camera_pose is not None
        torch.testing.assert_close(g_left.camera_pose, expected_left, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(g_left.camera_pose, g_right.camera_pose)
        assert not torch.allclose(
            g_left.logits[g_left.valid_mask], g_right.logits[g_right.valid_mask]
        )
