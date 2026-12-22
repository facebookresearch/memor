# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint loading, MemorInference, and EXIF-aware image loading tests.

Summary of tests in this file:
- test_from_checkpoint_strict_fold_and_compute_dtype: verifies strict loading
  from ``.safetensors`` (explicit config, dict config, auto-discovered sibling
  ``config.json``), ``fold_weights=True``, ``store_weights_in_compute_dtype=True``,
  pre-folded checkpoint loading (materialized exporter biases), pre-cast BF16
  checkpoint loading, mismatched ``compute_dtype`` rejection, and
  ``fold_weights=True`` refusal on pre-rounded weights.
- test_from_checkpoint_rejects_invalid_and_partial_files: rejects ``.pth`` /
  ``.pt`` pickle files and garbage bytes with ``ValueError``, and rejects
  safetensors missing keys with ``RuntimeError``.
- test_from_pretrained_local_and_mocked_hub: verifies ``Memor.from_pretrained``
  and ``MemorInference.from_pretrained`` across local directory, local file,
  config overrides, missing file error, and mocked Hugging Face Hub downloads.
- test_memor_inference_runner_matches_model: verifies ``MemorInference``
  ``build_memory`` (plus lazy ``extend()`` and context-manager cleanup) and
  ``reconstruct`` return ``GeometryPrediction`` / ``PosePrediction`` matching
  direct ``Memor`` calls across both ``exact_eager`` and ``exact_optimized``
  backends and custom ``InferenceConfig``.
- test_inference_size_hw_landscape_portrait_and_validation: checks landscape,
  portrait, square, custom ``long_side`` / ``patch_size``, and invalid args.
- test_load_image_sequence_exif_orientation_and_transform: verifies EXIF
  orientation tag 274 transposition (90-degree CW rotation), pixel alignment,
  ``source_hw`` / ``inference_hw``, and ``ImageTransform.source_to_inference``.
- test_load_images_resize_policies_strict_and_stretch: verifies ``"strict"``
  accepts matching aspect ratios (within 1%) and rejects mismatched ones, while
  ``"stretch"`` allows mixed aspect ratios onto the first image's grid.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from memor import (
    GeometryDecoder,
    GeometryPrediction,
    ImageSequence,
    ImageTransform,
    InferenceConfig,
    Memor,
    MemorConfig,
    MemorInference,
    PosePrediction,
    inference_size_hw,
    load_image_sequence,
    load_images,
)
from tests.conftest import make_tiny_model, save_standalone_checkpoint


def _assert_same_state_dict(left: Memor | GeometryDecoder, right: Memor | GeometryDecoder) -> None:
    left_sd = left.state_dict()
    right_sd = right.state_dict()
    assert list(left_sd.keys()) == list(right_sd.keys())
    for key in left_sd:
        assert left_sd[key].dtype == right_sd[key].dtype, key
        assert torch.equal(left_sd[key], right_sd[key]), key


def test_from_checkpoint_strict_fold_and_compute_dtype(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tiny_checkpoint_dir: Path,
    tiny_checkpoint_path: Path,
    tmp_path: Path,
) -> None:
    gen = torch.Generator().manual_seed(90)
    images = torch.rand(3, 3, 32, 32, generator=gen)

    # 1. Auto-discovered sibling config.json, explicit MemorConfig, and dict config.
    loaded_auto = Memor.from_checkpoint(tiny_checkpoint_path, device="cpu")
    loaded_cfg = Memor.from_checkpoint(
        tiny_checkpoint_path, model_config=tiny_model.config, device="cpu"
    )
    loaded_dict = Memor.from_checkpoint(
        tiny_checkpoint_path, model_config=tiny_model.config.to_dict(), device="cpu"
    )
    geom_auto = GeometryDecoder.from_checkpoint(tiny_checkpoint_path, device="cpu")
    _assert_same_state_dict(loaded_auto, tiny_model)
    _assert_same_state_dict(loaded_cfg, tiny_model)
    _assert_same_state_dict(loaded_dict, tiny_model)
    _assert_same_state_dict(geom_auto, tiny_geometry)
    assert not loaded_auto.training

    # 2. fold_weights=True folds in place and matches unfolded output.
    loaded_folded = Memor.from_checkpoint(tiny_checkpoint_path, device="cpu", fold_weights=True)
    geom_folded = GeometryDecoder.from_checkpoint(
        tiny_checkpoint_path, device="cpu", fold_weights=True
    )
    assert loaded_folded.consolidator.layer_scale_folded is True
    assert loaded_folded.consolidator.exporter_norm_folded is True
    assert geom_folded.vct_kv_exporter.norm_folded is True
    ref_geom = tiny_model.reconstruct(images, geometry=tiny_geometry)
    folded_geom = loaded_folded.reconstruct(images, geometry=geom_folded)
    assert isinstance(ref_geom, GeometryPrediction)
    assert isinstance(folded_geom, GeometryPrediction)
    torch.testing.assert_close(
        folded_geom.camera_to_world, ref_geom.camera_to_world, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        folded_geom.local_points, ref_geom.local_points, atol=1e-4, rtol=1e-4
    )

    # 3. Saving and reloading a pre-folded checkpoint materializes exporter biases cleanly.
    folded_dir = tmp_path / "prefolded"
    folded_path = save_standalone_checkpoint(loaded_folded, folded_dir, geometry=geom_folded)
    reloaded_folded = Memor.from_checkpoint(folded_path, device="cpu")
    reloaded_geom_folded = GeometryDecoder.from_checkpoint(folded_path, device="cpu")
    assert reloaded_folded.consolidator.exporter_norm_folded is True
    assert reloaded_geom_folded.vct_kv_exporter.norm_folded is True
    assert reloaded_folded.consolidator.kv_exporter.bias is not None
    assert reloaded_geom_folded.vct_kv_exporter.projk.bias is not None
    _assert_same_state_dict(reloaded_folded, loaded_folded)
    _assert_same_state_dict(reloaded_geom_folded, geom_folded)

    # 4. store_weights_in_compute_dtype=True casts transformer weights on load.
    loaded_bf16 = Memor.from_checkpoint(
        tiny_checkpoint_path,
        device="cpu",
        compute_dtype=torch.bfloat16,
        store_weights_in_compute_dtype=True,
    )
    geom_bf16 = GeometryDecoder.from_checkpoint(
        tiny_checkpoint_path,
        device="cpu",
        compute_dtype=torch.bfloat16,
        store_weights_in_compute_dtype=True,
    )
    assert loaded_bf16.encoder.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
    assert geom_bf16.pointmap_decoder.head.weight.dtype == torch.float32

    # 5. Pre-cast BF16 checkpoint loads strictly for BF16, rejects FP16 and fold_weights=True.
    bf16_dir = tmp_path / "bf16_ckpt"
    bf16_path = save_standalone_checkpoint(loaded_bf16, bf16_dir, geometry=geom_bf16)
    reloaded_bf16 = Memor.from_checkpoint(bf16_path, device="cpu", compute_dtype=torch.bfloat16)
    reloaded_geom_bf16 = GeometryDecoder.from_checkpoint(
        bf16_path, device="cpu", compute_dtype=torch.bfloat16
    )
    _assert_same_state_dict(reloaded_bf16, loaded_bf16)
    _assert_same_state_dict(reloaded_geom_bf16, geom_bf16)

    with pytest.raises(ValueError, match="does not match compute_dtype"):
        Memor.from_checkpoint(bf16_path, device="cpu", compute_dtype=torch.float16)
    with pytest.raises(ValueError, match="requires FP32"):
        Memor.from_checkpoint(
            bf16_path, device="cpu", compute_dtype=torch.bfloat16, fold_weights=True
        )
    with pytest.raises(ValueError, match="does not match compute_dtype"):
        GeometryDecoder.from_checkpoint(bf16_path, device="cpu", compute_dtype=torch.float16)
    with pytest.raises(ValueError, match="requires FP32"):
        GeometryDecoder.from_checkpoint(
            bf16_path, device="cpu", compute_dtype=torch.bfloat16, fold_weights=True
        )


def test_from_checkpoint_rejects_invalid_and_partial_files(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
) -> None:
    state = {
        **{k: v.contiguous() for k, v in tiny_model.state_dict().items()},
        **{k: v.contiguous() for k, v in tiny_geometry.state_dict().items()},
    }
    pth_path = tmp_path / "train.pth"
    torch.save({"model": state}, pth_path)
    pt_path = tmp_path / "raw.pt"
    torch.save(state, pt_path)
    garbage_path = tmp_path / "garbage.safetensors"
    garbage_path.write_bytes(b"not a safetensors file at all")

    for bad_path in (pth_path, pt_path, garbage_path):
        with pytest.raises(ValueError, match="not a standalone Memor .safetensors"):
            Memor.from_checkpoint(bad_path, model_config=tiny_model.config, device="cpu")

    # Missing backbone key triggers strict load failure in Memor.from_checkpoint.
    partial_backbone = {k: v for k, v in state.items() if k != "encoder.cls_token"}
    partial_backbone_path = tmp_path / "partial_backbone.safetensors"
    save_file(partial_backbone, str(partial_backbone_path))
    with pytest.raises(RuntimeError, match="cls_token"):
        Memor.from_checkpoint(partial_backbone_path, model_config=tiny_model.config, device="cpu")

    # Missing geometry key triggers strict load failure in GeometryDecoder.from_checkpoint.
    partial_geom = {k: v for k, v in state.items() if k != "scale_decoder.scale_token"}
    partial_geom_path = tmp_path / "partial_geom.safetensors"
    save_file(partial_geom, str(partial_geom_path))
    with pytest.raises(RuntimeError, match="scale_token"):
        GeometryDecoder.from_checkpoint(
            partial_geom_path, model_config=tiny_model.config, device="cpu"
        )


def test_from_pretrained_local_and_mocked_hub(
    tiny_model: Memor,
    tiny_checkpoint_dir: Path,
    tiny_checkpoint_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub

    # Local directory with config.json + model.safetensors.
    from_dir = Memor.from_pretrained(tiny_checkpoint_dir, device="cpu")
    _assert_same_state_dict(from_dir, tiny_model)

    # Local direct file path.
    from_file = Memor.from_pretrained(tiny_checkpoint_path, device="cpu")
    _assert_same_state_dict(from_file, tiny_model)

    # Dict model_config overrides merge over config.json.
    overridden = Memor.from_pretrained(
        tiny_checkpoint_dir,
        device="cpu",
        model_config={"sparse_dense_below_views": 12},
    )
    assert overridden.config.sparse_dense_below_views == 12
    assert overridden.config.embed_dim == tiny_model.config.embed_dim

    # Directory missing model.safetensors raises FileNotFoundError.
    empty_dir = tmp_path / "empty_repo"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        Memor.from_pretrained(empty_dir, device="cpu")

    # Mocked Hugging Face Hub download fetches config.json then model.safetensors.
    fetched: list[tuple[str, str]] = []

    def fake_download(*, repo_id: str, filename: str, **_kwargs) -> str:
        fetched.append((repo_id, filename))
        return str(tiny_checkpoint_dir / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    runner = MemorInference.from_pretrained("facebook/Memor-0", device="cpu")
    _assert_same_state_dict(runner.model, tiny_model)
    assert fetched == [
        ("facebook/Memor-0", "config.json"),
        ("facebook/Memor-0", "model.safetensors"),
    ]


def test_memor_inference_runner_matches_model(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tiny_checkpoint_path: Path,
) -> None:
    gen = torch.Generator().manual_seed(91)
    images = torch.rand(4, 3, 32, 48, generator=gen)

    runner = MemorInference.from_checkpoint(tiny_checkpoint_path, device="cpu")
    for backend in ("exact_eager", "exact_optimized"):
        cfg = InferenceConfig(
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
            embedding_dtype=torch.float32,
        )
        direct_geom = tiny_model.reconstruct(images, geometry=tiny_geometry, config=cfg)
        runner_geom = runner.reconstruct(images, config=cfg)
        assert isinstance(direct_geom, GeometryPrediction)
        assert isinstance(runner_geom, GeometryPrediction)
        assert torch.equal(runner_geom.camera_to_world, direct_geom.camera_to_world)
        assert torch.equal(runner_geom.points, direct_geom.points)

        with (
            runner.build_memory(images[:2], config=cfg) as runner_mem,
            tiny_model.build_memory(images[:2], config=cfg) as direct_mem,
        ):
            runner_mem.extend(images[2:])
            direct_mem.extend(images[2:])
            runner_poses = runner.geometry_decoder.decode_poses(runner_mem)
            direct_poses = tiny_geometry.decode_poses(direct_mem)
            assert isinstance(runner_poses, PosePrediction)
            assert torch.equal(runner_poses.camera_to_world, direct_poses.camera_to_world)
            assert torch.equal(
                runner_poses.relative([(0, 3)]).source_to_target,
                direct_poses.relative([(0, 3)]).source_to_target,
            )
        assert runner_mem.is_closed and direct_mem.is_closed

    # Also test MemorInference(model, geometry_decoder=..., inference_config=...) direct wrapper.
    wrapped = MemorInference(
        copy.deepcopy(tiny_model),
        geometry_decoder=copy.deepcopy(tiny_geometry),
        device="cpu",
        inference_config=InferenceConfig(backend="exact_eager", routing="dense"),
    )
    ref_exact_eager = tiny_model.reconstruct(
        images, geometry=tiny_geometry, backend="exact_eager", routing="dense"
    )
    assert torch.equal(wrapped.reconstruct(images).points, ref_exact_eager.points)


def test_inference_size_hw_landscape_portrait_and_validation() -> None:
    # Landscape
    assert inference_size_hw(750, 1000) == (384, 512)
    assert inference_size_hw(1080, 1920) == (288, 512)
    # Portrait
    assert inference_size_hw(1000, 750) == (512, 384)
    assert inference_size_hw(1920, 1080) == (512, 288)
    # Square and custom long_side / patch_size
    assert inference_size_hw(500, 500) == (512, 512)
    assert inference_size_hw(100, 200, long_side=128, patch_size=16) == (64, 128)
    assert inference_size_hw(200, 100, long_side=128, patch_size=16) == (128, 64)
    # Extreme aspect ratio clamps short side to at least one patch.
    assert inference_size_hw(10, 1000, long_side=512, patch_size=16) == (16, 512)

    with pytest.raises(ValueError, match="multiple of patch_size"):
        inference_size_hw(100, 200, long_side=100, patch_size=16)
    with pytest.raises(ValueError, match="positive integer"):
        inference_size_hw(0, 100)
    with pytest.raises(ValueError, match="positive integer"):
        inference_size_hw(True, 100)  # type: ignore[arg-type]


def test_load_image_sequence_exif_orientation_and_transform(tmp_path: Path) -> None:
    # Create a landscape 160x80 (W=160, H=80) image with bright red on the left half
    # and blue on the right half, tagged with EXIF Orientation=6 (90 deg CW rotation).
    # After EXIF transpose, it becomes portrait (H=160, W=80) with red on TOP and blue on BOTTOM!
    arr = np.zeros((80, 160, 3), dtype=np.uint8)
    arr[:, :80] = [255, 0, 0]  # left half -> top half after 90 CW
    arr[:, 80:] = [0, 0, 255]  # right half -> bottom half after 90 CW
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW
    exif_path = tmp_path / "rotated.jpg"
    img.save(exif_path, format="JPEG", quality=98, exif=exif.tobytes())

    seq = load_image_sequence([exif_path], long_side=64, patch_size=16)
    assert isinstance(seq, ImageSequence)
    assert seq.images.shape == (1, 3, 64, 32)  # portrait!
    assert len(seq.transforms) == 1
    tf = seq.transforms[0]
    assert isinstance(tf, ImageTransform)
    assert tf.exif_orientation == 6
    assert tf.source_hw == (160, 80)
    assert tf.inference_hw == (64, 32)

    # Top rows are predominantly red; bottom rows are predominantly blue.
    top_rgb = seq.images[0, :, :20, :].mean(dim=(1, 2))
    bot_rgb = seq.images[0, :, -20:, :].mean(dim=(1, 2))
    assert float(top_rgb[0]) > 0.85 and float(top_rgb[2]) < 0.15
    assert float(bot_rgb[2]) > 0.85 and float(bot_rgb[0]) < 0.15

    # Verify source_to_inference maps source center ((W-1)/2, (H-1)/2) -> inference center.
    mat = tf.source_to_inference
    assert mat.shape == (3, 3) and mat.dtype == np.float64
    src_center = np.array([(80 - 1) / 2.0, (160 - 1) / 2.0, 1.0])
    dst_center = mat @ src_center
    np.testing.assert_allclose(dst_center[:2], [(32 - 1) / 2.0, (64 - 1) / 2.0], atol=1e-12)


def test_load_images_resize_policies_strict_and_stretch(tmp_path: Path) -> None:
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    p3 = tmp_path / "c.png"
    Image.new("RGB", (200, 100), color=(20, 40, 60)).save(p1)  # H/W = 0.50
    Image.new("RGB", (400, 201), color=(30, 50, 70)).save(p2)  # H/W = 0.5025 (within 1%)
    Image.new("RGB", (100, 200), color=(40, 60, 80)).save(p3)  # H/W = 2.00 (portrait)

    # Strict accepts within 1% aspect-ratio tolerance.
    ok = load_images([p1, p2], long_side=64, patch_size=16, resize_policy="strict")
    assert ok.shape == (2, 3, 32, 64)
    assert float(ok.min()) >= 0.0 and float(ok.max()) <= 1.0

    # Strict rejects differing aspect ratios.
    with pytest.raises(ValueError, match="differs in aspect ratio"):
        load_images([p1, p3], long_side=64, patch_size=16, resize_policy="strict")

    # Stretch allows differing aspect ratios onto the first image's inference grid.
    stretched = load_images([p1, p3], long_side=64, patch_size=16, resize_policy="stretch")
    assert stretched.shape == (2, 3, 32, 64)

    with pytest.raises(ValueError, match="at least one"):
        load_images([])
    with pytest.raises(ValueError, match="resize_policy"):
        load_images([p1], resize_policy="crop")  # type: ignore[arg-type]

    assert isinstance(make_tiny_model(seed=0).config, MemorConfig)
