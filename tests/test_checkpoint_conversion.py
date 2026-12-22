# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for Memor training checkpoint conversion to standalone safetensors.

Summary of tests in this file:
- test_convert_compiled_and_uncompiled_schemas_bitwise_identical: synthesizes
  both compiled packed-exporter (with canonical VCT exporter & DDP ``module.``
  prefix) and uncompiled independent ``kv_exporters.layer_*`` (with legacy
  block-0 VCT exporter) training state dicts, proves ``convert_memor_state_dict``
  produces bitwise-identical converted state dicts and identical inferred
  ``MemorConfig``, and verifies strict loading + forward execution in ``Memor``.
- test_convert_qkv_bias_masks_key_third: verifies ``qkv_bias=True`` checkpoints
  with ``bias_mask`` buffers zero the masked key third during conversion.
- test_convert_checkpoint_file_roundtrip_and_options: tests
  ``convert_checkpoint_file`` from ``.pth`` (both wrapped ``{"model": ...}``
  and bare state dicts) to ``model.safetensors`` + ``config.json``, including
  ``fold_weights=True`` and ``weight_dtype`` in ``("float32", "bfloat16",
  "float16")``, and reloads cleanly via ``Memor.from_pretrained``.
- test_convert_error_paths: verifies clear ``ValueError`` errors when AAT or
  VCT exporter keys are missing or ``weight_dtype`` is unsupported.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from memor import (
    GeometryDecoder,
    GeometryPrediction,
    InferenceConfig,
    Memor,
    MemorConfig,
    MemorInference,
)
from tests.conftest import (
    load_convert_checkpoint_module,
    make_tiny_config,
    make_tiny_model_and_geometry,
)

_convert_mod = load_convert_checkpoint_module()
convert_checkpoint_file = _convert_mod.convert_checkpoint_file
convert_memor_state_dict = _convert_mod.convert_memor_state_dict
infer_config_from_state_dict = _convert_mod.infer_config_from_state_dict


def _load_backbone_and_geometry(
    state_dict: dict[str, torch.Tensor],
    cfg: MemorConfig,
) -> tuple[Memor, GeometryDecoder]:
    model = Memor(cfg)
    model.load_state_dict(
        {k: v for k, v in state_dict.items() if k.startswith(("encoder.", "consolidator."))},
        strict=True,
    )
    geom = GeometryDecoder.from_config(cfg)
    for mod, prefix in (
        (geom.vct_kv_exporter, "vct_kv_exporter."),
        (geom.pointmap_decoder, "pointmap_decoder."),
        (geom.pose_decoder, "pose_decoder."),
        (geom.scale_decoder, "scale_decoder."),
    ):
        mod.load_state_dict(
            {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)},
            strict=True,
        )
    return model.eval(), geom.eval()


def _make_training_state_dicts(
    model: Memor,
    geometry: GeometryDecoder,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Synthesize equivalent compiled-packed and uncompiled-exporter Memor state dicts."""
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for k, v in geometry.state_dict().items():
        sd[k] = v.detach().cpu().clone()
    cfg = model.config
    dim = cfg.embed_dim
    sites = cfg.num_aat_kv_sites

    shared_base: dict[str, torch.Tensor] = {}

    # 1. Encoder + unused encoder tensors that conversion must ignore.
    shared_base["encoder.model.cls_token"] = sd["encoder.cls_token"]
    if cfg.num_storage_tokens > 0:
        shared_base["encoder.model.storage_tokens"] = sd["encoder.storage_tokens"]
    shared_base["encoder.model.patch_embed.proj.weight"] = sd["encoder.patch_embed.proj.weight"]
    shared_base["encoder.model.patch_embed.proj.bias"] = sd["encoder.patch_embed.proj.bias"]
    shared_base["encoder.model.rope_embed.periods"] = sd["encoder.rope_periods"]
    shared_base["encoder.model.mask_token"] = torch.zeros(1, dim)
    shared_base["encoder.model.norm.weight"] = torch.ones(dim)
    shared_base["encoder.model.norm.bias"] = torch.zeros(dim)
    shared_base["encoder.model.local_cls_norm.weight"] = torch.ones(dim)
    shared_base["encoder.model.local_cls_norm.bias"] = torch.zeros(dim)

    block_suffixes = [
        "norm1.weight",
        "norm1.bias",
        "attn.qkv.weight",
        "attn.proj.weight",
        "attn.proj.bias",
        "ls1.gamma",
        "norm2.weight",
        "norm2.bias",
        "mlp.w12.weight",
        "mlp.w12.bias",
        "mlp.w3.weight",
        "mlp.w3.bias",
        "ls2.gamma",
    ]
    if cfg.qkv_bias:
        block_suffixes.append("attn.qkv.bias")

    for layer in range(cfg.encoder_depth):
        for suffix in block_suffixes:
            shared_base[f"encoder.model.blocks.{layer}.{suffix}"] = sd[
                f"encoder.blocks.{layer}.{suffix}"
            ]

    # 2. Consolidator self-attention blocks.
    aat_prefix = "info_sharing.reencoding_transformer."
    for layer in range(cfg.consolidator_depth):
        for suffix in block_suffixes:
            shared_base[f"{aat_prefix}self_attention_blocks.{layer}.{suffix}"] = sd[
                f"consolidator.blocks.{layer}.{suffix}"
            ]

    # 3. Three VCT decoders.
    def add_vct(src_head: str, dst_head: str, *, with_sa: bool) -> None:
        for layer in range(cfg.vct_depth):
            src_b = f"{src_head}.info_sharing.multi_view_branches.0.{layer}"
            dst_b = f"{dst_head}.blocks.{layer}"
            if with_sa:
                for suffix in (
                    "norm1.weight",
                    "norm1.bias",
                    "attn.qkv.weight",
                    "attn.proj.weight",
                    "attn.proj.bias",
                    "ls1.gamma",
                ):
                    shared_base[f"{src_b}.{suffix}"] = sd[f"{dst_b}.{suffix}"]
                if cfg.qkv_bias:
                    shared_base[f"{src_b}.attn.qkv.bias"] = sd[f"{dst_b}.attn.qkv.bias"]
            for suffix in (
                "norm2.weight",
                "norm2.bias",
                "cross_attn.projq.weight",
                "cross_attn.q_norm.weight",
                "cross_attn.proj.weight",
                "cross_attn.proj.bias",
                "ls2.gamma",
                "norm3.weight",
                "norm3.bias",
                "mlp.w12.weight",
                "mlp.w12.bias",
                "mlp.w3.weight",
                "mlp.w3.bias",
                "ls3.gamma",
            ):
                shared_base[f"{src_b}.{suffix}"] = sd[f"{dst_b}.{suffix}"]
            if cfg.qkv_bias and f"{dst_b}.cross_attn.projq.bias" in sd:
                shared_base[f"{src_b}.cross_attn.projq.bias"] = sd[f"{dst_b}.cross_attn.projq.bias"]
        shared_base[f"{src_head}.info_sharing.norm.weight"] = sd[f"{dst_head}.norm.weight"]
        shared_base[f"{src_head}.info_sharing.norm.bias"] = sd[f"{dst_head}.norm.bias"]

    add_vct("monocular_decoder", "pointmap_decoder", with_sa=False)
    if cfg.pointmap_head_type == "mogev2_conv":
        head_prefix = "pointmap_decoder.head."
        for key, value in sd.items():
            if key.startswith(head_prefix):
                rest = key.removeprefix(head_prefix)
                shared_base[f"monocular_decoder.output_head.0.{rest}"] = value
    else:
        shared_base["monocular_decoder.output_head.0.linear.weight"] = sd[
            "pointmap_decoder.head.weight"
        ]
        shared_base["monocular_decoder.output_head.0.linear.bias"] = sd[
            "pointmap_decoder.head.bias"
        ]

    add_vct("pose_decoder", "pose_decoder", with_sa=True)
    for key, value in sd.items():
        if key.startswith("pose_decoder.camera_head."):
            shared_base[key] = value

    add_vct("scale_decoder", "scale_decoder", with_sa=False)
    shared_base["scale_decoder.scale_token"] = sd["scale_decoder.scale_token"]
    for key, value in sd.items():
        if key.startswith("scale_decoder.mlp."):
            shared_base[key] = value

    # Schema A: Compiled packed AAT exporter + canonical relocated VCT exporter.
    compiled = dict(shared_base)
    compiled[f"{aat_prefix}rope_periods"] = sd["consolidator.rope_periods"]
    compiled[f"{aat_prefix}kv_exporter.weight"] = sd["consolidator.kv_exporter.weight"]
    compiled[f"{aat_prefix}kv_exporter.norm_weight"] = sd["consolidator.kv_exporter.norm_weight"]
    compiled[f"{aat_prefix}kv_exporter.norm_bias"] = sd["consolidator.kv_exporter.norm_bias"]
    if "consolidator.kv_exporter.bias" in sd:
        compiled[f"{aat_prefix}kv_exporter.bias"] = sd["consolidator.kv_exporter.bias"]

    canon_vct = "monocular_decoder.info_sharing.kv_exporters.layer_0"
    compiled[f"{canon_vct}.norm_y.weight"] = sd["vct_kv_exporter.norm_y.weight"]
    compiled[f"{canon_vct}.norm_y.bias"] = sd["vct_kv_exporter.norm_y.bias"]
    compiled[f"{canon_vct}.projk.weight"] = sd["vct_kv_exporter.projk.weight"]
    compiled[f"{canon_vct}.projv.weight"] = sd["vct_kv_exporter.projv.weight"]
    compiled[f"{canon_vct}.k_norm.weight"] = sd["vct_kv_exporter.k_norm.weight"]
    if "vct_kv_exporter.projk.bias" in sd:
        compiled[f"{canon_vct}.projk.bias"] = sd["vct_kv_exporter.projk.bias"]
        compiled[f"{canon_vct}.projv.bias"] = sd["vct_kv_exporter.projv.bias"]

    # Schema B: Uncompiled kv_exporters.layer_<odd> + legacy block-0 VCT exporter.
    uncompiled = dict(shared_base)
    uncompiled[f"{aat_prefix}rope_position_embedding.periods"] = sd["consolidator.rope_periods"]
    packed_w = sd["consolidator.kv_exporter.weight"]
    packed_nw = sd["consolidator.kv_exporter.norm_weight"]
    packed_nb = sd["consolidator.kv_exporter.norm_bias"]
    packed_b = sd.get("consolidator.kv_exporter.bias")
    for site in range(sites):
        p = f"{aat_prefix}kv_exporters.layer_{2 * site + 1}"
        k_rows = slice(site * dim, (site + 1) * dim)
        v_rows = slice((sites + site) * dim, (sites + site + 1) * dim)
        uncompiled[f"{p}.projk.weight"] = packed_w[k_rows].clone()
        uncompiled[f"{p}.projv.weight"] = packed_w[v_rows].clone()
        uncompiled[f"{p}.norm1.weight"] = packed_nw[k_rows].clone()
        uncompiled[f"{p}.norm1.bias"] = packed_nb[k_rows].clone()
        if packed_b is not None:
            uncompiled[f"{p}.projk.bias"] = packed_b[k_rows].clone()
            uncompiled[f"{p}.projv.bias"] = packed_b[v_rows].clone()

    legacy_vct = "monocular_decoder.info_sharing.multi_view_branches.0.0"
    uncompiled[f"{legacy_vct}.norm_y.weight"] = sd["vct_kv_exporter.norm_y.weight"]
    uncompiled[f"{legacy_vct}.norm_y.bias"] = sd["vct_kv_exporter.norm_y.bias"]
    uncompiled[f"{legacy_vct}.cross_attn.projk.weight"] = sd["vct_kv_exporter.projk.weight"]
    uncompiled[f"{legacy_vct}.cross_attn.projv.weight"] = sd["vct_kv_exporter.projv.weight"]
    uncompiled[f"{legacy_vct}.cross_attn.k_norm.weight"] = sd["vct_kv_exporter.k_norm.weight"]
    if "vct_kv_exporter.projk.bias" in sd:
        uncompiled[f"{legacy_vct}.cross_attn.projk.bias"] = sd["vct_kv_exporter.projk.bias"]
        uncompiled[f"{legacy_vct}.cross_attn.projv.bias"] = sd["vct_kv_exporter.projv.bias"]

    return compiled, uncompiled


def test_convert_compiled_and_uncompiled_schemas_bitwise_identical(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
) -> None:
    compiled_raw, uncompiled_raw = _make_training_state_dicts(tiny_model, tiny_geometry)

    # Also test DDP wrapper prefix stripping ("module.").
    ddp_compiled = {f"module.{k}": v for k, v in compiled_raw.items()}

    conv_compiled, cfg_compiled = convert_memor_state_dict(ddp_compiled)
    conv_uncompiled, cfg_uncompiled = convert_memor_state_dict(uncompiled_raw)

    assert cfg_compiled == cfg_uncompiled
    assert cfg_compiled.embed_dim == tiny_model.config.embed_dim
    assert cfg_compiled.num_heads == tiny_model.config.num_heads
    assert cfg_compiled.encoder_depth == tiny_model.config.encoder_depth
    assert cfg_compiled.consolidator_depth == tiny_model.config.consolidator_depth
    assert cfg_compiled.vct_depth == tiny_model.config.vct_depth
    assert cfg_compiled.resolved_mlp_hidden_dim == tiny_model.config.resolved_mlp_hidden_dim

    # Bitwise-identical converted state dicts across compiled & uncompiled schemas!
    assert list(conv_compiled.keys()) == list(conv_uncompiled.keys())
    for key in conv_compiled:
        assert torch.equal(conv_compiled[key], conv_uncompiled[key]), key

    # Strict load into Memor + GeometryDecoder and verify bitwise-identical forward reconstruction.
    _load_backbone_and_geometry(conv_compiled, cfg_compiled)
    loaded_matched, geom_matched = _load_backbone_and_geometry(conv_uncompiled, tiny_model.config)

    images = torch.rand(3, 3, 32, 32, generator=torch.Generator().manual_seed(100))
    for backend in ("exact_eager", "exact_optimized"):
        cfg = InferenceConfig(backend=backend, routing="dense", embedding_dtype=torch.float32)  # type: ignore[arg-type]
        ref = tiny_model.reconstruct(images, geometry=tiny_geometry, config=cfg)
        got = loaded_matched.reconstruct(images, geometry=geom_matched, config=cfg)
        assert isinstance(ref, GeometryPrediction) and isinstance(got, GeometryPrediction)
        assert torch.equal(got.camera_to_world, ref.camera_to_world)
        assert torch.equal(got.points, ref.points)


def test_convert_qkv_bias_masks_key_third() -> None:
    cfg = make_tiny_config(qkv_bias=True)
    model, geometry = make_tiny_model_and_geometry(seed=101, config=cfg)
    compiled_raw, uncompiled_raw = _make_training_state_dicts(model, geometry)

    dim = cfg.embed_dim
    mask = torch.cat([torch.ones(dim), torch.zeros(dim), torch.ones(dim)])
    # Put nonzero values in the key third and attach a bias_mask buffer.
    key = "encoder.model.blocks.0.attn.qkv.bias"
    compiled_raw[key] = torch.ones(3 * dim)
    compiled_raw[f"{key}_mask"] = mask

    converted, inferred = convert_memor_state_dict(compiled_raw)
    assert inferred.qkv_bias is True
    out_bias = converted["encoder.blocks.0.attn.qkv.bias"]
    assert torch.equal(out_bias[:dim], torch.ones(dim))
    assert torch.equal(out_bias[dim : 2 * dim], torch.zeros(dim))
    assert torch.equal(out_bias[2 * dim :], torch.ones(dim))

    # Uncompiled with qkv_bias=True also converts and loads strictly.
    conv_u, cfg_u = convert_memor_state_dict(uncompiled_raw)
    _load_backbone_and_geometry(conv_u, cfg_u)


@pytest.mark.parametrize("wrap_in_model_key", [True, False])
@pytest.mark.parametrize(
    ("fold_weights", "weight_dtype", "compute_dtype"),
    [
        (False, "float32", torch.float32),
        (True, "float32", torch.float32),
        (True, "bfloat16", torch.bfloat16),
        (False, "float16", torch.float16),
    ],
)
def test_convert_checkpoint_file_roundtrip_and_options(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
    wrap_in_model_key: bool,
    fold_weights: bool,
    weight_dtype: str,
    compute_dtype: torch.dtype,
) -> None:
    compiled_raw, _ = _make_training_state_dicts(tiny_model, tiny_geometry)
    source_pth = tmp_path / f"source_{wrap_in_model_key}_{fold_weights}_{weight_dtype}.pth"
    payload = {"model": compiled_raw, "epoch": 5} if wrap_in_model_key else compiled_raw
    torch.save(payload, source_pth)

    out_dir = tmp_path / f"out_{wrap_in_model_key}_{fold_weights}_{weight_dtype}"
    weights_path, config_path = convert_checkpoint_file(
        source_pth,
        out_dir,
        fold_weights=fold_weights,
        weight_dtype=weight_dtype,
    )
    assert weights_path.is_file() and config_path.is_file()
    cfg_json = json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg_json["model_type"] == "memor" and cfg_json["architectures"] == ["Memor"]

    reloaded = Memor.from_pretrained(out_dir, device="cpu", compute_dtype=compute_dtype)
    reloaded_geom = GeometryDecoder.from_pretrained(
        out_dir, device="cpu", compute_dtype=compute_dtype
    )
    assert reloaded.encoder.blocks[0].attn.qkv.weight.dtype == compute_dtype
    assert reloaded_geom.pointmap_decoder.head.weight.dtype == torch.float32

    if compute_dtype != torch.float16:
        # CPU float16 matmul/conv support varies; verify FP32 and BF16 forward equivalence.
        images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(102))
        runner = MemorInference(reloaded, geometry_decoder=reloaded_geom, device="cpu")
        geom = runner.reconstruct(images, compute_dtype=compute_dtype)
        assert isinstance(geom, GeometryPrediction)
        assert geom.points.shape == (2, 32, 32, 3) and torch.isfinite(geom.points).all()
        if not fold_weights and compute_dtype == torch.float32:
            # Verify config.json matches inferred config cleanly.
            assert reloaded.config == MemorConfig.from_dict(cfg_json)


def test_convert_error_paths(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
) -> None:
    compiled_raw, _ = _make_training_state_dicts(tiny_model, tiny_geometry)

    # Missing AAT exporter keys.
    no_aat = {k: v for k, v in compiled_raw.items() if "kv_exporter" not in k}
    with pytest.raises(ValueError, match="neither packed kv_exporter nor uncompiled"):
        convert_memor_state_dict(no_aat)

    # Missing VCT exporter keys.
    no_vct = {k: v for k, v in compiled_raw.items() if "kv_exporters.layer_0" not in k}
    with pytest.raises(ValueError, match="missing shared VCT KV exporter"):
        convert_memor_state_dict(no_vct)

    # Missing encoder block keys for config inference.
    no_enc = {k: v for k, v in compiled_raw.items() if not k.startswith("encoder.model.blocks.")}
    with pytest.raises(ValueError, match="Could not infer depth"):
        infer_config_from_state_dict(no_enc)

    # Unsupported weight_dtype in convert_checkpoint_file.
    src = tmp_path / "src.pth"
    torch.save({"model": compiled_raw}, src)
    with pytest.raises(ValueError, match="Unsupported weight_dtype"):
        convert_checkpoint_file(src, tmp_path / "bad_out", weight_dtype="int8")

    # Unmapped unexpected active key must NOT be silently dropped.
    with_extra = dict(compiled_raw)
    with_extra["unexpected_active_head.weight"] = torch.zeros(4, 4)
    with pytest.raises(ValueError, match="unmapped source checkpoint keys"):
        convert_memor_state_dict(with_extra)


def test_convert_mogev2_conv_compiled_uncompiled_and_file_roundtrip(tmp_path: Path) -> None:
    cfg_dpt = make_tiny_config(pointmap_head_type="mogev2_conv")
    model_dpt, geom_dpt = make_tiny_model_and_geometry(seed=105, config=cfg_dpt)
    compiled_raw, uncompiled_raw = _make_training_state_dicts(model_dpt, geom_dpt)

    conv_c, inferred_c = convert_memor_state_dict(compiled_raw)
    conv_u, inferred_u = convert_memor_state_dict(uncompiled_raw)
    assert inferred_c == inferred_u
    assert inferred_c.pointmap_head_type == "mogev2_conv"
    assert list(conv_c.keys()) == list(conv_u.keys())
    for key in conv_c:
        assert torch.equal(conv_c[key], conv_u[key]), key

    loaded, loaded_geom = _load_backbone_and_geometry(conv_c, cfg_dpt)

    images = torch.rand(2, 3, 32, 48, generator=torch.Generator().manual_seed(106))
    ref_geom = model_dpt.reconstruct(
        images, geometry=geom_dpt, backend="exact_eager", routing="dense"
    )
    got_geom = loaded.reconstruct(
        images, geometry=loaded_geom, backend="exact_eager", routing="dense"
    )
    assert torch.equal(got_geom.local_points, ref_geom.local_points)
    assert torch.equal(got_geom.mask, ref_geom.mask)
    assert torch.equal(got_geom.camera_to_world, ref_geom.camera_to_world)

    # File roundtrip with fold_weights=True and weight_dtype="bfloat16": head stays FP32!
    src_pth = tmp_path / "dpt_train.pth"
    torch.save({"model": compiled_raw}, src_pth)
    out_dir = tmp_path / "dpt_standalone"
    weights_path, config_path = convert_checkpoint_file(
        src_pth,
        out_dir,
        fold_weights=True,
        weight_dtype="bfloat16",
    )
    cfg_json = json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg_json["pointmap_head_type"] == "mogev2_conv"

    reloaded = Memor.from_pretrained(out_dir, device="cpu", compute_dtype=torch.bfloat16)
    reloaded_geom = GeometryDecoder.from_pretrained(
        out_dir, device="cpu", compute_dtype=torch.bfloat16
    )
    assert reloaded.config.pointmap_head_type == "mogev2_conv"
    assert reloaded.encoder.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
    head_params = list(reloaded_geom.pointmap_decoder.head.named_parameters())
    assert len(head_params) == 124
    for pname, param in head_params:
        assert param.dtype == torch.float32, f"Expected FP32 for {pname}, got {param.dtype}"

    # Verify strict load works even when loading bare .safetensors with explicit config.
    bare_dir = tmp_path / "dpt_bare"
    bare_dir.mkdir()
    bare_path = bare_dir / "model.safetensors"
    bare_path.write_bytes(weights_path.read_bytes())
    reloaded_bare = Memor.from_checkpoint(
        bare_path, model_config=reloaded.config, device="cpu", compute_dtype=torch.bfloat16
    )
    reloaded_bare_geom = GeometryDecoder.from_checkpoint(
        bare_path, model_config=reloaded.config, device="cpu", compute_dtype=torch.bfloat16
    )
    assert reloaded_bare.config.pointmap_head_type == "mogev2_conv"
    geom_bf16 = reloaded_bare.reconstruct(
        images, geometry=reloaded_bare_geom, compute_dtype=torch.bfloat16
    )
    assert geom_bf16.local_points.shape == (2, 32, 48, 3)
    assert geom_bf16.local_points.dtype == torch.float32
    assert torch.isfinite(geom_bf16.points).all()


def test_convert_dual_head_dpt_default_and_bundled_linear_roundtrip(tmp_path: Path) -> None:
    """Default package bundles DPT (default) + linear head with strict shared-trunk verification."""
    cfg_dpt = make_tiny_config(pointmap_head_type="mogev2_conv")
    cfg_lin = make_tiny_config(pointmap_head_type="linear")
    model_dpt, geom_dpt = make_tiny_model_and_geometry(seed=21, config=cfg_dpt)
    model_lin, geom_lin_src = make_tiny_model_and_geometry(seed=99, config=cfg_lin)
    _, raw_dpt = _make_training_state_dicts(model_dpt, geom_dpt)
    _, raw_lin = _make_training_state_dicts(model_lin, geom_lin_src)

    # Make linear checkpoint share exact backbone/VCT/pose/scale tensors with DPT checkpoint.
    for key, val in raw_dpt.items():
        if not key.startswith("monocular_decoder.output_head."):
            raw_lin[key] = val.clone()

    dpt_pth = tmp_path / "dpt.pth"
    lin_pth = tmp_path / "lin.pth"
    torch.save({"model": raw_dpt}, dpt_pth)
    torch.save({"model": raw_lin}, lin_pth)

    # Convert standalone references for exact parity checks.
    dpt_only_dir = tmp_path / "dpt_only"
    lin_only_dir = tmp_path / "lin_only"
    convert_checkpoint_file(dpt_pth, dpt_only_dir, fold_weights=True, weight_dtype="bfloat16")
    convert_checkpoint_file(lin_pth, lin_only_dir, fold_weights=True, weight_dtype="bfloat16")

    # Convert dual-head default package (DPT default + bundled linear).
    dual_dir = tmp_path / "dual_pkg"
    dual_weights, dual_cfg_path = convert_checkpoint_file(
        dpt_pth,
        dual_dir,
        fold_weights=True,
        weight_dtype="bfloat16",
        linear_head_source=lin_pth,
    )
    dual_cfg = json.loads(dual_cfg_path.read_text(encoding="utf-8"))
    assert dual_cfg["pointmap_head_type"] == "mogev2_conv"
    assert dual_cfg["available_pointmap_heads"] == ["dpt", "linear"]

    # Default load selects DPT; explicit "linear" selects bundled FP32 linear head.
    model = Memor.from_pretrained(dual_dir, device="cpu", compute_dtype=torch.bfloat16)
    geom_default = GeometryDecoder.from_pretrained(
        dual_dir, device="cpu", compute_dtype=torch.bfloat16
    )
    geom_dpt = GeometryDecoder.from_checkpoint(
        dual_weights, pointmap_head="dpt", device="cpu", compute_dtype=torch.bfloat16
    )
    geom_lin = GeometryDecoder.from_checkpoint(
        dual_weights, pointmap_head="linear", device="cpu", compute_dtype=torch.bfloat16
    )
    assert geom_default.is_dpt and geom_default.pointmap_head_type == "mogev2_conv"
    assert geom_dpt.is_dpt and geom_dpt.pointmap_head_type == "mogev2_conv"
    assert not geom_lin.is_dpt and geom_lin.pointmap_head_type == "linear"
    assert geom_lin.pointmap_decoder.head.weight.dtype == torch.float32
    assert geom_lin.pointmap_decoder.head.bias.dtype == torch.float32

    # Verify exact numerical parity against standalone DPT-only and linear-only packages.
    ref_dpt = GeometryDecoder.from_pretrained(
        dpt_only_dir, device="cpu", compute_dtype=torch.bfloat16
    )
    ref_lin = GeometryDecoder.from_pretrained(
        lin_only_dir, device="cpu", compute_dtype=torch.bfloat16
    )
    torch.manual_seed(7)
    images = torch.rand(2, 3, 32, 48)
    with model.build_memory(images, backend="exact_eager", compute_dtype=torch.float32) as mem:
        out_def = geom_default.decode(mem)
        out_dpt = ref_dpt.decode(mem)
        out_lin = geom_lin.decode(mem)
        out_lin_ref = ref_lin.decode(mem)
    assert torch.equal(out_def.points, out_dpt.points)
    assert torch.equal(out_lin.points, out_lin_ref.points)
    assert not torch.equal(out_def.points, out_lin.points)

    # Verify bare .safetensors (no config.json) + MemorInference & reconstruct forwarding.
    bare_dir = tmp_path / "dual_bare"
    bare_dir.mkdir()
    bare_weights = bare_dir / "model.safetensors"
    bare_weights.write_bytes(dual_weights.read_bytes())
    bare_lin = GeometryDecoder.from_checkpoint(
        bare_weights,
        pointmap_head="linear",
        model_config=model.config,
        device="cpu",
        compute_dtype=torch.bfloat16,
    )
    assert bare_lin.pointmap_head_type == "linear"
    out_rec_lin = model.reconstruct(
        images, pointmap_head="linear", backend="exact_eager", compute_dtype=torch.float32
    )
    assert torch.equal(out_rec_lin.points, out_lin_ref.points)

    # Missing head requests raise clear ValueError.
    with pytest.raises(ValueError, match="does not contain a DPT"):
        GeometryDecoder.from_pretrained(lin_only_dir, pointmap_head="dpt", device="cpu")
    with pytest.raises(ValueError, match="does not contain a 'linear'"):
        GeometryDecoder.from_pretrained(dpt_only_dir, pointmap_head="linear", device="cpu")

    # Mismatched shared trunk/VCT weights are refused loudly during conversion.
    bad_lin = {k: v.clone() for k, v in raw_lin.items()}
    bad_lin["monocular_decoder.info_sharing.norm.weight"] = (
        bad_lin["monocular_decoder.info_sharing.norm.weight"] + 1.0
    )
    bad_pth = tmp_path / "bad_lin.pth"
    torch.save({"model": bad_lin}, bad_pth)
    with pytest.raises(ValueError, match="shared backbone/VCT/geometry tensors differ"):
        convert_checkpoint_file(dpt_pth, tmp_path / "bad_out", linear_head_source=bad_pth)
