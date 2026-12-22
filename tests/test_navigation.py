# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Comprehensive CPU + CUDA tests for decoupled Memor navigation (:class:`NavigationDecoder`)."""

from __future__ import annotations

import ast
import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from memor import (
    AcceleratedConfig,
    GeometryDecoder,
    InferenceConfig,
    Memor,
    MemorConfig,
    NavigationConfig,
    NavigationDecoder,
    NavigationPrediction,
    has_w8a16_weights,
    quantize_model_weights,
)
from memor.engine.quantization import W8A16Linear
from memor.models.folding import (
    cast_navigation_decoder_weights,
    fold_navigation_decoder_weights,
)
from memor.models.navigation import (
    FLOW_TIME_EMBEDDING_SCALE,
    NavigationHead,
    align_history_poses,
    compute_history_velocity,
    medoid_trajectory_index,
    nominal_capture_times,
    sinusoidal_scalar_embedding,
)
from tests.conftest import (
    TINY_MEMOR_CONFIG,
    load_convert_checkpoint_module,
    make_tiny_model_and_geometry,
    skip_if_no_cuda,
)

_convert_mod = load_convert_checkpoint_module()
convert_navigation_checkpoint_file = _convert_mod.convert_navigation_checkpoint_file
convert_navigation_state_dict = _convert_mod.convert_navigation_state_dict
infer_navigation_config_from_state_dict = _convert_mod.infer_navigation_config_from_state_dict

TINY_NAV_CONFIG = NavigationConfig(
    embed_dim=TINY_MEMOR_CONFIG.embed_dim,
    num_heads=TINY_MEMOR_CONFIG.num_heads,
    vct_depth=2,
    mlp_ratio=3.0,
    qkv_bias=False,
    layer_scale_init=0.2,
    norm_eps=1e-5,
    qk_norm_eps=1e-6,
    horizon=16,
    pose_dim=7,
    readout_hidden_dim=32,
    goal_intermediate_dims=(16, 24, 32),
    default_steps=4,
    default_num_samples=4,
)


def _make_tiny_nav_head(
    seed: int = 10,
    config: NavigationConfig | None = None,
) -> NavigationHead:
    cfg = config or TINY_NAV_CONFIG
    torch.manual_seed(seed)
    head = NavigationHead(cfg)
    with torch.no_grad():
        for name, param in head.named_parameters():
            if name.endswith("norm_y.weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(("norm_y.bias", "k_norm.weight", "q_norm.weight")):
                param.copy_(0.1 * torch.randn_like(param))
            elif name.endswith(".gamma"):
                param.copy_(0.2 + 0.05 * torch.randn_like(param))
            elif name in (
                "position_embed",
                "null_goal",
                "scale_query",
                "velocity_absent",
                "velocity_span_embed.weight",
            ):
                param.copy_(0.05 * torch.randn_like(param))
        head.pose_readout.output_proj.bias[:3].copy_(torch.tensor([0.05, -0.02, 0.25]))
        head.pose_readout.output_proj.bias[3:].copy_(torch.tensor([0.01, -0.01, 0.02, 1.0]))
        head.scale_readout.weight.mul_(0.1)
        head.scale_readout.bias.fill_(-0.5)
    return head.eval().requires_grad_(False)


def _save_nav_checkpoint(
    head: NavigationHead,
    directory: Path,
    *,
    filename: str = "navigation.safetensors",
    write_config: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / filename
    state_dict = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    save_file(state_dict, str(weights_path))
    if write_config:
        payload = {
            "model_type": "memor_navigation",
            "architectures": ["NavigationDecoder"],
            **head.config.to_dict(),
        }
        (directory / "config.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return weights_path


def _make_training_nav_state_dict(head: NavigationHead) -> dict[str, torch.Tensor]:
    """Synthesize exact ``TemporalPoseFlowDecoder`` (143-key at depth=4) training state dict."""
    sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    cfg = head.config
    out: dict[str, torch.Tensor] = {}

    for layer in range(cfg.vct_depth):
        src_b = f"info_sharing.multi_view_branches.0.{layer}"
        dst_b = f"blocks.{layer}"
        out[f"{src_b}.norm_y.weight"] = sd["kv_exporter.norm_y.weight"].clone()
        out[f"{src_b}.norm_y.bias"] = sd["kv_exporter.norm_y.bias"].clone()
        out[f"{src_b}.cross_attn.projk.weight"] = sd["kv_exporter.projk.weight"].clone()
        out[f"{src_b}.cross_attn.projv.weight"] = sd["kv_exporter.projv.weight"].clone()
        out[f"{src_b}.cross_attn.k_norm.weight"] = sd["kv_exporter.k_norm.weight"].clone()
        if "kv_exporter.projk.bias" in sd:
            out[f"{src_b}.cross_attn.projk.bias"] = sd["kv_exporter.projk.bias"].clone()
        if "kv_exporter.projv.bias" in sd:
            out[f"{src_b}.cross_attn.projv.bias"] = sd["kv_exporter.projv.bias"].clone()

        for suffix in (
            "norm1.weight",
            "norm1.bias",
            "attn.qkv.weight",
            "attn.proj.weight",
            "attn.proj.bias",
            "ls1.gamma",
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
            out[f"{src_b}.{suffix}"] = sd[f"{dst_b}.{suffix}"]
        if cfg.qkv_bias:
            out[f"{src_b}.attn.qkv.bias"] = sd[f"{dst_b}.attn.qkv.bias"]
            out[f"{src_b}.cross_attn.projq.bias"] = sd[f"{dst_b}.cross_attn.projq.bias"]

    out["info_sharing.norm.weight"] = sd["norm.weight"]
    out["info_sharing.norm.bias"] = sd["norm.bias"]

    n_inter = len(cfg.goal_intermediate_dims)
    for idx in range(n_inter + 1):
        if idx == 0:
            nested = "0." * n_inter + "0"
        elif idx < n_inter:
            nested = "0." * (n_inter - idx) + "1"
        else:
            nested = "1"
        out[f"goal_encoder.encoder.{nested}.weight"] = sd[f"goal_encoder.layers.{idx}.weight"]
        out[f"goal_encoder.encoder.{nested}.bias"] = sd[f"goal_encoder.layers.{idx}.bias"]
    out["goal_encoder.norm_layer.weight"] = sd["goal_encoder.norm_layer.weight"]
    out["goal_encoder.norm_layer.bias"] = sd["goal_encoder.norm_layer.bias"]

    for key, value in sd.items():
        if key.startswith(("kv_exporter.", "blocks.", "norm.", "goal_encoder.")):
            continue
        out[key] = value

    return out


def _rot_y(angle_rad: float) -> torch.Tensor:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float64)


def _assert_npz_roundtrip(data: dict, path: Path) -> None:
    for key, value in data.items():
        assert not isinstance(value, torch.Tensor), f"Tensor leaked into to_numpy(): {key}"
        assert value is not None, f"None leaked into to_numpy(): {key}"
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
            assert np.isfinite(value).all(), f"Non-finite values in {key}"
    np.savez(path, **data)
    with np.load(path, allow_pickle=False) as loaded:
        assert set(loaded.files) == set(data.keys())
        for key, expected in data.items():
            np.testing.assert_array_equal(loaded[key], np.asarray(expected))


# ---------------------------------------------------------------------------
# 1. Config validation & roundtrip
# ---------------------------------------------------------------------------


def test_navigation_config_validation_and_roundtrip() -> None:
    default_cfg = NavigationConfig()
    assert default_cfg.embed_dim == 4096
    assert default_cfg.num_heads == 32
    assert default_cfg.head_dim == 128
    assert default_cfg.vct_depth == 4
    assert default_cfg.resolved_mlp_hidden_dim == 8192
    assert default_cfg.horizon == 16
    assert default_cfg.pose_dim == 7
    assert default_cfg.readout_hidden_dim == 512
    assert default_cfg.goal_intermediate_dims == (128, 256, 512)
    assert default_cfg.rms_floor == 1e-4
    assert default_cfg.default_history_views == 8
    assert default_cfg.min_history_views == 2
    assert default_cfg.max_history_views == 32
    assert default_cfg.history_dt_s == 0.5
    assert default_cfg.future_dt_s == 0.5
    assert default_cfg.velocity_span_indicator is True
    assert default_cfg.velocity_absent_token is True
    assert default_cfg.default_steps == 10
    assert default_cfg.default_min_sigma == 0.1
    assert default_cfg.default_num_samples == 8
    assert default_cfg.scale_target_mode == "none"
    assert default_cfg.scale_mean == 0.0
    assert default_cfg.scale_std == 1.0

    payload = {
        "model_type": "memor_navigation",
        "architectures": ["NavigationDecoder"],
        **TINY_NAV_CONFIG.to_dict(),
    }
    assert isinstance(payload["goal_intermediate_dims"], list)
    rebuilt = NavigationConfig.from_dict(payload)
    assert rebuilt == TINY_NAV_CONFIG
    assert isinstance(rebuilt.goal_intermediate_dims, tuple)

    # Meta-device NavigationHead schema: 128 tensors for default 4-layer config.
    with torch.device("meta"):
        full_nav = NavigationHead(default_cfg)
    assert len(full_nav.state_dict()) == 128

    for bad_kwargs in (
        {"embed_dim": 0},
        {"embed_dim": 65, "num_heads": 4},
        {"vct_depth": 0},
        {"mlp_ratio": 0.0},
        {"mlp_hidden_dim": 0},
        {"qkv_bias": 1},
        {"layer_scale_init": -1.0},
        {"norm_eps": 0.0},
        {"qk_norm_eps": -1e-6},
        {"horizon": 0},
        {"pose_dim": 12},
        {"readout_hidden_dim": 0},
        {"goal_intermediate_dims": ()},
        {"goal_intermediate_dims": (128, 0)},
        {"rms_floor": 0.0},
        {"min_history_views": 1},
        {"min_history_views": 10, "max_history_views": 8},
        {"default_history_views": 1},
        {"history_dt_s": 0.0},
        {"future_dt_s": -0.5},
        {"velocity_span_indicator": 1},
        {"velocity_absent_token": "yes"},
        {"default_steps": 0},
        {"default_min_sigma": 0.0},
        {"default_min_sigma": 1.5},
        {"default_num_samples": 0},
        {"scale_target_mode": "affine"},
        {"scale_mean": float("nan")},
        {"scale_std": 0.0},
    ):
        with pytest.raises(ValueError):
            NavigationConfig(**bad_kwargs)  # type: ignore[arg-type]

    # NavigationDecoder(persist_kv=...) validation.
    head = _make_tiny_nav_head(seed=1)
    assert NavigationDecoder(head).persist_kv is False
    assert NavigationDecoder(head, persist_kv=True).persist_kv is True
    for bad_persist in (1, 0, "true", None):
        with pytest.raises(ValueError, match="persist_kv"):
            NavigationDecoder(head, persist_kv=bad_persist)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Checkpoint converter (143-key training schema -> 128 standalone keys)
# ---------------------------------------------------------------------------


def test_navigation_checkpoint_conversion_143_keys_and_errors(tmp_path: Path) -> None:
    cfg_4layer = replace(TINY_NAV_CONFIG, vct_depth=4)
    head = _make_tiny_nav_head(seed=20, config=cfg_4layer)
    source_sd = _make_training_nav_state_dict(head)
    assert len(source_sd) == 143

    ddp_source = {f"module.{k}": v for k, v in source_sd.items()}
    converted, inferred = convert_navigation_state_dict(ddp_source)
    assert len(converted) == 128
    assert inferred.embed_dim == cfg_4layer.embed_dim
    assert inferred.num_heads == cfg_4layer.num_heads
    assert inferred.vct_depth == 4
    assert inferred.resolved_mlp_hidden_dim == cfg_4layer.resolved_mlp_hidden_dim
    assert inferred.horizon == 16
    assert inferred.pose_dim == 7
    assert inferred.readout_hidden_dim == cfg_4layer.readout_hidden_dim
    assert inferred.goal_intermediate_dims == cfg_4layer.goal_intermediate_dims
    assert inferred.velocity_span_indicator is True
    assert inferred.velocity_absent_token is True
    assert inferred.scale_target_mode == "none"

    loaded = NavigationHead(inferred)
    loaded.load_state_dict(converted, strict=True)
    for k, ref_tensor in head.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], ref_tensor), k

    for bad_suffix in (
        "norm_y.weight",
        "norm_y.bias",
        "cross_attn.projk.weight",
        "cross_attn.projv.weight",
        "cross_attn.k_norm.weight",
    ):
        corrupted = {k: v.clone() for k, v in source_sd.items()}
        corrupted[f"info_sharing.multi_view_branches.0.2.{bad_suffix}"].add_(1.0)
        with pytest.raises(ValueError, match="not bit-identical"):
            convert_navigation_state_dict(corrupted)

    extra = dict(source_sd)
    extra["unexpected_extra_head.weight"] = torch.zeros(4, 4)
    with pytest.raises(ValueError, match="unmapped source navigation keys"):
        convert_navigation_state_dict(extra)

    no_kv = {k: v for k, v in source_sd.items() if "projk" not in k}
    with pytest.raises(ValueError, match="missing shared KV exporter"):
        convert_navigation_state_dict(no_kv)

    src_pth = tmp_path / "nav_train.pth"
    torch.save(
        {
            "model": source_sd,
            "config": {
                "loss": {"scale_target": "standardized", "scale_mean": -0.25, "scale_std": 0.75}
            },
        },
        src_pth,
    )
    out_dir = tmp_path / "nav_standalone_bf16"
    weights_path, config_path = convert_navigation_checkpoint_file(
        src_pth,
        out_dir,
        fold_weights=True,
        weight_dtype="bfloat16",
    )
    assert weights_path.name == "navigation.safetensors" and weights_path.is_file()
    cfg_json = json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg_json["model_type"] == "memor_navigation"
    assert cfg_json["architectures"] == ["NavigationDecoder"]
    assert cfg_json["scale_target_mode"] == "standardized"
    assert cfg_json["scale_mean"] == pytest.approx(-0.25)
    assert cfg_json["scale_std"] == pytest.approx(0.75)

    reloaded_dec = NavigationDecoder.from_checkpoint(
        out_dir, device="cpu", compute_dtype=torch.bfloat16
    )
    assert reloaded_dec.head is not None
    assert reloaded_dec.head.layer_scale_folded is True
    assert reloaded_dec.head.kv_exporter.norm_folded is True
    assert reloaded_dec.head.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
    assert reloaded_dec.head.kv_exporter.projk.weight.dtype == torch.bfloat16
    assert reloaded_dec.head.pose_readout.proj.weight.dtype == torch.float32
    assert reloaded_dec.head.goal_encoder.layers[0].weight.dtype == torch.float32

    cfg_lp = replace(
        TINY_NAV_CONFIG,
        velocity_span_indicator=False,
        velocity_absent_token=False,
        scale_target_mode="learned_prior",
    )
    dec_lp = _make_tiny_nav_head(seed=21, config=cfg_lp)
    sd_lp = _make_training_nav_state_dict(dec_lp)
    conv_lp, inf_lp = convert_navigation_state_dict(sd_lp)
    assert inf_lp.velocity_span_indicator is False
    assert inf_lp.velocity_absent_token is False
    assert inf_lp.scale_target_mode == "learned_prior"
    assert "scale_prior.readout.weight" in conv_lp


# ---------------------------------------------------------------------------
# 3. Math parity helpers & VCTKVExporter is_standardized
# ---------------------------------------------------------------------------


def test_navigation_math_parity_helpers() -> None:
    vals = torch.tensor([0.0, 0.25, -1.5], dtype=torch.float32)
    emb = sinusoidal_scalar_embedding(vals, dim=256)
    assert emb.shape == (3, 256) and emb.dtype == torch.float32
    half = 128
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    angles = (vals * FLOW_TIME_EMBEDDING_SCALE)[:, None] * freqs[None, :]
    expected = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    assert torch.equal(emb, expected)

    rot = _rot_y(math.pi / 2.0)
    times_8 = nominal_capture_times(8, 0.5)
    assert times_8.tolist() == [-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]
    poses_8 = torch.eye(4, dtype=torch.float64).repeat(8, 1, 1)
    for i, t in enumerate(times_8.tolist()):
        poses_8[i, :3, :3] = rot
        poses_8[i, :3, 3] = torch.tensor([2.0 * t, -0.5 * t, 0.0], dtype=torch.float64)
    vel_8 = compute_history_velocity(poses_8.float(), times_8)
    expected_cam_vel = (rot.T @ torch.tensor([2.0, -0.5, 0.0], dtype=torch.float64)).float()
    torch.testing.assert_close(vel_8, expected_cam_vel, atol=1e-5, rtol=1e-5)

    times_j = torch.tensor([-1.4, -0.8, -0.3, 0.0], dtype=torch.float64)
    poses_j = torch.eye(4, dtype=torch.float64).repeat(4, 1, 1)
    poses_j[:, :3, 3] = torch.tensor(
        [[0.0, 0.0, -2.8], [0.0, 0.0, -1.6], [0.0, 0.0, -0.6], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    vel_j = compute_history_velocity(poses_j.float(), times_j)
    torch.testing.assert_close(vel_j, torch.tensor([0.0, 0.0, 2.0]), atol=1e-5, rtol=1e-5)

    times_2 = nominal_capture_times(2, 0.5)
    poses_2 = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    poses_2[0, :3, 3] = torch.tensor([0.0, 0.0, -1.5], dtype=torch.float64)
    vel_2 = compute_history_velocity(poses_2.float(), times_2)
    torch.testing.assert_close(vel_2, torch.tensor([0.0, 0.0, 3.0]), atol=1e-5, rtol=1e-5)

    vel_batched = compute_history_velocity(poses_8.float().unsqueeze(0), times_8.unsqueeze(0))
    assert vel_batched.shape == (1, 3) and torch.equal(vel_batched[0], vel_8)

    true_scale = 0.125
    src_hist = torch.eye(4, dtype=torch.float64).repeat(8, 1, 1)
    mem_hist = torch.eye(4, dtype=torch.float64).repeat(8, 1, 1)
    world_offset = torch.tensor([10.0, -3.0, 5.0], dtype=torch.float64)
    world_rot = _rot_y(0.7)
    for i in range(8):
        local_r = _rot_y(0.05 * i)
        local_t = torch.tensor([0.3 * i, 0.05 * i, 1.2 * i], dtype=torch.float64)
        src_hist[i, :3, :3] = world_rot @ local_r
        src_hist[i, :3, 3] = world_rot @ local_t + world_offset
        mem_hist[i, :3, :3] = local_r
        mem_hist[i, :3, 3] = local_t * true_scale

    fit = align_history_poses(src_hist, mem_hist)
    assert fit["accepted"] is True and fit["reason"] == "accepted"
    assert fit["scale"] == pytest.approx(true_scale, rel=1e-6)
    assert fit["relative_residual"] < 1e-12
    assert fit["rotation_error_deg"] < 1e-6

    stationary = torch.eye(4, dtype=torch.float64).repeat(8, 1, 1)
    stationary[:, 2, 3] = torch.linspace(0.0, 0.01, 8, dtype=torch.float64)
    fit_stat = align_history_poses(stationary, mem_hist)
    assert fit_stat["accepted"] is False
    assert fit_stat["reason"] == "insufficient_history_translation_for_scale"
    assert fit_stat["scale"] is None

    bad_trans = mem_hist.clone()
    bad_trans[0, :3, 3] += torch.tensor([5.0, -5.0, 5.0], dtype=torch.float64)
    fit_t_bad = align_history_poses(src_hist, bad_trans)
    assert fit_t_bad["accepted"] is False
    assert fit_t_bad["reason"] == "translation_alignment_mismatch"

    bad_rot = mem_hist.clone()
    for i in range(7):
        bad_rot[i, :3, :3] = bad_rot[i, :3, :3] @ _rot_y(math.radians(30.0))
    fit_r_bad = align_history_poses(src_hist, bad_rot)
    assert fit_r_bad["accepted"] is False
    assert fit_r_bad["reason"] == "rotation_alignment_mismatch"

    trajs = torch.eye(4, dtype=torch.float32).repeat(4, 16, 1, 1)
    for draw_idx, x_val in enumerate((0.8, 1.0, 3.0, 10.0)):
        trajs[draw_idx, :, 0, 3] = x_val
    assert medoid_trajectory_index(trajs) == 2

    nav_head = _make_tiny_nav_head(seed=22)
    raw = torch.randn(32, TINY_NAV_CONFIG.embed_dim, generator=torch.Generator().manual_seed(22))
    standardized = torch.nn.functional.layer_norm(
        raw.float(), (TINY_NAV_CONFIG.embed_dim,), eps=TINY_NAV_CONFIG.norm_eps
    )
    k_raw, v_raw = nav_head.kv_exporter(raw, compute_dtype=torch.float32, is_standardized=False)
    k_std, v_std = nav_head.kv_exporter(
        standardized, compute_dtype=torch.float32, is_standardized=True
    )
    torch.testing.assert_close(k_std, k_raw, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v_std, v_raw, atol=1e-6, rtol=1e-6)

    folded_head = copy.deepcopy(nav_head)
    fold_navigation_decoder_weights(folded_head)
    assert folded_head.kv_exporter.norm_folded is True
    kf_raw, vf_raw = folded_head.kv_exporter(
        raw, compute_dtype=torch.float32, is_standardized=False
    )
    kf_std, vf_std = folded_head.kv_exporter(
        standardized, compute_dtype=torch.float32, is_standardized=True
    )
    torch.testing.assert_close(kf_raw, k_raw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vf_raw, v_raw, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(kf_std, kf_raw, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(vf_std, vf_raw, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 4. Loading, schema parity, folding, BF16 cast, W8A16 quantization
# ---------------------------------------------------------------------------


def test_navigation_loading_folding_bf16_and_w8a16(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tiny_checkpoint_dir: Path,
    tiny_checkpoint_path: Path,
    tmp_path: Path,
) -> None:
    # Combined core checkpoint schema (Memor trunk + GeometryDecoder) remains exactly 697 keys!
    with torch.device("meta"):
        full_cfg = MemorConfig()
        assert (
            len(Memor(full_cfg).state_dict())
            + len(GeometryDecoder.from_config(full_cfg).state_dict())
            == 697
        )

    nav_head = _make_tiny_nav_head(seed=30)
    nav_dir = tmp_path / "nav_ckpt"
    nav_path = _save_nav_checkpoint(nav_head, nav_dir)

    from memor import navigate_scene

    # Load independently from file and directory (no geometry= wiring!).
    nav_file = NavigationDecoder.from_checkpoint(nav_path, device="cpu")
    nav_from_dir = NavigationDecoder.from_checkpoint(nav_dir, device="cpu")
    assert nav_file.head is not None and nav_from_dir.head is not None
    for k, v in nav_head.state_dict().items():
        assert torch.equal(nav_file.head.state_dict()[k], v)
        assert torch.equal(nav_from_dir.head.state_dict()[k], v)

    # Co-located navigation.safetensors beside Memor's config.json loads without config collision.
    colocated_nav = _save_nav_checkpoint(nav_head, tiny_checkpoint_dir, write_config=False)
    nav_coloc = NavigationDecoder.from_checkpoint(colocated_nav, device="cpu")
    assert nav_coloc.head is not None
    assert nav_coloc.config.embed_dim == nav_head.config.embed_dim
    assert nav_coloc.config.vct_depth == nav_head.config.vct_depth
    assert nav_coloc.config.goal_intermediate_dims == nav_head.config.goal_intermediate_dims
    for k, v in nav_head.state_dict().items():
        assert torch.equal(nav_coloc.head.state_dict()[k], v)

    # Embed-dim mismatch raises clear ValueError at decode time against SceneMemory.
    bad_nav = _make_tiny_nav_head(
        seed=31, config=replace(TINY_NAV_CONFIG, embed_dim=128, num_heads=4)
    )
    bad_nav_path = _save_nav_checkpoint(bad_nav, tmp_path / "bad_nav")
    bad_nav_dec = NavigationDecoder.from_checkpoint(bad_nav_path, device="cpu")

    # Weight folding parity on navigation decoder via shared load options dict.
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(32))
    goal = torch.tensor([0.5, 0.0, 2.0])

    with tiny_model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        with pytest.raises(ValueError, match="embed_dim"):
            navigate_scene(mem, navigator=bad_nav_dec, geometry=tiny_geometry, goal=goal, seed=42)
        ref_nav = navigate_scene(
            mem, navigator=nav_file, geometry=tiny_geometry, goal=goal, seed=42
        )

    folded_model = copy.deepcopy(tiny_model)
    folded_model.fold_weights_()
    folded_geom = copy.deepcopy(tiny_geometry)
    folded_geom.fold_weights_()
    folded_nav_dec = NavigationDecoder.from_checkpoint(
        nav_path, config={"device": "cpu", "fold_weights": True}
    )
    assert folded_nav_dec.head is not None
    assert folded_nav_dec.head.layer_scale_folded is True
    assert folded_nav_dec.head.kv_exporter.norm_folded is True
    with folded_model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        folded_nav = navigate_scene(
            mem, navigator=folded_nav_dec, geometry=folded_geom, goal=goal, seed=42
        )
    torch.testing.assert_close(folded_nav.trajectories, ref_nav.trajectories, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(folded_nav.log_rms, ref_nav.log_rms, atol=1e-4, rtol=1e-4)

    # Shared BF16 + folding options dict applies identically to Memor and NavigationDecoder.
    bf16_opts = {
        "device": "cpu",
        "compute_dtype": torch.bfloat16,
        "fold_weights": True,
        "store_weights_in_compute_dtype": True,
    }
    _ = Memor.from_checkpoint(tiny_checkpoint_path, config=bf16_opts)
    loaded_nav_dec = NavigationDecoder.from_checkpoint(nav_path, config=bf16_opts)
    assert loaded_nav_dec.head is not None
    loaded_nav = loaded_nav_dec.head
    assert loaded_nav.layer_scale_folded is True
    assert loaded_nav.kv_exporter.norm_folded is True
    assert loaded_nav.kv_exporter.projk.weight.dtype == torch.bfloat16
    assert loaded_nav.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
    for mod in (
        loaded_nav.velocity_embed,
        loaded_nav.image_summary_embed,
        loaded_nav.capture_time_embed[0],
        loaded_nav.pose_embed,
        loaded_nav.time_embed[0],
        loaded_nav.goal_encoder.layers[0],
        loaded_nav.scale_embed,
        loaded_nav.scale_readout,
        loaded_nav.pose_readout.proj,
        loaded_nav.pose_readout.output_proj,
    ):
        assert mod.weight.dtype == torch.float32

    # W8A16 quantization via shared backend dict + explicit quantize=True.
    quant_model = copy.deepcopy(tiny_model)
    quant_model.fold_weights_()
    quantize_model_weights(quant_model)
    quant_geom = copy.deepcopy(tiny_geometry)
    quant_geom.fold_weights_()
    quant_geom.quantize_w8a16_()
    assert has_w8a16_weights(quant_model)
    q_nav_dec = NavigationDecoder.from_checkpoint(
        nav_path, config={"device": "cpu", "backend": "accelerated_w8a16_kv8"}
    )
    assert q_nav_dec.head is not None
    q_nav = q_nav_dec.head
    assert isinstance(q_nav.kv_exporter.projk, W8A16Linear)
    assert isinstance(q_nav.blocks[0].attn.qkv, W8A16Linear)
    assert isinstance(q_nav.blocks[0].cross_attn.projq, W8A16Linear)
    assert isinstance(q_nav.blocks[0].mlp.w12, W8A16Linear)
    assert not isinstance(q_nav.pose_readout.proj, W8A16Linear)
    assert not isinstance(q_nav.velocity_embed, W8A16Linear)
    assert not isinstance(q_nav.goal_encoder.layers[0], W8A16Linear)
    with quant_model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        q_pred = navigate_scene(mem, navigator=q_nav_dec, geometry=quant_geom, goal=goal, seed=42)
    assert q_pred.trajectories.shape == (4, 16, 4, 4)
    assert q_pred.trajectories.dtype == torch.float32
    assert torch.isfinite(q_pred.trajectories).all()

    # Explicit quantize=True on standalone NavigationDecoder quantizes only the navigation head.
    q_only_dec = NavigationDecoder.from_checkpoint(nav_path, quantize=True, device="cpu")
    assert q_only_dec.head is not None
    assert isinstance(q_only_dec.head.blocks[0].attn.qkv, W8A16Linear)
    assert isinstance(q_only_dec.head.kv_exporter.projk, W8A16Linear)
    assert not isinstance(tiny_model.encoder.blocks[0].attn.qkv, W8A16Linear)

    # Standalone cast_navigation_decoder_weights rejects non-eval & non-reduced dtypes.
    raw_nav = _make_tiny_nav_head(seed=33)
    raw_nav.train()
    with pytest.raises(ValueError, match="eval-mode"):
        cast_navigation_decoder_weights(raw_nav, torch.bfloat16)
    raw_nav.eval()
    with pytest.raises(ValueError, match="bfloat16 or float16"):
        cast_navigation_decoder_weights(raw_nav, torch.float32)


# ---------------------------------------------------------------------------
# 5. All 4 backends (bidirectional + extend) on CPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend",
    ["exact_eager", "exact_optimized", "accelerated", "accelerated_w8a16_kv8"],
)
def test_navigation_all_backends_and_extend_cpu(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
    backend: str,
) -> None:
    from memor import navigate_scene

    nav_head = _make_tiny_nav_head(seed=40)
    nav_path = _save_nav_checkpoint(nav_head, tmp_path / f"nav_{backend}")
    images = torch.rand(6, 3, 32, 32, generator=torch.Generator().manual_seed(40))
    goal = torch.tensor([0.3, -0.1, 1.8])

    ref_nav = NavigationDecoder.from_checkpoint(nav_path, device="cpu")
    with tiny_model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_eager", routing="dense", embedding_dtype=torch.float32
        ),
    ) as ref_mem:
        ref_bi = navigate_scene(
            ref_mem, navigator=ref_nav, geometry=tiny_geometry, goal=goal, seed=123
        )
        ref_mem.extend(images[4:6])
        ref_ext = navigate_scene(
            ref_mem, navigator=ref_nav, geometry=tiny_geometry, goal=goal, seed=123
        )

    model = copy.deepcopy(tiny_model)
    geom = copy.deepcopy(tiny_geometry)
    cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
        embedding_dtype=torch.float32,
        accelerated=(
            AcceleratedConfig.from_preset(backend, vct_dense_token_threshold=100_000)  # type: ignore[arg-type]
            if backend in ("accelerated", "accelerated_w8a16_kv8")
            else None
        ),
    )
    with torch.inference_mode():
        with model.build_memory(images[:4], config=cfg) as mem:
            nav = NavigationDecoder.from_checkpoint(nav_path, config=cfg, device="cpu")
            assert mem.backend == backend
            pred_bi = navigate_scene(mem, navigator=nav, geometry=geom, goal=goal, seed=123)
            assert isinstance(pred_bi, NavigationPrediction)
            assert pred_bi.trajectories.shape == (4, 16, 4, 4)
            assert pred_bi.trajectories.dtype == torch.float32
            assert pred_bi.log_rms.shape == (4,) and pred_bi.log_rms.dtype == torch.float32
            assert torch.isfinite(pred_bi.trajectories).all()
            assert pred_bi.history_view_indices == (0, 1, 2, 3)

            mem.extend(images[4:6])
            assert mem.has_causal_cache is True
            pred_ext = navigate_scene(mem, navigator=nav, geometry=geom, goal=goal, seed=123)
            assert pred_ext.trajectories.shape == (4, 16, 4, 4)
            assert torch.isfinite(pred_ext.trajectories).all()
            assert pred_ext.history_view_indices == (0, 1, 2, 3, 4, 5)

    tol = 2e-2 if backend == "accelerated_w8a16_kv8" else 1e-4
    torch.testing.assert_close(pred_bi.trajectories, ref_bi.trajectories, atol=tol, rtol=tol)
    torch.testing.assert_close(pred_bi.log_rms, ref_bi.log_rms, atol=tol, rtol=tol)
    torch.testing.assert_close(pred_ext.trajectories, ref_ext.trajectories, atol=tol, rtol=tol)
    torch.testing.assert_close(pred_ext.log_rms, ref_ext.log_rms, atol=tol, rtol=tol)

    if backend == "exact_optimized":
        paged_cfg = InferenceConfig(
            backend="exact_optimized",
            routing="dense",
            embedding_dtype=torch.float32,
            vct_cache_bytes=64 << 20,
        )
        with tiny_model.build_memory(images[:4], config=paged_cfg) as pmem:
            paged_bi = navigate_scene(
                pmem, navigator=ref_nav, geometry=tiny_geometry, goal=goal, seed=123
            )
        torch.testing.assert_close(paged_bi.trajectories, ref_bi.trajectories, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(paged_bi.log_rms, ref_bi.log_rms, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 6. On-the-fly vs persistent navigation KV lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_navigation_kv_on_the_fly_vs_persistent_lifecycle(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    from memor import navigate_scene

    nav_head = _make_tiny_nav_head(seed=50)
    nav_path = _save_nav_checkpoint(nav_head, tmp_path / f"nav_kv_{backend}")
    nav_otf = NavigationDecoder.from_checkpoint(nav_path, persist_kv=False, device="cpu")
    assert nav_otf.head is not None

    exporter_calls = 0
    orig_exporter_forward = nav_otf.head.kv_exporter.forward

    def counted_exporter(*args, **kwargs):
        nonlocal exporter_calls
        exporter_calls += 1
        return orig_exporter_forward(*args, **kwargs)

    monkeypatch.setattr(nav_otf.head.kv_exporter, "forward", counted_exporter)

    images = torch.rand(5, 3, 32, 32, generator=torch.Generator().manual_seed(50))
    goal = torch.tensor([0.2, 0.0, 1.5])

    # A. Default persist_kv=False: projects ONCE per call across all steps/draws & frees!
    with tiny_model.build_memory(
        images[:3],
        config=InferenceConfig(backend=backend, routing="dense"),  # type: ignore[arg-type]
    ) as mem:
        assert mem.get_cached(nav_otf._kv_cache_key) is None
        p1 = navigate_scene(
            mem,
            navigator=nav_otf,
            geometry=tiny_geometry,
            goal=goal,
            steps=5,
            num_samples=3,
            seed=7,
        )
        assert exporter_calls == 1
        assert mem.get_cached(nav_otf._kv_cache_key) is None

        p2 = navigate_scene(
            mem,
            navigator=nav_otf,
            geometry=tiny_geometry,
            goal=goal,
            steps=5,
            num_samples=3,
            seed=7,
        )
        assert exporter_calls == 2
        assert mem.get_cached(nav_otf._kv_cache_key) is None
        assert torch.equal(p1.trajectories, p2.trajectories)

        # Per-call persist_kv=True caches even when NavigationDecoder.persist_kv=False.
        p3 = navigate_scene(
            mem,
            navigator=nav_otf,
            geometry=tiny_geometry,
            goal=goal,
            steps=5,
            num_samples=3,
            seed=7,
            persist_kv=True,
        )
        assert exporter_calls == 3
        assert mem.get_cached(nav_otf._kv_cache_key) is not None
        p4 = navigate_scene(
            mem,
            navigator=nav_otf,
            geometry=tiny_geometry,
            goal=goal,
            steps=5,
            num_samples=3,
            seed=7,
        )
        assert exporter_calls == 3  # reused cache!
        assert torch.equal(p3.trajectories, p4.trajectories)

        nav_otf.free_cache(mem)
        assert mem.get_cached(nav_otf._kv_cache_key) is None

        # Exception during sampling with persist_kv=False still frees temp KV in finally:.
        with monkeypatch.context() as mp:

            def boom(*_args, **_kwargs):
                raise RuntimeError("injected sample failure")

            mp.setattr(nav_otf.head, "sample", boom)
            with pytest.raises(RuntimeError, match="injected sample failure"):
                navigate_scene(
                    mem, navigator=nav_otf, geometry=tiny_geometry, goal=goal, persist_kv=False
                )
        assert mem.get_cached(nav_otf._kv_cache_key) is None

        # Streamed LSE-merged _make_navigation_kv_read (L > _NAV_KV_SLICE_TOKENS) matches exact!
        import memor.decoders.navigation as nav_dec_mod

        with monkeypatch.context() as mp:
            mp.setattr(nav_dec_mod, "_NAV_KV_SLICE_TOKENS", 7)
            p_sliced = navigate_scene(
                mem,
                navigator=nav_otf,
                geometry=tiny_geometry,
                goal=goal,
                steps=5,
                num_samples=3,
                seed=7,
            )
        torch.testing.assert_close(p_sliced.trajectories, p1.trajectories, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_sliced.log_rms, p1.log_rms, atol=1e-5, rtol=1e-5)

    # B. persist_kv=True: caches, skips reprojection, invalidates on extend & close.
    nav_persist = NavigationDecoder.from_checkpoint(nav_path, persist_kv=True, device="cpu")
    assert nav_persist.head is not None
    exporter_calls = 0
    orig_p_forward = nav_persist.head.kv_exporter.forward

    def counted_p_exporter(*args, **kwargs):
        nonlocal exporter_calls
        exporter_calls += 1
        return orig_p_forward(*args, **kwargs)

    monkeypatch.setattr(nav_persist.head.kv_exporter, "forward", counted_p_exporter)

    mem = tiny_model.build_memory(
        images[:3],
        config=InferenceConfig(backend=backend, routing="dense"),  # type: ignore[arg-type]
    )
    first = navigate_scene(
        mem,
        navigator=nav_persist,
        geometry=tiny_geometry,
        goal=goal,
        steps=4,
        num_samples=2,
        seed=9,
    )
    assert exporter_calls == 1
    assert mem.get_cached(nav_persist._kv_cache_key) is not None

    second = navigate_scene(
        mem,
        navigator=nav_persist,
        geometry=tiny_geometry,
        goal=goal,
        steps=4,
        num_samples=2,
        seed=9,
    )
    assert exporter_calls == 1
    assert torch.equal(first.trajectories, second.trajectories)

    # extend() invalidates cached navigation KV automatically via SceneMemory's epoch cache.
    mem.extend(images[3:5])
    assert mem.get_cached(nav_persist._kv_cache_key) is None
    after_ext = navigate_scene(
        mem,
        navigator=nav_persist,
        geometry=tiny_geometry,
        goal=goal,
        steps=4,
        num_samples=2,
        seed=9,
    )
    assert mem.get_cached(nav_persist._kv_cache_key) is not None
    calls_after_ext = exporter_calls
    assert calls_after_ext >= 2
    after_ext_2 = navigate_scene(
        mem,
        navigator=nav_persist,
        geometry=tiny_geometry,
        goal=goal,
        steps=4,
        num_samples=2,
        seed=9,
    )
    assert exporter_calls == calls_after_ext
    assert torch.equal(after_ext.trajectories, after_ext_2.trajectories)

    # free_cache() clears cache; close() clears & guards subsequent free_cache().
    nav_persist.free_cache(mem)
    assert mem.get_cached(nav_persist._kv_cache_key) is None
    navigate_scene(
        mem,
        navigator=nav_persist,
        geometry=tiny_geometry,
        goal=goal,
        steps=2,
        num_samples=2,
        seed=9,
    )
    assert mem.get_cached(nav_persist._kv_cache_key) is not None
    mem.close()
    with pytest.raises(RuntimeError, match="closed"):
        nav_persist.free_cache(mem)


# ---------------------------------------------------------------------------
# 7. Goals, coordinate frames, metric/unscaled, history_poses, N>8, NPZ
# ---------------------------------------------------------------------------


def test_navigation_goals_frames_scales_history_and_npz(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memor import navigate_scene

    nav_head = _make_tiny_nav_head(seed=60)
    nav_path = _save_nav_checkpoint(nav_head, tmp_path / "nav_full")
    images = torch.rand(10, 3, 32, 32, generator=torch.Generator().manual_seed(60))

    nav = NavigationDecoder.from_checkpoint(nav_path, device="cpu")

    # Direct NavigationDecoder.decode with metric=True & no cached/explicit scale raises ValueError.
    with tiny_model.build_memory(images[:3], backend="exact_eager", routing="dense") as mem_ng:
        raw_hist = tiny_geometry.decode_poses(
            mem_ng, [0, 1, 2], metric=False, relative_to_first_view=False
        )
        with pytest.raises(ValueError, match="metric scale"):
            nav.decode(mem_ng, memor_history_poses=raw_hist, metric=True)

    # < min_history_views (1 view) raises ValueError.
    with tiny_model.build_memory(images[:1], backend="exact_eager", routing="dense") as mem_1v:
        with pytest.raises(ValueError, match="at least 2 views"):
            navigate_scene(mem_1v, navigator=nav, geometry=tiny_geometry)

    # Spy on scale_decoder to prove metric=False skips scale_decoder!
    scale_calls = 0
    orig_scale = tiny_geometry.scale_decoder.forward

    def spy_scale(*args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scale(*args, **kwargs)

    monkeypatch.setattr(tiny_geometry.scale_decoder, "forward", spy_scale)

    # N = 10 > 8 views: default history_view_indices selects last 8 views (2..9).
    with tiny_model.build_memory(images, backend="exact_eager", routing="dense") as mem:
        pred_unscaled = navigate_scene(
            mem, navigator=nav, geometry=tiny_geometry, goal=None, metric=False, seed=11
        )
        assert scale_calls == 0
        assert pred_unscaled.goal_memor is None
        assert pred_unscaled.metric is False
        assert pred_unscaled.scale == pytest.approx(1.0)
        assert pred_unscaled.history_view_indices == (2, 3, 4, 5, 6, 7, 8, 9)
        assert pred_unscaled.trajectories.shape == (4, 16, 4, 4)
        assert pred_unscaled.medoid_trajectory.shape == (16, 4, 4)
        assert isinstance(pred_unscaled.medoid_index, int)
        torch.testing.assert_close(
            pred_unscaled.timestamps,
            torch.arange(1, 17, dtype=torch.float32) * 0.5,
        )

        custom_pred = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=[0.4, 0.0, 2.0],
            history_view_indices=[0, 2, 5, 9],
            capture_times=[-1.55, -1.02, -0.48, 1e-8],
            seed=12,
        )
        assert custom_pred.history_view_indices == (0, 2, 5, 9)
        assert scale_calls == 1

        geom_v0 = tiny_geometry.decode(mem)
        geom_memor = geom_v0.to_memor_coordinate()
        assert geom_memor.relative_to_first_view is False and geom_memor.metric is True
        geom_native = tiny_geometry.decode(mem, metric=True, relative_to_first_view=False)
        torch.testing.assert_close(
            geom_memor.camera_to_world, geom_native.camera_to_world, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(geom_memor.points, geom_native.points, atol=1e-5, rtol=1e-5)

        t_v0_curr = geom_v0.camera_to_world[9]
        t_memor_curr = geom_memor.camera_to_world[9]
        goal_cam = torch.tensor([0.3, -0.1, 2.5], dtype=torch.float32)
        goal_v0 = t_v0_curr[:3, :3] @ goal_cam + t_v0_curr[:3, 3]
        goal_memor = geom_v0.to_memor_coordinate(goal_v0)
        goal_memor_via_dec = tiny_geometry.to_memor_coordinate(mem, goal_v0)
        torch.testing.assert_close(goal_memor, goal_memor_via_dec, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            goal_memor, t_memor_curr[:3, :3] @ goal_cam + t_memor_curr[:3, 3], atol=1e-5, rtol=1e-5
        )

        pred_memor = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=goal_memor,
            goal_frame="memor",
            metric=True,
            seed=17,
        )
        pred_cam = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=goal_cam,
            goal_frame="current_camera",
            metric=True,
            seed=17,
        )
        assert pred_memor.goal_frame == "memor"
        assert pred_cam.goal_frame == "current_camera"
        assert pred_memor.goal_memor is not None and pred_cam.goal_memor is not None
        torch.testing.assert_close(pred_memor.goal_memor, pred_cam.goal_memor, atol=1e-5, rtol=1e-5)
        expected_memor_trajs = t_memor_curr @ pred_cam.trajectories
        torch.testing.assert_close(
            pred_memor.trajectories, expected_memor_trajs, atol=1e-4, rtol=1e-4
        )

        pred_v0 = pred_memor.to_first_view_coordinate()
        assert pred_v0.goal_frame == "first_view"
        torch.testing.assert_close(
            pred_v0.trajectories, t_v0_curr @ pred_cam.trajectories, atol=1e-4, rtol=1e-4
        )
        pred_back = pred_v0.to_memor_coordinate()
        assert pred_back.goal_frame == "memor"
        torch.testing.assert_close(
            pred_back.trajectories, pred_memor.trajectories, atol=1e-4, rtol=1e-4
        )
        pred_cam_to_memor = pred_cam.to_memor_coordinate()
        assert pred_cam_to_memor.goal_frame == "memor"
        torch.testing.assert_close(
            pred_cam_to_memor.trajectories, pred_memor.trajectories, atol=1e-4, rtol=1e-4
        )

        s_val = float(tiny_geometry.scale(mem).item())
        pred_cam_unscaled = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=goal_cam / s_val,
            goal_frame="current_camera",
            metric=False,
            seed=17,
        )
        torch.testing.assert_close(
            pred_cam_unscaled.trajectories[..., :3, 3] * s_val,
            pred_cam.trajectories[..., :3, 3],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            pred_cam_unscaled.trajectories[..., :3, :3],
            pred_cam.trajectories[..., :3, :3],
            atol=1e-6,
            rtol=1e-6,
        )
        with pytest.raises(ValueError, match="without passing `scale`"):
            pred_cam_unscaled.to_memor_coordinate()
        pred_unscaled_lifted = tiny_geometry.to_memor_coordinate(mem, pred_cam_unscaled)
        assert pred_unscaled_lifted.goal_frame == "memor" and pred_unscaled_lifted.metric is True
        torch.testing.assert_close(
            pred_unscaled_lifted.trajectories, pred_memor.trajectories, atol=1e-4, rtol=1e-4
        )

        poses_v0 = tiny_geometry.decode_poses(mem, metric=True, relative_to_first_view=True)
        poses_memor = poses_v0.to_memor_coordinate()
        poses_native = tiny_geometry.decode_poses(mem, metric=True, relative_to_first_view=False)
        assert poses_memor.relative_to_first_view is False and poses_memor.metric is True
        torch.testing.assert_close(
            poses_memor.camera_to_world, poses_native.camera_to_world, atol=1e-5, rtol=1e-5
        )

        goals_batch = torch.stack([goal_cam, goal_cam * 2.0, torch.tensor([-0.5, 0.2, 1.0])])
        per_row_seeds = list(range(100, 100 + 3 * 4))
        pred_batch = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=goals_batch,
            goal_frame="current_camera",
            num_samples=4,
            seed=per_row_seeds,
        )
        assert pred_batch.trajectories.shape == (3, 4, 16, 4, 4)
        assert pred_batch.log_rms.shape == (3, 4)
        assert isinstance(pred_batch.medoid_index, list) and len(pred_batch.medoid_index) == 3
        assert pred_batch.medoid_trajectory.shape == (3, 16, 4, 4)
        assert pred_batch.goal_memor is not None and pred_batch.goal_memor.shape == (3, 3)

        pred_single_1 = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=goals_batch[1],
            goal_frame="current_camera",
            num_samples=4,
            seed=per_row_seeds[4:8],
        )
        torch.testing.assert_close(
            pred_batch.trajectories[1], pred_single_1.trajectories, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            pred_batch.log_rms[1], pred_single_1.log_rms, atol=1e-5, rtol=1e-5
        )

        memor_hist = tiny_geometry.decode_poses(
            mem, [2, 3, 4, 5, 6, 7, 8, 9], metric=False, relative_to_first_view=False
        ).camera_to_world.double()
        ext_metres_per_memor = 5.0
        ext_world_rot = _rot_y(0.4)
        ext_world_offset = torch.tensor([3.0, -1.0, 2.0], dtype=torch.float64)
        ext_hist = memor_hist.clone()
        ext_hist[:, :3, :3] = ext_world_rot @ memor_hist[:, :3, :3]
        ext_hist[:, :3, 3] = (
            memor_hist[:, :3, 3] * ext_metres_per_memor
        ) @ ext_world_rot.T + ext_world_offset
        ext_curr = ext_hist[-1].float()
        ext_goal_world = (
            ext_curr[:3, :3] @ (goal_cam / s_val * ext_metres_per_memor) + ext_curr[:3, 3]
        )
        pred_ext = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=ext_goal_world,
            history_poses=ext_hist.float(),
            source_translation_floor=1e-6,
            memor_translation_floor=1e-6,
            seed=17,
        )
        assert pred_ext.goal_frame == "external"
        assert pred_ext.alignment is not None and pred_ext.alignment["accepted"] is True
        assert pred_ext.scale == pytest.approx(ext_metres_per_memor, rel=1e-4)
        with pytest.raises(ValueError, match="external-odometry"):
            pred_ext.to_memor_coordinate()
        with pytest.raises(ValueError, match="external-odometry"):
            pred_ext.to_first_view_coordinate()

        stationary_ext = torch.eye(4).repeat(8, 1, 1)
        with pytest.raises(ValueError, match="insufficient_history_translation_for_scale"):
            navigate_scene(
                mem,
                navigator=nav,
                geometry=tiny_geometry,
                goal=ext_goal_world,
                history_poses=stationary_ext,
                source_translation_floor=0.5,
                memor_translation_floor=1e-6,
            )

        term_pred = navigate_scene(
            mem,
            navigator=nav,
            geometry=tiny_geometry,
            goal=goal_cam,
            goal_frame="current_camera",
            terminal_clean_projection=True,
            seed=17,
        )
        assert torch.isfinite(term_pred.trajectories).all()

        _assert_npz_roundtrip(pred_unscaled.to_numpy(), tmp_path / "nav_null.npz")
        _assert_npz_roundtrip(pred_memor.to_numpy(), tmp_path / "nav_single.npz")
        _assert_npz_roundtrip(pred_v0.to_numpy(), tmp_path / "nav_v0.npz")
        _assert_npz_roundtrip(pred_batch.to_numpy(), tmp_path / "nav_batched.npz")
        _assert_npz_roundtrip(pred_ext.to_numpy(), tmp_path / "nav_ext.npz")

        with pytest.raises(ValueError, match="goal_frame"):
            navigate_scene(
                mem,
                navigator=nav,
                geometry=tiny_geometry,
                goal=goal_cam,
                goal_frame="world",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="strictly increasing"):
            navigate_scene(
                mem,
                navigator=nav,
                geometry=tiny_geometry,
                capture_times=[-1.0, -1.0, 0.0],
                history_view_indices=[0, 1, 2],
            )
        with pytest.raises(ValueError, match="end at 0.0"):
            navigate_scene(
                mem,
                navigator=nav,
                geometry=tiny_geometry,
                capture_times=[-1.0, -0.5, 0.1],
                history_view_indices=[0, 1, 2],
            )

    for mode in ("standardized", "learned_prior"):
        cfg_mode = replace(
            TINY_NAV_CONFIG,
            scale_target_mode=mode,  # type: ignore[arg-type]
            scale_mean=0.3 if mode == "standardized" else 0.0,
            scale_std=0.5 if mode == "standardized" else 1.0,
        )
        head_mode = _make_tiny_nav_head(seed=65, config=cfg_mode)
        nav_mode = NavigationDecoder(head_mode)
        with tiny_model.build_memory(images[:4], backend="exact_eager", routing="dense") as mem_m:
            pred_m = navigate_scene(
                mem_m, navigator=nav_mode, geometry=tiny_geometry, goal=[0.2, 0.0, 1.0], seed=5
            )
            assert pred_m.trajectories.shape == (4, 16, 4, 4)
            assert torch.isfinite(pred_m.trajectories).all()

    kv_zeros = lambda q, _scale: torch.zeros_like(q)  # noqa: E731
    dec_v = _make_tiny_nav_head(seed=66)
    c_present, _ = dec_v.forward_step(
        kv_zeros,
        torch.zeros(2, 16, 7),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2, 3),
        goal_valid=torch.ones(2, dtype=torch.bool),
        history_velocity=torch.ones(2, 3),
        image_summaries=torch.zeros(2, 3, TINY_NAV_CONFIG.embed_dim),
        capture_times=nominal_capture_times(3, 0.5).unsqueeze(0).expand(2, 3),
        compute_dtype=torch.float32,
        velocity_present=torch.tensor([True, False]),
    )
    assert c_present.shape == (2, 16, 7) and not torch.equal(c_present[0], c_present[1])

    dec_no_absent = _make_tiny_nav_head(
        seed=66, config=replace(TINY_NAV_CONFIG, velocity_absent_token=False)
    )
    with pytest.raises(ValueError, match="velocity_absent_token"):
        dec_no_absent.forward_step(
            kv_zeros,
            torch.zeros(1, 16, 7),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1, 3),
            goal_valid=torch.ones(1, dtype=torch.bool),
            history_velocity=torch.zeros(1, 3),
            image_summaries=torch.zeros(1, 3, TINY_NAV_CONFIG.embed_dim),
            capture_times=nominal_capture_times(3, 0.5).unsqueeze(0),
            compute_dtype=torch.float32,
            velocity_present=torch.tensor([False]),
        )

    dec_zero = _make_tiny_nav_head(seed=67)
    with torch.no_grad():
        dec_zero.pose_readout.output_proj.weight.zero_()
        dec_zero.pose_readout.output_proj.bias.zero_()
    zero_poses, _ = dec_zero.sample(
        kv_zeros,
        goal_position=torch.zeros(1, 3),
        goal_valid=torch.zeros(1, dtype=torch.bool),
        history_velocity=torch.zeros(1, 3),
        image_summaries=torch.zeros(1, 2, TINY_NAV_CONFIG.embed_dim),
        capture_times=nominal_capture_times(2, 0.5).unsqueeze(0),
        compute_dtype=torch.float32,
        num_samples=2,
        steps=1,
        terminal_clean_projection=True,
        seed=0,
    )
    torch.testing.assert_close(
        zero_poses[..., :3, :3],
        torch.eye(3).expand_as(zero_poses[..., :3, :3]),
        atol=1e-6,
        rtol=1e-6,
    )

    nav_src = Path(__file__).resolve().parents[1] / "memor" / "models" / "navigation.py"
    nav_tree = ast.parse(nav_src.read_text(encoding="utf-8"), filename=str(nav_src))
    for node in ast.walk(nav_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] != "scipy"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] != "scipy"


# ---------------------------------------------------------------------------
# 8. CUDA tests: all 4 backends, BF16 autocast, extend, persistent KV
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize(
    "backend",
    ["exact_eager", "exact_optimized", "accelerated", "accelerated_w8a16_kv8"],
)
def test_navigation_cuda_all_backends_and_bf16_autocast(
    tmp_path: Path,
    backend: str,
) -> None:
    skip_if_no_cuda()
    cfg = replace(
        TINY_MEMOR_CONFIG,
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    nav_cfg = replace(TINY_NAV_CONFIG, embed_dim=128, num_heads=2)
    base_model, base_geom = make_tiny_model_and_geometry(seed=70, config=cfg)
    nav_head = _make_tiny_nav_head(seed=70, config=nav_cfg)
    nav_path = _save_nav_checkpoint(nav_head, tmp_path / f"cuda_nav_{backend}")

    images = torch.rand(6, 3, 32, 32, generator=torch.Generator().manual_seed(70))
    goal = torch.tensor([0.3, -0.1, 1.8])

    from memor import navigate_scene

    ref_model = copy.deepcopy(base_model).cuda()
    ref_geom = copy.deepcopy(base_geom).to("cuda")
    ref_nav = NavigationDecoder.from_checkpoint(nav_path, device="cuda")
    with ref_model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_eager",
            routing="dense",
            compute_dtype=torch.bfloat16,
        ),
    ) as ref_mem:
        ref_bi = navigate_scene(ref_mem, navigator=ref_nav, geometry=ref_geom, goal=goal, seed=77)
        ref_mem.extend(images[4:6])
        ref_ext = navigate_scene(ref_mem, navigator=ref_nav, geometry=ref_geom, goal=goal, seed=77)

    model = copy.deepcopy(base_model).cuda()
    geom = copy.deepcopy(base_geom).to("cuda")
    inf_cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
        compute_dtype=torch.bfloat16,
        accelerated=(
            AcceleratedConfig.from_preset(backend, vct_dense_token_threshold=100_000)  # type: ignore[arg-type]
            if backend in ("accelerated", "accelerated_w8a16_kv8")
            else None
        ),
    )
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with model.build_memory(images[:4], config=inf_cfg) as mem:
            nav = NavigationDecoder.from_checkpoint(
                nav_path,
                persist_kv=(backend == "exact_optimized"),
                config=inf_cfg,
                device="cuda",
            )
            pred_bi = navigate_scene(mem, navigator=nav, geometry=geom, goal=goal, seed=77)
            assert pred_bi.trajectories.is_cuda
            assert pred_bi.trajectories.dtype == torch.float32
            assert pred_bi.log_rms.dtype == torch.float32
            assert pred_bi.timestamps.dtype == torch.float32
            assert torch.isfinite(pred_bi.trajectories).all()
            if backend == "exact_optimized":
                assert mem.get_cached(nav._kv_cache_key) is not None
                pred_bi_2 = navigate_scene(mem, navigator=nav, geometry=geom, goal=goal, seed=77)
                assert torch.equal(pred_bi.trajectories, pred_bi_2.trajectories)
            else:
                assert mem.get_cached(nav._kv_cache_key) is None

            mem.extend(images[4:6])
            assert mem.get_cached(nav._kv_cache_key) is None
            pred_ext = navigate_scene(mem, navigator=nav, geometry=geom, goal=goal, seed=77)
            assert pred_ext.trajectories.dtype == torch.float32
            assert torch.isfinite(pred_ext.trajectories).all()

    tol = 5e-2 if backend == "accelerated_w8a16_kv8" else 2e-2
    torch.testing.assert_close(pred_bi.trajectories, ref_bi.trajectories, atol=tol, rtol=tol)
    torch.testing.assert_close(pred_ext.trajectories, ref_ext.trajectories, atol=tol, rtol=tol)
