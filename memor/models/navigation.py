# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone Memor navigation head (temporal SE(3) pose-flow decoder).

Pure-PyTorch implementation of Memor's 4-layer VCT temporal pose-flow decoder
with a single shared navigation KV exporter, FP32 conditioning/readout heads,
Euler flow sampling, and pure-PyTorch FP64 geometric alignment helpers.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from torch import Tensor

from memor._device import fp64_device, to_fp64
from memor.config import NavigationConfig, ScaleTargetMode
from memor.models.blocks import KVReadFn, VCTBlock
from memor.models.decoders import VCTKVExporter
from memor.models.folding import (
    cast_navigation_decoder_weights,
    fold_navigation_decoder_weights,
)
from memor.models.memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_HUB_REPO_ID,
    resolve_pretrained_checkpoint,
)
from memor.utils.geometry import quaternion_to_rotation_matrix

FLOW_TIME_EMBEDDING_SCALE: float = 1000.0
DEFAULT_SOURCE_FLOOR_M: float = 0.48682
DEFAULT_MEMOR_FLOOR: float = 0.024194164315335352

DEFAULT_NAVIGATION_SUBFOLDER = "navigation"
DEFAULT_NAVIGATION_CHECKPOINT_FILENAME = "navigation.safetensors"
DEFAULT_NAVIGATION_CONFIG_FILENAME = "config.json"

_STATIONARY_REASON = "insufficient_history_translation_for_scale"


def sinusoidal_scalar_embedding(
    values: Tensor,
    dim: int = 256,
    max_period: float = 10000.0,
    input_scale: float = FLOW_TIME_EMBEDDING_SCALE,
) -> Tensor:
    """Embed a 1-D batch of scalars as FP32 ``[cos, sin]`` sinusoidal features of width ``dim``."""
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be a positive even integer, got {dim}.")
    with torch.autocast(device_type=values.device.type, enabled=False):
        half_dim = dim // 2
        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(half_dim, device=values.device, dtype=torch.float32)
            / half_dim
        )
        angles = (values.float() * input_scale)[:, None] * frequencies[None, :]
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class GoalEncoder(nn.Module):
    """MLP + final LayerNorm mapping 7-D goal ``[xyz, q_xyzw]`` to ``embed_dim``."""

    def __init__(
        self,
        in_chans: int = 7,
        embed_dim: int = 4096,
        intermediate_dims: Sequence[int] = (128, 256, 512),
    ) -> None:
        super().__init__()
        dims = [int(in_chans), *(int(d) for d in intermediate_dims), int(embed_dim)]
        if len(dims) < 3 or any(d <= 0 for d in dims):
            raise ValueError(f"Invalid GoalEncoder dimensions: {dims}.")
        self.in_chans = int(in_chans)
        self.embed_dim = int(embed_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(dims[idx], dims[idx + 1]) for idx in range(len(dims) - 1)]
        )
        self.act = nn.GELU()
        self.norm_layer = nn.LayerNorm(self.embed_dim, eps=1e-6)

    def forward(self, goal: Tensor) -> Tensor:
        x = goal
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        x = self.layers[-1](x)
        return self.norm_layer(x)


class NavigationPoseMLPHead(nn.Module):
    """Token MLP readout: ``proj (no ReLU) -> N x (Linear + ReLU) -> output_proj``."""

    def __init__(
        self,
        input_dim: int = 4096,
        output_dim: int = 7,
        hidden_dim: int = 512,
        num_mlp_layers: int = 2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.mlp = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
                for _ in range(num_mlp_layers)
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.proj(tokens)
        for layer in self.mlp:
            x = layer(x)
        return self.output_proj(x)


class ScalePriorHead(nn.Module):
    """Deterministic log-RMS prior from mean and current-view image summaries."""

    def __init__(self, embed_dim: int = 4096, hidden_dim: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(2 * embed_dim)
        self.hidden = nn.Linear(2 * embed_dim, hidden_dim)
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, summaries: Tensor) -> Tensor:
        with torch.autocast(device_type=summaries.device.type, enabled=False):
            x = torch.cat([summaries.float().mean(dim=1), summaries[:, -1].float()], dim=-1)
            return self.readout(F.gelu(self.hidden(self.norm(x)))).squeeze(-1)


# ---------------------------------------------------------------------------
# Pure-PyTorch geometric helpers (zero scipy dependency)
# ---------------------------------------------------------------------------


def nominal_capture_times(
    num_views: int,
    dt_s: float = 0.5,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Return nominal chronological history capture times ending at ``0.0`` (oldest first)."""
    if isinstance(num_views, bool) or not isinstance(num_views, int) or num_views < 2:
        raise ValueError(f"num_views must be an integer >= 2, got {num_views!r}.")
    if isinstance(dt_s, bool) or not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive and finite, got {dt_s!r}.")
    target_dev = torch.device(device) if device is not None else torch.device("cpu")
    eff_dev = fp64_device(target_dev) if dtype == torch.float64 else target_dev
    return torch.arange(-(num_views - 1), 1, device=eff_dev, dtype=dtype) * float(dt_s)


def compute_history_velocity(poses_memor: Tensor, capture_times: Tensor) -> Tensor:
    """Current-camera velocity in Memor units/s over the last 1 s (or the full observed span).

    Accepts either unbatched ``(V, 4, 4)`` poses + ``(V,)`` capture times (returning
    ``(3,)`` FP32) or batched ``(B, V, 4, 4)`` poses + ``(B, V)`` capture times
    (returning ``(B, 3)`` FP32). Linear interpolation and rotation run in FP64.
    """
    squeeze = poses_memor.ndim == 3
    if squeeze:
        poses = poses_memor.unsqueeze(0)
        times = capture_times.unsqueeze(0) if capture_times.ndim == 1 else capture_times
    else:
        poses = poses_memor
        times = capture_times

    if poses.ndim != 4 or poses.shape[2:] != (4, 4):
        raise ValueError(
            "Expected poses_memor of shape (V, 4, 4) or (B, V, 4, 4), "
            f"got {tuple(poses_memor.shape)}."
        )
    count = poses.shape[1]
    if count < 2:
        raise ValueError(f"compute_history_velocity requires at least 2 views, got {count}.")
    if times.shape != poses.shape[:2]:
        raise ValueError(
            f"capture_times shape {tuple(times.shape)} must match poses leading shape "
            f"{tuple(poses.shape[:2])}."
        )

    out_device = poses.device
    calc_device = fp64_device(out_device)
    with torch.autocast(device_type=calc_device.type, enabled=False):
        poses_c = to_fp64(poses).to(device=calc_device)
        times_f64 = to_fp64(times).to(device=calc_device).contiguous()
        if not bool(torch.isfinite(times_f64).all()) or not bool(
            (times_f64[:, 1:] > times_f64[:, :-1]).all()
        ):
            raise ValueError("capture_times must be finite and strictly increasing.")
        if not bool((times_f64[:, -1].abs() <= 1e-6).all()):
            raise ValueError("capture_times must end at 0.0.")
        span = (-times_f64[:, 0]).clamp(max=1.0)
        if not bool((span > 0.0).all()):
            raise ValueError("History needs at least one observation before the current view.")

        span_col = span[:, None]
        right = torch.searchsorted(times_f64, -span_col).clamp(1, count - 1)
        left = right - 1
        positions = poses_c[..., :3, 3]

        def gather_pos(index: Tensor) -> Tensor:
            return positions.gather(1, index[..., None].expand(-1, -1, 3)).squeeze(1)

        t0 = times_f64.gather(1, left)
        t1 = times_f64.gather(1, right)
        fraction = ((-span_col - t0) / (t1 - t0)).squeeze(1)
        start = gather_pos(left) + fraction[:, None] * (gather_pos(right) - gather_pos(left))
        displacement = (positions[:, -1] - start) / span_col
        vel = (
            (poses_c[:, -1, :3, :3].transpose(-1, -2) @ displacement[..., None])
            .squeeze(-1)
            .to(device=out_device, dtype=torch.float32)
        )
    return vel[0] if squeeze else vel


def _check_se3_history_f64(poses: Tensor, *, expected_count: int | None = None) -> Tensor:
    p = to_fp64(poses.detach())
    if (
        p.ndim != 3
        or p.shape[1:] != (4, 4)
        or (expected_count is not None and p.shape[0] != expected_count)
    ):
        raise ValueError(f"Expected (N, 4, 4) SE(3) poses, got shape {tuple(p.shape)}.")
    if p.shape[0] < 2:
        raise ValueError(f"History alignment requires at least 2 poses, got {p.shape[0]}.")
    if not bool(torch.isfinite(p).all()):
        raise ValueError("Invalid/nonfinite homogeneous poses.")
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=p.device, dtype=torch.float64)
    if not bool(torch.allclose(p[:, 3], bottom.expand_as(p[:, 3]), rtol=1e-5, atol=1e-7)):
        raise ValueError("Invalid homogeneous bottom row in SE(3) poses.")
    rot = p[:, :3, :3]
    eye3 = torch.eye(3, device=p.device, dtype=torch.float64).expand_as(rot)
    if not bool(torch.allclose(rot.transpose(-1, -2) @ rot, eye3, rtol=1e-5, atol=5e-4)):
        raise ValueError("Rotations must be proper orthonormal matrices.")
    ones = torch.ones(p.shape[0], device=p.device, dtype=torch.float64)
    if not bool(torch.allclose(torch.linalg.det(rot), ones, rtol=1e-5, atol=5e-4)):
        raise ValueError("Rotations must have determinant +1.")
    return p


def _current_relative_f64(poses: Tensor) -> Tensor:
    cur = poses[-1]
    rot_t = cur[:3, :3].transpose(-1, -2)
    rel = poses.clone()
    rel[:, :3, :3] = rot_t @ poses[:, :3, :3]
    rel[:, :3, 3] = (poses[:, :3, 3] - cur[:3, 3]) @ rot_t.transpose(-1, -2)
    return rel


def align_history_poses(
    source_history: Tensor,
    memor_history: Tensor,
    *,
    source_translation_floor: float = DEFAULT_SOURCE_FLOOR_M,
    memor_translation_floor: float = DEFAULT_MEMOR_FLOOR,
    max_relative_residual: float = 0.2,
    max_rotation_error_deg: float = 10.0,
    huber_relative_delta: float = 0.1,
) -> dict[str, Any]:
    """Fit source->Memor scale via 5-iteration FP64 Huber IRLS on observed history poses.

    Both histories are expressed relative to their final (current) camera frame
    without fitting any free rigid rotation or translation offset. Rotation error
    is computed directly via exact FP64 geodesic angle ``acos((trace(R) - 1) / 2)``.
    """
    for name, val in (
        ("source_translation_floor", source_translation_floor),
        ("memor_translation_floor", memor_translation_floor),
        ("max_relative_residual", max_relative_residual),
        ("max_rotation_error_deg", max_rotation_error_deg),
        ("huber_relative_delta", huber_relative_delta),
    ):
        if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be positive and finite, got {val!r}.")
    if max_rotation_error_deg > 180.0:
        raise ValueError(
            f"max_rotation_error_deg cannot exceed 180 degrees, got {max_rotation_error_deg}."
        )

    source_t = torch.as_tensor(source_history)
    memor_t = torch.as_tensor(memor_history).to(device=source_t.device)
    with torch.autocast(device_type=source_t.device.type, enabled=False):
        source = _check_se3_history_f64(source_t)
        memor = _check_se3_history_f64(memor_t, expected_count=source.shape[0])
        source_rel = _current_relative_f64(source)
        memor_rel = _current_relative_f64(memor)

        x = source_rel[:, :3, 3]
        y = memor_rel[:, :3, 3]
        x_rms = float(torch.sqrt(torch.mean(torch.sum(x * x, dim=-1))).item())
        y_rms = float(torch.sqrt(torch.mean(torch.sum(y * y, dim=-1))).item())

        r_rel = source_rel[:, :3, :3].transpose(-1, -2) @ memor_rel[:, :3, :3]
        trace = r_rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        cos_angle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
        rot_err_deg = torch.rad2deg(torch.acos(cos_angle))
        rotation_error_deg = float(rot_err_deg.mean().item())

        result: dict[str, Any] = {
            "accepted": False,
            "reason": _STATIONARY_REASON,
            "source_history_rms": x_rms,
            "memor_history_rms": y_rms,
            "rotation_error_deg": rotation_error_deg,
            "scale": None,
            "relative_residual": None,
        }
        if x_rms <= source_translation_floor or y_rms <= memor_translation_floor:
            return result

        xn = x / x_rms
        yn = y / y_rms
        eps = float(torch.finfo(torch.float64).eps)
        coeff = float((torch.sum(xn * yn) / torch.sum(xn * xn)).item())
        for _ in range(5):
            residual = torch.linalg.norm(coeff * xn - yn, dim=-1)
            weights = torch.minimum(
                torch.ones_like(residual),
                huber_relative_delta / torch.clamp(residual, min=eps),
            )
            denom = torch.sum(weights[:, None] * xn * xn)
            coeff = float((torch.sum(weights[:, None] * xn * yn) / denom).item())

        scale = coeff * y_rms / x_rms
        result["scale"] = scale if math.isfinite(scale) else None
        if not math.isfinite(scale) or scale <= 0.0:
            result["reason"] = "nonpositive_or_nonfinite_scale"
            return result

        error = float(torch.sqrt(torch.mean(torch.sum((coeff * xn - yn) ** 2, dim=-1))).item())
        result["relative_residual"] = error
        if error > max_relative_residual:
            result["reason"] = "translation_alignment_mismatch"
        elif rotation_error_deg > max_rotation_error_deg:
            result["reason"] = "rotation_alignment_mismatch"
        else:
            result["accepted"] = True
            result["reason"] = "accepted"
        return result


def medoid_trajectory_index(trajectories: Tensor) -> int:
    """Return the draw index with minimum summed L2 position distance to the mean trajectory."""
    if trajectories.ndim != 4 or trajectories.shape[2:] != (4, 4) or trajectories.shape[0] < 1:
        raise ValueError(
            "Expected trajectories of shape (num_samples, horizon, 4, 4) with num_samples >= 1, "
            f"got {tuple(trajectories.shape)}."
        )
    with torch.autocast(device_type=trajectories.device.type, enabled=False):
        positions = trajectories[:, :, :3, 3].float()
        mean_positions = positions.mean(dim=0, keepdim=True)
        distances = torch.linalg.norm(positions - mean_positions, dim=-1).sum(dim=-1)
        return int(torch.argmin(distances).item())


# ---------------------------------------------------------------------------
# Standalone NavigationDecoder
# ---------------------------------------------------------------------------


def _load_navigation_config_json(config_path: Path) -> dict[str, Any] | None:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config_path} must contain a JSON object of NavigationConfig fields.")
    model_type = raw.get("model_type")
    if model_type == "memor" or ("encoder_depth" in raw and model_type != "memor_navigation"):
        return None
    return dict(raw)


def _infer_standalone_navigation_config(state_dict: Mapping[str, Tensor]) -> NavigationConfig:
    """Infer :class:`NavigationConfig` directly from a standalone ``navigation.safetensors``."""
    embed_dim = int(state_dict["norm.weight"].shape[0])
    head_dim = int(state_dict["kv_exporter.k_norm.weight"].shape[0])
    num_heads = embed_dim // head_dim
    block_indices = [
        int(m.group(1)) for k in state_dict if (m := re.match(r"^blocks\.(\d+)\.norm2\.weight$", k))
    ]
    if not block_indices:
        raise ValueError("Could not infer vct_depth from standalone navigation state dict.")
    vct_depth = max(block_indices) + 1
    mlp_hidden_dim = int(state_dict["blocks.0.mlp.w3.weight"].shape[1])
    qkv_bias = "blocks.0.attn.qkv.bias" in state_dict
    horizon = int(state_dict["position_embed"].shape[1])
    pose_dim = int(state_dict["pose_embed.weight"].shape[1])
    readout_hidden_dim = int(state_dict["pose_readout.proj.weight"].shape[0])

    goal_layer_indices = sorted(
        int(m.group(1))
        for k in state_dict
        if (m := re.match(r"^goal_encoder\.layers\.(\d+)\.weight$", k))
    )
    if len(goal_layer_indices) < 2:
        raise ValueError("Could not infer goal_intermediate_dims from navigation state dict.")
    goal_intermediate_dims = tuple(
        int(state_dict[f"goal_encoder.layers.{idx}.weight"].shape[0])
        for idx in goal_layer_indices[:-1]
    )
    velocity_span_indicator = "velocity_span_embed.weight" in state_dict
    velocity_absent_token = "velocity_absent" in state_dict
    scale_target_mode: ScaleTargetMode = (
        "learned_prior" if "scale_prior.norm.weight" in state_dict else "none"
    )
    return NavigationConfig(
        embed_dim=embed_dim,
        num_heads=num_heads,
        vct_depth=vct_depth,
        mlp_hidden_dim=mlp_hidden_dim,
        qkv_bias=qkv_bias,
        horizon=horizon,
        pose_dim=pose_dim,
        readout_hidden_dim=readout_hidden_dim,
        goal_intermediate_dims=goal_intermediate_dims,
        velocity_span_indicator=velocity_span_indicator,
        velocity_absent_token=velocity_absent_token,
        scale_target_mode=scale_target_mode,
    )


class NavigationHead(nn.Module):
    """Standalone 4-layer VCT temporal pose-flow navigation head.

    Owns one shared :class:`VCTKVExporter` (1 KV site reused across all
    ``vct_depth`` layers, Euler ODE steps, and draws), ``vct_depth`` CA-then-SA
    :class:`VCTBlock` layers, and FP32 conditioning & pose/scale readout heads.
    """

    def __init__(self, config: NavigationConfig | None = None) -> None:
        super().__init__()
        self.config = config or NavigationConfig()
        cfg = self.config
        embed_dim = cfg.embed_dim

        self.layer_scale_folded = False
        self.kv_exporter = VCTKVExporter(cfg)
        self.blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=embed_dim,
                    num_heads=cfg.num_heads,
                    mlp_hidden_dim=cfg.resolved_mlp_hidden_dim,
                    with_self_attention=True,
                    qkv_bias=cfg.qkv_bias,
                    layer_scale_init=cfg.layer_scale_init,
                    norm_eps=cfg.norm_eps,
                    qk_norm_eps=cfg.qk_norm_eps,
                )
                for _ in range(cfg.vct_depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=cfg.norm_eps)

        # Conditioning and readout modules (always executed in IEEE FP32).
        self.velocity_embed = nn.Linear(3, embed_dim)
        self.image_summary_embed = nn.Linear(embed_dim, embed_dim)
        self.capture_time_embed = nn.Sequential(
            nn.Linear(256, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.pose_embed = nn.Linear(cfg.pose_dim, embed_dim)
        self.position_embed = nn.Parameter(torch.zeros(1, cfg.horizon, embed_dim))
        self.time_embed = nn.Sequential(
            nn.Linear(256, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.goal_encoder = GoalEncoder(
            in_chans=7,
            embed_dim=embed_dim,
            intermediate_dims=cfg.goal_intermediate_dims,
        )
        self.null_goal = nn.Parameter(torch.zeros(embed_dim))
        self.scale_embed = nn.Linear(1, embed_dim)
        self.scale_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.scale_readout = nn.Linear(embed_dim, 1)
        self.pose_readout = NavigationPoseMLPHead(
            input_dim=embed_dim,
            output_dim=cfg.pose_dim,
            hidden_dim=cfg.readout_hidden_dim,
            num_mlp_layers=2,
        )
        self.velocity_span_embed: nn.Linear | None = (
            nn.Linear(1, embed_dim, bias=False) if cfg.velocity_span_indicator else None
        )
        self.velocity_absent: nn.Parameter | None = (
            nn.Parameter(torch.zeros(embed_dim)) if cfg.velocity_absent_token else None
        )
        self.scale_prior: ScalePriorHead | None = (
            ScalePriorHead(embed_dim) if cfg.scale_target_mode == "learned_prior" else None
        )

    @property
    def device(self) -> torch.device:
        return self.norm.weight.device

    @torch.no_grad()
    def forward_step(
        self,
        kv_read: KVReadFn,
        noisy_pose: Tensor,
        noisy_log_rms: Tensor,
        flow_time: Tensor,
        goal_position: Tensor,
        *,
        goal_valid: Tensor,
        history_velocity: Tensor,
        image_summaries: Tensor,
        capture_times: Tensor,
        compute_dtype: torch.dtype,
        velocity_present: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run one flow-matching denoising step returning ``(clean_pose, clean_log_rms)`` FP32."""
        cfg = self.config
        count = noisy_pose.shape[0]
        if noisy_pose.shape != (count, cfg.horizon, cfg.pose_dim):
            raise ValueError(
                f"Expected noisy_pose shape (N, {cfg.horizon}, {cfg.pose_dim}), "
                f"got {tuple(noisy_pose.shape)}."
            )
        if noisy_log_rms.shape != (count,) or flow_time.shape != (count,):
            raise ValueError("noisy_log_rms and flow_time must have shape (N,).")
        if goal_position.shape != (count, 3):
            raise ValueError(
                f"Expected goal_position shape ({count}, 3), got {tuple(goal_position.shape)}."
            )
        if goal_valid.shape != (count,) or goal_valid.dtype != torch.bool:
            raise ValueError(
                f"Expected bool goal_valid of shape ({count},), "
                f"got {tuple(goal_valid.shape)} ({goal_valid.dtype})."
            )
        views = image_summaries.shape[1]
        if not (cfg.min_history_views <= views <= cfg.max_history_views):
            raise ValueError(
                f"History view count {views} outside "
                f"[{cfg.min_history_views}, {cfg.max_history_views}]."
            )
        if history_velocity.shape != (count, 3):
            raise ValueError(
                f"Expected history_velocity shape ({count}, 3), "
                f"got {tuple(history_velocity.shape)}."
            )
        if image_summaries.shape != (count, views, cfg.embed_dim):
            raise ValueError(
                f"Expected image_summaries shape ({count}, {views}, {cfg.embed_dim}), "
                f"got {tuple(image_summaries.shape)}."
            )
        if capture_times.shape != (count, views):
            raise ValueError(
                f"Expected capture_times shape ({count}, {views}), "
                f"got {tuple(capture_times.shape)}."
            )
        if velocity_present is not None:
            if self.velocity_absent is None:
                raise ValueError(
                    "velocity_present requires a NavigationDecoder with velocity_absent_token=True."
                )
            if velocity_present.shape != (count,) or velocity_present.dtype != torch.bool:
                raise ValueError(
                    f"Expected bool velocity_present of shape ({count},), "
                    f"got {tuple(velocity_present.shape)} ({velocity_present.dtype})."
                )

        device = noisy_pose.device
        with torch.autocast(device_type=device.type, enabled=False):
            goal_quat = goal_position.new_zeros((count, 4), dtype=torch.float32)
            goal_quat[:, 3] = 1.0
            goal = torch.cat([goal_position.float(), goal_quat], dim=-1)
            goal = torch.where(goal_valid[:, None], goal, torch.zeros_like(goal))
            command = self.goal_encoder(goal)
            command = command * torch.rsqrt(command.square().mean(dim=-1, keepdim=True) + 1e-6)
            command = torch.where(goal_valid[:, None], command, self.null_goal[None].float())

            poses = (
                self.pose_embed(noisy_pose.float()) + self.position_embed.float() + command[:, None]
            )
            time_tok = self.time_embed(sinusoidal_scalar_embedding(flow_time.float(), 256))[:, None]

            vel = self.velocity_embed(history_velocity.float())
            if self.velocity_span_embed is not None:
                span = (-to_fp64(capture_times[:, 0])).clamp(max=1.0)
                vel = vel + self.velocity_span_embed(
                    (1.0 - span).clamp(min=0.0).to(device=device, dtype=torch.float32)[:, None]
                )
            if velocity_present is not None:
                assert self.velocity_absent is not None
                vel = torch.where(
                    velocity_present[:, None], vel, self.velocity_absent[None].float()
                )

            phys_time = self.capture_time_embed(
                sinusoidal_scalar_embedding(
                    capture_times.to(device=device, dtype=torch.float32).reshape(-1), 256
                )
            ).reshape(count, views, cfg.embed_dim)
            hist_toks = self.image_summary_embed(image_summaries.float()) + phys_time
            scale_tok = (
                self.scale_embed(noisy_log_rms.float()[:, None, None]) + self.scale_query.float()
            )
            tokens = torch.cat([time_tok, vel[:, None], hist_toks, scale_tok, poses], dim=1)

        for block in self.blocks:
            tokens = block(
                tokens,
                kv_read,
                compute_dtype=compute_dtype,
                layer_scale_folded=self.layer_scale_folded,
            )

        scale_index = 2 + views
        prefix_count = 3 + views
        with torch.autocast(device_type=device.type, enabled=False):
            tokens = F.layer_norm(
                tokens.float(),
                (cfg.embed_dim,),
                self.norm.weight.float(),
                self.norm.bias.float(),
                self.norm.eps,
            )
            clean_pose = self.pose_readout(tokens[:, prefix_count:])
            clean_log_rms = self.scale_readout(tokens[:, scale_index]).squeeze(-1)
            return clean_pose, clean_log_rms

    @torch.no_grad()
    def sample(
        self,
        kv_read: KVReadFn,
        *,
        goal_position: Tensor,
        goal_valid: Tensor,
        history_velocity: Tensor,
        image_summaries: Tensor,
        capture_times: Tensor,
        compute_dtype: torch.dtype,
        num_samples: int | None = None,
        steps: int | None = None,
        min_sigma: float | None = None,
        terminal_clean_projection: bool = False,
        seed: int | Sequence[int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run Euler ODE flow sampling for ``G`` goals x ``num_samples`` draws.

        Returns:
            poses: ``(G, num_samples, horizon, 4, 4)`` FP32 OpenCV c2w poses in
                current-camera Memor units.
            log_rms: ``(G, num_samples)`` FP32 predicted log-RMS trajectory scale.
        """
        cfg = self.config
        n_samples = cfg.default_num_samples if num_samples is None else int(num_samples)
        n_steps = cfg.default_steps if steps is None else int(steps)
        sigma_min = cfg.default_min_sigma if min_sigma is None else float(min_sigma)
        if isinstance(num_samples, bool) or n_samples < 1:
            raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}.")
        if isinstance(steps, bool) or n_steps < 1:
            raise ValueError(f"steps must be a positive integer, got {steps!r}.")
        if (
            isinstance(min_sigma, bool)
            or not math.isfinite(sigma_min)
            or not (0.0 < sigma_min <= 1.0)
        ):
            raise ValueError(f"min_sigma must lie in (0, 1], got {min_sigma!r}.")

        if goal_position.ndim != 2 or goal_position.shape[0] < 1 or goal_position.shape[1] != 3:
            raise ValueError(
                f"Expected goal_position of shape (G, 3) with G >= 1, "
                f"got {tuple(goal_position.shape)}."
            )
        num_goals = goal_position.shape[0]
        if goal_valid.shape != (num_goals,) or goal_valid.dtype != torch.bool:
            raise ValueError(
                f"Expected bool goal_valid of shape ({num_goals},), "
                f"got {tuple(goal_valid.shape)} ({goal_valid.dtype})."
            )

        device = goal_position.device
        count = num_goals * n_samples
        horizon = cfg.horizon
        pose_dim = cfg.pose_dim

        # Normalize history conditions to (1, ...) or (G, ...), then expand to (count, ...).
        vel = history_velocity.to(device=device, dtype=torch.float32)
        if vel.ndim == 1:
            vel = vel.unsqueeze(0)
        if vel.shape == (1, 3):
            vel_batch = vel.expand(count, 3)
        elif vel.shape == (num_goals, 3):
            vel_batch = vel.repeat_interleave(n_samples, dim=0)
        else:
            raise ValueError(
                f"Expected history_velocity of shape (3,), (1, 3), or ({num_goals}, 3), "
                f"got {tuple(history_velocity.shape)}."
            )

        summaries = image_summaries.to(device=device, dtype=torch.float32)
        if summaries.ndim == 2:
            summaries = summaries.unsqueeze(0)
        if summaries.ndim != 3 or summaries.shape[2] != cfg.embed_dim:
            raise ValueError(
                f"Expected image_summaries of shape (V, {cfg.embed_dim}) or "
                f"(1|G, V, {cfg.embed_dim}), got {tuple(image_summaries.shape)}."
            )
        views = summaries.shape[1]
        if summaries.shape[0] == 1:
            summaries_batch = summaries.expand(count, views, cfg.embed_dim)
        elif summaries.shape[0] == num_goals:
            summaries_batch = summaries.repeat_interleave(n_samples, dim=0)
        else:
            raise ValueError(
                f"image_summaries batch size {summaries.shape[0]} does not match 1 or {num_goals}."
            )

        cap_times = to_fp64(capture_times).to(device=fp64_device(device))
        if cap_times.ndim == 1:
            cap_times = cap_times.unsqueeze(0)
        if cap_times.shape == (1, views):
            times_batch = cap_times.expand(count, views)
        elif cap_times.shape == (num_goals, views):
            times_batch = cap_times.repeat_interleave(n_samples, dim=0)
        else:
            raise ValueError(
                f"Expected capture_times of shape ({views},), (1, {views}), or "
                f"({num_goals}, {views}), got {tuple(capture_times.shape)}."
            )

        # Initial Gaussian noise (CPU generator when seeded for exact CPU/CUDA parity).
        if seed is None:
            state = torch.randn((count, horizon, pose_dim), device=device, dtype=torch.float32)
            log_scale = torch.randn((count,), device=device, dtype=torch.float32)
        elif isinstance(seed, bool):
            raise ValueError(f"seed must be an int, a sequence of ints, or None, got {seed!r}.")
        elif isinstance(seed, int):
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            states: list[Tensor] = []
            scales: list[Tensor] = []
            for _ in range(count):
                states.append(torch.randn((horizon, pose_dim), generator=gen, dtype=torch.float32))
                scales.append(torch.randn((), generator=gen, dtype=torch.float32))
            state = torch.stack(states).to(device=device)
            log_scale = torch.stack(scales).to(device=device)
        elif isinstance(seed, Sequence) and not isinstance(seed, (str, bytes)):
            if len(seed) != count:
                raise ValueError(
                    f"Per-row seed sequence must have length G * num_samples = {count}, "
                    f"got {len(seed)}."
                )
            states = []
            scales = []
            for row_seed in seed:
                if isinstance(row_seed, bool):
                    raise ValueError(f"seed entries must be integers, got {row_seed!r}.")
                row_gen = torch.Generator(device="cpu").manual_seed(int(row_seed))
                states.append(
                    torch.randn((horizon, pose_dim), generator=row_gen, dtype=torch.float32)
                )
                scales.append(torch.randn((), generator=row_gen, dtype=torch.float32))
            state = torch.stack(states).to(device=device)
            log_scale = torch.stack(scales).to(device=device)
        else:
            raise ValueError(f"seed must be an int, a sequence of ints, or None, got {seed!r}.")

        positions = goal_position.to(device=device, dtype=torch.float32).repeat_interleave(
            n_samples, dim=0
        )
        valid_mask = goal_valid.to(device=device, dtype=torch.bool).repeat_interleave(
            n_samples, dim=0
        )

        for step in range(n_steps):
            flow_time = state.new_full((count,), step / n_steps)
            clean, clean_scale = self.forward_step(
                kv_read,
                state,
                log_scale,
                flow_time,
                positions,
                goal_valid=valid_mask,
                history_velocity=vel_batch,
                image_summaries=summaries_batch,
                capture_times=times_batch,
                compute_dtype=compute_dtype,
            )
            if terminal_clean_projection and step == n_steps - 1:
                state, log_scale = clean, clean_scale
            else:
                denom = max(1.0 - step / n_steps, sigma_min)
                state = state + (clean - state) / (n_steps * denom)
                log_scale = log_scale + (clean_scale - log_scale) / (n_steps * denom)

        with torch.autocast(device_type=device.type, enabled=False):
            if cfg.scale_target_mode == "none":
                log_rms = log_scale.float()
            elif cfg.scale_target_mode == "standardized":
                log_rms = log_scale.float() * float(cfg.scale_std) + float(cfg.scale_mean)
            else:
                assert self.scale_prior is not None
                prior = self.scale_prior(summaries)
                if prior.shape[0] == 1:
                    prior_batch = prior.expand(count)
                else:
                    prior_batch = prior.repeat_interleave(n_samples, dim=0)
                log_rms = log_scale.float() + prior_batch.float()

            rms = log_rms.clamp(min=math.log(cfg.rms_floor)).exp()
            denorm = state.float().clone()
            denorm[..., :3] = denorm[..., :3] * rms[:, None, None]

            quat = denorm[..., 3:]
            quat_norm = quat.norm(dim=-1, keepdim=True)
            identity_q = torch.zeros_like(quat)
            identity_q[..., 3] = 1.0
            unit_quat = torch.where(quat_norm > 1e-8, quat / quat_norm.clamp_min(1e-8), identity_q)
            rot = quaternion_to_rotation_matrix(unit_quat.reshape(-1, 4)).reshape(
                count, horizon, 3, 3
            )
            poses = denorm.new_zeros((count, horizon, 4, 4), dtype=torch.float32)
            poses[..., :3, :3] = rot
            poses[..., :3, 3] = denorm[..., :3]
            poses[..., 3, 3] = 1.0

        return (
            poses.reshape(num_goals, n_samples, horizon, 4, 4),
            log_rms.reshape(num_goals, n_samples),
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        navigation_config: NavigationConfig | Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool = False,
        store_weights_in_compute_dtype: bool = False,
    ) -> NavigationHead:
        """Load a standalone ``navigation.safetensors`` or combined checkpoint in eval mode."""
        candidate = Path(checkpoint_path).expanduser()
        if candidate.is_dir():
            for name in (DEFAULT_NAVIGATION_CHECKPOINT_FILENAME, "model.safetensors"):
                probe = candidate / name
                if probe.is_file():
                    weights_path = probe
                    break
            else:
                raise FileNotFoundError(
                    f"Expected {DEFAULT_NAVIGATION_CHECKPOINT_FILENAME} or model.safetensors "
                    f"in {candidate}."
                )
        else:
            weights_path = candidate

        nav_prefix = "navigation_decoder."
        try:
            with (
                torch.inference_mode(False),
                safe_open(str(weights_path), framework="pt", device="cpu") as handle,
            ):
                all_keys = handle.keys()
                prefixed = [k for k in all_keys if k.startswith(nav_prefix)]
                if prefixed:
                    state_dict = {
                        k.removeprefix(nav_prefix): handle.get_tensor(k) for k in prefixed
                    }
                else:
                    if not all_keys:
                        raise ValueError(f"{weights_path} contains no navigation tensors.")
                    state_dict = {k: handle.get_tensor(k) for k in all_keys}
        except SafetensorError as error:
            raise ValueError(
                f"{weights_path} is not a standalone Memor navigation .safetensors checkpoint; "
                "convert training .pth checkpoints first with "
                "scripts/convert_checkpoint.py --navigation."
            ) from error

        if navigation_config is None:
            resolved_dict: dict[str, Any] | None = None
            for cfg_name in ("navigation_config.json", DEFAULT_NAVIGATION_CONFIG_FILENAME):
                sibling = weights_path.parent / cfg_name
                if sibling.is_file():
                    resolved_dict = _load_navigation_config_json(sibling)
                    if resolved_dict is not None:
                        break
            if resolved_dict is not None:
                config = NavigationConfig.from_dict(resolved_dict)
            else:
                config = _infer_standalone_navigation_config(state_dict)
        elif isinstance(navigation_config, NavigationConfig):
            config = navigation_config
        else:
            config = NavigationConfig.from_dict(navigation_config)

        with torch.device("meta"):
            decoder = cls(config)

        for proj_name in ("projk", "projv"):
            bias_key = f"kv_exporter.{proj_name}.bias"
            proj = getattr(decoder.kv_exporter, proj_name)
            if bias_key in state_dict and proj.bias is None:
                proj.bias = nn.Parameter(
                    torch.empty_like(state_dict[bias_key], device="meta"),
                    requires_grad=False,
                )
                decoder.kv_exporter.norm_folded = True

        # Older checkpoints written without velocity_absent load the absent token as zeros.
        if decoder.velocity_absent is not None and "velocity_absent" not in state_dict:
            state_dict = {
                **state_dict,
                "velocity_absent": torch.zeros(config.embed_dim, dtype=torch.float32),
            }

        non_fp32 = {
            tensor.dtype
            for tensor in state_dict.values()
            if tensor.is_floating_point() and tensor.dtype != torch.float32
        }
        target_device = torch.device(device)
        effective_dtype = (
            compute_dtype
            if compute_dtype is not None
            else (
                torch.bfloat16
                if target_device.type == "cuda" and torch.cuda.is_bf16_supported()
                else (torch.float16 if target_device.type == "cuda" else torch.float32)
            )
        )
        if non_fp32 and compute_dtype is not None and non_fp32 != {compute_dtype}:
            stored = sorted(str(d) for d in non_fp32)
            raise ValueError(
                f"Navigation checkpoint stores reduced-precision weights in {stored}, "
                f"which does not match compute_dtype={compute_dtype}."
            )

        decoder.load_state_dict(state_dict, strict=True, assign=True)
        if all(
            bool((block.ls1.gamma == 1.0).all())
            and bool((block.ls2.gamma == 1.0).all())
            and bool((block.ls3.gamma == 1.0).all())
            for block in decoder.blocks
        ):
            decoder.layer_scale_folded = True
        decoder.eval().requires_grad_(False)

        if fold_weights:
            if non_fp32:
                raise ValueError(
                    "fold_weights=True requires FP32 checkpoint weights (folding into pre-rounded "
                    "BF16/FP16 weights would double-round)."
                )
            fold_navigation_decoder_weights(decoder)

        if store_weights_in_compute_dtype and effective_dtype in (torch.bfloat16, torch.float16):
            cast_navigation_decoder_weights(decoder, effective_dtype)

        decoder.to(target_device)
        return decoder

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        subfolder: str | None = DEFAULT_NAVIGATION_SUBFOLDER,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        navigation_config: NavigationConfig | Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool = False,
        store_weights_in_compute_dtype: bool = False,
    ) -> NavigationHead:
        """Load :class:`NavigationHead` from Hugging Face Hub or a local directory/checkpoint."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            subfolder=subfolder,
            filename=filename,
            config_filename=DEFAULT_NAVIGATION_CONFIG_FILENAME,
            fallback_filenames=(DEFAULT_NAVIGATION_CHECKPOINT_FILENAME,),
            fallback_config_filenames=("navigation_config.json",),
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        hub_cfg: dict[str, Any] | None = None
        if resolved_config is not None:
            model_type = resolved_config.get("model_type")
            if model_type != "memor" and not (
                "encoder_depth" in resolved_config and model_type != "memor_navigation"
            ):
                hub_cfg = dict(resolved_config)

        merged: NavigationConfig | Mapping[str, Any] | None = navigation_config
        if merged is None and hub_cfg is not None:
            merged = hub_cfg
        elif isinstance(navigation_config, Mapping) and hub_cfg is not None:
            merged = {**hub_cfg, **navigation_config}

        return cls.from_checkpoint(
            checkpoint_path,
            navigation_config=merged,
            device=device,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
        )


# Backward-compatible low-level nn.Module alias (high-level task decoder lives in memor.decoders).
NavigationDecoder = NavigationHead
