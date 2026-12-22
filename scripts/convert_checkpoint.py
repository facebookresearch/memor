#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convert Memor training checkpoints (.pth) into standalone safetensors + JSON configs.

Supports:
- Memor trunks in both compiled packed-exporter
  (``info_sharing.reencoding_transformer.kv_exporter.*`` and ``rope_periods``) and
  uncompiled independent-exporter
  (``info_sharing.reencoding_transformer.kv_exporters.layer_<odd>.*`` and
  ``rope_position_embedding.periods``) layouts.
- Both canonical relocated VCT exporter keys
  (``monocular_decoder.info_sharing.kv_exporters.layer_0.*``) and legacy
  block-owned keys (``monocular_decoder.info_sharing.multi_view_branches.0.0.*``).
- Optional 4D tracking heads (``track_decoder.*``), embedded or extracted standalone
  via ``--extract-track-head`` (``track_head.safetensors`` + ``track_head_config.json``).
- Optional 3D referring language grounding heads (``grounding_decoder.*`` +
  ``text_encoder.*``, relocated layerwise-FSDP or unrelocated layouts), embedded or
  extracted standalone via ``--extract-grounding-head``
  (``grounding_head.safetensors`` + ``grounding_head_config.json``) with BERT
  ``vocab.txt`` embedded in ``.safetensors`` metadata (``memor.grounding_vocab``).
- Standalone navigation heads (``TemporalPoseFlowDecoder`` -> ``NavigationDecoder``)
  via ``--navigation`` (``navigation.safetensors`` + ``config.json``).
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from memor.config import (
    CameraEncodingType,
    GroundingConfig,
    MemorConfig,
    NavigationConfig,
    PointmapHeadType,
    ScaleTargetMode,
    TrackConditioningCombine,
    TrackConditioningFrames,
    TrackFrameToken,
    TrackHeadConfig,
    TrackUVTarget,
)
from memor.decoders.geometry import GeometryDecoder
from memor.models.decoders import (
    DEFAULT_TRACK_HEAD_CONFIG_FILENAME,
    DEFAULT_TRACK_HEAD_FILENAME,
    TrackDecoder,
)
from memor.models.folding import (
    cast_inference_weights,
    cast_navigation_decoder_weights,
    fold_grounding_head,
    fold_navigation_decoder_weights,
    fold_track_decoder,
)
from memor.models.grounding import (
    DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME,
    DEFAULT_GROUNDING_HEAD_FILENAME,
    GroundingHead,
)
from memor.models.grounding_text import (
    GROUNDING_VOCAB_METADATA_KEY,
    resolve_grounding_vocab_text,
)
from memor.models.memor import Memor
from memor.models.navigation import NavigationDecoder

# Unused encoder parameters when norm_returned_features=False.
_IGNORED_ENCODER_KEYS = frozenset(
    {
        "encoder.model.mask_token",
        "encoder.model.norm.weight",
        "encoder.model.norm.bias",
        "encoder.model.local_cls_norm.weight",
        "encoder.model.local_cls_norm.bias",
    }
)

# Unused grounding language final norm (only grounding_decoder.points.norm feeds readout).
_IGNORED_GROUNDING_KEYS = frozenset(
    {
        "grounding_decoder.language.norm.weight",
        "grounding_decoder.language.norm.bias",
    }
)

_AAT_PREFIX = "info_sharing.reencoding_transformer."
_AAT_UNCOMPILED_EXPORTERS = f"{_AAT_PREFIX}kv_exporters."
_AAT_PACKED_EXPORTER = f"{_AAT_PREFIX}kv_exporter."


def _load_torch_checkpoint(source_path: Path) -> Any:
    """Load a ``.pth`` checkpoint on CPU using ``mmap=True`` when the archive supports it."""
    try:
        return torch.load(source_path, map_location="cpu", mmap=True, weights_only=False)
    except RuntimeError:
        return torch.load(source_path, map_location="cpu", weights_only=False)


def _strip_wrapper_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Strip common DDP/FSDP prefixes such as ``module.`` if uniformly present."""
    result = dict(state_dict)
    for prefix in ("module.", "_orig_mod."):
        if result and all(k.startswith(prefix) for k in result):
            result = {k.removeprefix(prefix): v for k, v in result.items()}
    return result


def _max_layer_index(keys: Mapping[str, Tensor], pattern: str) -> int:
    regex = re.compile(pattern)
    indices = [int(match.group(1)) for key in keys if (match := regex.match(key))]
    if not indices:
        raise ValueError(f"Could not infer depth from keys matching {pattern!r}.")
    return max(indices) + 1


# ---------------------------------------------------------------------------
# 4D track head config inference & hints
# ---------------------------------------------------------------------------


def _has_track_keys(source: Mapping[str, Tensor]) -> bool:
    return any(key.startswith("track_decoder.") for key in source)


def _read_sibling_track_hints(source_path: Path) -> dict[str, Any]:
    """Read optional ``frame_token`` / ``uv_target`` hints from a sibling YAML config."""
    hints: dict[str, Any] = {}
    for candidate in (
        source_path.parent / ".hydra" / "config.yaml",
        source_path.parent / "config.yaml",
    ):
        if not candidate.is_file():
            continue
        text = candidate.read_text(encoding="utf-8", errors="ignore")
        m_ft = re.search(
            r"^\s*frame_token\s*:\s*['\"]?(cls|patch_mean|memory_mean|memory_cls)['\"]?\s*$",
            text,
            re.MULTILINE,
        )
        if m_ft:
            hints["frame_token"] = m_ft.group(1)
        m_uv = re.search(
            r"^\s*track_uv_target\s*:\s*['\"]?(offset|absolute)['\"]?\s*$",
            text,
            re.MULTILINE,
        )
        if m_uv:
            hints["uv_target"] = m_uv.group(1)
        m_eps = re.search(
            r"^\s*track_displacement_eps\s*:\s*([0-9.eE+-]+)\s*$",
            text,
            re.MULTILINE,
        )
        if m_eps:
            hints["displacement_eps"] = float(m_eps.group(1))
        if hints:
            break
    return hints


def _infer_track_head_config_from_state_dict(
    source: Mapping[str, Tensor],
    *,
    embed_dim: int,
    patch_size: int,
    vct_depth: int,
    hints: Mapping[str, Any] | None = None,
) -> TrackHeadConfig | None:
    """Infer :class:`TrackHeadConfig` from ``track_decoder.*`` keys in a training checkpoint."""
    if not _has_track_keys(source):
        return None
    depth = _max_layer_index(
        source, r"^track_decoder\.info_sharing\.multi_view_branches\.0\.(\d+)\."
    )
    head_weight = source["track_decoder.output_head.0.linear.weight"]
    pixels_per_patch = patch_size**2
    if int(head_weight.shape[0]) % pixels_per_patch != 0:
        raise ValueError(
            f"Track head rows ({head_weight.shape[0]}) not divisible by patch_size^2 "
            f"({pixels_per_patch})."
        )
    head_channels = int(head_weight.shape[0]) // pixels_per_patch

    conditioning_combine: TrackConditioningCombine
    conditioning_frames: TrackConditioningFrames
    if "track_decoder.conditioning_mlp.0.weight" in source:
        conditioning_combine = "concat_mlp"
        mlp_in = int(source["track_decoder.conditioning_mlp.0.weight"].shape[1])
        if mlp_in % embed_dim != 0:
            raise ValueError(
                f"track_decoder.conditioning_mlp.0.weight input ({mlp_in}) not divisible by "
                f"embed_dim ({embed_dim})."
            )
        num_roles = mlp_in // embed_dim
        role_map: dict[int, TrackConditioningFrames] = {
            1: "tgt",
            2: "src_tgt",
            3: "src_tgt_cam",
        }
        if num_roles not in role_map:
            raise ValueError(f"Unsupported track conditioning role count: {num_roles}.")
        conditioning_frames = role_map[num_roles]
    else:
        conditioning_combine = "linear_sum"
        has_src = "track_decoder.source_time_projection.weight" in source
        has_cam = "track_decoder.cam_time_projection.weight" in source
        if has_src and has_cam:
            conditioning_frames = "src_tgt_cam"
        elif has_src:
            conditioning_frames = "src_tgt"
        else:
            conditioning_frames = "tgt"

    flow_mean_key = "track_decoder.output_head.1.adaptors.track_uv_offset.flow_mean"
    flow_std_key = "track_decoder.output_head.1.adaptors.track_uv_offset.flow_std"
    uv_mean = (
        tuple(float(v) for v in source[flow_mean_key].detach().cpu().reshape(-1).tolist())
        if flow_mean_key in source
        else (0.0, 0.0)
    )
    uv_std = (
        tuple(float(v) for v in source[flow_std_key].detach().cpu().reshape(-1).tolist())
        if flow_std_key in source
        else (1.0, 1.0)
    )

    default_frame_token: TrackFrameToken = (
        "patch_mean"
        if (conditioning_combine == "concat_mlp" and conditioning_frames == "src_tgt_cam")
        else "cls"
    )
    hint_map = dict(hints) if hints else {}
    frame_token: TrackFrameToken = hint_map.get("frame_token", default_frame_token)
    uv_target: TrackUVTarget = hint_map.get("uv_target", "offset")
    displacement_eps = float(hint_map.get("displacement_eps", 1e-4))

    return TrackHeadConfig(
        head_channels=head_channels,
        frame_token=frame_token,
        conditioning_frames=conditioning_frames,
        conditioning_combine=conditioning_combine,
        uv_target=uv_target,
        uv_mean=(uv_mean[0], uv_mean[1]),
        uv_std=(uv_std[0], uv_std[1]),
        displacement_eps=displacement_eps,
        depth=None if depth == vct_depth else depth,
    )


def _convert_track_state_dict(
    source: Mapping[str, Tensor],
    track_cfg: TrackHeadConfig,
    *,
    vct_depth: int,
    qkv_bias: bool,
    consumed: set[str],
) -> dict[str, Tensor]:
    """Convert ``track_decoder.*`` training keys into standalone ``track_decoder.*`` keys."""
    converted: dict[str, Tensor] = {}

    def take(key: str) -> Tensor:
        if key not in source:
            raise KeyError(f"Missing expected track head key in source checkpoint: {key!r}")
        consumed.add(key)
        return source[key]

    track_depth = vct_depth if track_cfg.depth is None else track_cfg.depth
    for layer in range(track_depth):
        src_b = f"track_decoder.info_sharing.multi_view_branches.0.{layer}"
        dst_b = f"track_decoder.blocks.{layer}"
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
            converted[f"{dst_b}.{suffix}"] = take(f"{src_b}.{suffix}")
        if qkv_bias and f"{src_b}.cross_attn.projq.bias" in source:
            converted[f"{dst_b}.cross_attn.projq.bias"] = take(f"{src_b}.cross_attn.projq.bias")
    converted["track_decoder.norm.weight"] = take("track_decoder.info_sharing.norm.weight")
    converted["track_decoder.norm.bias"] = take("track_decoder.info_sharing.norm.bias")
    converted["track_decoder.head.weight"] = take("track_decoder.output_head.0.linear.weight")
    converted["track_decoder.head.bias"] = take("track_decoder.output_head.0.linear.bias")

    if track_cfg.conditioning_combine == "concat_mlp":
        for suffix in (
            "conditioning_norm.weight",
            "conditioning_norm.bias",
            "conditioning_mlp.0.weight",
            "conditioning_mlp.0.bias",
            "conditioning_mlp.2.weight",
            "conditioning_mlp.2.bias",
        ):
            converted[f"track_decoder.{suffix}"] = take(f"track_decoder.{suffix}")
    else:
        for role in track_cfg.conditioning_roles:
            for suffix in ("weight", "bias"):
                key = f"track_decoder.{role}_time_projection.{suffix}"
                converted[key] = take(key)

    for buf_key in (
        "track_decoder.output_head.1.adaptors.track_uv_offset.flow_mean",
        "track_decoder.output_head.1.adaptors.track_uv_offset.flow_std",
    ):
        if buf_key in source:
            consumed.add(buf_key)
    return converted


def convert_track_head_state_dict(
    state_dict: Mapping[str, Tensor],
    *,
    track_hints: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Tensor], MemorConfig, TrackHeadConfig]:
    """Extract standalone 4D track head weights from a full OR decoder-only ``.pth`` state dict."""
    source = _strip_wrapper_prefix(state_dict)
    if not _has_track_keys(source):
        raise ValueError("Source checkpoint does not contain any track_decoder.* weights.")

    embed_dim = int(source["track_decoder.info_sharing.norm.weight"].shape[0])
    vct_depth = _max_layer_index(
        source, r"^track_decoder\.info_sharing\.multi_view_branches\.0\.(\d+)\."
    )
    b0 = "track_decoder.info_sharing.multi_view_branches.0.0"
    mlp_hidden_dim = int(source[f"{b0}.mlp.w3.weight"].shape[1])
    qkv_bias = f"{b0}.cross_attn.projq.bias" in source
    q_norm_key = f"{b0}.cross_attn.q_norm.weight"
    if q_norm_key in source:
        head_dim = int(source[q_norm_key].numel())
        num_heads = embed_dim // head_dim
    else:
        num_heads = max(1, embed_dim // 128)
    patch_size = (
        int(source["encoder.model.patch_embed.proj.weight"].shape[-1])
        if "encoder.model.patch_embed.proj.weight" in source
        else 16
    )

    track_cfg = _infer_track_head_config_from_state_dict(
        source,
        embed_dim=embed_dim,
        patch_size=patch_size,
        vct_depth=vct_depth,
        hints=track_hints,
    )
    assert track_cfg is not None
    model_cfg = MemorConfig(
        embed_dim=embed_dim,
        num_heads=num_heads,
        patch_size=patch_size,
        vct_depth=vct_depth,
        mlp_hidden_dim=mlp_hidden_dim,
        qkv_bias=qkv_bias,
        track_head=track_cfg,
    )
    consumed: set[str] = set()
    converted = _convert_track_state_dict(
        source,
        track_cfg,
        vct_depth=vct_depth,
        qkv_bias=qkv_bias,
        consumed=consumed,
    )
    unmapped = sorted(
        key for key in source if key.startswith("track_decoder.") and key not in consumed
    )
    if unmapped:
        preview = ", ".join(unmapped[:10])
        suffix = f" ... (+{len(unmapped) - 10} more)" if len(unmapped) > 10 else ""
        raise ValueError(
            f"Refusing to silently drop {len(unmapped)} unmapped track keys: {preview}{suffix}"
        )
    converted = {key: tensor.detach().contiguous() for key, tensor in converted.items()}
    return converted, model_cfg, track_cfg


# ---------------------------------------------------------------------------
# Language grounding head config inference & conversion
# ---------------------------------------------------------------------------


def _has_grounding_keys(source: Mapping[str, Tensor]) -> bool:
    return any(key.startswith("grounding_decoder.") for key in source)


def _find_text_encoder_prefix(source: Mapping[str, Tensor]) -> str:
    for prefix in ("grounding_decoder.text_encoder.transformer.", "text_encoder.transformer."):
        if f"{prefix}embeddings.word_embeddings.weight" in source:
            return prefix
    raise ValueError(
        "Grounding checkpoint is missing "
        "text_encoder.transformer.embeddings.word_embeddings.weight."
    )


def _infer_grounding_config_from_state_dict(
    source: Mapping[str, Tensor],
    *,
    embed_dim: int,
    head_dim: int,
) -> GroundingConfig | None:
    if not _has_grounding_keys(source):
        return None

    relocated = "grounding_decoder.layers.0.exporter.projk.weight" in source
    if relocated:
        depth = _max_layer_index(source, r"^grounding_decoder\.layers\.(\d+)\.exporter\.")
        qk_norm = "grounding_decoder.layers.0.exporter.k_norm.weight" in source
        g_head_dim = (
            int(source["grounding_decoder.layers.0.exporter.k_norm.weight"].numel())
            if qk_norm
            else head_dim
        )
        mlp_hidden_dim = int(source["grounding_decoder.layers.0.points.mlp.w3.weight"].shape[1])
        qkv_bias = "grounding_decoder.layers.0.points.cross_attn.projq.bias" in source
    else:
        depth = _max_layer_index(
            source, r"^grounding_decoder\.points\.multi_view_branches\.0\.(\d+)\."
        )
        qk_norm = (
            "grounding_decoder.points.multi_view_branches.0.0.cross_attn.q_norm.weight" in source
        )
        g_head_dim = (
            int(
                source[
                    "grounding_decoder.points.multi_view_branches.0.0.cross_attn.q_norm.weight"
                ].numel()
            )
            if qk_norm
            else head_dim
        )
        mlp_hidden_dim = int(
            source["grounding_decoder.points.multi_view_branches.0.0.mlp.w3.weight"].shape[1]
        )
        qkv_bias = (
            "grounding_decoder.points.multi_view_branches.0.0.cross_attn.projq.bias" in source
        )

    dim = int(source["grounding_decoder.text_projection.weight"].shape[0])
    text_dim = int(source["grounding_decoder.text_projection.weight"].shape[1])
    if dim != embed_dim:
        raise ValueError(f"Grounding dim ({dim}) must match Memor embed_dim ({embed_dim}).")
    num_heads = dim // g_head_dim

    has_rot = "grounding_decoder.rotation_projection.0.weight" in source
    has_trans = "grounding_decoder.translation_projection.0.weight" in source
    camera_encoding: CameraEncodingType = (
        "rotation_translation" if (has_rot and has_trans) else ("rotation" if has_rot else "none")
    )

    text_prefix = _find_text_encoder_prefix(source)
    vocab_size = int(source[f"{text_prefix}embeddings.word_embeddings.weight"].shape[0])
    type_vocab_key = f"{text_prefix}embeddings.token_type_embeddings.weight"
    type_vocab_size = int(source[type_vocab_key].shape[0]) if type_vocab_key in source else 0
    escaped = re.escape(text_prefix)
    text_num_layers = _max_layer_index(source, rf"^{escaped}encoder\.layers\.(\d+)\.")
    text_num_heads = (
        text_dim // 64
        if (text_dim >= 64 and text_dim % 64 == 0)
        else (4 if text_dim % 4 == 0 else 1)
    )
    text_intermediate_size = int(source[f"{text_prefix}encoder.layers.0.mlp.wo.weight"].shape[1])

    return GroundingConfig(
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        camera_encoding=camera_encoding,
        text_dim=text_dim,
        text_vocab_size=vocab_size,
        text_type_vocab_size=type_vocab_size,
        text_num_layers=text_num_layers,
        text_num_heads=text_num_heads,
        text_intermediate_size=text_intermediate_size,
    )


def _convert_grounding_state_dict(
    source: Mapping[str, Tensor],
    grounding_cfg: GroundingConfig,
    *,
    consumed: set[str],
) -> dict[str, Tensor]:
    """Convert ``grounding_decoder.*`` + ``text_encoder.*`` keys into ``grounding_head.*``."""
    out: dict[str, Tensor] = {}

    def take(src_key: str) -> Tensor:
        consumed.add(src_key)
        return source[src_key]

    relocated = "grounding_decoder.layers.0.exporter.projk.weight" in source
    block_suffixes = [
        "norm2.weight",
        "norm2.bias",
        "cross_attn.projq.weight",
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
    ]
    if grounding_cfg.qk_norm:
        block_suffixes.append("cross_attn.q_norm.weight")

    for layer in range(grounding_cfg.depth):
        # Per-layer shared KV exporter
        dst_exp = f"grounding_head.kv_exporters.{layer}"
        if relocated:
            src_exp = f"grounding_decoder.layers.{layer}.exporter"
            out[f"{dst_exp}.norm_y.weight"] = take(f"{src_exp}.norm_y.weight")
            out[f"{dst_exp}.norm_y.bias"] = take(f"{src_exp}.norm_y.bias")
            out[f"{dst_exp}.projk.weight"] = take(f"{src_exp}.projk.weight")
            out[f"{dst_exp}.projv.weight"] = take(f"{src_exp}.projv.weight")
            if grounding_cfg.qk_norm:
                out[f"{dst_exp}.k_norm.weight"] = take(f"{src_exp}.k_norm.weight")
            if grounding_cfg.qkv_bias and f"{src_exp}.projk.bias" in source:
                out[f"{dst_exp}.projk.bias"] = take(f"{src_exp}.projk.bias")
            if grounding_cfg.qkv_bias and f"{src_exp}.projv.bias" in source:
                out[f"{dst_exp}.projv.bias"] = take(f"{src_exp}.projv.bias")
            src_lang = f"grounding_decoder.layers.{layer}.language"
            src_pts = f"grounding_decoder.layers.{layer}.points"
        else:
            canonical_exp = f"grounding_decoder.language.kv_exporters.layer_{layer}"
            legacy_exp = f"grounding_decoder.language.multi_view_branches.0.{layer}"
            if f"{canonical_exp}.projk.weight" in source:
                out[f"{dst_exp}.norm_y.weight"] = take(f"{canonical_exp}.norm_y.weight")
                out[f"{dst_exp}.norm_y.bias"] = take(f"{canonical_exp}.norm_y.bias")
                out[f"{dst_exp}.projk.weight"] = take(f"{canonical_exp}.projk.weight")
                out[f"{dst_exp}.projv.weight"] = take(f"{canonical_exp}.projv.weight")
                if grounding_cfg.qk_norm:
                    out[f"{dst_exp}.k_norm.weight"] = take(f"{canonical_exp}.k_norm.weight")
                if grounding_cfg.qkv_bias and f"{canonical_exp}.projk.bias" in source:
                    out[f"{dst_exp}.projk.bias"] = take(f"{canonical_exp}.projk.bias")
                if grounding_cfg.qkv_bias and f"{canonical_exp}.projv.bias" in source:
                    out[f"{dst_exp}.projv.bias"] = take(f"{canonical_exp}.projv.bias")
            else:
                out[f"{dst_exp}.norm_y.weight"] = take(f"{legacy_exp}.norm_y.weight")
                out[f"{dst_exp}.norm_y.bias"] = take(f"{legacy_exp}.norm_y.bias")
                out[f"{dst_exp}.projk.weight"] = take(f"{legacy_exp}.cross_attn.projk.weight")
                out[f"{dst_exp}.projv.weight"] = take(f"{legacy_exp}.cross_attn.projv.weight")
                if grounding_cfg.qk_norm:
                    out[f"{dst_exp}.k_norm.weight"] = take(f"{legacy_exp}.cross_attn.k_norm.weight")
                if grounding_cfg.qkv_bias and f"{legacy_exp}.cross_attn.projk.bias" in source:
                    out[f"{dst_exp}.projk.bias"] = take(f"{legacy_exp}.cross_attn.projk.bias")
                if grounding_cfg.qkv_bias and f"{legacy_exp}.cross_attn.projv.bias" in source:
                    out[f"{dst_exp}.projv.bias"] = take(f"{legacy_exp}.cross_attn.projv.bias")
                # Mark tied points-stream copies consumed if present in legacy state dicts.
                pts_legacy = f"grounding_decoder.points.multi_view_branches.0.{layer}"
                for tied in (
                    f"{pts_legacy}.norm_y.weight",
                    f"{pts_legacy}.norm_y.bias",
                    f"{pts_legacy}.cross_attn.projk.weight",
                    f"{pts_legacy}.cross_attn.projv.weight",
                    f"{pts_legacy}.cross_attn.projk.bias",
                    f"{pts_legacy}.cross_attn.projv.bias",
                    f"{pts_legacy}.cross_attn.k_norm.weight",
                ):
                    if tied in source:
                        consumed.add(tied)
            src_lang = f"grounding_decoder.language.multi_view_branches.0.{layer}"
            src_pts = f"grounding_decoder.points.multi_view_branches.0.{layer}"

        for src_b, dst_b in (
            (src_lang, f"grounding_head.language_blocks.{layer}"),
            (src_pts, f"grounding_head.point_blocks.{layer}"),
        ):
            for suffix in block_suffixes:
                out[f"{dst_b}.{suffix}"] = take(f"{src_b}.{suffix}")
            if grounding_cfg.qkv_bias and f"{src_b}.cross_attn.projq.bias" in source:
                out[f"{dst_b}.cross_attn.projq.bias"] = take(f"{src_b}.cross_attn.projq.bias")

    out["grounding_head.points_norm.weight"] = take("grounding_decoder.points.norm.weight")
    out["grounding_head.points_norm.bias"] = take("grounding_decoder.points.norm.bias")
    out["grounding_head.text_projection.weight"] = take("grounding_decoder.text_projection.weight")
    out["grounding_head.text_projection.bias"] = take("grounding_decoder.text_projection.bias")
    out["grounding_head.readout.weight"] = take("grounding_decoder.readout.weight")
    out["grounding_head.readout.bias"] = take("grounding_decoder.readout.bias")

    for suffix in ("0.weight", "0.bias", "2.weight", "2.bias"):
        out[f"grounding_head.point_projection.{suffix}"] = take(
            f"grounding_decoder.point_projection.{suffix}"
        )
        if grounding_cfg.camera_encoding in ("rotation", "rotation_translation"):
            out[f"grounding_head.rotation_projection.{suffix}"] = take(
                f"grounding_decoder.rotation_projection.{suffix}"
            )
        if grounding_cfg.camera_encoding == "rotation_translation":
            out[f"grounding_head.translation_projection.{suffix}"] = take(
                f"grounding_decoder.translation_projection.{suffix}"
            )

    # Fine-tuned Jina-BERT text tower
    text_prefix = _find_text_encoder_prefix(source)
    out["grounding_head.text_encoder.embeddings.word_embeddings.weight"] = take(
        f"{text_prefix}embeddings.word_embeddings.weight"
    )
    if grounding_cfg.text_type_vocab_size > 0:
        out["grounding_head.text_encoder.embeddings.token_type_embeddings.weight"] = take(
            f"{text_prefix}embeddings.token_type_embeddings.weight"
        )
    out["grounding_head.text_encoder.emb_ln.weight"] = take(f"{text_prefix}emb_ln.weight")
    out["grounding_head.text_encoder.emb_ln.bias"] = take(f"{text_prefix}emb_ln.bias")

    for layer in range(grounding_cfg.text_num_layers):
        src_l = f"{text_prefix}encoder.layers.{layer}"
        dst_l = f"grounding_head.text_encoder.encoder.layers.{layer}"
        for suffix in (
            "mixer.Wqkv.weight",
            "mixer.Wqkv.bias",
            "mixer.out_proj.weight",
            "mixer.out_proj.bias",
            "norm1.weight",
            "norm1.bias",
            "mlp.gated_layers.weight",
            "mlp.wo.weight",
            "mlp.wo.bias",
            "norm2.weight",
            "norm2.bias",
        ):
            out[f"{dst_l}.{suffix}"] = take(f"{src_l}.{suffix}")

    return out


def convert_grounding_head_state_dict(
    source_state_dict: Mapping[str, Tensor],
    *,
    grounding_config: GroundingConfig | None = None,
) -> tuple[dict[str, Tensor], GroundingConfig]:
    """Extract only the standalone language grounding head weights from a training state dict."""
    source = _strip_wrapper_prefix(source_state_dict)
    if not _has_grounding_keys(source):
        raise ValueError("Source checkpoint does not contain any grounding_decoder.* weights.")
    if grounding_config is not None:
        resolved_cfg = grounding_config
    else:
        if "encoder.model.patch_embed.proj.weight" in source:
            embed_dim = int(source["encoder.model.patch_embed.proj.weight"].shape[0])
        else:
            embed_dim = int(source["grounding_decoder.text_projection.weight"].shape[0])
        rope_key = (
            f"{_AAT_PREFIX}rope_periods"
            if f"{_AAT_PREFIX}rope_periods" in source
            else (
                f"{_AAT_PREFIX}rope_position_embedding.periods"
                if f"{_AAT_PREFIX}rope_position_embedding.periods" in source
                else (
                    "encoder.model.rope_embed.periods"
                    if "encoder.model.rope_embed.periods" in source
                    else None
                )
            )
        )
        head_dim = (
            int(source[rope_key].numel()) * 4
            if rope_key is not None
            else (128 if embed_dim % 128 == 0 else max(4, embed_dim // 4))
        )
        resolved_cfg = _infer_grounding_config_from_state_dict(
            source,
            embed_dim=embed_dim,
            head_dim=head_dim,
        )
        assert resolved_cfg is not None

    consumed: set[str] = set()
    converted = _convert_grounding_state_dict(source, resolved_cfg, consumed=consumed)
    unmapped = sorted(
        key
        for key in source
        if key.startswith(("grounding_decoder.", "text_encoder."))
        and key not in consumed
        and key not in _IGNORED_GROUNDING_KEYS
    )
    if unmapped:
        preview = ", ".join(unmapped[:10])
        suffix = f" ... (+{len(unmapped) - 10} more)" if len(unmapped) > 10 else ""
        raise ValueError(
            f"Refusing to silently drop {len(unmapped)} unmapped grounding keys: {preview}{suffix}"
        )
    converted = {key: tensor.detach().contiguous() for key, tensor in converted.items()}
    return converted, resolved_cfg


# ---------------------------------------------------------------------------
# Full Memor trunk (+ optional embedded heads) conversion
# ---------------------------------------------------------------------------


def infer_config_from_state_dict(
    state_dict: Mapping[str, Tensor],
    *,
    overrides: Mapping[str, Any] | None = None,
    track_hints: Mapping[str, Any] | None = None,
) -> MemorConfig:
    """Infer a :class:`MemorConfig` directly from a Memor training state dict."""
    patch_weight = state_dict["encoder.model.patch_embed.proj.weight"]
    embed_dim = int(patch_weight.shape[0])
    patch_size = int(patch_weight.shape[2])

    rope_key = (
        f"{_AAT_PREFIX}rope_periods"
        if f"{_AAT_PREFIX}rope_periods" in state_dict
        else (
            f"{_AAT_PREFIX}rope_position_embedding.periods"
            if f"{_AAT_PREFIX}rope_position_embedding.periods" in state_dict
            else "encoder.model.rope_embed.periods"
        )
    )
    head_dim = int(state_dict[rope_key].numel()) * 4
    num_heads = embed_dim // head_dim

    encoder_depth = _max_layer_index(state_dict, r"^encoder\.model\.blocks\.(\d+)\.")
    consolidator_depth = _max_layer_index(
        state_dict, r"^info_sharing\.reencoding_transformer\.self_attention_blocks\.(\d+)\."
    )
    vct_depth = _max_layer_index(
        state_dict, r"^monocular_decoder\.info_sharing\.multi_view_branches\.0\.(\d+)\."
    )

    mlp_hidden_dim = int(state_dict["encoder.model.blocks.0.mlp.w3.weight"].shape[1])
    num_storage_tokens = (
        int(state_dict["encoder.model.storage_tokens"].shape[1])
        if "encoder.model.storage_tokens" in state_dict
        else 0
    )
    qkv_bias = "encoder.model.blocks.0.attn.qkv.bias" in state_dict

    pose_head_hidden_dim = int(state_dict["pose_decoder.camera_head.mlp.0.weight"].shape[0])
    pose_linear_indices = sorted(
        int(m.group(1))
        for k in state_dict
        if (m := re.match(r"^pose_decoder\.camera_head\.mlp\.(\d+)\.weight$", k))
    )
    pose_head_num_mlp_layers = max(1, len(pose_linear_indices) - 1)

    scale_head_hidden_dim = int(state_dict["scale_decoder.mlp.proj.weight"].shape[0])
    scale_head_num_mlp_layers = _max_layer_index(
        state_dict, r"^scale_decoder\.mlp\.mlp\.(\d+)\.0\."
    )
    pointmap_head_type: PointmapHeadType = (
        "mogev2_conv"
        if any(key.startswith("monocular_decoder.output_head.0.neck.") for key in state_dict)
        else "linear"
    )

    track_head = _infer_track_head_config_from_state_dict(
        state_dict,
        embed_dim=embed_dim,
        patch_size=patch_size,
        vct_depth=vct_depth,
        hints=track_hints,
    )
    grounding_cfg = _infer_grounding_config_from_state_dict(
        state_dict,
        embed_dim=embed_dim,
        head_dim=head_dim,
    )

    config_kwargs: dict[str, Any] = {
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "patch_size": patch_size,
        "mlp_hidden_dim": mlp_hidden_dim,
        "encoder_depth": encoder_depth,
        "consolidator_depth": consolidator_depth,
        "vct_depth": vct_depth,
        "num_storage_tokens": num_storage_tokens,
        "qkv_bias": qkv_bias,
        "pose_head_hidden_dim": pose_head_hidden_dim,
        "pose_head_num_mlp_layers": pose_head_num_mlp_layers,
        "scale_head_hidden_dim": scale_head_hidden_dim,
        "scale_head_num_mlp_layers": scale_head_num_mlp_layers,
        "pointmap_head_type": pointmap_head_type,
        "track_head": track_head,
        "grounding": grounding_cfg,
    }
    if overrides:
        config_kwargs.update(overrides)
    return MemorConfig(**config_kwargs)


def _pack_uncompiled_aat_exporters(
    source: Mapping[str, Tensor],
    *,
    embed_dim: int,
    num_sites: int,
    consumed: set[str],
) -> dict[str, Tensor]:
    """Pack ``kv_exporters.layer_<odd>.{norm1, projk, projv}`` into K-first packed format."""
    first_k = source[f"{_AAT_UNCOMPILED_EXPORTERS}layer_1.projk.weight"]
    dtype = first_k.dtype
    device = first_k.device
    has_bias = f"{_AAT_UNCOMPILED_EXPORTERS}layer_1.projk.bias" in source

    weight = torch.empty((2 * num_sites * embed_dim, embed_dim), dtype=dtype, device=device)
    norm_weight = torch.empty((num_sites * embed_dim,), dtype=dtype, device=device)
    norm_bias = torch.empty((num_sites * embed_dim,), dtype=dtype, device=device)
    bias = (
        torch.empty((2 * num_sites * embed_dim,), dtype=dtype, device=device) if has_bias else None
    )

    for site in range(num_sites):
        prefix = f"{_AAT_UNCOMPILED_EXPORTERS}layer_{2 * site + 1}"
        k_rows = slice(site * embed_dim, (site + 1) * embed_dim)
        v_rows = slice((num_sites + site) * embed_dim, (num_sites + site + 1) * embed_dim)
        for suffix in ("projk.weight", "projv.weight", "norm1.weight", "norm1.bias"):
            consumed.add(f"{prefix}.{suffix}")
        weight[k_rows] = source[f"{prefix}.projk.weight"]
        weight[v_rows] = source[f"{prefix}.projv.weight"]
        norm_weight[k_rows] = source[f"{prefix}.norm1.weight"]
        norm_bias[k_rows] = source[f"{prefix}.norm1.bias"]
        if bias is not None:
            consumed.add(f"{prefix}.projk.bias")
            consumed.add(f"{prefix}.projv.bias")
            bias[k_rows] = source[f"{prefix}.projk.bias"]
            bias[v_rows] = source[f"{prefix}.projv.bias"]

    packed = {
        "consolidator.kv_exporter.weight": weight,
        "consolidator.kv_exporter.norm_weight": norm_weight,
        "consolidator.kv_exporter.norm_bias": norm_bias,
    }
    if bias is not None:
        packed["consolidator.kv_exporter.bias"] = bias
    return packed


def _maybe_mask_qkv_bias(
    source: Mapping[str, Tensor],
    bias_key: str,
    consumed: set[str],
) -> Tensor:
    consumed.add(bias_key)
    bias = source[bias_key]
    mask_key = f"{bias_key}_mask"
    if mask_key in source:
        consumed.add(mask_key)
        return bias * source[mask_key].to(bias.dtype)
    return bias


def convert_memor_state_dict(
    source_state_dict: Mapping[str, Tensor],
    *,
    config: MemorConfig | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    track_hints: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Tensor], MemorConfig]:
    """Convert a Memor training state dict to the standalone ``Memor`` schema.

    Args:
        source_state_dict: Training checkpoint ``state_dict`` (compiled or uncompiled AAT,
            with or without optional 4D track or language grounding heads).
        config: Optional explicit :class:`MemorConfig`; inferred from tensor shapes when omitted.
        config_overrides: Optional overrides applied when inferring ``config`` (e.g. sparse policy).
        track_hints: Optional track-head metadata hints (``frame_token``, ``uv_target``, etc.).

    Returns:
        ``(converted_state_dict, resolved_config)`` strictly loadable into
        ``Memor`` and the corresponding standalone decoders in :mod:`memor.decoders`.
    """
    source = _strip_wrapper_prefix(source_state_dict)
    resolved_config = (
        config
        if config is not None
        else infer_config_from_state_dict(
            source,
            overrides=config_overrides,
            track_hints=track_hints,
        )
    )
    converted: dict[str, Tensor] = {}
    consumed: set[str] = set()

    def take(src_key: str) -> Tensor:
        consumed.add(src_key)
        return source[src_key]

    # 1. Encoder (DINOv3 ViT, first N layers)
    converted["encoder.cls_token"] = take("encoder.model.cls_token")
    if resolved_config.num_storage_tokens > 0:
        converted["encoder.storage_tokens"] = take("encoder.model.storage_tokens")
    converted["encoder.patch_embed.proj.weight"] = take("encoder.model.patch_embed.proj.weight")
    converted["encoder.patch_embed.proj.bias"] = take("encoder.model.patch_embed.proj.bias")
    converted["encoder.rope_periods"] = take("encoder.model.rope_embed.periods").float()

    for layer in range(resolved_config.encoder_depth):
        src_p = f"encoder.model.blocks.{layer}"
        dst_p = f"encoder.blocks.{layer}"
        for suffix in (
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
        ):
            converted[f"{dst_p}.{suffix}"] = take(f"{src_p}.{suffix}")
        if resolved_config.qkv_bias:
            converted[f"{dst_p}.attn.qkv.bias"] = _maybe_mask_qkv_bias(
                source, f"{src_p}.attn.qkv.bias", consumed
            )

    # 2. Consolidator (SparseAAT, 16 layers + 8 packed KV exporters)
    if f"{_AAT_PREFIX}rope_periods" in source:
        converted["consolidator.rope_periods"] = take(f"{_AAT_PREFIX}rope_periods").float()
    else:
        converted["consolidator.rope_periods"] = take(
            f"{_AAT_PREFIX}rope_position_embedding.periods"
        ).float()

    for layer in range(resolved_config.consolidator_depth):
        src_p = f"{_AAT_PREFIX}self_attention_blocks.{layer}"
        dst_p = f"consolidator.blocks.{layer}"
        for suffix in (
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
        ):
            converted[f"{dst_p}.{suffix}"] = take(f"{src_p}.{suffix}")
        if resolved_config.qkv_bias:
            converted[f"{dst_p}.attn.qkv.bias"] = _maybe_mask_qkv_bias(
                source, f"{src_p}.attn.qkv.bias", consumed
            )

    if f"{_AAT_PACKED_EXPORTER}weight" in source:
        converted["consolidator.kv_exporter.weight"] = take(f"{_AAT_PACKED_EXPORTER}weight")
        converted["consolidator.kv_exporter.norm_weight"] = take(
            f"{_AAT_PACKED_EXPORTER}norm_weight"
        )
        converted["consolidator.kv_exporter.norm_bias"] = take(f"{_AAT_PACKED_EXPORTER}norm_bias")
        if f"{_AAT_PACKED_EXPORTER}bias" in source:
            converted["consolidator.kv_exporter.bias"] = take(f"{_AAT_PACKED_EXPORTER}bias")
    elif f"{_AAT_UNCOMPILED_EXPORTERS}layer_1.projk.weight" in source:
        converted.update(
            _pack_uncompiled_aat_exporters(
                source,
                embed_dim=resolved_config.embed_dim,
                num_sites=resolved_config.num_aat_kv_sites,
                consumed=consumed,
            )
        )
    else:
        raise ValueError(
            "Source checkpoint has neither packed kv_exporter nor "
            "uncompiled kv_exporters.layer_* keys."
        )

    # 3. Shared VCT KV Exporter (relocated canonical key or legacy block-0 key)
    canonical_vct_prefix = "monocular_decoder.info_sharing.kv_exporters.layer_0"
    legacy_vct_prefix = "monocular_decoder.info_sharing.multi_view_branches.0.0"
    if f"{canonical_vct_prefix}.projk.weight" in source:
        converted["vct_kv_exporter.norm_y.weight"] = take(f"{canonical_vct_prefix}.norm_y.weight")
        converted["vct_kv_exporter.norm_y.bias"] = take(f"{canonical_vct_prefix}.norm_y.bias")
        converted["vct_kv_exporter.projk.weight"] = take(f"{canonical_vct_prefix}.projk.weight")
        converted["vct_kv_exporter.projv.weight"] = take(f"{canonical_vct_prefix}.projv.weight")
        converted["vct_kv_exporter.k_norm.weight"] = take(f"{canonical_vct_prefix}.k_norm.weight")
        if f"{canonical_vct_prefix}.projk.bias" in source:
            converted["vct_kv_exporter.projk.bias"] = take(f"{canonical_vct_prefix}.projk.bias")
        if f"{canonical_vct_prefix}.projv.bias" in source:
            converted["vct_kv_exporter.projv.bias"] = take(f"{canonical_vct_prefix}.projv.bias")
    elif f"{legacy_vct_prefix}.cross_attn.projk.weight" in source:
        converted["vct_kv_exporter.norm_y.weight"] = take(f"{legacy_vct_prefix}.norm_y.weight")
        converted["vct_kv_exporter.norm_y.bias"] = take(f"{legacy_vct_prefix}.norm_y.bias")
        converted["vct_kv_exporter.projk.weight"] = take(
            f"{legacy_vct_prefix}.cross_attn.projk.weight"
        )
        converted["vct_kv_exporter.projv.weight"] = take(
            f"{legacy_vct_prefix}.cross_attn.projv.weight"
        )
        converted["vct_kv_exporter.k_norm.weight"] = take(
            f"{legacy_vct_prefix}.cross_attn.k_norm.weight"
        )
        if f"{legacy_vct_prefix}.cross_attn.projk.bias" in source:
            converted["vct_kv_exporter.projk.bias"] = take(
                f"{legacy_vct_prefix}.cross_attn.projk.bias"
            )
        if f"{legacy_vct_prefix}.cross_attn.projv.bias" in source:
            converted["vct_kv_exporter.projv.bias"] = take(
                f"{legacy_vct_prefix}.cross_attn.projv.bias"
            )
    else:
        raise ValueError("Source checkpoint is missing shared VCT KV exporter parameters.")

    # 4. Three Native Decoders (Pointmap, Pose, Scale)
    def copy_vct_blocks(src_head: str, dst_head: str, *, with_sa: bool) -> None:
        for layer in range(resolved_config.vct_depth):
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
                    converted[f"{dst_b}.{suffix}"] = take(f"{src_b}.{suffix}")
                if resolved_config.qkv_bias:
                    converted[f"{dst_b}.attn.qkv.bias"] = _maybe_mask_qkv_bias(
                        source, f"{src_b}.attn.qkv.bias", consumed
                    )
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
                converted[f"{dst_b}.{suffix}"] = take(f"{src_b}.{suffix}")
            if resolved_config.qkv_bias and f"{src_b}.cross_attn.projq.bias" in source:
                converted[f"{dst_b}.cross_attn.projq.bias"] = take(f"{src_b}.cross_attn.projq.bias")
        converted[f"{dst_head}.norm.weight"] = take(f"{src_head}.info_sharing.norm.weight")
        converted[f"{dst_head}.norm.bias"] = take(f"{src_head}.info_sharing.norm.bias")

    copy_vct_blocks("monocular_decoder", "pointmap_decoder", with_sa=False)
    if resolved_config.pointmap_head_type == "mogev2_conv":
        head_prefix = "monocular_decoder.output_head.0."
        mapped_head_keys = 0
        for key, value in source.items():
            if key.startswith(head_prefix):
                consumed.add(key)
                converted[f"pointmap_decoder.head.{key.removeprefix(head_prefix)}"] = value
                mapped_head_keys += 1
        if mapped_head_keys == 0:
            raise ValueError(
                "Source checkpoint is missing monocular_decoder.output_head.0.* keys for "
                "pointmap_head_type='mogev2_conv'."
            )
    else:
        converted["pointmap_decoder.head.weight"] = take(
            "monocular_decoder.output_head.0.linear.weight"
        )
        converted["pointmap_decoder.head.bias"] = take(
            "monocular_decoder.output_head.0.linear.bias"
        )

    copy_vct_blocks("pose_decoder", "pose_decoder", with_sa=True)
    for key, value in source.items():
        if key.startswith("pose_decoder.camera_head."):
            consumed.add(key)
            converted[key] = value

    copy_vct_blocks("scale_decoder", "scale_decoder", with_sa=False)
    converted["scale_decoder.scale_token"] = take("scale_decoder.scale_token")
    for key, value in source.items():
        if key.startswith("scale_decoder.mlp."):
            consumed.add(key)
            converted[key] = value

    # 5a. Optional 4D Track Decoder (66 parameter tensors + optional FlowAdaptor mean/std buffers)
    if resolved_config.track_head is not None and _has_track_keys(source):
        converted.update(
            _convert_track_state_dict(
                source,
                resolved_config.track_head,
                vct_depth=resolved_config.vct_depth,
                qkv_bias=resolved_config.qkv_bias,
                consumed=consumed,
            )
        )

    # 5b. Optional 3D Referring Language Grounding Head + Fine-Tuned Jina-BERT Text Tower
    if resolved_config.grounding is not None:
        converted.update(
            _convert_grounding_state_dict(source, resolved_config.grounding, consumed=consumed)
        )

    ignored_keys = _IGNORED_ENCODER_KEYS | (
        _IGNORED_GROUNDING_KEYS if resolved_config.grounding is not None else frozenset()
    )
    unmapped = sorted(key for key in source if key not in consumed and key not in ignored_keys)
    if unmapped:
        preview = ", ".join(unmapped[:10])
        suffix = f" ... (+{len(unmapped) - 10} more)" if len(unmapped) > 10 else ""
        raise ValueError(
            f"Refusing to silently drop {len(unmapped)} unmapped source checkpoint keys: "
            f"{preview}{suffix}"
        )

    # Clone into contiguous CPU tensors for safe safetensors serialization (no shared storage).
    converted = {key: tensor.detach().contiguous() for key, tensor in converted.items()}
    return converted, resolved_config


def _extract_verified_bundled_linear_head(
    linear_head_source: str | Path,
    dpt_converted: Mapping[str, Tensor],
    config: MemorConfig,
) -> dict[str, Tensor]:
    """Load and verify a linear pointmap head to bundle alongside a DPT default package.

    Accepts either a raw training ``.pth`` checkpoint or a converted ``.safetensors`` file,
    checks that every shared backbone/VCT/pose/scale tensor matches ``dpt_converted`` exactly,
    and returns ``pointmap_decoder.linear_head.{weight,bias}`` in IEEE FP32.
    """
    src_path = Path(linear_head_source).expanduser()
    if src_path.is_dir():
        src_path = src_path / "model.safetensors"
    if not src_path.is_file():
        raise FileNotFoundError(f"linear_head_source does not exist: {src_path}.")

    if src_path.suffix == ".safetensors":
        with safe_open(str(src_path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if "pointmap_decoder.linear_head.weight" in keys:
                weight_key = "pointmap_decoder.linear_head.weight"
                bias_key = "pointmap_decoder.linear_head.bias"
            elif "pointmap_decoder.head.weight" in keys:
                weight_key = "pointmap_decoder.head.weight"
                bias_key = "pointmap_decoder.head.bias"
            else:
                raise ValueError(
                    f"{src_path} does not contain linear pointmap head weights "
                    "(expected pointmap_decoder.head.{weight,bias})."
                )
            linear_converted = {k: handle.get_tensor(k) for k in keys}
        lin_weight = linear_converted[weight_key]
        lin_bias = linear_converted[bias_key]
    else:
        lin_payload = _load_torch_checkpoint(src_path)
        lin_raw = (
            lin_payload["model"]
            if isinstance(lin_payload, Mapping) and "model" in lin_payload
            else lin_payload
        )
        linear_converted, lin_cfg = convert_memor_state_dict(lin_raw)
        del lin_payload, lin_raw
        if lin_cfg.pointmap_head_type != "linear":
            raise ValueError(
                f"linear_head_source {src_path} has "
                f"pointmap_head_type={lin_cfg.pointmap_head_type!r}, expected 'linear'."
            )
        lin_weight = linear_converted["pointmap_decoder.head.weight"]
        lin_bias = linear_converted["pointmap_decoder.head.bias"]

    # Verify strict equality across all shared backbone/VCT/pose/scale tensors.
    shared_prefixes = (
        "encoder.",
        "consolidator.",
        "vct_kv_exporter.",
        "pointmap_decoder.blocks.",
        "pointmap_decoder.norm.",
        "pose_decoder.",
        "scale_decoder.",
    )
    mismatched: list[str] = []
    for key, dpt_tensor in dpt_converted.items():
        if not key.startswith(shared_prefixes):
            continue
        if key not in linear_converted:
            mismatched.append(f"{key} (missing in linear_head_source)")
            continue
        lin_tensor = linear_converted[key]
        if lin_tensor.shape != dpt_tensor.shape or not torch.equal(
            lin_tensor.detach().cpu(), dpt_tensor.detach().cpu()
        ):
            mismatched.append(key)
    if mismatched:
        preview = ", ".join(mismatched[:6])
        suffix = f" ... (+{len(mismatched) - 6} more)" if len(mismatched) > 6 else ""
        raise ValueError(
            f"Refusing to bundle linear head from {src_path}: {len(mismatched)} shared "
            f"backbone/VCT/geometry tensors differ from the DPT checkpoint ({preview}{suffix}). "
            "Dual-head bundling requires a frozen-trunk DPT checkpoint sharing exact VCT weights."
        )

    expected_out = 4 * (config.patch_size**2)
    if lin_weight.shape != (expected_out, config.embed_dim) or lin_bias.shape != (expected_out,):
        raise ValueError(
            f"Unexpected linear head shape in {src_path}: weight={tuple(lin_weight.shape)}, "
            f"bias={tuple(lin_bias.shape)}, expected ({expected_out}, {config.embed_dim}) and "
            f"({expected_out},)."
        )

    return {
        "pointmap_decoder.linear_head.weight": lin_weight.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous(),
        "pointmap_decoder.linear_head.bias": lin_bias.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous(),
    }


def convert_checkpoint_file(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    filename: str = "model.safetensors",
    fold_weights: bool = False,
    weight_dtype: str = "float32",
    linear_head_source: str | Path | None = None,
    extract_track_head: bool = False,
    track_frame_token: TrackFrameToken | None = None,
    track_uv_target: TrackUVTarget | None = None,
    extract_grounding_head: bool = False,
    grounding_vocab_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Convert a ``.pth`` training checkpoint into standalone ``.safetensors`` + JSON config.

    Dual-head default package mode:
    - ``linear_head_source``: when converting a DPT (``mogev2_conv``) checkpoint, verifies that
      the supplied linear checkpoint shares identical backbone/VCT weights and bundles its
      FP32 ``pointmap_decoder.linear_head.{weight,bias}`` tensors into the same default
      ``model.safetensors`` alongside the default DPT head.

    Head-only extraction modes (mutually exclusive):
    - ``extract_track_head=True``: exports only the 4D track head to
      ``track_head.safetensors`` (or ``filename``) + ``track_head_config.json``.
    - ``extract_grounding_head=True``: exports only the language grounding head to
      ``grounding_head.safetensors`` (or ``filename``) + ``grounding_head_config.json``
      with BERT ``vocab.txt`` embedded under metadata key ``memor.grounding_vocab``.
    """
    if extract_track_head and extract_grounding_head:
        raise ValueError("At most one of extract_track_head or extract_grounding_head may be set.")
    if linear_head_source is not None and (extract_track_head or extract_grounding_head):
        raise ValueError(
            "linear_head_source cannot be combined with extract_track_head or "
            "extract_grounding_head."
        )

    source_path = Path(source_path).expanduser()
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = _load_torch_checkpoint(source_path)
    state_dict = (
        payload["model"] if isinstance(payload, Mapping) and "model" in payload else payload
    )

    if extract_grounding_head:
        if not _has_grounding_keys(_strip_wrapper_prefix(state_dict)):
            raise ValueError(
                f"Source checkpoint {source_path} does not contain any grounding_decoder.* weights."
            )
        converted_grounding, grounding_cfg = convert_grounding_head_state_dict(state_dict)
        del payload, state_dict
        grounding_only = {
            k.removeprefix("grounding_head."): v
            for k, v in converted_grounding.items()
            if k.startswith("grounding_head.")
        }
        del converted_grounding
        with torch.device("meta"):
            head = GroundingHead(grounding_cfg)
        head.load_state_dict(grounding_only, strict=True, assign=True)
        head.text_encoder.refresh_non_persistent_buffers_()
        head.eval()
        if fold_weights:
            fold_grounding_head(head)
        if weight_dtype != "float32":
            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
            if weight_dtype not in dtype_map:
                raise ValueError(f"Unsupported weight_dtype: {weight_dtype!r}.")
            cast_inference_weights(head, dtype_map[weight_dtype])
        vocab_text = resolve_grounding_vocab_text(
            vocab_path=grounding_vocab_path,
            checkpoint_dir=source_path.parent,
        )
        metadata = {GROUNDING_VOCAB_METADATA_KEY: vocab_text}
        final_grounding_state = {
            f"grounding_head.{k}": v.detach().cpu().contiguous()
            for k, v in head.state_dict().items()
        }
        del head, grounding_only
        out_name = DEFAULT_GROUNDING_HEAD_FILENAME if filename == "model.safetensors" else filename
        weights_path = output_dir / out_name
        config_path = output_dir / DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME
        save_file(final_grounding_state, str(weights_path), metadata=metadata)
        config_path.write_text(
            json.dumps(grounding_cfg.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return weights_path, config_path

    track_hints = _read_sibling_track_hints(source_path)
    if track_frame_token is not None:
        track_hints["frame_token"] = track_frame_token
    if track_uv_target is not None:
        track_hints["uv_target"] = track_uv_target

    if extract_track_head:
        converted_track, track_model_cfg, track_cfg = convert_track_head_state_dict(
            state_dict, track_hints=track_hints
        )
        del payload, state_dict
        track_only = {
            k.removeprefix("track_decoder."): v
            for k, v in converted_track.items()
            if k.startswith("track_decoder.")
        }
        del converted_track
        with torch.device("meta"):
            track_head = TrackDecoder(track_model_cfg, track_cfg)
        track_head.load_state_dict(track_only, strict=True, assign=True)
        track_head.eval()
        if fold_weights:
            fold_track_decoder(track_head)
        if weight_dtype != "float32":
            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
            if weight_dtype not in dtype_map:
                raise ValueError(f"Unsupported weight_dtype: {weight_dtype!r}.")
            cast_inference_weights(track_head, dtype_map[weight_dtype])
        final_track_state = {
            f"track_decoder.{k}": v.detach().cpu().contiguous()
            for k, v in track_head.state_dict().items()
        }
        del track_head, track_only
        out_name = DEFAULT_TRACK_HEAD_FILENAME if filename == "model.safetensors" else filename
        weights_path = output_dir / out_name
        config_path = output_dir / DEFAULT_TRACK_HEAD_CONFIG_FILENAME
        save_file(final_track_state, str(weights_path))
        config_path.write_text(
            json.dumps(track_cfg.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return weights_path, config_path

    converted, config = convert_memor_state_dict(
        state_dict,
        track_hints=track_hints,
    )
    del payload, state_dict

    bundled_linear_head: dict[str, Tensor] | None = None
    if linear_head_source is not None:
        if config.pointmap_head_type != "mogev2_conv":
            raise ValueError(
                "linear_head_source is only for bundling a linear pointmap head into a DPT "
                f"('mogev2_conv') checkpoint, got pointmap_head_type={config.pointmap_head_type!r}."
            )
        bundled_linear_head = _extract_verified_bundled_linear_head(
            linear_head_source, converted, config
        )

    # Validate strict loading on ``meta`` + ``assign=True`` (avoids 33 GB throwaway CPU init).
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    if weight_dtype != "float32" and weight_dtype not in dtype_map:
        raise ValueError(f"Unsupported weight_dtype: {weight_dtype!r}.")
    cast_dtype = None if weight_dtype == "float32" else dtype_map[weight_dtype]

    backbone_state = {
        k: v for k, v in converted.items() if k.startswith(("encoder.", "consolidator."))
    }
    geom_prefixes = (
        "vct_kv_exporter.",
        "pointmap_decoder.",
        "pose_decoder.",
        "scale_decoder.",
    )
    geom_state = {k: v for k, v in converted.items() if k.startswith(geom_prefixes)}
    track_state = {
        k.removeprefix("track_decoder."): v
        for k, v in converted.items()
        if k.startswith("track_decoder.")
    }
    grounding_state = {
        k.removeprefix("grounding_head."): v
        for k, v in converted.items()
        if k.startswith("grounding_head.")
    }
    nav_state = {
        k.removeprefix("navigation_decoder."): v
        for k, v in converted.items()
        if k.startswith("navigation_decoder.")
    }
    accounted = (
        len(backbone_state)
        + len(geom_state)
        + len(track_state)
        + len(grounding_state)
        + len(nav_state)
    )
    if accounted != len(converted):
        known = (
            "encoder.",
            "consolidator.",
            *geom_prefixes,
            "track_decoder.",
            "grounding_head.",
            "navigation_decoder.",
        )
        unknown = sorted(k for k in converted if not k.startswith(known))
        raise ValueError(f"Unexpected keys in converted checkpoint: {unknown[:8]}")

    final_state: dict[str, Tensor] = {}

    with torch.device("meta"):
        model = Memor(config)
    model.load_state_dict(backbone_state, strict=True, assign=True)
    model.encoder.register_buffer(
        "_image_mean",
        torch.tensor(config.image_mean, dtype=torch.float32).view(1, 3, 1, 1),
        persistent=False,
    )
    model.encoder.register_buffer(
        "_image_std",
        torch.tensor(config.image_std, dtype=torch.float32).view(1, 3, 1, 1),
        persistent=False,
    )
    model.eval()
    if fold_weights:
        model.fold_weights_()
    if cast_dtype is not None:
        model.store_weights_in_compute_dtype_(cast_dtype)
    for k, v in model.state_dict().items():
        final_state[k] = v.detach().cpu().contiguous()
    del model, backbone_state

    with torch.device("meta"):
        geom_dec = GeometryDecoder.from_config(config)
    for mod, prefix in (
        (geom_dec.vct_kv_exporter, "vct_kv_exporter."),
        (geom_dec.pointmap_decoder, "pointmap_decoder."),
        (geom_dec.pose_decoder, "pose_decoder."),
        (geom_dec.scale_decoder, "scale_decoder."),
    ):
        sub = {k[len(prefix) :]: v for k, v in geom_state.items() if k.startswith(prefix)}
        mod.load_state_dict(sub, strict=True, assign=True)
    geom_dec.eval()
    if fold_weights:
        geom_dec.fold_weights_()
    if cast_dtype is not None:
        geom_dec.store_weights_in_compute_dtype_(cast_dtype)
    for k, v in geom_dec.state_dict().items():
        final_state[k] = v.detach().cpu().contiguous()
    if bundled_linear_head is not None:
        final_state.update(bundled_linear_head)
    del geom_dec, geom_state

    if config.track_head is not None:
        with torch.device("meta"):
            th = TrackDecoder(config, config.track_head)
        th.load_state_dict(track_state, strict=True, assign=True)
        th.eval()
        if fold_weights:
            fold_track_decoder(th)
        if cast_dtype is not None:
            cast_inference_weights(th, cast_dtype)
        for k, v in th.state_dict().items():
            final_state[f"track_decoder.{k}"] = v.detach().cpu().contiguous()
        del th, track_state

    if config.grounding is not None:
        with torch.device("meta"):
            gh = GroundingHead(config.grounding)
        gh.load_state_dict(grounding_state, strict=True, assign=True)
        gh.text_encoder.refresh_non_persistent_buffers_()
        gh.eval()
        if fold_weights:
            fold_grounding_head(gh)
        if cast_dtype is not None:
            cast_inference_weights(gh, cast_dtype)
        for k, v in gh.state_dict().items():
            final_state[f"grounding_head.{k}"] = v.detach().cpu().contiguous()
        del gh, grounding_state

    if config.navigation is not None:
        with torch.device("meta"):
            nh = NavigationDecoder(config.navigation)
        nh.load_state_dict(nav_state, strict=True, assign=True)
        nh.eval()
        if fold_weights:
            fold_navigation_decoder_weights(nh)
        if cast_dtype is not None:
            cast_navigation_decoder_weights(nh, cast_dtype)
        for k, v in nh.state_dict().items():
            final_state[f"navigation_decoder.{k}"] = v.detach().cpu().contiguous()
        del nh, nav_state

    metadata: dict[str, str] | None = None
    if config.grounding is not None:
        vocab_text = resolve_grounding_vocab_text(
            vocab_path=grounding_vocab_path,
            checkpoint_dir=source_path.parent,
        )
        metadata = {GROUNDING_VOCAB_METADATA_KEY: vocab_text}

    del converted
    weights_path = output_dir / filename
    config_path = output_dir / "config.json"
    save_file(final_state, str(weights_path), metadata=metadata)
    available_heads = (
        ["dpt", "linear"]
        if bundled_linear_head is not None
        else (["dpt"] if config.pointmap_head_type == "mogev2_conv" else ["linear"])
    )
    config_payload = {
        "model_type": "memor",
        "architectures": ["Memor"],
        "available_pointmap_heads": available_heads,
        **config.to_dict(),
    }
    config_path.write_text(
        json.dumps(config_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return weights_path, config_path


# ---------------------------------------------------------------------------
# Navigation head checkpoint conversion (TemporalPoseFlowDecoder -> NavigationDecoder)
# ---------------------------------------------------------------------------


def _ordered_goal_encoder_prefixes(state_dict: Mapping[str, Tensor]) -> list[str]:
    """Return nested training ``goal_encoder.encoder.<nested>`` prefixes in forward order."""
    entries: list[tuple[tuple[int, int], str]] = []
    prefix = "goal_encoder.encoder."
    suffix = ".weight"
    for key in state_dict:
        if not (key.startswith(prefix) and key.endswith(suffix)):
            continue
        inner = key[len(prefix) : -len(suffix)]
        parts = inner.split(".")
        if not parts or any(part not in ("0", "1") for part in parts):
            raise ValueError(f"Unexpected goal_encoder key format: {key!r}.")
        leading_zeros = 0
        for part in parts[:-1]:
            if part != "0":
                raise ValueError(f"Unexpected nested goal_encoder key path: {key!r}.")
            leading_zeros += 1
        last_index = int(parts[-1])
        entries.append(((-leading_zeros, last_index), f"{prefix}{inner}"))

    if len(entries) < 2:
        raise ValueError(
            "Source navigation checkpoint must contain at least 2 goal_encoder.encoder.*.weight "
            f"tensors, found {len(entries)}."
        )
    entries.sort(key=lambda item: item[0])
    return [item[1] for item in entries]


def infer_navigation_config_from_state_dict(
    state_dict: Mapping[str, Tensor],
    *,
    overrides: Mapping[str, Any] | None = None,
) -> NavigationConfig:
    """Infer a :class:`NavigationConfig` directly from a ``TemporalPoseFlowDecoder`` state dict."""
    source = _strip_wrapper_prefix(state_dict)
    branch_prefix = "info_sharing.multi_view_branches.0"

    vct_depth = _max_layer_index(source, r"^info_sharing\.multi_view_branches\.0\.(\d+)\.")
    embed_dim = int(source["info_sharing.norm.weight"].shape[0])
    head_dim = int(source[f"{branch_prefix}.0.cross_attn.q_norm.weight"].shape[0])
    if embed_dim % head_dim != 0:
        raise ValueError(f"embed_dim ({embed_dim}) is not divisible by head_dim ({head_dim}).")
    num_heads = embed_dim // head_dim
    mlp_hidden_dim = int(source[f"{branch_prefix}.0.mlp.w3.weight"].shape[1])
    qkv_bias = f"{branch_prefix}.0.attn.qkv.bias" in source

    horizon = int(source["position_embed"].shape[1])
    pose_dim = int(source["pose_embed.weight"].shape[1])
    readout_hidden_dim = int(source["pose_readout.proj.weight"].shape[0])

    goal_prefixes = _ordered_goal_encoder_prefixes(source)
    goal_intermediate_dims = tuple(
        int(source[f"{pfx}.weight"].shape[0]) for pfx in goal_prefixes[:-1]
    )

    velocity_span_indicator = "velocity_span_embed.weight" in source
    velocity_absent_token = "velocity_absent" in source
    scale_target_mode: ScaleTargetMode = (
        "learned_prior" if "scale_prior.norm.weight" in source else "none"
    )

    config_kwargs: dict[str, Any] = {
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "vct_depth": vct_depth,
        "mlp_hidden_dim": mlp_hidden_dim,
        "qkv_bias": qkv_bias,
        "horizon": horizon,
        "pose_dim": pose_dim,
        "readout_hidden_dim": readout_hidden_dim,
        "goal_intermediate_dims": goal_intermediate_dims,
        "velocity_span_indicator": velocity_span_indicator,
        "velocity_absent_token": velocity_absent_token,
        "scale_target_mode": scale_target_mode,
    }
    if overrides:
        config_kwargs.update(overrides)
    return NavigationConfig(**config_kwargs)


def convert_navigation_state_dict(
    source_state_dict: Mapping[str, Tensor],
    *,
    config: NavigationConfig | None = None,
    config_overrides: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Tensor], NavigationConfig]:
    """Convert a ``TemporalPoseFlowDecoder`` state dict to standalone ``NavigationDecoder`` schema.

    Verifies that all ``vct_depth`` layers share bit-identical KV exporter weights
    (``norm_y.{weight,bias}``, ``cross_attn.{projk,projv}.weight``,
    ``cross_attn.k_norm.weight``, plus optional biases), stores one deduplicated
    copy under ``kv_exporter.*``, refuses any unmapped source keys, and validates
    strict loading on the ``meta`` device.
    """
    source = _strip_wrapper_prefix(source_state_dict)
    resolved_config = (
        config
        if config is not None
        else infer_navigation_config_from_state_dict(source, overrides=config_overrides)
    )
    converted: dict[str, Tensor] = {}
    consumed: set[str] = set()

    def take(src_key: str) -> Tensor:
        if src_key not in source:
            raise ValueError(f"Source navigation checkpoint is missing required key {src_key!r}.")
        consumed.add(src_key)
        return source[src_key]

    branch_prefix = "info_sharing.multi_view_branches.0"
    canonical_kv_prefix = "info_sharing.kv_exporters.layer_0"

    # 1. Shared navigation KV exporter (verify bit-identical across all vct_depth layers).
    if f"{branch_prefix}.0.cross_attn.projk.weight" in source:
        kv_pairs: list[tuple[str, str]] = [
            ("norm_y.weight", "kv_exporter.norm_y.weight"),
            ("norm_y.bias", "kv_exporter.norm_y.bias"),
            ("cross_attn.projk.weight", "kv_exporter.projk.weight"),
            ("cross_attn.projv.weight", "kv_exporter.projv.weight"),
            ("cross_attn.k_norm.weight", "kv_exporter.k_norm.weight"),
        ]
        for opt_src, opt_dst in (
            ("cross_attn.projk.bias", "kv_exporter.projk.bias"),
            ("cross_attn.projv.bias", "kv_exporter.projv.bias"),
        ):
            if f"{branch_prefix}.0.{opt_src}" in source:
                kv_pairs.append((opt_src, opt_dst))

        for src_suffix, dst_key in kv_pairs:
            layer0_key = f"{branch_prefix}.0.{src_suffix}"
            ref = take(layer0_key)
            converted[dst_key] = ref
            for layer in range(1, resolved_config.vct_depth):
                layer_key = f"{branch_prefix}.{layer}.{src_suffix}"
                other = take(layer_key)
                if not torch.equal(ref, other):
                    raise ValueError(
                        f"Layer {layer} shared KV tensor {layer_key!r} is not bit-identical "
                        f"to layer 0 ({layer0_key!r}); expected one shared KV site."
                    )
    elif f"{canonical_kv_prefix}.projk.weight" in source:
        for suffix in (
            "norm_y.weight",
            "norm_y.bias",
            "projk.weight",
            "projv.weight",
            "k_norm.weight",
        ):
            converted[f"kv_exporter.{suffix}"] = take(f"{canonical_kv_prefix}.{suffix}")
        for opt_bias in ("projk.bias", "projv.bias"):
            if f"{canonical_kv_prefix}.{opt_bias}" in source:
                converted[f"kv_exporter.{opt_bias}"] = take(f"{canonical_kv_prefix}.{opt_bias}")
    else:
        raise ValueError("Source navigation checkpoint is missing shared KV exporter parameters.")

    # 2. VCT blocks (CA-then-SA) + final LayerNorm.
    for layer in range(resolved_config.vct_depth):
        src_b = f"{branch_prefix}.{layer}"
        dst_b = f"blocks.{layer}"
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
            converted[f"{dst_b}.{suffix}"] = take(f"{src_b}.{suffix}")
        if resolved_config.qkv_bias:
            converted[f"{dst_b}.attn.qkv.bias"] = _maybe_mask_qkv_bias(
                source, f"{src_b}.attn.qkv.bias", consumed
            )
            if f"{src_b}.cross_attn.projq.bias" in source:
                converted[f"{dst_b}.cross_attn.projq.bias"] = take(f"{src_b}.cross_attn.projq.bias")

    converted["norm.weight"] = take("info_sharing.norm.weight")
    converted["norm.bias"] = take("info_sharing.norm.bias")

    # 3. GoalEncoder (nested nn.Sequential -> flat ModuleList layers.0..N).
    goal_prefixes = _ordered_goal_encoder_prefixes(source)
    expected_layers = len(resolved_config.goal_intermediate_dims) + 1
    if len(goal_prefixes) != expected_layers:
        raise ValueError(
            f"Found {len(goal_prefixes)} goal_encoder layers, expected {expected_layers} "
            f"for goal_intermediate_dims={resolved_config.goal_intermediate_dims}."
        )
    for idx, src_pfx in enumerate(goal_prefixes):
        converted[f"goal_encoder.layers.{idx}.weight"] = take(f"{src_pfx}.weight")
        converted[f"goal_encoder.layers.{idx}.bias"] = take(f"{src_pfx}.bias")
    converted["goal_encoder.norm_layer.weight"] = take("goal_encoder.norm_layer.weight")
    converted["goal_encoder.norm_layer.bias"] = take("goal_encoder.norm_layer.bias")

    # 4. Conditioning and readout parameters.
    direct_keys = (
        "position_embed",
        "null_goal",
        "scale_query",
        "velocity_embed.weight",
        "velocity_embed.bias",
        "image_summary_embed.weight",
        "image_summary_embed.bias",
        "capture_time_embed.0.weight",
        "capture_time_embed.0.bias",
        "capture_time_embed.2.weight",
        "capture_time_embed.2.bias",
        "pose_embed.weight",
        "pose_embed.bias",
        "time_embed.0.weight",
        "time_embed.0.bias",
        "time_embed.2.weight",
        "time_embed.2.bias",
        "scale_embed.weight",
        "scale_embed.bias",
        "scale_readout.weight",
        "scale_readout.bias",
        "pose_readout.proj.weight",
        "pose_readout.proj.bias",
        "pose_readout.mlp.0.0.weight",
        "pose_readout.mlp.0.0.bias",
        "pose_readout.mlp.1.0.weight",
        "pose_readout.mlp.1.0.bias",
        "pose_readout.output_proj.weight",
        "pose_readout.output_proj.bias",
    )
    for key in direct_keys:
        converted[key] = take(key)

    if resolved_config.velocity_span_indicator:
        converted["velocity_span_embed.weight"] = take("velocity_span_embed.weight")

    if resolved_config.velocity_absent_token:
        if "velocity_absent" in source:
            converted["velocity_absent"] = take("velocity_absent")
        else:
            converted["velocity_absent"] = torch.zeros(
                resolved_config.embed_dim, dtype=torch.float32
            )

    if resolved_config.scale_target_mode == "learned_prior":
        for key in (
            "scale_prior.norm.weight",
            "scale_prior.norm.bias",
            "scale_prior.hidden.weight",
            "scale_prior.hidden.bias",
            "scale_prior.readout.weight",
            "scale_prior.readout.bias",
        ):
            converted[key] = take(key)

    # 5. Strict zero-drop check.
    unmapped = sorted(key for key in source if key not in consumed)
    if unmapped:
        preview = ", ".join(unmapped[:10])
        suffix = f" ... (+{len(unmapped) - 10} more)" if len(unmapped) > 10 else ""
        raise ValueError(
            f"Refusing to silently drop {len(unmapped)} unmapped source navigation keys: "
            f"{preview}{suffix}"
        )

    converted = {key: tensor.detach().contiguous() for key, tensor in converted.items()}

    # 6. Validate strict loading on meta + assign=True.
    with torch.device("meta"):
        decoder = NavigationDecoder(resolved_config)
    for proj_name in ("projk", "projv"):
        bias_key = f"kv_exporter.{proj_name}.bias"
        proj = getattr(decoder.kv_exporter, proj_name)
        if bias_key in converted and proj.bias is None:
            proj.bias = torch.nn.Parameter(
                torch.empty_like(converted[bias_key], device="meta"),
                requires_grad=False,
            )
    decoder.load_state_dict(dict(converted), strict=True, assign=True)
    del decoder

    return converted, resolved_config


def convert_navigation_checkpoint_file(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    filename: str = "navigation.safetensors",
    fold_weights: bool = False,
    weight_dtype: str = "float32",
    config_overrides: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Convert a navigation ``.pth`` checkpoint to ``navigation.safetensors`` + ``config.json``."""
    source_path = Path(source_path).expanduser()
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = _load_torch_checkpoint(source_path)
    inferred_overrides: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        raw_cfg = payload.get("config")
        loss_cfg = raw_cfg.get("loss", {}) if isinstance(raw_cfg, Mapping) else {}
        if isinstance(loss_cfg, Mapping):
            if "scale_target" in loss_cfg:
                inferred_overrides["scale_target_mode"] = str(loss_cfg["scale_target"])
            if "scale_mean" in loss_cfg:
                inferred_overrides["scale_mean"] = float(loss_cfg["scale_mean"])
            if "scale_std" in loss_cfg:
                inferred_overrides["scale_std"] = float(loss_cfg["scale_std"])
        state_dict = payload.get("model", payload)
    else:
        state_dict = payload
    if config_overrides:
        inferred_overrides.update(config_overrides)

    converted, config = convert_navigation_state_dict(
        state_dict,
        config_overrides=inferred_overrides or None,
    )
    del payload, state_dict

    with torch.device("meta"):
        decoder = NavigationDecoder(config)
    for proj_name in ("projk", "projv"):
        bias_key = f"kv_exporter.{proj_name}.bias"
        proj = getattr(decoder.kv_exporter, proj_name)
        if bias_key in converted and proj.bias is None:
            proj.bias = torch.nn.Parameter(
                torch.empty_like(converted[bias_key], device="meta"),
                requires_grad=False,
            )
            decoder.kv_exporter.norm_folded = True
    decoder.load_state_dict(converted, strict=True, assign=True)
    decoder.eval()
    if fold_weights:
        fold_navigation_decoder_weights(decoder)
    if weight_dtype != "float32":
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
        if weight_dtype not in dtype_map:
            raise ValueError(f"Unsupported weight_dtype: {weight_dtype!r}.")
        cast_navigation_decoder_weights(decoder, dtype_map[weight_dtype])

    final_state = {k: v.detach().cpu().contiguous() for k, v in decoder.state_dict().items()}
    del decoder, converted

    weights_path = output_dir / filename
    config_path = output_dir / "config.json"
    save_file(final_state, str(weights_path))
    config_payload = {
        "model_type": "memor_navigation",
        "architectures": ["NavigationDecoder"],
        **config.to_dict(),
    }
    config_path.write_text(
        json.dumps(config_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return weights_path, config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Input Memor .pth checkpoint.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for safetensors weights and JSON config.",
    )
    parser.add_argument(
        "--navigation",
        action="store_true",
        help="Convert a TemporalPoseFlowDecoder navigation checkpoint instead of a Memor backbone.",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help=(
            "Output safetensors filename (default: model.safetensors, "
            "track_head.safetensors with --extract-track-head, "
            "grounding_head.safetensors with --extract-grounding-head, or "
            "navigation.safetensors with --navigation)."
        ),
    )
    parser.add_argument(
        "--fold-weights",
        action="store_true",
        help="Fold LayerScales and KV exporter LayerNorm affines into weights.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
        help="Storage dtype for transformer projection weights (default: float32).",
    )
    parser.add_argument(
        "--linear-head-source",
        type=Path,
        default=None,
        help=(
            "Optional matching linear-head checkpoint (.pth or .safetensors) whose linear "
            "pointmap head is verified and bundled into a DPT default package as "
            "pointmap_decoder.linear_head.{weight,bias}."
        ),
    )
    parser.add_argument(
        "--extract-track-head",
        action="store_true",
        help="Export only the 4D track head into track_head.safetensors + track_head_config.json.",
    )
    parser.add_argument(
        "--track-frame-token",
        choices=("cls", "patch_mean", "memory_mean", "memory_cls"),
        default=None,
        help="Optional override for TrackHeadConfig.frame_token.",
    )
    parser.add_argument(
        "--track-uv-target",
        choices=("offset", "absolute"),
        default=None,
        help="Optional override for TrackHeadConfig.uv_target.",
    )
    parser.add_argument(
        "--extract-grounding-head",
        action="store_true",
        help=(
            "Export only the language grounding head into grounding_head.safetensors + "
            "grounding_head_config.json (with embedded memor.grounding_vocab metadata)."
        ),
    )
    parser.add_argument(
        "--grounding-vocab",
        type=Path,
        default=None,
        help="Optional path to jina-clip-v1 vocab.txt embedded into safetensors metadata.",
    )
    args = parser.parse_args()

    extract_flags = (args.extract_track_head, args.extract_grounding_head)
    if args.navigation and (any(extract_flags) or args.linear_head_source is not None):
        parser.error(
            "--navigation cannot be combined with --extract-track-head, --extract-grounding-head, "
            "or --linear-head-source."
        )
    if sum(bool(flag) for flag in extract_flags) > 1:
        parser.error("At most one of --extract-track-head or --extract-grounding-head may be set.")
    if args.linear_head_source is not None and any(extract_flags):
        parser.error(
            "--linear-head-source cannot be combined with --extract-track-head or "
            "--extract-grounding-head."
        )

    if args.navigation:
        weights_path, config_path = convert_navigation_checkpoint_file(
            args.source,
            args.output_dir,
            filename=args.filename or "navigation.safetensors",
            fold_weights=args.fold_weights,
            weight_dtype=args.dtype,
        )
    else:
        weights_path, config_path = convert_checkpoint_file(
            args.source,
            args.output_dir,
            filename=args.filename or "model.safetensors",
            fold_weights=args.fold_weights,
            weight_dtype=args.dtype,
            linear_head_source=args.linear_head_source,
            extract_track_head=args.extract_track_head,
            track_frame_token=args.track_frame_token,
            track_uv_target=args.track_uv_target,
            extract_grounding_head=args.extract_grounding_head,
            grounding_vocab_path=args.grounding_vocab,
        )
    print(f"Wrote {weights_path}")
    print(f"Wrote {config_path}")


if __name__ == "__main__":
    main()
