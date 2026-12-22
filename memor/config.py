# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Architecture, sparse routing, and inference configuration for Memor."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Literal

import torch

from memor._device import device_compute_dtype, is_accelerator_device

BackendMode = Literal[
    "auto",
    "exact_optimized",
    "exact_eager",
    "accelerated",
    "accelerated_w8a16_kv8",
]
ResolvedBackend = Literal[
    "exact_optimized",
    "exact_eager",
    "accelerated",
    "accelerated_w8a16_kv8",
]
QuantizeMode = Literal["auto", "off", "w8a16", "kv_int8", "w8a16_kv8"]
RoutingMode = Literal["auto", "sparse", "dense"]
CachePolicy = Literal["lru", "ewma", "reader_ewma"]
PointmapHeadType = Literal["linear", "mogev2_conv"]
PointmapHeadChoice = Literal["dpt", "mogev2_conv", "linear"]


def normalize_pointmap_head(choice: str | None) -> PointmapHeadType | None:
    """Normalize a pointmap head selector (``'dpt'``, ``'mogev2_conv'``, or ``'linear'``)."""
    if choice is None:
        return None
    if choice in ("dpt", "mogev2_conv"):
        return "mogev2_conv"
    if choice == "linear":
        return "linear"
    raise ValueError(
        f"pointmap_head must be 'dpt', 'mogev2_conv', 'linear', or None, got {choice!r}."
    )


TrackFrameToken = Literal["cls", "patch_mean", "memory_mean", "memory_cls"]
TrackConditioningFrames = Literal["src_tgt", "tgt", "src_tgt_cam"]
TrackConditioningCombine = Literal["linear_sum", "concat_mlp"]
TrackUVTarget = Literal["offset", "absolute"]
CameraEncodingType = Literal["none", "rotation", "rotation_translation"]
CoordinateFrame = Literal["memor", "first_view"]
ScaleTargetMode = Literal["none", "standardized", "learned_prior"]

ACCELERATED_BACKENDS: tuple[Literal["accelerated", "accelerated_w8a16_kv8"], ...] = (
    "accelerated",
    "accelerated_w8a16_kv8",
)


def compute_swiglu_hidden_dim(embed_dim: int, mlp_ratio: float) -> int:
    """Compute the DINOv3 / SwiGLU hidden width rounded up to a multiple of 8."""
    base_dim = int(int(embed_dim * float(mlp_ratio)) * 2 / 3)
    return (base_dim + 7) // 8 * 8


def _normalize_topk_above_views(
    raw: Mapping[int | str, int] | tuple[tuple[int, int], ...] | None,
) -> dict[int, int]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        items = [(int(views), int(topk)) for views, topk in raw.items()]
    else:
        items = [(int(views), int(topk)) for views, topk in raw]
    items.sort(key=lambda pair: pair[0])
    result: dict[int, int] = {}
    for views, topk in items:
        if views < 1 or topk < 1:
            raise ValueError(f"topk_above_views entries must be positive, got ({views}, {topk}).")
        result[views] = topk
    return result


@dataclass(frozen=True)
class SparseRoutingPolicy:
    """Block-sparse MoBA mean-K routing policy for global AAT layers.

    ``topk_above_views`` maps view-count thresholds to elevated top-K budgets:
    for a sequence of ``V`` views, the largest threshold strictly less than
    ``V`` sets the effective top-K budget (otherwise ``topk``).
    """

    block_size: int = 64
    topk: int = 64
    topk_above_views: tuple[tuple[int, int], ...] = ((128, 128),)
    dense_below_views: int = 32
    dense_below_prefix_views: int = 48
    score_chunk_tokens: int = 32768

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be positive, got {self.block_size}.")
        if self.topk < 1 or self.dense_below_views < 0 or self.dense_below_prefix_views < 0:
            raise ValueError("Invalid sparse routing policy thresholds.")
        if self.score_chunk_tokens < 1:
            raise ValueError(f"score_chunk_tokens must be positive, got {self.score_chunk_tokens}.")
        thresholds = [views for views, _ in self.topk_above_views]
        if thresholds != sorted(set(thresholds)) or any(
            views < 1 or topk < 1 for views, topk in self.topk_above_views
        ):
            raise ValueError(
                "topk_above_views must have strictly increasing positive view thresholds "
                "and positive top-K values."
            )

    def for_sequence_views(self, sequence_views: int) -> SparseRoutingPolicy:
        """Resolve the effective top-K budget for a sequence of ``sequence_views`` views."""
        if not self.topk_above_views:
            return self
        effective_topk = self.topk
        for views_threshold, threshold_topk in self.topk_above_views:
            if sequence_views > views_threshold:
                effective_topk = threshold_topk
        return replace(self, topk=effective_topk, topk_above_views=())

    def is_sparse(self, cache_tokens: int, new_tokens: int, tokens_per_view: int) -> bool:
        """Whether a global AAT read should use sparse routing from host metadata."""
        context_tokens = cache_tokens + new_tokens
        min_sparse_tokens = max(
            self.topk * self.block_size,
            self.dense_below_views * tokens_per_view,
        )
        if context_tokens < min_sparse_tokens:
            return False
        return cache_tokens == 0 or cache_tokens >= self.dense_below_prefix_views * tokens_per_view


@dataclass(frozen=True)
class TrackHeadConfig:
    """Architecture configuration for the optional 4D point-tracking head.

    The 4D track head shares the backbone's single ``VCTKVExporter`` and VCT KV
    bank, adding only query-side conditioning and a 4-layer CA-only VCT + FP32
    linear pixel-shuffle head. Defaults configure a 10-channel Memor track head
    (``patch_mean`` frame token, ``src_tgt_cam`` camera-frame conditioning via
    ``concat_mlp``).
    """

    head_channels: int = 10
    frame_token: TrackFrameToken = "patch_mean"
    conditioning_frames: TrackConditioningFrames = "src_tgt_cam"
    conditioning_combine: TrackConditioningCombine = "concat_mlp"
    uv_target: TrackUVTarget = "offset"
    uv_mean: tuple[float, float] = (0.0, 0.0)
    uv_std: tuple[float, float] = (1.0, 1.0)
    displacement_eps: float = 1e-4
    depth: int | None = None

    def __post_init__(self) -> None:
        if self.head_channels not in (4, 10):
            raise ValueError(
                f"TrackHeadConfig.head_channels must be 4 or 10, got {self.head_channels}."
            )
        if self.frame_token not in ("cls", "patch_mean", "memory_mean", "memory_cls"):
            raise ValueError(f"Unsupported track frame_token: {self.frame_token!r}.")
        if self.conditioning_frames not in ("src_tgt", "tgt", "src_tgt_cam"):
            raise ValueError(
                f"Unsupported track conditioning_frames: {self.conditioning_frames!r}."
            )
        if self.conditioning_combine not in ("linear_sum", "concat_mlp"):
            raise ValueError(
                f"Unsupported track conditioning_combine: {self.conditioning_combine!r}."
            )
        if self.uv_target not in ("offset", "absolute"):
            raise ValueError(f"Unsupported track uv_target: {self.uv_target!r}.")
        if not math.isfinite(self.displacement_eps) or self.displacement_eps <= 0:
            raise ValueError(f"displacement_eps must be positive, got {self.displacement_eps}.")
        if self.depth is not None and int(self.depth) <= 0:
            raise ValueError(f"TrackHeadConfig.depth must be positive, got {self.depth}.")
        object.__setattr__(self, "uv_mean", tuple(float(v) for v in self.uv_mean))
        object.__setattr__(self, "uv_std", tuple(float(v) for v in self.uv_std))
        if len(self.uv_mean) != 2 or len(self.uv_std) != 2:
            raise ValueError("uv_mean and uv_std must each contain 2 values (u, v).")
        if self.depth is not None:
            object.__setattr__(self, "depth", int(self.depth))

    @property
    def conditioning_roles(self) -> tuple[str, ...]:
        """Ordered role names consumed by query conditioning."""
        mapping: dict[TrackConditioningFrames, tuple[str, ...]] = {
            "src_tgt": ("source", "target"),
            "tgt": ("target",),
            "src_tgt_cam": ("source", "target", "cam"),
        }
        return mapping[self.conditioning_frames]

    @property
    def has_auxiliary_outputs(self) -> bool:
        """Whether the head predicts confidence, 2D UV, and 3D displacement (10-ch v2)."""
        return self.head_channels == 10

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        data = asdict(self)
        data["uv_mean"] = list(self.uv_mean)
        data["uv_std"] = list(self.uv_std)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrackHeadConfig:
        """Build a :class:`TrackHeadConfig` from a JSON-compatible mapping."""
        return cls(**dict(data))


@dataclass(frozen=True)
class GroundingConfig:
    """Architecture configuration for the optional 3D referring language grounding head.

    Matches the ``memor-grounding`` decoder (dual-stream 4-layer CA-only VCT over
    dedicated per-layer scene-memory KV exporters + fine-tuned Jina-CLIP-v1 ALiBi
    BERT text encoder).
    """

    dim: int = 4096
    depth: int = 4
    num_heads: int = 32
    mlp_ratio: float = 3.0
    mlp_hidden_dim: int | None = None
    qkv_bias: bool = False
    layer_scale_init: float = 1e-5
    norm_eps: float = 1e-5
    qk_norm: bool = True
    qk_norm_eps: float = 1e-6
    camera_encoding: CameraEncodingType = "rotation_translation"
    text_dim: int = 768
    text_vocab_size: int = 30528
    text_type_vocab_size: int = 2
    text_num_layers: int = 12
    text_num_heads: int = 12
    text_intermediate_size: int = 3072
    text_layer_norm_eps: float = 1e-12
    text_max_length: int = 512

    def __post_init__(self) -> None:
        if self.dim <= 0 or self.num_heads <= 0 or self.dim % self.num_heads != 0:
            raise ValueError(
                f"grounding.dim ({self.dim}) must be positive and divisible by "
                f"grounding.num_heads ({self.num_heads})."
            )
        if self.depth <= 0:
            raise ValueError(f"grounding.depth must be positive, got {self.depth}.")
        if self.norm_eps <= 0 or self.qk_norm_eps <= 0 or self.text_layer_norm_eps <= 0:
            raise ValueError("Grounding LayerNorm/RMSNorm eps values must be positive.")
        if self.camera_encoding not in ("none", "rotation", "rotation_translation"):
            raise ValueError(
                "grounding.camera_encoding must be 'none', 'rotation', or 'rotation_translation', "
                f"got {self.camera_encoding!r}."
            )
        if (
            self.text_dim <= 0
            or self.text_num_heads <= 0
            or self.text_dim % self.text_num_heads != 0
        ):
            raise ValueError(
                f"grounding.text_dim ({self.text_dim}) must be positive and divisible by "
                f"grounding.text_num_heads ({self.text_num_heads})."
            )
        if (
            self.text_vocab_size <= 0
            or self.text_type_vocab_size < 0
            or self.text_num_layers <= 0
            or self.text_intermediate_size <= 0
            or self.text_max_length < 2
        ):
            raise ValueError("Invalid grounding text-encoder dimensions.")

        resolved_mlp_hidden = (
            compute_swiglu_hidden_dim(self.dim, self.mlp_ratio)
            if self.mlp_hidden_dim is None
            else int(self.mlp_hidden_dim)
        )
        if resolved_mlp_hidden <= 0:
            raise ValueError(
                f"grounding.mlp_hidden_dim must be positive, got {resolved_mlp_hidden}."
            )
        object.__setattr__(self, "mlp_hidden_dim", resolved_mlp_hidden)

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    @property
    def resolved_mlp_hidden_dim(self) -> int:
        assert self.mlp_hidden_dim is not None
        return self.mlp_hidden_dim

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundingConfig:
        ignored = {"architectures", "model_type"}
        return cls(**{k: v for k, v in data.items() if k not in ignored})


@dataclass(frozen=True)
class NavigationConfig:
    """Architecture and sampling configuration for the standalone Memor navigation head."""

    embed_dim: int = 4096
    num_heads: int = 32
    vct_depth: int = 4
    mlp_ratio: float = 3.0
    mlp_hidden_dim: int | None = None
    qkv_bias: bool = False
    layer_scale_init: float = 1e-5
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-6
    horizon: int = 16
    pose_dim: int = 7
    readout_hidden_dim: int = 512
    goal_intermediate_dims: tuple[int, ...] = (128, 256, 512)
    rms_floor: float = 1e-4
    default_history_views: int = 8
    min_history_views: int = 2
    max_history_views: int = 32
    history_dt_s: float = 0.5
    future_dt_s: float = 0.5
    velocity_span_indicator: bool = True
    velocity_absent_token: bool = True
    default_steps: int = 10
    default_min_sigma: float = 0.1
    default_num_samples: int = 8
    scale_target_mode: ScaleTargetMode = "none"
    scale_mean: float = 0.0
    scale_std: float = 1.0

    def __post_init__(self) -> None:
        if self.embed_dim <= 0 or self.num_heads <= 0 or self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be positive and divisible by "
                f"num_heads ({self.num_heads})."
            )
        if self.vct_depth <= 0:
            raise ValueError(f"vct_depth must be positive, got {self.vct_depth}.")
        if (
            isinstance(self.mlp_ratio, bool)
            or not math.isfinite(self.mlp_ratio)
            or self.mlp_ratio <= 0
        ):
            raise ValueError(f"mlp_ratio must be positive and finite, got {self.mlp_ratio!r}.")
        if not isinstance(self.qkv_bias, bool):
            raise ValueError(f"qkv_bias must be a bool, got {self.qkv_bias!r}.")
        if (
            isinstance(self.layer_scale_init, bool)
            or not math.isfinite(self.layer_scale_init)
            or self.layer_scale_init < 0
        ):
            raise ValueError(
                f"layer_scale_init must be finite and nonnegative, got {self.layer_scale_init!r}."
            )
        if (
            not math.isfinite(self.norm_eps)
            or self.norm_eps <= 0
            or not math.isfinite(self.qk_norm_eps)
            or self.qk_norm_eps <= 0
        ):
            raise ValueError("norm_eps and qk_norm_eps must be positive and finite.")
        if self.horizon <= 0:
            raise ValueError(f"horizon must be positive, got {self.horizon}.")
        if self.pose_dim != 7:
            raise ValueError(f"pose_dim must be 7 ([xyz, q_xyzw]), got {self.pose_dim}.")
        if self.readout_hidden_dim <= 0:
            raise ValueError(f"readout_hidden_dim must be positive, got {self.readout_hidden_dim}.")
        if (
            isinstance(self.rms_floor, bool)
            or not math.isfinite(self.rms_floor)
            or self.rms_floor <= 0
        ):
            raise ValueError(f"rms_floor must be positive and finite, got {self.rms_floor!r}.")
        if self.min_history_views < 2:
            raise ValueError(f"min_history_views must be >= 2, got {self.min_history_views}.")
        if self.max_history_views < self.min_history_views:
            raise ValueError(
                f"max_history_views ({self.max_history_views}) must be >= "
                f"min_history_views ({self.min_history_views})."
            )
        if not (self.min_history_views <= self.default_history_views <= self.max_history_views):
            raise ValueError(
                f"default_history_views ({self.default_history_views}) must lie in "
                f"[{self.min_history_views}, {self.max_history_views}]."
            )
        if (
            not math.isfinite(self.history_dt_s)
            or self.history_dt_s <= 0
            or not math.isfinite(self.future_dt_s)
            or self.future_dt_s <= 0
        ):
            raise ValueError("history_dt_s and future_dt_s must be positive and finite.")
        if not isinstance(self.velocity_span_indicator, bool) or not isinstance(
            self.velocity_absent_token, bool
        ):
            raise ValueError("velocity_span_indicator and velocity_absent_token must be bools.")
        if self.default_steps <= 0:
            raise ValueError(f"default_steps must be positive, got {self.default_steps}.")
        if (
            isinstance(self.default_min_sigma, bool)
            or not math.isfinite(self.default_min_sigma)
            or not (0.0 < float(self.default_min_sigma) <= 1.0)
        ):
            raise ValueError(
                f"default_min_sigma must lie in (0, 1], got {self.default_min_sigma!r}."
            )
        if self.default_num_samples <= 0:
            raise ValueError(
                f"default_num_samples must be positive, got {self.default_num_samples}."
            )
        if self.scale_target_mode not in ("none", "standardized", "learned_prior"):
            raise ValueError(
                "scale_target_mode must be 'none', 'standardized', or 'learned_prior', "
                f"got {self.scale_target_mode!r}."
            )
        if isinstance(self.scale_mean, bool) or not math.isfinite(self.scale_mean):
            raise ValueError(f"scale_mean must be finite, got {self.scale_mean!r}.")
        if (
            isinstance(self.scale_std, bool)
            or not math.isfinite(self.scale_std)
            or self.scale_std <= 0
        ):
            raise ValueError(f"scale_std must be positive and finite, got {self.scale_std!r}.")

        resolved_mlp_hidden = (
            compute_swiglu_hidden_dim(self.embed_dim, self.mlp_ratio)
            if self.mlp_hidden_dim is None
            else int(self.mlp_hidden_dim)
        )
        if resolved_mlp_hidden <= 0:
            raise ValueError(f"mlp_hidden_dim must be positive, got {resolved_mlp_hidden}.")
        object.__setattr__(self, "mlp_hidden_dim", resolved_mlp_hidden)

        goal_dims = tuple(int(dim) for dim in self.goal_intermediate_dims)
        if not goal_dims or any(dim <= 0 for dim in goal_dims):
            raise ValueError(
                "goal_intermediate_dims must be a nonempty sequence of positive integers, "
                f"got {self.goal_intermediate_dims!r}."
            )
        object.__setattr__(self, "goal_intermediate_dims", goal_dims)

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def resolved_mlp_hidden_dim(self) -> int:
        assert self.mlp_hidden_dim is not None
        return self.mlp_hidden_dim

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        data = asdict(self)
        data["goal_intermediate_dims"] = list(self.goal_intermediate_dims)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NavigationConfig:
        """Build a ``NavigationConfig`` from a config dictionary (ignoring Hub metadata keys)."""
        ignored = {"architectures", "model_type"}
        kwargs = {key: value for key, value in data.items() if key not in ignored}
        if "goal_intermediate_dims" in kwargs:
            kwargs["goal_intermediate_dims"] = tuple(
                int(dim) for dim in kwargs["goal_intermediate_dims"]
            )
        return cls(**kwargs)


@dataclass(frozen=True)
class MemorConfig:
    """Architecture configuration for Memor (default: DINOv3 ViT-7B/16)."""

    embed_dim: int = 4096
    num_heads: int = 32
    patch_size: int = 16
    mlp_ratio: float = 3.0
    mlp_hidden_dim: int | None = None
    encoder_depth: int = 20
    consolidator_depth: int = 16
    vct_depth: int = 4
    num_storage_tokens: int = 4
    qkv_bias: bool = False
    layer_scale_init: float = 1e-5
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-6
    rope_base: float = 100.0
    pose_query_downsample: int = 4
    pose_head_hidden_dim: int = 512
    pose_head_num_mlp_layers: int = 2
    scale_head_hidden_dim: int = 512
    scale_head_num_mlp_layers: int = 2
    pointmap_head_type: PointmapHeadType = "linear"
    sparse_block_size: int = 64
    sparse_topk: int = 64
    sparse_topk_above_views: dict[int, int] = field(default_factory=lambda: {128: 128})
    sparse_dense_below_views: int = 32
    sparse_dense_below_prefix_views: int = 48
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    track_head: TrackHeadConfig | None = None
    grounding: GroundingConfig | None = None
    navigation: NavigationConfig | None = None

    def __post_init__(self) -> None:
        if self.embed_dim <= 0 or self.num_heads <= 0 or self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be positive and divisible by "
                f"num_heads ({self.num_heads})."
            )
        head_dim = self.embed_dim // self.num_heads
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE.")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}.")
        if self.encoder_depth <= 0:
            raise ValueError(f"encoder_depth must be positive, got {self.encoder_depth}.")
        if self.consolidator_depth <= 0 or self.consolidator_depth % 2 != 0:
            raise ValueError(
                f"consolidator_depth must be a positive even integer, got "
                f"{self.consolidator_depth}."
            )
        if self.vct_depth <= 0:
            raise ValueError(f"vct_depth must be positive, got {self.vct_depth}.")
        if self.num_storage_tokens < 0:
            raise ValueError(
                f"num_storage_tokens must be nonnegative, got {self.num_storage_tokens}."
            )
        if not math.isfinite(self.rope_base) or self.rope_base <= 0:
            raise ValueError(f"rope_base must be positive and finite, got {self.rope_base}.")
        if self.norm_eps <= 0 or self.qk_norm_eps <= 0:
            raise ValueError("norm_eps and qk_norm_eps must be positive.")
        if self.pose_query_downsample <= 0:
            raise ValueError(
                f"pose_query_downsample must be positive, got {self.pose_query_downsample}."
            )
        if self.pointmap_head_type not in ("linear", "mogev2_conv"):
            raise ValueError(
                "pointmap_head_type must be 'linear' or 'mogev2_conv', "
                f"got {self.pointmap_head_type!r}."
            )

        resolved_mlp_hidden = (
            compute_swiglu_hidden_dim(self.embed_dim, self.mlp_ratio)
            if self.mlp_hidden_dim is None
            else int(self.mlp_hidden_dim)
        )
        if resolved_mlp_hidden <= 0:
            raise ValueError(f"mlp_hidden_dim must be positive, got {resolved_mlp_hidden}.")
        object.__setattr__(self, "mlp_hidden_dim", resolved_mlp_hidden)
        object.__setattr__(
            self,
            "sparse_topk_above_views",
            _normalize_topk_above_views(self.sparse_topk_above_views),
        )
        object.__setattr__(self, "image_mean", tuple(float(v) for v in self.image_mean))
        object.__setattr__(self, "image_std", tuple(float(v) for v in self.image_std))
        if len(self.image_mean) != 3 or len(self.image_std) != 3:
            raise ValueError("image_mean and image_std must each contain 3 RGB values.")
        if isinstance(self.track_head, Mapping):
            object.__setattr__(self, "track_head", TrackHeadConfig.from_dict(self.track_head))
        elif self.track_head is not None and not isinstance(self.track_head, TrackHeadConfig):
            raise TypeError(
                "track_head must be TrackHeadConfig, mapping, or None, "
                f"got {type(self.track_head)}."
            )
        if self.grounding is not None:
            if isinstance(self.grounding, Mapping):
                object.__setattr__(self, "grounding", GroundingConfig.from_dict(self.grounding))
            elif not isinstance(self.grounding, GroundingConfig):
                raise ValueError(
                    "grounding must be a GroundingConfig, mapping, or None, "
                    f"got {type(self.grounding)!r}."
                )
            assert isinstance(self.grounding, GroundingConfig)
            if self.grounding.dim != self.embed_dim:
                raise ValueError(
                    f"grounding.dim ({self.grounding.dim}) must match "
                    f"MemorConfig.embed_dim ({self.embed_dim})."
                )
        if self.navigation is not None:
            if isinstance(self.navigation, Mapping):
                object.__setattr__(self, "navigation", NavigationConfig.from_dict(self.navigation))
            elif not isinstance(self.navigation, NavigationConfig):
                raise ValueError(
                    "navigation must be a NavigationConfig, mapping, or None, "
                    f"got {type(self.navigation)!r}."
                )
            assert isinstance(self.navigation, NavigationConfig)
            if self.navigation.embed_dim != self.embed_dim:
                raise ValueError(
                    f"navigation.embed_dim ({self.navigation.embed_dim}) must match "
                    f"MemorConfig.embed_dim ({self.embed_dim})."
                )

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def num_aat_kv_sites(self) -> int:
        return self.consolidator_depth // 2

    @property
    def resolved_mlp_hidden_dim(self) -> int:
        assert self.mlp_hidden_dim is not None
        return self.mlp_hidden_dim

    def sparse_policy(self) -> SparseRoutingPolicy:
        """Build the consolidator's default sparse routing policy."""
        return SparseRoutingPolicy(
            block_size=self.sparse_block_size,
            topk=self.sparse_topk,
            topk_above_views=tuple(sorted(self.sparse_topk_above_views.items())),
            dense_below_views=self.sparse_dense_below_views,
            dense_below_prefix_views=self.sparse_dense_below_prefix_views,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        data = asdict(self)
        data["sparse_topk_above_views"] = {
            str(views): int(topk) for views, topk in sorted(self.sparse_topk_above_views.items())
        }
        data["image_mean"] = list(self.image_mean)
        data["image_std"] = list(self.image_std)
        for field_name, cfg_obj in (
            ("track_head", self.track_head),
            ("grounding", self.grounding),
            ("navigation", self.navigation),
        ):
            if cfg_obj is None:
                data.pop(field_name, None)
            else:
                data[field_name] = cfg_obj.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemorConfig:
        """Build a ``MemorConfig`` from a config dictionary (ignoring Hub metadata keys)."""
        ignored = {"architectures", "model_type", "available_pointmap_heads"}
        kwargs = {key: value for key, value in data.items() if key not in ignored}
        if "sparse_topk_above_views" in kwargs:
            kwargs["sparse_topk_above_views"] = _normalize_topk_above_views(
                kwargs["sparse_topk_above_views"]
            )
        if isinstance(kwargs.get("track_head"), Mapping):
            kwargs["track_head"] = TrackHeadConfig.from_dict(kwargs["track_head"])
        if isinstance(kwargs.get("grounding"), Mapping):
            kwargs["grounding"] = GroundingConfig.from_dict(kwargs["grounding"])
        if isinstance(kwargs.get("navigation"), Mapping):
            kwargs["navigation"] = NavigationConfig.from_dict(kwargs["navigation"])
        return cls(**kwargs)


@dataclass(frozen=True)
class AcceleratedConfig:
    """Tuning parameters for the ``accelerated*`` single-GPU inference backends."""

    vct_budget: float = 0.02
    vct_min_sampled_keys: int = 2_048
    vct_dense_token_threshold: int = 53_248
    pose_dense_token_threshold: int = 2_000_000
    encode_batch_views: int = 32
    projection_chunk_views: int = 64
    query_chunk_tokens: int = 32_768
    decode_chunk_views: int = 128
    host_residual_above_tokens: int | None = 700_000
    warm_start_kmeans: bool = True
    seed: int = 31

    def __post_init__(self) -> None:
        if (
            isinstance(self.vct_budget, bool)
            or not math.isfinite(self.vct_budget)
            or not (0.0 < float(self.vct_budget) <= 1.0)
        ):
            raise ValueError(f"vct_budget must be in (0, 1], got {self.vct_budget!r}.")
        if self.vct_min_sampled_keys < 2:
            raise ValueError(f"vct_min_sampled_keys must be >= 2, got {self.vct_min_sampled_keys}.")
        if self.vct_dense_token_threshold < 0 or self.pose_dense_token_threshold < 0:
            raise ValueError("Dense token thresholds must be nonnegative.")
        if (
            min(
                self.encode_batch_views,
                self.projection_chunk_views,
                self.query_chunk_tokens,
                self.decode_chunk_views,
            )
            < 1
        ):
            raise ValueError("Batch and chunk sizes must be positive.")
        if self.host_residual_above_tokens is not None and self.host_residual_above_tokens < 0:
            raise ValueError("host_residual_above_tokens must be nonnegative.")

    @classmethod
    def from_preset(
        cls,
        preset: Literal["accelerated", "accelerated_w8a16_kv8"],
        **overrides: Any,
    ) -> AcceleratedConfig:
        """Build an :class:`AcceleratedConfig` from one of the two accelerated presets."""
        if preset not in ACCELERATED_BACKENDS:
            raise ValueError(f"preset must be one of {ACCELERATED_BACKENDS}, got {preset!r}.")
        valid_names = {f.name for f in fields(cls)}
        unknown = set(overrides) - valid_names
        if unknown:
            raise ValueError(f"Unknown AcceleratedConfig options: {sorted(unknown)}.")

        if preset == "accelerated":
            defaults: dict[str, Any] = {}
        else:
            defaults = {
                "encode_batch_views": 32,
                "projection_chunk_views": 64,
                "query_chunk_tokens": 32_768,
                "host_residual_above_tokens": 350_000,
                "vct_dense_token_threshold": 32_768,
                "decode_chunk_views": 128,
            }
        defaults.update(
            {
                k: v
                for k, v in overrides.items()
                if v is not None or k == "host_residual_above_tokens"
            }
        )
        return cls(**defaults)


@dataclass(frozen=True)
class InferenceConfig:
    """Execution settings for building, extending, and decoding a ``SceneMemory``."""

    backend: BackendMode = "auto"
    routing: RoutingMode = "auto"
    compute_dtype: torch.dtype | None = None
    embedding_dtype: torch.dtype = torch.bfloat16
    encode_chunk_views: int = 32
    projection_chunk_views: int = 16
    query_chunk_tokens: int = 8192
    decode_chunk_views: int = 32
    aat_cache_bytes: int | None = None
    aat_cache_free_fraction: float = 0.30
    vct_cache_bytes: int | None = None
    cache_reserve_bytes: int | None = None
    cache_policy: CachePolicy = "reader_ewma"
    half_life_steps: float = 8.0
    host_residual_above_tokens: int | None = None
    offload_query_features_to_cpu: bool = True
    quantize: QuantizeMode = "auto"
    accelerated: AcceleratedConfig | None = None

    def __post_init__(self) -> None:
        valid_backends = ("auto", "exact_optimized", "exact_eager", *ACCELERATED_BACKENDS)
        if self.backend not in valid_backends:
            raise ValueError(f"backend must be one of {valid_backends}, got {self.backend!r}.")
        if self.routing not in ("auto", "sparse", "dense"):
            raise ValueError(f"routing must be 'auto', 'sparse', or 'dense', got {self.routing!r}.")
        valid_quantize = ("auto", "off", "w8a16", "kv_int8", "w8a16_kv8")
        if not isinstance(self.quantize, str) or self.quantize not in valid_quantize:
            raise ValueError(f"quantize must be one of {valid_quantize}, got {self.quantize!r}.")
        if self.quantize in ("kv_int8", "w8a16_kv8") and self.backend in (
            "exact_eager",
            "exact_optimized",
        ):
            raise ValueError(
                "KV-INT8 quantization requires one of the accelerated backends "
                "('accelerated', 'accelerated_w8a16_kv8')."
            )
        if self.accelerated is not None and not isinstance(self.accelerated, AcceleratedConfig):
            raise ValueError(
                f"accelerated must be an AcceleratedConfig or None, got {type(self.accelerated)!r}."
            )
        if self.compute_dtype is not None and self.compute_dtype not in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError(f"Unsupported compute_dtype: {self.compute_dtype}.")
        if self.embedding_dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"Unsupported embedding_dtype: {self.embedding_dtype}.")
        if (
            min(
                self.encode_chunk_views,
                self.projection_chunk_views,
                self.query_chunk_tokens,
                self.decode_chunk_views,
            )
            < 1
        ):
            raise ValueError("Chunk sizes must be positive.")
        if self.aat_cache_bytes is not None and (
            isinstance(self.aat_cache_bytes, bool)
            or not isinstance(self.aat_cache_bytes, int)
            or self.aat_cache_bytes < 0
        ):
            raise ValueError(
                f"aat_cache_bytes must be None or a nonnegative int, got {self.aat_cache_bytes!r}."
            )
        if (
            isinstance(self.aat_cache_free_fraction, bool)
            or not isinstance(self.aat_cache_free_fraction, (int, float))
            or not math.isfinite(self.aat_cache_free_fraction)
            or not (0.0 < float(self.aat_cache_free_fraction) <= 1.0)
        ):
            raise ValueError(
                "aat_cache_free_fraction must be a finite float in (0, 1], "
                f"got {self.aat_cache_free_fraction!r}."
            )
        if self.vct_cache_bytes is not None and (
            isinstance(self.vct_cache_bytes, bool)
            or not isinstance(self.vct_cache_bytes, int)
            or self.vct_cache_bytes < 0
        ):
            raise ValueError(
                f"vct_cache_bytes must be None or a nonnegative int, got {self.vct_cache_bytes!r}."
            )
        if self.cache_reserve_bytes is not None and self.cache_reserve_bytes < 0:
            raise ValueError("cache_reserve_bytes must be nonnegative.")
        if self.cache_policy not in ("lru", "ewma", "reader_ewma"):
            raise ValueError(f"Unsupported cache_policy: {self.cache_policy!r}.")
        if self.half_life_steps <= 0:
            raise ValueError(f"half_life_steps must be positive, got {self.half_life_steps}.")
        if self.host_residual_above_tokens is not None and self.host_residual_above_tokens < 0:
            raise ValueError("host_residual_above_tokens must be nonnegative.")

    def resolve_backend(self, device: torch.device) -> ResolvedBackend:
        """Select ``'accelerated'`` on accelerators and ``'exact_eager'`` on CPU."""
        if self.backend == "auto":
            return "accelerated" if is_accelerator_device(device) else "exact_eager"
        return self.backend

    def resolve_compute_dtype(self, device: torch.device) -> torch.dtype:
        """Select the device's default low-precision dtype on accelerators and FP32 on CPU."""
        if self.compute_dtype is not None:
            return self.compute_dtype
        return device_compute_dtype(device)

    def resolve_accelerated_config(self, backend: ResolvedBackend) -> AcceleratedConfig:
        """Resolve the :class:`AcceleratedConfig` for ``backend``."""
        if self.accelerated is not None:
            return self.accelerated
        preset = backend if backend in ACCELERATED_BACKENDS else "accelerated"
        cfg = AcceleratedConfig.from_preset(preset)
        if self.host_residual_above_tokens is not None:
            cfg = replace(cfg, host_residual_above_tokens=self.host_residual_above_tokens)
        return cfg

    def resolve_quantization(self, backend: ResolvedBackend) -> tuple[bool, bool]:
        """Resolve ``(use_w8a16_weights, use_kv_int8)`` for ``backend``."""
        if self.quantize in ("kv_int8", "w8a16_kv8") and backend not in ACCELERATED_BACKENDS:
            raise ValueError(
                "KV-INT8 quantization requires one of the accelerated backends "
                "('accelerated', 'accelerated_w8a16_kv8')."
            )
        from memor.engine.quantization import resolve_quantization_mode

        return resolve_quantization_mode(self.quantize, backend=backend)


_LOAD_CONFIG_KEYS = frozenset(
    {
        "device",
        "backend",
        "quantize",
        "compute_dtype",
        "fold_weights",
        "store_weights_in_compute_dtype",
    }
)


def resolve_load_options(
    *,
    non_fp32: set[torch.dtype],
    config: InferenceConfig | Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    backend: BackendMode | None = None,
    quantize: QuantizeMode | bool | None = None,
    compute_dtype: torch.dtype | None = None,
    fold_weights: bool | None = None,
    store_weights_in_compute_dtype: bool | None = None,
    label: str = "Checkpoint",
) -> tuple[torch.device, bool, torch.dtype | None, bool]:
    """Resolve ``(target_device, should_fold, reduced_dtype, should_quantize)`` for model loading.

    Accepts either an :class:`InferenceConfig` or a plain ``dict`` containing any subset of
    ``device``, ``backend``, ``quantize``, ``compute_dtype``, ``fold_weights``, and
    ``store_weights_in_compute_dtype``. Explicit keyword arguments override ``config``.
    """
    cfg_device: str | torch.device | None = None
    cfg_backend: BackendMode | None = None
    cfg_quantize: QuantizeMode | bool | None = None
    cfg_dtype: torch.dtype | None = None
    cfg_fold: bool | None = None
    cfg_store_reduced: bool | None = None

    if isinstance(config, InferenceConfig):
        cfg_backend = config.backend
        cfg_quantize = config.quantize
        cfg_dtype = config.compute_dtype
    elif isinstance(config, Mapping):
        unknown = set(config.keys()) - _LOAD_CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"Unknown load config key(s): {sorted(unknown)}. "
                f"Supported keys: {sorted(_LOAD_CONFIG_KEYS)}."
            )
        cfg_device = config.get("device")
        cfg_backend = config.get("backend")
        cfg_quantize = config.get("quantize")
        cfg_dtype = config.get("compute_dtype")
        cfg_fold = config.get("fold_weights")
        cfg_store_reduced = config.get("store_weights_in_compute_dtype")
    elif config is not None:
        raise TypeError(
            f"config must be an InferenceConfig, a Mapping, or None, got {type(config).__name__}."
        )

    eff_device_arg = device if device is not None else cfg_device
    target_device = (
        torch.device(eff_device_arg) if eff_device_arg is not None else torch.device("cpu")
    )
    eff_backend_arg = backend if backend is not None else cfg_backend
    eff_quantize_arg = quantize if quantize is not None else cfg_quantize
    eff_dtype_arg = compute_dtype if compute_dtype is not None else cfg_dtype
    eff_fold_arg = fold_weights if fold_weights is not None else cfg_fold
    eff_store_arg = (
        store_weights_in_compute_dtype
        if store_weights_in_compute_dtype is not None
        else cfg_store_reduced
    )

    effective_dtype = (
        eff_dtype_arg if eff_dtype_arg is not None else device_compute_dtype(target_device)
    )
    if non_fp32 and eff_dtype_arg is not None and non_fp32 != {eff_dtype_arg}:
        stored = sorted(str(d) for d in non_fp32)
        raise ValueError(
            f"{label} checkpoint stores reduced-precision weights in {stored}, "
            f"which does not match compute_dtype={eff_dtype_arg}."
        )

    resolved_backend: ResolvedBackend | None = None
    if eff_backend_arg is not None:
        resolved_backend = InferenceConfig(backend=eff_backend_arg).resolve_backend(target_device)

    if isinstance(eff_quantize_arg, bool):
        should_quantize = eff_quantize_arg
    elif eff_quantize_arg is None or eff_quantize_arg == "auto":
        should_quantize = resolved_backend == "accelerated_w8a16_kv8"
    elif eff_quantize_arg in ("w8a16", "w8a16_kv8"):
        should_quantize = True
    elif eff_quantize_arg in ("off", "kv_int8"):
        should_quantize = False
    else:
        raise ValueError(
            f"quantize must be bool, 'auto', 'off', 'w8a16', 'kv_int8', or 'w8a16_kv8', "
            f"got {eff_quantize_arg!r}."
        )

    if eff_fold_arg is True:
        if non_fp32:
            raise ValueError(
                "fold_weights=True requires FP32 checkpoint weights (folding into pre-rounded "
                "BF16/FP16 weights would double-round)."
            )
        should_fold = True
    elif eff_fold_arg is False:
        should_fold = False
    else:
        should_fold = bool(
            (should_quantize or (resolved_backend in ACCELERATED_BACKENDS)) and not non_fp32
        )

    if should_quantize:
        reduced_dtype: torch.dtype | None = None
    elif eff_store_arg is True:
        reduced_dtype = (
            effective_dtype if effective_dtype in (torch.bfloat16, torch.float16) else None
        )
    else:
        reduced_dtype = None

    return target_device, should_fold, reduced_dtype, should_quantize
