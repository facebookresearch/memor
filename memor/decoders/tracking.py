# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decoupled 4D point-tracking decoder (:class:`TrackingDecoder`) and :class:`TrackPrediction`."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn
from safetensors import SafetensorError, safe_open
from torch import Tensor

from memor.config import (
    BackendMode,
    InferenceConfig,
    MemorConfig,
    QuantizeMode,
    TrackConditioningCombine,
    TrackConditioningFrames,
    TrackFrameToken,
    TrackHeadConfig,
    resolve_load_options,
)
from memor.decoders.base import METRIC_SCALE_CACHE_KEY, _load_config_json
from memor.decoders.geometry import _VCTBankState
from memor.engine.quantization import has_w8a16_weights, quantize_model_weights
from memor.models.blocks import KVReadFn
from memor.models.decoders import (
    DEFAULT_TRACK_HEAD_CONFIG_FILENAME,
    DEFAULT_TRACK_HEAD_FILENAME,
    TrackDecoder,
    VCTKVExporter,
    invert_radial_log_displacement,
)
from memor.models.folding import (
    cast_inference_weights,
    fold_track_decoder,
    fold_vct_exporter_norm,
)
from memor.models.memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_CONFIG_FILENAME,
    DEFAULT_HUB_REPO_ID,
    resolve_pretrained_checkpoint,
)

if TYPE_CHECKING:
    from memor.memory import SceneMemory

TrackCameraFrame = int | Literal["source", "target"]

DEFAULT_TRACKING_SUBFOLDER = "tracking"
_TRACK_KEY_PREFIX = "track_decoder."
_VCT_KEY_PREFIX = "vct_kv_exporter."
_MAX_TRACK_DECODE_TOKENS_PER_CHUNK = 16_384
_TRACK_HEAD_CONFIG_KEYS = frozenset(
    {
        "conditioning_combine",
        "conditioning_frames",
        "displacement_eps",
        "frame_token",
        "head_channels",
        "uv_mean",
        "uv_std",
        "uv_target",
    }
)


def _is_flat_track_head_config(raw: Mapping[str, Any]) -> bool:
    return bool(_TRACK_HEAD_CONFIG_KEYS.intersection(raw.keys()))


def _resolve_track_head_files(
    path: str | Path,
) -> tuple[Path, TrackHeadConfig | None, MemorConfig | None]:
    """Resolve a standalone or combined track-head checkpoint file plus optional JSON configs."""
    candidate = Path(path).expanduser().resolve()
    if candidate.is_dir():
        for name in (DEFAULT_CHECKPOINT_FILENAME, DEFAULT_TRACK_HEAD_FILENAME):
            weights_file = candidate / name
            if weights_file.is_file():
                candidate = weights_file
                break
        else:
            raise FileNotFoundError(
                f"Expected {DEFAULT_CHECKPOINT_FILENAME} or {DEFAULT_TRACK_HEAD_FILENAME} "
                f"in {candidate}."
            )
    elif not candidate.is_file():
        raise FileNotFoundError(f"Track-head checkpoint path does not exist: {candidate}.")

    track_cfg: TrackHeadConfig | None = None
    model_cfg: MemorConfig | None = None
    track_json = candidate.parent / DEFAULT_TRACK_HEAD_CONFIG_FILENAME
    model_json = candidate.parent / DEFAULT_CONFIG_FILENAME
    if track_json.is_file():
        raw = _load_config_json(track_json)
        if "track_head" in raw and isinstance(raw["track_head"], Mapping):
            track_cfg = TrackHeadConfig.from_dict(raw["track_head"])
        else:
            track_cfg = TrackHeadConfig.from_dict(raw)
    if model_json.is_file():
        raw_model = _load_config_json(model_json)
        if raw_model.get("model_type") == "memor" or "embed_dim" in raw_model:
            model_cfg = MemorConfig.from_dict(raw_model)
            if track_cfg is None and model_cfg.track_head is not None:
                track_cfg = model_cfg.track_head
        elif track_cfg is None and isinstance(raw_model.get("track_head"), Mapping):
            track_cfg = TrackHeadConfig.from_dict(raw_model["track_head"])
        elif track_cfg is None and _is_flat_track_head_config(raw_model):
            track_cfg = TrackHeadConfig.from_dict(raw_model)
    return candidate, track_cfg, model_cfg


def _infer_base_model_config_from_track_header(
    handle: Any,
    track_keys: list[str],
    *,
    prefix: str,
) -> MemorConfig:
    """Infer minimal compatible :class:`MemorConfig` fields from track-head header shapes."""
    stripped = {k.removeprefix(prefix) for k in track_keys}

    def shape_of(suffix: str) -> tuple[int, ...]:
        return tuple(int(d) for d in handle.get_slice(f"{prefix}{suffix}").get_shape())

    embed_dim = shape_of("blocks.0.norm2.weight")[0]
    head_dim = (
        shape_of("blocks.0.cross_attn.q_norm.weight")[0]
        if "blocks.0.cross_attn.q_norm.weight" in stripped
        else 128
    )
    num_heads = max(1, embed_dim // head_dim)
    mlp_hidden_dim = shape_of("blocks.0.mlp.w3.weight")[1]
    qkv_bias = "blocks.0.cross_attn.projq.bias" in stripped
    layer_indices = [
        int(m.group(1)) for k in stripped if (m := re.match(r"^blocks\.(\d+)\.norm2\.weight$", k))
    ]
    vct_depth = max(layer_indices) + 1 if layer_indices else 4
    return MemorConfig(
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        qkv_bias=qkv_bias,
        vct_depth=vct_depth,
    )


def _infer_track_head_config_from_header(
    handle: Any,
    track_keys: list[str],
    *,
    base_config: MemorConfig,
    prefix: str = _TRACK_KEY_PREFIX,
) -> TrackHeadConfig:
    """Infer :class:`TrackHeadConfig` purely from safetensors header shapes (zero tensor I/O)."""
    stripped = {k.removeprefix(prefix) for k in track_keys}

    def shape_of(suffix: str) -> tuple[int, ...]:
        return tuple(int(d) for d in handle.get_slice(f"{prefix}{suffix}").get_shape())

    layer_indices = [
        int(m.group(1)) for k in stripped if (m := re.match(r"^blocks\.(\d+)\.norm2\.weight$", k))
    ]
    depth = max(layer_indices) + 1 if layer_indices else base_config.vct_depth

    head_out_rows = shape_of("head.weight")[0]
    pixels_per_patch = base_config.patch_size**2
    if head_out_rows % pixels_per_patch != 0:
        raise ValueError(
            f"Track head output rows ({head_out_rows}) not divisible by patch_size^2 "
            f"({pixels_per_patch})."
        )
    head_channels = head_out_rows // pixels_per_patch

    conditioning_combine: TrackConditioningCombine
    conditioning_frames: TrackConditioningFrames
    if "conditioning_mlp.0.weight" in stripped:
        conditioning_combine = "concat_mlp"
        mlp_in_dim = shape_of("conditioning_mlp.0.weight")[1]
        if mlp_in_dim % base_config.embed_dim != 0:
            raise ValueError(
                f"Track conditioning_mlp input dim ({mlp_in_dim}) not divisible by "
                f"embed_dim ({base_config.embed_dim})."
            )
        num_roles = mlp_in_dim // base_config.embed_dim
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
        has_src = "source_time_projection.weight" in stripped
        has_cam = "cam_time_projection.weight" in stripped
        if has_src and has_cam:
            conditioning_frames = "src_tgt_cam"
        elif has_src:
            conditioning_frames = "src_tgt"
        else:
            conditioning_frames = "tgt"

    frame_token: TrackFrameToken = (
        "patch_mean"
        if (conditioning_combine == "concat_mlp" and conditioning_frames == "src_tgt_cam")
        else "cls"
    )
    return TrackHeadConfig(
        head_channels=head_channels,
        frame_token=frame_token,
        conditioning_frames=conditioning_frames,
        conditioning_combine=conditioning_combine,
        depth=None if depth == base_config.vct_depth else depth,
    )


@dataclass
class TrackPrediction:
    """Decoded 4D point tracks (sparse ``(T, K, ...)`` or dense ``(T, H, W, ...)``)."""

    points: Tensor
    visibility: Tensor
    confidence: Tensor | None
    uv: Tensor | None
    displacement: Tensor | None
    target_views: Tensor
    camera_view: TrackCameraFrame
    source_view: int | None
    query_views: Tensor | None
    query_uv: Tensor | None
    scale: Tensor | None
    metric: bool

    @property
    def visible(self) -> Tensor:
        """Boolean visibility mask ``visibility > 0.5``."""
        return self.visibility > 0.5

    @property
    def is_dense(self) -> bool:
        """Whether this prediction is a dense ``(T, H, W, ...)`` field."""
        return self.query_uv is None

    def to_numpy(self) -> dict[str, Any]:
        """Export arrays cleanly for ``np.savez`` (omitting ``None`` optional fields)."""
        data: dict[str, Any] = {
            "points": self.points.detach().cpu().numpy(),
            "visibility": self.visibility.detach().cpu().numpy(),
            "visible": self.visible.detach().cpu().numpy(),
            "target_views": self.target_views.detach().cpu().numpy(),
            "camera_view": (
                str(self.camera_view)
                if isinstance(self.camera_view, str)
                else int(self.camera_view)
            ),
            "metric": self.metric,
        }
        if self.confidence is not None:
            data["confidence"] = self.confidence.detach().cpu().numpy()
        if self.uv is not None:
            data["uv"] = self.uv.detach().cpu().numpy()
        if self.displacement is not None:
            data["displacement"] = self.displacement.detach().cpu().numpy()
        if self.source_view is not None:
            data["source_view"] = int(self.source_view)
        if self.query_views is not None:
            data["query_views"] = self.query_views.detach().cpu().numpy()
        if self.query_uv is not None:
            data["query_uv"] = self.query_uv.detach().cpu().numpy()
        if self.scale is not None:
            data["scale"] = self.scale.detach().cpu().numpy()
        return data


class TrackingDecoder:
    """Decoupled 4D point-tracking decoder consuming :class:`SceneMemory`.

    Uses a caller-supplied ``kv_read`` session (for example via :func:`memor.track_points`, which
    shares :class:`GeometryDecoder`'s projected VCT bank with zero duplicate VRAM), or projects
    its own VCT bank directly from ``memory``'s raw tokens when constructed with a
    ``vct_kv_exporter`` (or loaded from a combined checkpoint containing ``vct_kv_exporter.*``).
    """

    def __init__(
        self,
        track_decoder: TrackDecoder,
        *,
        model_config: MemorConfig | None = None,
        vct_kv_exporter: VCTKVExporter | None = None,
        checkpoint_path: Path | None = None,
        load_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.track_decoder: TrackDecoder | None = track_decoder
        self.vct_kv_exporter: VCTKVExporter | None = vct_kv_exporter
        self.model_config = model_config
        self.track_config = track_decoder.track_config
        self._checkpoint_path = checkpoint_path
        self._load_kwargs: dict[str, Any] = dict(load_kwargs) if load_kwargs is not None else {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        track_config: TrackHeadConfig | Mapping[str, Any] | None = None,
        vct_kv_exporter: VCTKVExporter | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> TrackingDecoder:
        """Load a standalone ``track_head.safetensors`` or combined checkpoint."""
        weights_path, sibling_track_cfg, sibling_model_cfg = _resolve_track_head_files(
            checkpoint_path
        )

        resolved_track_cfg: TrackHeadConfig | None = None
        if isinstance(track_config, TrackHeadConfig):
            resolved_track_cfg = track_config
        elif isinstance(track_config, Mapping):
            resolved_track_cfg = TrackHeadConfig.from_dict(track_config)
        elif sibling_track_cfg is not None:
            resolved_track_cfg = sibling_track_cfg

        resolved_model_cfg: MemorConfig | None = None
        if isinstance(model_config, MemorConfig):
            resolved_model_cfg = model_config
        elif isinstance(model_config, Mapping):
            resolved_model_cfg = MemorConfig.from_dict(model_config)
        elif sibling_model_cfg is not None:
            resolved_model_cfg = sibling_model_cfg

        vct_state: dict[str, Tensor] | None = None
        try:
            with (
                torch.inference_mode(False),
                safe_open(str(weights_path), framework="pt", device="cpu") as handle,
            ):
                all_keys = handle.keys()
                prefixed_keys = [k for k in all_keys if k.startswith(_TRACK_KEY_PREFIX)]
                if prefixed_keys:
                    prefix = _TRACK_KEY_PREFIX
                    track_keys = prefixed_keys
                else:
                    prefix = ""
                    track_keys = [k for k in all_keys if not k.startswith(_VCT_KEY_PREFIX)]
                if not track_keys:
                    raise RuntimeError(
                        f"Checkpoint {weights_path} does not contain any track head tensors."
                    )
                if resolved_model_cfg is None:
                    resolved_model_cfg = _infer_base_model_config_from_track_header(
                        handle, track_keys, prefix=prefix
                    )
                if resolved_track_cfg is None:
                    resolved_track_cfg = _infer_track_head_config_from_header(
                        handle, track_keys, base_config=resolved_model_cfg, prefix=prefix
                    )
                track_state = {
                    (k.removeprefix(prefix) if prefix else k): handle.get_tensor(k)
                    for k in track_keys
                }
                if vct_kv_exporter is None:
                    vct_keys = [k for k in all_keys if k.startswith(_VCT_KEY_PREFIX)]
                    if vct_keys:
                        vct_state = {
                            k.removeprefix(_VCT_KEY_PREFIX): handle.get_tensor(k) for k in vct_keys
                        }
        except SafetensorError as error:
            raise ValueError(f"Failed to load 4D track head from {weights_path}.") from error

        non_fp32 = {
            tensor.dtype
            for tensor in track_state.values()
            if tensor.is_floating_point() and tensor.dtype != torch.float32
        }
        target_device, should_fold, reduced_dtype, should_quantize = resolve_load_options(
            non_fp32=non_fp32,
            config=config,
            device=device,
            backend=backend,
            quantize=quantize,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
            label="Track head",
        )

        with torch.device("meta"):
            head = TrackDecoder(resolved_model_cfg, resolved_track_cfg)

        head.load_state_dict(track_state, strict=True, assign=True)
        if all(
            bool((block.ls2.gamma == 1.0).all()) and bool((block.ls3.gamma == 1.0).all())
            for block in head.blocks
        ):
            head.layer_scale_folded = True
        head.eval().requires_grad_(False)

        loaded_vct_exporter: VCTKVExporter | None = vct_kv_exporter
        if vct_state is not None:
            with torch.device("meta"):
                loaded_vct_exporter = VCTKVExporter(resolved_model_cfg)
            for proj_name in ("projk", "projv"):
                bias_key = f"{proj_name}.bias"
                proj = getattr(loaded_vct_exporter, proj_name)
                if bias_key in vct_state and proj.bias is None:
                    proj.bias = nn.Parameter(
                        torch.empty_like(vct_state[bias_key], device="meta"),
                        requires_grad=False,
                    )
                    loaded_vct_exporter.norm_folded = True
            loaded_vct_exporter.load_state_dict(vct_state, strict=True, assign=True)
            loaded_vct_exporter.eval().requires_grad_(False)

        if should_fold:
            fold_track_decoder(head)
            if loaded_vct_exporter is not None and vct_state is not None:
                fold_vct_exporter_norm(loaded_vct_exporter)
        if reduced_dtype is not None:
            cast_inference_weights(head, reduced_dtype)
            if loaded_vct_exporter is not None and vct_state is not None:
                cast_inference_weights(loaded_vct_exporter, reduced_dtype)
        head.to(target_device)
        if loaded_vct_exporter is not None and vct_state is not None:
            loaded_vct_exporter.to(target_device)
        if should_quantize:
            quantize_model_weights(head)
            if loaded_vct_exporter is not None and vct_state is not None:
                quantize_model_weights(loaded_vct_exporter)

        return cls(
            head,
            model_config=resolved_model_cfg,
            vct_kv_exporter=loaded_vct_exporter,
            checkpoint_path=weights_path,
            load_kwargs={
                "model_config": resolved_model_cfg,
                "track_config": resolved_track_cfg,
                "vct_kv_exporter": vct_kv_exporter,
                "device": target_device,
                "compute_dtype": compute_dtype,
                "fold_weights": should_fold,
                "store_weights_in_compute_dtype": reduced_dtype is not None,
                "quantize": should_quantize,
            },
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        subfolder: str | None = DEFAULT_TRACKING_SUBFOLDER,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        track_config: TrackHeadConfig | Mapping[str, Any] | None = None,
        vct_kv_exporter: VCTKVExporter | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> TrackingDecoder:
        """Load :class:`TrackingDecoder` from Hugging Face Hub or a local directory/checkpoint."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            subfolder=subfolder,
            filename=filename,
            config_filename=DEFAULT_CONFIG_FILENAME,
            fallback_filenames=(DEFAULT_TRACK_HEAD_FILENAME,),
            fallback_config_filenames=(DEFAULT_TRACK_HEAD_CONFIG_FILENAME,),
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        hub_model_cfg: dict[str, Any] | None = None
        hub_track_cfg: dict[str, Any] | None = None
        if resolved_config is not None:
            if resolved_config.get("model_type") == "memor" or "embed_dim" in resolved_config:
                hub_model_cfg = dict(resolved_config)
                if isinstance(resolved_config.get("track_head"), Mapping):
                    hub_track_cfg = dict(resolved_config["track_head"])
            elif isinstance(resolved_config.get("track_head"), Mapping):
                hub_track_cfg = dict(resolved_config["track_head"])
            elif _is_flat_track_head_config(resolved_config):
                hub_track_cfg = dict(resolved_config)

        merged_model: MemorConfig | Mapping[str, Any] | None = model_config
        if merged_model is None and hub_model_cfg is not None:
            merged_model = hub_model_cfg
        elif isinstance(model_config, Mapping) and hub_model_cfg is not None:
            merged_model = {**hub_model_cfg, **model_config}

        merged_track: TrackHeadConfig | Mapping[str, Any] | None = track_config
        if merged_track is None and hub_track_cfg is not None:
            merged_track = hub_track_cfg
        elif isinstance(track_config, Mapping) and hub_track_cfg is not None:
            merged_track = {**hub_track_cfg, **track_config}

        return cls.from_checkpoint(
            checkpoint_path,
            model_config=merged_model,
            track_config=merged_track,
            vct_kv_exporter=vct_kv_exporter,
            config=config,
            device=device,
            backend=backend,
            quantize=quantize,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
        )

    @property
    def is_loaded(self) -> bool:
        return self.track_decoder is not None

    @property
    def device(self) -> torch.device:
        if self.track_decoder is None:
            raise RuntimeError("TrackingDecoder weights have been unloaded.")
        return self.track_decoder.device

    @property
    def _vct_cache_key(self) -> tuple[str, int]:
        assert self.vct_kv_exporter is not None
        return ("memor.tracking.vct_bank", id(self.vct_kv_exporter))

    def free_cache(self, memory: SceneMemory) -> None:
        """Release any private VCT bank cached by this ``TrackingDecoder`` on ``memory``."""
        if self.vct_kv_exporter is not None:
            memory.clear_cached(self._vct_cache_key)
            if memory.device.type != "cpu":
                from memor._device import device_empty_cache

                device_empty_cache(memory.device)

    def to(self, device: str | torch.device) -> TrackingDecoder:
        """Move resident track-head weights to ``device`` in place."""
        if self.track_decoder is not None:
            self.track_decoder.to(device)
        if self.vct_kv_exporter is not None:
            self.vct_kv_exporter.to(device)
        if self._load_kwargs:
            self._load_kwargs["device"] = torch.device(device)
        return self

    def fold_weights_(self) -> TrackingDecoder:
        """Fold LayerScale (and owned VCT exporter norm) into FP32 weights in place."""
        head = self._require_loaded()
        if not has_w8a16_weights(head):
            fold_track_decoder(head)
        if self.vct_kv_exporter is not None and not has_w8a16_weights(self.vct_kv_exporter):
            fold_vct_exporter_norm(self.vct_kv_exporter)
        return self

    def quantize_w8a16_(self) -> TrackingDecoder:
        """Quantize linear transformer weights to W8A16 in place."""
        head = self._require_loaded()
        if not has_w8a16_weights(head):
            quantize_model_weights(head)
        if self.vct_kv_exporter is not None and not has_w8a16_weights(self.vct_kv_exporter):
            quantize_model_weights(self.vct_kv_exporter)
        return self

    def unload(self) -> None:
        """Release resident track-head weights (re-loadable if checkpoint-backed)."""
        if self.track_decoder is None:
            return
        prev_device = self.track_decoder.device
        self.track_decoder = None
        if prev_device.type != "cpu":
            from memor._device import device_empty_cache

            device_empty_cache(prev_device)

    def reload(self) -> TrackingDecoder:
        """Reload track-head weights from the bound checkpoint after :meth:`unload`."""
        if self.track_decoder is not None:
            return self
        if self._checkpoint_path is None:
            raise RuntimeError("Cannot reload a TrackingDecoder that has no bound checkpoint path.")
        reloaded = type(self).from_checkpoint(
            self._checkpoint_path,
            **self._load_kwargs,
        )
        self.track_decoder = reloaded.track_decoder
        if reloaded.vct_kv_exporter is not None:
            self.vct_kv_exporter = reloaded.vct_kv_exporter
        return self

    def _require_loaded(self) -> TrackDecoder:
        if self.track_decoder is None:
            if self._checkpoint_path is not None:
                self.reload()
                assert self.track_decoder is not None
                return self.track_decoder
            raise RuntimeError("TrackingDecoder weights have been unloaded.")
        return self.track_decoder

    @contextmanager
    def _vct_session(
        self,
        memory: SceneMemory,
        *,
        kv_read: KVReadFn | None,
    ) -> Iterator[KVReadFn]:
        if kv_read is not None:
            yield kv_read
            return
        if self.vct_kv_exporter is not None:
            state: _VCTBankState | None = memory.get_cached(self._vct_cache_key)
            if state is None:
                sparse_block_size = (
                    self.model_config.sparse_block_size if self.model_config is not None else 64
                )
                norm_eps = self.model_config.norm_eps if self.model_config is not None else 1e-5
                state = _VCTBankState(
                    exporter=self.vct_kv_exporter,
                    memory=memory,
                    sparse_block_size=sparse_block_size,
                    norm_eps=norm_eps,
                )
                memory.set_cached(self._vct_cache_key, state, clear_on_extend=False)
            else:
                state.sync(memory)
            state.begin_decode(category="tracks", view_indices=None)
            try:
                yield state.read
            finally:
                state.end_decode()
            return
        raise ValueError(
            "TrackingDecoder.decode requires either a bound vct_kv_exporter or a caller-supplied "
            "`kv_read` callback (use `memor.track_points(memory, ..., tracker=tracker, "
            "geometry=geometry)` to reuse GeometryDecoder's VCT KV bank)."
        )

    @staticmethod
    def _resolve_frame_tokens(memory: SceneMemory, track_decoder: TrackDecoder) -> Tensor:
        """Return ``(V, C)`` per-view FP32 frame tokens on ``memory.device`` via public APIs."""
        frame_token = track_decoder.frame_token
        if frame_token == "patch_mean":
            return memory.patch_means()
        if frame_token == "cls":
            cls_tokens = memory.cls_tokens
            if cls_tokens is None:
                raise RuntimeError(
                    "SceneMemory does not hold encoder CLS tokens required for "
                    "track frame_token='cls'."
                )
            return cls_tokens.to(memory.device, non_blocking=True)

        cache_key = ("memor.tracking.memory_frame_tokens", frame_token)
        cached: Tensor | None = memory.get_cached(cache_key)
        if cached is not None:
            return cached.to(memory.device, non_blocking=True)

        chunks = [chunk.float() for chunk, _ in memory.iter_memory_embeddings(32_768)]
        if not chunks:
            raise RuntimeError(
                f"track frame_token={frame_token!r} requires consolidated AAT embeddings, "
                f"which are unavailable in backend={memory.backend!r}."
            )
        all_emb = torch.cat(chunks, dim=0)
        per_view = all_emb.reshape(memory.num_views, memory.tokens_per_view, -1)
        summary = (
            per_view[:, :-1, :].mean(dim=1) if frame_token == "memory_mean" else per_view[:, -1, :]
        )
        summary_cpu = summary.detach().to(device="cpu", dtype=torch.float32)
        memory.set_cached(cache_key, summary_cpu)
        return summary.to(memory.device, non_blocking=True)

    @staticmethod
    def _resolve_camera_view_indices(
        memory: SceneMemory,
        camera_view: TrackCameraFrame,
        *,
        source_indices: Tensor,
        target_indices: Tensor,
    ) -> Tensor:
        """Resolve ``camera_view`` (``'source'|'target'|int``) to broadcastable indices."""
        if camera_view == "source":
            return source_indices
        if camera_view == "target":
            return target_indices
        if isinstance(camera_view, bool) or not isinstance(camera_view, int):
            raise ValueError(
                f"camera_view must be 'source', 'target', or a view index int, got {camera_view!r}."
            )
        if camera_view < 0 or camera_view >= memory.num_views:
            raise IndexError(
                f"camera_view={camera_view} out of range for SceneMemory with "
                f"{memory.num_views} views."
            )
        return torch.tensor(camera_view, device=memory.device, dtype=torch.long).view(1, 1)

    @staticmethod
    def _unpack_track_channels(
        memory: SceneMemory,
        raw: Tensor,
        track_decoder: TrackDecoder,
        *,
        source_uv: Tensor,
        effective_scale: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
        """Unpack 4-ch or 10-ch FP32 track head outputs into physical quantities."""
        tcfg = track_decoder.track_config
        height, width = memory.image_hw
        device = memory.device
        with torch.autocast(device_type=device.type, enabled=False):
            raw_f32 = raw.float()
            points = raw_f32[..., :3].clone()
            if effective_scale is not None:
                points.mul_(effective_scale)

            if tcfg.has_auxiliary_outputs:
                confidence: Tensor | None = torch.sigmoid(raw_f32[..., 3])
                uv_mean = torch.tensor(tcfg.uv_mean, device=device, dtype=torch.float32)
                uv_std = torch.tensor(tcfg.uv_std, device=device, dtype=torch.float32)
                image_wh = torch.tensor(
                    [float(width), float(height)], device=device, dtype=torch.float32
                )
                uv_norm = raw_f32[..., 4:6] * uv_std + uv_mean
                uv: Tensor | None = uv_norm * image_wh
                if tcfg.uv_target == "offset":
                    uv = uv + source_uv.to(device=device, dtype=torch.float32)
                visibility = torch.sigmoid(raw_f32[..., 6])
                disp_euclid = invert_radial_log_displacement(
                    raw_f32[..., 7:10], eps=tcfg.displacement_eps
                )
                if effective_scale is not None:
                    disp_euclid.mul_(effective_scale)
                displacement: Tensor | None = disp_euclid
            else:
                visibility = torch.sigmoid(raw_f32[..., 3])
                confidence = None
                uv = None
                displacement = None
        return points, visibility, confidence, uv, displacement

    def _resolve_metric_scale(
        self,
        memory: SceneMemory,
        *,
        metric: bool,
        scale: Tensor | float | None,
    ) -> Tensor | None:
        if not metric:
            return None
        if scale is not None:
            return torch.as_tensor(scale, device=memory.device, dtype=torch.float32).reshape(())
        cached: Tensor | None = memory.get_cached(METRIC_SCALE_CACHE_KEY)
        if cached is not None:
            return cached.to(device=memory.device, dtype=torch.float32).reshape(())
        raise ValueError(
            "TrackingDecoder.decode(..., metric=True) needs metric scale, which is not cached "
            "on this SceneMemory yet. Pass `scale=...`, use `memor.track_points(...)`, "
            "run `geometry.scale(memory)` first, or set `metric=False`."
        )

    @torch.no_grad()
    def decode(
        self,
        memory: SceneMemory,
        query_points: Tensor | Sequence[Sequence[float]] | None = None,
        *,
        source_view: int = 0,
        target_views: Sequence[int] | Tensor | None = None,
        camera_view: TrackCameraFrame = "source",
        metric: bool = True,
        scale: Tensor | float | None = None,
        kv_read: KVReadFn | None = None,
        chunk_views: int | None = None,
    ) -> TrackPrediction:
        """Decode 4D point tracks (sparse ``(T, K, ...)`` or dense ``(T, H, W, ...)``)."""
        track_decoder = self._require_loaded()
        tgt_list = memory.resolve_view_indices(target_views)
        device = memory.device
        target_views_tensor = torch.tensor(tgt_list, device=device, dtype=torch.long)
        effective_scale = self._resolve_metric_scale(memory, metric=metric, scale=scale)

        frame_tokens = self._resolve_frame_tokens(memory, track_decoder)
        patch_h, patch_w = memory.patch_grid_hw
        patch_size = memory.patch_size
        height, width = memory.image_hw
        num_patches = patch_h * patch_w

        if query_points is None:
            if isinstance(source_view, bool) or not isinstance(source_view, int):
                raise ValueError(f"source_view must be an int, got {source_view!r}.")
            if source_view < 0 or source_view >= memory.num_views:
                raise IndexError(
                    f"source_view={source_view} out of range for SceneMemory with "
                    f"{memory.num_views} views."
                )
            src_feat = memory.load_query_features([source_view])
            src_patches = (
                src_feat.permute(0, 2, 3, 1).reshape(1, num_patches, memory.embed_dim).contiguous()
            )
            default_step = max(1, _MAX_TRACK_DECODE_TOKENS_PER_CHUNK // max(1, num_patches))
            step = (
                memory.resolve_chunk_views(chunk_views)
                if chunk_views is not None
                else min(memory.resolve_chunk_views(None), default_step)
            )
            src_idx_const = torch.tensor([[source_view]], device=device, dtype=torch.long)

            raw_chunks: list[Tensor] = []
            with self._vct_session(memory, kv_read=kv_read) as active_kv_read:
                for start in range(0, len(tgt_list), step):
                    end = min(start + step, len(tgt_list))
                    t_cnt = end - start
                    tgt_idx = target_views_tensor[start:end].unsqueeze(1)
                    cam_idx = self._resolve_camera_view_indices(
                        memory, camera_view, source_indices=src_idx_const, target_indices=tgt_idx
                    )
                    cond = track_decoder.compute_conditioning(
                        frame_tokens,
                        source_indices=src_idx_const,
                        target_indices=tgt_idx,
                        camera_indices=cam_idx,
                        compute_dtype=memory.compute_dtype,
                    )
                    blocks = track_decoder(
                        src_patches.expand(t_cnt, -1, -1),
                        cond,
                        active_kv_read,
                        compute_dtype=memory.compute_dtype,
                    )
                    img_chunk = (
                        blocks.reshape(t_cnt, patch_h, patch_w, patch_size, patch_size, -1)
                        .permute(0, 1, 3, 2, 4, 5)
                        .reshape(t_cnt, height, width, -1)
                    )
                    raw_chunks.append(img_chunk)

            raw_dense = torch.cat(raw_chunks, dim=0)
            raw_chunks.clear()
            grid_y = torch.arange(height, device=device, dtype=torch.float32)
            grid_x = torch.arange(width, device=device, dtype=torch.float32)
            yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
            dense_source_uv = torch.stack([xx, yy], dim=-1).unsqueeze(0)
            points, visibility, confidence, uv, displacement = self._unpack_track_channels(
                memory,
                raw_dense,
                track_decoder,
                source_uv=dense_source_uv,
                effective_scale=effective_scale,
            )
            del raw_dense
            return TrackPrediction(
                points=points,
                visibility=visibility,
                confidence=confidence,
                uv=uv,
                displacement=displacement,
                target_views=target_views_tensor,
                camera_view=camera_view,
                source_view=source_view,
                query_views=None,
                query_uv=None,
                scale=effective_scale,
                metric=metric,
            )

        # Sparse mode: (K, 2) of (u, v) in source_view OR (K, 3) of (src_view, u, v).
        qp = (
            query_points.detach().to(device="cpu", dtype=torch.float32)
            if isinstance(query_points, Tensor)
            else torch.tensor(query_points, dtype=torch.float32)
        )
        if qp.ndim != 2 or qp.shape[1] not in (2, 3) or qp.shape[0] < 1:
            raise ValueError(
                "query_points must have shape (K, 2) [(u, v)] or (K, 3) [(src_view, u, v)] "
                f"with K >= 1, got {tuple(qp.shape)}."
            )
        num_queries = int(qp.shape[0])
        if qp.shape[1] == 2:
            if isinstance(source_view, bool) or not isinstance(source_view, int):
                raise ValueError(f"source_view must be an int, got {source_view!r}.")
            if source_view < 0 or source_view >= memory.num_views:
                raise IndexError(
                    f"source_view={source_view} out of range for SceneMemory with "
                    f"{memory.num_views} views."
                )
            query_views_cpu = torch.full((num_queries,), source_view, dtype=torch.long)
            query_uv_cpu = qp.contiguous()
            single_source_view: int | None = source_view
        else:
            src_col = qp[:, 0]
            if not torch.equal(src_col, src_col.round()):
                raise ValueError("query_points[:, 0] source view indices must be exact integers.")
            query_views_cpu = src_col.long()
            if (
                int(query_views_cpu.min().item()) < 0
                or int(query_views_cpu.max().item()) >= memory.num_views
            ):
                raise IndexError(
                    f"query_points source views out of range for SceneMemory with "
                    f"{memory.num_views} views."
                )
            query_uv_cpu = qp[:, 1:3].contiguous()
            unique_src = torch.unique(query_views_cpu)
            single_source_view = int(unique_src[0].item()) if unique_src.numel() == 1 else None

        px_u = torch.round(query_uv_cpu[:, 0]).long().clamp(0, width - 1)
        px_v = torch.round(query_uv_cpu[:, 1]).long().clamp(0, height - 1)
        patch_y = px_v // patch_size
        patch_x = px_u // patch_size
        sub_v = (px_v % patch_size).to(device)
        sub_u = (px_u % patch_size).to(device)

        patch_keys = (query_views_cpu * num_patches) + (patch_y * patch_w + patch_x)
        unique_keys, inverse_slots = torch.unique(patch_keys, sorted=True, return_inverse=True)
        num_unique_slots = int(unique_keys.numel())
        slot_src_views = unique_keys // num_patches
        slot_patch_flat = unique_keys % num_patches
        slot_py = slot_patch_flat // patch_w
        slot_px = slot_patch_flat % patch_w

        unique_src_views_cpu, slot_to_local_src = torch.unique(
            slot_src_views, sorted=True, return_inverse=True
        )
        unique_src_list = [int(v) for v in unique_src_views_cpu.tolist()]
        loaded_src_feats = memory.load_query_features(unique_src_list)
        unique_patches = (
            loaded_src_feats[
                slot_to_local_src.to(device),
                :,
                slot_py.to(device),
                slot_px.to(device),
            ]
            .unsqueeze(0)
            .contiguous()
        )

        slot_src_dev = slot_src_views.to(device)
        inverse_slots_dev = inverse_slots.to(device)
        default_step = max(1, _MAX_TRACK_DECODE_TOKENS_PER_CHUNK // max(1, num_unique_slots))
        step = (
            memory.resolve_chunk_views(chunk_views)
            if chunk_views is not None
            else min(memory.resolve_chunk_views(None), default_step)
        )

        if single_source_view is not None:
            cond_src_idx = torch.tensor([[single_source_view]], device=device, dtype=torch.long)
        else:
            cond_src_idx = slot_src_dev.unsqueeze(0)

        raw_chunks_sparse: list[Tensor] = []
        with self._vct_session(memory, kv_read=kv_read) as active_kv_read:
            for start in range(0, len(tgt_list), step):
                end = min(start + step, len(tgt_list))
                t_cnt = end - start
                tgt_idx = target_views_tensor[start:end].unsqueeze(1)
                cam_idx = self._resolve_camera_view_indices(
                    memory, camera_view, source_indices=cond_src_idx, target_indices=tgt_idx
                )
                cond = track_decoder.compute_conditioning(
                    frame_tokens,
                    source_indices=cond_src_idx,
                    target_indices=tgt_idx,
                    camera_indices=cam_idx,
                    compute_dtype=memory.compute_dtype,
                )
                blocks = track_decoder(
                    unique_patches.expand(t_cnt, -1, -1),
                    cond,
                    active_kv_read,
                    compute_dtype=memory.compute_dtype,
                )
                gathered = blocks[:, inverse_slots_dev, sub_v, sub_u, :]
                raw_chunks_sparse.append(gathered)

        raw_sparse = torch.cat(raw_chunks_sparse, dim=0)
        raw_chunks_sparse.clear()
        source_pixel_uv = (
            torch.stack([px_u, px_v], dim=-1).to(device=device, dtype=torch.float32).unsqueeze(0)
        )
        points, visibility, confidence, uv, displacement = self._unpack_track_channels(
            memory,
            raw_sparse,
            track_decoder,
            source_uv=source_pixel_uv,
            effective_scale=effective_scale,
        )
        del raw_sparse
        return TrackPrediction(
            points=points,
            visibility=visibility,
            confidence=confidence,
            uv=uv,
            displacement=displacement,
            target_views=target_views_tensor,
            camera_view=camera_view,
            source_view=single_source_view,
            query_views=query_views_cpu.to(device),
            query_uv=query_uv_cpu.to(device),
            scale=effective_scale,
            metric=metric,
        )
