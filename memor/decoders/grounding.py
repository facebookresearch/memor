# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decoupled 3D referring language grounding decoder (:class:`GroundingDecoder`)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from safetensors import SafetensorError, safe_open
from torch import Tensor

from memor.config import (
    BackendMode,
    CameraEncodingType,
    GroundingConfig,
    InferenceConfig,
    QuantizeMode,
    resolve_load_options,
)
from memor.decoders.base import _load_config_json
from memor.decoders.geometry import GeometryPrediction, PosePrediction
from memor.engine.quantization import has_w8a16_weights, quantize_model_weights
from memor.models.folding import cast_inference_weights, fold_grounding_head
from memor.models.grounding import (
    DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME,
    DEFAULT_GROUNDING_HEAD_FILENAME,
    GroundingHead,
)
from memor.models.grounding_text import (
    GROUNDING_VOCAB_METADATA_KEY,
    BertWordPieceTokenizer,
    resolve_grounding_vocab_text,
)
from memor.models.memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_CONFIG_FILENAME,
    DEFAULT_HUB_REPO_ID,
    resolve_pretrained_checkpoint,
)
from memor.utils.geometry import pose_matrix_to_7d, standardize_quaternion

if TYPE_CHECKING:
    from memor.memory import SceneMemory

DEFAULT_GROUNDING_SUBFOLDER = "grounding"
_GROUNDING_KEY_PREFIX = "grounding_head."
_GROUNDING_CONFIG_KEYS = frozenset(
    {
        "camera_encoding",
        "text_dim",
        "text_num_heads",
        "text_num_layers",
        "text_vocab_size",
    }
)


def _is_flat_grounding_config(raw: Mapping[str, Any]) -> bool:
    if raw.get("model_type") == "memor" or "encoder_depth" in raw:
        return False
    return bool(_GROUNDING_CONFIG_KEYS.intersection(raw.keys()))


def _resolve_grounding_head_files(path: str | Path) -> tuple[Path, GroundingConfig | None]:
    """Resolve a standalone or combined grounding-head checkpoint file plus optional JSON config."""
    candidate = Path(path).expanduser().resolve()
    if candidate.is_dir():
        for name in (DEFAULT_CHECKPOINT_FILENAME, DEFAULT_GROUNDING_HEAD_FILENAME):
            weights_file = candidate / name
            if weights_file.is_file():
                candidate = weights_file
                break
        else:
            raise FileNotFoundError(
                f"Expected {DEFAULT_CHECKPOINT_FILENAME} or {DEFAULT_GROUNDING_HEAD_FILENAME} "
                f"in {candidate}."
            )
    elif not candidate.is_file():
        raise FileNotFoundError(f"Grounding-head checkpoint path does not exist: {candidate}.")

    grounding_cfg: GroundingConfig | None = None
    head_json = candidate.parent / DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME
    model_json = candidate.parent / DEFAULT_CONFIG_FILENAME
    if head_json.is_file():
        raw = _load_config_json(head_json)
        if "grounding" in raw and isinstance(raw["grounding"], Mapping):
            grounding_cfg = GroundingConfig.from_dict(raw["grounding"])
        else:
            grounding_cfg = GroundingConfig.from_dict(raw)
    elif model_json.is_file():
        raw = _load_config_json(model_json)
        if isinstance(raw.get("grounding"), Mapping):
            grounding_cfg = GroundingConfig.from_dict(raw["grounding"])
        elif _is_flat_grounding_config(raw):
            grounding_cfg = GroundingConfig.from_dict(raw)
    return candidate, grounding_cfg


def _infer_grounding_config_from_header(
    handle: Any,
    grounding_keys: list[str],
    *,
    prefix: str = _GROUNDING_KEY_PREFIX,
    norm_eps: float = 1e-5,
    qk_norm_eps: float = 1e-6,
    default_depth: int = 4,
    default_head_dim: int = 128,
) -> GroundingConfig:
    """Infer :class:`GroundingConfig` purely from safetensors header shapes (zero tensor I/O)."""
    stripped = {k.removeprefix(prefix) for k in grounding_keys}

    def shape_of(suffix: str) -> tuple[int, ...]:
        return tuple(int(d) for d in handle.get_slice(f"{prefix}{suffix}").get_shape())

    dim = shape_of("text_projection.weight")[0]
    text_dim = shape_of("text_projection.weight")[1]
    layer_indices = [
        int(m.group(1))
        for k in stripped
        if (m := re.match(r"^kv_exporters\.(\d+)\.projk\.weight$", k))
    ]
    depth = max(layer_indices) + 1 if layer_indices else default_depth
    qk_norm = "kv_exporters.0.k_norm.weight" in stripped
    head_dim = shape_of("kv_exporters.0.k_norm.weight")[0] if qk_norm else default_head_dim
    num_heads = dim // head_dim
    mlp_hidden_dim = shape_of("point_blocks.0.mlp.w3.weight")[1]
    qkv_bias = "point_blocks.0.cross_attn.projq.bias" in stripped

    has_rot = "rotation_projection.0.weight" in stripped
    has_trans = "translation_projection.0.weight" in stripped
    camera_encoding: CameraEncodingType = (
        "rotation_translation" if (has_rot and has_trans) else ("rotation" if has_rot else "none")
    )

    vocab_size = shape_of("text_encoder.embeddings.word_embeddings.weight")[0]
    type_vocab_size = (
        shape_of("text_encoder.embeddings.token_type_embeddings.weight")[0]
        if "text_encoder.embeddings.token_type_embeddings.weight" in stripped
        else 0
    )
    text_layer_indices = [
        int(m.group(1))
        for k in stripped
        if (m := re.match(r"^text_encoder\.encoder\.layers\.(\d+)\.mixer\.Wqkv\.weight$", k))
    ]
    text_num_layers = max(text_layer_indices) + 1 if text_layer_indices else 12
    text_num_heads = (
        text_dim // 64
        if (text_dim >= 64 and text_dim % 64 == 0)
        else (4 if text_dim % 4 == 0 else 1)
    )
    text_intermediate_size = shape_of("text_encoder.encoder.layers.0.mlp.wo.weight")[1]

    return GroundingConfig(
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        qkv_bias=qkv_bias,
        norm_eps=norm_eps,
        qk_norm=qk_norm,
        qk_norm_eps=qk_norm_eps,
        camera_encoding=camera_encoding,
        text_dim=text_dim,
        text_vocab_size=vocab_size,
        text_type_vocab_size=type_vocab_size,
        text_num_layers=text_num_layers,
        text_num_heads=text_num_heads,
        text_intermediate_size=text_intermediate_size,
    )


@dataclass
class GroundingPrediction:
    """3D referring language grounding scores over queried 3D points in Memor metric coordinates."""

    prompts: tuple[str, ...]
    logits: Tensor
    scores: Tensor
    valid_mask: Tensor | None
    camera_index: int | None
    camera_pose: Tensor | None

    def to_numpy(self) -> dict[str, Any]:
        """Export arrays cleanly for ``np.savez`` and ``np.load(..., allow_pickle=False)``."""
        data: dict[str, Any] = {
            "prompts": np.asarray(self.prompts),
            "logits": self.logits.detach().cpu().numpy(),
            "scores": self.scores.detach().cpu().numpy(),
        }
        if self.valid_mask is not None:
            data["valid_mask"] = self.valid_mask.detach().cpu().numpy()
        if self.camera_index is not None:
            data["camera_index"] = int(self.camera_index)
        if self.camera_pose is not None:
            data["camera_pose"] = self.camera_pose.detach().cpu().numpy()
        return data


class GroundingDecoder:
    """Decoupled 3D referring language grounding decoder consuming :class:`SceneMemory`.

    Operates directly on 3D query points and optional OpenCV ``c2w`` camera poses in Memor's
    internal metric coordinate system. For automatic view-0 coordinate conversion or decoding
    points/poses via :class:`GeometryDecoder`, use :func:`memor.ground_scene`.
    """

    def __init__(
        self,
        grounding_head: GroundingHead,
        *,
        checkpoint_path: Path | None = None,
        load_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.grounding_head: GroundingHead | None = grounding_head
        self.config = grounding_head.config
        self._checkpoint_path = checkpoint_path
        self._load_kwargs: dict[str, Any] = dict(load_kwargs) if load_kwargs is not None else {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        grounding_config: GroundingConfig | Mapping[str, Any] | None = None,
        vocab_path: str | Path | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> GroundingDecoder:
        """Load a standalone ``grounding_head.safetensors`` or combined checkpoint."""
        weights_path, sibling_cfg = _resolve_grounding_head_files(checkpoint_path)

        resolved_cfg: GroundingConfig | None = None
        if isinstance(grounding_config, GroundingConfig):
            resolved_cfg = grounding_config
        elif isinstance(grounding_config, Mapping):
            resolved_cfg = GroundingConfig.from_dict(grounding_config)
        elif sibling_cfg is not None:
            resolved_cfg = sibling_cfg

        try:
            with (
                torch.inference_mode(False),
                safe_open(str(weights_path), framework="pt", device="cpu") as handle,
            ):
                all_keys = handle.keys()
                prefixed_keys = [k for k in all_keys if k.startswith(_GROUNDING_KEY_PREFIX)]
                if prefixed_keys:
                    prefix = _GROUNDING_KEY_PREFIX
                    grounding_keys = prefixed_keys
                else:
                    prefix = ""
                    grounding_keys = list(all_keys)
                if not grounding_keys:
                    raise RuntimeError(
                        f"Checkpoint {weights_path} does not contain any grounding head tensors."
                    )
                if resolved_cfg is None:
                    resolved_cfg = _infer_grounding_config_from_header(
                        handle,
                        grounding_keys,
                        prefix=prefix,
                    )
                metadata = handle.metadata() or {}
                embedded_vocab = metadata.get(GROUNDING_VOCAB_METADATA_KEY)
                grounding_state = {
                    (k.removeprefix(prefix) if prefix else k): handle.get_tensor(k)
                    for k in grounding_keys
                }
        except SafetensorError as error:
            raise ValueError(f"Failed to load grounding head from {weights_path}.") from error

        non_fp32 = {
            tensor.dtype
            for tensor in grounding_state.values()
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
            label="Grounding head",
        )

        with torch.device("meta"):
            head = GroundingHead(resolved_cfg)

        for idx, exporter in enumerate(head.kv_exporters):
            for proj_name in ("projk", "projv"):
                bias_key = f"kv_exporters.{idx}.{proj_name}.bias"
                proj = getattr(exporter, proj_name)
                if bias_key in grounding_state and proj.bias is None:
                    proj.bias = nn.Parameter(
                        torch.empty_like(grounding_state[bias_key], device="meta"),
                        requires_grad=False,
                    )
                    exporter.norm_folded = True

        head.load_state_dict(grounding_state, strict=True, assign=True)
        head.text_encoder.refresh_non_persistent_buffers_()

        if all(
            bool((block.ls2.gamma == 1.0).all()) and bool((block.ls3.gamma == 1.0).all())
            for stream in (head.language_blocks, head.point_blocks)
            for block in stream
        ):
            head.layer_scale_folded = True
        for exporter in head.kv_exporters:
            if bool((exporter.norm_y.weight == 1.0).all()) and bool(
                (exporter.norm_y.bias == 0.0).all()
            ):
                exporter.norm_folded = True

        vocab_text = resolve_grounding_vocab_text(
            vocab_text=embedded_vocab if vocab_path is None else None,
            vocab_path=vocab_path,
            checkpoint_dir=weights_path.parent,
        )
        head.text_encoder.set_tokenizer(BertWordPieceTokenizer.from_vocab_text(vocab_text))
        head.eval().requires_grad_(False)

        if should_fold:
            fold_grounding_head(head)
        if reduced_dtype is not None:
            cast_inference_weights(head, reduced_dtype)
        head.to(target_device)
        if should_quantize:
            quantize_model_weights(head)

        return cls(
            head,
            checkpoint_path=weights_path,
            load_kwargs={
                "grounding_config": resolved_cfg,
                "vocab_path": vocab_path,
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
        subfolder: str | None = DEFAULT_GROUNDING_SUBFOLDER,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        grounding_config: GroundingConfig | Mapping[str, Any] | None = None,
        vocab_path: str | Path | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> GroundingDecoder:
        """Load :class:`GroundingDecoder` from Hugging Face Hub or a local directory/checkpoint."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            subfolder=subfolder,
            filename=filename,
            config_filename=DEFAULT_CONFIG_FILENAME,
            fallback_filenames=(DEFAULT_GROUNDING_HEAD_FILENAME,),
            fallback_config_filenames=(DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME,),
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        hub_cfg: dict[str, Any] | None = None
        if resolved_config is not None:
            if isinstance(resolved_config.get("grounding"), Mapping):
                hub_cfg = dict(resolved_config["grounding"])
            elif _is_flat_grounding_config(resolved_config):
                hub_cfg = dict(resolved_config)

        merged: GroundingConfig | Mapping[str, Any] | None = grounding_config
        if merged is None and hub_cfg is not None:
            merged = hub_cfg
        elif isinstance(grounding_config, Mapping) and hub_cfg is not None:
            merged = {**hub_cfg, **grounding_config}

        return cls.from_checkpoint(
            checkpoint_path,
            grounding_config=merged,
            vocab_path=vocab_path,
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
        return self.grounding_head is not None

    @property
    def device(self) -> torch.device:
        if self.grounding_head is None:
            raise RuntimeError("GroundingDecoder weights have been unloaded.")
        return self.grounding_head.device

    def clear_prompt_cache(self) -> None:
        """Clear cached text embeddings held by the text encoder."""
        if self.grounding_head is not None:
            self.grounding_head.clear_prompt_cache()

    def to(self, device: str | torch.device) -> GroundingDecoder:
        """Move resident grounding-head weights to ``device`` in place."""
        if self.grounding_head is not None:
            self.grounding_head.to(device)
        if self._load_kwargs:
            self._load_kwargs["device"] = torch.device(device)
        return self

    def fold_weights_(self) -> GroundingDecoder:
        """Fold LayerScale and grounding KV exporter norms into FP32 weights in place."""
        head = self._require_loaded()
        if not has_w8a16_weights(head):
            fold_grounding_head(head)
        return self

    def quantize_w8a16_(self) -> GroundingDecoder:
        """Quantize linear transformer weights to W8A16 in place."""
        head = self._require_loaded()
        if not has_w8a16_weights(head):
            quantize_model_weights(head)
        return self

    def unload(self) -> None:
        """Release resident grounding-head weights (re-loadable if checkpoint-backed)."""
        if self.grounding_head is None:
            return
        prev_device = self.grounding_head.device
        self.grounding_head.clear_prompt_cache()
        self.grounding_head = None
        if prev_device.type != "cpu":
            from memor._device import device_empty_cache

            device_empty_cache(prev_device)

    def reload(self) -> GroundingDecoder:
        """Reload grounding-head weights from the bound checkpoint after :meth:`unload`."""
        if self.grounding_head is not None:
            return self
        if self._checkpoint_path is None:
            raise RuntimeError(
                "Cannot reload a GroundingDecoder that has no bound checkpoint path."
            )
        reloaded = type(self).from_checkpoint(
            self._checkpoint_path,
            **self._load_kwargs,
        )
        self.grounding_head = reloaded.grounding_head
        return self

    def _require_loaded(self) -> GroundingHead:
        if self.grounding_head is None:
            if self._checkpoint_path is not None:
                self.reload()
                assert self.grounding_head is not None
                return self.grounding_head
            raise RuntimeError("GroundingDecoder weights have been unloaded.")
        return self.grounding_head

    @staticmethod
    def _parse_camera_pose_tensor(
        camera_pose: Tensor | np.ndarray,
        *,
        num_prompts: int | None,
        device: torch.device,
    ) -> Tensor:
        """Validate OpenCV ``c2w`` ``camera_pose`` into ``(1|Q, 7)`` FP32 ``[t, q_xyzw]``."""
        pose_t = (
            camera_pose.detach().to(device=device, dtype=torch.float32)
            if isinstance(camera_pose, Tensor)
            else torch.as_tensor(np.asarray(camera_pose, dtype=np.float32), device=device)
        )
        if not torch.isfinite(pose_t).all():
            raise ValueError("camera_pose must contain only finite values.")
        if pose_t.shape == (4, 4):
            pose_mat = pose_t.unsqueeze(0)
        elif pose_t.ndim == 3 and pose_t.shape[1:] == (4, 4):
            if num_prompts is not None and pose_t.shape[0] not in (1, num_prompts):
                raise ValueError(
                    "camera_pose must have shape (4, 4), (1, 4, 4), (Q, 4, 4), (7,), (1, 7), or "
                    f"(Q, 7) for Q={num_prompts}, got {tuple(pose_t.shape)}."
                )
            pose_mat = pose_t
        else:
            pose_mat = None

        if pose_mat is not None:
            return pose_matrix_to_7d(pose_mat)

        if pose_t.shape == (7,):
            pose_7d = pose_t.unsqueeze(0)
        elif pose_t.ndim == 2 and pose_t.shape[1] == 7:
            if num_prompts is not None and pose_t.shape[0] not in (1, num_prompts):
                raise ValueError(
                    "camera_pose must have shape (4, 4), (1, 4, 4), (Q, 4, 4), (7,), (1, 7), or "
                    f"(Q, 7) for Q={num_prompts}, got {tuple(pose_t.shape)}."
                )
            pose_7d = pose_t
        else:
            q_label = num_prompts if num_prompts is not None else "N"
            raise ValueError(
                "camera_pose must have shape (4, 4), (1, 4, 4), (Q, 4, 4), (7,), (1, 7), or "
                f"(Q, 7) for Q={q_label}, got {tuple(pose_t.shape)}."
            )
        quat_norms = pose_7d[:, 3:].norm(dim=-1)
        if bool((quat_norms < 1e-8).any()):
            raise ValueError("camera_pose quaternions must be nonzero.")
        unit_q = standardize_quaternion(pose_7d[:, 3:] / quat_norms.unsqueeze(-1))
        return torch.cat((pose_7d[:, :3], unit_q), dim=-1)

    @torch.no_grad()
    def decode(
        self,
        memory: SceneMemory,
        prompts: str | Sequence[str],
        points: GeometryPrediction | Tensor | np.ndarray,
        *,
        camera_pose: PosePrediction | Tensor | np.ndarray | None = None,
        use_translation: bool = True,
        point_batch_size: int = 4096,
        prompt_batch_size: int = 8,
        max_ephemeral_kv_bytes: int | None = None,
    ) -> GroundingPrediction:
        """Score 3D points in Memor's internal metric coordinates against text prompts.

        Args:
            memory: Open :class:`SceneMemory`.
            prompts: One prompt string or a nonempty sequence of ``Q`` prompt strings.
            points: Query 3D points in Memor's internal metric coordinates (``metric=True,
                relative_to_first_view=False``), either as a converted :class:`GeometryPrediction`
                (``geom.to_memor_coordinate()``) or a raw ``(..., 3)`` tensor/array.
            camera_pose: Optional OpenCV ``c2w`` camera pose (including any freespace camera)
                in Memor's internal metric coordinates: a metric :class:`PosePrediction` or a raw
                ``(4, 4)``, ``(1|Q, 4, 4)``, ``(7,)``, or ``(1|Q, 7)`` tensor/array.
            use_translation: When ``False``, condition only on camera rotation (zero translation).
            point_batch_size: Query points per batch.
            prompt_batch_size: Prompts per batch.
            max_ephemeral_kv_bytes: Optional cap on ephemeral grounding KV reconstruction.

        For workflows that decode points/poses from :class:`GeometryDecoder` or pass view-0
        coordinates directly, use :func:`memor.ground_scene`.
        """
        # Touch memory early so closed-memory errors surface deterministically.
        _ = memory.num_views
        total_memory_tokens = memory.total_memory_tokens
        device = memory.device

        prompt_list = (prompts,) if isinstance(prompts, str) else tuple(prompts)
        prompt_tuple = tuple(str(p).strip() for p in prompt_list)
        if not prompt_tuple or any(not p for p in prompt_tuple):
            raise ValueError("Provide at least one nonempty text prompt.")

        if isinstance(points, GeometryPrediction) and (
            points.relative_to_first_view or not points.metric
        ):
            raise ValueError(
                "GroundingDecoder.decode operates in Memor's internal metric coordinate system "
                "(metric=True, relative_to_first_view=False), but received a "
                f"GeometryPrediction with metric={points.metric}, "
                f"relative_to_first_view={points.relative_to_first_view}. "
                "Convert it explicitly first with `geom.to_memor_coordinate()` "
                "(or call `memor.ground_scene(..., grounder=grounder, geometry=geometry)`)."
            )

        grounding_head = self._require_loaded()

        if isinstance(points, GeometryPrediction):
            pts_dev = points.points.detach().to(device=device, dtype=torch.float32)
            local_dev = points.local_points.detach().to(device=device, dtype=torch.float32)
            lead_shape = pts_dev.shape[:-1]
            valid_mask = torch.isfinite(pts_dev).all(dim=-1) & (local_dev[..., 2] > 0)
            query_points_native = pts_dev[valid_mask].contiguous()
            all_valid = bool(valid_mask.all())
        else:
            pts_tensor = (
                points.detach().to(device=device, dtype=torch.float32)
                if isinstance(points, Tensor)
                else torch.as_tensor(np.asarray(points, dtype=np.float32), device=device)
            )
            if pts_tensor.ndim < 2 or pts_tensor.shape[-1] != 3:
                raise ValueError(
                    "points must have shape (..., 3) with ndim >= 2, "
                    f"got {tuple(pts_tensor.shape)}."
                )
            lead_shape = pts_tensor.shape[:-1]
            flat_pts = pts_tensor.reshape(-1, 3)
            valid_mask_flat = torch.isfinite(flat_pts).all(dim=-1)
            valid_mask = valid_mask_flat.reshape(lead_shape)
            all_valid = bool(valid_mask_flat.all())
            query_points_native = flat_pts if all_valid else flat_pts[valid_mask_flat]

        cam_native_7d: Tensor | None = None
        if camera_pose is not None:
            if isinstance(camera_pose, PosePrediction):
                if not camera_pose.metric:
                    raise ValueError(
                        "GroundingDecoder.decode requires a metric PosePrediction (metric=True). "
                        "Convert with `geometry.to_memor_coordinate(memory, pose)` or call "
                        "`memor.ground_scene(...)`."
                    )
                memor_pose = camera_pose.to_memor_coordinate()
                cam_native_7d = self._parse_camera_pose_tensor(
                    memor_pose.camera_to_world,
                    num_prompts=len(prompt_tuple),
                    device=device,
                )
            else:
                cam_native_7d = self._parse_camera_pose_tensor(
                    camera_pose,
                    num_prompts=len(prompt_tuple),
                    device=device,
                )

        valid_logits = grounding_head.decode(
            query_points_native,
            prompts=prompt_tuple,
            iter_memory_embeddings=memory.iter_memory_embeddings,
            total_memory_tokens=total_memory_tokens,
            compute_dtype=memory.compute_dtype,
            camera_features_native=cam_native_7d,
            use_translation=use_translation,
            point_batch_size=point_batch_size,
            prompt_batch_size=prompt_batch_size,
            max_ephemeral_kv_bytes=max_ephemeral_kv_bytes,
        )

        num_prompts = len(prompt_tuple)
        with torch.autocast(device_type=device.type, enabled=False):
            if all_valid:
                logits_full = valid_logits.reshape(*lead_shape, num_prompts)
                scores_full = torch.sigmoid(logits_full)
            else:
                logits_full = torch.full(
                    (*lead_shape, num_prompts),
                    float("nan"),
                    device=device,
                    dtype=torch.float32,
                )
                logits_full[valid_mask] = valid_logits
                scores_full = torch.full_like(logits_full, float("nan"))
                scores_full[valid_mask] = torch.sigmoid(valid_logits)

        return GroundingPrediction(
            prompts=prompt_tuple,
            logits=logits_full,
            scores=scores_full,
            valid_mask=valid_mask,
            camera_index=None,
            camera_pose=cam_native_7d,
        )
