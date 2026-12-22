# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure Memor scene-memory builder (DINOv3-7B encoder + SparseAAT consolidator)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from safetensors import SafetensorError, safe_open
from torch import Tensor

from memor._device import device_empty_cache, is_accelerator_device
from memor.config import (
    BackendMode,
    InferenceConfig,
    MemorConfig,
    PointmapHeadChoice,
    QuantizeMode,
    RoutingMode,
    resolve_load_options,
)
from memor.models.consolidator import SparseAAT
from memor.models.encoder import DINOv3Encoder
from memor.models.folding import (
    InferenceWeightReport,
    cast_inference_weights,
    fold_model_weights,
)

if TYPE_CHECKING:
    from memor.decoders.geometry import GeometryDecoder, GeometryPrediction
    from memor.memory import SceneMemory

DEFAULT_HUB_REPO_ID = "facebook/memor"
DEFAULT_CHECKPOINT_FILENAME = "model.safetensors"
DEFAULT_CONFIG_FILENAME = "config.json"

# Pure backbone prefixes loaded into Memor; all decoder/exporter prefixes are skipped with zero I/O.
_BACKBONE_KEY_PREFIXES = ("encoder.", "consolidator.")


def _load_config_json(config_path: Path) -> dict[str, Any]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config_path} must contain a JSON object of config fields.")
    return dict(raw)


def resolve_pretrained_checkpoint(
    pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
    *,
    subfolder: str | None = None,
    filename: str = DEFAULT_CHECKPOINT_FILENAME,
    config_filename: str = DEFAULT_CONFIG_FILENAME,
    fallback_filenames: Sequence[str] = (),
    fallback_config_filenames: Sequence[str] = (),
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
    local_files_only: bool = False,
) -> tuple[Path, dict[str, Any] | None]:
    """Resolve a local checkpoint file, local model directory, or Hugging Face Hub repo."""
    candidate = Path(pretrained_model_name_or_path).expanduser()
    config_candidates = (config_filename, *fallback_config_filenames)
    if candidate.is_file():
        config: dict[str, Any] | None = None
        for cfg_name in config_candidates:
            sibling_config = candidate.parent / cfg_name
            if sibling_config.is_file():
                config = _load_config_json(sibling_config)
                break
        return candidate, config
    if candidate.is_dir():
        search_dir = (
            candidate / subfolder
            if subfolder is not None and (candidate / subfolder).is_dir()
            else candidate
        )
        weights_path: Path | None = None
        for name in (filename, *fallback_filenames):
            probe = search_dir / name
            if probe.is_file():
                weights_path = probe
                break
        if weights_path is None:
            raise FileNotFoundError(
                f"Expected checkpoint file {search_dir / filename} in {search_dir}."
            )
        config = None
        for cfg_name in config_candidates:
            config_path = search_dir / cfg_name
            if config_path.is_file():
                config = _load_config_json(config_path)
                break
        return weights_path, config

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    except ImportError as error:
        raise ImportError(
            "Loading checkpoints from Hugging Face Hub requires `huggingface_hub`."
        ) from error

    repo_id = str(pretrained_model_name_or_path)
    dl_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "cache_dir": cache_dir,
        "token": token,
        "local_files_only": local_files_only,
    }
    if subfolder is not None:
        dl_kwargs["subfolder"] = subfolder

    config = None
    try:
        config_file = hf_hub_download(filename=config_filename, **dl_kwargs)
    except (EntryNotFoundError, LocalEntryNotFoundError):
        config = None
    else:
        config = _load_config_json(Path(config_file))

    weights_file = hf_hub_download(filename=filename, **dl_kwargs)
    return Path(weights_file), config


class Memor(nn.Module):
    """Pure scene-memory builder producing minimal task-agnostic :class:`SceneMemory`.

    Holds ONLY the two memory-production modules:
    - ``encoder`` (:class:`DINOv3Encoder`): DINOv3 ViT-7B/16 (first 20 layers).
    - ``consolidator`` (:class:`SparseAAT`): 16-layer alternating local/global
      transformer with MoBA mean-K sparse routing and 8 independent AAT KV exporters.

    All decoders — including :class:`memor.decoders.GeometryDecoder` (which owns
    ``vct_kv_exporter``, ``pointmap_decoder``, ``pose_decoder``, and ``scale_decoder``),
    :class:`memor.decoders.TrackingDecoder`, :class:`memor.decoders.GroundingDecoder`,
    :class:`memor.decoders.NavigationDecoder`, and external third-party decoders — live
    independently and project directly from the consolidated AAT memory tokens stored
    inside :class:`SceneMemory`.
    """

    def __init__(self, config: MemorConfig | None = None) -> None:
        super().__init__()
        self.config = config or MemorConfig()
        self.encoder = DINOv3Encoder(self.config)
        self.consolidator = SparseAAT(self.config)

        self._checkpoint_path: Path | None = None
        self._folded: bool = False
        self._stored_weight_dtype: torch.dtype | None = None

    @property
    def device(self) -> torch.device:
        return self.encoder.rope_periods.device

    @property
    def patch_size(self) -> int:
        return self.config.patch_size

    @property
    def is_folded(self) -> bool:
        """Whether LayerScale / AAT-exporter LayerNorm folding has been applied to this trunk."""
        return bool(
            self._folded
            or self.consolidator.layer_scale_folded
            or self.consolidator.exporter_norm_folded
        )

    @property
    def reduced_weight_dtype(self) -> torch.dtype | None:
        """Active reduced compute dtype for stored 2-D transformer weights, or ``None``."""
        from memor.engine.quantization import has_w8a16_weights

        if has_w8a16_weights(self):
            return None
        if self._stored_weight_dtype in (torch.bfloat16, torch.float16):
            return self._stored_weight_dtype
        qkv_dtype = self.consolidator.blocks[0].attn.qkv.weight.dtype
        return qkv_dtype if qkv_dtype in (torch.bfloat16, torch.float16) else None

    def fold_weights_(
        self,
        *,
        layer_scale: bool = True,
        exporter_norm: bool = True,
    ) -> int:
        """Fold encoder/AAT LayerScales and AAT KV exporter LayerNorm affines into FP32 weights."""
        if layer_scale or exporter_norm:
            self._folded = True
        return fold_model_weights(self, layer_scale=layer_scale, exporter_norm=exporter_norm)

    def store_weights_in_compute_dtype_(self, compute_dtype: torch.dtype) -> InferenceWeightReport:
        """Store 2-D transformer projection weights in ``compute_dtype`` (BF16/FP16) in place."""
        self.eval()
        self._stored_weight_dtype = compute_dtype
        report = cast_inference_weights(self, compute_dtype)
        if report.num_tensors > 0 and is_accelerator_device(self.device):
            device_empty_cache(self.device)
        return report

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> Memor:
        """Load ONLY ``encoder.*`` and ``consolidator.*`` from a Memor ``.safetensors`` checkpoint.

        All decoder and VCT exporter tensors (``vct_kv_exporter.*``, ``pointmap_decoder.*``,
        ``pose_decoder.*``, ``scale_decoder.*``, ``track_decoder.*``, ``grounding_head.*``,
        ``navigation_decoder.*``) are skipped with zero tensor I/O; load them independently
        via their dedicated decoder classes in :mod:`memor.decoders`.
        """
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / DEFAULT_CHECKPOINT_FILENAME
        try:
            with (
                torch.inference_mode(False),
                safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle,
            ):
                all_keys = handle.keys()
                backbone_keys = [k for k in all_keys if k.startswith(_BACKBONE_KEY_PREFIXES)]
                if not backbone_keys:
                    raise ValueError(
                        f"{checkpoint_path} does not contain Memor encoder/consolidator weights."
                    )

                if model_config is None:
                    sibling = checkpoint_path.parent / DEFAULT_CONFIG_FILENAME
                    if sibling.is_file():
                        cfg_model = MemorConfig.from_dict(_load_config_json(sibling))
                    else:
                        inferred_head = (
                            "mogev2_conv"
                            if any(
                                key.startswith("pointmap_decoder.head.neck.") for key in all_keys
                            )
                            else "linear"
                        )
                        cfg_model = MemorConfig(pointmap_head_type=inferred_head)
                elif isinstance(model_config, MemorConfig):
                    cfg_model = model_config
                else:
                    cfg_model = MemorConfig.from_dict(model_config)

                state_dict = {key: handle.get_tensor(key) for key in backbone_keys}
        except SafetensorError as error:
            raise ValueError(
                f"{checkpoint_path} is not a standalone Memor .safetensors checkpoint; "
                "convert training .pth checkpoints first with scripts/convert_checkpoint.py."
            ) from error

        # Construct on ``meta`` to skip multi-minute throwaway CPU initialization on 8.2B models.
        with torch.device("meta"):
            model = cls(cfg_model)
        model._checkpoint_path = checkpoint_path

        if (
            "consolidator.kv_exporter.bias" in state_dict
            and model.consolidator.kv_exporter.bias is None
        ):
            model.consolidator.kv_exporter.bias = nn.Parameter(
                torch.empty_like(state_dict["consolidator.kv_exporter.bias"], device="meta"),
                requires_grad=False,
            )
            model.consolidator.exporter_norm_folded = True

        non_fp32 = {
            tensor.dtype
            for tensor in state_dict.values()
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
            label="Memor",
        )

        model.load_state_dict(state_dict, strict=True, assign=True)
        model.encoder.register_buffer(
            "_image_mean",
            torch.tensor(cfg_model.image_mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        model.encoder.register_buffer(
            "_image_std",
            torch.tensor(cfg_model.image_std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        if all(
            bool((block.ls1.gamma == 1.0).all()) and bool((block.ls2.gamma == 1.0).all())
            for block in model.encoder.blocks
        ):
            model.encoder.layer_scale_folded = True
        if all(
            bool((block.ls1.gamma == 1.0).all()) and bool((block.ls2.gamma == 1.0).all())
            for block in model.consolidator.blocks
        ):
            model.consolidator.layer_scale_folded = True
        model.eval().requires_grad_(False)

        if should_fold:
            model.fold_weights_()

        if reduced_dtype is not None:
            model.store_weights_in_compute_dtype_(reduced_dtype)

        model._folded = bool(should_fold or model.consolidator.layer_scale_folded)
        if reduced_dtype is not None:
            model._stored_weight_dtype = reduced_dtype
        elif len(non_fp32) == 1:
            sole_dtype = next(iter(non_fp32))
            if sole_dtype in (torch.bfloat16, torch.float16):
                model._stored_weight_dtype = sole_dtype

        model.to(target_device)
        if should_quantize:
            from memor.engine.quantization import quantize_model_weights

            quantize_model_weights(model)
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> Memor:
        """Load Memor backbone from Hugging Face Hub or a local directory/checkpoint path."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        merged: MemorConfig | Mapping[str, Any] | None = model_config
        if merged is None and resolved_config is not None:
            merged = resolved_config
        elif isinstance(model_config, Mapping) and resolved_config is not None:
            merged = {**resolved_config, **model_config}

        return cls.from_checkpoint(
            checkpoint_path,
            model_config=merged,
            config=config,
            device=device,
            backend=backend,
            quantize=quantize,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
        )

    def _validate_images(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor) or not images.is_floating_point():
            raise ValueError("images must be a floating-point torch.Tensor in [0, 1].")
        if images.ndim == 5:
            if images.shape[0] != 1:
                raise ValueError(
                    "Memor inference supports batch size 1, "
                    f"got 5D tensor of shape {tuple(images.shape)}."
                )
            images = images[0]
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] < 1:
            raise ValueError(
                f"images must have shape (V, 3, H, W) with V >= 1, got {tuple(images.shape)}."
            )
        height, width = images.shape[2], images.shape[3]
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Image resolution ({height}, {width}) must be divisible by "
                f"patch_size={self.patch_size}."
            )
        return images

    @torch.no_grad()
    def encode_views(
        self,
        images: Tensor,
        *,
        compute_dtype: torch.dtype | None = None,
        chunk_views: int = 32,
    ) -> tuple[Tensor, Tensor]:
        """Encode ``(V, 3, H, W)`` RGB images in ``[0, 1]`` into ``(patch_features, cls_tokens)``.

        Returns:
            patch_features: ``(V, C, H_p, W_p)`` on the model's device.
            cls_tokens: ``(V, 1, C)`` on the model's device.
        """
        validated = self._validate_images(images)
        device = self.device
        dtype = (
            compute_dtype
            if compute_dtype is not None
            else InferenceConfig().resolve_compute_dtype(device)
        )
        step = max(1, int(chunk_views))
        patch_chunks: list[Tensor] = []
        cls_chunks: list[Tensor] = []
        for start in range(0, validated.shape[0], step):
            end = min(start + step, validated.shape[0])
            batch = validated[start:end].to(device, non_blocking=True)
            patches, cls_tok = self.encoder(batch, compute_dtype=dtype)
            patch_chunks.append(patches)
            cls_chunks.append(cls_tok)
        return torch.cat(patch_chunks, dim=0), torch.cat(cls_chunks, dim=0)

    @torch.no_grad()
    def build_memory(
        self,
        images: Tensor,
        *,
        config: InferenceConfig | None = None,
        backend: BackendMode | None = None,
        routing: RoutingMode | None = None,
        compute_dtype: torch.dtype | None = None,
        embedding_dtype: torch.dtype | None = None,
        host_residual_above_tokens: int | None = None,
        quantize: QuantizeMode | None = None,
    ) -> SceneMemory:
        """Encode and consolidate ``images`` ``(V, 3, H, W)`` into a :class:`SceneMemory`."""
        cfg = config or InferenceConfig()
        overrides: dict[str, Any] = {}
        if backend is not None:
            overrides["backend"] = backend
        if routing is not None:
            overrides["routing"] = routing
        if compute_dtype is not None:
            overrides["compute_dtype"] = compute_dtype
        if embedding_dtype is not None:
            overrides["embedding_dtype"] = embedding_dtype
        if host_residual_above_tokens is not None:
            overrides["host_residual_above_tokens"] = host_residual_above_tokens
        if quantize is not None:
            overrides["quantize"] = quantize
        if overrides:
            cfg = replace(cfg, **overrides)
        from memor.memory import build_scene_memory

        return build_scene_memory(self, images, cfg)

    @torch.no_grad()
    def reconstruct(
        self,
        images: Tensor,
        *,
        geometry: GeometryDecoder | None = None,
        pointmap_head: PointmapHeadChoice | None = None,
        metric: bool = True,
        relative_to_first_view: bool = True,
        chunk_views: int | None = None,
        filter_edges: bool = False,
        edge_normal_tol: float = 5.0,
        edge_depth_rtol: float = 0.03,
        filter_sky: bool = False,
        sky_model_path: str | Path | None = None,
        filter_consistency: bool = False,
        consistency_percentile: float = 10.0,
        consistency_threshold: float | None = None,
        consistency_abs_thresh: float = 0.02,
        consistency_rel_thresh: float = 0.02,
        config: InferenceConfig | None = None,
        backend: BackendMode | None = None,
        routing: RoutingMode | None = None,
        compute_dtype: torch.dtype | None = None,
        embedding_dtype: torch.dtype | None = None,
        host_residual_above_tokens: int | None = None,
        quantize: QuantizeMode | None = None,
    ) -> GeometryPrediction:
        """Build scene memory, decode full 3D geometry via ``geometry``, and release memory."""
        from memor.decoders.geometry import GeometryDecoder as GeometryDecoderCls

        if geometry is None:
            if self._checkpoint_path is None:
                raise ValueError(
                    "Memor holds only the encoder and consolidator. Pass "
                    "`geometry=GeometryDecoder(...)` (or use `MemorInference.from_checkpoint(...)` "
                    "which loads both Memor and GeometryDecoder)."
                )
            from memor.engine.quantization import has_w8a16_weights

            geometry = GeometryDecoderCls.from_checkpoint(
                self._checkpoint_path,
                pointmap_head=pointmap_head,
                model_config=self.config,
                device=self.device,
                compute_dtype=self.reduced_weight_dtype,
                fold_weights=self.is_folded and self.reduced_weight_dtype is None,
                store_weights_in_compute_dtype=self.reduced_weight_dtype is not None,
                quantize=has_w8a16_weights(self),
            )
        with self.build_memory(
            images,
            config=config,
            backend=backend,
            routing=routing,
            compute_dtype=compute_dtype,
            embedding_dtype=embedding_dtype,
            host_residual_above_tokens=host_residual_above_tokens,
            quantize=quantize,
        ) as memory:
            return geometry.decode(
                memory,
                metric=metric,
                relative_to_first_view=relative_to_first_view,
                chunk_views=chunk_views,
                filter_edges=filter_edges,
                edge_normal_tol=edge_normal_tol,
                edge_depth_rtol=edge_depth_rtol,
                filter_sky=filter_sky,
                sky_model_path=sky_model_path,
                filter_consistency=filter_consistency,
                consistency_percentile=consistency_percentile,
                consistency_threshold=consistency_threshold,
                consistency_abs_thresh=consistency_abs_thresh,
                consistency_rel_thresh=consistency_rel_thresh,
            )
