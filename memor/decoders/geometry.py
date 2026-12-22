# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decoupled 3D geometry decoder (:class:`GeometryDecoder`) and lazy VCT projection bank."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from torch import Tensor

from memor.config import (
    ACCELERATED_BACKENDS,
    AcceleratedConfig,
    BackendMode,
    InferenceConfig,
    MemorConfig,
    PointmapHeadChoice,
    PointmapHeadType,
    QuantizeMode,
    normalize_pointmap_head,
    resolve_load_options,
)
from memor.decoders.base import (
    METRIC_SCALE_CACHE_KEY,
    _load_config_json,
    _transform_points_se3,
)
from memor.engine.accelerated import SharedVCTMemoryBank
from memor.engine.exact_optimized import (
    EmbeddingBank,
    KVProjector,
    ProjectedKVCache,
    attend_cached_kv,
    resolve_cache_budget,
)
from memor.engine.quantization import (
    QuantizedWeightReport,
    has_w8a16_weights,
    quantize_model_weights,
)
from memor.kernels.attention import dense_attention
from memor.models.blocks import KVReadFn
from memor.models.decoders import PointmapDecoder, PoseDecoder, ScaleDecoder, VCTKVExporter
from memor.models.folding import (
    cast_inference_weights,
    fold_vct_decoder_layer_scales,
    fold_vct_exporter_norm,
)
from memor.models.memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_CONFIG_FILENAME,
    DEFAULT_HUB_REPO_ID,
    resolve_pretrained_checkpoint,
)
from memor.utils.consistency import (
    compute_multiview_depth_confidence,
    consistency_mask_from_confidence,
)
from memor.utils.edges import non_edge_masks
from memor.utils.geometry import (
    closed_form_pose_inverse,
    compose_relative_pose,
    convert_camera_pose_frame,
    pose_7d_to_matrix,
    pose_matrix_to_7d,
    recover_pinhole_intrinsics_from_ray_directions,
    rotation_matrix_to_quaternion,
    standardize_quaternion,
    transform_points,
)
from memor.utils.sky import SkySegmenter

if TYPE_CHECKING:
    from memor.memory import SceneMemory

_GEOMETRY_PREFIXES = (
    "vct_kv_exporter.",
    "pointmap_decoder.",
    "pose_decoder.",
    "scale_decoder.",
)


# ---------------------------------------------------------------------------
# Typed geometric output dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ScalePrediction:
    """Decoded per-scene metric scale factor.

    Attributes:
        scale: Scalar FP32 tensor (``()``) converting up-to-scale geometry to meters.
    """

    scale: Tensor

    def to_numpy(self) -> dict[str, Any]:
        return {"scale": self.scale.detach().cpu().numpy()}


@dataclass
class RelativePose:
    """Pairwise relative camera poses ``source -> target = inv(c2w_target) @ c2w_source``.

    Attributes:
        pairs: ``(E, 2)`` int64 ``(source_idx, target_idx)`` pairs.
        source_to_target: ``(E, 4, 4)`` FP32 SE(3) transforms (source camera -> target camera).
        translation: ``(E, 3)`` FP32 relative translations.
        quaternion: ``(E, 4)`` FP32 unit XYZW relative rotation quaternions.
        scale: Applied metric scale scalar tensor, or ``None`` when ``metric=False``.
        metric: Whether translations are scaled to meters.
    """

    pairs: Tensor
    source_to_target: Tensor
    translation: Tensor
    quaternion: Tensor
    scale: Tensor | None
    metric: bool

    def to_numpy(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "pairs": self.pairs.detach().cpu().numpy(),
            "source_to_target": self.source_to_target.detach().cpu().numpy(),
            "translation": self.translation.detach().cpu().numpy(),
            "quaternion": self.quaternion.detach().cpu().numpy(),
            "metric": self.metric,
        }
        if self.scale is not None:
            data["scale"] = self.scale.detach().cpu().numpy()
        return data


@dataclass
class PosePrediction:
    """Decoded camera-to-world poses (OpenCV axes: +X right, +Y down, +Z forward)."""

    camera_to_world: Tensor
    translation: Tensor
    quaternion: Tensor
    scale: Tensor | None
    metric: bool
    relative_to_first_view: bool
    first_view_to_memor: Tensor | None = None

    def to_memor_coordinate(
        self,
        value: Tensor | np.ndarray | None = None,
        *,
        scale: Tensor | float | None = None,
    ) -> PosePrediction | Tensor:
        """Convert this prediction (or points/poses in its frame) to Memor metric coordinates."""
        device = self.camera_to_world.device
        with torch.autocast(device_type=device.type, enabled=False):
            scale_factor: Tensor | None = None
            if not self.metric:
                if scale is None:
                    raise ValueError(
                        "Cannot convert an up-to-scale (metric=False) PosePrediction to Memor's "
                        "internal metric coordinates without passing `scale` (or call "
                        "geometry.to_memor_coordinate(memory, poses))."
                    )
                scale_factor = torch.as_tensor(scale, device=device, dtype=torch.float32).reshape(
                    ()
                )
            anchor = (
                self.first_view_to_memor.to(device=device, dtype=torch.float32)
                if self.first_view_to_memor is not None
                else torch.eye(4, device=device, dtype=torch.float32)
            )
            if scale_factor is not None:
                anchor = anchor.clone()
                anchor[:3, 3] = anchor[:3, 3] * scale_factor

            if value is None:
                c2w = self.camera_to_world.float().clone()
                if scale_factor is not None:
                    c2w[:, :3, 3] = c2w[:, :3, 3] * scale_factor
                if self.relative_to_first_view:
                    c2w = torch.matmul(anchor.unsqueeze(0), c2w)
                trans = c2w[:, :3, 3].contiguous()
                quat = standardize_quaternion(
                    rotation_matrix_to_quaternion(c2w[:, :3, :3])
                ).contiguous()
                eff_scale = self.scale if self.metric else scale_factor
                return PosePrediction(
                    camera_to_world=c2w,
                    translation=trans,
                    quaternion=quat,
                    scale=eff_scale,
                    metric=True,
                    relative_to_first_view=False,
                    first_view_to_memor=torch.eye(4, device=device, dtype=torch.float32),
                )

            arr = (
                value.detach().to(device=device, dtype=torch.float32)
                if isinstance(value, Tensor)
                else torch.as_tensor(np.asarray(value, dtype=np.float32), device=device)
            )
            if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
                c2w_out = arr.clone()
                if scale_factor is not None:
                    c2w_out[..., :3, 3] = c2w_out[..., :3, 3] * scale_factor
                if self.relative_to_first_view:
                    c2w_out = torch.matmul(anchor, c2w_out)
                return c2w_out
            if arr.ndim >= 1 and arr.shape[-1] == 3:
                pts_out = arr if scale_factor is None else arr * scale_factor
                if self.relative_to_first_view:
                    pts_out = _transform_points_se3(pts_out, anchor)
                return pts_out
            raise ValueError(
                "to_memor_coordinate expects None, (..., 3) points, or (..., 4, 4) SE(3) poses, "
                f"got shape {tuple(arr.shape)}."
            )

    def relative(self, pairs: Sequence[tuple[int, int]] | Tensor) -> RelativePose:
        """Compute analytical pairwise transforms ``inv(c2w_dst) @ c2w_src`` in FP32."""
        if isinstance(pairs, Tensor):
            pairs_cpu = pairs.detach().to(device="cpu", dtype=torch.long)
        else:
            pairs_cpu = torch.tensor(list(pairs), dtype=torch.long)
        if pairs_cpu.ndim != 2 or pairs_cpu.shape[1] != 2 or pairs_cpu.shape[0] == 0:
            raise ValueError(
                "pairs must be a nonempty (E, 2) sequence of (source_idx, target_idx)."
            )
        num_views = self.camera_to_world.shape[0]
        if int(pairs_cpu.min().item()) < 0 or int(pairs_cpu.max().item()) >= num_views:
            raise IndexError(
                f"pair indices out of range for PosePrediction with {num_views} views."
            )

        device = self.camera_to_world.device
        pairs_dev = pairs_cpu.to(device=device)
        with torch.autocast(device_type=device.type, enabled=False):
            rel_mat = compose_relative_pose(
                self.camera_to_world[pairs_dev[:, 0]].float(),
                self.camera_to_world[pairs_dev[:, 1]].float(),
            )
            rel_trans = rel_mat[:, :3, 3].contiguous()
            rel_quat = rotation_matrix_to_quaternion(rel_mat[:, :3, :3]).contiguous()

        return RelativePose(
            pairs=pairs_dev,
            source_to_target=rel_mat,
            translation=rel_trans,
            quaternion=rel_quat,
            scale=self.scale,
            metric=self.metric,
        )

    def to_numpy(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "camera_to_world": self.camera_to_world.detach().cpu().numpy(),
            "translation": self.translation.detach().cpu().numpy(),
            "quaternion": self.quaternion.detach().cpu().numpy(),
            "metric": self.metric,
            "relative_to_first_view": self.relative_to_first_view,
        }
        if self.scale is not None:
            data["scale"] = self.scale.detach().cpu().numpy()
        if self.first_view_to_memor is not None:
            data["first_view_to_memor"] = self.first_view_to_memor.detach().cpu().numpy()
        return data


@dataclass
class GeometryPrediction:
    """Full 3D scene geometry combining poses, local/world pointmaps, and validity mask.

    ``mask`` is a ``(V, H, W)`` boolean validity mask derived from finite positive-depth pixels
    intersected with any optional filters requested on :meth:`GeometryDecoder.decode`
    (``filter_sky``, ``filter_consistency``, ``filter_edges``). When ``filter_consistency=True``,
    ``confidence`` carries the ``(V, H, W)`` FP32 MapAnything-style multi-view depth consistency
    score in ``[0, 1]``.
    """

    camera_to_world: Tensor
    local_points: Tensor
    points: Tensor
    mask: Tensor
    scale: Tensor | None
    metric: bool
    relative_to_first_view: bool
    first_view_to_memor: Tensor | None = None
    confidence: Tensor | None = None

    def to_memor_coordinate(
        self,
        value: Tensor | np.ndarray | None = None,
        *,
        scale: Tensor | float | None = None,
    ) -> GeometryPrediction | Tensor:
        """Convert this geometry (or points/poses in its frame) to Memor metric coordinates."""
        device = self.camera_to_world.device
        with torch.autocast(device_type=device.type, enabled=False):
            scale_factor: Tensor | None = None
            if not self.metric:
                if scale is None:
                    raise ValueError(
                        "Cannot convert an up-to-scale (metric=False) GeometryPrediction to "
                        "Memor's internal metric coordinates without passing `scale` (or call "
                        "geometry.to_memor_coordinate(memory, geom))."
                    )
                scale_factor = torch.as_tensor(scale, device=device, dtype=torch.float32).reshape(
                    ()
                )
            anchor = (
                self.first_view_to_memor.to(device=device, dtype=torch.float32)
                if self.first_view_to_memor is not None
                else torch.eye(4, device=device, dtype=torch.float32)
            )
            if scale_factor is not None:
                anchor = anchor.clone()
                anchor[:3, 3] = anchor[:3, 3] * scale_factor

            if value is None:
                c2w = self.camera_to_world.float().clone()
                local_pts = self.local_points.float()
                world_pts = self.points.float()
                if scale_factor is not None:
                    c2w[:, :3, 3] = c2w[:, :3, 3] * scale_factor
                    local_pts = local_pts * scale_factor
                    world_pts = world_pts * scale_factor
                if self.relative_to_first_view:
                    c2w = torch.matmul(anchor.unsqueeze(0), c2w)
                    world_pts = _transform_points_se3(world_pts, anchor)
                eff_scale = self.scale if self.metric else scale_factor
                return GeometryPrediction(
                    camera_to_world=c2w,
                    local_points=local_pts,
                    points=world_pts,
                    mask=self.mask,
                    scale=eff_scale,
                    metric=True,
                    relative_to_first_view=False,
                    first_view_to_memor=torch.eye(4, device=device, dtype=torch.float32),
                    confidence=self.confidence,
                )

            arr = (
                value.detach().to(device=device, dtype=torch.float32)
                if isinstance(value, Tensor)
                else torch.as_tensor(np.asarray(value, dtype=np.float32), device=device)
            )
            if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
                c2w_out = arr.clone()
                if scale_factor is not None:
                    c2w_out[..., :3, 3] = c2w_out[..., :3, 3] * scale_factor
                if self.relative_to_first_view:
                    c2w_out = torch.matmul(anchor, c2w_out)
                return c2w_out
            if arr.ndim >= 1 and arr.shape[-1] == 3:
                pts_out = arr if scale_factor is None else arr * scale_factor
                if self.relative_to_first_view:
                    pts_out = _transform_points_se3(pts_out, anchor)
                return pts_out
            raise ValueError(
                "to_memor_coordinate expects None, (..., 3) points, or (..., 4, 4) SE(3) poses, "
                f"got shape {tuple(arr.shape)}."
            )

    @property
    def translation(self) -> Tensor:
        """``(V, 3)`` FP32 camera positions in world coordinates."""
        with torch.autocast(device_type=self.camera_to_world.device.type, enabled=False):
            return self.camera_to_world[:, :3, 3].float().contiguous()

    @property
    def quaternion(self) -> Tensor:
        """``(V, 4)`` FP32 canonical unit XYZW camera-to-world rotation quaternions."""
        with torch.autocast(device_type=self.camera_to_world.device.type, enabled=False):
            return rotation_matrix_to_quaternion(
                self.camera_to_world[:, :3, :3].float()
            ).contiguous()

    @property
    def depth(self) -> Tensor:
        """``(V, H, W)`` FP32 camera-frame z-depth ``local_points[..., 2]``."""
        with torch.autocast(device_type=self.local_points.device.type, enabled=False):
            return self.local_points[..., 2].float().contiguous()

    @property
    def depth_along_ray(self) -> Tensor:
        """``(V, H, W)`` FP32 Euclidean distance along camera rays ``norm(local_points)``."""
        with torch.autocast(device_type=self.local_points.device.type, enabled=False):
            return torch.linalg.norm(self.local_points.float(), dim=-1)

    @property
    def ray_directions(self) -> Tensor:
        """``(V, H, W, 3)`` FP32 unit camera-frame ray directions."""
        with torch.autocast(device_type=self.local_points.device.type, enabled=False):
            return F.normalize(self.local_points.float(), dim=-1, eps=1e-6)

    @property
    def intrinsics(self) -> Tensor:
        """``(V, 3, 3)`` FP32 estimated pinhole intrinsics (integer pixel centers)."""
        with torch.autocast(device_type=self.local_points.device.type, enabled=False):
            return recover_pinhole_intrinsics_from_ray_directions(self.ray_directions)

    def to_numpy(self) -> dict[str, Any]:
        """Export arrays cleanly for ``np.savez`` and ``np.load(..., allow_pickle=False)``."""
        ray_directions = self.ray_directions
        with torch.autocast(device_type=ray_directions.device.type, enabled=False):
            intrinsics = recover_pinhole_intrinsics_from_ray_directions(ray_directions)
        data: dict[str, Any] = {
            "camera_to_world": self.camera_to_world.detach().cpu().numpy(),
            "local_points": self.local_points.detach().cpu().numpy(),
            "points": self.points.detach().cpu().numpy(),
            "depth": self.depth.detach().cpu().numpy(),
            "depth_along_ray": self.depth_along_ray.detach().cpu().numpy(),
            "ray_directions": ray_directions.detach().cpu().numpy(),
            "mask": self.mask.detach().cpu().numpy(),
            "intrinsics": intrinsics.detach().cpu().numpy(),
            "metric": self.metric,
            "relative_to_first_view": self.relative_to_first_view,
        }
        if self.scale is not None:
            data["scale"] = self.scale.detach().cpu().numpy()
        if self.first_view_to_memor is not None:
            data["first_view_to_memor"] = self.first_view_to_memor.detach().cpu().numpy()
        if self.confidence is not None:
            data["confidence"] = self.confidence.detach().cpu().numpy()
        return data


# ---------------------------------------------------------------------------
# Decoder-owned lazy VCT projection bank (incremental across extend())
# ---------------------------------------------------------------------------


class _VCTBankState:
    """Decoder-owned VCT KV projection bank lazily projected from ``SceneMemory`` AAT tokens.

    Stored on ``memory`` with ``clear_on_extend=False`` so ``memory.extend()`` triggers
    incremental append of ONLY newly consolidated views (zero re-projection of history),
    and released automatically on ``memory.close()`` or ``decoder.free_cache(memory)``.
    """

    def __init__(
        self,
        *,
        exporter: VCTKVExporter,
        memory: SceneMemory,
        sparse_block_size: int = 64,
        norm_eps: float = 1e-5,
    ) -> None:
        self._exporter = exporter
        self._backend_name = memory.backend
        self._device = memory.device
        self._compute_dtype = memory.compute_dtype
        self._query_chunk_tokens = memory.config.query_chunk_tokens
        self._tokens_per_view = memory.tokens_per_view
        self._patches_per_view = memory.patch_grid_hw[0] * memory.patch_grid_hw[1]

        self.vct_bank: SharedVCTMemoryBank | None = None
        self.vct_cache: ProjectedKVCache | None = None
        self._paged_embedding_bank: EmbeddingBank | None = None
        self._eager_k: Tensor | None = None
        self._eager_v: Tensor | None = None
        self._num_views: int = 0
        self._num_tokens: int = 0
        self._chunk_views: int = memory.config.projection_chunk_views
        self._use_kv_int8: bool = False

        if memory.backend == "exact_eager":
            self._mode = "eager"
        elif memory.backend in ACCELERATED_BACKENDS:
            self._mode = "shared_bank"
            accel_cfg = memory.config.resolve_accelerated_config(memory.backend)
            _, self._use_kv_int8 = memory.config.resolve_quantization(memory.backend)
            self._chunk_views = accel_cfg.projection_chunk_views
            self.vct_bank = SharedVCTMemoryBank(
                exporter,
                accel_cfg,
                device=self._device,
                compute_dtype=self._compute_dtype,
                use_kv_int8=self._use_kv_int8,
            )
        elif memory.config.vct_cache_bytes is None and memory.config.cache_reserve_bytes is None:
            self._mode = "shared_bank"
            exact_dense_cfg = AcceleratedConfig(
                vct_dense_token_threshold=sys.maxsize,
                pose_dense_token_threshold=sys.maxsize,
            )
            self.vct_bank = SharedVCTMemoryBank(
                exporter,
                exact_dense_cfg,
                device=self._device,
                compute_dtype=self._compute_dtype,
                use_kv_int8=False,
            )
        else:
            self._mode = "paged_cache"
            total_tokens = memory.total_memory_tokens
            emb_bank = EmbeddingBank(
                initial_capacity=total_tokens,
                embedding_dim=memory.embed_dim,
                device=self._device,
                dtype=memory.config.embedding_dtype,
                norm_eps=norm_eps,
            )
            self._paged_embedding_bank = emb_bank
            vct_projector = KVProjector(
                (exporter.exporter_spec(compute_dtype=self._compute_dtype),),
                norm_eps=norm_eps,
                compute_dtype=self._compute_dtype,
            )
            num_blocks = max(1, (emb_bank.capacity + sparse_block_size - 1) // sparse_block_size)
            item_bytes = (
                2
                * sparse_block_size
                * exporter.head_dim
                * torch.empty((), dtype=self._compute_dtype).element_size()
            )
            vct_all_resident = exporter.num_heads * num_blocks * item_bytes
            vct_budget = resolve_cache_budget(
                configured_bytes=memory.config.vct_cache_bytes,
                reserve_bytes=memory.config.cache_reserve_bytes,
                device=self._device,
                all_resident_bytes=vct_all_resident,
            )
            self.vct_cache = ProjectedKVCache(
                emb_bank,
                vct_projector,
                block_size=sparse_block_size,
                budget_bytes=vct_budget,
                policy=memory.config.cache_policy,
                half_life_steps=memory.config.half_life_steps,
                compute_representatives=False,
            )

        self.sync(memory)

    @torch.no_grad()
    def sync(self, memory: SceneMemory) -> None:
        """Lazily populate or incrementally append newly extended views from ``memory``."""
        target_views = memory.num_views
        target_tokens = memory.total_memory_tokens
        if target_views == self._num_views and target_tokens == self._num_tokens:
            return
        if target_views < self._num_views or target_tokens < self._num_tokens:
            raise RuntimeError("SceneMemory shrunk unexpectedly; recreate _VCTBankState.")

        if self._mode == "eager":
            raw_new = memory.memory_tokens_slice(self._num_tokens, target_tokens).to(
                self._device, non_blocking=True
            )
            new_k, new_v = self._exporter(
                raw_new, compute_dtype=self._compute_dtype, is_standardized=False
            )
            if self._eager_k is None or self._eager_v is None:
                self._eager_k = new_k
                self._eager_v = new_v
            else:
                self._eager_k = torch.cat((self._eager_k, new_k), dim=0)
                self._eager_v = torch.cat((self._eager_v, new_v), dim=0)
        elif self._mode == "shared_bank":
            assert self.vct_bank is not None
            if self._num_views == 0:
                self.vct_bank.populate_from_slice_fn(
                    memory.memory_tokens_slice,
                    num_views=target_views,
                    tokens_per_view=self._tokens_per_view,
                    patches_per_view=self._patches_per_view,
                    chunk_views=self._chunk_views,
                )
            else:
                self.vct_bank.append_from_slice_fn(
                    memory.memory_tokens_slice,
                    num_new_views=target_views - self._num_views,
                    source_token_offset=self._num_tokens,
                    chunk_views=self._chunk_views,
                )
        else:
            assert self._paged_embedding_bank is not None and self.vct_cache is not None
            step = 16_384
            for start in range(self._num_tokens, target_tokens, step):
                stop = min(start + step, target_tokens)
                self._paged_embedding_bank.append(memory.memory_tokens_slice(start, stop))
            self.vct_cache.refresh()

        self._num_views = target_views
        self._num_tokens = target_tokens

    def begin_decode(
        self,
        *,
        category: str = "geometry",
        view_indices: Sequence[int] | None = None,
    ) -> None:
        if self._mode == "shared_bank":
            assert self.vct_bank is not None
            self.vct_bank.begin_decode(category=category, view_indices=view_indices)
        elif self._mode == "paged_cache":
            assert self.vct_cache is not None
            self.vct_cache.begin_step()

    def end_decode(self) -> None:
        if self._mode == "paged_cache":
            assert self.vct_cache is not None
            self.vct_cache.end_step()

    @torch.no_grad()
    def read(self, query: Tensor, softmax_scale: float) -> Tensor:
        if self._mode == "eager":
            assert self._eager_k is not None and self._eager_v is not None
            return dense_attention(
                query.unsqueeze(0),
                self._eager_k.unsqueeze(0),
                self._eager_v.unsqueeze(0),
                scale=softmax_scale,
            )[0]
        if self._mode == "shared_bank":
            assert self.vct_bank is not None
            return self.vct_bank.read(query, softmax_scale)
        assert self.vct_cache is not None
        return attend_cached_kv(
            self.vct_cache,
            0,
            query,
            None,
            None,
            topk=1,
            use_sparse=False,
            query_chunk_tokens=self._query_chunk_tokens,
            scale=softmax_scale,
        )

    @property
    def active_bank(self) -> SharedVCTMemoryBank | ProjectedKVCache | tuple[Tensor, Tensor]:
        if self._mode == "shared_bank":
            assert self.vct_bank is not None
            return self.vct_bank
        if self._mode == "paged_cache":
            assert self.vct_cache is not None
            return self.vct_cache
        assert self._eager_k is not None and self._eager_v is not None
        return (self._eager_k, self._eager_v)

    def statistics(self) -> dict[str, Any]:
        if self._mode == "shared_bank" and self.vct_bank is not None:
            storage_bytes = int(self.vct_bank.storage_bytes())
            return {
                "vct_tokens": int(self.vct_bank.num_tokens),
                "vct_cache_capacity": 0,
                "vct_storage_bytes": storage_bytes,
                "vct_storage_mib": storage_bytes / (1 << 20),
                "vct_reads": dict(self.vct_bank.read_counts),
                "use_kv_int8": bool(self.vct_bank.use_kv_int8),
            }
        if self._mode == "paged_cache" and self.vct_cache is not None:
            storage_bytes = int(self.vct_cache.capacity * self.vct_cache.item_bytes)
            return {
                "vct_tokens": int(self.vct_cache.num_tokens),
                "vct_cache_capacity": int(self.vct_cache.capacity),
                "vct_storage_bytes": storage_bytes,
                "vct_storage_mib": storage_bytes / (1 << 20),
                "vct_reads": {},
                "use_kv_int8": False,
            }
        storage_bytes = 0
        if self._eager_k is not None and self._eager_v is not None:
            storage_bytes = (
                self._eager_k.numel() * self._eager_k.element_size()
                + self._eager_v.numel() * self._eager_v.element_size()
            )
        return {
            "vct_tokens": self._num_tokens,
            "vct_cache_capacity": 0,
            "vct_storage_bytes": storage_bytes,
            "vct_storage_mib": storage_bytes / (1 << 20),
            "vct_reads": {},
            "use_kv_int8": False,
        }

    def clear(self) -> None:
        if self.vct_bank is not None:
            self.vct_bank.clear()
        self.vct_bank = None
        self.vct_cache = None
        self._paged_embedding_bank = None
        self._eager_k = None
        self._eager_v = None
        self._num_views = 0
        self._num_tokens = 0


# ---------------------------------------------------------------------------
# Decoupled GeometryDecoder
# ---------------------------------------------------------------------------


class GeometryDecoder:
    """Decoupled 3D geometry decoder owning ``vct_kv_exporter`` + pointmap/pose/scale heads.

    Lazily projects consolidated raw AAT tokens from :class:`SceneMemory` through its own
    ``vct_kv_exporter`` into an append-only VCT bank cached on ``memory`` (released
    automatically on ``memory.close()`` or on demand via :meth:`free_cache`).
    """

    def __init__(
        self,
        pointmap_decoder: PointmapDecoder,
        pose_decoder: PoseDecoder,
        scale_decoder: ScaleDecoder,
        vct_kv_exporter: VCTKVExporter,
        *,
        config: MemorConfig | None = None,
    ) -> None:
        self.vct_kv_exporter = vct_kv_exporter
        self.pointmap_decoder = pointmap_decoder
        self.pose_decoder = pose_decoder
        self.scale_decoder = scale_decoder
        self.config = config
        self._sky_segmenters: dict[str, SkySegmenter] = {}

    @classmethod
    def from_config(cls, config: MemorConfig | None = None) -> GeometryDecoder:
        """Instantiate an uninitialized :class:`GeometryDecoder` from ``config``."""
        cfg = config or MemorConfig()
        return cls(
            PointmapDecoder(cfg),
            PoseDecoder(cfg),
            ScaleDecoder(cfg),
            VCTKVExporter(cfg),
            config=cfg,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        pointmap_head: PointmapHeadChoice | None = None,
        model_config: MemorConfig | Mapping[str, Any] | None = None,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> GeometryDecoder:
        """Load ONLY ``vct_kv_exporter.*`` + geometry head tensors from a Memor checkpoint.

        Args:
            checkpoint_path: Path to a Memor ``.safetensors`` file or model directory.
            pointmap_head: Which pointmap head to load when the checkpoint bundles multiple
                heads: ``None`` (default: DPT / ``'mogev2_conv'`` when present, otherwise
                ``'linear'``), ``'dpt'`` (alias for ``'mogev2_conv'``), or ``'linear'``.
                Only the selected head's tensors are read from disk via ``safe_open``.
        """
        requested_head = normalize_pointmap_head(pointmap_head)
        ckpt = Path(checkpoint_path).expanduser().resolve()
        if ckpt.is_dir():
            ckpt = ckpt / DEFAULT_CHECKPOINT_FILENAME
        if not ckpt.is_file():
            raise FileNotFoundError(f"Geometry checkpoint path does not exist: {ckpt}.")

        try:
            with (
                torch.inference_mode(False),
                safe_open(str(ckpt), framework="pt", device="cpu") as handle,
            ):
                all_keys = handle.keys()
                geom_keys = [k for k in all_keys if k.startswith(_GEOMETRY_PREFIXES)]
                if not geom_keys:
                    raise ValueError(f"{ckpt} does not contain any core geometry decoder tensors.")

                has_dpt = any(k.startswith("pointmap_decoder.head.neck.") for k in geom_keys)
                has_bundled_linear = (
                    "pointmap_decoder.linear_head.weight" in geom_keys
                    and "pointmap_decoder.linear_head.bias" in geom_keys
                )
                has_primary_linear = (
                    "pointmap_decoder.head.weight" in geom_keys
                    and "pointmap_decoder.head.bias" in geom_keys
                )
                has_linear = has_bundled_linear or has_primary_linear

                if requested_head == "mogev2_conv":
                    if not has_dpt:
                        raise ValueError(
                            f"{ckpt} does not contain a DPT ('mogev2_conv') pointmap head "
                            f"(available: {'linear' if has_linear else 'none'})."
                        )
                    selected_head: PointmapHeadType = "mogev2_conv"
                elif requested_head == "linear":
                    if not has_linear:
                        raise ValueError(
                            f"{ckpt} does not contain a 'linear' pointmap head "
                            f"(available: {'dpt' if has_dpt else 'none'})."
                        )
                    selected_head = "linear"
                else:
                    # Default to DPT when present in the package, else fall back to linear.
                    selected_head = "mogev2_conv" if has_dpt else "linear"

                if model_config is None:
                    sibling = ckpt.parent / DEFAULT_CONFIG_FILENAME
                    if sibling.is_file():
                        cfg_model = MemorConfig.from_dict(_load_config_json(sibling))
                    else:
                        cfg_model = MemorConfig(pointmap_head_type=selected_head)
                elif isinstance(model_config, MemorConfig):
                    cfg_model = model_config
                else:
                    cfg_model = MemorConfig.from_dict(model_config)
                if cfg_model.pointmap_head_type != selected_head:
                    cfg_model = replace(cfg_model, pointmap_head_type=selected_head)

                state_dict: dict[str, Tensor] = {}
                for key in geom_keys:
                    if key.startswith("pointmap_decoder.linear_head."):
                        if selected_head == "linear" and has_bundled_linear:
                            mapped = key.replace(
                                "pointmap_decoder.linear_head.", "pointmap_decoder.head.", 1
                            )
                            state_dict[mapped] = handle.get_tensor(key)
                        continue
                    if key.startswith("pointmap_decoder.head."):
                        if selected_head == "mogev2_conv" or not has_bundled_linear:
                            state_dict[key] = handle.get_tensor(key)
                        continue
                    state_dict[key] = handle.get_tensor(key)
        except SafetensorError as error:
            raise ValueError(f"{ckpt} is not a valid Memor .safetensors checkpoint.") from error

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
            label="Geometry",
        )

        with torch.device("meta"):
            vct_exp = VCTKVExporter(cfg_model)
            pm_dec = PointmapDecoder(cfg_model)
            pose_dec = PoseDecoder(cfg_model)
            scale_dec = ScaleDecoder(cfg_model)

        for proj_name in ("projk", "projv"):
            bias_key = f"vct_kv_exporter.{proj_name}.bias"
            proj = getattr(vct_exp, proj_name)
            if bias_key in state_dict and proj.bias is None:
                proj.bias = nn.Parameter(
                    torch.empty_like(state_dict[bias_key], device="meta"),
                    requires_grad=False,
                )
                vct_exp.norm_folded = True

        for module, prefix in (
            (vct_exp, "vct_kv_exporter."),
            (pm_dec, "pointmap_decoder."),
            (pose_dec, "pose_decoder."),
            (scale_dec, "scale_decoder."),
        ):
            sub = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
            module.load_state_dict(sub, strict=True, assign=True)
            module.eval().requires_grad_(False)

        for mod in (pm_dec, pose_dec, scale_dec):
            if all(
                bool((block.ls2.gamma == 1.0).all())
                and bool((block.ls3.gamma == 1.0).all())
                and (not block.with_self_attention or bool((block.ls1.gamma == 1.0).all()))
                for block in mod.blocks
            ):
                mod.layer_scale_folded = True

        decoder = cls(pm_dec, pose_dec, scale_dec, vct_exp, config=cfg_model)
        if should_fold:
            decoder.fold_weights_()
        if reduced_dtype is not None:
            decoder.store_weights_in_compute_dtype_(reduced_dtype)
        decoder.to(target_device)
        if should_quantize:
            decoder.quantize_w8a16_()
        return decoder

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        pointmap_head: PointmapHeadChoice | None = None,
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
    ) -> GeometryDecoder:
        """Load :class:`GeometryDecoder` from Hugging Face Hub or a local directory/checkpoint."""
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
            pointmap_head=pointmap_head,
            model_config=merged,
            config=config,
            device=device,
            backend=backend,
            quantize=quantize,
            compute_dtype=compute_dtype,
            fold_weights=fold_weights,
            store_weights_in_compute_dtype=store_weights_in_compute_dtype,
        )

    @property
    def pointmap_head_type(self) -> PointmapHeadType:
        """Active pointmap head type: ``'mogev2_conv'`` (DPT) or ``'linear'``."""
        return self.pointmap_decoder.head_type

    @property
    def is_dpt(self) -> bool:
        """Whether this decoder is using the DPT (``mogev2_conv``) pointmap head."""
        return self.pointmap_decoder.head_type == "mogev2_conv"

    def _submodules(self) -> tuple[nn.Module, ...]:
        return (
            self.vct_kv_exporter,
            self.pointmap_decoder,
            self.pose_decoder,
            self.scale_decoder,
        )

    @property
    def device(self) -> torch.device:
        return next(self.pose_decoder.parameters()).device

    def to(self, device: str | torch.device) -> GeometryDecoder:
        """Move VCT exporter and geometry head modules to ``device`` in place."""
        for mod in self._submodules():
            mod.to(device)
        return self

    def eval(self) -> GeometryDecoder:
        for mod in self._submodules():
            mod.eval()
        return self

    def requires_grad_(self, requires_grad: bool = True) -> GeometryDecoder:
        for mod in self._submodules():
            mod.requires_grad_(requires_grad)
        return self

    def state_dict(self) -> dict[str, Tensor]:
        """Return prefixed state dict matching ``model.safetensors`` geometry keys."""
        out: dict[str, Tensor] = {}
        for prefix, mod in (
            ("vct_kv_exporter.", self.vct_kv_exporter),
            ("pointmap_decoder.", self.pointmap_decoder),
            ("pose_decoder.", self.pose_decoder),
            ("scale_decoder.", self.scale_decoder),
        ):
            for key, value in mod.state_dict().items():
                out[f"{prefix}{key}"] = value
        return out

    def load_state_dict(
        self,
        state_dict: Mapping[str, Tensor],
        *,
        strict: bool = True,
    ) -> nn.modules.module._IncompatibleKeys:
        """Load prefixed geometry weights into the 4 owned submodules."""
        missing: list[str] = []
        unexpected: list[str] = []
        prefixes = (
            ("vct_kv_exporter.", self.vct_kv_exporter),
            ("pointmap_decoder.", self.pointmap_decoder),
            ("pose_decoder.", self.pose_decoder),
            ("scale_decoder.", self.scale_decoder),
        )
        known_prefixes = tuple(p for p, _ in prefixes)
        for k in state_dict:
            if not k.startswith(known_prefixes):
                unexpected.append(k)
        if strict and unexpected:
            raise RuntimeError(f"Unexpected key(s) in GeometryDecoder state_dict: {unexpected}")
        for prefix, mod in prefixes:
            sub = {k.removeprefix(prefix): v for k, v in state_dict.items() if k.startswith(prefix)}
            res = mod.load_state_dict(sub, strict=strict)
            missing.extend(f"{prefix}{k}" for k in res.missing_keys)
            unexpected.extend(f"{prefix}{k}" for k in res.unexpected_keys)
        return nn.modules.module._IncompatibleKeys(missing_keys=missing, unexpected_keys=unexpected)

    def fold_weights_(self) -> int:
        """Fold LayerScale gains and ``vct_kv_exporter.norm_y`` affine into FP32 weights."""
        folded = fold_vct_decoder_layer_scales(self)  # type: ignore[arg-type]
        folded += fold_vct_exporter_norm(self.vct_kv_exporter)
        return folded

    def store_weights_in_compute_dtype_(self, compute_dtype: torch.dtype) -> None:
        """Store 2-D transformer/exporter projection weights in ``compute_dtype`` (BF16/FP16)."""
        self.eval()
        for mod in self._submodules():
            cast_inference_weights(mod, compute_dtype)

    def quantize_w8a16_(self) -> QuantizedWeightReport:
        """Quantize 2-D transformer/exporter projection weights to W8A16 in place."""
        self.eval()
        num_tensors = 0
        num_elements = 0
        bytes_saved = 0
        for mod in self._submodules():
            rep = quantize_model_weights(mod)
            num_tensors += rep.num_tensors
            num_elements += rep.num_elements
            bytes_saved += rep.bytes_saved
        return QuantizedWeightReport(
            num_tensors=num_tensors,
            num_elements=num_elements,
            bytes_saved=bytes_saved,
        )

    @property
    def is_quantized(self) -> bool:
        return any(has_w8a16_weights(mod) for mod in self._submodules())

    # ------------------------------------------------------------------
    # Cache keys & lazy VCT bank lifecycle
    # ------------------------------------------------------------------

    @property
    def _vct_cache_key(self) -> tuple[str, int]:
        return ("memor.geometry.vct_bank", id(self.vct_kv_exporter))

    @property
    def _scale_cache_key(self) -> tuple[str, int]:
        return (METRIC_SCALE_CACHE_KEY, id(self.scale_decoder))

    @property
    def _poses_cache_key(self) -> tuple[str, int]:
        return ("memor.geometry.poses_uptoscale", id(self.pose_decoder))

    def _prepare_weights_for_memory(self, memory: SceneMemory) -> None:
        uses_w8a16, _ = memory.config.resolve_quantization(memory.backend)
        if memory.backend in ACCELERATED_BACKENDS and not self.is_quantized:
            non_fp32 = any(
                p.is_floating_point() and p.dtype != torch.float32
                for mod in self._submodules()
                for p in mod.parameters()
            )
            if not non_fp32:
                self.eval()
                self.fold_weights_()
        if uses_w8a16 and not self.is_quantized:
            self.quantize_w8a16_()

    def _ensure_vct_state(self, memory: SceneMemory) -> _VCTBankState:
        self._prepare_weights_for_memory(memory)
        state: _VCTBankState | None = memory.get_cached(self._vct_cache_key)
        if state is None:
            sparse_block_size = self.config.sparse_block_size if self.config is not None else 64
            norm_eps = self.config.norm_eps if self.config is not None else 1e-5
            state = _VCTBankState(
                exporter=self.vct_kv_exporter,
                memory=memory,
                sparse_block_size=sparse_block_size,
                norm_eps=norm_eps,
            )
            memory.set_cached(self._vct_cache_key, state, clear_on_extend=False)
        else:
            state.sync(memory)
        return state

    def get_vct_bank(
        self, memory: SceneMemory
    ) -> SharedVCTMemoryBank | ProjectedKVCache | tuple[Tensor, Tensor]:
        """Lazily build/sync and return this decoder's projected VCT bank for ``memory``."""
        return self._ensure_vct_state(memory).active_bank

    @contextmanager
    def vct_kv_session(
        self,
        memory: SceneMemory,
        *,
        category: str = "geometry",
        view_indices: Sequence[int] | None = None,
    ) -> Iterator[KVReadFn]:
        """Open a VCT decode scope yielding a ``kv_read(query, softmax_scale)`` callable."""
        state = self._ensure_vct_state(memory)
        state.begin_decode(category=category, view_indices=view_indices)
        try:
            yield state.read
        finally:
            state.end_decode()

    def vct_stats(self, memory: SceneMemory) -> dict[str, Any]:
        """Return VCT bank statistics for ``memory`` (empty counts before first VCT projection)."""
        state: _VCTBankState | None = memory.get_cached(self._vct_cache_key)
        if state is None:
            return {
                "vct_tokens": 0,
                "vct_cache_capacity": 0,
                "vct_storage_bytes": 0,
                "vct_storage_mib": 0.0,
                "vct_reads": {"dense": 0, "asap3r": 0},
                "use_kv_int8": False,
            }
        return state.statistics()

    def free_cache(self, memory: SceneMemory) -> None:
        """Release this decoder's VCT bank and cached scale/poses from ``memory``."""
        memory.clear_cached(self._vct_cache_key)
        memory.clear_cached(self._scale_cache_key)
        memory.clear_cached(self._poses_cache_key)
        if memory.device.type != "cpu":
            from memor._device import device_empty_cache

            device_empty_cache(memory.device)

    def _get_poses_cache(self, memory: SceneMemory) -> dict[int, Tensor]:
        cache: dict[int, Tensor] | None = memory.get_cached(self._poses_cache_key)
        if cache is None:
            cache = {}
            memory.set_cached(self._poses_cache_key, cache)
        return cache

    # ------------------------------------------------------------------
    # Geometry decode methods (scale, poses, pointmaps, coordinate transforms)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def scale(self, memory: SceneMemory) -> Tensor:
        """Return the scalar FP32 metric scale factor (read-through cached until ``extend()``)."""
        cached: Tensor | None = memory.get_cached(self._scale_cache_key)
        if cached is not None:
            return cached
        with self.vct_kv_session(memory, category="scale", view_indices=None) as kv_read:
            scale = self.scale_decoder(kv_read, compute_dtype=memory.compute_dtype)
        scale_f32 = scale.float().reshape(())
        memory.set_cached(self._scale_cache_key, scale_f32)
        memory.set_cached(METRIC_SCALE_CACHE_KEY, scale_f32)
        return scale_f32

    @torch.no_grad()
    def decode_scale(self, memory: SceneMemory) -> ScalePrediction:
        """Decode the scalar per-scene metric scale factor (read-through cached)."""
        return ScalePrediction(scale=self.scale(memory))

    @torch.no_grad()
    def _decode_poses_for_indices(
        self,
        memory: SceneMemory,
        indices: list[int],
        *,
        effective_scale: Tensor | None,
        metric: bool,
        relative_to_first_view: bool,
        step: int,
    ) -> PosePrediction:
        poses_cache = self._get_poses_cache(memory)
        missing_views = [idx for idx in dict.fromkeys(indices) if idx not in poses_cache]
        need_view0_decode = (
            relative_to_first_view and 0 not in poses_cache and 0 not in missing_views
        )

        for start in range(0, len(missing_views), step):
            chunk_idx = missing_views[start : start + step]
            with self.vct_kv_session(memory, category="poses", view_indices=chunk_idx) as kv_read:
                chunk = memory.load_query_features(chunk_idx)
                decoded = self.pose_decoder(
                    chunk, kv_read, compute_dtype=memory.compute_dtype
                ).float()
                for local_pos, view_id in enumerate(chunk_idx):
                    poses_cache[view_id] = decoded[local_pos].detach().clone()

        if need_view0_decode:
            with self.vct_kv_session(memory, category="poses", view_indices=[0]) as kv_read:
                view0_feat = memory.load_query_features([0])
                view0_raw = self.pose_decoder(
                    view0_feat, kv_read, compute_dtype=memory.compute_dtype
                )
                poses_cache[0] = view0_raw[0].detach().float().clone()

        raw_poses_7d = torch.stack([poses_cache[idx] for idx in indices], dim=0).float()

        with torch.autocast(device_type=memory.device.type, enabled=False):
            scaled_poses = raw_poses_7d.clone()
            if effective_scale is not None:
                scaled_poses[:, :3] = scaled_poses[:, :3] * effective_scale
            c2w = pose_7d_to_matrix(scaled_poses)
            if relative_to_first_view:
                anchor_7d = poses_cache[0].unsqueeze(0).clone()
                if effective_scale is not None:
                    anchor_7d[:, :3] = anchor_7d[:, :3] * effective_scale
                anchor_c2w = pose_7d_to_matrix(anchor_7d)
                first_view_to_memor = anchor_c2w[0].contiguous()
                c2w = closed_form_pose_inverse(anchor_c2w) @ c2w
                translation = c2w[:, :3, 3].contiguous()
                quaternion = rotation_matrix_to_quaternion(c2w[:, :3, :3]).contiguous()
            else:
                first_view_to_memor = torch.eye(4, device=memory.device, dtype=torch.float32)
                translation = scaled_poses[:, :3].contiguous()
                quaternion = scaled_poses[:, 3:].contiguous()

        return PosePrediction(
            camera_to_world=c2w,
            translation=translation,
            quaternion=quaternion,
            scale=effective_scale,
            metric=metric,
            relative_to_first_view=relative_to_first_view,
            first_view_to_memor=first_view_to_memor,
        )

    @torch.no_grad()
    def _decode_pointmaps_for_indices(
        self,
        memory: SceneMemory,
        indices: list[int],
        *,
        effective_scale: Tensor | None,
        step: int,
    ) -> Tensor:
        pts_chunks: list[Tensor] = []
        for start in range(0, len(indices), step):
            chunk_idx = indices[start : start + step]
            with self.vct_kv_session(
                memory, category="geometry", view_indices=chunk_idx
            ) as kv_read:
                chunk = memory.load_query_features(chunk_idx)
                local_pts = self.pointmap_decoder(
                    chunk, kv_read, compute_dtype=memory.compute_dtype
                )
                pts_chunks.append(local_pts)

        with torch.autocast(device_type=memory.device.type, enabled=False):
            local_points = torch.cat(pts_chunks, dim=0).float()
            pts_chunks.clear()
            if effective_scale is not None:
                local_points.mul_(effective_scale)
        return local_points

    def _get_sky_segmenter(self, sky_model_path: str | Path | None) -> SkySegmenter:
        key = str(Path(sky_model_path).expanduser().resolve()) if sky_model_path else "__default__"
        seg = self._sky_segmenters.get(key)
        if seg is None:
            seg = SkySegmenter(sky_model_path)
            self._sky_segmenters[key] = seg
        return seg

    def _compute_non_sky_mask(
        self,
        memory: SceneMemory,
        indices: list[int],
        *,
        images: Tensor | np.ndarray | None,
        sky_model_path: str | Path | None,
    ) -> Tensor:
        seg = self._get_sky_segmenter(sky_model_path)
        if images is not None:
            arr = images.detach().cpu() if isinstance(images, Tensor) else torch.as_tensor(images)
            if arr.ndim != 4 or arr.shape[1] != 3:
                raise ValueError(
                    f"images for filter_sky must have shape (V, 3, H, W), got {tuple(arr.shape)}."
                )
            if arr.shape[0] == len(indices):
                selected = arr
            elif arr.shape[0] == memory.num_views:
                selected = arr.index_select(0, torch.tensor(indices, dtype=torch.long))
            else:
                raise ValueError(
                    f"images view count ({arr.shape[0]}) must match len(view_indices) "
                    f"({len(indices)}) or memory.num_views ({memory.num_views})."
                )
            non_sky_np = seg.non_sky_masks(selected)
            return torch.from_numpy(non_sky_np).to(device=memory.device, dtype=torch.bool)

        cache_key = ("memor.geometry.non_sky_masks", str(seg.model_path))
        sky_cache: dict[int, np.ndarray] | None = memory.get_cached(cache_key)
        if sky_cache is None:
            sky_cache = {}
            memory.set_cached(cache_key, sky_cache, clear_on_extend=False)

        missing = [idx for idx in dict.fromkeys(indices) if idx not in sky_cache]
        if missing:
            view_imgs = memory.load_view_images(missing)
            if view_imgs is None:
                raise ValueError(
                    "filter_sky=True requires RGB images, but this SceneMemory has no stored "
                    "view images. Pass `images=` to GeometryDecoder.decode(...)."
                )
            computed = seg.non_sky_masks(view_imgs)
            for local_pos, view_id in enumerate(missing):
                sky_cache[view_id] = computed[local_pos]

        stacked = np.stack([sky_cache[idx] for idx in indices], axis=0)
        return torch.from_numpy(stacked).to(device=memory.device, dtype=torch.bool)

    @torch.no_grad()
    def view0_anchor_c2w(
        self,
        memory: SceneMemory,
        *,
        effective_scale: Tensor | None = None,
    ) -> Tensor:
        """Return view 0's native ``(4, 4)`` c2w matrix (cached on ``memory`` until extend)."""
        poses_cache = self._get_poses_cache(memory)
        if 0 not in poses_cache:
            with self.vct_kv_session(memory, category="poses", view_indices=[0]) as kv_read:
                view0_feat = memory.load_query_features([0])
                view0_raw = self.pose_decoder(
                    view0_feat, kv_read, compute_dtype=memory.compute_dtype
                )
                poses_cache[0] = view0_raw[0].detach().float().clone()
        with torch.autocast(device_type=memory.device.type, enabled=False):
            anchor_7d = poses_cache[0].unsqueeze(0).clone()
            if effective_scale is not None:
                anchor_7d[:, :3] = anchor_7d[:, :3] * effective_scale
            return pose_7d_to_matrix(anchor_7d)[0]

    @torch.no_grad()
    def decode_poses(
        self,
        memory: SceneMemory,
        view_indices: Sequence[int] | Tensor | None = None,
        *,
        metric: bool = True,
        relative_to_first_view: bool = True,
        chunk_views: int | None = None,
    ) -> PosePrediction:
        """Decode camera-to-world poses for all or selected stored views."""
        indices = memory.resolve_view_indices(view_indices)
        step = memory.resolve_chunk_views(chunk_views)
        effective_scale = self.scale(memory) if metric else None
        return self._decode_poses_for_indices(
            memory,
            indices,
            effective_scale=effective_scale,
            metric=metric,
            relative_to_first_view=relative_to_first_view,
            step=step,
        )

    @torch.no_grad()
    def decode(
        self,
        memory: SceneMemory,
        view_indices: Sequence[int] | Tensor | None = None,
        *,
        metric: bool = True,
        relative_to_first_view: bool = True,
        chunk_views: int | None = None,
        filter_edges: bool = False,
        edge_normal_tol: float = 5.0,
        edge_depth_rtol: float = 0.03,
        filter_sky: bool = False,
        sky_model_path: str | Path | None = None,
        images: Tensor | np.ndarray | None = None,
        filter_consistency: bool = False,
        consistency_percentile: float = 10.0,
        consistency_threshold: float | None = None,
        consistency_abs_thresh: float = 0.02,
        consistency_rel_thresh: float = 0.02,
    ) -> GeometryPrediction:
        """Decode full 3D geometry (poses, camera/world pointmaps, and requested validity mask).

        ``GeometryPrediction.mask`` is a ``(V, H, W)`` boolean mask built from finite
        positive-depth pixels intersected with any requested optional filters:

        - ``filter_sky``: VGGT-Omega / LoopMap sky segmentation (``skyseg.onnx``).
        - ``filter_consistency``: MapAnything-style multi-view depth consistency confidence
          (populates ``GeometryPrediction.confidence`` in ``[0, 1]``).
        - ``filter_edges``: depth + surface-normal discontinuity edge filter
          (:func:`memor.utils.edges.non_edge_masks`).
        """
        indices = memory.resolve_view_indices(view_indices)
        step = memory.resolve_chunk_views(chunk_views)
        effective_scale = self.scale(memory) if metric else None
        poses = self._decode_poses_for_indices(
            memory,
            indices,
            effective_scale=effective_scale,
            metric=metric,
            relative_to_first_view=relative_to_first_view,
            step=step,
        )
        local_points = self._decode_pointmaps_for_indices(
            memory,
            indices,
            effective_scale=effective_scale,
            step=step,
        )
        with torch.autocast(device_type=memory.device.type, enabled=False):
            world_points = transform_points(local_points, poses.camera_to_world)
            depth = local_points[..., 2].float()
            valid_mask = (
                torch.isfinite(world_points).all(dim=-1)
                & torch.isfinite(local_points).all(dim=-1)
                & (depth > 0.0)
            )

            if filter_sky:
                non_sky = self._compute_non_sky_mask(
                    memory,
                    indices,
                    images=images,
                    sky_model_path=sky_model_path,
                )
                valid_mask = valid_mask & non_sky

            confidence: Tensor | None = None
            if filter_consistency:
                ray_dirs = F.normalize(local_points.float(), dim=-1, eps=1e-6)
                intrinsics = recover_pinhole_intrinsics_from_ray_directions(ray_dirs)
                confidence = compute_multiview_depth_confidence(
                    world_points,
                    depth,
                    intrinsics,
                    poses.camera_to_world,
                    depth_assoc_abs_thresh=consistency_abs_thresh,
                    depth_assoc_rel_thresh=consistency_rel_thresh,
                    valid_mask=valid_mask,
                )
                cons_mask = consistency_mask_from_confidence(
                    confidence,
                    valid_mask=valid_mask,
                    percentile=consistency_percentile,
                    threshold=consistency_threshold,
                )
                valid_mask = valid_mask & cons_mask

            if filter_edges:
                edge_keep_np = non_edge_masks(
                    world_points.detach().cpu().numpy(),
                    poses.camera_to_world.detach().cpu().numpy(),
                    normal_tol=edge_normal_tol,
                    depth_rtol=edge_depth_rtol,
                )
                edge_keep = torch.from_numpy(edge_keep_np).to(
                    device=memory.device, dtype=torch.bool
                )
                valid_mask = valid_mask & edge_keep

        return GeometryPrediction(
            camera_to_world=poses.camera_to_world,
            local_points=local_points,
            points=world_points,
            mask=valid_mask,
            scale=effective_scale,
            metric=metric,
            relative_to_first_view=relative_to_first_view,
            first_view_to_memor=poses.first_view_to_memor,
            confidence=confidence,
        )

    @torch.no_grad()
    def first_view_to_memor(
        self,
        memory: SceneMemory,
        *,
        metric: bool = True,
    ) -> Tensor:
        """Return the ``(4, 4)`` FP32 c2w transform mapping view-0 coordinates into Memor world.

        For any point ``p_v0`` or OpenCV c2w camera pose ``T_cam_to_v0`` expressed in Memor's
        default view-0 frame (``relative_to_first_view=True``):

        - ``p_memor = first_view_to_memor @ p_v0``
        - ``T_cam_to_memor = first_view_to_memor @ T_cam_to_v0``
        """
        effective_scale = self.scale(memory) if metric else None
        return self.view0_anchor_c2w(memory, effective_scale=effective_scale)

    @torch.no_grad()
    def to_memor_coordinate(
        self,
        memory: SceneMemory,
        value: Any,
        *,
        metric: bool = True,
        relative_to_first_view: bool = True,
    ) -> Any:
        """Convert points, SE(3) / 7D poses, or predictions into Memor's internal metric gauge."""
        if callable(getattr(value, "to_memor_coordinate", None)) and hasattr(value, "metric"):
            scale_arg = None if value.metric else self.scale(memory)
            return value.to_memor_coordinate(scale=scale_arg)

        arr = (
            value.detach().to(device=memory.device, dtype=torch.float32)
            if isinstance(value, Tensor)
            else torch.as_tensor(np.asarray(value, dtype=np.float32), device=memory.device)
        )
        scale_factor = None if metric else self.scale(memory)
        anchor = (
            self.view0_anchor_c2w(memory, effective_scale=self.scale(memory))
            if relative_to_first_view
            else None
        )
        with torch.autocast(device_type=memory.device.type, enabled=False):
            if (arr.ndim >= 2 and arr.shape[-2:] == (4, 4)) or (
                arr.ndim >= 1 and arr.shape[-1] == 7
            ):
                tf = (
                    anchor
                    if anchor is not None
                    else torch.eye(4, device=memory.device, dtype=torch.float32)
                )
                return convert_camera_pose_frame(
                    arr,
                    tf,
                    scale=1.0 if scale_factor is None else scale_factor,
                )
            if arr.ndim >= 1 and arr.shape[-1] == 3:
                pts_out = arr if scale_factor is None else arr * scale_factor
                if anchor is not None:
                    pts_out = _transform_points_se3(pts_out, anchor)
                return pts_out
        raise ValueError(
            "to_memor_coordinate expects a GeometryPrediction, PosePrediction, "
            "NavigationPrediction, (..., 3) points, (..., 4, 4) SE(3) poses, or "
            f"(..., 7) [t, q_xyzw] poses, got shape {tuple(arr.shape)}."
        )

    @torch.no_grad()
    def from_memor_coordinate(
        self,
        memory: SceneMemory,
        value: Any,
        *,
        metric: bool = True,
        relative_to_first_view: bool = True,
    ) -> Any:
        """Convert Memor internal metric points, poses, or predictions into view-0 coordinates."""
        if isinstance(value, PosePrediction):
            if value.relative_to_first_view == relative_to_first_view and value.metric == metric:
                return value
            c2w = value.camera_to_world
            if value.relative_to_first_view or not value.metric:
                c2w = self.to_memor_coordinate(
                    memory,
                    c2w,
                    metric=value.metric,
                    relative_to_first_view=value.relative_to_first_view,
                )
            out_c2w = self.from_memor_coordinate(
                memory, c2w, metric=metric, relative_to_first_view=relative_to_first_view
            )
            eff_scale = self.scale(memory) if metric else None
            pose_7d = pose_matrix_to_7d(out_c2w)
            return PosePrediction(
                camera_to_world=out_c2w,
                translation=pose_7d[..., :3],
                quaternion=pose_7d[..., 3:],
                scale=eff_scale,
                metric=metric,
                relative_to_first_view=relative_to_first_view,
                first_view_to_memor=self.first_view_to_memor(memory, metric=metric),
            )
        if isinstance(value, GeometryPrediction):
            if value.relative_to_first_view == relative_to_first_view and value.metric == metric:
                return value
            c2w = value.camera_to_world
            pts = value.points
            local_pts = value.local_points
            if value.relative_to_first_view or not value.metric:
                memor_geom = value.to_memor_coordinate(
                    scale=None if value.metric else self.scale(memory)
                )
                c2w, pts, local_pts = (
                    memor_geom.camera_to_world,
                    memor_geom.points,
                    memor_geom.local_points,
                )
            out_c2w = self.from_memor_coordinate(
                memory, c2w, metric=metric, relative_to_first_view=relative_to_first_view
            )
            out_pts = self.from_memor_coordinate(
                memory, pts, metric=metric, relative_to_first_view=relative_to_first_view
            )
            eff_scale = self.scale(memory) if metric else None
            out_local = local_pts if metric else local_pts / self.scale(memory)
            return GeometryPrediction(
                camera_to_world=out_c2w,
                local_points=out_local,
                points=out_pts,
                mask=value.mask,
                scale=eff_scale,
                metric=metric,
                relative_to_first_view=relative_to_first_view,
                first_view_to_memor=self.first_view_to_memor(memory, metric=metric),
                confidence=value.confidence,
            )
        if callable(getattr(value, "to_first_view_coordinate", None)) and relative_to_first_view:
            return value.to_first_view_coordinate()

        arr = (
            value.detach().to(device=memory.device, dtype=torch.float32)
            if isinstance(value, Tensor)
            else torch.as_tensor(np.asarray(value, dtype=np.float32), device=memory.device)
        )
        inv_anchor = (
            closed_form_pose_inverse(
                self.view0_anchor_c2w(memory, effective_scale=self.scale(memory))
            )
            if relative_to_first_view
            else torch.eye(4, device=memory.device, dtype=torch.float32)
        )
        inv_scale = None if metric else (1.0 / self.scale(memory))
        with torch.autocast(device_type=memory.device.type, enabled=False):
            if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
                out = convert_camera_pose_frame(arr, inv_anchor)
                if inv_scale is not None:
                    out = out.clone()
                    out[..., :3, 3] = out[..., :3, 3] * inv_scale
                return out
            if arr.ndim >= 1 and arr.shape[-1] == 7:
                out = convert_camera_pose_frame(arr, inv_anchor)
                if inv_scale is not None:
                    out = out.clone()
                    out[..., :3] = out[..., :3] * inv_scale
                return out
            if arr.ndim >= 1 and arr.shape[-1] == 3:
                out = _transform_points_se3(arr, inv_anchor) if relative_to_first_view else arr
                return out if inv_scale is None else out * inv_scale
        raise ValueError(
            "from_memor_coordinate expects a GeometryPrediction, PosePrediction, "
            "NavigationPrediction, (..., 3) points, (..., 4, 4) SE(3) poses, or "
            f"(..., 7) [t, q_xyzw] poses, got shape {tuple(arr.shape)}."
        )
