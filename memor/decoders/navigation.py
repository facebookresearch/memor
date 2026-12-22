# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decoupled flow-matching navigation decoder (:class:`NavigationDecoder`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from torch import Tensor

from memor._device import device_empty_cache, fp64_device, to_fp64
from memor.config import (
    BackendMode,
    InferenceConfig,
    NavigationConfig,
    QuantizeMode,
    resolve_load_options,
)
from memor.decoders.base import METRIC_SCALE_CACHE_KEY
from memor.decoders.geometry import PosePrediction
from memor.engine.quantization import has_w8a16_weights, quantize_model_weights
from memor.kernels.attention import (
    combine_attention_outputs,
    dense_attention,
    dense_attention_with_lse,
)
from memor.models.blocks import KVReadFn
from memor.models.folding import (
    cast_navigation_decoder_weights,
    fold_navigation_decoder_weights,
)
from memor.models.memor import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_HUB_REPO_ID,
    resolve_pretrained_checkpoint,
)
from memor.models.navigation import (
    DEFAULT_MEMOR_FLOOR,
    DEFAULT_NAVIGATION_CHECKPOINT_FILENAME,
    DEFAULT_NAVIGATION_CONFIG_FILENAME,
    DEFAULT_NAVIGATION_SUBFOLDER,
    DEFAULT_SOURCE_FLOOR_M,
    NavigationHead,
    align_history_poses,
    compute_history_velocity,
    medoid_trajectory_index,
    nominal_capture_times,
)
from memor.utils.geometry import closed_form_pose_inverse

if TYPE_CHECKING:
    from memor.memory import SceneMemory

NavigationGoalFrame = Literal["memor", "current_camera"]
NavigationTrajectoryFrame = Literal["memor", "first_view", "current_camera", "external"]

_NAV_KV_SLICE_TOKENS = 131_072


def _make_navigation_kv_read(k_nav: Tensor, v_nav: Tensor) -> KVReadFn:
    """Build a dense cross-attention reader over projected navigation KV ``(L, H, D)``."""
    total_tokens = k_nav.shape[0]

    @torch.no_grad()
    def kv_read(query: Tensor, softmax_scale: float) -> Tensor:
        q_in = query if query.dtype == k_nav.dtype else query.to(k_nav.dtype)
        if total_tokens <= _NAV_KV_SLICE_TOKENS:
            out = dense_attention(
                q_in.unsqueeze(0),
                k_nav.unsqueeze(0),
                v_nav.unsqueeze(0),
                scale=softmax_scale,
            )[0]
            return out if out.dtype == query.dtype else out.to(query.dtype)

        q_4d = q_in.unsqueeze(0).contiguous()
        acc_out: Tensor | None = None
        acc_lse: Tensor | None = None
        for start in range(0, total_tokens, _NAV_KV_SLICE_TOKENS):
            stop = min(start + _NAV_KV_SLICE_TOKENS, total_tokens)
            part_out, part_lse = dense_attention_with_lse(
                q_4d,
                k_nav[start:stop].unsqueeze(0),
                v_nav[start:stop].unsqueeze(0),
                scale=softmax_scale,
            )
            if acc_out is None:
                acc_out, acc_lse = part_out.float(), part_lse
            else:
                assert acc_lse is not None
                acc_out, acc_lse = combine_attention_outputs(acc_out, acc_lse, part_out, part_lse)
            del part_out, part_lse
        assert acc_out is not None
        return acc_out[0].to(query.dtype)

    return kv_read


@dataclass
class NavigationPrediction:
    """Decoded multi-sample future navigation trajectories (OpenCV c2w SE(3))."""

    trajectories: Tensor
    timestamps: Tensor
    medoid_index: int | list[int]
    log_rms: Tensor
    scale: float
    goal_frame: NavigationTrajectoryFrame
    metric: bool
    history_view_indices: tuple[int, ...]
    goal_memor: Tensor | None
    alignment: dict[str, Any] | None = None
    first_view_to_memor: Tensor | None = None
    current_camera_to_memor: Tensor | None = None

    @property
    def medoid_trajectory(self) -> Tensor:
        """``(H, 4, 4)`` (single goal) or ``(G, H, 4, 4)`` (batched goals) medoid trajectory."""
        if self.trajectories.ndim == 4:
            assert isinstance(self.medoid_index, int)
            return self.trajectories[self.medoid_index]
        assert isinstance(self.medoid_index, list)
        return torch.stack(
            [self.trajectories[g, idx] for g, idx in enumerate(self.medoid_index)],
            dim=0,
        )

    def to_memor_coordinate(
        self,
        *,
        scale: Tensor | float | None = None,
    ) -> NavigationPrediction:
        """Convert trajectories into Memor's internal metric coordinate system."""
        if self.goal_frame == "external":
            raise ValueError(
                "Cannot convert an external-odometry NavigationPrediction (goal_frame='external') "
                "into Memor's internal coordinate system."
            )
        device = self.trajectories.device
        calc_device = fp64_device(device)
        with torch.autocast(device_type=calc_device.type, enabled=False):
            scale_factor: float | None = None
            if not self.metric:
                if scale is None:
                    raise ValueError(
                        "Cannot convert an up-to-scale (metric=False) NavigationPrediction to "
                        "Memor's internal metric coordinates without passing `scale` (or call "
                        "geometry.to_memor_coordinate(memory, nav))."
                    )
                scale_factor = float(
                    to_fp64(torch.as_tensor(scale)).to(device=calc_device).reshape(()).item()
                )
            elif self.goal_frame == "memor":
                return self

            traj = to_fp64(self.trajectories).to(device=calc_device).clone()
            f2m = (
                to_fp64(self.first_view_to_memor).to(device=calc_device).clone()
                if self.first_view_to_memor is not None
                else None
            )
            c2m = (
                to_fp64(self.current_camera_to_memor).to(device=calc_device).clone()
                if self.current_camera_to_memor is not None
                else None
            )
            if scale_factor is not None:
                traj[..., :3, 3] = traj[..., :3, 3] * scale_factor
                if f2m is not None:
                    f2m[:3, 3] = f2m[:3, 3] * scale_factor
                if c2m is not None:
                    c2m[:3, 3] = c2m[:3, 3] * scale_factor

            if self.goal_frame == "first_view":
                if f2m is None:
                    raise ValueError(
                        "NavigationPrediction is missing first_view_to_memor transform."
                    )
                traj = torch.matmul(f2m, traj)
            elif self.goal_frame == "current_camera":
                if c2m is None:
                    raise ValueError(
                        "NavigationPrediction is missing current_camera_to_memor transform."
                    )
                traj = torch.matmul(c2m, traj)

            eff_scale = self.scale if self.metric else float(scale_factor)  # type: ignore[arg-type]
            return NavigationPrediction(
                trajectories=traj.to(device=device, dtype=torch.float32).contiguous(),
                timestamps=self.timestamps,
                medoid_index=self.medoid_index,
                log_rms=self.log_rms,
                scale=eff_scale,
                goal_frame="memor",
                metric=True,
                history_view_indices=self.history_view_indices,
                goal_memor=self.goal_memor,
                alignment=self.alignment,
                first_view_to_memor=(
                    None if f2m is None else f2m.to(device=device, dtype=torch.float32).contiguous()
                ),
                current_camera_to_memor=(
                    None if c2m is None else c2m.to(device=device, dtype=torch.float32).contiguous()
                ),
            )

    def to_first_view_coordinate(self) -> NavigationPrediction:
        """Convert trajectories into scene view-0-anchored coordinates (same scale as ``self``)."""
        if self.goal_frame == "external":
            raise ValueError(
                "Cannot convert an external-odometry NavigationPrediction (goal_frame='external') "
                "into view-0-anchored coordinates."
            )
        if self.goal_frame == "first_view":
            return self
        if self.first_view_to_memor is None:
            raise ValueError("NavigationPrediction is missing first_view_to_memor transform.")
        device = self.trajectories.device
        calc_device = fp64_device(device)
        with torch.autocast(device_type=calc_device.type, enabled=False):
            traj = to_fp64(self.trajectories).to(device=calc_device)
            f2m = to_fp64(self.first_view_to_memor).to(device=calc_device)
            if self.goal_frame == "current_camera":
                if self.current_camera_to_memor is None:
                    raise ValueError(
                        "NavigationPrediction is missing current_camera_to_memor transform."
                    )
                c2m = to_fp64(self.current_camera_to_memor).to(device=calc_device)
                traj = torch.matmul(c2m, traj)
            m2f = closed_form_pose_inverse(f2m)
            traj_v0 = torch.matmul(m2f, traj).to(device=device, dtype=torch.float32).contiguous()
        return NavigationPrediction(
            trajectories=traj_v0,
            timestamps=self.timestamps,
            medoid_index=self.medoid_index,
            log_rms=self.log_rms,
            scale=self.scale,
            goal_frame="first_view",
            metric=self.metric,
            history_view_indices=self.history_view_indices,
            goal_memor=self.goal_memor,
            alignment=self.alignment,
            first_view_to_memor=self.first_view_to_memor,
            current_camera_to_memor=self.current_camera_to_memor,
        )

    def to_numpy(self) -> dict[str, Any]:
        """Export arrays cleanly for ``np.savez`` and ``np.load(..., allow_pickle=False)``."""
        data: dict[str, Any] = {
            "trajectories": self.trajectories.detach().cpu().numpy(),
            "timestamps": self.timestamps.detach().cpu().numpy(),
            "medoid_index": np.asarray(self.medoid_index, dtype=np.int64),
            "medoid_trajectory": self.medoid_trajectory.detach().cpu().numpy(),
            "log_rms": self.log_rms.detach().cpu().numpy(),
            "scale": float(self.scale),
            "goal_frame": str(self.goal_frame),
            "metric": bool(self.metric),
            "history_view_indices": np.asarray(self.history_view_indices, dtype=np.int64),
        }
        if self.goal_memor is not None:
            data["goal_memor"] = self.goal_memor.detach().cpu().numpy()
        if self.first_view_to_memor is not None:
            data["first_view_to_memor"] = self.first_view_to_memor.detach().cpu().numpy()
        if self.current_camera_to_memor is not None:
            data["current_camera_to_memor"] = self.current_camera_to_memor.detach().cpu().numpy()
        if self.alignment is not None:
            for key, value in self.alignment.items():
                if value is not None:
                    data[f"alignment_{key}"] = value
        return data


class NavigationDecoder:
    """Decoupled flow-matching navigation decoder consuming :class:`SceneMemory`.

    Accepts explicit native up-to-scale history poses (and optional metric scale / view-0 anchor)
    without holding a reference to :class:`GeometryDecoder`. For automatic pose and scale decoding
    via :class:`GeometryDecoder`, use :func:`memor.navigate_scene`.
    """

    def __init__(
        self,
        navigation_head: NavigationHead,
        *,
        persist_kv: bool = False,
        checkpoint_path: Path | None = None,
        load_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(persist_kv, bool):
            raise ValueError(f"persist_kv must be a bool, got {persist_kv!r}.")
        self.head: NavigationHead | None = navigation_head
        self.config = navigation_head.config
        self.persist_kv = persist_kv
        self._checkpoint_path = checkpoint_path
        self._load_kwargs: dict[str, Any] = dict(load_kwargs) if load_kwargs is not None else {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        navigation_config: NavigationConfig | Mapping[str, Any] | None = None,
        persist_kv: bool = False,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> NavigationDecoder:
        """Load a standalone ``navigation.safetensors`` or combined checkpoint."""
        if not isinstance(persist_kv, bool):
            raise ValueError(f"persist_kv must be a bool, got {persist_kv!r}.")

        ckpt_path = Path(checkpoint_path).expanduser().resolve()
        head = NavigationHead.from_checkpoint(
            ckpt_path,
            navigation_config=navigation_config,
            device="cpu",
            compute_dtype=compute_dtype,
            fold_weights=False,
            store_weights_in_compute_dtype=False,
        )

        non_fp32 = {
            param.dtype
            for param in head.parameters()
            if param.is_floating_point() and param.dtype != torch.float32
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
            label="Navigation",
        )

        if should_fold:
            fold_navigation_decoder_weights(head)
        if reduced_dtype is not None:
            cast_navigation_decoder_weights(head, reduced_dtype)
        head.to(target_device)
        if should_quantize:
            quantize_model_weights(head)

        return cls(
            head,
            persist_kv=persist_kv,
            checkpoint_path=ckpt_path,
            load_kwargs={
                "navigation_config": head.config,
                "persist_kv": persist_kv,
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
        subfolder: str | None = DEFAULT_NAVIGATION_SUBFOLDER,
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        navigation_config: NavigationConfig | Mapping[str, Any] | None = None,
        persist_kv: bool = False,
        config: InferenceConfig | Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        backend: BackendMode | None = None,
        quantize: QuantizeMode | bool | None = None,
        compute_dtype: torch.dtype | None = None,
        fold_weights: bool | None = None,
        store_weights_in_compute_dtype: bool | None = None,
    ) -> NavigationDecoder:
        """Load :class:`NavigationDecoder` from Hugging Face Hub or a local directory/checkpoint."""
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
            persist_kv=persist_kv,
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
        return self.head is not None

    @property
    def device(self) -> torch.device:
        if self.head is None:
            raise RuntimeError("NavigationDecoder weights have been unloaded.")
        return self.head.device

    @property
    def _kv_cache_key(self) -> tuple[str, int]:
        return ("memor.navigation.kv", id(self))

    def free_cache(self, memory: SceneMemory) -> None:
        """Release any persisted navigation KV projection cached on ``memory``."""
        memory.clear_cached(self._kv_cache_key)

    def to(self, device: str | torch.device) -> NavigationDecoder:
        """Move resident navigation-head weights to ``device`` in place."""
        if self.head is not None:
            self.head.to(device)
        if self._load_kwargs:
            self._load_kwargs["device"] = torch.device(device)
        return self

    def fold_weights_(self) -> NavigationDecoder:
        """Fold LayerScale and navigation KV exporter norms into FP32 weights in place."""
        head = self._require_loaded()
        if not has_w8a16_weights(head):
            fold_navigation_decoder_weights(head)
        return self

    def quantize_w8a16_(self) -> NavigationDecoder:
        """Quantize linear transformer weights to W8A16 in place."""
        head = self._require_loaded()
        if not has_w8a16_weights(head):
            quantize_model_weights(head)
        return self

    def unload(self) -> None:
        """Release resident navigation-head weights (re-loadable if checkpoint-backed)."""
        if self.head is None:
            return
        prev_device = self.head.device
        self.head = None
        if prev_device.type != "cpu":
            device_empty_cache(prev_device)

    def reload(self) -> NavigationDecoder:
        """Reload navigation-head weights from the bound checkpoint after :meth:`unload`."""
        if self.head is not None:
            return self
        if self._checkpoint_path is None:
            raise RuntimeError(
                "Cannot reload a NavigationDecoder that has no bound checkpoint path."
            )
        reloaded = type(self).from_checkpoint(
            self._checkpoint_path,
            **self._load_kwargs,
        )
        self.head = reloaded.head
        return self

    def _require_loaded(self) -> NavigationHead:
        if self.head is None:
            if self._checkpoint_path is not None:
                self.reload()
                assert self.head is not None
                return self.head
            raise RuntimeError("NavigationDecoder weights have been unloaded.")
        return self.head

    @torch.no_grad()
    def _project_kv(self, memory: SceneMemory, nav_head: NavigationHead) -> tuple[Tensor, Tensor]:
        """Project the navigation head's single shared KV site from raw AAT tokens."""
        total_tokens = memory.total_memory_tokens
        num_heads = nav_head.kv_exporter.num_heads
        head_dim = nav_head.kv_exporter.head_dim
        device = memory.device
        with torch.inference_mode(False):
            k_nav = torch.empty(
                (total_tokens, num_heads, head_dim),
                device=device,
                dtype=memory.compute_dtype,
            )
            v_nav = torch.empty_like(k_nav)

        offset = 0
        for emb_chunk, is_standardized in memory.iter_memory_embeddings(32_768):
            chunk_dev = (
                emb_chunk if emb_chunk.device == device else emb_chunk.to(device, non_blocking=True)
            )
            k_chunk, v_chunk = nav_head.kv_exporter(
                chunk_dev,
                compute_dtype=memory.compute_dtype,
                is_standardized=is_standardized,
            )
            count = k_chunk.shape[0]
            k_nav[offset : offset + count].copy_(k_chunk)
            v_nav[offset : offset + count].copy_(v_chunk)
            offset += count
            del chunk_dev, k_chunk, v_chunk

        if offset != total_tokens:
            raise RuntimeError(f"Projected {offset} navigation KV tokens, expected {total_tokens}.")
        return k_nav, v_nav

    @torch.no_grad()
    def decode(
        self,
        memory: SceneMemory,
        goal: Tensor | Sequence[float] | None = None,
        *,
        memor_history_poses: PosePrediction | Tensor,
        scale: Tensor | float | None = None,
        first_view_to_memor: Tensor | None = None,
        goal_frame: NavigationGoalFrame = "memor",
        history_view_indices: Sequence[int] | Tensor | None = None,
        capture_times: Sequence[float] | Tensor | None = None,
        metric: bool = True,
        history_poses: Tensor | None = None,
        source_translation_floor: float = DEFAULT_SOURCE_FLOOR_M,
        memor_translation_floor: float = DEFAULT_MEMOR_FLOOR,
        num_samples: int | None = None,
        steps: int | None = None,
        min_sigma: float | None = None,
        terminal_clean_projection: bool = False,
        seed: int | Sequence[int] | None = None,
        persist_kv: bool | None = None,
    ) -> NavigationPrediction:
        """Decode multi-sample future SE(3) navigation trajectories from consolidated memory.

        Args:
            memory: Open :class:`SceneMemory`.
            goal: Optional 3D goal ``(3,)`` or ``(G, 3)`` in ``goal_frame``.
            memor_history_poses: Native up-to-scale ``(H, 4, 4)`` c2w poses for the history views
                (from ``geometry.decode_poses(memory, hist_idx, metric=False,
                relative_to_first_view=False)``).
            scale: Optional scalar metric scale (required when ``metric=True`` and
                ``history_poses is None``, unless already cached on ``memory``).
            first_view_to_memor: Optional ``(4, 4)`` view-0 to Memor anchor c2w matrix stored on
                the returned :class:`NavigationPrediction` for ``.to_first_view_coordinate()``.
        """
        # Touch memory early so closed-memory errors surface deterministically.
        num_views = memory.num_views
        _ = memory.total_memory_tokens
        device = memory.device

        nav_head = self._require_loaded()
        nav_cfg = nav_head.config
        if nav_cfg.embed_dim != memory.embed_dim:
            raise ValueError(
                f"Navigation head embed_dim ({nav_cfg.embed_dim}) does not match "
                f"SceneMemory embed_dim ({memory.embed_dim})."
            )

        if goal_frame not in ("memor", "current_camera"):
            raise ValueError(f"goal_frame must be 'memor' or 'current_camera', got {goal_frame!r}.")
        if persist_kv is not None and not isinstance(persist_kv, bool):
            raise ValueError(f"persist_kv must be a bool or None, got {persist_kv!r}.")
        if num_views < nav_cfg.min_history_views:
            raise ValueError(
                f"Navigation requires at least {nav_cfg.min_history_views} views in SceneMemory, "
                f"got {num_views}."
            )

        if history_view_indices is None:
            num_hist = min(num_views, nav_cfg.default_history_views)
            hist_idx = list(range(num_views - num_hist, num_views))
        else:
            hist_idx = memory.resolve_view_indices(history_view_indices)
        if not (nav_cfg.min_history_views <= len(hist_idx) <= nav_cfg.max_history_views):
            raise ValueError(
                f"history_view_indices length ({len(hist_idx)}) must lie in "
                f"[{nav_cfg.min_history_views}, {nav_cfg.max_history_views}]."
            )

        if isinstance(memor_history_poses, PosePrediction):
            if memor_history_poses.relative_to_first_view or memor_history_poses.metric:
                raise ValueError(
                    "memor_history_poses must be in Memor's native up-to-scale gauge "
                    "(metric=False, relative_to_first_view=False). Pass "
                    "`geometry.decode_poses(memory, hist_idx, metric=False, "
                    "relative_to_first_view=False)` or use `memor.navigate_scene(...)`."
                )
            memor_hist_poses = memor_history_poses.camera_to_world.to(
                device=device, dtype=torch.float32
            )
        else:
            memor_hist_poses = torch.as_tensor(
                memor_history_poses, device=device, dtype=torch.float32
            )
        if memor_hist_poses.shape != (len(hist_idx), 4, 4):
            raise ValueError(
                f"memor_history_poses must have shape ({len(hist_idx)}, 4, 4), "
                f"got {tuple(memor_hist_poses.shape)}."
            )

        calc_device = fp64_device(device)
        if capture_times is None:
            cap_times = nominal_capture_times(
                len(hist_idx),
                nav_cfg.history_dt_s,
                device=calc_device,
                dtype=torch.float64,
            )
        else:
            if isinstance(capture_times, Tensor):
                cap_cpu = to_fp64(capture_times.detach()).to(device="cpu").clone()
            else:
                cap_cpu = torch.tensor(list(capture_times), dtype=torch.float64)
            if cap_cpu.ndim != 1 or cap_cpu.shape[0] != len(hist_idx):
                raise ValueError(
                    f"capture_times must be 1-D with length {len(hist_idx)}, "
                    f"got shape {tuple(cap_cpu.shape)}."
                )
            if not bool(torch.isfinite(cap_cpu).all()) or not bool(
                (cap_cpu[1:] > cap_cpu[:-1]).all()
            ):
                raise ValueError("capture_times must be finite and strictly increasing.")
            if abs(float(cap_cpu[-1].item())) > 1e-6:
                raise ValueError(
                    f"capture_times must end at 0.0 (within 1e-6), got {float(cap_cpu[-1].item())}."
                )
            cap_cpu[-1] = 0.0
            cap_times = cap_cpu.to(device=calc_device)

        batched_goals = False
        goal_input: Tensor | None = None
        if goal is None:
            num_goals = 1
            goal_valid = torch.zeros((1,), device=device, dtype=torch.bool)
        else:
            if isinstance(goal, Tensor):
                goal_t = to_fp64(goal.detach()).to(device=calc_device)
            else:
                goal_t = torch.tensor(goal, device=calc_device, dtype=torch.float64)
            if goal_t.ndim == 1:
                if goal_t.shape != (3,):
                    raise ValueError(f"1-D goal must have shape (3,), got {tuple(goal_t.shape)}.")
                goal_input = goal_t.unsqueeze(0)
                batched_goals = False
            elif goal_t.ndim == 2:
                if goal_t.shape[0] < 1 or goal_t.shape[1] != 3:
                    raise ValueError(
                        f"2-D goal must have shape (G, 3) with G >= 1, got {tuple(goal_t.shape)}."
                    )
                goal_input = goal_t
                batched_goals = True
            else:
                raise ValueError(
                    f"goal must be None or have shape (3,) / (G, 3), got {tuple(goal_t.shape)}."
                )
            if not bool(torch.isfinite(goal_input).all()):
                raise ValueError("goal must contain finite coordinates.")
            num_goals = goal_input.shape[0]
            goal_valid = torch.ones((num_goals,), device=device, dtype=torch.bool)

        hist_vel = compute_history_velocity(memor_hist_poses, cap_times)

        alignment: dict[str, Any] | None = None
        t_anchor: Tensor | None = None
        first_view_to_memor_out: Tensor | None = None
        current_camera_to_memor_out: Tensor | None = None
        out_goal_frame: NavigationTrajectoryFrame
        with torch.autocast(device_type=device.type, enabled=False):
            if history_poses is not None:
                hist_poses_t = torch.as_tensor(history_poses)
                if hist_poses_t.shape != (len(hist_idx), 4, 4):
                    raise ValueError(
                        f"history_poses must have shape ({len(hist_idx)}, 4, 4), "
                        f"got {tuple(hist_poses_t.shape)}."
                    )
                alignment = align_history_poses(
                    hist_poses_t,
                    memor_hist_poses,
                    source_translation_floor=source_translation_floor,
                    memor_translation_floor=memor_translation_floor,
                )
                if not alignment["accepted"]:
                    raise ValueError(
                        f"External history_poses alignment rejected ({alignment['reason']})."
                    )
                fit_scale = float(alignment["scale"])
                metres_per_memor = 1.0 / fit_scale
                t_anchor = to_fp64(hist_poses_t[-1].detach()).to(device=calc_device)
                out_goal_frame = "current_camera" if goal_frame == "current_camera" else "external"
                if goal_input is not None:
                    if out_goal_frame == "external":
                        goal_memor_f64: Tensor | None = fit_scale * (
                            (goal_input - t_anchor[:3, 3][None, :]) @ t_anchor[:3, :3]
                        )
                    else:
                        goal_memor_f64 = fit_scale * goal_input
                else:
                    goal_memor_f64 = None
            else:
                effective_scale: Tensor | None = None
                if metric:
                    if scale is not None:
                        effective_scale = torch.as_tensor(
                            scale, device=device, dtype=torch.float32
                        ).reshape(())
                    else:
                        cached_scale: Tensor | None = memory.get_cached(METRIC_SCALE_CACHE_KEY)
                        if cached_scale is None:
                            raise ValueError(
                                "NavigationDecoder.decode(..., metric=True) needs metric scale, "
                                "which is not cached on this SceneMemory yet. Pass `scale=...`, "
                                "use `memor.navigate_scene(...)`, run `geometry.scale(memory)` "
                                "first, or set `metric=False`."
                            )
                        effective_scale = cached_scale.to(
                            device=device, dtype=torch.float32
                        ).reshape(())
                metres_per_memor = (
                    float(effective_scale.item()) if effective_scale is not None else 1.0
                )
                curr_c2m = to_fp64(memor_hist_poses[-1]).to(device=calc_device).clone()
                curr_c2m[:3, 3] = curr_c2m[:3, 3] * metres_per_memor
                current_camera_to_memor_out = curr_c2m.to(
                    device=device, dtype=torch.float32
                ).contiguous()
                if first_view_to_memor is not None:
                    first_view_to_memor_out = (
                        first_view_to_memor.detach()
                        .to(device=device, dtype=torch.float32)
                        .contiguous()
                    )
                out_goal_frame = goal_frame
                if goal_frame == "memor":
                    t_anchor = curr_c2m
                    if goal_input is not None:
                        goal_memor_f64 = (
                            (goal_input - t_anchor[:3, 3][None, :]) @ t_anchor[:3, :3]
                        ) / metres_per_memor
                    else:
                        goal_memor_f64 = None
                else:
                    goal_memor_f64 = (
                        goal_input / metres_per_memor if goal_input is not None else None
                    )

            if goal_memor_f64 is None:
                goal_pos_for_decoder = torch.zeros((1, 3), device=device, dtype=torch.float32)
                goal_memor_out: Tensor | None = None
            else:
                goal_pos_for_decoder = goal_memor_f64.to(device=device, dtype=torch.float32)
                goal_memor_out = goal_pos_for_decoder if batched_goals else goal_pos_for_decoder[0]

        hist_idx_t = torch.tensor(hist_idx, dtype=torch.long)
        image_summaries = (
            memory.frame_summaries[hist_idx_t].to(device=device, dtype=torch.float32).unsqueeze(0)
        )

        use_persist = self.persist_kv if persist_kv is None else bool(persist_kv)
        cached_entry: tuple[int, tuple[Tensor, Tensor]] | None = memory.get_cached(
            self._kv_cache_key
        )
        head_id = id(nav_head)
        if cached_entry is not None and cached_entry[0] == head_id:
            nav_kv: tuple[Tensor, Tensor] | None = cached_entry[1]
            owns_temp_kv = False
        else:
            nav_kv = self._project_kv(memory, nav_head)
            if use_persist:
                memory.set_cached(self._kv_cache_key, (head_id, nav_kv), clear_on_extend=True)
                owns_temp_kv = False
            else:
                owns_temp_kv = True

        try:
            assert nav_kv is not None
            kv_read = _make_navigation_kv_read(nav_kv[0], nav_kv[1])
            poses_memor, log_rms = nav_head.sample(
                kv_read,
                goal_position=goal_pos_for_decoder,
                goal_valid=goal_valid,
                history_velocity=hist_vel.unsqueeze(0),
                image_summaries=image_summaries,
                capture_times=cap_times.unsqueeze(0),
                compute_dtype=memory.compute_dtype,
                num_samples=num_samples,
                steps=steps,
                min_sigma=min_sigma,
                terminal_clean_projection=terminal_clean_projection,
                seed=seed,
            )
        finally:
            if owns_temp_kv:
                nav_kv = None

        with torch.autocast(device_type=calc_device.type, enabled=False):
            poses_scaled = to_fp64(poses_memor).to(device=calc_device)
            poses_scaled[..., :3, 3] = poses_scaled[..., :3, 3] * metres_per_memor
            if out_goal_frame in ("memor", "external"):
                assert t_anchor is not None
                out_trajectories = (t_anchor @ poses_scaled).to(device=device, dtype=torch.float32)
            else:
                out_trajectories = poses_scaled.to(device=device, dtype=torch.float32)

            timestamps = torch.arange(
                1, nav_cfg.horizon + 1, device=device, dtype=torch.float32
            ) * float(nav_cfg.future_dt_s)

        if batched_goals:
            trajectories_out = out_trajectories
            log_rms_out = log_rms.float()
            medoid_idx: int | list[int] = [
                medoid_trajectory_index(trajectories_out[g]) for g in range(num_goals)
            ]
        else:
            trajectories_out = out_trajectories[0]
            log_rms_out = log_rms[0].float()
            medoid_idx = medoid_trajectory_index(trajectories_out)

        return NavigationPrediction(
            trajectories=trajectories_out,
            timestamps=timestamps,
            medoid_index=medoid_idx,
            log_rms=log_rms_out,
            scale=metres_per_memor,
            goal_frame=out_goal_frame,
            metric=metric,
            history_view_indices=tuple(hist_idx),
            goal_memor=goal_memor_out,
            alignment=alignment,
            first_view_to_memor=first_view_to_memor_out,
            current_camera_to_memor=current_camera_to_memor_out,
        )


__all__ = [
    "DEFAULT_NAVIGATION_CHECKPOINT_FILENAME",
    "DEFAULT_NAVIGATION_CONFIG_FILENAME",
    "NavigationDecoder",
    "NavigationGoalFrame",
    "NavigationPrediction",
    "NavigationTrajectoryFrame",
]
