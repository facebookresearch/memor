# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal, task-agnostic :class:`SceneMemory` container holding consolidated AAT tokens.

``SceneMemory`` stores ONLY the consolidated AAT memory-token outputs (un-clobbered
across all backends and ``extend()`` calls), compact archived encoder view features,
the lazy 8-site causal AAT cache, and a generic decoder cache store. Every downstream
decoder (:mod:`memor.decoders` or external third-party packages) owns its own
projection and KV/memory bank::

    opts = dict(device="cuda", backend="accelerated")
    model = Memor.from_checkpoint("memor/model.safetensors", **opts)
    geometry = GeometryDecoder.from_checkpoint("memor/model.safetensors", **opts)
    tracker = TrackingDecoder.from_checkpoint("track_head", **opts)

    with model.build_memory(images[:16]) as memory:
        geom = geometry.decode(memory)
        tracks = track_points(memory, [[128, 96], [256, 144]], tracker=tracker, geometry=geometry)

        # Lazy streaming/causal extension (promotes AAT KV cache on first call):
        memory.extend(images[16:24])
        updated_geom = geometry.decode(memory)
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from memor._device import (
    device_empty_cache,
    device_free_memory_bytes,
    is_accelerator_device,
    is_unified_memory_device,
    pin_memory_supported,
)
from memor.config import ACCELERATED_BACKENDS, InferenceConfig, ResolvedBackend
from memor.engine import (
    MemoryBackend,
    build_memory_backend,
    has_w8a16_weights,
    quantize_model_weights,
)

if TYPE_CHECKING:
    from memor.models.memor import Memor

_MAX_PINNED_QUERY_BYTES = 2 << 30


@torch.no_grad()
def _encode_memory_and_query_features(
    model: Memor,
    normalized_images: Tensor,
    *,
    tokens_per_view: int,
    patch_grid_hw: tuple[int, int],
    compute_dtype: torch.dtype,
    encode_chunk: int,
    device: torch.device,
    archive_device: torch.device,
    memory_tokens_on_pinned_cpu: bool,
    archive_dtype: torch.dtype | None = None,
) -> tuple[Tensor, list[Tensor], Tensor, Tensor, Tensor]:
    """Stream views through ``model.encoder``, returning memory tokens and view archives."""
    num_views = normalized_images.shape[0]
    patch_h, patch_w = patch_grid_hw
    num_patches = patch_h * patch_w
    embed_dim = model.config.embed_dim
    step = max(1, int(encode_chunk))

    memory_tokens: Tensor | None = None
    query_buffer: Tensor | None = None
    cls_tokens_buf: Tensor | None = None
    with torch.inference_mode(False):
        frame_summaries = torch.empty((num_views, embed_dim), device="cpu", dtype=torch.float32)

    for start in range(0, num_views, step):
        end = min(start + step, num_views)
        batch_imgs = normalized_images[start:end].to(device, non_blocking=True)
        patches, cls_tok = model.encoder(batch_imgs, compute_dtype=compute_dtype)

        if memory_tokens is None:
            q_dtype = patches.dtype if archive_dtype is None else archive_dtype
            q_shape = (num_views, embed_dim, patch_h, patch_w)
            q_bytes = (
                num_views
                * embed_dim
                * patch_h
                * patch_w
                * torch.empty((), dtype=q_dtype).element_size()
            )
            pin_query = (
                archive_device.type == "cpu"
                and pin_memory_supported(device)
                and q_bytes <= _MAX_PINNED_QUERY_BYTES
            )
            with torch.inference_mode(False):
                if memory_tokens_on_pinned_cpu:
                    memory_tokens = torch.empty(
                        (num_views, tokens_per_view, embed_dim),
                        device="cpu",
                        dtype=compute_dtype,
                        pin_memory=pin_memory_supported(device),
                    )
                else:
                    memory_tokens = torch.empty(
                        (num_views, tokens_per_view, embed_dim),
                        device=device,
                        dtype=compute_dtype,
                    )
                try:
                    query_buffer = torch.empty(
                        q_shape, device=archive_device, dtype=q_dtype, pin_memory=pin_query
                    )
                except RuntimeError:
                    query_buffer = torch.empty(q_shape, device=archive_device, dtype=q_dtype)
                cls_tokens_buf = torch.empty(
                    (num_views, embed_dim), device=archive_device, dtype=torch.float32
                )

        assert query_buffer is not None and cls_tokens_buf is not None
        patch_tokens = patches.flatten(2).transpose(1, 2)
        with torch.autocast(device_type=device.type, enabled=False):
            summary_chunk = torch.cat([patch_tokens.float(), cls_tok.float()], dim=1).mean(dim=1)
        frame_summaries[start:end].copy_(summary_chunk, non_blocking=False)
        del summary_chunk

        if memory_tokens_on_pinned_cpu:
            # Cast on GPU before synchronous D2H to halve PCIe traffic and avoid async D2H races.
            patch_tokens_cast = patch_tokens.to(dtype=compute_dtype)
            cls_cast = cls_tok.to(dtype=compute_dtype)
            memory_tokens[start:end, :num_patches].copy_(patch_tokens_cast, non_blocking=False)
            memory_tokens[start:end, num_patches:].copy_(cls_cast, non_blocking=False)
            del patch_tokens_cast, cls_cast
        else:
            memory_tokens[start:end, :num_patches].copy_(patch_tokens)
            memory_tokens[start:end, num_patches:].copy_(cls_tok)

        src_patches = (
            patches if patches.dtype == query_buffer.dtype else patches.to(query_buffer.dtype)
        )
        # Never use non_blocking=True on GPU->CPU transfers before a host read/copy.
        query_buffer[start:end].copy_(src_patches, non_blocking=(archive_device.type != "cpu"))
        cls_tokens_buf[start:end].copy_(
            cls_tok[:, 0, :].float(), non_blocking=(archive_device.type != "cpu")
        )
        del batch_imgs, patches, cls_tok, patch_tokens, src_patches

    assert memory_tokens is not None and query_buffer is not None and cls_tokens_buf is not None
    query_features = [query_buffer[idx : idx + 1] for idx in range(num_views)]
    return memory_tokens, query_features, query_buffer, cls_tokens_buf, frame_summaries


def _images_to_u8_cpu(images: Tensor) -> Tensor:
    """Compact CPU uint8 RGB archive ``(V, 3, H, W)`` (0 GPU VRAM) for optional sky filtering."""
    return (
        images.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).mul(255.0).round()
    ).to(torch.uint8)


class SceneMemory:
    """Minimal, task-agnostic consolidated AAT memory container and public readout protocol.

    Constructed by :meth:`Memor.build_memory` (or :meth:`MemorInference.build_memory`).
    Performs ZERO task-specific KV projection at build time — storing only:

    - Consolidated raw AAT memory tokens: :attr:`total_memory_tokens`,
      :meth:`iter_memory_embeddings`, and :meth:`memory_tokens_slice` (always raw and
      un-clobbered across all backends and :meth:`extend` calls).
    - Compact archived encoder views: :meth:`load_query_features`,
      :meth:`patch_means`, :attr:`cls_tokens`, and :attr:`frame_summaries`.
    - Lazy 8-site causal AAT KV cache (promoted on the first :meth:`extend`).
    - Generic decoder cache (:attr:`version`, :meth:`get_cached`, :meth:`set_cached`,
      :meth:`clear_cached`), letting any built-in or external decoder manage its own
      projected KV banks and cached outputs with automatic cleanup on :meth:`close`.
    """

    def __init__(
        self,
        *,
        model: Memor,
        image_hw: tuple[int, int],
        patch_grid_hw: tuple[int, int],
        tokens_per_view: int,
        inference_config: InferenceConfig,
        backend: MemoryBackend,
        query_features: list[Tensor],
        query_groups: list[tuple[int, int, Tensor]] | None = None,
        cls_tokens: Tensor | None = None,
        frame_summaries: Tensor | None = None,
        view_images_u8: list[Tensor] | None = None,
    ) -> None:
        self._model = model
        self._image_hw = image_hw
        self._patch_grid_hw = patch_grid_hw
        self._tokens_per_view = tokens_per_view
        self._patch_size = model.patch_size
        self._embed_dim = model.config.embed_dim
        self._config = inference_config
        self._backend = backend
        self._query_features = query_features
        self._query_groups: list[tuple[int, int, Tensor]] = (
            list(query_groups) if query_groups is not None else []
        )
        self._cls_tokens: Tensor | None = cls_tokens
        self._frame_summaries: Tensor = (
            frame_summaries
            if frame_summaries is not None
            else torch.empty((0, self._embed_dim), dtype=torch.float32)
        )
        self._view_images_u8: list[Tensor] = (
            list(view_images_u8) if view_images_u8 is not None else []
        )
        self._num_views = len(query_features)
        self._version = 0
        self._cached_patch_means: Tensor | None = None
        self._epoch_cache: dict[Any, Any] = {}
        self._persistent_cache: dict[Any, Any] = {}
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "SceneMemory has been closed and can no longer be decoded or extended."
            )

    def __enter__(self) -> SceneMemory:
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release all GPU/host memory and every cached decoder bank (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._backend.close()
        self._query_features.clear()
        self._query_groups.clear()
        self._cls_tokens = None
        self._frame_summaries = torch.empty((0, self._embed_dim), dtype=torch.float32)
        self._view_images_u8.clear()
        self._cached_patch_means = None
        self._epoch_cache.clear()
        for value in self._persistent_cache.values():
            clear_fn = getattr(value, "clear", None)
            if callable(clear_fn):
                clear_fn()
        self._persistent_cache.clear()

    # ------------------------------------------------------------------
    # Metadata & lifecycle properties
    # ------------------------------------------------------------------

    @property
    def num_views(self) -> int:
        return self._num_views

    @property
    def image_hw(self) -> tuple[int, int]:
        return self._image_hw

    @property
    def patch_grid_hw(self) -> tuple[int, int]:
        return self._patch_grid_hw

    @property
    def tokens_per_view(self) -> int:
        return self._tokens_per_view

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def backend(self) -> ResolvedBackend:
        return self._backend.name

    @property
    def config(self) -> InferenceConfig:
        return self._config

    @property
    def has_causal_cache(self) -> bool:
        return False if self._closed else self._backend.has_causal_cache

    @property
    def device(self) -> torch.device:
        return self._backend.device

    @property
    def compute_dtype(self) -> torch.dtype:
        return self._backend.compute_dtype

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def version(self) -> int:
        """Monotonic epoch counter starting at ``0`` and incrementing on every :meth:`extend`."""
        return self._version

    def backend_stats(self) -> dict[str, Any]:
        """Return runtime statistics reported by the active AAT execution backend."""
        self._check_open()
        return self._backend.statistics()

    def resize_aat_cache(self, budget_bytes: int) -> int:
        """Resize the causal 8-site AAT projected-KV page pool to ``budget_bytes``."""
        self._check_open()
        if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 0:
            raise ValueError(f"budget_bytes must be a nonnegative int, got {budget_bytes!r}.")
        return self._backend.resize_aat_cache(budget_bytes)

    def free_aat_cache(self) -> None:
        """Release all resident causal AAT KV pages while keeping ``SceneMemory`` open."""
        self.resize_aat_cache(0)

    # ------------------------------------------------------------------
    # Public readout protocol (raw AAT tokens + archived encoder views)
    # ------------------------------------------------------------------

    @property
    def total_memory_tokens(self) -> int:
        """Total number of consolidated AAT memory tokens currently stored."""
        self._check_open()
        return self._backend.total_memory_tokens

    @torch.no_grad()
    def iter_memory_embeddings(self, chunk_tokens: int = 32_768) -> Iterator[tuple[Tensor, bool]]:
        """Yield raw consolidated AAT token slices ``(chunk_on_device, is_standardized)``.

        Because ``SceneMemory`` never clobbers raw AAT embeddings in place,
        ``is_standardized`` is always ``False``.
        """
        self._check_open()
        return self._backend.iter_memory_embeddings(chunk_tokens)

    @torch.no_grad()
    def memory_tokens_slice(self, start_token: int, end_token: int) -> Tensor:
        """Return raw unstandardized final AAT tokens ``[start_token:end_token]``."""
        self._check_open()
        return self._backend.memory_tokens_slice(start_token, end_token)

    @torch.no_grad()
    def raw_embeddings_slice(self, start_token: int, end_token: int) -> Tensor:
        """Alias for :meth:`memory_tokens_slice` returning raw AAT tokens ``[start:end]``."""
        return self.memory_tokens_slice(start_token, end_token)

    def load_query_features(self, view_indices: Sequence[int] | Tensor | None = None) -> Tensor:
        """Load archived encoder patch features ``(K, C, H_p, W_p)`` onto :attr:`device`."""
        self._check_open()
        chunk_idx = self.resolve_view_indices(view_indices)
        if chunk_idx and self._query_groups:
            first = chunk_idx[0]
            last = first + len(chunk_idx)
            if chunk_idx[-1] == last - 1 and all(
                chunk_idx[offset] == first + offset for offset in range(len(chunk_idx))
            ):
                for group_start, group_end, group_buf in self._query_groups:
                    if (
                        group_start <= first
                        and last <= group_end
                        and self._query_features[first].data_ptr()
                        == group_buf[first - group_start].data_ptr()
                    ):
                        view = group_buf[first - group_start : last - group_start]
                        if view.device == self.device:
                            return view
                        return view.to(self.device, non_blocking=view.is_pinned())
        return torch.cat([self._query_features[i] for i in chunk_idx], dim=0).to(
            self.device, non_blocking=True
        )

    @torch.no_grad()
    def patch_means(self) -> Tensor:
        """Return lazily cached ``(V, C)`` FP32 per-view mean encoder patch features on device."""
        self._check_open()
        if self._cached_patch_means is None:
            means = [
                feat[0].float().mean(dim=(1, 2)).to(device="cpu", dtype=torch.float32)
                for feat in self._query_features
            ]
            self._cached_patch_means = torch.stack(means, dim=0)
        return self._cached_patch_means.to(self.device, non_blocking=True)

    @property
    def cls_tokens(self) -> Tensor | None:
        """Archived ``(V, C)`` FP32 per-view encoder CLS tokens, or ``None`` if unavailable."""
        self._check_open()
        return self._cls_tokens

    @property
    def frame_summaries(self) -> Tensor:
        """Archived ``(V, C)`` CPU FP32 DINO ``[patches, cls]`` per-view summary vectors."""
        self._check_open()
        return self._frame_summaries

    # ------------------------------------------------------------------
    # Generic decoder cache store (auto-cleaned on extend() & close())
    # ------------------------------------------------------------------

    def get_cached(self, key: Any, default: Any = None) -> Any:
        """Fetch a cached decoder value stored on this memory, or ``default``."""
        self._check_open()
        if key in self._epoch_cache:
            return self._epoch_cache[key]
        if key in self._persistent_cache:
            return self._persistent_cache[key]
        return default

    def set_cached(self, key: Any, value: Any, *, clear_on_extend: bool = True) -> None:
        """Store a decoder-owned cached value on this ``SceneMemory``.

        When ``clear_on_extend=True`` (default), the entry is automatically invalidated on
        every :meth:`extend` and :meth:`close`. Pass ``clear_on_extend=False`` for
        append-only decoder projection banks that incrementally append new views on
        :meth:`extend` and are released on :meth:`close` or ``decoder.free_cache(memory)``.
        """
        self._check_open()
        if clear_on_extend:
            self._persistent_cache.pop(key, None)
            self._epoch_cache[key] = value
        else:
            self._epoch_cache.pop(key, None)
            self._persistent_cache[key] = value

    def clear_cached(self, key: Any | None = None) -> None:
        """Clear one cached entry (when ``key`` is given) or all decoder cache entries."""
        self._check_open()
        if key is None:
            self._epoch_cache.clear()
            for value in self._persistent_cache.values():
                clear_fn = getattr(value, "clear", None)
                if callable(clear_fn):
                    clear_fn()
            self._persistent_cache.clear()
        else:
            self._epoch_cache.pop(key, None)
            removed = self._persistent_cache.pop(key, None)
            clear_fn = getattr(removed, "clear", None)
            if callable(clear_fn):
                clear_fn()

    # ------------------------------------------------------------------
    # View-index & adaptive chunking helpers
    # ------------------------------------------------------------------

    def load_view_images(self, view_indices: Sequence[int] | Tensor | None = None) -> Tensor | None:
        """Return ``(V, 3, H, W)`` CPU uint8 RGB images for selected views, or ``None``."""
        self._check_open()
        if not self._view_images_u8:
            return None
        indices = self.resolve_view_indices(view_indices)
        all_u8 = (
            self._view_images_u8[0]
            if len(self._view_images_u8) == 1
            else torch.cat(self._view_images_u8, dim=0)
        )
        if len(indices) == self._num_views and indices == list(range(self._num_views)):
            return all_u8
        idx_t = torch.tensor(indices, dtype=torch.long)
        return all_u8.index_select(0, idx_t)

    def resolve_view_indices(self, view_indices: Sequence[int] | Tensor | None = None) -> list[int]:
        """Validate and normalize ``view_indices`` into a nonempty list of valid view indices."""
        self._check_open()
        if view_indices is None:
            return list(range(self._num_views))
        if isinstance(view_indices, Tensor):
            indices = [int(i) for i in view_indices.flatten().tolist()]
        else:
            indices = [int(i) for i in view_indices]
        if not indices:
            raise ValueError("view_indices must contain at least one view index.")
        for idx in indices:
            if idx < 0 or idx >= self._num_views:
                raise IndexError(
                    f"view index {idx} out of range for SceneMemory with {self._num_views} views."
                )
        return indices

    def resolve_chunk_views(self, chunk_views: int | None = None) -> int:
        """Resolve per-step decode chunk size, adapting downward under tight CUDA headroom."""
        self._check_open()
        if chunk_views is not None:
            step = int(chunk_views)
        elif self.backend in ACCELERATED_BACKENDS:
            step = self._config.resolve_accelerated_config(self.backend).decode_chunk_views
        else:
            step = self._config.decode_chunk_views
        if step < 1:
            raise ValueError(f"chunk_views must be positive, got {step}.")
        if chunk_views is None and is_accelerator_device(self.device) and step > 16:
            # Cap automatic decode chunking when live accelerator headroom is tight
            # (e.g. 40 GB GPUs holding weights + streaming AAT cache) without affecting 80 GB GPUs.
            mem_info = device_free_memory_bytes(self.device)
            if mem_info is not None:
                free_bytes, _ = mem_info
                if free_bytes < (14 << 30):
                    device_empty_cache(self.device)
                    mem_info = device_free_memory_bytes(self.device)
                    if mem_info is not None:
                        free_bytes, _ = mem_info
                        if free_bytes < (6 << 30):
                            step = min(step, 16)
                        elif free_bytes < (14 << 30):
                            step = min(step, 32)
        return step

    # ------------------------------------------------------------------
    # Causal extension
    # ------------------------------------------------------------------

    @torch.no_grad()
    def extend(self, new_images: Tensor) -> SceneMemory:
        """Consolidate ``new_images`` as one causal group, lazily promoting the AAT KV cache."""
        self._check_open()
        normalized = self._model._validate_images(new_images)
        if tuple(normalized.shape[2:]) != self._image_hw:
            raise ValueError(
                f"extend() images must match SceneMemory resolution {self._image_hw}, "
                f"got {tuple(normalized.shape[2:])}."
            )

        encode_chunk = (
            self._config.resolve_accelerated_config(self.backend).encode_batch_views
            if self.backend in ACCELERATED_BACKENDS
            else self._config.encode_chunk_views
        )
        archive_device = (
            torch.device("cpu")
            if (
                self._config.offload_query_features_to_cpu
                and not is_unified_memory_device(self.device)
            )
            else self.device
        )
        archive_dtype = self.compute_dtype if self.backend in ACCELERATED_BACKENDS else None
        (
            memory_tokens,
            new_query_features,
            new_query_buffer,
            new_cls_tokens,
            new_frame_summaries,
        ) = _encode_memory_and_query_features(
            self._model,
            normalized,
            tokens_per_view=self._tokens_per_view,
            patch_grid_hw=self._patch_grid_hw,
            compute_dtype=self.compute_dtype,
            encode_chunk=encode_chunk,
            device=self.device,
            archive_device=archive_device,
            memory_tokens_on_pinned_cpu=False,
            archive_dtype=archive_dtype,
        )

        self._backend.extend(
            memory_tokens,
            tokens_per_view=self._tokens_per_view,
            patch_grid_hw=self._patch_grid_hw,
        )
        del memory_tokens
        old_views = self._num_views
        self._query_features.extend(new_query_features)
        self._query_groups.append(
            (old_views, old_views + len(new_query_features), new_query_buffer)
        )
        if self._cls_tokens is None:
            self._cls_tokens = new_cls_tokens
        else:
            self._cls_tokens = torch.cat(
                [self._cls_tokens, new_cls_tokens.to(self._cls_tokens.device)], dim=0
            )
        self._frame_summaries = torch.cat([self._frame_summaries, new_frame_summaries], dim=0)
        if self._view_images_u8:
            self._view_images_u8.append(_images_to_u8_cpu(normalized))
        self._num_views += len(new_query_features)
        self._version += 1
        self._cached_patch_means = None
        self._epoch_cache.clear()
        return self


def build_scene_memory(
    model: Memor,
    images: Tensor,
    config: InferenceConfig,
) -> SceneMemory:
    """Encode ``images``, consolidate them bidirectionally, and construct a :class:`SceneMemory`."""
    normalized = model._validate_images(images)
    num_views = normalized.shape[0]
    image_hw = (int(normalized.shape[2]), int(normalized.shape[3]))
    patch_grid_hw = (
        image_hw[0] // model.config.patch_size,
        image_hw[1] // model.config.patch_size,
    )
    tokens_per_view = patch_grid_hw[0] * patch_grid_hw[1] + 1
    device = model.device
    resolved_backend = config.resolve_backend(device)
    compute_dtype = config.resolve_compute_dtype(device)

    # Fold and/or W8A16-quantize before view encoding so the encoder stack benefits immediately.
    folded_scales = 0
    uses_w8a16, _ = config.resolve_quantization(resolved_backend)
    if resolved_backend in ACCELERATED_BACKENDS:
        if model.training:
            model.eval()
        folded_scales = model.fold_weights_()
    if uses_w8a16 and not has_w8a16_weights(model):
        if model.training:
            model.eval()
        quantize_model_weights(model)

    accel_cfg = (
        config.resolve_accelerated_config(resolved_backend)
        if resolved_backend in ACCELERATED_BACKENDS
        else None
    )
    encode_chunk = (
        accel_cfg.encode_batch_views if accel_cfg is not None else config.encode_chunk_views
    )
    total_tokens = num_views * tokens_per_view
    host_threshold = (
        accel_cfg.host_residual_above_tokens
        if accel_cfg is not None
        else (config.host_residual_above_tokens if resolved_backend == "exact_optimized" else None)
    )
    memory_tokens_on_pinned_cpu = (
        is_accelerator_device(device)
        and not is_unified_memory_device(device)
        and host_threshold is not None
        and total_tokens > host_threshold
    )
    archive_device = (
        torch.device("cpu")
        if (config.offload_query_features_to_cpu and not is_unified_memory_device(device))
        else device
    )
    archive_dtype = compute_dtype if resolved_backend in ACCELERATED_BACKENDS else None

    (
        memory_tokens,
        query_features,
        query_buffer,
        cls_tokens,
        frame_summaries,
    ) = _encode_memory_and_query_features(
        model,
        normalized,
        tokens_per_view=tokens_per_view,
        patch_grid_hw=patch_grid_hw,
        compute_dtype=compute_dtype,
        encode_chunk=encode_chunk,
        device=device,
        archive_device=archive_device,
        memory_tokens_on_pinned_cpu=memory_tokens_on_pinned_cpu,
        archive_dtype=archive_dtype,
    )

    backend = build_memory_backend(
        model,
        memory_tokens,
        tokens_per_view=tokens_per_view,
        patch_grid_hw=patch_grid_hw,
        config=config,
        compute_dtype=compute_dtype,
        folded_scales=folded_scales,
    )
    del memory_tokens
    return SceneMemory(
        model=model,
        image_hw=image_hw,
        patch_grid_hw=patch_grid_hw,
        tokens_per_view=tokens_per_view,
        inference_config=config,
        backend=backend,
        query_features=query_features,
        query_groups=[(0, num_views, query_buffer)],
        cls_tokens=cls_tokens,
        frame_summaries=frame_summaries,
        view_images_u8=[_images_to_u8_cpu(normalized)],
    )
