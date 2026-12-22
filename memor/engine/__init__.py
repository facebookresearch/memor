# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interchangeable minimal AAT execution backends (exact_eager, exact_optimized, accelerated*)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from torch import Tensor

from memor.config import ACCELERATED_BACKENDS, InferenceConfig, ResolvedBackend

from .accelerated import (
    AcceleratedMemoryBackend,
    SharedVCTMemoryBank,
    run_accelerated_bidirectional,
)
from .exact_eager import ExactEagerMemoryBackend
from .exact_optimized import (
    EmbeddingBank,
    ExactOptimizedMemoryBackend,
    KVProjector,
    ProjectedKVCache,
    attend_cached_kv,
    resolve_cache_budget,
    run_bidirectional_chunked,
)
from .quantization import (
    QUANTIZATION_MODES,
    QuantizedWeightReport,
    W8A16Linear,
    W8A16PackedKVExporter,
    has_w8a16_weights,
    normalize_quantize_option,
    quantize_model_weights,
    resolve_quantization_mode,
)

if TYPE_CHECKING:
    from memor.models.memor import Memor


@runtime_checkable
class MemoryBackend(Protocol):
    """Minimal AAT execution backend interface powering :class:`SceneMemory`.

    Produces and stores consolidated raw AAT memory tokens plus an optional
    lazy 8-site causal AAT KV cache for :meth:`extend`. Downstream decoders
    independently project these raw tokens into their own KV / memory banks.
    """

    name: ResolvedBackend

    @property
    def device(self) -> torch.device: ...

    @property
    def compute_dtype(self) -> torch.dtype: ...

    @property
    def has_causal_cache(self) -> bool: ...

    @property
    def total_memory_tokens(self) -> int: ...

    def iter_memory_embeddings(
        self, chunk_tokens: int = 32_768
    ) -> Iterator[tuple[Tensor, bool]]: ...

    def memory_tokens_slice(self, start_token: int, end_token: int) -> Tensor: ...

    def statistics(self) -> dict[str, Any]: ...

    def resize_aat_cache(self, budget_bytes: int) -> int: ...

    def extend(
        self,
        memory_tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
    ) -> None: ...

    def close(self) -> None: ...


def build_memory_backend(
    model: Memor,
    memory_tokens: Tensor,
    *,
    tokens_per_view: int,
    patch_grid_hw: tuple[int, int],
    config: InferenceConfig,
    compute_dtype: torch.dtype,
    folded_scales: int = 0,
) -> MemoryBackend:
    """Dispatch initial scene-memory construction to the resolved execution backend."""
    resolved = config.resolve_backend(model.device)
    if resolved == "exact_eager":
        return ExactEagerMemoryBackend.build(
            model,
            memory_tokens,
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            config=config,
            compute_dtype=compute_dtype,
        )
    if resolved in ACCELERATED_BACKENDS:
        return AcceleratedMemoryBackend.build(
            model,
            memory_tokens,
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            config=config,
            compute_dtype=compute_dtype,
            backend_name=resolved,
            folded_scales=folded_scales,
        )
    return ExactOptimizedMemoryBackend.build(
        model,
        memory_tokens,
        tokens_per_view=tokens_per_view,
        patch_grid_hw=patch_grid_hw,
        config=config,
        compute_dtype=compute_dtype,
    )


__all__ = [
    "QUANTIZATION_MODES",
    "AcceleratedMemoryBackend",
    "EmbeddingBank",
    "ExactEagerMemoryBackend",
    "ExactOptimizedMemoryBackend",
    "KVProjector",
    "MemoryBackend",
    "ProjectedKVCache",
    "QuantizedWeightReport",
    "SharedVCTMemoryBank",
    "W8A16Linear",
    "W8A16PackedKVExporter",
    "attend_cached_kv",
    "build_memory_backend",
    "has_w8a16_weights",
    "normalize_quantize_option",
    "quantize_model_weights",
    "resolve_cache_budget",
    "resolve_quantization_mode",
    "run_accelerated_bidirectional",
    "run_bidirectional_chunked",
]
