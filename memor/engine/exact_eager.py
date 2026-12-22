# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plain-PyTorch reference AAT execution backend (``backend="exact_eager"``).

Intended as the readable, zero-quantization reference oracle:
- ``build`` runs unchunked single-pass bidirectional consolidation and retains
  raw FP32 final AAT embeddings (zero AAT exporter calls and zero VCT
  projection until downstream decoders run).
- ``extend`` lazily exports the 8 AAT KV sites from the retained FP32 initial
  embeddings on first call, consolidates the incoming views as one causal group,
  and appends the new raw AAT embeddings and AAT KV entries.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from memor.config import InferenceConfig, ResolvedBackend
from memor.engine.exact_optimized import slice_raw_embedding_chunks
from memor.engine.quantization import has_w8a16_weights, quantize_model_weights
from memor.kernels.attention import combine_attention_outputs, dense_attention
from memor.kernels.sparse_attention import (
    block_sparse_attention,
    compute_block_means,
    select_topk_blocks,
)

if TYPE_CHECKING:
    from memor.models.memor import Memor


class ExactEagerMemoryBackend:
    """Plain-PyTorch reference AAT backend retaining FP32 raw embeddings + lazy AAT KV."""

    name: ResolvedBackend = "exact_eager"

    def __init__(
        self,
        *,
        model: Memor,
        config: InferenceConfig,
        compute_dtype: torch.dtype,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
        initial_embeddings: Tensor,
    ) -> None:
        self._model = model
        self._config = config
        self._device = model.device
        self._compute_dtype = compute_dtype
        self._tokens_per_view = tokens_per_view
        self._patch_grid_hw = patch_grid_hw
        self._retain_device = initial_embeddings.device
        self._memory_embeddings: list[Tensor] = [initial_embeddings]
        self._aat_k: list[Tensor] | None = None
        self._aat_v: list[Tensor] | None = None
        self._aat_means: list[Tensor] | None = None

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        model: Memor,
        memory_tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
        config: InferenceConfig,
        compute_dtype: torch.dtype,
    ) -> ExactEagerMemoryBackend:
        """Build exact_eager scene memory via single-pass bidirectional consolidation."""
        uses_w8a16, _ = config.resolve_quantization("exact_eager")
        if uses_w8a16 and not has_w8a16_weights(model):
            model.eval()
            quantize_model_weights(model)
        num_views = memory_tokens.shape[0]
        total_tokens = num_views * tokens_per_view
        final_embeddings = model.consolidator.forward_bidirectional(
            memory_tokens.reshape(1, total_tokens, model.config.embed_dim),
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            compute_dtype=compute_dtype,
            routing=config.routing,
        ).reshape(total_tokens, model.config.embed_dim)

        retain_device = (
            torch.device("cpu")
            if config.offload_query_features_to_cpu and model.device.type != "cpu"
            else model.device
        )
        # Keep initial final embeddings in FP32 so exact_eager stays an exact reference oracle.
        initial_embeddings = final_embeddings.to(retain_device)

        return cls(
            model=model,
            config=config,
            compute_dtype=compute_dtype,
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            initial_embeddings=initial_embeddings,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def compute_dtype(self) -> torch.dtype:
        return self._compute_dtype

    @property
    def has_causal_cache(self) -> bool:
        return self._aat_k is not None

    @property
    def total_memory_tokens(self) -> int:
        return sum(int(chunk.shape[0]) for chunk in self._memory_embeddings)

    @torch.no_grad()
    def iter_memory_embeddings(self, chunk_tokens: int = 32_768) -> Iterator[tuple[Tensor, bool]]:
        """Yield raw consolidated FP32 AAT memory slices ``(chunk_on_device, False)``."""
        step = max(1, int(chunk_tokens))
        for block in self._memory_embeddings:
            num_rows = block.shape[0]
            for start in range(0, num_rows, step):
                part = block[start : start + step]
                if part.device != self._device:
                    part = part.to(self._device, non_blocking=part.is_pinned())
                yield part, False

    @torch.no_grad()
    def memory_tokens_slice(self, start_token: int, end_token: int) -> Tensor:
        """Return raw unstandardized final AAT embeddings ``[start_token:end_token]``."""
        if not self._memory_embeddings:
            raise RuntimeError("SceneMemory AAT tokens are unavailable (memory has been closed).")
        return slice_raw_embedding_chunks(self._memory_embeddings, start_token, end_token)

    def statistics(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "has_causal_cache": self.has_causal_cache,
            "total_memory_tokens": self.total_memory_tokens,
        }

    def resize_aat_cache(self, budget_bytes: int) -> int:
        """No-op for ``exact_eager`` (materialized reference cache, no budgeted page pool)."""
        if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes < 0:
            raise ValueError(f"budget_bytes must be a nonnegative int, got {budget_bytes!r}.")
        return 0

    @torch.no_grad()
    def _ensure_causal_cache(self) -> None:
        """Lazily export the 8 AAT KV sites from retained initial embeddings on first extend."""
        if self._aat_k is not None:
            return
        assert self._memory_embeddings
        init_embeddings = self._memory_embeddings[0].to(self._device, non_blocking=True)
        site_k, site_v = self._model.consolidator.kv_exporter.export_eager(
            init_embeddings,
            num_heads=self._model.config.num_heads,
            rope_periods=self._model.consolidator.rope_periods,
            patch_grid_hw=self._patch_grid_hw,
            tokens_per_view=self._tokens_per_view,
            norm_eps=self._model.config.norm_eps,
            compute_dtype=self._compute_dtype,
            norm_folded=self._model.consolidator.exporter_norm_folded,
        )
        block_size = self._model.config.sparse_block_size
        self._aat_k = site_k
        self._aat_v = site_v
        self._aat_means = [compute_block_means(k.unsqueeze(0), block_size)[0] for k in site_k]

    @torch.no_grad()
    def _attend_global(
        self,
        site: int,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        topk: int,
        use_sparse: bool,
        scale: float,
    ) -> Tensor:
        """Global AAT read over ``[historical ; current]`` K/V for one odd layer."""
        assert self._aat_k is not None and self._aat_v is not None and self._aat_means is not None
        hist_k = self._aat_k[site]
        hist_v = self._aat_v[site]
        if not use_sparse:
            all_k = torch.cat((hist_k, k), dim=0)
            all_v = torch.cat((hist_v, v), dim=0)
            return dense_attention(
                q.unsqueeze(0),
                all_k.unsqueeze(0),
                all_v.unsqueeze(0),
                scale=scale,
            )[0]

        block_size = self._model.config.sparse_block_size
        hist_means = self._aat_means[site]
        hist_blocks = hist_means.shape[0]
        cur_means = compute_block_means(k.unsqueeze(0), block_size)
        selected = select_topk_blocks(
            q.unsqueeze(0),
            cur_means,
            topk,
            cache_means=hist_means.unsqueeze(0),
            score_chunk_tokens=self._model.consolidator.sparse_policy.score_chunk_tokens,
        )
        # History and current groups keep independent block boundaries (partial tail blocks).
        hist_sel = torch.where(selected < hist_blocks, selected, -1)
        cur_sel = torch.where(selected >= hist_blocks, selected - hist_blocks, -1)
        out_hist, lse_hist = block_sparse_attention(
            q.unsqueeze(0),
            hist_k.unsqueeze(0),
            hist_v.unsqueeze(0),
            hist_sel,
            block_size,
            scale=scale,
            return_lse=True,
        )
        out_cur, lse_cur = block_sparse_attention(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            cur_sel,
            block_size,
            scale=scale,
            return_lse=True,
        )
        combined, _ = combine_attention_outputs(out_hist, lse_hist, out_cur, lse_cur)
        return combined[0].to(q.dtype)

    @torch.no_grad()
    def extend(
        self,
        memory_tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
    ) -> None:
        """Consolidate ``memory_tokens`` as one causal group and append AAT embeddings & KV."""
        self._ensure_causal_cache()
        assert self._aat_k is not None and self._aat_v is not None and self._aat_means is not None

        old_tokens = self.total_memory_tokens
        final_embeddings = self._model.consolidator.forward_causal_group(
            memory_tokens,
            tokens_per_view=tokens_per_view,
            patch_grid_hw=patch_grid_hw,
            cache_tokens=old_tokens,
            global_attention_fn=self._attend_global,
            compute_dtype=self._compute_dtype,
            routing=self._config.routing,
        ).reshape(-1, self._model.config.embed_dim)

        self._memory_embeddings.append(final_embeddings.to(self._retain_device))

        new_aat_k, new_aat_v = self._model.consolidator.kv_exporter.export_eager(
            final_embeddings,
            num_heads=self._model.config.num_heads,
            rope_periods=self._model.consolidator.rope_periods,
            patch_grid_hw=patch_grid_hw,
            tokens_per_view=tokens_per_view,
            norm_eps=self._model.config.norm_eps,
            compute_dtype=self._compute_dtype,
            norm_folded=self._model.consolidator.exporter_norm_folded,
        )
        block_size = self._model.config.sparse_block_size
        first_dirty = old_tokens // block_size
        for site in range(len(self._aat_k)):
            self._aat_k[site] = torch.cat((self._aat_k[site], new_aat_k[site]), dim=0)
            self._aat_v[site] = torch.cat((self._aat_v[site], new_aat_v[site]), dim=0)
            tail_means = compute_block_means(
                self._aat_k[site][first_dirty * block_size :].unsqueeze(0), block_size
            )[0]
            self._aat_means[site] = (
                tail_means
                if first_dirty == 0
                else torch.cat((self._aat_means[site][:first_dirty], tail_means), dim=0)
            )

    def close(self) -> None:
        self._memory_embeddings.clear()
        self._aat_k = None
        self._aat_v = None
        self._aat_means = None
