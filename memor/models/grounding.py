# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone 3D referring language grounding head for Memor.

Architecture:
- Fine-tuned Jina-CLIP-v1 ALiBi BERT text encoder (:class:`JinaBertTextEncoder`)
  producing contextual token features ``[Q, L_t, 768]``.
- FP32 geometric & optional camera projectors:
  ``point_projection`` (XYZ -> 4096), ``rotation_projection`` (XYZW -> 4096),
  ``translation_projection`` (XYZ -> 4096), plus ``text_projection`` (768 -> 4096).
- Dual-stream 4-layer CA-only VCT decoder with 4 dedicated per-layer KV exporters
  shared between the ``language`` and ``points`` streams:
  1. Language stream reads scene-memory KV ``(K_mem[l], V_mem[l])``.
  2. Point stream performs one joint softmax over ``(K_mem[l], V_mem[l])`` and live
     updated language ``(K_lang[l], V_lang[l])`` via exact two-bank LSE merging
     (:func:`dense_attention_with_lse` + :func:`combine_attention_outputs`).
- FP32 ``points_norm`` + ``readout`` projecting each queried 3D point to a logit.

Memory contract:
- Loaded independently via :class:`memor.decoders.GroundingDecoder` only when needed.
- Grounding KV banks are NEVER persisted on :class:`SceneMemory`; they are
  reconstructed ephemerally from consolidated memory tokens and freed on return.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memor._device import device_free_memory_bytes, is_accelerator_device
from memor.config import GroundingConfig
from memor.kernels.attention import (
    combine_attention_outputs,
    dense_attention,
    dense_attention_with_lse,
)
from memor.models.blocks import (
    VCTBlock,
    ZeroCenteredHeadwiseRMSNorm,
    apply_linear,
)
from memor.models.grounding_text import BertWordPieceTokenizer, JinaBertTextEncoder

DEFAULT_GROUNDING_HEAD_FILENAME = "grounding_head.safetensors"
DEFAULT_GROUNDING_HEAD_CONFIG_FILENAME = "grounding_head_config.json"

# Signature yielding consolidated scene-memory token chunks:
# (chunk_tokens: int) -> Iterator[(embeddings [M, C] on model device, is_standardized: bool)].
MemoryEmbeddingIterFn = Callable[[int], Iterator[tuple[Tensor, bool]]]

_DEFAULT_MEMORY_PROJECTION_CHUNK_TOKENS = 16_384
_DEFAULT_CPU_EPHEMERAL_KV_BUDGET_BYTES = 4 << 30
_CUDA_EPHEMERAL_KV_FREE_FRACTION = 0.45
_CUDA_EPHEMERAL_KV_RESERVE_BYTES = 4 << 30
_POINT_SUPER_BATCH_BYTES = 256 << 20
_STREAMED_MEM_KV_CHUNK_BYTES = 256 << 20


class GroundingLayerKVExporter(nn.Module):
    """Per-layer KV exporter shared between the grounding language and point streams."""

    def __init__(self, config: GroundingConfig) -> None:
        super().__init__()
        self.dim = config.dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.norm_y = nn.LayerNorm(config.dim, eps=config.norm_eps)
        self.projk = nn.Linear(config.dim, config.dim, bias=config.qkv_bias)
        self.projv = nn.Linear(config.dim, config.dim, bias=config.qkv_bias)
        self.k_norm: nn.Module = (
            ZeroCenteredHeadwiseRMSNorm(config.head_dim, eps=config.qk_norm_eps)
            if config.qk_norm
            else nn.Identity()
        )
        self.norm_folded = False

    @torch.no_grad()
    def forward(
        self,
        embeddings: Tensor,
        *,
        compute_dtype: torch.dtype,
        is_standardized: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Project ``(..., C)`` tokens into ``(..., H, D)`` ``(keys, values)``."""
        leading = embeddings.shape[:-1]
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            if is_standardized:
                if self.norm_folded:
                    normed = embeddings.float()
                else:
                    normed = (
                        embeddings.float() * self.norm_y.weight.float() + self.norm_y.bias.float()
                    )
            else:
                weight = None if self.norm_folded else self.norm_y.weight.float()
                bias = None if self.norm_folded else self.norm_y.bias.float()
                normed = F.layer_norm(
                    embeddings.float(), (self.dim,), weight, bias, self.norm_y.eps
                )
            k = apply_linear(normed, self.projk, compute_dtype)
            v = apply_linear(normed, self.projv, compute_dtype)
            k = self.k_norm(k.reshape(*leading, self.num_heads, self.head_dim))
            v = v.reshape(*leading, self.num_heads, self.head_dim)
        return k, v


def _attend_masked_language_with_lse(
    q: Tensor,
    k_lang: Tensor,
    v_lang: Tensor,
    lengths: Tensor,
    *,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Exact masked attention of ``q [Q, P, H, D]`` over ``(k_lang, v_lang) [Q, L, H, D]``.

    Returns ``(out [Q, P, H, D] in q.dtype, lse [Q, H, P] in FP32)`` with positions
    ``>= lengths[q]`` strictly masked out of the softmax.
    """
    _, _, _, _ = q.shape
    max_len = k_lang.shape[1]
    with torch.autocast(device_type=q.device.type, enabled=False):
        q_f = q.transpose(1, 2).float()  # (Q, H, P, D)
        k_f = k_lang.transpose(1, 2).float()  # (Q, H, L, D)
        v_f = v_lang.transpose(1, 2).float()  # (Q, H, L, D)
        scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale  # (Q, H, P, L)
        valid = torch.arange(max_len, device=q.device)[None, :] < lengths[:, None]  # (Q, L)
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # (Q, H, P)
        safe_lse = torch.where(torch.isneginf(lse), torch.zeros_like(lse), lse)
        probs = torch.exp(scores - safe_lse.unsqueeze(-1))
        probs = torch.where(valid[:, None, None, :], probs, torch.zeros_like(probs))
        out = torch.matmul(probs, v_f).transpose(1, 2).to(q.dtype).contiguous()
    return out, lse


def _resolve_ephemeral_kv_budget(
    device: torch.device,
    override_bytes: int | None,
) -> int:
    """Choose a safe transient KV budget for one ``GroundingDecoder.decode`` call."""
    if override_bytes is not None:
        return max(0, int(override_bytes))
    if not is_accelerator_device(device):
        return _DEFAULT_CPU_EPHEMERAL_KV_BUDGET_BYTES
    mem_info = device_free_memory_bytes(device)
    if mem_info is None:
        return _DEFAULT_CPU_EPHEMERAL_KV_BUDGET_BYTES
    free_bytes, total_bytes = mem_info
    reserve = min(_CUDA_EPHEMERAL_KV_RESERVE_BYTES, int(total_bytes * 0.15))
    return int(max(0, free_bytes - reserve) * _CUDA_EPHEMERAL_KV_FREE_FRACTION)


class GroundingHead(nn.Module):
    """Standalone Memor 3D referring language grounding head (text encoder + 4-layer VCT)."""

    def __init__(
        self,
        config: GroundingConfig | None = None,
        *,
        tokenizer: BertWordPieceTokenizer | None = None,
    ) -> None:
        super().__init__()
        self.config = config or GroundingConfig()
        cfg = self.config
        self.layer_scale_folded = False

        self.text_encoder = JinaBertTextEncoder(cfg, tokenizer=tokenizer)
        self.kv_exporters = nn.ModuleList([GroundingLayerKVExporter(cfg) for _ in range(cfg.depth)])
        self.language_blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=cfg.dim,
                    num_heads=cfg.num_heads,
                    mlp_hidden_dim=cfg.resolved_mlp_hidden_dim,
                    with_self_attention=False,
                    qkv_bias=cfg.qkv_bias,
                    layer_scale_init=cfg.layer_scale_init,
                    norm_eps=cfg.norm_eps,
                    qk_norm_eps=cfg.qk_norm_eps,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.point_blocks = nn.ModuleList(
            [
                VCTBlock(
                    dim=cfg.dim,
                    num_heads=cfg.num_heads,
                    mlp_hidden_dim=cfg.resolved_mlp_hidden_dim,
                    with_self_attention=False,
                    qkv_bias=cfg.qkv_bias,
                    layer_scale_init=cfg.layer_scale_init,
                    norm_eps=cfg.norm_eps,
                    qk_norm_eps=cfg.qk_norm_eps,
                )
                for _ in range(cfg.depth)
            ]
        )
        if not cfg.qk_norm:
            for block in (*self.language_blocks, *self.point_blocks):
                block.cross_attn.q_norm = nn.Identity()

        self.points_norm = nn.LayerNorm(cfg.dim, eps=cfg.norm_eps)
        self.text_projection = nn.Linear(cfg.text_dim, cfg.dim, bias=True)
        self.point_projection = nn.Sequential(
            nn.Linear(3, cfg.dim),
            nn.GELU(),
            nn.Linear(cfg.dim, cfg.dim),
        )
        self.rotation_projection: nn.Sequential | None = (
            nn.Sequential(nn.Linear(4, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim))
            if cfg.camera_encoding in ("rotation", "rotation_translation")
            else None
        )
        self.translation_projection: nn.Sequential | None = (
            nn.Sequential(nn.Linear(3, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim))
            if cfg.camera_encoding == "rotation_translation"
            else None
        )
        self.readout = nn.Linear(cfg.dim, 1, bias=True)

        # Prompt-only text cache (never caches scene KV).
        self._cached_prompt_key: tuple[tuple[str, ...], str, torch.dtype] | None = None
        self._cached_prompt_features: Tensor | None = None
        self._cached_prompt_lengths: list[int] | None = None

    @property
    def device(self) -> torch.device:
        return self.readout.weight.device

    def clear_prompt_cache(self) -> None:
        """Clear cached text-encoder prompt embeddings."""
        self._cached_prompt_key = None
        self._cached_prompt_features = None
        self._cached_prompt_lengths = None

    @torch.no_grad()
    def encode_prompts(
        self,
        prompts: Sequence[str],
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[Tensor, list[int]]:
        """Encode prompts through Jina-BERT + ``text_projection`` (cached per prompt tuple)."""
        phrases = tuple(str(p).strip() for p in prompts)
        if not phrases or any(not p for p in phrases):
            raise ValueError("Provide at least one nonempty text prompt.")
        cache_key = (phrases, str(self.device), compute_dtype)
        if (
            self._cached_prompt_key == cache_key
            and self._cached_prompt_features is not None
            and self._cached_prompt_lengths is not None
        ):
            return self._cached_prompt_features, list(self._cached_prompt_lengths)

        text_hidden, lengths = self.text_encoder(phrases, compute_dtype=compute_dtype)
        with torch.autocast(device_type=self.device.type, enabled=False):
            projected = apply_linear(text_hidden, self.text_projection, compute_dtype).float()
        self._cached_prompt_key = cache_key
        self._cached_prompt_features = projected
        self._cached_prompt_lengths = list(lengths)
        return projected, list(lengths)

    @torch.no_grad()
    def _embed_points(
        self,
        xyz: Tensor,
        camera_embedding: Tensor | None,
    ) -> Tensor:
        """Embed ``xyz [P, 3]`` in FP32 and add optional per-prompt ``camera_embedding [Q, C]``."""
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            pts = self.point_projection(xyz.float())  # (P, C)
            if camera_embedding is None:
                return pts.unsqueeze(0)  # (1, P, C)
            return pts.unsqueeze(0) + camera_embedding.unsqueeze(1)  # (Q, P, C)

    @torch.no_grad()
    def _embed_camera(
        self,
        camera_features: Tensor | None,
        *,
        use_translation: bool,
    ) -> Tensor | None:
        """Embed optional ``[Q, 7]`` native ``[t(3), q_xyzw(4)]`` camera poses in FP32."""
        if camera_features is None or self.rotation_projection is None:
            return None
        with torch.autocast(device_type=camera_features.device.type, enabled=False):
            cam_f = camera_features.float()
            cam = self.rotation_projection(cam_f[:, 3:])
            if self.translation_projection is not None and use_translation:
                cam = cam + self.translation_projection(cam_f[:, :3])
            return cam

    @torch.no_grad()
    def _project_layer_kv(
        self,
        layer_idx: int,
        iter_memory_embeddings: MemoryEmbeddingIterFn,
        total_memory_tokens: int,
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Reconstruct ephemeral ``(K_mem, V_mem)`` ``[T, H, D]`` for one grounding layer."""
        cfg = self.config
        exporter = self.kv_exporters[layer_idx]
        k_bank = torch.empty(
            (total_memory_tokens, cfg.num_heads, cfg.head_dim),
            device=self.device,
            dtype=compute_dtype,
        )
        v_bank = torch.empty_like(k_bank)
        offset = 0
        for chunk, is_std in iter_memory_embeddings(_DEFAULT_MEMORY_PROJECTION_CHUNK_TOKENS):
            n = chunk.shape[0]
            k_part, v_part = exporter(chunk, compute_dtype=compute_dtype, is_standardized=is_std)
            k_bank[offset : offset + n].copy_(k_part)
            v_bank[offset : offset + n].copy_(v_part)
            del k_part, v_part
            offset += n
        if offset != total_memory_tokens:
            raise RuntimeError(
                f"Expected {total_memory_tokens} scene memory tokens, received {offset}."
            )
        return k_bank, v_bank

    @torch.no_grad()
    def _project_all_layers_kv(
        self,
        iter_memory_embeddings: MemoryEmbeddingIterFn,
        total_memory_tokens: int,
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Reconstruct ephemeral ``(K_mem[0..L-1], V_mem[0..L-1])`` in one embedding sweep."""
        cfg = self.config
        k_banks = [
            torch.empty(
                (total_memory_tokens, cfg.num_heads, cfg.head_dim),
                device=self.device,
                dtype=compute_dtype,
            )
            for _ in range(cfg.depth)
        ]
        v_banks = [torch.empty_like(k) for k in k_banks]
        offset = 0
        for chunk, is_std in iter_memory_embeddings(_DEFAULT_MEMORY_PROJECTION_CHUNK_TOKENS):
            n = chunk.shape[0]
            for layer_idx, exporter in enumerate(self.kv_exporters):
                k_part, v_part = exporter(
                    chunk, compute_dtype=compute_dtype, is_standardized=is_std
                )
                k_banks[layer_idx][offset : offset + n].copy_(k_part)
                v_banks[layer_idx][offset : offset + n].copy_(v_part)
                del k_part, v_part
            offset += n
        if offset != total_memory_tokens:
            raise RuntimeError(
                f"Expected {total_memory_tokens} scene memory tokens, received {offset}."
            )
        return k_banks, v_banks

    @torch.no_grad()
    def _run_language_layer_resident(
        self,
        layer_idx: int,
        lang: Tensor,
        k_mem: Tensor,
        v_mem: Tensor,
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Update ``lang [Q, L_t, C]`` against resident ``(k_mem, v_mem)`` and export lang KV."""
        k_mem_b = k_mem.unsqueeze(0)
        v_mem_b = v_mem.unsqueeze(0)

        def _lang_kv_read(q_flat: Tensor, softmax_scale: float) -> Tensor:
            return dense_attention(q_flat.unsqueeze(0), k_mem_b, v_mem_b, scale=softmax_scale)[0]

        updated = self.language_blocks[layer_idx](
            lang,
            _lang_kv_read,
            compute_dtype=compute_dtype,
            layer_scale_folded=self.layer_scale_folded,
        )
        k_lang, v_lang = self.kv_exporters[layer_idx](
            updated, compute_dtype=compute_dtype, is_standardized=False
        )
        return updated, k_lang, v_lang

    @torch.no_grad()
    def _run_language_layer_streamed(
        self,
        layer_idx: int,
        lang: Tensor,
        iter_memory_embeddings: MemoryEmbeddingIterFn,
        mem_chunk_tokens: int,
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Update ``lang [Q, L_t, C]`` by streaming memory chunks through layer ``layer_idx``."""
        exporter = self.kv_exporters[layer_idx]

        def _streamed_lang_read(q_flat: Tensor, softmax_scale: float) -> Tensor:
            q_b = q_flat.unsqueeze(0)
            acc_out: Tensor | None = None
            acc_lse: Tensor | None = None
            for chunk, is_std in iter_memory_embeddings(mem_chunk_tokens):
                k_part, v_part = exporter(
                    chunk, compute_dtype=compute_dtype, is_standardized=is_std
                )
                out_part, lse_part = dense_attention_with_lse(
                    q_b, k_part.unsqueeze(0), v_part.unsqueeze(0), scale=softmax_scale
                )
                del k_part, v_part
                if acc_out is None:
                    acc_out, acc_lse = out_part.float(), lse_part
                else:
                    assert acc_lse is not None
                    acc_out, acc_lse = combine_attention_outputs(
                        acc_out, acc_lse, out_part, lse_part
                    )
                del out_part, lse_part
            assert acc_out is not None
            return acc_out[0].to(q_flat.dtype)

        updated = self.language_blocks[layer_idx](
            lang,
            _streamed_lang_read,
            compute_dtype=compute_dtype,
            layer_scale_folded=self.layer_scale_folded,
        )
        k_lang, v_lang = exporter(updated, compute_dtype=compute_dtype, is_standardized=False)
        return updated, k_lang, v_lang

    @torch.no_grad()
    def _run_point_layer_resident(
        self,
        layer_idx: int,
        pts: Tensor,
        k_mem: Tensor,
        v_mem: Tensor,
        k_lang: Tensor,
        v_lang: Tensor,
        lengths_dev: Tensor,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Update ``pts [Q, P, C]`` via exact joint softmax over resident memory + live language."""
        num_prompts, num_pts, _ = pts.shape
        k_mem_b = k_mem.unsqueeze(0)
        v_mem_b = v_mem.unsqueeze(0)

        def _joint_kv_read(q_flat: Tensor, softmax_scale: float) -> Tensor:
            # Bank 1: scene memory (all Q * P queries attend to the single shared scene KV bank).
            out_mem, lse_mem = dense_attention_with_lse(
                q_flat.unsqueeze(0), k_mem_b, v_mem_b, scale=softmax_scale
            )
            num_heads, head_dim = q_flat.shape[1], q_flat.shape[2]
            out_mem = out_mem.reshape(num_prompts, num_pts, num_heads, head_dim)
            lse_mem = lse_mem.reshape(num_heads, num_prompts, num_pts).transpose(0, 1)

            # Bank 2: live prompt language tokens (masked per prompt length).
            q_qp = q_flat.reshape(num_prompts, num_pts, num_heads, head_dim)
            out_lang, lse_lang = _attend_masked_language_with_lse(
                q_qp, k_lang, v_lang, lengths_dev, scale=softmax_scale
            )
            combined, _ = combine_attention_outputs(out_mem, lse_mem, out_lang, lse_lang)
            return combined.reshape(num_prompts * num_pts, num_heads, head_dim).to(q_flat.dtype)

        return self.point_blocks[layer_idx](
            pts,
            _joint_kv_read,
            compute_dtype=compute_dtype,
            layer_scale_folded=self.layer_scale_folded,
        )

    @torch.no_grad()
    def _run_point_layer_streamed(
        self,
        layer_idx: int,
        pts: Tensor,
        iter_memory_embeddings: MemoryEmbeddingIterFn,
        mem_chunk_tokens: int,
        k_lang: Tensor,
        v_lang: Tensor,
        lengths_dev: Tensor,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Update ``pts [Q, P, C]`` via online LSE streaming over memory chunks + live language."""
        num_prompts, num_pts, _ = pts.shape
        exporter = self.kv_exporters[layer_idx]

        def _joint_streamed_read(q_flat: Tensor, softmax_scale: float) -> Tensor:
            num_heads, head_dim = q_flat.shape[1], q_flat.shape[2]
            q_qp = q_flat.reshape(num_prompts, num_pts, num_heads, head_dim)
            # Start accumulator with Bank 2 (live prompt language tokens).
            acc_out, acc_lse = _attend_masked_language_with_lse(
                q_qp, k_lang, v_lang, lengths_dev, scale=softmax_scale
            )
            acc_out = acc_out.float()

            q_b = q_flat.unsqueeze(0)
            for chunk, is_std in iter_memory_embeddings(mem_chunk_tokens):
                k_part, v_part = exporter(
                    chunk, compute_dtype=compute_dtype, is_standardized=is_std
                )
                out_part, lse_part = dense_attention_with_lse(
                    q_b, k_part.unsqueeze(0), v_part.unsqueeze(0), scale=softmax_scale
                )
                del k_part, v_part
                out_part = out_part.reshape(num_prompts, num_pts, num_heads, head_dim)
                lse_part = lse_part.reshape(num_heads, num_prompts, num_pts).transpose(0, 1)
                acc_out, acc_lse = combine_attention_outputs(acc_out, acc_lse, out_part, lse_part)
                del out_part, lse_part
            return acc_out.reshape(num_prompts * num_pts, num_heads, head_dim).to(q_flat.dtype)

        return self.point_blocks[layer_idx](
            pts,
            _joint_streamed_read,
            compute_dtype=compute_dtype,
            layer_scale_folded=self.layer_scale_folded,
        )

    @torch.no_grad()
    def _readout_logits(self, pts: Tensor) -> Tensor:
        """Apply FP32 ``points_norm`` and ``readout`` to ``[Q, P, C]`` -> ``[P, Q]`` FP32 logits."""
        with torch.autocast(device_type=pts.device.type, enabled=False):
            normed = F.layer_norm(
                pts.float(),
                (self.config.dim,),
                self.points_norm.weight.float(),
                self.points_norm.bias.float(),
                self.points_norm.eps,
            )
            return self.readout(normed).squeeze(-1).transpose(0, 1).contiguous()

    @torch.no_grad()
    def decode(
        self,
        points_native: Tensor,
        *,
        prompts: Sequence[str],
        iter_memory_embeddings: MemoryEmbeddingIterFn,
        total_memory_tokens: int,
        compute_dtype: torch.dtype,
        camera_features_native: Tensor | None = None,
        use_translation: bool = True,
        point_batch_size: int = 4096,
        prompt_batch_size: int = 8,
        max_ephemeral_kv_bytes: int | None = None,
    ) -> Tensor:
        """Score ``points_native [N, 3]`` against ``prompts`` using ephemeral scene-memory KV.

        Args:
            points_native: ``(N, 3)`` FP32 3D coordinates in Memor's native metric gauge.
            prompts: Sequence of ``Q >= 1`` referring language prompt strings.
            iter_memory_embeddings: Callable yielding consolidated scene-memory token chunks.
            total_memory_tokens: Exact number of consolidated scene-memory tokens ``T``.
            compute_dtype: Compute dtype for cross-attention and MLP GEMMs.
            camera_features_native: Optional ``(1, 7)`` or ``(Q, 7)`` FP32 native metric
                camera poses ``[tx, ty, tz, qx, qy, qz, qw]`` (standardized XYZW).
            use_translation: When False, zero out camera translation conditioning (rotation only).
            point_batch_size: Number of 3D query points processed per point-stream batch.
            prompt_batch_size: Number of text prompts processed jointly per prompt batch.
            max_ephemeral_kv_bytes: Optional cap on transient grounding KV memory (for testing
                or tight VRAM budgets); defaults to an auto-sized fraction of free GPU memory.

        Returns:
            FP32 logits tensor of shape ``(N, Q)`` on ``self.device``.
        """
        if points_native.ndim != 2 or points_native.shape[1] != 3:
            raise ValueError(
                f"Expected points_native of shape (N, 3), got {tuple(points_native.shape)}."
            )
        if point_batch_size < 1 or prompt_batch_size < 1:
            raise ValueError("point_batch_size and prompt_batch_size must be positive.")
        if total_memory_tokens < 1:
            raise ValueError(f"total_memory_tokens must be positive, got {total_memory_tokens}.")

        num_points = points_native.shape[0]
        text_all, lengths_all = self.encode_prompts(prompts, compute_dtype=compute_dtype)
        num_prompts = len(lengths_all)
        if num_points == 0:
            return torch.empty((0, num_prompts), device=self.device, dtype=torch.float32)

        cam_all: Tensor | None = None
        if camera_features_native is not None:
            cam_dev = camera_features_native.to(device=self.device, dtype=torch.float32)
            if cam_dev.shape == (1, 7):
                cam_dev = cam_dev.expand(num_prompts, 7)
            elif cam_dev.shape != (num_prompts, 7):
                raise ValueError(
                    f"camera_features_native must have shape (1, 7) or ({num_prompts}, 7), "
                    f"got {tuple(cam_dev.shape)}."
                )
            cam_all = self._embed_camera(cam_dev, use_translation=use_translation)

        dtype_bytes = torch.empty((), dtype=compute_dtype).element_size()
        layer_kv_bytes = 2 * total_memory_tokens * self.config.dim * dtype_bytes
        all_layers_kv_bytes = self.config.depth * layer_kv_bytes
        kv_budget = _resolve_ephemeral_kv_budget(self.device, max_ephemeral_kv_bytes)

        logits_out = torch.empty((num_points, num_prompts), device=self.device, dtype=torch.float32)

        # Path 1: All depth=4 ephemeral KV banks fit in transient budget -> project once,
        # hoist the 4-layer language stream per prompt batch, stream all point batches, free KV.
        if all_layers_kv_bytes <= kv_budget:
            mem_ks: list[Tensor] = []
            mem_vs: list[Tensor] = []
            try:
                mem_ks, mem_vs = self._project_all_layers_kv(
                    iter_memory_embeddings,
                    total_memory_tokens,
                    compute_dtype=compute_dtype,
                )
                for p_start in range(0, num_prompts, prompt_batch_size):
                    p_end = min(p_start + prompt_batch_size, num_prompts)
                    q_batch = p_end - p_start
                    batch_lengths = lengths_all[p_start:p_end]
                    max_t = max(batch_lengths)
                    lang = text_all[p_start:p_end, :max_t]
                    lengths_dev = torch.tensor(batch_lengths, device=self.device, dtype=torch.long)
                    lang_ks: list[Tensor] = []
                    lang_vs: list[Tensor] = []
                    for layer_idx in range(self.config.depth):
                        lang, k_l, v_l = self._run_language_layer_resident(
                            layer_idx,
                            lang,
                            mem_ks[layer_idx],
                            mem_vs[layer_idx],
                            compute_dtype=compute_dtype,
                        )
                        lang_ks.append(k_l)
                        lang_vs.append(v_l)
                    del lang

                    cam_slice = None if cam_all is None else cam_all[p_start:p_end]
                    for pt_start in range(0, num_points, point_batch_size):
                        pt_end = min(pt_start + point_batch_size, num_points)
                        xyz = points_native[pt_start:pt_end].to(
                            device=self.device, dtype=torch.float32, non_blocking=True
                        )
                        pts = self._embed_points(xyz, cam_slice)
                        if pts.shape[0] == 1 and q_batch > 1:
                            pts = pts.expand(q_batch, -1, -1).contiguous()
                        for layer_idx in range(self.config.depth):
                            pts = self._run_point_layer_resident(
                                layer_idx,
                                pts,
                                mem_ks[layer_idx],
                                mem_vs[layer_idx],
                                lang_ks[layer_idx],
                                lang_vs[layer_idx],
                                lengths_dev,
                                compute_dtype=compute_dtype,
                            )
                        logits_out[pt_start:pt_end, p_start:p_end] = self._readout_logits(pts)
                        del pts, xyz
                    del lang_ks, lang_vs
            finally:
                mem_ks.clear()
                mem_vs.clear()
            return logits_out

        # Path 2: Low-VRAM ephemeral path — layer-by-layer (1 layer KV live at a time) or
        # chunk-streamed memory projection when even 1 layer exceeds transient budget.
        one_layer_fits = layer_kv_bytes <= kv_budget
        mem_chunk_tokens = max(
            1,
            min(
                total_memory_tokens,
                _STREAMED_MEM_KV_CHUNK_BYTES // max(1, 2 * self.config.dim * dtype_bytes),
            ),
        )
        for p_start in range(0, num_prompts, prompt_batch_size):
            p_end = min(p_start + prompt_batch_size, num_prompts)
            q_batch = p_end - p_start
            batch_lengths = lengths_all[p_start:p_end]
            max_t = max(batch_lengths)
            lengths_dev = torch.tensor(batch_lengths, device=self.device, dtype=torch.long)
            cam_slice = None if cam_all is None else cam_all[p_start:p_end]

            # Tile points into bounded super-batches so inter-layer point states stay <= 256 MiB.
            super_pts = max(
                point_batch_size,
                _POINT_SUPER_BATCH_BYTES // max(1, q_batch * self.config.dim * 4),
            )
            super_pts = min(num_points, super_pts)

            # Pre-run language stream once if chunk-streaming; else run inside layer loop below.
            lang_state: Tensor | None = text_all[p_start:p_end, :max_t]
            cached_lang_kv: list[tuple[Tensor, Tensor]] | None = None

            for super_start in range(0, num_points, super_pts):
                super_end = min(super_start + super_pts, num_points)
                xyz_super = points_native[super_start:super_end].to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
                pts_super = self._embed_points(xyz_super, cam_slice)
                if pts_super.shape[0] == 1 and q_batch > 1:
                    pts_super = pts_super.expand(q_batch, -1, -1).contiguous()
                del xyz_super

                if cached_lang_kv is None:
                    cached_lang_kv = []
                for layer_idx in range(self.config.depth):
                    k_mem_l: Tensor | None = None
                    v_mem_l: Tensor | None = None
                    try:
                        if one_layer_fits:
                            k_mem_l, v_mem_l = self._project_layer_kv(
                                layer_idx,
                                iter_memory_embeddings,
                                total_memory_tokens,
                                compute_dtype=compute_dtype,
                            )
                        if len(cached_lang_kv) <= layer_idx:
                            assert lang_state is not None
                            if k_mem_l is not None and v_mem_l is not None:
                                lang_state, k_l, v_l = self._run_language_layer_resident(
                                    layer_idx,
                                    lang_state,
                                    k_mem_l,
                                    v_mem_l,
                                    compute_dtype=compute_dtype,
                                )
                            else:
                                lang_state, k_l, v_l = self._run_language_layer_streamed(
                                    layer_idx,
                                    lang_state,
                                    iter_memory_embeddings,
                                    mem_chunk_tokens,
                                    compute_dtype=compute_dtype,
                                )
                            cached_lang_kv.append((k_l, v_l))
                            if layer_idx == self.config.depth - 1:
                                lang_state = None
                        k_l, v_l = cached_lang_kv[layer_idx]

                        tile_len = pts_super.shape[1]
                        for sub_start in range(0, tile_len, point_batch_size):
                            sub_end = min(sub_start + point_batch_size, tile_len)
                            sub_pts = pts_super[:, sub_start:sub_end]
                            if k_mem_l is not None and v_mem_l is not None:
                                updated_sub = self._run_point_layer_resident(
                                    layer_idx,
                                    sub_pts,
                                    k_mem_l,
                                    v_mem_l,
                                    k_l,
                                    v_l,
                                    lengths_dev,
                                    compute_dtype=compute_dtype,
                                )
                            else:
                                updated_sub = self._run_point_layer_streamed(
                                    layer_idx,
                                    sub_pts,
                                    iter_memory_embeddings,
                                    mem_chunk_tokens,
                                    k_l,
                                    v_l,
                                    lengths_dev,
                                    compute_dtype=compute_dtype,
                                )
                            pts_super[:, sub_start:sub_end].copy_(updated_sub)
                            del updated_sub
                    finally:
                        del k_mem_l, v_mem_l

                for sub_start in range(0, pts_super.shape[1], point_batch_size):
                    sub_end = min(sub_start + point_batch_size, pts_super.shape[1])
                    logits_out[super_start + sub_start : super_start + sub_end, p_start:p_end] = (
                        self._readout_logits(pts_super[:, sub_start:sub_end])
                    )
                del pts_super
            cached_lang_kv = None
        return logits_out
