# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Memory-Conditioned Alternating Attention Transformer (SparseAAT, 16 layers).

Even layers (0, 2, ..., 14) run dense within-view self-attention; odd layers
(1, 3, ..., 15) run global cross-view attention (plus causal memory K/V during
streaming extension) with MoBA mean-K sparse routing.

All blocks operate on patch-first tokens ``[H_p*W_p patches, 1 cls_token]``
with an FP32 residual stream and patch-first 2D axial RoPE (trailing CLS
unrotated). Eight independent KV exporters project the final AAT output for
each odd global layer during causal extension.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memor._device import is_accelerator_device
from memor.config import MemorConfig, RoutingMode, SparseRoutingPolicy
from memor.kernels.attention import dense_attention
from memor.kernels.kv_projection import ExporterSpec, PatchRoPESpec
from memor.kernels.quantization import triton_is_usable
from memor.kernels.rope import apply_rope_2d, apply_rope_2d_single, make_rope_periods
from memor.kernels.sparse_attention import (
    block_sparse_attention,
    compute_block_means,
    select_topk_blocks,
)
from memor.models.blocks import SelfAttentionBlock, apply_linear, linear_in_dtype


class PackedKVExporter(nn.Module):
    """Packed K-first exporter owning the 8 independent AAT global-layer KV projections.

    Rows of ``weight`` (and optional ``bias``) are ordered
    ``[K_0, ..., K_{S-1}, V_0, ..., V_{S-1}]`` with ``dim`` rows per site.
    ``norm_weight`` and ``norm_bias`` are flattened ``[S * dim]`` per-site
    LayerNorm affines shared between each site's K and V rows.
    """

    def __init__(self, dim: int, num_sites: int, *, bias: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.num_sites = num_sites
        self.weight = nn.Parameter(torch.empty(2 * num_sites * dim, dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(2 * num_sites * dim))
        else:
            self.register_parameter("bias", None)
        self.norm_weight = nn.Parameter(torch.ones(num_sites * dim))
        self.norm_bias = nn.Parameter(torch.zeros(num_sites * dim))

    def exporter_specs(
        self,
        *,
        num_heads: int,
        rope: PatchRoPESpec,
        norm_folded: bool = False,
    ) -> tuple[ExporterSpec, ...]:
        """Return head-major :class:`ExporterSpec` views for all ``S`` global sites."""
        head_dim = self.dim // num_heads
        packed_w = self.weight.detach().view(2, self.num_sites, num_heads, head_dim, self.dim)
        packed_b = (
            None
            if self.bias is None
            else self.bias.detach().view(2, self.num_sites, num_heads, head_dim)
        )
        gamma = self.norm_weight.detach().view(self.num_sites, self.dim)
        beta = self.norm_bias.detach().view(self.num_sites, self.dim)
        return tuple(
            ExporterSpec(
                norm_weight=None if norm_folded else gamma[site],
                norm_bias=None if norm_folded else beta[site],
                key_weight=packed_w[0, site],
                value_weight=packed_w[1, site],
                key_bias=None if packed_b is None else packed_b[0, site],
                value_bias=None if packed_b is None else packed_b[1, site],
                rope=rope,
            )
            for site in range(self.num_sites)
        )

    @torch.no_grad()
    def export_eager(
        self,
        embeddings: Tensor,
        *,
        num_heads: int,
        rope_periods: Tensor,
        patch_grid_hw: tuple[int, int],
        tokens_per_view: int,
        norm_eps: float,
        compute_dtype: torch.dtype,
        norm_folded: bool = False,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Project final AAT embeddings ``(N, C)`` into per-site ``(keys, values)`` lists."""
        num_tokens = embeddings.shape[0]
        head_dim = self.dim // num_heads
        packed_w = self.weight.view(2, self.num_sites, self.dim, self.dim)
        packed_b = None if self.bias is None else self.bias.view(2, self.num_sites, self.dim)
        gamma = self.norm_weight.view(self.num_sites, self.dim)
        beta = self.norm_bias.view(self.num_sites, self.dim)

        keys: list[Tensor] = []
        values: list[Tensor] = []
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            standardized = F.layer_norm(embeddings.float(), (self.dim,), eps=norm_eps)
            for site in range(self.num_sites):
                operand = (
                    standardized
                    if norm_folded
                    else standardized * gamma[site].float() + beta[site].float()
                )
                k_bias = None if packed_b is None else packed_b[0, site]
                v_bias = None if packed_b is None else packed_b[1, site]
                site_k = linear_in_dtype(operand, packed_w[0, site], k_bias, compute_dtype)
                site_k = apply_rope_2d_single(
                    site_k.reshape(1, num_tokens, num_heads, head_dim),
                    rope_periods,
                    patch_grid_hw,
                    tokens_per_view=tokens_per_view,
                    specials_first=False,
                )[0]
                site_v = linear_in_dtype(operand, packed_w[1, site], v_bias, compute_dtype)
                keys.append(site_k)
                values.append(site_v.reshape(num_tokens, num_heads, head_dim))
        return keys, values


def should_use_sparse(
    routing: RoutingMode,
    policy: SparseRoutingPolicy,
    *,
    cache_tokens: int,
    new_tokens: int,
    tokens_per_view: int,
    device: torch.device | None = None,
) -> bool:
    """Resolve whether a global AAT attention pass uses MoBA mean-K sparse routing."""
    if routing == "dense":
        return False
    cache_blocks = (cache_tokens + policy.block_size - 1) // policy.block_size
    new_blocks = (new_tokens + policy.block_size - 1) // policy.block_size
    total_blocks = cache_blocks + new_blocks
    if routing == "sparse":
        return total_blocks > policy.topk
    # Without a fused Triton CSR kernel on non-Triton accelerators (e.g. Apple MPS),
    # PyTorch block-sparse gathers FP32 (B, H, Q, K*S, D) tensors per chunk and is far
    # slower than fused dense SDPA; keep dense under routing="auto" (explicit "sparse"
    # remains available).
    if device is not None and is_accelerator_device(device) and not triton_is_usable(device):
        return False
    return (
        policy.is_sparse(cache_tokens, new_tokens, tokens_per_view) and total_blocks > policy.topk
    )


class SparseAAT(nn.Module):
    """16-layer alternating local/global consolidator with MoBA mean-K sparse routing."""

    def __init__(self, config: MemorConfig) -> None:
        super().__init__()
        self.embed_dim = config.embed_dim
        self.depth = config.consolidator_depth
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.num_kv_sites = config.num_aat_kv_sites
        self.norm_eps = config.norm_eps
        self.sparse_policy = config.sparse_policy()
        self.layer_scale_folded = False
        self.exporter_norm_folded = False

        self.register_buffer(
            "rope_periods",
            make_rope_periods(config.head_dim, config.rope_base),
            persistent=True,
        )
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden_dim=config.resolved_mlp_hidden_dim,
                    qkv_bias=config.qkv_bias,
                    layer_scale_init=config.layer_scale_init,
                    norm_eps=config.norm_eps,
                )
                for _ in range(config.consolidator_depth)
            ]
        )
        self.kv_exporter = PackedKVExporter(
            config.embed_dim,
            config.num_aat_kv_sites,
            bias=config.qkv_bias,
        )

    def project_qkv(
        self,
        residual: Tensor,
        block: SelfAttentionBlock,
        *,
        banks: str,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
        compute_dtype: torch.dtype,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """Project QKV, Q-only, or KV-only for whole-view chunks and apply patch-first RoPE."""
        batch, count, dim = residual.shape
        ln1 = F.layer_norm(
            residual.float(),
            (dim,),
            block.norm1.weight.float(),
            block.norm1.bias.float(),
            block.norm1.eps,
        )
        qkv = block.attn.qkv

        query = key = value = None
        if banks == "qkv":
            projected = apply_linear(ln1, qkv, compute_dtype)
            query, key, value = projected.reshape(
                batch, count, 3, self.num_heads, self.head_dim
            ).unbind(dim=2)
            query, key = apply_rope_2d(
                query,
                key,
                self.rope_periods,
                patch_grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=False,
            )
        elif banks == "q":
            query = apply_linear(ln1, qkv, compute_dtype, row_slice=slice(0, dim)).reshape(
                batch, count, self.num_heads, self.head_dim
            )
            query = apply_rope_2d_single(
                query,
                self.rope_periods,
                patch_grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=False,
            )
        elif banks == "kv":
            key = apply_linear(ln1, qkv, compute_dtype, row_slice=slice(dim, 2 * dim)).reshape(
                batch, count, self.num_heads, self.head_dim
            )
            value = apply_linear(
                ln1, qkv, compute_dtype, row_slice=slice(2 * dim, 3 * dim)
            ).reshape(batch, count, self.num_heads, self.head_dim)
            key = apply_rope_2d_single(
                key,
                self.rope_periods,
                patch_grid_hw,
                tokens_per_view=tokens_per_view,
                specials_first=False,
            )
        else:
            raise ValueError(f"Unknown QKV bank selector: {banks!r}.")
        return query, key, value

    def finish_block(
        self,
        residual: Tensor,
        attended: Tensor,
        block: SelfAttentionBlock,
        *,
        compute_dtype: torch.dtype,
    ) -> Tensor:
        """Apply attention output projection, LayerScale, and SwiGLU onto the FP32 residual."""
        batch, count, dim = residual.shape
        proj_out = apply_linear(attended.reshape(batch, count, dim), block.attn.proj, compute_dtype)
        res = residual.float() + (
            proj_out.float() if self.layer_scale_folded else block.ls1(proj_out)
        )
        ln2 = F.layer_norm(
            res,
            (dim,),
            block.norm2.weight.float(),
            block.norm2.bias.float(),
            block.norm2.eps,
        )
        mlp_out = block.mlp(ln2, compute_dtype=compute_dtype)
        return res + (mlp_out.float() if self.layer_scale_folded else block.ls2(mlp_out))

    @torch.no_grad()
    def forward_bidirectional(
        self,
        tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
        compute_dtype: torch.dtype,
        routing: RoutingMode = "auto",
    ) -> Tensor:
        """Run single-pass bidirectional consolidation on ``(B, V * T, C)`` patch-first tokens.

        Returns FP32 final-block embeddings of shape ``(B, V * T, C)``.
        """
        if tokens.ndim != 3 or tokens.shape[-1] != self.embed_dim:
            raise ValueError(
                f"Expected tokens of shape (B, N, {self.embed_dim}), got {tuple(tokens.shape)}."
            )
        batch, num_tokens, _ = tokens.shape
        if num_tokens % tokens_per_view != 0:
            raise ValueError(
                f"num_tokens ({num_tokens}) must be divisible by "
                f"tokens_per_view ({tokens_per_view})."
            )
        num_views = num_tokens // tokens_per_view
        device = self.rope_periods.device
        policy = self.sparse_policy.for_sequence_views(num_views)
        use_sparse = should_use_sparse(
            routing,
            policy,
            cache_tokens=0,
            new_tokens=num_tokens,
            tokens_per_view=tokens_per_view,
            device=device,
        )

        residual = tokens.to(device=device, dtype=torch.float32).contiguous()
        with torch.autocast(device_type=device.type, enabled=False):
            for layer_idx, block in enumerate(self.blocks):
                q, k, v = self.project_qkv(
                    residual,
                    block,
                    banks="qkv",
                    tokens_per_view=tokens_per_view,
                    patch_grid_hw=patch_grid_hw,
                    compute_dtype=compute_dtype,
                )
                assert q is not None and k is not None and v is not None
                if layer_idx % 2 == 0:
                    local_shape = (
                        batch * num_views,
                        tokens_per_view,
                        self.num_heads,
                        self.head_dim,
                    )
                    attended = dense_attention(
                        q.reshape(local_shape),
                        k.reshape(local_shape),
                        v.reshape(local_shape),
                        scale=block.attn.scale,
                    ).reshape(q.shape)
                elif use_sparse:
                    means = compute_block_means(k, policy.block_size)
                    selected = select_topk_blocks(
                        q,
                        means,
                        policy.topk,
                        score_chunk_tokens=policy.score_chunk_tokens,
                    )
                    attended = block_sparse_attention(
                        q,
                        k,
                        v,
                        selected,
                        policy.block_size,
                        scale=block.attn.scale,
                    )
                else:
                    attended = dense_attention(q, k, v, scale=block.attn.scale)
                residual = self.finish_block(residual, attended, block, compute_dtype=compute_dtype)

        return residual

    @torch.no_grad()
    def forward_causal_group(
        self,
        tokens: Tensor,
        *,
        tokens_per_view: int,
        patch_grid_hw: tuple[int, int],
        cache_tokens: int,
        global_attention_fn: Callable[[int, Tensor, Tensor, Tensor, int, bool, float], Tensor],
        compute_dtype: torch.dtype,
        routing: RoutingMode = "auto",
    ) -> Tensor:
        """Consolidate one causal group ``(G, tokens_per_view, C)`` against prior memory.

        Args:
            tokens: ``(G, tokens_per_view, C)`` patch-first tokens for the new group.
            tokens_per_view: Tokens per view (``H_p * W_p + 1``).
            patch_grid_hw: Patch grid ``(H_p, W_p)``.
            cache_tokens: Number of historical tokens already committed in memory.
            global_attention_fn: Callback ``(site, q, k, v, topk, use_sparse, scale) -> attended``
                where ``q, k, v`` are ``(G * tokens_per_view, H, D)``.
            compute_dtype: Low-precision compute dtype (or FP32 on CPU).
            routing: ``"auto"``, ``"sparse"``, or ``"dense"``.

        Returns:
            FP32 final-block embeddings of shape ``(G, tokens_per_view, C)``.
        """
        if tokens.ndim != 3 or tokens.shape[1:] != (tokens_per_view, self.embed_dim):
            raise ValueError(
                f"Expected causal group tokens of shape (G, {tokens_per_view}, {self.embed_dim}), "
                f"got {tuple(tokens.shape)}."
            )
        num_views = tokens.shape[0]
        new_tokens = num_views * tokens_per_view
        device = self.rope_periods.device
        total_views = (cache_tokens + new_tokens) // tokens_per_view
        policy = self.sparse_policy.for_sequence_views(total_views)
        use_sparse = should_use_sparse(
            routing,
            policy,
            cache_tokens=cache_tokens,
            new_tokens=new_tokens,
            tokens_per_view=tokens_per_view,
            device=device,
        )

        residual = tokens.to(device=device, dtype=torch.float32).reshape(
            1, new_tokens, self.embed_dim
        )
        with torch.autocast(device_type=device.type, enabled=False):
            for layer_idx, block in enumerate(self.blocks):
                q, k, v = self.project_qkv(
                    residual,
                    block,
                    banks="qkv",
                    tokens_per_view=tokens_per_view,
                    patch_grid_hw=patch_grid_hw,
                    compute_dtype=compute_dtype,
                )
                assert q is not None and k is not None and v is not None
                if layer_idx % 2 == 0:
                    local_shape = (num_views, tokens_per_view, self.num_heads, self.head_dim)
                    attended = dense_attention(
                        q.reshape(local_shape),
                        k.reshape(local_shape),
                        v.reshape(local_shape),
                        scale=block.attn.scale,
                    ).reshape(1, new_tokens, self.num_heads, self.head_dim)
                else:
                    site = layer_idx // 2
                    attended = global_attention_fn(
                        site,
                        q[0],
                        k[0],
                        v[0],
                        policy.topk,
                        use_sparse,
                        block.attn.scale,
                    ).unsqueeze(0)
                residual = self.finish_block(residual, attended, block, compute_dtype=compute_dtype)

        return residual.reshape(num_views, tokens_per_view, self.embed_dim)
