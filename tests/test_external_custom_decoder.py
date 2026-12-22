# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Third-party external decoder tests proving zero circular dependency on ``memor``.

Implements two realistic downstream task decoders completely outside ``memor/``
that consume ONLY :class:`SceneMemory`'s minimal public API
(``iter_memory_embeddings``, ``memory_tokens_slice``, ``total_memory_tokens``,
``patch_means``, ``frame_summaries``, ``version``, ``get_cached``,
``set_cached``, ``clear_cached``) with ZERO edits to ``memor/`` and ZERO
coupling to ``GeometryDecoder`` or any VCT bank.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from memor import InferenceConfig, MemoryDecoder, SceneMemory
from tests.conftest import make_tiny_model


@dataclass
class SceneSummaryOutput:
    """Typed prediction produced by an external third-party scene-summary decoder."""

    per_view_embeddings: Tensor  # (V, D_out)
    global_embedding: Tensor  # (D_out,)
    memory_version: int
    cache_hit: bool


class ExternalSceneSummaryDecoder:
    """Example external decoder summarizing consolidated AAT tokens per view & scene.

    Uses ONLY public ``SceneMemory`` APIs and epoch-scoped ``get_cached`` /
    ``set_cached`` so results automatically invalidate on ``memory.extend()``.
    """

    def __init__(self, embed_dim: int, out_dim: int = 32, *, seed: int = 123) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(embed_dim, out_dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn((out_dim, embed_dim), generator=gen) * 0.05)
        self.proj.eval().requires_grad_(False)
        self.decode_calls = 0

    @property
    def _cache_key(self) -> tuple[str, int]:
        return ("third_party.scene_summary", id(self))

    @torch.no_grad()
    def decode(self, memory: SceneMemory) -> SceneSummaryOutput:
        cached: tuple[Tensor, Tensor] | None = memory.get_cached(self._cache_key)
        if cached is not None:
            return SceneSummaryOutput(
                per_view_embeddings=cached[0],
                global_embedding=cached[1],
                memory_version=memory.version,
                cache_hit=True,
            )

        self.decode_calls += 1
        proj_w = self.proj.weight.to(device=memory.device, dtype=torch.float32)

        # Read consolidated raw AAT tokens directly via SceneMemory's public streaming API.
        chunks = [
            chunk.float() for chunk, _is_std in memory.iter_memory_embeddings(chunk_tokens=17)
        ]
        all_tokens = torch.cat(chunks, dim=0)
        assert all_tokens.shape[0] == memory.total_memory_tokens

        # Combine consolidated AAT token means with archived encoder patch means.
        per_view_aat = all_tokens.reshape(memory.num_views, memory.tokens_per_view, -1).mean(dim=1)
        combined = 0.5 * (per_view_aat + memory.patch_means().float())
        per_view_out = F.linear(combined, proj_w)
        global_out = per_view_out.mean(dim=0)

        memory.set_cached(self._cache_key, (per_view_out, global_out), clear_on_extend=True)
        return SceneSummaryOutput(
            per_view_embeddings=per_view_out,
            global_embedding=global_out,
            memory_version=memory.version,
            cache_hit=False,
        )


class ExternalVoxelOccupancyProbeDecoder:
    """Example external 3D decoder owning its own private KV projection over raw AAT tokens.

    Demonstrates the full minimal-memory pattern:
    - Projects its OWN private ``(K, V)`` bank from ``memory.memory_tokens_slice``
      without touching ``GeometryDecoder`` or any shared VCT bank.
    - Stores its append-only private KV bank on ``memory`` with
      ``clear_on_extend=False``, incrementally projecting ONLY newly extended views
      when ``memory.extend()`` is called, and releasing on ``free_cache(memory)``
      and ``memory.close()``.
    """

    def __init__(self, embed_dim: int, probe_dim: int = 32, *, seed: int = 456) -> None:
        torch.manual_seed(seed)
        self.norm = nn.LayerNorm(embed_dim)
        self.k_proj = nn.Linear(embed_dim, probe_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, probe_dim, bias=False)
        self.xyz_encoder = nn.Sequential(
            nn.Linear(3, probe_dim), nn.GELU(), nn.Linear(probe_dim, probe_dim)
        )
        self.head = nn.Linear(probe_dim, 1)
        for mod in (self.norm, self.k_proj, self.v_proj, self.xyz_encoder, self.head):
            mod.eval().requires_grad_(False)
        self.projected_tokens_total = 0

    @property
    def _kv_key(self) -> tuple[str, int]:
        return ("third_party.voxel_probe.kv", id(self))

    def free_cache(self, memory: SceneMemory) -> None:
        memory.clear_cached(self._kv_key)

    @torch.no_grad()
    def _ensure_private_kv(self, memory: SceneMemory) -> tuple[Tensor, Tensor]:
        cached: tuple[Tensor, Tensor] | None = memory.get_cached(self._kv_key)
        have_tokens = 0 if cached is None else int(cached[0].shape[0])
        total_tokens = memory.total_memory_tokens
        if have_tokens == total_tokens and cached is not None:
            return cached

        raw_new = memory.memory_tokens_slice(have_tokens, total_tokens).to(
            device=memory.device, dtype=torch.float32
        )
        normed = self.norm(raw_new)
        k_new = self.k_proj(normed)
        v_new = self.v_proj(normed)
        self.projected_tokens_total += int(raw_new.shape[0])

        if cached is None:
            kv = (k_new, v_new)
        else:
            kv = (torch.cat((cached[0], k_new), dim=0), torch.cat((cached[1], v_new), dim=0))
        memory.set_cached(self._kv_key, kv, clear_on_extend=False)
        return kv

    @torch.no_grad()
    def decode(self, memory: SceneMemory, query_xyz: Tensor) -> Tensor:
        """Predict occupancy logits ``(N,)`` for arbitrary 3D query points ``(N, 3)``."""
        k_bank, v_bank = self._ensure_private_kv(memory)
        q = self.xyz_encoder(query_xyz.to(device=memory.device, dtype=torch.float32))
        scale = q.shape[-1] ** -0.5
        attn = torch.softmax((q @ k_bank.transpose(0, 1)) * scale, dim=-1)
        ctx = attn @ v_bank
        return self.head(ctx).squeeze(-1)


@pytest.mark.parametrize(
    "backend",
    ["exact_eager", "exact_optimized", "accelerated", "accelerated_w8a16_kv8"],
)
def test_external_third_party_decoders_zero_memor_edits_all_backends(backend: str) -> None:
    """External decoders run across all 4 backends + streaming extend with zero memor edits."""
    model = make_tiny_model(seed=301)
    summary_dec = ExternalSceneSummaryDecoder(model.config.embed_dim, out_dim=24)
    voxel_dec = ExternalVoxelOccupancyProbeDecoder(model.config.embed_dim, probe_dim=32)

    assert isinstance(summary_dec, MemoryDecoder)
    assert isinstance(voxel_dec, MemoryDecoder)

    gen = torch.Generator().manual_seed(302)
    imgs_init = torch.rand(2, 3, 32, 32, generator=gen)
    imgs_ext = torch.rand(2, 3, 32, 32, generator=gen)
    query_xyz = torch.randn(11, 3, generator=gen)

    cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
        embedding_dtype=torch.float32,
    )
    with model.build_memory(imgs_init, config=cfg) as memory:
        assert memory.version == 0

        # 1. Epoch-scoped external decoder caches until extend().
        out1 = summary_dec.decode(memory)
        out2 = summary_dec.decode(memory)
        assert out1.cache_hit is False and out2.cache_hit is True
        assert summary_dec.decode_calls == 1
        assert out1.memory_version == 0
        assert out1.per_view_embeddings.shape == (2, 24)
        assert torch.equal(out1.global_embedding, out2.global_embedding)

        # 2. Private-KV external decoder projects raw AAT tokens once (zero GeometryDecoder!).
        occ1 = voxel_dec.decode(memory, query_xyz)
        occ2 = voxel_dec.decode(memory, query_xyz)
        assert occ1.shape == (11,) and torch.isfinite(occ1).all()
        assert torch.equal(occ1, occ2)
        tokens_init = memory.total_memory_tokens
        assert voxel_dec.projected_tokens_total == tokens_init

        # 3. Causal extend(): epoch cache invalidates; persistent private KV appends incrementally!
        memory.extend(imgs_ext)
        assert memory.version == 1

        out3 = summary_dec.decode(memory)
        assert out3.cache_hit is False and out3.memory_version == 1
        assert summary_dec.decode_calls == 2
        assert out3.per_view_embeddings.shape == (4, 24)

        occ3 = voxel_dec.decode(memory, query_xyz)
        assert occ3.shape == (11,) and torch.isfinite(occ3).all()
        # Only newly added tokens were projected (incremental append; views 0..1 never re-run)!
        assert voxel_dec.projected_tokens_total == memory.total_memory_tokens

        # 4. Explicit free_cache releases private KV cleanly and rebuilds identically.
        voxel_dec.free_cache(memory)
        occ4 = voxel_dec.decode(memory, query_xyz)
        torch.testing.assert_close(occ4, occ3, atol=1e-6, rtol=1e-6)
        assert voxel_dec.projected_tokens_total == 2 * memory.total_memory_tokens

    assert memory.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        summary_dec.decode(memory)
    with pytest.raises(RuntimeError, match="closed"):
        voxel_dec.decode(memory, query_xyz)
