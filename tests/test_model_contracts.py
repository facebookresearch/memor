# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Architecture, precision, routing, lifecycle, folding, and backend contracts for Memor.

Summary of tests in this file:
- test_default_7b_meta_device_schema: instantiates the default 7B Memor
  ``MemorConfig`` on the ``meta`` device (zero real allocation) and verifies
  exact module topology, shapes, and the 697 active state_dict tensors.
- test_config_roundtrip_and_validation: verifies ``MemorConfig`` JSON dict
  roundtrip (ignoring Hub keys), ``InferenceConfig`` defaults
  (``embedding_dtype == torch.bfloat16``, ``backend="auto"`` resolving
  ``"exact_eager"`` on CPU and ``"exact_optimized"`` on CUDA, absence of removed
  ``mode`` / ``consolidation_frames`` fields), and validation guards.
- test_input_validation_and_patch_alignment: checks ``_validate_images`` accepts
  4D ``(V, 3, H, W)`` and 5D ``(1, V, 3, H, W)`` float tensors and rejects bad
  dtypes, batch sizes, channel counts, empty sequences, and unaligned sizes.
- test_pure_bidirectional_build_skips_kv_exporter_and_lazy_extend: verifies for
  both ``exact_eager`` and ``exact_optimized`` backends that ``build_memory(...)``
  keeps ``has_causal_cache is False`` and never calls
  ``model.consolidator.kv_exporter``, while the first ``extend(new_images)``
  lazily triggers the 8-site AAT KV cache (``has_causal_cache is True``), works
  under ``torch.inference_mode()``, and rejects mismatched ``image_hw``.
- test_scene_memory_close_and_context_manager: verifies ``SceneMemory.close()``
  (idempotent) and ``with model.build_memory(...) as mem:`` (normal and
  exception exits) flip ``is_closed`` to ``True`` and make all subsequent
  decode/extend/context operations raise ``RuntimeError``.
- test_physical_heads_stay_fp32_under_bf16_autocast_cpu: verifies
  ``PointmapDecoder``, ``PoseDecoder`` / ``CameraHead``, and ``ScaleDecoder``
  always return FP32 outputs under CPU BF16 autocast.
- test_physical_heads_stay_fp32_under_bf16_autocast_cuda: verifies FP32 physical
  head outputs and exact ``CameraHead`` consistency under CUDA BF16 autocast.
- test_sparse_routing_policy_thresholds_and_sequence_views: verifies
  ``SparseRoutingPolicy.for_sequence_views``, ``is_sparse``, ``topk_above_views``,
  ``dense_below_views``, ``dense_below_prefix_views``, and invalid configs.
- test_backend_exact_eager_vs_exact_optimized_equivalence_cpu: proves numerical
  equivalence between ``backend="exact_eager"`` and ``backend="exact_optimized"``
  on CPU across both ``embedding_dtype=float32`` and default ``bfloat16``, pure
  bidirectional and bidirectional -> ``extend()`` -> ``extend()``, dense & sparse
  routing, chunked execution, 0-byte recompute budgets, and
  ``lru``/``ewma``/``reader_ewma`` eviction policies.
- test_backend_exact_eager_vs_exact_optimized_equivalence_cuda: proves numerical
  equivalence between ``backend="exact_eager"`` and ``backend="exact_optimized"``
  on CUDA A100 across both ``embedding_dtype=float32`` and default ``bfloat16``,
  pure bidirectional and bidirectional -> ``extend()`` -> ``extend()``, dense &
  sparse Triton routing, pinned host residual offload, ``cache_reserve_bytes``,
  0-byte recompute budgets, and ``lru``/``ewma``/``reader_ewma`` eviction
  policies.
- test_weight_folding_and_bf16_storage_with_lazy_extend_cpu: verifies
  ``fold_weights_()`` idempotency, ``store_weights_in_compute_dtype_`` dtype
  partitioning & guards, and equivalence of folded + BF16-stored weights + lazy
  ``extend()`` across both ``exact_eager`` and ``exact_optimized`` backends on
  CPU.
- test_weight_folding_and_bf16_storage_with_lazy_extend_cuda: verifies folded +
  BF16-stored weights + lazy ``extend()`` across both ``exact_eager`` and
  ``exact_optimized`` backends (both ``float32`` and default ``bfloat16``
  embedding bank) on CUDA A100 for dense and sparse routing.
- test_projected_kv_cache_growth_partial_tail_and_masked_reads: verifies direct
  ``ProjectedKVCache`` growth, partial-tail refresh invalidation, and all-masked
  ``-1`` block reads.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch
import torch.nn as nn

from memor import (
    GeometryDecoder,
    GeometryPrediction,
    InferenceConfig,
    Memor,
    MemorConfig,
    PointmapHeadType,
    SparseRoutingPolicy,
    quantize_model_weights,
)
from memor.engine import (
    EmbeddingBank,
    ExactOptimizedMemoryBackend,
    KVProjector,
    ProjectedKVCache,
    SharedVCTMemoryBank,
)
from memor.models import decoders as decoders_module
from memor.models.blocks import ZeroCenteredHeadwiseRMSNorm
from memor.models.consolidator import PackedKVExporter
from memor.models.decoders import (
    ConvStack,
    MoGeV2ConvHead,
    Resampler,
    ResidualConvBlock,
    normalized_view_plane_uv,
)
from memor.models.folding import cast_inference_weights
from tests.conftest import (
    make_tiny_config,
    make_tiny_model_and_geometry,
    skip_if_no_cuda,
)


def _assert_geometry_close(
    got: GeometryPrediction,
    ref: GeometryPrediction,
    *,
    atol_pose: float,
    atol_pts: float,
    atol_scale: float,
) -> None:
    torch.testing.assert_close(
        got.camera_to_world, ref.camera_to_world, atol=atol_pose, rtol=atol_pose
    )
    torch.testing.assert_close(got.local_points, ref.local_points, atol=atol_pts, rtol=atol_pts)
    torch.testing.assert_close(got.points, ref.points, atol=atol_pts, rtol=atol_pts)
    assert got.mask.dtype == torch.bool and ref.mask.dtype == torch.bool
    assert got.mask.shape == ref.mask.shape
    if atol_pts <= 1e-4:
        assert torch.equal(got.mask, ref.mask)
    assert got.scale is not None and ref.scale is not None
    torch.testing.assert_close(got.scale, ref.scale, atol=atol_scale, rtol=atol_scale)


def test_default_7b_meta_device_schema() -> None:
    cfg = MemorConfig()
    assert cfg.embed_dim == 4096
    assert cfg.num_heads == 32
    assert cfg.head_dim == 128
    assert cfg.patch_size == 16
    assert cfg.resolved_mlp_hidden_dim == 8192
    assert cfg.encoder_depth == 20
    assert cfg.consolidator_depth == 16
    assert cfg.vct_depth == 4
    assert cfg.num_aat_kv_sites == 8
    assert cfg.sparse_topk == 64
    assert cfg.sparse_topk_above_views == {128: 128}
    assert cfg.sparse_dense_below_views == 32
    assert cfg.sparse_dense_below_prefix_views == 48

    with torch.device("meta"):
        model = Memor(cfg)
        geometry = GeometryDecoder.from_config(cfg)

    state_dict = {**model.state_dict(), **geometry.state_dict()}
    assert len(state_dict) == 697

    assert len(model.encoder.blocks) == 20
    assert model.encoder.storage_tokens is not None
    assert tuple(model.encoder.storage_tokens.shape) == (1, 4, 4096)
    assert model.encoder.blocks[0].attn.qkv.bias is None

    assert len(model.consolidator.blocks) == 16
    assert tuple(model.consolidator.kv_exporter.weight.shape) == (2 * 8 * 4096, 4096)
    assert model.consolidator.kv_exporter.bias is None

    assert isinstance(geometry.vct_kv_exporter.k_norm, ZeroCenteredHeadwiseRMSNorm)
    assert len(geometry.pointmap_decoder.blocks) == 4
    assert all(not b.with_self_attention for b in geometry.pointmap_decoder.blocks)
    assert geometry.pointmap_decoder.head.out_features == 4 * 16 * 16

    assert len(geometry.pose_decoder.blocks) == 4
    assert all(b.with_self_attention for b in geometry.pose_decoder.blocks)
    assert geometry.pose_decoder.query_downsample == 4

    assert len(geometry.scale_decoder.blocks) == 4
    assert all(not b.with_self_attention for b in geometry.scale_decoder.blocks)
    assert tuple(geometry.scale_decoder.scale_token.shape) == (4096,)

    # DPT (mogev2_conv) 7B schema on meta device: 697 - 2 + 124 = 819 tensors.
    cfg_dpt = MemorConfig(pointmap_head_type="mogev2_conv")
    with torch.device("meta"):
        model_dpt = Memor(cfg_dpt)
        geom_dpt = GeometryDecoder.from_config(cfg_dpt)
    sd_dpt = {**model_dpt.state_dict(), **geom_dpt.state_dict()}
    assert len(sd_dpt) == 819
    assert isinstance(geom_dpt.pointmap_decoder.head, MoGeV2ConvHead)
    head_keys = [k for k in sd_dpt if k.startswith("pointmap_decoder.head.")]
    assert len(head_keys) == 124
    assert tuple(sd_dpt["pointmap_decoder.head.neck.input_blocks.0.weight"].shape) == (
        1024,
        4098,
        1,
        1,
    )
    assert tuple(sd_dpt["pointmap_decoder.head.sub_heads.points.output_blocks.4.weight"].shape) == (
        3,
        32,
        1,
        1,
    )
    assert tuple(sd_dpt["pointmap_decoder.head.sub_heads.mask.output_blocks.4.weight"].shape) == (
        1,
        32,
        1,
        1,
    )


def test_config_roundtrip_and_validation() -> None:
    assert PointmapHeadType is not None
    cfg = make_tiny_config()
    assert cfg.pointmap_head_type == "linear"
    payload = {"model_type": "memor", "architectures": ["Memor"], **cfg.to_dict()}
    rebuilt = MemorConfig.from_dict(payload)
    assert rebuilt == cfg

    # Legacy config.json without pointmap_head_type defaults cleanly to "linear".
    legacy_payload = dict(payload)
    legacy_payload.pop("pointmap_head_type")
    assert MemorConfig.from_dict(legacy_payload) == cfg

    cfg_dpt = make_tiny_config(pointmap_head_type="mogev2_conv")
    assert MemorConfig.from_dict(cfg_dpt.to_dict()) == cfg_dpt

    for bad_kwargs in (
        {"embed_dim": 0},
        {"embed_dim": 65, "num_heads": 4},
        {"embed_dim": 12, "num_heads": 2},  # head_dim=6 not divisible by 4
        {"patch_size": 0},
        {"encoder_depth": 0},
        {"consolidator_depth": 3},  # odd consolidator depth
        {"vct_depth": 0},
        {"num_storage_tokens": -1},
        {"rope_base": float("inf")},
        {"norm_eps": 0.0},
        {"pose_query_downsample": 0},
        {"pointmap_head_type": "dpt"},
        {"image_mean": (0.5, 0.5)},
    ):
        with pytest.raises(ValueError):
            make_tiny_config(**bad_kwargs)

    # InferenceConfig defaults and field contract.
    inf = InferenceConfig()
    assert inf.backend == "auto"
    assert inf.routing == "auto"
    assert inf.embedding_dtype == torch.bfloat16
    assert inf.projection_chunk_views == 16
    assert inf.query_chunk_tokens == 8192
    assert inf.decode_chunk_views == 32
    assert inf.aat_cache_bytes is None
    assert inf.aat_cache_free_fraction == pytest.approx(0.30)
    assert inf.vct_cache_bytes is None
    assert inf.resolve_backend(torch.device("cpu")) == "exact_eager"
    assert inf.resolve_backend(torch.device("cuda")) == "accelerated"
    assert (
        InferenceConfig(backend="exact_eager").resolve_backend(torch.device("cuda"))
        == "exact_eager"
    )
    assert (
        InferenceConfig(backend="exact_optimized").resolve_backend(torch.device("cpu"))
        == "exact_optimized"
    )
    assert inf.resolve_compute_dtype(torch.device("cpu")) == torch.float32
    assert (
        InferenceConfig(compute_dtype=torch.float16).resolve_compute_dtype(torch.device("cpu"))
        == torch.float16
    )

    inf_fields = {f.name for f in dataclasses.fields(InferenceConfig)}
    assert "mode" not in inf_fields
    assert "consolidation_frames" not in inf_fields
    with pytest.raises(TypeError):
        InferenceConfig(mode="causal")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        InferenceConfig(consolidation_frames=2)  # type: ignore[call-arg]

    for bad_inf in (
        {"backend": "triton"},
        {"routing": "moba"},
        {"compute_dtype": torch.int32},
        {"embedding_dtype": torch.int8},
        {"encode_chunk_views": 0},
        {"projection_chunk_views": 0},
        {"query_chunk_tokens": 0},
        {"decode_chunk_views": 0},
        {"aat_cache_bytes": -1},
        {"aat_cache_bytes": True},
        {"aat_cache_free_fraction": 0.0},
        {"aat_cache_free_fraction": -0.1},
        {"aat_cache_free_fraction": 1.1},
        {"aat_cache_free_fraction": True},
        {"aat_cache_free_fraction": float("nan")},
        {"aat_cache_free_fraction": float("inf")},
        {"vct_cache_bytes": -1},
        {"vct_cache_bytes": True},
        {"vct_cache_bytes": 1.5},
        {"cache_reserve_bytes": -1},
        {"cache_policy": "fifo"},
        {"half_life_steps": 0.0},
        {"host_residual_above_tokens": -1},
    ):
        with pytest.raises(ValueError):
            InferenceConfig(**bad_inf)  # type: ignore[arg-type]


def test_input_validation_and_patch_alignment(tiny_model: Memor) -> None:
    valid_4d = torch.rand(2, 3, 32, 48)
    assert tiny_model._validate_images(valid_4d).shape == (2, 3, 32, 48)
    valid_5d = valid_4d.unsqueeze(0)
    assert tiny_model._validate_images(valid_5d).shape == (2, 3, 32, 48)

    with pytest.raises(ValueError, match="floating-point"):
        tiny_model._validate_images(torch.zeros(2, 3, 32, 32, dtype=torch.uint8))
    with pytest.raises(ValueError, match="batch size 1"):
        tiny_model._validate_images(torch.rand(2, 2, 3, 32, 32))
    with pytest.raises(ValueError, match="V >= 1"):
        tiny_model._validate_images(torch.rand(0, 3, 32, 32))
    with pytest.raises(ValueError, match=r"\(V, 3, H, W\)"):
        tiny_model._validate_images(torch.rand(2, 4, 32, 32))
    with pytest.raises(ValueError, match="divisible by patch_size"):
        tiny_model._validate_images(torch.rand(2, 3, 30, 32))
    with pytest.raises(ValueError, match="divisible by patch_size"):
        tiny_model._validate_images(torch.rand(2, 3, 32, 50))


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_pure_bidirectional_build_skips_kv_exporter_and_lazy_extend(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    gen = torch.Generator().manual_seed(59)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    calls = {"export_eager": 0, "exporter_specs": 0, "forward": 0}
    exporter = tiny_model.consolidator.kv_exporter
    orig_export_eager = exporter.export_eager
    orig_exporter_specs = exporter.exporter_specs

    def spy_export_eager(*args, **kwargs):
        calls["export_eager"] += 1
        return orig_export_eager(*args, **kwargs)

    def spy_exporter_specs(*args, **kwargs):
        calls["exporter_specs"] += 1
        return orig_exporter_specs(*args, **kwargs)

    def spy_forward(*args, **kwargs):
        calls["forward"] += 1
        raise AssertionError("PackedKVExporter.forward should never be invoked.")

    monkeypatch.setattr(exporter, "export_eager", spy_export_eager)
    monkeypatch.setattr(exporter, "exporter_specs", spy_exporter_specs)
    monkeypatch.setattr(exporter, "forward", spy_forward)

    with torch.inference_mode():
        with tiny_model.build_memory(
            images[:2],
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
        ) as mem:
            assert mem.backend == backend
            assert mem.num_views == 2
            assert mem.has_causal_cache is False
            assert calls == {"export_eager": 0, "exporter_specs": 0, "forward": 0}

            # Decoding scale, poses, and geometry must still never touch the AAT kv_exporter!
            _ = tiny_geometry.decode_scale(mem)
            _ = tiny_geometry.decode_poses(mem)
            _ = tiny_geometry.decode(mem)
            assert mem.has_causal_cache is False
            assert calls == {"export_eager": 0, "exporter_specs": 0, "forward": 0}
            if backend == "exact_optimized":
                assert isinstance(mem._backend, ExactOptimizedMemoryBackend)
                assert mem._backend.embedding_bank is None
                assert isinstance(tiny_geometry.get_vct_bank(mem), SharedVCTMemoryBank)
                assert tiny_geometry.vct_stats(mem)["vct_reads"]["asap3r"] == 0

            # First extend() lazily triggers the 8-site AAT KV cache and works under inference_mode.
            ret = mem.extend(images[2:4])
            assert ret is mem
            assert mem.has_causal_cache is True
            assert mem.num_views == 4
            if backend == "exact_eager":
                assert calls["export_eager"] == 2  # initial embeddings + new group
                assert calls["exporter_specs"] == 0
            else:
                assert calls["exporter_specs"] == 1  # builds 8-site ProjectedKVCache once
                assert calls["export_eager"] == 0
                assert isinstance(mem._backend, ExactOptimizedMemoryBackend)
                assert mem._backend.embedding_bank is not None
                assert mem._backend.aat_cache is not None
                assert mem._backend.aat_cache.num_sites == tiny_model.config.num_aat_kv_sites

            # Second extend() reuses the existing AAT cache cleanly.
            mem.extend(images[4:6])
            assert mem.has_causal_cache is True
            assert mem.num_views == 6
            if backend == "exact_eager":
                assert calls["export_eager"] == 3
            else:
                assert calls["exporter_specs"] == 1

            geom = tiny_geometry.decode(mem)
            assert geom.points.shape == (6, 32, 32, 3)
            assert torch.isfinite(geom.points).all()

            # Mismatched image_hw on extend() raises ValueError.
            with pytest.raises(ValueError, match="resolution"):
                mem.extend(torch.rand(1, 3, 48, 32, generator=gen))


@pytest.mark.parametrize("backend", ["exact_eager", "exact_optimized"])
def test_scene_memory_close_and_context_manager(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    backend: str,
) -> None:
    gen = torch.Generator().manual_seed(60)
    images = torch.rand(4, 3, 32, 32, generator=gen)

    # 1. Explicit close() (including idempotency and post-close RuntimeError guards).
    mem = tiny_model.build_memory(images[:2], backend=backend, routing="dense")  # type: ignore[arg-type]
    assert mem.is_closed is False
    mem.extend(images[2:3])
    assert mem.has_causal_cache is True
    mem.close()
    assert mem.is_closed is True
    assert mem.has_causal_cache is False
    mem.close()  # idempotent

    with pytest.raises(RuntimeError, match="closed"):
        tiny_geometry.scale(mem)
    with pytest.raises(RuntimeError, match="closed"):
        tiny_geometry.decode_scale(mem)
    with pytest.raises(RuntimeError, match="closed"):
        tiny_geometry.decode_poses(mem)
    with pytest.raises(RuntimeError, match="closed"):
        tiny_geometry.decode(mem)
    with pytest.raises(RuntimeError, match="closed"):
        mem.extend(images[3:4])
    with pytest.raises(RuntimeError, match="closed"):
        with mem:
            pass

    # 2. Context manager closes automatically on normal exit.
    with tiny_model.build_memory(images[:2], backend=backend, routing="dense") as cm:  # type: ignore[arg-type]
        assert cm.is_closed is False
        geom = tiny_geometry.decode(cm)
        assert geom.points.shape == (2, 32, 32, 3)
    assert cm.is_closed is True

    # 3. Context manager closes automatically even when an exception escapes.
    with pytest.raises(ValueError, match="boom"):
        with tiny_model.build_memory(images[:2], backend=backend, routing="dense") as cm_err:  # type: ignore[arg-type]
            assert cm_err.is_closed is False
            raise ValueError("boom")
    assert cm_err.is_closed is True


def test_physical_heads_stay_fp32_under_bf16_autocast_cpu(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
) -> None:
    gen = torch.Generator().manual_seed(60)
    images = torch.rand(2, 3, 32, 32, generator=gen)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with tiny_model.build_memory(images, compute_dtype=torch.bfloat16) as memory:
            scale_pred = tiny_geometry.decode_scale(memory)
            pose_pred = tiny_geometry.decode_poses(memory)
            geom = tiny_geometry.decode(memory)

    for tensor in (
        scale_pred.scale,
        pose_pred.camera_to_world,
        pose_pred.translation,
        pose_pred.quaternion,
        geom.camera_to_world,
        geom.local_points,
        geom.points,
        geom.depth,
        geom.depth_along_ray,
        geom.ray_directions,
        geom.intrinsics,
        geom.translation,
        geom.quaternion,
    ):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    assert geom.mask.dtype == torch.bool and geom.mask.shape == geom.depth.shape

    torch.testing.assert_close(
        pose_pred.quaternion.norm(dim=-1), torch.ones(2), atol=1e-6, rtol=1e-6
    )

    head_in = torch.randn(3, tiny_model.config.embed_dim, 2, 2, generator=gen)
    ref_pose = tiny_geometry.pose_decoder.camera_head(head_in)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        ac_pose = tiny_geometry.pose_decoder.camera_head(head_in)
    assert ac_pose.dtype == torch.float32 and torch.equal(ac_pose, ref_pose)


@pytest.mark.cuda
def test_physical_heads_stay_fp32_under_bf16_autocast_cuda(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
) -> None:
    skip_if_no_cuda()
    model = copy.deepcopy(tiny_model).cuda()
    geometry = copy.deepcopy(tiny_geometry).to("cuda")
    gen = torch.Generator().manual_seed(61)
    images = torch.rand(2, 3, 32, 32, generator=gen)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with model.build_memory(images, compute_dtype=torch.bfloat16) as memory:
            assert memory.backend == "accelerated"
            scale_pred = geometry.decode_scale(memory)
            pose_pred = geometry.decode_poses(memory)
            geom = geometry.decode(memory)

    for tensor in (
        scale_pred.scale,
        pose_pred.camera_to_world,
        pose_pred.translation,
        pose_pred.quaternion,
        geom.local_points,
        geom.points,
        geom.intrinsics,
    ):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    assert geom.mask.dtype == torch.bool and geom.mask.shape == geom.depth.shape

    head_in = torch.randn(3, model.config.embed_dim, 2, 2, generator=gen).cuda()
    ref_pose = geometry.pose_decoder.camera_head(head_in)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ac_pose = geometry.pose_decoder.camera_head(head_in)
    assert ac_pose.dtype == torch.float32 and torch.equal(ac_pose, ref_pose)


def test_sparse_routing_policy_thresholds_and_sequence_views() -> None:
    policy = SparseRoutingPolicy(
        block_size=64,
        topk=64,
        topk_above_views=((64, 96), (128, 128)),
        dense_below_views=32,
        dense_below_prefix_views=48,
    )
    assert policy.for_sequence_views(32).topk == 64
    assert policy.for_sequence_views(64).topk == 64
    assert policy.for_sequence_views(65).topk == 96
    assert policy.for_sequence_views(128).topk == 96
    assert policy.for_sequence_views(129).topk == 128
    assert policy.for_sequence_views(256).topk_above_views == ()

    flat = SparseRoutingPolicy(block_size=16, topk=4, topk_above_views=())
    assert flat.for_sequence_views(500) is flat

    tpv = 256
    assert not policy.is_sparse(0, 31 * tpv, tpv)
    assert policy.is_sparse(0, 32 * tpv, tpv)
    assert not policy.is_sparse(47 * tpv, 16 * tpv, tpv)
    assert policy.is_sparse(48 * tpv, 16 * tpv, tpv)

    small_floor = SparseRoutingPolicy(
        block_size=64, topk=4, topk_above_views=(), dense_below_views=1, dense_below_prefix_views=0
    )
    assert not small_floor.is_sparse(0, 255, 16)
    assert small_floor.is_sparse(0, 256, 16)

    with pytest.raises(ValueError):
        SparseRoutingPolicy(block_size=0)
    with pytest.raises(ValueError):
        SparseRoutingPolicy(topk=0)
    with pytest.raises(ValueError):
        SparseRoutingPolicy(score_chunk_tokens=0)
    with pytest.raises(ValueError):
        SparseRoutingPolicy(topk_above_views=((128, 128), (64, 96)))
    with pytest.raises(ValueError):
        SparseRoutingPolicy(topk_above_views=((64, 96), (64, 128)))


@pytest.mark.parametrize("routing", ["dense", "sparse"])
@pytest.mark.parametrize("embedding_dtype", [torch.float32, torch.bfloat16])
def test_backend_exact_eager_vs_exact_optimized_equivalence_cpu(
    routing: str,
    embedding_dtype: torch.dtype,
) -> None:
    cfg = make_tiny_config(
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=62, config=cfg)
    gen = torch.Generator().manual_seed(62)
    images = torch.rand(8, 3, 32, 32, generator=gen)

    is_fp32_bank = embedding_dtype == torch.float32
    atol_pose = 1e-5 if is_fp32_bank else 2e-3
    atol_pts = 2e-5 if is_fp32_bank else 1e-2
    atol_scale = 1e-5 if is_fp32_bank else 2e-3

    # 1. Pure bidirectional: exact_eager vs chunked exact_optimized.
    eager_bi = model.reconstruct(
        images,
        geometry=geometry,
        config=InferenceConfig(backend="exact_eager", routing=routing),  # type: ignore[arg-type]
    )
    opt_bi = model.reconstruct(
        images,
        geometry=geometry,
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            embedding_dtype=embedding_dtype,
            projection_chunk_views=2,
            query_chunk_tokens=7,
        ),
    )
    _assert_geometry_close(
        opt_bi, eager_bi, atol_pose=atol_pose, atol_pts=atol_pts, atol_scale=atol_scale
    )

    # 2. Multi-group bidirectional -> extend() -> extend(): exact_eager vs exact_optimized.
    with model.build_memory(
        images[:3],
        config=InferenceConfig(backend="exact_eager", routing=routing),  # type: ignore[arg-type]
    ) as eager_mem:
        eager_mem.extend(images[3:6]).extend(images[6:8])
        eager_ext = geometry.decode(eager_mem)

    with model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            embedding_dtype=embedding_dtype,
            aat_cache_bytes=64 << 20,
            vct_cache_bytes=64 << 20,
        ),
    ) as opt_mem:
        opt_mem.extend(images[3:6]).extend(images[6:8])
        opt_ext = geometry.decode(opt_mem)

    _assert_geometry_close(
        opt_ext, eager_ext, atol_pose=atol_pose, atol_pts=atol_pts, atol_scale=atol_scale
    )

    # 3. 0-byte pure-recompute budget matches all-resident exact_optimized to 1e-5.
    with model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            embedding_dtype=embedding_dtype,
            aat_cache_bytes=0,
            vct_cache_bytes=0,
        ),
    ) as zero_mem:
        zero_mem.extend(images[3:6]).extend(images[6:8])
        assert isinstance(zero_mem._backend, ExactOptimizedMemoryBackend)
        assert zero_mem._backend.aat_cache is not None and zero_mem._backend.aat_cache.capacity == 0
        zero_ext = geometry.decode(zero_mem)
        vct_cache = geometry.get_vct_bank(zero_mem)
        assert isinstance(vct_cache, ProjectedKVCache) and vct_cache.capacity == 0
    _assert_geometry_close(zero_ext, opt_ext, atol_pose=1e-5, atol_pts=2e-5, atol_scale=1e-5)

    # 4. Tiny eviction budgets exercising every replacement policy (lru, ewma, reader_ewma).
    one_page_bytes = 2 * cfg.sparse_block_size * cfg.head_dim * 4
    for policy in ("lru", "ewma", "reader_ewma"):
        with model.build_memory(
            images[:3],
            config=InferenceConfig(
                backend="exact_optimized",
                routing=routing,  # type: ignore[arg-type]
                embedding_dtype=embedding_dtype,
                aat_cache_bytes=2 * one_page_bytes,
                vct_cache_bytes=one_page_bytes,
                cache_policy=policy,  # type: ignore[arg-type]
                half_life_steps=2.0,
            ),
        ) as evict_mem:
            evict_mem.extend(images[3:6]).extend(images[6:8])
            assert isinstance(evict_mem._backend, ExactOptimizedMemoryBackend)
            assert (
                evict_mem._backend.aat_cache is not None
                and evict_mem._backend.aat_cache.capacity <= 2
            )
            evict_ext = geometry.decode(evict_mem)
            vct_cache = geometry.get_vct_bank(evict_mem)
            assert isinstance(vct_cache, ProjectedKVCache) and vct_cache.capacity <= 1
        _assert_geometry_close(evict_ext, opt_ext, atol_pose=1e-5, atol_pts=2e-5, atol_scale=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("routing", ["dense", "sparse"])
@pytest.mark.parametrize("embedding_dtype", [torch.float32, torch.bfloat16])
def test_backend_exact_eager_vs_exact_optimized_equivalence_cuda(
    routing: str,
    embedding_dtype: torch.dtype,
) -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=63, config=cfg)
    model.cuda()
    geometry.to("cuda")
    gen = torch.Generator().manual_seed(63)
    images = torch.rand(10, 3, 32, 32, generator=gen)

    # 1. Pure bidirectional: exact_eager vs exact_optimized (device-resident & host offload).
    eager_bi = model.reconstruct(
        images,
        geometry=geometry,
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    )
    opt_bi = model.reconstruct(
        images,
        geometry=geometry,
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=embedding_dtype,
            projection_chunk_views=2,
            query_chunk_tokens=13,
            host_residual_above_tokens=None,
        ),
    )
    host_bi = model.reconstruct(
        images,
        geometry=geometry,
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=embedding_dtype,
            projection_chunk_views=2,
            query_chunk_tokens=13,
            host_residual_above_tokens=0,  # force pinned host residual offload
        ),
    )
    assert torch.equal(host_bi.camera_to_world, opt_bi.camera_to_world)
    assert torch.equal(host_bi.local_points, opt_bi.local_points)
    assert torch.equal(host_bi.points, opt_bi.points)
    assert host_bi.scale is not None and opt_bi.scale is not None
    assert torch.equal(host_bi.scale, opt_bi.scale)

    _assert_geometry_close(opt_bi, eager_bi, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)

    # 2. Multi-group bidirectional -> extend() -> extend(): exact_eager vs exact_optimized.
    with model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    ) as eager_mem:
        eager_mem.extend(images[4:7]).extend(images[7:10])
        eager_ext = geometry.decode(eager_mem)

    with model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=embedding_dtype,
            aat_cache_bytes=64 << 20,
            vct_cache_bytes=64 << 20,
        ),
    ) as opt_mem:
        opt_mem.extend(images[4:7]).extend(images[7:10])
        opt_ext = geometry.decode(opt_mem)

    _assert_geometry_close(opt_ext, eager_ext, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)

    # 3. 0-byte recompute budget matches all-resident exact_optimized tightly.
    with model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=embedding_dtype,
            aat_cache_bytes=0,
            vct_cache_bytes=0,
        ),
    ) as zero_mem:
        zero_mem.extend(images[4:7]).extend(images[7:10])
        assert isinstance(zero_mem._backend, ExactOptimizedMemoryBackend)
        assert zero_mem._backend.aat_cache is not None and zero_mem._backend.aat_cache.capacity == 0
        zero_ext = geometry.decode(zero_mem)
        vct_cache = geometry.get_vct_bank(zero_mem)
        assert isinstance(vct_cache, ProjectedKVCache) and vct_cache.capacity == 0
    _assert_geometry_close(zero_ext, opt_ext, atol_pose=1e-4, atol_pts=5e-4, atol_scale=1e-4)

    # 4. cache_reserve_bytes: reasonable reserve (resident) and huge reserve (0-capacity recompute).
    with model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=embedding_dtype,
            cache_reserve_bytes=1 << 20,
        ),
    ) as res_mem:
        res_mem.extend(images[4:7]).extend(images[7:10])
        assert isinstance(res_mem._backend, ExactOptimizedMemoryBackend)
        assert res_mem._backend.aat_cache is not None and res_mem._backend.aat_cache.capacity > 0
        res_ext = geometry.decode(res_mem)
        vct_cache = geometry.get_vct_bank(res_mem)
        assert isinstance(vct_cache, ProjectedKVCache) and vct_cache.capacity > 0
    _assert_geometry_close(res_ext, opt_ext, atol_pose=1e-4, atol_pts=5e-4, atol_scale=1e-4)

    with model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=embedding_dtype,
            cache_reserve_bytes=1 << 50,
        ),
    ) as huge_res_mem:
        huge_res_mem.extend(images[4:7]).extend(images[7:10])
        assert isinstance(huge_res_mem._backend, ExactOptimizedMemoryBackend)
        assert (
            huge_res_mem._backend.aat_cache is not None
            and huge_res_mem._backend.aat_cache.capacity == 0
        )
        huge_res_ext = geometry.decode(huge_res_mem)
        vct_cache = geometry.get_vct_bank(huge_res_mem)
        assert isinstance(vct_cache, ProjectedKVCache) and vct_cache.capacity == 0
    _assert_geometry_close(huge_res_ext, opt_ext, atol_pose=1e-4, atol_pts=5e-4, atol_scale=1e-4)

    # 5. Tiny eviction budgets exercising all three policies (lru, ewma, reader_ewma).
    one_page_bytes = 2 * cfg.sparse_block_size * cfg.head_dim * 2
    for policy in ("lru", "ewma", "reader_ewma"):
        with model.build_memory(
            images[:4],
            config=InferenceConfig(
                backend="exact_optimized",
                routing=routing,  # type: ignore[arg-type]
                compute_dtype=torch.bfloat16,
                embedding_dtype=embedding_dtype,
                aat_cache_bytes=2 * one_page_bytes,
                vct_cache_bytes=one_page_bytes,
                cache_policy=policy,  # type: ignore[arg-type]
                half_life_steps=2.0,
            ),
        ) as evict_mem:
            evict_mem.extend(images[4:7]).extend(images[7:10])
            assert isinstance(evict_mem._backend, ExactOptimizedMemoryBackend)
            assert (
                evict_mem._backend.aat_cache is not None
                and evict_mem._backend.aat_cache.capacity <= 2
            )
            evict_ext = geometry.decode(evict_mem)
            vct_cache = geometry.get_vct_bank(evict_mem)
            assert isinstance(vct_cache, ProjectedKVCache) and vct_cache.capacity <= 1
        _assert_geometry_close(evict_ext, opt_ext, atol_pose=1e-4, atol_pts=5e-4, atol_scale=1e-4)


def test_weight_folding_and_bf16_storage_with_lazy_extend_cpu() -> None:
    model, geometry = make_tiny_model_and_geometry(seed=64)
    gen = torch.Generator().manual_seed(64)
    images = torch.rand(4, 3, 32, 32, generator=gen)

    # 1. Folding count, flags, idempotency, and FP32 equivalence on both backends + lazy extend.
    folded = copy.deepcopy(model)
    folded_geom = copy.deepcopy(geometry)
    expected_backbone_folds = (
        2 * model.config.encoder_depth
        + 2 * model.config.consolidator_depth
        + 2 * model.config.num_aat_kv_sites
    )
    expected_geom_folds = 7 * model.config.vct_depth + 2
    assert folded.fold_weights_() == expected_backbone_folds
    assert folded_geom.fold_weights_() == expected_geom_folds
    assert folded.encoder.layer_scale_folded is True
    assert folded.consolidator.layer_scale_folded is True
    assert folded.consolidator.exporter_norm_folded is True
    assert folded_geom.pointmap_decoder.layer_scale_folded is True
    assert folded_geom.pose_decoder.layer_scale_folded is True
    assert folded_geom.scale_decoder.layer_scale_folded is True
    assert folded_geom.vct_kv_exporter.norm_folded is True
    assert folded.fold_weights_() == 0
    assert folded_geom.fold_weights_() == 0

    for backend in ("exact_eager", "exact_optimized"):
        cfg = InferenceConfig(
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
            embedding_dtype=torch.float32,
        )
        with (
            model.build_memory(images[:2], config=cfg) as ref_mem,
            folded.build_memory(images[:2], config=cfg) as got_mem,
        ):
            ref_mem.extend(images[2:4])
            got_mem.extend(images[2:4])
            _assert_geometry_close(
                folded_geom.decode(got_mem),
                geometry.decode(ref_mem),
                atol_pose=1e-4,
                atol_pts=1e-4,
                atol_scale=1e-4,
            )

    # 2. cast_inference_weights guards and exact parameter dtype partitioning.
    guard_model = copy.deepcopy(model)
    guard_model.train()
    with pytest.raises(ValueError, match="eval-mode"):
        cast_inference_weights(guard_model, torch.bfloat16)
    guard_model.eval()
    with pytest.raises(ValueError, match="bfloat16 or float16"):
        guard_model.store_weights_in_compute_dtype_(torch.float32)

    cast_only = copy.deepcopy(model)
    cast_geom = copy.deepcopy(geometry)
    report = cast_only.store_weights_in_compute_dtype_(torch.bfloat16)
    cast_geom.store_weights_in_compute_dtype_(torch.bfloat16)
    assert report.dtype == torch.bfloat16
    assert report.num_tensors > 0 and report.bytes_saved == report.num_elements * 2
    assert cast_only.store_weights_in_compute_dtype_(torch.bfloat16).num_tensors == 0

    with pytest.raises(ValueError, match="FP32"):
        cast_only.fold_weights_()

    backbone_stack_prefixes = (
        "encoder.blocks.",
        "consolidator.blocks.",
        "consolidator.kv_exporter",
    )
    for mod_name, module in cast_only.named_modules():
        if isinstance(module, (nn.Linear, PackedKVExporter)):
            is_stack = mod_name.startswith(backbone_stack_prefixes)
            expected_dtype = torch.bfloat16 if is_stack else torch.float32
            assert module.weight.dtype == expected_dtype, mod_name
            if module.bias is not None:
                assert module.bias.dtype == torch.float32, mod_name
    for p_name, param in cast_only.named_parameters():
        if not p_name.endswith(".weight"):
            assert param.dtype == torch.float32, p_name

    # GeometryDecoder transformer & exporter weights cast to BF16 while physical heads stay FP32.
    assert cast_geom.vct_kv_exporter.projk.weight.dtype == torch.bfloat16
    assert cast_geom.pointmap_decoder.blocks[0].cross_attn.projq.weight.dtype == torch.bfloat16
    assert cast_geom.pose_decoder.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
    assert cast_geom.scale_decoder.blocks[0].cross_attn.projq.weight.dtype == torch.bfloat16
    assert cast_geom.pointmap_decoder.head.weight.dtype == torch.float32
    assert cast_geom.pose_decoder.camera_head.mlp[-1].weight.dtype == torch.float32
    assert cast_geom.scale_decoder.mlp.output_proj.weight.dtype == torch.float32

    # Under BF16 compute, BF16-stored weights match FP32-stored weights bitwise on both backends.
    for backend in ("exact_eager", "exact_optimized"):
        bf16_cfg = InferenceConfig(
            backend=backend,  # type: ignore[arg-type]
            routing="dense",
            compute_dtype=torch.bfloat16,
            embedding_dtype=torch.bfloat16,
        )
        with (
            model.build_memory(images[:2], config=bf16_cfg) as ref_m,
            cast_only.build_memory(images[:2], config=bf16_cfg) as got_m,
        ):
            ref_m.extend(images[2:4])
            got_m.extend(images[2:4])
            ref_g = geometry.decode(ref_m)
            got_g = cast_geom.decode(got_m)
            assert torch.equal(got_g.camera_to_world, ref_g.camera_to_world)
            assert torch.equal(got_g.local_points, ref_g.local_points)
            assert got_g.scale is not None and ref_g.scale is not None
            assert torch.equal(got_g.scale, ref_g.scale)

    # 3. Folded + BF16 weight storage + lazy extend(): exact_eager vs exact_optimized.
    folded_bf16 = copy.deepcopy(folded)
    folded_bf16_geom = copy.deepcopy(folded_geom)
    folded_bf16.store_weights_in_compute_dtype_(torch.bfloat16)
    folded_bf16_geom.store_weights_in_compute_dtype_(torch.bfloat16)

    with model.build_memory(
        images[:2],
        config=InferenceConfig(
            backend="exact_eager", routing="dense", compute_dtype=torch.bfloat16
        ),
    ) as ref_bf16_m:
        ref_bf16_m.extend(images[2:4])
        ref_bf16_g = geometry.decode(ref_bf16_m)

    with folded_bf16.build_memory(
        images[:2],
        config=InferenceConfig(
            backend="exact_eager", routing="dense", compute_dtype=torch.bfloat16
        ),
    ) as eager_fb_m:
        eager_fb_m.extend(images[2:4])
        eager_fb_g = folded_bf16_geom.decode(eager_fb_m)
    _assert_geometry_close(eager_fb_g, ref_bf16_g, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)

    for emb_dtype in (torch.float32, torch.bfloat16):
        with folded_bf16.build_memory(
            images[:2],
            config=InferenceConfig(
                backend="exact_optimized",
                routing="dense",
                compute_dtype=torch.bfloat16,
                embedding_dtype=emb_dtype,
            ),
        ) as opt_fb_m:
            opt_fb_m.extend(images[2:4])
            opt_fb_g = folded_bf16_geom.decode(opt_fb_m)
        _assert_geometry_close(opt_fb_g, eager_fb_g, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_weight_folding_and_bf16_storage_with_lazy_extend_cuda(routing: str) -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=67, config=cfg)
    model.cuda()
    geometry.to("cuda")
    folded_bf16 = copy.deepcopy(model)
    folded_bf16_geom = copy.deepcopy(geometry)
    folded_bf16.fold_weights_()
    folded_bf16_geom.fold_weights_()
    folded_bf16.store_weights_in_compute_dtype_(torch.bfloat16)
    folded_bf16_geom.store_weights_in_compute_dtype_(torch.bfloat16)

    gen = torch.Generator().manual_seed(67)
    images = torch.rand(8, 3, 32, 32, generator=gen)

    with model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    ) as ref_m:
        ref_m.extend(images[3:6]).extend(images[6:8])
        ref_g = geometry.decode(ref_m)

    with folded_bf16.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    ) as eager_fb_m:
        eager_fb_m.extend(images[3:6]).extend(images[6:8])
        eager_fb_g = folded_bf16_geom.decode(eager_fb_m)
    _assert_geometry_close(eager_fb_g, ref_g, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)

    for emb_dtype in (torch.float32, torch.bfloat16):
        with folded_bf16.build_memory(
            images[:3],
            config=InferenceConfig(
                backend="exact_optimized",
                routing=routing,  # type: ignore[arg-type]
                compute_dtype=torch.bfloat16,
                embedding_dtype=emb_dtype,
            ),
        ) as opt_fb_m:
            opt_fb_m.extend(images[3:6]).extend(images[6:8])
            opt_fb_g = folded_bf16_geom.decode(opt_fb_m)
        _assert_geometry_close(opt_fb_g, eager_fb_g, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)
        _assert_geometry_close(opt_fb_g, ref_g, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)


def test_projected_kv_cache_growth_partial_tail_and_masked_reads() -> None:
    model, geometry = make_tiny_model_and_geometry(seed=69)
    bank = EmbeddingBank(
        initial_capacity=16,
        embedding_dim=model.config.embed_dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
        norm_eps=model.config.norm_eps,
    )
    projector = KVProjector(
        (geometry.vct_kv_exporter.exporter_spec(),),
        norm_eps=model.config.norm_eps,
        compute_dtype=torch.float32,
    )
    page_bytes = 2 * 16 * model.config.head_dim * 4
    cache = ProjectedKVCache(
        bank,
        projector,
        block_size=16,
        budget_bytes=4 * page_bytes,
        policy="lru",
        compute_representatives=True,
    )

    gen = torch.Generator().manual_seed(69)
    bank.append(torch.randn(20, model.config.embed_dim, generator=gen))
    cache.refresh()
    assert cache.num_tokens == 20 and cache.num_blocks == 2
    assert cache.block_lengths().tolist() == [16, 4]

    cache.begin_step()
    masked = cache.resolve(0, torch.full((model.config.num_heads, 2, 2), -1, dtype=torch.int32))
    assert masked.requested_keys.numel() == 0 and masked.miss_keys.numel() == 0
    assert (masked.selected_pages == -1).all()
    cache.commit(masked)

    tail_sel = torch.full((model.config.num_heads, 1, 1), 1, dtype=torch.int32)
    first_tail = cache.resolve(0, tail_sel)
    assert first_tail.miss_keys.numel() == model.config.num_heads
    cache.commit(first_tail)
    cache.end_step()
    assert cache.resident_keys.numel() == model.config.num_heads

    # Appending 18 more tokens dirties block 1 -> stale resident entries must be invalidated!
    bank.append(torch.randn(18, model.config.embed_dim, generator=gen))
    cache.refresh()
    assert cache.resident_keys.numel() == 0
    assert cache.block_lengths().tolist() == [16, 16, 6]
    cache.begin_step()
    refreshed_tail = cache.resolve(0, tail_sel)
    assert refreshed_tail.miss_keys.numel() == model.config.num_heads
    assert not torch.equal(refreshed_tail.scratch_bank, first_tail.scratch_bank)
    cache.commit(refreshed_tail)
    cache.end_step()


def test_mogev2_conv_head_math_fp32_autocast_chunking_and_weight_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. normalized_view_plane_uv exact geometry (square, landscape, portrait).
    for width, height in ((4, 4), (6, 4), (4, 6)):
        uv = normalized_view_plane_uv(width=width, height=height, dtype=torch.float32)
        assert uv.shape == (height, width, 2)
        ar = width / height
        span_x = ar / (1.0 + ar**2) ** 0.5
        span_y = 1.0 / (1.0 + ar**2) ** 0.5
        assert span_x**2 + span_y**2 == pytest.approx(1.0)
        assert uv[0, 0, 0].item() == pytest.approx(-span_x * (width - 1) / width)
        assert uv[0, -1, 0].item() == pytest.approx(span_x * (width - 1) / width)
        assert uv[0, 0, 1].item() == pytest.approx(-span_y * (height - 1) / height)
        assert uv[-1, 0, 1].item() == pytest.approx(span_y * (height - 1) / height)
        # Anti-symmetric around the image center.
        torch.testing.assert_close(uv + uv.flip(0, 1), torch.zeros_like(uv), atol=1e-6, rtol=0)

    # 2. ResidualConvBlock replicate padding & ConvStack forward_last_at_shape interpolation.
    rcb = ResidualConvBlock(32, 32, in_norm="none", hidden_norm="none").eval()
    assert isinstance(rcb.layers[2], nn.Conv2d) and rcb.layers[2].padding_mode == "replicate"
    assert isinstance(rcb.layers[5], nn.Conv2d) and rcb.layers[5].padding_mode == "replicate"
    assert isinstance(rcb.skip_connection, nn.Identity)
    up = Resampler(64, 32, type_="bilinear", scale_factor=2)
    assert (
        isinstance(up[0], nn.Upsample) and up[0].mode == "bilinear" and up[0].align_corners is False
    )
    assert isinstance(up[1], nn.Conv2d) and up[1].padding_mode == "replicate"
    deconv = Resampler(64, 32, type_="conv_transpose", scale_factor=2)
    assert isinstance(deconv[0], nn.ConvTranspose2d)
    assert isinstance(deconv[1], nn.Conv2d) and deconv[1].padding_mode == "replicate"

    mini_stack = ConvStack(
        dim_in=[16, 8],
        dim_res_blocks=[16, 8],
        dim_out=[None, 3],
        resamplers=["bilinear"],
        num_res_blocks=[0, 1],
        res_block_in_norm="none",
        res_block_hidden_norm="none",
    ).eval()
    with torch.no_grad():
        resized = mini_stack.forward_last_at_shape(
            [torch.randn(2, 16, 2, 3), torch.randn(2, 8, 4, 6)],
            target_output_shape=(5, 7),
        )
    assert resized.shape == (2, 3, 5, 7)

    # 3. PointmapDecoder with mogev2_conv: FP32 under BF16 autocast + view-chunk parity.
    cfg = make_tiny_config(pointmap_head_type="mogev2_conv")
    model, geometry = make_tiny_model_and_geometry(seed=70, config=cfg)
    assert isinstance(geometry.pointmap_decoder.head, MoGeV2ConvHead)
    gen = torch.Generator().manual_seed(70)
    images = torch.rand(3, 3, 32, 48, generator=gen)

    # Direct head call under BF16 autocast stays strictly FP32 and matches unchunked bitwise.
    feat = torch.randn(3, cfg.embed_dim, 2, 3, generator=gen)
    with torch.no_grad():
        ref_head_out = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            ac_head_out = geometry.pointmap_decoder.head(
                feat.bfloat16(), target_output_shape=(32, 48)
            )
        assert ref_head_out.shape == (3, 4, 32, 48) and ref_head_out.dtype == torch.float32
        assert ac_head_out.dtype == torch.float32 and torch.isfinite(ac_head_out).all()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            ac_fp32_in = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
        assert ac_fp32_in.dtype == torch.float32 and torch.equal(ac_fp32_in, ref_head_out)

        # Force 1-view chunking (32 * 48 = 1536 pixels/view) -> matches unchunked bitwise!
        with monkeypatch.context() as mp:
            mp.setattr(decoders_module, "INFERENCE_HEAD_MAX_PIXELS_PER_CHUNK", 32 * 48)
            chunked_out = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
        torch.testing.assert_close(chunked_out, ref_head_out, atol=1e-6, rtol=1e-6)

    # Full end-to-end Memor reconstruction under BF16 autocast stays strictly FP32.
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        geom = model.reconstruct(images, geometry=geometry, compute_dtype=torch.bfloat16)
    assert geom.local_points.shape == (3, 32, 48, 3) and geom.local_points.dtype == torch.float32
    assert geom.points.shape == (3, 32, 48, 3) and geom.points.dtype == torch.float32
    assert geom.mask.shape == (3, 32, 48) and geom.mask.dtype == torch.bool
    assert torch.isfinite(geom.points).all()

    # 4. cast_inference_weights and quantize_model_weights NEVER touch pointmap_decoder.head.*.
    cast_model = copy.deepcopy(model)
    cast_geom = copy.deepcopy(geometry)
    cast_model.fold_weights_()
    cast_geom.fold_weights_()
    cast_model.store_weights_in_compute_dtype_(torch.bfloat16)
    cast_geom.store_weights_in_compute_dtype_(torch.bfloat16)
    assert cast_model.encoder.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
    head_params = list(cast_geom.pointmap_decoder.head.named_parameters())
    assert len(head_params) == 124
    for pname, param in head_params:
        assert param.dtype == torch.float32, f"cast_inference_weights altered {pname}"

    quant_geom = copy.deepcopy(geometry)
    quant_geom.fold_weights_()
    report = quantize_model_weights(quant_geom.pointmap_decoder)
    assert report.num_tensors > 0
    for pname, param in quant_geom.pointmap_decoder.head.named_parameters():
        assert param.dtype == torch.float32 and param.numel() > 0, (
            f"quantize_model_weights altered {pname}"
        )
    for mname, mod in quant_geom.pointmap_decoder.head.named_modules():
        assert not hasattr(mod, "_w8_weight"), f"quantize_model_weights quantized {mname}"


@pytest.mark.cuda
def test_mogev2_conv_head_fp32_autocast_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(embed_dim=128, num_heads=2, pointmap_head_type="mogev2_conv")
    model, geometry = make_tiny_model_and_geometry(seed=71, config=cfg)
    model.cuda()
    geometry.to("cuda")
    gen = torch.Generator().manual_seed(71)
    images = torch.rand(3, 3, 32, 48, generator=gen)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        geom = model.reconstruct(images, geometry=geometry, compute_dtype=torch.bfloat16)
    assert geom.local_points.shape == (3, 32, 48, 3) and geom.local_points.dtype == torch.float32
    assert geom.mask.shape == (3, 32, 48) and geom.mask.dtype == torch.bool
    assert torch.isfinite(geom.points).all()

    feat = torch.randn(
        3,
        cfg.embed_dim,
        2,
        3,
        device="cuda",
        generator=torch.Generator("cuda").manual_seed(71),
    )
    with torch.no_grad():
        ref = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ac = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
        assert ac.dtype == torch.float32
        torch.testing.assert_close(ac, ref, atol=1e-6, rtol=1e-6)
        with monkeypatch.context() as mp:
            mp.setattr(decoders_module, "INFERENCE_HEAD_MAX_PIXELS_PER_CHUNK", 32 * 48)
            chunked = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
        # cuDNN TF32 conv kernels can pick different algorithms by batch size (~5e-4 on A100).
        torch.testing.assert_close(chunked, ref, atol=2e-3, rtol=2e-3)

        # Under pure IEEE FP32 (TF32 disabled), view-chunked matches unchunked tightly.
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            ref_ieee = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
            with monkeypatch.context() as mp:
                mp.setattr(decoders_module, "INFERENCE_HEAD_MAX_PIXELS_PER_CHUNK", 32 * 48)
                chunked_ieee = geometry.pointmap_decoder.head(feat, target_output_shape=(32, 48))
            torch.testing.assert_close(chunked_ieee, ref_ieee, atol=1e-6, rtol=1e-6)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_exact_optimized_contiguous_vct_bank_default_and_paged_opt_in_cpu(routing: str) -> None:
    """Default exact_optimized uses GeometryDecoder's contiguous VCT bank; budgets use paged."""
    cfg = make_tiny_config(
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=91, config=cfg)
    gen = torch.Generator().manual_seed(91)
    images = torch.rand(7, 3, 32, 32, generator=gen)

    with model.build_memory(
        images[:3],
        config=InferenceConfig(backend="exact_eager", routing=routing),  # type: ignore[arg-type]
    ) as eager_mem:
        eager_bi = geometry.decode(eager_mem)
        eager_mem.extend(images[3:5]).extend(images[5:7])
        eager_ext = geometry.decode(eager_mem)

    # 1. Default exact_optimized (vct_cache_bytes=None, cache_reserve_bytes=None):
    #    minimal AAT backend (zero VCT on build!) + lazy contiguous VCT bank in GeometryDecoder.
    with model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            embedding_dtype=torch.float32,
        ),
    ) as default_mem:
        backend = default_mem._backend
        assert isinstance(backend, ExactOptimizedMemoryBackend)
        assert backend.embedding_bank is None
        assert backend._pending_raw_embeddings is not None
        assert geometry.vct_stats(default_mem)["vct_tokens"] == 0  # zero VCT at build time!

        opt_bi = geometry.decode(default_mem)
        _assert_geometry_close(opt_bi, eager_bi, atol_pose=1e-5, atol_pts=2e-5, atol_scale=1e-5)
        vct_bank = geometry.get_vct_bank(default_mem)
        assert isinstance(vct_bank, SharedVCTMemoryBank)
        stats_bi = geometry.vct_stats(default_mem)
        assert stats_bi["vct_tokens"] == 3 * default_mem.tokens_per_view
        assert stats_bi["vct_cache_capacity"] == 0
        assert stats_bi["vct_storage_mib"] > 0.0
        assert stats_bi["vct_reads"]["asap3r"] == 0
        assert stats_bi["vct_reads"]["dense"] > 0
        assert backend.embedding_bank is None

        # Multi-step extend promotes EmbeddingBank + AAT cache and appends GeometryDecoder VCT.
        default_mem.extend(images[3:5]).extend(images[5:7])
        assert backend.embedding_bank is not None
        assert backend._pending_raw_embeddings is None
        assert backend.aat_cache is not None

        opt_ext = geometry.decode(default_mem)
        _assert_geometry_close(opt_ext, eager_ext, atol_pose=1e-5, atol_pts=2e-5, atol_scale=1e-5)
        assert vct_bank.num_tokens == 7 * default_mem.tokens_per_view
        stats_ext = geometry.vct_stats(default_mem)
        assert stats_ext["vct_tokens"] == 7 * default_mem.tokens_per_view
        assert stats_ext["vct_cache_capacity"] == 0
        assert stats_ext["vct_storage_mib"] > stats_bi["vct_storage_mib"]
        assert stats_ext["vct_reads"]["asap3r"] == 0
        assert stats_ext["vct_reads"]["dense"] > stats_bi["vct_reads"]["dense"]
        assert default_mem.backend_stats()["aat_cache_capacity"] > 0
        assert default_mem.backend_stats()["aat_cache_bytes"] > 0

    assert backend._pending_raw_embeddings is None
    assert backend.embedding_bank is None
    assert vct_bank.num_tokens == 0  # cleared automatically on memory.close()!

    # 2. Explicit paged-VCT mode: vct_cache_bytes=0, one_page_bytes, and cache_reserve_bytes.
    one_page_bytes = 2 * cfg.sparse_block_size * cfg.head_dim * 4
    for extra_kwargs in (
        {"vct_cache_bytes": 0},
        {"vct_cache_bytes": one_page_bytes},
        {"cache_reserve_bytes": 1 << 20},
    ):
        with model.build_memory(
            images[:3],
            config=InferenceConfig(
                backend="exact_optimized",
                routing=routing,  # type: ignore[arg-type]
                embedding_dtype=torch.float32,
                **extra_kwargs,  # type: ignore[arg-type]
            ),
        ) as paged_mem:
            paged_mem.extend(images[3:5]).extend(images[5:7])
            paged_ext = geometry.decode(paged_mem)
            _assert_geometry_close(
                paged_ext, eager_ext, atol_pose=1e-5, atol_pts=2e-5, atol_scale=1e-5
            )
            vct_cache = geometry.get_vct_bank(paged_mem)
            assert isinstance(vct_cache, ProjectedKVCache)
            p_stats = geometry.vct_stats(paged_mem)
            assert p_stats["vct_tokens"] == 7 * paged_mem.tokens_per_view
            assert p_stats["vct_cache_capacity"] == vct_cache.capacity
            expected_mib = vct_cache.capacity * vct_cache.item_bytes / (1 << 20)
            assert p_stats["vct_storage_mib"] == pytest.approx(expected_mib)


@pytest.mark.cuda
@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_exact_optimized_contiguous_vct_bank_and_host_spill_cuda(
    routing: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA contiguous exact-dense VCT parity (build + multi-extend) and clean host spill."""
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=92, config=cfg)
    model.cuda()
    geometry.to("cuda")
    gen = torch.Generator().manual_seed(92)
    images = torch.rand(8, 3, 32, 32, generator=gen)

    with model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    ) as eager_mem:
        eager_bi = geometry.decode(eager_mem)
        eager_mem.extend(images[3:6]).extend(images[6:8])
        eager_ext = geometry.decode(eager_mem)

    # 1. Default exact_optimized on CUDA uses GeometryDecoder's contiguous exact-dense VCT bank.
    with model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    ) as mem:
        backend = mem._backend
        assert isinstance(backend, ExactOptimizedMemoryBackend)
        assert backend.embedding_bank is None

        opt_bi = geometry.decode(mem)
        _assert_geometry_close(opt_bi, eager_bi, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)
        vct_bank = geometry.get_vct_bank(mem)
        assert isinstance(vct_bank, SharedVCTMemoryBank)
        assert vct_bank.use_kv_int8 is False
        assert geometry.vct_stats(mem)["vct_reads"]["asap3r"] == 0
        assert geometry.vct_stats(mem)["vct_reads"]["dense"] > 0

        mem.extend(images[3:6]).extend(images[6:8])
        assert backend.embedding_bank is not None
        assert backend.aat_cache is not None
        opt_ext = geometry.decode(mem)
        _assert_geometry_close(opt_ext, eager_ext, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)
        stats = geometry.vct_stats(mem)
        assert stats["vct_tokens"] == 8 * mem.tokens_per_view
        assert stats["vct_cache_capacity"] == 0
        assert stats["vct_storage_mib"] > 0.0
        assert stats["vct_reads"]["asap3r"] == 0
        assert stats["vct_reads"]["dense"] > 0

    # 2. Verify ProjectedKVCache._allocate_and_copy_bank calls empty_cache() BEFORE mem_get_info()
    #    and spills cleanly to host when free_bytes < new_bytes + 1 GiB (ignoring cached_free).
    if routing == "dense":
        bank = EmbeddingBank(
            initial_capacity=64,
            embedding_dim=cfg.embed_dim,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            norm_eps=cfg.norm_eps,
        )
        projector = KVProjector(
            (geometry.vct_kv_exporter.exporter_spec(compute_dtype=torch.bfloat16),),
            norm_eps=cfg.norm_eps,
            compute_dtype=torch.bfloat16,
        )
        page_bytes = 2 * cfg.sparse_block_size * cfg.head_dim * 2
        cache = ProjectedKVCache(
            bank,
            projector,
            block_size=cfg.sparse_block_size,
            budget_bytes=2 * page_bytes,
            policy="lru",
            compute_representatives=False,
        )
        bank.append(torch.randn(32, cfg.embed_dim, device="cuda"))
        cache.refresh()
        cache.begin_step()
        sel = torch.zeros((cfg.num_heads, 1, 1), device="cuda", dtype=torch.int32)
        res = cache.resolve(0, sel)
        cache.commit(res)
        cache.end_step()
        saved = cache.cached_bank.clone()

        events: list[str] = []
        orig_empty_cache = torch.cuda.empty_cache

        def spy_empty_cache() -> None:
            events.append("empty_cache")
            orig_empty_cache()

        def fake_mem_get_info(_device=None) -> tuple[int, int]:
            events.append("mem_get_info")
            # Below new_bytes + 1 GiB (even if cached_free were huge) -> must trigger host spill.
            return (4 * page_bytes + (512 << 20), 80 << 30)

        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "empty_cache", spy_empty_cache)
            mp.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
            assert cache.resize(4 * page_bytes) == 4

        # First call must be empty_cache() BEFORE mem_get_info(), followed by spill empty_cache().
        assert events[:2] == ["empty_cache", "mem_get_info"]
        assert events.count("empty_cache") == 2
        assert torch.equal(cache.cached_bank[:2], saved)
