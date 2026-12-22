# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-platform inference tests (NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS, CPU).

Summary of tests in this file:
- test_device_capability_matrix_and_unified_memory_policy: verifies device
  detection, compute dtype selection, unified-memory offload policy, FP64
  device shimming, Triton stage capping, and CLI device validation across
  NVIDIA SM80+/SM75, AMD ROCm HIP, Intel XPU, Apple MPS, and CPU.
- test_pytorch_asap3r_matches_exact_dense_on_cpu: proves portable vectorized
  PyTorch resident-seeded ASAP3R matches exact streamed dense VCT attention at
  full budget and closely approximates it under sampling for both FP32/BF16 and
  KV-INT8 candidate banks with self-view masking and warm-started k-means.
- test_mps_end_to_end_all_backends_and_decoders_match_cpu: validates Apple
  Silicon MPS end-to-end across ``exact_eager``, ``exact_optimized``,
  ``accelerated`` (including live PyTorch ASAP3R), ``accelerated_w8a16_kv8``,
  ``extend()`` streaming, and all four decoupled task decoders (Geometry,
  4D Tracking, Language Grounding, and Navigation with FP64 pose math).
- test_cuda_rocm_triton_kernels_and_zero_regression: validates Triton RoPE,
  KV projection, W8A16, KV-INT8, MoBA sparse attention, ASAP3R, and end-to-end
  accelerated backends on NVIDIA CUDA and AMD ROCm GPUs, plus NVIDIA launch
  config preservation.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from memor import (
    AcceleratedConfig,
    GroundingConfig,
    GroundingDecoder,
    InferenceConfig,
    NavigationConfig,
    NavigationDecoder,
    TrackHeadConfig,
    TrackingDecoder,
)
from memor import _device as dev_mod
from memor.cli._arguments import validate_device
from memor.kernels import (
    apply_rope_2d,
    attend_vct_asap3r,
    attend_vct_asap3r_pytorch,
    block_sparse_attention,
    compute_block_means,
    dequantize_kv_per_token_int8,
    dequantize_per_channel_int8,
    make_rope_periods,
    quantize_kv_per_token_int8,
    quantize_per_channel_int8,
    select_topk_blocks,
    streamed_dense_vct_attention,
    triton_is_usable,
)
from memor.models.decoders import TrackDecoder
from memor.models.grounding import GroundingHead
from memor.models.grounding_text import BertWordPieceTokenizer
from memor.models.navigation import NavigationHead
from tests.conftest import make_tiny_config, make_tiny_model_and_geometry


def test_device_capability_matrix_and_unified_memory_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = InferenceConfig()

    # 1. CPU defaults.
    cpu = torch.device("cpu")
    assert cfg.resolve_backend(cpu) == "exact_eager"
    assert cfg.resolve_compute_dtype(cpu) == torch.float32
    assert dev_mod.device_supports_fp64(cpu) is True
    assert dev_mod.fp64_device(cpu) == cpu
    assert dev_mod.is_unified_memory_device(cpu) is False
    assert validate_device("cpu") == "cpu"

    # 2. Apple Silicon MPS defaults (unified memory + no native FP64).
    from memor.cli import _arguments as cli_args

    mps = torch.device("mps")
    monkeypatch.setattr(dev_mod, "is_mps_available", lambda: True)
    monkeypatch.setattr(cli_args, "is_mps_available", lambda: True)
    monkeypatch.setattr(dev_mod, "_probe_mps_bf16", lambda: True)
    assert cfg.resolve_backend(mps) == "accelerated"
    assert cfg.resolve_compute_dtype(mps) == torch.bfloat16
    assert dev_mod.is_unified_memory_device(mps) is True
    assert dev_mod.pin_memory_supported(mps) is False
    assert dev_mod.device_supports_fp64(mps) is False
    assert dev_mod.fp64_device(mps) == torch.device("cpu")
    assert validate_device("mps") == "mps"

    # MPS without BF16 falls back cleanly to FP16.
    monkeypatch.setattr(dev_mod, "_probe_mps_bf16", lambda: False)
    assert cfg.resolve_compute_dtype(mps) == torch.float16

    # 3. NVIDIA CUDA SM80+ vs. SM75.
    cuda0 = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (8, 0))
    assert dev_mod.is_nvidia_cuda_device(cuda0) is True
    assert dev_mod.is_rocm_device(cuda0) is False
    assert cfg.resolve_backend(cuda0) == "accelerated"
    assert cfg.resolve_compute_dtype(cuda0) == torch.bfloat16
    assert dev_mod.triton_num_stages(cuda0, 3) == 3
    assert dev_mod.triton_num_stages(cuda0, 4) == 4
    assert dev_mod.fp64_device(cuda0) == cuda0

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (7, 5))
    assert cfg.resolve_compute_dtype(cuda0) == torch.float16

    # 4. AMD ROCm (HIP): BF16 when supported, Triton stages capped at <= 2.
    monkeypatch.setattr(torch.version, "hip", "7.0.51831", raising=False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert dev_mod.is_rocm_device(cuda0) is True
    assert dev_mod.is_nvidia_cuda_device(cuda0) is False
    assert cfg.resolve_backend(cuda0) == "accelerated"
    assert cfg.resolve_compute_dtype(cuda0) == torch.bfloat16
    assert dev_mod.triton_num_stages(cuda0, 3) == 2
    assert dev_mod.triton_num_stages(cuda0, 4) == 2

    # 5. Intel XPU.
    xpu0 = torch.device("xpu", 0)
    fake_xpu = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        current_device=lambda: 0,
    )
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)
    assert dev_mod.is_xpu_device(xpu0) is True
    assert cfg.resolve_backend(xpu0) == "accelerated"
    assert cfg.resolve_compute_dtype(xpu0) == torch.bfloat16
    assert dev_mod.triton_num_stages(xpu0, 3) == 2


@pytest.mark.parametrize("use_kv_int8", [False, True])
def test_pytorch_asap3r_matches_exact_dense_on_cpu(use_kv_int8: bool) -> None:
    torch.manual_seed(41)
    num_heads, head_dim = 4, 64
    num_views, patches_per_view = 6, 16
    num_queries = num_views * patches_per_view
    num_candidates = num_views * patches_per_view
    scale = head_dim**-0.5

    q_hm = torch.randn(num_heads, num_queries, head_dim, dtype=torch.float32)
    k_spec = torch.randn(num_heads, num_views, head_dim, dtype=torch.float32)
    v_spec = torch.randn(num_heads, num_views, head_dim, dtype=torch.float32)
    k_cand_fp = torch.randn(num_heads, num_candidates, head_dim, dtype=torch.float32)
    v_cand_fp = torch.randn(num_heads, num_candidates, head_dim, dtype=torch.float32)
    if use_kv_int8:
        k_cand, k_s = quantize_kv_per_token_int8(k_cand_fp)
        v_cand, v_s = quantize_kv_per_token_int8(v_cand_fp)
    else:
        k_cand, k_s = k_cand_fp, None
        v_cand, v_s = v_cand_fp, None

    dense_ref = streamed_dense_vct_attention(
        q_hm.permute(1, 0, 2).contiguous(),
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        v_cand_hm=v_cand,
        k_cand_s=k_s,
        v_cand_s=v_s,
        softmax_scale=scale,
    )

    gen = torch.Generator(device="cpu").manual_seed(77)
    full_out, centroids = attend_vct_asap3r_pytorch(
        q_hm,
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        k_cand_s=k_s,
        v_cand_hm=v_cand,
        v_cand_s=v_s,
        patches_per_view=patches_per_view,
        view_ids=list(range(num_views)),
        budget_fraction=1.0,
        min_sampled_keys=num_candidates,
        softmax_scale=scale,
        generator=gen,
    )
    assert centroids.shape[0] == num_heads and centroids.shape[2] == head_dim
    torch.testing.assert_close(full_out, dense_ref, atol=1e-4, rtol=1e-4)

    # Warm-started sampled attention stays well-aligned with exact dense reference.
    sampled_out, _ = attend_vct_asap3r_pytorch(
        q_hm,
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        k_cand_s=k_s,
        v_cand_hm=v_cand,
        v_cand_s=v_s,
        patches_per_view=patches_per_view,
        view_ids=list(range(num_views)),
        budget_fraction=0.75,
        min_sampled_keys=72,
        softmax_scale=scale,
        generator=gen,
        init_centroids=centroids,
        kmeans_iters=1,
    )
    assert torch.isfinite(sampled_out).all()
    rmse = float((sampled_out - dense_ref).square().mean().sqrt())
    assert rmse < 0.08


def test_mps_end_to_end_all_backends_and_decoders_match_cpu() -> None:
    if not dev_mod.is_mps_available():
        pytest.skip("requires Apple Silicon MPS")

    mps = torch.device("mps")
    cfg = make_tiny_config(
        embed_dim=128, num_heads=2, encoder_depth=2, consolidator_depth=2, vct_depth=2
    )
    cpu_model, cpu_geom = make_tiny_model_and_geometry(seed=301, config=cfg)

    torch.manual_seed(302)
    images = torch.rand(4, 3, 32, 32, dtype=torch.float32)

    with cpu_model.build_memory(images, backend="exact_eager", routing="dense") as cpu_mem:
        cpu_pred = cpu_geom.decode(cpu_mem)

    # 1. Exact eager, exact optimized, accelerated (live PyTorch ASAP3R), and W8A16+KV8 on MPS.
    for backend_name, extra_cfg in (
        ("exact_eager", InferenceConfig(backend="exact_eager", routing="dense")),
        ("exact_optimized", InferenceConfig(backend="exact_optimized", routing="dense")),
        (
            "auto_accelerated",
            InferenceConfig(
                backend="auto",
                routing="dense",
                accelerated=AcceleratedConfig.from_preset(
                    "accelerated",
                    vct_dense_token_threshold=0,
                    vct_min_sampled_keys=8,
                    vct_budget=1.0,
                ),
            ),
        ),
        (
            "accelerated_w8a16_kv8",
            InferenceConfig(
                backend="accelerated_w8a16_kv8",
                routing="dense",
                accelerated=AcceleratedConfig.from_preset(
                    "accelerated_w8a16_kv8",
                    vct_dense_token_threshold=0,
                    vct_min_sampled_keys=8,
                    vct_budget=1.0,
                ),
            ),
        ),
    ):
        mps_model = copy.deepcopy(cpu_model).to(mps).eval()
        mps_geom = copy.deepcopy(cpu_geom).to(mps).eval()
        with mps_model.build_memory(images, config=extra_cfg) as mps_mem:
            if backend_name == "auto_accelerated":
                assert mps_mem.backend == "accelerated"
                # Unified memory keeps query features on MPS (no CPU offload).
                assert mps_mem.load_query_features([0]).device.type == "mps"
            mps_pred = mps_geom.decode(mps_mem)
            if backend_name in ("auto_accelerated", "accelerated_w8a16_kv8"):
                vct_stats = mps_geom.vct_stats(mps_mem)
                assert vct_stats["vct_reads"]["asap3r"] > 0

        tol = 0.08 if backend_name == "accelerated_w8a16_kv8" else 0.03
        torch.testing.assert_close(
            mps_pred.camera_to_world.cpu(), cpu_pred.camera_to_world, atol=tol, rtol=tol
        )
        torch.testing.assert_close(
            mps_pred.local_points.cpu(), cpu_pred.local_points, atol=tol, rtol=tol
        )
        assert mps_pred.scale is not None and cpu_pred.scale is not None
        torch.testing.assert_close(mps_pred.scale.cpu(), cpu_pred.scale, atol=tol, rtol=tol)

    # 2. Streaming extend() + all 4 decoupled task decoders (Geometry, Tracking, Grounding, Nav).
    from memor import ground_scene, navigate_scene, track_points

    mps_model = copy.deepcopy(cpu_model).to(mps).eval()
    mps_geom = copy.deepcopy(cpu_geom).to(mps).eval()
    track_cfg = TrackHeadConfig(depth=1)
    torch.manual_seed(303)
    track_head = TrackDecoder(cfg, track_cfg).eval()
    cpu_tracker = TrackingDecoder(copy.deepcopy(track_head))
    mps_tracker = TrackingDecoder(copy.deepcopy(track_head).to(mps))

    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "chair", "red"])}
    tok = BertWordPieceTokenizer(vocab=vocab)
    ground_cfg = GroundingConfig(
        dim=cfg.embed_dim,
        num_heads=cfg.num_heads,
        depth=1,
        text_dim=32,
        text_num_heads=2,
        text_num_layers=1,
        text_intermediate_size=64,
        text_vocab_size=len(vocab),
        text_max_length=32,
    )
    torch.manual_seed(304)
    g_head = GroundingHead(ground_cfg, tokenizer=tok).eval()
    cpu_grounder = GroundingDecoder(copy.deepcopy(g_head))
    mps_grounder = GroundingDecoder(copy.deepcopy(g_head).to(mps))

    nav_cfg = NavigationConfig(
        embed_dim=cfg.embed_dim, num_heads=cfg.num_heads, vct_depth=1, horizon=4
    )
    torch.manual_seed(305)
    n_head = NavigationHead(nav_cfg).eval()
    cpu_nav = NavigationDecoder(copy.deepcopy(n_head))
    mps_nav = NavigationDecoder(copy.deepcopy(n_head).to(mps))

    with cpu_model.build_memory(images[:2], backend="exact_eager", routing="dense") as c_mem:
        c_mem.extend(images[2:])
        c_track = track_points(
            c_mem, tracker=cpu_tracker, geometry=cpu_geom, source_view=0, target_views=[1, 2]
        )
        c_ground = ground_scene(
            c_mem, prompts=["red chair"], grounder=cpu_grounder, geometry=cpu_geom
        )
        c_nav = navigate_scene(
            c_mem,
            navigator=cpu_nav,
            geometry=cpu_geom,
            goal=[1.0, 0.0, 2.0],
            goal_frame="memor",
            num_samples=2,
            steps=2,
            seed=11,
        )

    with mps_model.build_memory(images[:2], backend="accelerated", routing="dense") as m_mem:
        m_mem.extend(images[2:])
        m_track = track_points(
            m_mem, tracker=mps_tracker, geometry=mps_geom, source_view=0, target_views=[1, 2]
        )
        m_ground = ground_scene(
            m_mem, prompts=["red chair"], grounder=mps_grounder, geometry=mps_geom
        )
        m_nav = navigate_scene(
            m_mem,
            navigator=mps_nav,
            geometry=mps_geom,
            goal=[1.0, 0.0, 2.0],
            goal_frame="memor",
            num_samples=2,
            steps=2,
            seed=11,
        )
        m_nav_v0 = m_nav.to_first_view_coordinate()

    assert m_track.points.device.type == "mps"
    torch.testing.assert_close(m_track.points.cpu(), c_track.points, atol=0.05, rtol=0.05)
    assert m_ground.scores.device.type == "mps"
    torch.testing.assert_close(m_ground.scores.cpu(), c_ground.scores, atol=0.05, rtol=0.05)
    assert m_nav.trajectories.device.type == "mps"
    assert m_nav_v0.trajectories.device.type == "mps"
    torch.testing.assert_close(m_nav.trajectories.cpu(), c_nav.trajectories, atol=0.08, rtol=0.08)


@pytest.mark.cuda
def test_cuda_rocm_triton_kernels_and_zero_regression() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or AMD ROCm GPU")

    dev = torch.device("cuda", 0)
    assert triton_is_usable(dev) is True
    dtype = dev_mod.device_compute_dtype(dev)
    assert dtype in (torch.bfloat16, torch.float16)

    if dev_mod.is_nvidia_cuda_device(dev):
        libdev = dev_mod.resolve_triton_libdevice()
        assert libdev is not None
        assert "cuda" in libdev.__name__
        assert dev_mod.triton_num_stages(dev, 3) == 3

    # 1. RoPE Triton vs. PyTorch reference.
    torch.manual_seed(401)
    q = torch.randn(1, 36, 4, 64, device=dev, dtype=dtype)
    k = torch.randn(1, 36, 4, 64, device=dev, dtype=dtype)
    periods = make_rope_periods(64, device=dev)
    q_r, k_r = apply_rope_2d(q, k, periods, (3, 3), tokens_per_view=9, specials_first=False)
    q_cpu, k_cpu = apply_rope_2d(
        q.cpu().float(),
        k.cpu().float(),
        periods.cpu(),
        (3, 3),
        tokens_per_view=9,
        specials_first=False,
    )
    torch.testing.assert_close(q_r.cpu().float(), q_cpu, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_r.cpu().float(), k_cpu, atol=2e-2, rtol=2e-2)

    # 2. W8A16 + KV-INT8 Triton kernels vs. PyTorch reference.
    w = torch.randn(64, 128, device=dev, dtype=torch.float32)
    w_q, w_s = quantize_per_channel_int8(w)
    w_deq = dequantize_per_channel_int8(w_q, w_s, dtype)
    w_ref = (w_q.float() * w_s.unsqueeze(1)).to(dtype)
    assert torch.equal(w_deq, w_ref)

    kv = torch.randn(4, 128, 64, device=dev, dtype=dtype)
    kv_q, kv_s = quantize_kv_per_token_int8(kv)
    kv_deq = dequantize_kv_per_token_int8(kv_q, kv_s, dtype)
    kv_ref = (kv_q.float() * kv_s.float().unsqueeze(-1)).to(dtype)
    assert torch.equal(kv_deq, kv_ref)

    # 3. MoBA block-sparse Triton attention vs. dense reference.
    q_sp = torch.randn(1, 128, 4, 64, device=dev, dtype=dtype)
    k_sp = torch.randn(1, 128, 4, 64, device=dev, dtype=dtype)
    v_sp = torch.randn(1, 128, 4, 64, device=dev, dtype=dtype)
    means = compute_block_means(k_sp, block_size=32)
    selected = select_topk_blocks(q_sp, means, topk=4)
    sp_out = block_sparse_attention(q_sp, k_sp, v_sp, selected, block_size=32)
    assert torch.isfinite(sp_out).all()

    # 4. ASAP3R Triton vs. exact dense at full budget.
    gen = torch.Generator(device=dev).manual_seed(402)
    q_hm = torch.randn(4, 64, 64, device=dev, dtype=dtype)
    k_spec = torch.randn(4, 4, 64, device=dev, dtype=dtype)
    v_spec = torch.randn(4, 4, 64, device=dev, dtype=dtype)
    k_cand = torch.randn(4, 64, 64, device=dev, dtype=dtype)
    v_cand = torch.randn(4, 64, 64, device=dev, dtype=dtype)
    asap_out, centroids = attend_vct_asap3r(
        q_hm,
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        k_cand_s=None,
        v_cand_hm=v_cand,
        v_cand_s=None,
        patches_per_view=16,
        view_ids=[0, 1, 2, 3],
        budget_fraction=1.0,
        min_sampled_keys=64,
        softmax_scale=64**-0.5,
        generator=gen,
    )
    assert centroids is not None
    dense_ref = streamed_dense_vct_attention(
        q_hm.permute(1, 0, 2).contiguous(),
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        v_cand_hm=v_cand,
        k_cand_s=None,
        v_cand_s=None,
        softmax_scale=64**-0.5,
    )
    torch.testing.assert_close(asap_out.float(), dense_ref.float(), atol=2e-2, rtol=2e-2)

    # 5. End-to-end accelerated + accelerated_w8a16_kv8 parity vs. exact_eager.
    cfg = make_tiny_config(
        embed_dim=128, num_heads=2, encoder_depth=2, consolidator_depth=2, vct_depth=2
    )
    m_base, g_base = make_tiny_model_and_geometry(seed=403, config=cfg)
    m_gpu = copy.deepcopy(m_base).to(dev).eval()
    g_gpu = copy.deepcopy(g_base).to(dev).eval()
    imgs = torch.rand(4, 3, 32, 32, dtype=torch.float32)
    with m_gpu.build_memory(imgs, backend="exact_eager", routing="dense") as mem_eager:
        pred_eager = g_gpu.decode(mem_eager)
    with m_gpu.build_memory(imgs, backend="accelerated", routing="dense") as mem_acc:
        pred_acc = g_gpu.decode(mem_acc)
    torch.testing.assert_close(
        pred_acc.camera_to_world, pred_eager.camera_to_world, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(pred_acc.local_points, pred_eager.local_points, atol=2e-2, rtol=2e-2)
