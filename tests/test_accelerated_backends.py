# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Comprehensive CPU and CUDA A100 tests for Round 2 Memor accelerated backends.

Summary of tests in this file:
- Config & quantization resolution:
  - test_accelerated_config_presets_and_validation
  - test_inference_config_quantize_and_backend_resolution
- W8A16 weight quantization (CPU + CUDA):
  - test_per_channel_int8_quantize_dequantize_cpu
  - test_per_channel_int8_triton_cuda_matches_pytorch
  - test_quantize_model_weights_scope_guards_and_idempotency
  - test_w8a16_cuda_vram_reduction
  - test_w8a16_dtype_cast_and_device_transfer_preserves_fp32_scales_cpu
  - test_w8a16_dtype_cast_and_device_transfer_preserves_fp32_scales_cuda
  - test_w8a16_shared_parameter_safety_and_state_dict_safetensors_roundtrip
  - test_w8a16_sequential_all_backends_and_fold_idempotency_cpu
  - test_w8a16_sequential_all_backends_and_fold_idempotency_cuda
- KV-INT8 quantization (CPU + CUDA):
  - test_kv_per_token_int8_quantize_dequantize_cpu
  - test_kv_per_token_int8_triton_cuda_matches_pytorch
- ASAP3R VCT attention (CPU + CUDA):
  - test_supports_asap3r_head_dim_and_cpu_fallback
  - test_asap3r_cuda_fallback_for_unsupported_head_dim_and_fp32
  - test_asap3r_cuda_full_budget_matches_streamed_dense
  - test_asap3r_cuda_single_view_uneven_tokens_and_warm_start_kmeans
- SharedVCTMemoryBank & end-to-end accelerated backends (CPU + CUDA):
  - test_shared_vct_memory_bank_streamed_dense_lse_merge_cpu
  - test_shared_vct_memory_bank_streamed_dense_lse_merge_cuda
  - test_accelerated_backends_pure_bidirectional_kv_spy_and_lazy_extend_cpu
  - test_accelerated_w8a16_kv8_explicit_quantize_off_and_cpu_to_cuda_promotion
  - test_accelerated_matches_exact_optimized_and_exact_eager_cpu
  - test_accelerated_matches_exact_optimized_and_exact_eager_cuda
  - test_accelerated_live_asap3r_activation_and_exact_scale_pose_cuda
  - test_accelerated_all_backends_and_quantize_modes_end_to_end_cpu
  - test_accelerated_all_backends_and_quantize_modes_end_to_end_cuda
- Dynamic AAT cache sizing & live resize/free (CPU + CUDA):
  - test_aat_cache_auto_sizing_and_cli_parsing_cpu
  - test_aat_cache_auto_sizing_cuda
  - test_live_aat_cache_resize_and_free_parity_cuda
"""

from __future__ import annotations

import copy
import gc
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from memor import (
    AcceleratedConfig,
    GeometryDecoder,
    GeometryPrediction,
    InferenceConfig,
    Memor,
    QuantizedWeightReport,
    has_w8a16_weights,
    quantize_model_weights,
)
from memor.engine import (
    AcceleratedMemoryBackend,
    SharedVCTMemoryBank,
    W8A16Linear,
    W8A16PackedKVExporter,
    normalize_quantize_option,
    resolve_quantization_mode,
)
from memor.engine import accelerated as accelerated_module
from memor.engine.quantization import (
    quantize_linear_module_w8a16,
    quantize_packed_kv_exporter_w8a16,
)
from memor.kernels import (
    attend_vct_asap3r,
    dense_attention,
    dequantize_kv_per_token_int8,
    dequantize_per_channel_int8,
    quantize_kv_per_token_int8,
    quantize_per_channel_int8,
    streamed_dense_vct_attention,
    supports_asap3r_head_dim,
)
from memor.kernels import quantization as quant_kernel_module
from memor.models.consolidator import PackedKVExporter
from memor.models.folding import fold_model_weights
from tests.conftest import (
    make_tiny_config,
    make_tiny_model,
    make_tiny_model_and_geometry,
    save_standalone_checkpoint,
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


def _assert_geometry_finite(geom: GeometryPrediction, *, views: int, hw: tuple[int, int]) -> None:
    h, w = hw
    assert geom.camera_to_world.shape == (views, 4, 4)
    assert geom.local_points.shape == (views, h, w, 3)
    assert geom.points.shape == (views, h, w, 3)
    assert geom.mask.shape == (views, h, w) and geom.mask.dtype == torch.bool
    assert geom.scale is not None and geom.scale.ndim == 0 and geom.scale.item() > 0.0
    for tensor in (geom.camera_to_world, geom.local_points, geom.points, geom.scale):
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()


# ---------------------------------------------------------------------------
# Config & Quantize resolution
# ---------------------------------------------------------------------------


def test_accelerated_config_presets_and_validation() -> None:
    acc = AcceleratedConfig.from_preset("accelerated")
    assert acc == AcceleratedConfig()
    assert acc.vct_budget == pytest.approx(0.02)
    assert acc.vct_min_sampled_keys == 2_048
    assert acc.vct_dense_token_threshold == 53_248
    assert acc.pose_dense_token_threshold == 2_000_000
    assert acc.encode_batch_views == 32
    assert acc.projection_chunk_views == 64
    assert acc.query_chunk_tokens == 32_768
    assert acc.decode_chunk_views == 128
    assert acc.host_residual_above_tokens == 700_000
    assert acc.warm_start_kmeans is True
    assert acc.seed == 31

    w8a16_kv8 = AcceleratedConfig.from_preset("accelerated_w8a16_kv8")
    assert w8a16_kv8.encode_batch_views == 32
    assert w8a16_kv8.projection_chunk_views == 64
    assert w8a16_kv8.query_chunk_tokens == 32_768
    assert w8a16_kv8.host_residual_above_tokens == 350_000
    assert w8a16_kv8.vct_dense_token_threshold == 32_768
    assert w8a16_kv8.decode_chunk_views == 128

    # Overrides: explicit None clears host_residual_above_tokens, None elsewhere keeps preset value.
    overridden = AcceleratedConfig.from_preset(
        "accelerated_w8a16_kv8",
        host_residual_above_tokens=None,
        encode_batch_views=None,
        vct_budget=0.05,
    )
    assert overridden.host_residual_above_tokens is None
    assert overridden.encode_batch_views == 32
    assert overridden.vct_budget == pytest.approx(0.05)

    removed_sparse = "_".join(("accelerated", "sparse"))
    removed_vram_preset = "_".join(("accelerated", "low", "vram"))
    for bad_preset in ("exact_optimized", removed_sparse, removed_vram_preset):
        with pytest.raises(ValueError, match="preset"):
            AcceleratedConfig.from_preset(bad_preset)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown AcceleratedConfig options"):
        AcceleratedConfig.from_preset("accelerated", nonexistent=1)

    for bad_kwargs in (
        {"vct_budget": 0.0},
        {"vct_budget": -0.1},
        {"vct_budget": 1.1},
        {"vct_budget": True},
        {"vct_budget": float("nan")},
        {"vct_budget": float("inf")},
        {"vct_min_sampled_keys": 1},
        {"vct_dense_token_threshold": -1},
        {"pose_dense_token_threshold": -1},
        {"encode_batch_views": 0},
        {"projection_chunk_views": 0},
        {"query_chunk_tokens": 0},
        {"decode_chunk_views": 0},
        {"host_residual_above_tokens": -1},
    ):
        with pytest.raises(ValueError):
            AcceleratedConfig(**bad_kwargs)  # type: ignore[arg-type]


def test_inference_config_quantize_and_backend_resolution() -> None:
    assert normalize_quantize_option(None) == "off"
    assert normalize_quantize_option(False) == "off"
    assert normalize_quantize_option(True) == "auto"
    for mode in ("auto", "off", "w8a16", "kv_int8", "w8a16_kv8"):
        assert normalize_quantize_option(mode) == mode
    for bad in ("int4", 8, "w4a16"):
        with pytest.raises(ValueError, match="quantize"):
            normalize_quantize_option(bad)  # type: ignore[arg-type]

    # Auto resolution per backend: only accelerated_w8a16_kv8 turns on (True, True).
    assert InferenceConfig(backend="accelerated_w8a16_kv8", quantize="auto").resolve_quantization(
        "accelerated_w8a16_kv8"
    ) == (True, True)
    # Explicit quantize="off" must NEVER be silently overridden on accelerated_w8a16_kv8.
    assert InferenceConfig(backend="accelerated_w8a16_kv8", quantize="off").resolve_quantization(
        "accelerated_w8a16_kv8"
    ) == (False, False)
    assert resolve_quantization_mode("off", backend="accelerated_w8a16_kv8") == (False, False)
    assert resolve_quantization_mode(False, backend="accelerated_w8a16_kv8") == (False, False)
    assert resolve_quantization_mode("auto", backend="accelerated_w8a16_kv8") == (True, True)

    assert InferenceConfig(backend="accelerated", quantize="auto").resolve_quantization(
        "accelerated"
    ) == (False, False)
    assert InferenceConfig(backend="accelerated", quantize="off").resolve_quantization(
        "accelerated"
    ) == (False, False)
    assert InferenceConfig(backend="accelerated", quantize="w8a16").resolve_quantization(
        "accelerated"
    ) == (True, False)
    assert InferenceConfig(backend="accelerated", quantize="kv_int8").resolve_quantization(
        "accelerated"
    ) == (False, True)
    assert InferenceConfig(backend="accelerated", quantize="w8a16_kv8").resolve_quantization(
        "accelerated"
    ) == (True, True)

    for backend in ("exact_eager", "exact_optimized"):
        assert InferenceConfig(backend=backend, quantize="auto").resolve_quantization(backend) == (
            False,
            False,
        )
        assert InferenceConfig(backend=backend, quantize="w8a16").resolve_quantization(backend) == (
            True,
            False,
        )
        for kv_mode in ("kv_int8", "w8a16_kv8"):
            with pytest.raises(ValueError, match="KV-INT8"):
                InferenceConfig(backend=backend, quantize=kv_mode)  # type: ignore[arg-type]
            # Even with backend="auto", resolving against exact_* backends rejects KV-INT8.
            auto_cfg = InferenceConfig(backend="auto", quantize=kv_mode)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="KV-INT8"):
                auto_cfg.resolve_quantization(backend)  # type: ignore[arg-type]

    # Removed and renamed backend names must be rejected cleanly.
    removed_backends = (
        "_".join(("accelerated", "sparse")),
        "_".join(("accelerated", "low", "vram")),
        "eag" + "er",
        "optim" + "ized",
    )
    for removed in removed_backends:
        with pytest.raises(ValueError, match="backend must be one of"):
            InferenceConfig(backend=removed)  # type: ignore[arg-type]

    # AcceleratedConfig resolution & InferenceConfig validation.
    cfg_override = InferenceConfig(backend="accelerated", host_residual_above_tokens=12345)
    assert (
        cfg_override.resolve_accelerated_config("accelerated").host_residual_above_tokens == 12345
    )
    custom_acc = AcceleratedConfig.from_preset("accelerated_w8a16_kv8", vct_budget=0.05)
    assert (
        InferenceConfig(
            backend="accelerated_w8a16_kv8", accelerated=custom_acc
        ).resolve_accelerated_config("accelerated_w8a16_kv8")
        is custom_acc
    )

    with pytest.raises(ValueError, match="quantize"):
        InferenceConfig(quantize="int4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="AcceleratedConfig"):
        InferenceConfig(accelerated={"vct_budget": 0.05})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# W8A16 Weight Quantization (CPU + CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(17, 33), (1, 1), (31, 259), (0, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_per_channel_int8_quantize_dequantize_cpu(
    shape: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(101)
    weight = torch.randn(shape, dtype=torch.float32, generator=gen)
    if shape[0] >= 3 and shape[1] > 0:
        weight[0].zero_()  # zero-row edge case -> clamped min scale

    w_q, w_s = quantize_per_channel_int8(weight)
    assert w_q.dtype == torch.int8 and w_q.shape == shape
    assert w_s.dtype == torch.float32 and w_s.shape == (shape[0],)
    if shape[0] >= 3 and shape[1] > 0:
        assert torch.all(w_q[0] == 0)
        assert w_s[0].item() == pytest.approx(1e-8 / 127.0)

    deq = dequantize_per_channel_int8(w_q, w_s, dtype)
    assert deq.dtype == dtype and deq.shape == shape
    if shape[0] > 0 and shape[1] > 0:
        ref_fp32 = w_q.to(torch.float32) * w_s.unsqueeze(1)
        assert torch.equal(deq, ref_fp32.to(dtype))
        # Quantization error per row is bounded by 0.5 * scale (+ tiny FP32 rounding).
        max_row_err = (ref_fp32 - weight).abs().amax(dim=1)
        assert torch.all(max_row_err <= 0.5 * w_s + 1e-6)

        # Row slice matches slicing full dequantization bitwise.
        if shape[0] > 4:
            sl = slice(2, shape[0] - 1)
            deq_slice = dequantize_per_channel_int8(w_q[sl], w_s[sl], dtype)
            assert torch.equal(deq_slice, deq[sl])

    # Empty-column dequantization returns an empty tensor cleanly.
    empty_col = dequantize_per_channel_int8(
        torch.empty((16, 0), dtype=torch.int8), torch.ones(16, dtype=torch.float32), dtype
    )
    assert empty_col.shape == (16, 0) and empty_col.dtype == dtype

    with pytest.raises(ValueError, match="2-D"):
        quantize_per_channel_int8(torch.randn(4, 4, 4))


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(17, 33), (63, 513), (129, 257), (0, 32)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_per_channel_int8_triton_cuda_matches_pytorch(
    shape: tuple[int, int],
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(102)
    weight = torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen)
    if shape[0] >= 2 and shape[1] > 0:
        weight[1].zero_()

    w_q, w_s = quantize_per_channel_int8(weight)
    w_q_cpu, w_s_cpu = quantize_per_channel_int8(weight.cpu())
    assert torch.equal(w_q.cpu(), w_q_cpu)
    torch.testing.assert_close(w_s.cpu(), w_s_cpu, atol=1e-7, rtol=1e-6)

    triton_out = dequantize_per_channel_int8(w_q, w_s, dtype)
    # Contiguous row slice (hits Triton kernel) & strided slice (hits PyTorch fallback).
    if shape[0] >= 10:
        sl_contig = slice(3, shape[0] - 2)
        triton_slice = dequantize_per_channel_int8(w_q[sl_contig], w_s[sl_contig], dtype)
        strided_slice = dequantize_per_channel_int8(w_q[::2], w_s[::2], dtype)

    monkeypatch.setattr(quant_kernel_module, "triton_is_usable", lambda *_a, **_kw: False)
    ref_out = dequantize_per_channel_int8(w_q, w_s, dtype)
    assert torch.equal(triton_out, ref_out)

    if shape[0] >= 10:
        assert torch.equal(triton_slice, ref_out[3 : shape[0] - 2])
        assert torch.equal(strided_slice, ref_out[::2])


def test_quantize_model_weights_scope_guards_and_idempotency() -> None:
    model, geometry = make_tiny_model_and_geometry(seed=103)
    assert has_w8a16_weights(model) is False
    assert geometry.is_quantized is False

    model.train()
    with pytest.raises(ValueError, match="eval-mode"):
        quantize_model_weights(model)
    model.eval()

    report = quantize_model_weights(model)
    geom_report = geometry.quantize_w8a16_()
    assert isinstance(report, QuantizedWeightReport)
    assert report.num_tensors > 0 and geom_report.num_tensors > 0
    assert report.num_elements > 0 and geom_report.num_elements > 0
    assert report.bytes_saved > 0 and geom_report.bytes_saved > 0
    assert has_w8a16_weights(model) is True
    assert geometry.is_quantized is True

    # Idempotent second call quantizes zero additional tensors.
    second = quantize_model_weights(model)
    assert second == QuantizedWeightReport(num_tensors=0, num_elements=0, bytes_saved=0)
    assert geometry.quantize_w8a16_() == QuantizedWeightReport(
        num_tensors=0, num_elements=0, bytes_saved=0
    )

    # Exact module partitioning check on Memor trunk + GeometryDecoder.
    expected_trunk_prefixes = ("encoder.blocks.", "consolidator.blocks.")
    assert isinstance(model.consolidator.kv_exporter, W8A16PackedKVExporter)
    assert model.consolidator.kv_exporter._w8_weight.dtype == torch.int8
    assert model.consolidator.kv_exporter._w8_scale.dtype == torch.float32
    assert isinstance(geometry.vct_kv_exporter.projk, W8A16Linear)
    assert isinstance(geometry.vct_kv_exporter.projv, W8A16Linear)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if name.startswith(expected_trunk_prefixes):
                assert isinstance(mod, W8A16Linear), f"Expected W8A16Linear for {name}"
                assert mod._w8_weight.dtype == torch.int8
                assert mod._w8_scale.dtype == torch.float32
                if mod.bias is not None:
                    assert mod.bias.dtype == torch.float32
            else:
                assert type(mod) is nn.Linear, f"Physical/non-trunk linear {name} must stay FP32"
                assert mod.weight.dtype == torch.float32
                if mod.bias is not None:
                    assert mod.bias.dtype == torch.float32

    for dec_mod in (geometry.pointmap_decoder, geometry.pose_decoder, geometry.scale_decoder):
        for name, mod in dec_mod.named_modules():
            if isinstance(mod, nn.Linear):
                if name.startswith("blocks."):
                    assert isinstance(mod, W8A16Linear), name
                else:
                    assert type(mod) is nn.Linear and mod.weight.dtype == torch.float32, name

    # Explicitly assert key physical & non-trunk layers stayed FP32.
    assert model.encoder.patch_embed.proj.weight.dtype == torch.float32
    assert model.encoder.cls_token.dtype == torch.float32
    assert model.encoder.storage_tokens is not None
    assert model.encoder.storage_tokens.dtype == torch.float32
    assert geometry.scale_decoder.scale_token.dtype == torch.float32
    assert type(geometry.pointmap_decoder.head) is nn.Linear
    assert geometry.pointmap_decoder.head.weight.dtype == torch.float32
    for sub in geometry.pose_decoder.camera_head.modules():
        if isinstance(sub, nn.Linear):
            assert type(sub) is nn.Linear and sub.weight.dtype == torch.float32
    for sub in geometry.scale_decoder.mlp.modules():
        if isinstance(sub, nn.Linear):
            assert type(sub) is nn.Linear and sub.weight.dtype == torch.float32
    for pname, param in model.named_parameters():
        if param.numel() > 0:
            assert param.dtype == torch.float32, f"Non-empty parameter {pname} must remain FP32"

    # Exercise W8A16Linear.forward (plain, autocast, bias_mask, and bias mutation invalidation).
    lin = nn.Linear(16, 12, bias=True).eval()
    lin.register_buffer("bias_mask", torch.tensor([1.0] * 6 + [0.0] * 6))
    quantize_linear_module_w8a16(lin)
    assert isinstance(lin, W8A16Linear)
    x = torch.randn(4, 16)
    y_fp32 = lin(x)
    assert y_fp32.dtype == torch.float32
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_bf16 = lin(x)
    assert y_bf16.dtype == torch.bfloat16
    with torch.no_grad():
        lin.bias[:6].add_(5.0)
    y_mut = lin(x)
    torch.testing.assert_close(
        y_mut[:, :6] - y_fp32[:, :6], torch.full((4, 6), 5.0), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(y_mut[:, 6:], y_fp32[:, 6:], atol=1e-6, rtol=0)


@pytest.mark.cuda
def test_w8a16_cuda_vram_reduction() -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=512,
        num_heads=8,
        encoder_depth=4,
        consolidator_depth=4,
        vct_depth=2,
        pose_head_hidden_dim=128,
        scale_head_hidden_dim=128,
    )
    gc.collect()
    torch.cuda.empty_cache()
    base_bytes = torch.cuda.memory_allocated()

    model = make_tiny_model(seed=104, config=cfg).cuda()
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated() - base_bytes
    before_reserved = torch.cuda.memory_reserved()

    # quantize_model_weights must free replaced FP32 CUDA tensors immediately without manual gc.
    report = quantize_model_weights(model)
    torch.cuda.synchronize()
    after_bytes = torch.cuda.memory_allocated() - base_bytes
    after_reserved = torch.cuda.memory_reserved()

    assert report.bytes_saved > 0
    quantized_fp32_bytes = report.num_elements * 4
    dropped_bytes = before_bytes - after_bytes
    assert dropped_bytes >= 0.60 * quantized_fp32_bytes, (
        f"Expected >= 60% immediate drop of quantized FP32 weight bytes without extra gc/forward: "
        f"dropped={dropped_bytes}, quantized_fp32={quantized_fp32_bytes}, "
        f"before={before_bytes}, after={after_bytes}"
    )
    assert after_bytes < before_bytes * 0.45, (
        f"Expected >55% immediate VRAM drop from FP32 to W8A16 without manual gc.collect(): "
        f"before={before_bytes}, after={after_bytes}"
    )
    assert after_reserved < before_reserved, (
        f"Expected immediate reserved VRAM release from quantize_model_weights: "
        f"before={before_reserved}, after={after_reserved}"
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _snapshot_w8_buffers(model: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    snap: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (W8A16Linear, W8A16PackedKVExporter)):
            snap[name] = (
                mod._w8_weight.detach().cpu().clone(),
                mod._w8_scale.detach().cpu().clone(),
            )
    return snap


def test_w8a16_dtype_cast_and_device_transfer_preserves_fp32_scales_cpu() -> None:
    model = make_tiny_model(seed=105)
    model.fold_weights_()
    quantize_model_weights(model)
    orig = _snapshot_w8_buffers(model)
    assert orig
    orig_exp_nw = model.consolidator.kv_exporter.norm_weight.detach().cpu().clone()
    orig_exp_nb = model.consolidator.kv_exporter.norm_bias.detach().cpu().clone()
    assert model.consolidator.kv_exporter.bias is not None
    orig_exp_b = model.consolidator.kv_exporter.bias.detach().cpu().clone()

    for target_dtype in (torch.bfloat16, torch.float16):
        casted = copy.deepcopy(model).to(target_dtype)
        for name, mod in casted.named_modules():
            if isinstance(mod, (W8A16Linear, W8A16PackedKVExporter)):
                assert mod._w8_weight.dtype == torch.int8, name
                assert mod._w8_scale.dtype == torch.float32, name
                ref_w, ref_s = orig[name]
                assert torch.equal(mod._w8_weight.cpu(), ref_w), f"weight changed for {name}"
                assert torch.equal(mod._w8_scale.cpu(), ref_s), f"scale corrupted for {name}"
        exp = casted.consolidator.kv_exporter
        assert exp.norm_weight.dtype == torch.float32 and torch.equal(exp.norm_weight, orig_exp_nw)
        assert exp.norm_bias.dtype == torch.float32 and torch.equal(exp.norm_bias, orig_exp_nb)
        assert exp.bias is not None and exp.bias.dtype == torch.float32
        torch.testing.assert_close(exp.bias, orig_exp_b, atol=1e-3, rtol=1e-2)


@pytest.mark.cuda
def test_w8a16_dtype_cast_and_device_transfer_preserves_fp32_scales_cuda() -> None:
    skip_if_no_cuda()
    model = make_tiny_model(seed=106)
    model.fold_weights_()
    quantize_model_weights(model)
    orig = _snapshot_w8_buffers(model)

    # CPU -> CUDA -> .to(bfloat16) -> CPU -> CUDA -> .to(float16)
    model.cuda()
    for mod in model.modules():
        if isinstance(mod, (W8A16Linear, W8A16PackedKVExporter)):
            assert mod._w8_weight.is_cuda and mod._w8_weight.dtype == torch.int8
            assert mod._w8_scale.is_cuda and mod._w8_scale.dtype == torch.float32

    model.to(torch.bfloat16).cpu().cuda().to(torch.float16)
    for name, mod in model.named_modules():
        if isinstance(mod, (W8A16Linear, W8A16PackedKVExporter)):
            ref_w, ref_s = orig[name]
            assert mod._w8_weight.is_cuda and mod._w8_weight.dtype == torch.int8
            assert mod._w8_scale.is_cuda and mod._w8_scale.dtype == torch.float32
            assert torch.equal(mod._w8_weight.cpu(), ref_w), f"weight changed for {name}"
            assert torch.equal(mod._w8_scale.cpu(), ref_s), f"scale corrupted for {name}"


def test_w8a16_shared_parameter_safety_and_state_dict_safetensors_roundtrip(
    tmp_path: Path,
) -> None:
    # 1. Shared nn.Parameter safety (both W8A16Linear and W8A16PackedKVExporter).
    shared_w = nn.Parameter(torch.randn(16, 32), requires_grad=False)
    orig_snapshot = shared_w.detach().clone()
    lin_a = nn.Linear(32, 16, bias=False).eval()
    lin_b = nn.Linear(32, 16, bias=False).eval()
    lin_a.weight = shared_w
    lin_b.weight = shared_w

    shared_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    elems_a, saved_a = quantize_linear_module_w8a16(lin_a, shared_cache=shared_cache)
    elems_b, saved_b = quantize_linear_module_w8a16(lin_b, shared_cache=shared_cache)
    assert elems_a == 16 * 32 and saved_a > 0
    assert elems_b == 0 and saved_b == 0
    # External shared_w must NOT have been wiped in place!
    assert torch.equal(shared_w.detach(), orig_snapshot)
    assert isinstance(lin_a, W8A16Linear) and isinstance(lin_b, W8A16Linear)
    assert torch.equal(lin_a._w8_weight, lin_b._w8_weight)
    assert torch.equal(lin_a._w8_scale, lin_b._w8_scale)

    exp_shared_w = nn.Parameter(torch.randn(2 * 2 * 16, 16), requires_grad=False)
    exp_snapshot = exp_shared_w.detach().clone()
    exp_a = PackedKVExporter(16, 2, bias=False).eval()
    exp_b = PackedKVExporter(16, 2, bias=False).eval()
    exp_a.weight = exp_shared_w
    exp_b.weight = exp_shared_w
    exp_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    ea, _ = quantize_packed_kv_exporter_w8a16(exp_a, shared_cache=exp_cache)
    eb, _ = quantize_packed_kv_exporter_w8a16(exp_b, shared_cache=exp_cache)
    assert ea == exp_snapshot.numel() and eb == 0
    assert torch.equal(exp_shared_w.detach(), exp_snapshot)
    assert isinstance(exp_a, W8A16PackedKVExporter) and isinstance(exp_b, W8A16PackedKVExporter)
    assert torch.equal(exp_a._w8_weight, exp_b._w8_weight)
    assert torch.equal(exp_a._w8_scale, exp_b._w8_scale)

    # Also test quantize_model_weights directly on a Memor model with tied trunk Linear weights.
    tied_model = make_tiny_model(seed=106)
    tied_orig_param = tied_model.encoder.blocks[0].attn.proj.weight
    tied_orig_copy = tied_orig_param.detach().clone()
    tied_model.encoder.blocks[1].attn.proj.weight = tied_orig_param
    quantize_model_weights(tied_model)
    assert torch.equal(tied_orig_param.detach(), tied_orig_copy)
    p0 = tied_model.encoder.blocks[0].attn.proj
    p1 = tied_model.encoder.blocks[1].attn.proj
    assert isinstance(p0, W8A16Linear) and isinstance(p1, W8A16Linear)
    assert torch.equal(p0._w8_weight, p1._w8_weight) and torch.equal(p0._w8_scale, p1._w8_scale)

    # 2. Lossless state_dict / load_state_dict roundtrip + .safetensors reload (unfolded & folded).
    gen = torch.Generator().manual_seed(107)
    images = torch.rand(2, 3, 32, 32, generator=gen)

    for do_fold in (False, True):
        q_model, q_geom = make_tiny_model_and_geometry(seed=107)
        if do_fold:
            q_model.fold_weights_()
            q_geom.fold_weights_()
        quantize_model_weights(q_model)
        q_geom.quantize_w8a16_()
        orig_snap = _snapshot_w8_buffers(q_model)

        sd = q_model.state_dict()
        gsd = q_geom.state_dict()
        assert not any("_w8_weight" in k or "_w8_scale" in k for k in sd)
        assert not any("_w8_weight" in k or "_w8_scale" in k for k in gsd)
        assert "consolidator.kv_exporter.weight" in sd
        assert "vct_kv_exporter.projk.weight" in gsd
        assert sd["consolidator.kv_exporter.weight"].dtype == torch.float32

        # Reload into an already-quantized target model: stays W8A16 and preserves int8/scale!
        target_q, target_g = make_tiny_model_and_geometry(seed=999)
        if do_fold:
            target_q.fold_weights_()
            target_g.fold_weights_()
        quantize_model_weights(target_q)
        target_g.quantize_w8a16_()
        target_q.load_state_dict(sd, strict=True)
        target_g.load_state_dict(gsd, strict=True)
        assert has_w8a16_weights(target_q) and target_g.is_quantized
        reloaded_snap = _snapshot_w8_buffers(target_q)
        assert set(reloaded_snap) == set(orig_snap)
        for name, (ref_w, ref_s) in orig_snap.items():
            got_w, got_s = reloaded_snap[name]
            assert torch.equal(got_w, ref_w), f"lossy int8 reload on {name} (fold={do_fold})"
            torch.testing.assert_close(got_s, ref_s, atol=1e-7, rtol=1e-6)

        # Save to .safetensors and reload via Memor/GeometryDecoder.from_checkpoint -> bitwise!
        ckpt_dir = tmp_path / f"w8_roundtrip_fold_{do_fold}"
        ckpt_path = save_standalone_checkpoint(q_model, ckpt_dir, geometry=q_geom)
        from_ckpt = Memor.from_checkpoint(ckpt_path, device="cpu")
        from_ckpt_g = GeometryDecoder.from_checkpoint(ckpt_path, device="cpu")
        quantize_model_weights(from_ckpt)
        from_ckpt_g.quantize_w8a16_()

        ref_geom = q_model.reconstruct(
            images, geometry=q_geom, backend="exact_eager", routing="dense"
        )
        got_geom = from_ckpt.reconstruct(
            images, geometry=from_ckpt_g, backend="exact_eager", routing="dense"
        )
        _assert_geometry_close(got_geom, ref_geom, atol_pose=1e-6, atol_pts=1e-6, atol_scale=1e-6)

    # 3. Missing weight key handling in strict=False load_state_dict.
    q_missing, q_missing_g = make_tiny_model_and_geometry(seed=108)
    quantize_model_weights(q_missing)
    q_missing_g.quantize_w8a16_()
    partial_sd = {
        k: v for k, v in q_missing.state_dict().items() if k != "consolidator.kv_exporter.weight"
    }
    incompatible = q_missing.load_state_dict(partial_sd, strict=False)
    assert "consolidator.kv_exporter.weight" in incompatible.missing_keys
    partial_gsd = {
        k: v for k, v in q_missing_g.vct_kv_exporter.state_dict().items() if k != "projk.weight"
    }
    incomp_g = q_missing_g.vct_kv_exporter.load_state_dict(partial_gsd, strict=False)
    assert "projk.weight" in incomp_g.missing_keys


def test_w8a16_sequential_all_backends_and_fold_idempotency_cpu() -> None:
    model, geometry = make_tiny_model_and_geometry(seed=109)
    gen = torch.Generator().manual_seed(109)
    images = torch.rand(4, 3, 32, 32, generator=gen)

    # Start with accelerated_w8a16_kv8 (folds + quantizes model & geometry in place).
    with model.build_memory(images[:2], backend="accelerated_w8a16_kv8") as mem0:
        assert has_w8a16_weights(model) is True
        assert mem0.backend_stats()["folded_scales"] > 0
        mem0.extend(images[2:4])
        _assert_geometry_finite(geometry.decode(mem0), views=4, hw=(32, 32))
        assert geometry.is_quantized is True

    # fold_model_weights on an already-folded W8A16 model must return 0 cleanly.
    assert fold_model_weights(model) == 0
    assert geometry.fold_weights_() == 0

    # Run all 4 backends sequentially on the SAME quantized model with lazy extend().
    for backend in (
        "exact_eager",
        "exact_optimized",
        "accelerated",
        "accelerated_w8a16_kv8",
    ):
        with model.build_memory(images[:2], backend=backend) as mem:  # type: ignore[arg-type]
            assert mem.backend == backend
            assert mem.has_causal_cache is False
            g_init = geometry.decode(mem)
            _assert_geometry_finite(g_init, views=2, hw=(32, 32))
            mem.extend(images[2:4])
            assert mem.has_causal_cache is True
            g_ext = geometry.decode(mem)
            _assert_geometry_finite(g_ext, views=4, hw=(32, 32))
            if backend in ("accelerated", "accelerated_w8a16_kv8"):
                assert mem.backend_stats()["folded_scales"] == 0

    # fold_model_weights on an already-folded BF16-stored model also returns 0 cleanly.
    bf16_model = make_tiny_model(seed=109)
    assert bf16_model.fold_weights_() > 0
    bf16_model.store_weights_in_compute_dtype_(torch.bfloat16)
    assert fold_model_weights(bf16_model) == 0


@pytest.mark.cuda
def test_w8a16_sequential_all_backends_and_fold_idempotency_cuda() -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=110, config=cfg)
    model.cuda()
    geometry.to("cuda")
    gen = torch.Generator().manual_seed(110)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    with model.build_memory(images[:3], backend="accelerated_w8a16_kv8") as mem0:
        assert has_w8a16_weights(model) is True
        mem0.extend(images[3:6])
        _assert_geometry_finite(geometry.decode(mem0), views=6, hw=(32, 32))

    assert fold_model_weights(model) == 0
    assert geometry.fold_weights_() == 0

    for backend in (
        "exact_eager",
        "exact_optimized",
        "accelerated",
        "accelerated_w8a16_kv8",
    ):
        with model.build_memory(images[:3], backend=backend) as mem:  # type: ignore[arg-type]
            assert mem.backend == backend
            assert mem.has_causal_cache is False
            _assert_geometry_finite(geometry.decode(mem), views=3, hw=(32, 32))
            mem.extend(images[3:6])
            assert mem.has_causal_cache is True
            _assert_geometry_finite(geometry.decode(mem), views=6, hw=(32, 32))

    bf16_model = make_tiny_model(seed=110, config=cfg).cuda()
    assert bf16_model.fold_weights_() > 0
    bf16_model.store_weights_in_compute_dtype_(torch.bfloat16)
    assert fold_model_weights(bf16_model) == 0


# ---------------------------------------------------------------------------
# KV-INT8 Quantization (CPU + CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_kv_per_token_int8_quantize_dequantize_cpu(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(201)
    heads = 3
    for num_tokens in (0, 1, 19):
        x = torch.randn(heads, num_tokens, head_dim, generator=gen).to(dtype)
        if num_tokens >= 2:
            x[:, 0].zero_()
        q_kv, s_kv = quantize_kv_per_token_int8(x)
        assert q_kv.dtype == torch.int8 and q_kv.shape == (heads, num_tokens, head_dim)
        assert s_kv.dtype == torch.float16 and s_kv.shape == (heads, num_tokens)

        deq = dequantize_kv_per_token_int8(q_kv, s_kv, dtype)
        assert deq.dtype == dtype and deq.shape == x.shape
        if num_tokens > 0:
            err = (deq.float() - x.float()).abs().amax(dim=-1)
            assert torch.all(err <= s_kv.float() + 2e-2)

    # Preallocated sliced buffers.
    x_sub = torch.randn(heads, 13, head_dim, generator=gen).to(dtype)
    q_buf = torch.zeros(heads, 30, head_dim, dtype=torch.int8)
    s_buf = torch.zeros(heads, 30, dtype=torch.float16)
    quantize_kv_per_token_int8(x_sub, out_q=q_buf[:, 5:18], out_s=s_buf[:, 5:18])
    q_direct, s_direct = quantize_kv_per_token_int8(x_sub)
    assert torch.equal(q_buf[:, 5:18], q_direct)
    assert torch.equal(s_buf[:, 5:18], s_direct)
    assert torch.count_nonzero(q_buf[:, :5]) == 0 and torch.count_nonzero(q_buf[:, 18:]) == 0

    with pytest.raises(ValueError, match="head-major"):
        quantize_kv_per_token_int8(torch.randn(2, 4))


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kv_per_token_int8_triton_cuda_matches_pytorch(
    head_dim: int,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(202)
    heads = 4
    for num_tokens in (0, 1, 17, 64, 131):
        x = torch.randn(heads, num_tokens, head_dim, device="cuda", dtype=dtype, generator=gen)
        if num_tokens >= 2:
            x[0, 0].zero_()

        # Contiguous output + preallocated sub-slice output both use the Triton kernel.
        triton_q, triton_s = quantize_kv_per_token_int8(x)
        q_buf = torch.zeros(heads, num_tokens + 10, head_dim, device="cuda", dtype=torch.int8)
        s_buf = torch.zeros(heads, num_tokens + 10, device="cuda", dtype=torch.float16)
        quantize_kv_per_token_int8(
            x, out_q=q_buf[:, 4 : 4 + num_tokens], out_s=s_buf[:, 4 : 4 + num_tokens]
        )
        assert torch.equal(q_buf[:, 4 : 4 + num_tokens], triton_q)
        assert torch.equal(s_buf[:, 4 : 4 + num_tokens], triton_s)

        with monkeypatch.context() as mp:
            mp.setattr(quant_kernel_module, "triton_is_usable", lambda *_a, **_kw: False)
            ref_q, ref_s = quantize_kv_per_token_int8(x)

        assert torch.equal(triton_s, ref_s)
        if num_tokens > 0:
            q_diff = (triton_q.int() - ref_q.int()).abs()
            # Triton div.approx.f32 vs IEEE div.rn.f32 can differ by at most 1 LSB at half-way ties.
            assert int(q_diff.max().item()) <= 1
            assert float((q_diff > 0).float().mean().item()) < 2e-3
            if num_tokens >= 2:
                assert torch.count_nonzero(triton_q[0, 0]) == 0
        else:
            assert torch.equal(triton_q, ref_q)

        deq_triton = dequantize_kv_per_token_int8(triton_q, triton_s, dtype)
        deq_sliced = dequantize_kv_per_token_int8(
            q_buf[:, 4 : 4 + num_tokens], s_buf[:, 4 : 4 + num_tokens], dtype
        )
        assert torch.equal(deq_sliced, deq_triton)
        with monkeypatch.context() as mp:
            mp.setattr(quant_kernel_module, "triton_is_usable", lambda *_a, **_kw: False)
            deq_triton_pt = dequantize_kv_per_token_int8(triton_q, triton_s, dtype)
            deq_ref = dequantize_kv_per_token_int8(ref_q, ref_s, dtype)
        assert torch.equal(deq_triton, deq_triton_pt)
        if num_tokens > 0:
            # Each element differs by at most 1 quantization step (scale) + low-precision cast ULP.
            max_step = triton_s.float().unsqueeze(-1) * 1.05 + 2e-2
            assert torch.all((deq_triton.float() - deq_ref.float()).abs() <= max_step)
            assert torch.all(
                (deq_triton.float() - x.float()).abs() <= triton_s.float().unsqueeze(-1) + 2e-2
            )
        else:
            assert torch.equal(deq_triton, deq_ref)


# ---------------------------------------------------------------------------
# ASAP3R VCT Attention (CPU + CUDA)
# ---------------------------------------------------------------------------


def test_supports_asap3r_head_dim_and_cpu_fallback() -> None:
    for d in (16, 32, 64, 128):
        assert supports_asap3r_head_dim(d) is True
    for d in (0, 8, 12, 24, 48, 96, 192, 256):
        assert supports_asap3r_head_dim(d) is False

    gen = torch.Generator().manual_seed(401)
    h, m, n_spec, n_cand, d = 2, 16, 3, 32, 64
    for dtype, use_kv8 in (
        (torch.float32, False),
        (torch.bfloat16, False),
        (torch.bfloat16, True),
    ):
        q_hm = torch.randn(h, m, d, generator=gen).to(dtype)
        k_spec = torch.randn(h, n_spec, d, generator=gen).to(dtype)
        v_spec = torch.randn(h, n_spec, d, generator=gen).to(dtype)
        k_cand_raw = torch.randn(h, n_cand, d, generator=gen).to(dtype)
        v_cand_raw = torch.randn(h, n_cand, d, generator=gen).to(dtype)
        if use_kv8:
            k_cand, k_cand_s = quantize_kv_per_token_int8(k_cand_raw)
            v_cand, v_cand_s = quantize_kv_per_token_int8(v_cand_raw)
        else:
            k_cand, k_cand_s = k_cand_raw, None
            v_cand, v_cand_s = v_cand_raw, None

        out, centroids = attend_vct_asap3r(
            q_hm,
            k_special_hm=k_spec,
            v_special_hm=v_spec,
            k_cand_hm=k_cand,
            k_cand_s=k_cand_s,
            v_cand_hm=v_cand,
            v_cand_s=v_cand_s,
            patches_per_view=16,
            view_ids=[0],
            budget_fraction=0.5,
            min_sampled_keys=8,
            softmax_scale=d**-0.5,
            generator=gen,
        )
        assert centroids is None
        ref = streamed_dense_vct_attention(
            q_hm.permute(1, 0, 2).contiguous(),
            k_special_hm=k_spec,
            v_special_hm=v_spec,
            k_cand_hm=k_cand,
            v_cand_hm=v_cand,
            k_cand_s=k_cand_s,
            v_cand_s=v_cand_s,
            softmax_scale=d**-0.5,
        )
        assert torch.equal(out, ref)

    # Empty query and empty candidate edge cases.
    empty_q = torch.empty(h, 0, d)
    empty_out, empty_c = attend_vct_asap3r(
        empty_q,
        k_special_hm=torch.randn(h, 2, d),
        v_special_hm=torch.randn(h, 2, d),
        k_cand_hm=torch.randn(h, 4, d),
        k_cand_s=None,
        v_cand_hm=torch.randn(h, 4, d),
        v_cand_s=None,
        patches_per_view=4,
        view_ids=None,
        budget_fraction=1.0,
        min_sampled_keys=2,
        softmax_scale=d**-0.5,
        generator=gen,
    )
    assert empty_out.shape == (0, h, d) and empty_c is None


@pytest.mark.cuda
@pytest.mark.parametrize(("head_dim", "dtype"), [(48, torch.bfloat16), (64, torch.float32)])
def test_asap3r_cuda_fallback_for_unsupported_head_dim_and_fp32(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(402)
    h, m, n_spec, n_cand = 2, 32, 4, 64
    q_hm = torch.randn(h, m, head_dim, device="cuda", dtype=dtype, generator=gen)
    k_spec = torch.randn(h, n_spec, head_dim, device="cuda", dtype=dtype, generator=gen)
    v_spec = torch.randn(h, n_spec, head_dim, device="cuda", dtype=dtype, generator=gen)
    k_cand = torch.randn(h, n_cand, head_dim, device="cuda", dtype=dtype, generator=gen)
    v_cand = torch.randn(h, n_cand, head_dim, device="cuda", dtype=dtype, generator=gen)

    out, centroids = attend_vct_asap3r(
        q_hm,
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        k_cand_s=None,
        v_cand_hm=v_cand,
        v_cand_s=None,
        patches_per_view=16,
        view_ids=[0, 1],
        budget_fraction=0.5,
        min_sampled_keys=8,
        softmax_scale=head_dim**-0.5,
        generator=gen,
    )
    assert centroids is None
    ref = streamed_dense_vct_attention(
        q_hm.permute(1, 0, 2).contiguous(),
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        v_cand_hm=v_cand,
        k_cand_s=None,
        v_cand_s=None,
        softmax_scale=head_dim**-0.5,
    )
    assert torch.equal(out, ref)


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_kv_int8", [False, True])
@pytest.mark.parametrize("num_special_per_view", [0, 1])
@pytest.mark.parametrize("use_view_ids", [True, False])
def test_asap3r_cuda_full_budget_matches_streamed_dense(
    head_dim: int,
    dtype: torch.dtype,
    use_kv_int8: bool,
    num_special_per_view: int,
    use_view_ids: bool,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(403)
    num_heads = 2
    num_views = 4
    patches_per_view = 64
    n_spec = num_views * num_special_per_view
    n_cand = num_views * patches_per_view
    q_views = [0, 2, 3] if use_view_ids else None
    num_q = (len(q_views) * patches_per_view) if q_views is not None else 192

    # Scale Q/K gently as in RMS-normalized VCT so scores are well-conditioned.
    q_hm = torch.randn(num_heads, num_q, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
    k_spec = (
        torch.randn(num_heads, n_spec, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
    )
    v_spec = (
        torch.randn(num_heads, n_spec, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
    )
    k_cand_raw = (
        torch.randn(num_heads, n_cand, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
    )
    v_cand_raw = (
        torch.randn(num_heads, n_cand, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
    )
    if use_kv_int8:
        k_cand, k_cand_s = quantize_kv_per_token_int8(k_cand_raw)
        v_cand, v_cand_s = quantize_kv_per_token_int8(v_cand_raw)
    else:
        k_cand, k_cand_s = k_cand_raw, None
        v_cand, v_cand_s = v_cand_raw, None

    scale = head_dim**-0.5
    out, centroids = attend_vct_asap3r(
        q_hm,
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        k_cand_s=k_cand_s,
        v_cand_hm=v_cand,
        v_cand_s=v_cand_s,
        patches_per_view=patches_per_view,
        view_ids=q_views,
        budget_fraction=1.0,
        min_sampled_keys=n_cand,
        softmax_scale=scale,
        generator=gen,
        kmeans_iters=4,
    )
    assert centroids is not None
    assert centroids.dtype == torch.float32
    assert centroids.shape[0] == num_heads and centroids.shape[2] == head_dim
    assert torch.isfinite(centroids).all()
    assert out.shape == (num_q, num_heads, head_dim) and out.dtype == dtype

    ref = streamed_dense_vct_attention(
        q_hm.permute(1, 0, 2).contiguous(),
        k_special_hm=k_spec,
        v_special_hm=v_spec,
        k_cand_hm=k_cand,
        v_cand_hm=v_cand,
        k_cand_s=k_cand_s,
        v_cand_s=v_cand_s,
        softmax_scale=scale,
    )
    max_err = float((out.float() - ref.float()).abs().max().item())
    assert max_err <= 3e-3, (
        f"ASAP3R full-budget mismatch (D={head_dim}, dtype={dtype}, kv8={use_kv_int8}, "
        f"spec={num_special_per_view}, view_ids={use_view_ids}): max_err={max_err:.6f}"
    )


@pytest.mark.cuda
@pytest.mark.parametrize("use_kv_int8", [False, True])
def test_asap3r_cuda_single_view_uneven_tokens_and_warm_start_kmeans(
    use_kv_int8: bool,
) -> None:
    skip_if_no_cuda()
    gen = torch.Generator(device="cuda").manual_seed(404)
    num_heads, head_dim, dtype = 2, 64, torch.bfloat16
    scale = head_dim**-0.5

    def _make_bank(
        n_views: int, ppv: int, spec_per_view: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        k_sp = (
            torch.randn(
                num_heads,
                n_views * spec_per_view,
                head_dim,
                device="cuda",
                dtype=dtype,
                generator=gen,
            )
            * 0.5
        )
        v_sp = (
            torch.randn(
                num_heads,
                n_views * spec_per_view,
                head_dim,
                device="cuda",
                dtype=dtype,
                generator=gen,
            )
            * 0.5
        )
        k_c = (
            torch.randn(
                num_heads, n_views * ppv, head_dim, device="cuda", dtype=dtype, generator=gen
            )
            * 0.5
        )
        v_c = (
            torch.randn(
                num_heads, n_views * ppv, head_dim, device="cuda", dtype=dtype, generator=gen
            )
            * 0.5
        )
        if use_kv_int8:
            kq, ks = quantize_kv_per_token_int8(k_c)
            vq, vs = quantize_kv_per_token_int8(v_c)
            return k_sp, v_sp, kq, ks, vq, vs
        return k_sp, v_sp, k_c, None, v_c, None

    # 1. Single view (V=1, uneven patches_per_view=73): every candidate key is self-view resident!
    for spec_per_view in (0, 1):
        ppv = 73
        k_sp, v_sp, k_c, k_s, v_c, v_s = _make_bank(1, ppv, spec_per_view)
        q_hm = (
            torch.randn(num_heads, ppv, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
        )
        out, centroids = attend_vct_asap3r(
            q_hm,
            k_special_hm=k_sp,
            v_special_hm=v_sp,
            k_cand_hm=k_c,
            k_cand_s=k_s,
            v_cand_hm=v_c,
            v_cand_s=v_s,
            patches_per_view=ppv,
            view_ids=[0],
            budget_fraction=1.0,
            min_sampled_keys=ppv,
            softmax_scale=scale,
            generator=gen,
        )
        assert centroids is not None
        ref = streamed_dense_vct_attention(
            q_hm.permute(1, 0, 2).contiguous(),
            k_special_hm=k_sp,
            v_special_hm=v_sp,
            k_cand_hm=k_c,
            v_cand_hm=v_c,
            k_cand_s=k_s,
            v_cand_s=v_s,
            softmax_scale=scale,
        )
        assert float((out.float() - ref.float()).abs().max().item()) <= 3e-3

    # 2. Multi-view uneven token counts (V=5, ppv=73 -> 365 candidates) + cross-layer warm-start
    #    k-means (4 -> 2 -> 1 iterations) with permuted view_ids=[3, 0, 4].
    ppv = 73
    k_sp, v_sp, k_c, k_s, v_c, v_s = _make_bank(5, ppv, 1)
    view_ids = [3, 0, 4]
    num_q = len(view_ids) * ppv
    warm_centroids: torch.Tensor | None = None
    for layer_idx, iters in enumerate((4, 2, 1)):
        q_hm = (
            torch.randn(num_heads, num_q, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
        )
        out, warm_centroids = attend_vct_asap3r(
            q_hm,
            k_special_hm=k_sp,
            v_special_hm=v_sp,
            k_cand_hm=k_c,
            k_cand_s=k_s,
            v_cand_hm=v_c,
            v_cand_s=v_s,
            patches_per_view=ppv,
            view_ids=view_ids,
            budget_fraction=1.0,
            min_sampled_keys=5 * ppv,
            softmax_scale=scale,
            generator=gen,
            init_centroids=warm_centroids,
            kmeans_iters=iters,
        )
        assert warm_centroids is not None and warm_centroids.dtype == torch.float32
        assert torch.isfinite(warm_centroids).all()
        ref = streamed_dense_vct_attention(
            q_hm.permute(1, 0, 2).contiguous(),
            k_special_hm=k_sp,
            v_special_hm=v_sp,
            k_cand_hm=k_c,
            v_cand_hm=v_c,
            k_cand_s=k_s,
            v_cand_s=v_s,
            softmax_scale=scale,
        )
        max_err = float((out.float() - ref.float()).abs().max().item())
        assert max_err <= 3e-3, f"Layer {layer_idx} (iters={iters}) max_err={max_err:.6f}"

    # Also exercise warm-started subsampled budget (budget_fraction=0.25) across 4 -> 2 -> 1 iters.
    sub_centroids: torch.Tensor | None = None
    for iters in (4, 2, 1):
        q_hm = (
            torch.randn(num_heads, num_q, head_dim, device="cuda", dtype=dtype, generator=gen) * 0.5
        )
        out_sub, sub_centroids = attend_vct_asap3r(
            q_hm,
            k_special_hm=k_sp,
            v_special_hm=v_sp,
            k_cand_hm=k_c,
            k_cand_s=k_s,
            v_cand_hm=v_c,
            v_cand_s=v_s,
            patches_per_view=ppv,
            view_ids=view_ids,
            budget_fraction=0.25,
            min_sampled_keys=32,
            softmax_scale=scale,
            generator=gen,
            init_centroids=sub_centroids,
            kmeans_iters=iters,
        )
        assert sub_centroids is not None and torch.isfinite(sub_centroids).all()
        assert torch.isfinite(out_sub).all()


# ---------------------------------------------------------------------------
# SharedVCTMemoryBank & End-to-End Accelerated Backends (CPU + CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_kv_int8", [False, True])
def test_shared_vct_memory_bank_streamed_dense_lse_merge_cpu(
    use_kv_int8: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = make_tiny_config(embed_dim=128, num_heads=2)
    _model, geometry = make_tiny_model_and_geometry(seed=501, config=cfg)
    gen = torch.Generator().manual_seed(501)
    num_views, ppv, tpv = 5, 16, 17
    feats = torch.randn(1, num_views * tpv, cfg.embed_dim, generator=gen)

    bank = SharedVCTMemoryBank(
        geometry.vct_kv_exporter,
        AcceleratedConfig.from_preset("accelerated"),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        use_kv_int8=use_kv_int8,
    )
    bank.populate_from_aat_features(
        feats, num_views=num_views, tokens_per_view=tpv, patches_per_view=ppv, chunk_views=2
    )
    assert bank.num_tokens == num_views * tpv
    assert bank.storage_bytes() > 0

    monkeypatch.setattr(accelerated_module, "_DENSE_VCT_SLICE_TOKENS", 19)
    q = torch.randn(23, cfg.num_heads, cfg.head_dim, generator=gen)
    scale = cfg.head_dim**-0.5
    streamed = bank._attend_dense_all(q, scale)

    assert bank.k_special is not None and bank.v_special is not None
    assert bank.k_cand is not None and bank.v_cand is not None
    if use_kv_int8:
        assert bank.k_cand_s is not None and bank.v_cand_s is not None
        k_cand_full = dequantize_kv_per_token_int8(bank.k_cand, bank.k_cand_s, torch.float32)
        v_cand_full = dequantize_kv_per_token_int8(bank.v_cand, bank.v_cand_s, torch.float32)
    else:
        k_cand_full, v_cand_full = bank.k_cand, bank.v_cand
    k_all = torch.cat([bank.k_special, k_cand_full], dim=1).permute(1, 0, 2).unsqueeze(0)
    v_all = torch.cat([bank.v_special, v_cand_full], dim=1).permute(1, 0, 2).unsqueeze(0)
    single_shot = dense_attention(q.unsqueeze(0), k_all, v_all, scale=scale)[0]
    torch.testing.assert_close(streamed, single_shot, atol=1e-5, rtol=1e-5)

    # Incremental populate + append matches one-shot populate bitwise!
    bank_inc = SharedVCTMemoryBank(
        geometry.vct_kv_exporter,
        AcceleratedConfig.from_preset("accelerated"),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        use_kv_int8=use_kv_int8,
    )
    bank_inc.populate_from_aat_features(
        feats[:, : 2 * tpv], num_views=2, tokens_per_view=tpv, patches_per_view=ppv, chunk_views=2
    )
    bank_inc.append_aat_features(feats[:, 2 * tpv :], num_new_views=3, chunk_views=2)
    assert bank_inc.k_cand is not None and bank_inc.k_special is not None
    assert torch.equal(bank_inc.k_cand, bank.k_cand)
    assert torch.equal(bank_inc.k_special, bank.k_special)

    bank_inc.clear()
    assert bank_inc.num_tokens == 0 and bank_inc.storage_bytes() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("use_kv_int8", [False, True])
def test_shared_vct_memory_bank_streamed_dense_lse_merge_cuda(
    use_kv_int8: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(embed_dim=128, num_heads=2)
    _model, geometry = make_tiny_model_and_geometry(seed=502, config=cfg)
    geometry.to("cuda")
    gen = torch.Generator(device="cuda").manual_seed(502)
    num_views, ppv, tpv = 6, 16, 17
    feats = torch.randn(1, num_views * tpv, cfg.embed_dim, device="cuda", generator=gen)

    bank_bf16 = SharedVCTMemoryBank(
        geometry.vct_kv_exporter,
        AcceleratedConfig.from_preset("accelerated"),
        device=torch.device("cuda"),
        compute_dtype=torch.bfloat16,
        use_kv_int8=False,
    )
    bank_bf16.populate_from_aat_features(
        feats, num_views=num_views, tokens_per_view=tpv, patches_per_view=ppv, chunk_views=2
    )

    bank = SharedVCTMemoryBank(
        geometry.vct_kv_exporter,
        AcceleratedConfig.from_preset("accelerated"),
        device=torch.device("cuda"),
        compute_dtype=torch.bfloat16,
        use_kv_int8=use_kv_int8,
    )
    bank.populate_from_aat_features(
        feats, num_views=num_views, tokens_per_view=tpv, patches_per_view=ppv, chunk_views=2
    )
    if use_kv_int8:
        assert bank.storage_bytes() < bank_bf16.storage_bytes()

    monkeypatch.setattr(accelerated_module, "_DENSE_VCT_SLICE_TOKENS", 23)
    q = torch.randn(
        31, cfg.num_heads, cfg.head_dim, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    scale = cfg.head_dim**-0.5
    streamed = bank._attend_dense_all(q, scale)

    assert bank.k_special is not None and bank.v_special is not None
    assert bank.k_cand is not None and bank.v_cand is not None
    if use_kv_int8:
        assert bank.k_cand_s is not None and bank.v_cand_s is not None
        k_cand_full = dequantize_kv_per_token_int8(bank.k_cand, bank.k_cand_s, torch.bfloat16)
        v_cand_full = dequantize_kv_per_token_int8(bank.v_cand, bank.v_cand_s, torch.bfloat16)
    else:
        k_cand_full, v_cand_full = bank.k_cand, bank.v_cand
    k_all = torch.cat([bank.k_special, k_cand_full], dim=1).permute(1, 0, 2).unsqueeze(0)
    v_all = torch.cat([bank.v_special, v_cand_full], dim=1).permute(1, 0, 2).unsqueeze(0)
    single_shot = dense_attention(q.unsqueeze(0), k_all, v_all, scale=scale)[0]
    torch.testing.assert_close(streamed.float(), single_shot.float(), atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize("backend", ["accelerated", "accelerated_w8a16_kv8"])
def test_accelerated_backends_pure_bidirectional_kv_spy_and_lazy_extend_cpu(
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, geometry = make_tiny_model_and_geometry(seed=503)
    gen = torch.Generator().manual_seed(503)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    calls = {"exporter_specs": 0, "export_eager": 0}
    orig_specs = PackedKVExporter.exporter_specs
    orig_w8_specs = W8A16PackedKVExporter.exporter_specs
    orig_eager = PackedKVExporter.export_eager
    orig_w8_eager = W8A16PackedKVExporter.export_eager

    def spy_specs(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["exporter_specs"] += 1
        return orig_specs(self, *args, **kwargs)

    def spy_w8_specs(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["exporter_specs"] += 1
        return orig_w8_specs(self, *args, **kwargs)

    def spy_eager(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["export_eager"] += 1
        return orig_eager(self, *args, **kwargs)

    def spy_w8_eager(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["export_eager"] += 1
        return orig_w8_eager(self, *args, **kwargs)

    monkeypatch.setattr(PackedKVExporter, "exporter_specs", spy_specs)
    monkeypatch.setattr(W8A16PackedKVExporter, "exporter_specs", spy_w8_specs)
    monkeypatch.setattr(PackedKVExporter, "export_eager", spy_eager)
    monkeypatch.setattr(W8A16PackedKVExporter, "export_eager", spy_w8_eager)

    with model.build_memory(images[:2], backend=backend) as mem:  # type: ignore[arg-type]
        assert mem.backend == backend
        assert isinstance(mem._backend, AcceleratedMemoryBackend)
        assert mem.has_causal_cache is False
        assert calls == {"exporter_specs": 0, "export_eager": 0}

        scale_before = geometry.scale(mem).clone()
        assert geometry.decode_scale(mem).scale is geometry.scale(mem)  # read-through cache hit
        poses_before = geometry.decode_poses(mem)
        assert poses_before.camera_to_world.shape == (2, 4, 4)
        anchor_before = geometry.view0_anchor_c2w(mem).clone()
        geom_before = geometry.decode(mem)
        _assert_geometry_finite(geom_before, views=2, hw=(32, 32))

        # Still zero AAT KV exporter calls after all geometry decode calls!
        assert mem.has_causal_cache is False
        assert calls == {"exporter_specs": 0, "export_eager": 0}

        # Lazy extend() promotes the 8-site AAT cache and invalidates scale + pose epoch caches!
        mem.extend(images[2:4])
        assert mem.has_causal_cache is True
        assert calls == {"exporter_specs": 1, "export_eager": 0}
        assert mem.get_cached(geometry._scale_cache_key) is None
        assert mem.get_cached(geometry._poses_cache_key) is None

        scale_after = geometry.scale(mem).clone()
        assert not torch.equal(scale_after, scale_before)
        poses_after = geometry.decode_poses(mem)
        assert poses_after.camera_to_world.shape == (4, 4, 4)
        assert not torch.equal(geometry.view0_anchor_c2w(mem), anchor_before)

        # Second extend() reuses the existing AAT cache cleanly.
        mem.extend(images[4:6])
        assert calls == {"exporter_specs": 1, "export_eager": 0}
        assert mem.get_cached(geometry._scale_cache_key) is None
        assert mem.get_cached(geometry._poses_cache_key) is None
        _assert_geometry_finite(geometry.decode(mem), views=6, hw=(32, 32))


@pytest.mark.cuda
def test_accelerated_w8a16_kv8_explicit_quantize_off_and_cpu_to_cuda_promotion() -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(embed_dim=128, num_heads=2)
    gen = torch.Generator().manual_seed(504)
    images = torch.rand(4, 3, 32, 32, generator=gen)

    # 1. Explicit quantize="off" on accelerated_w8a16_kv8 must NOT quantize model weights.
    model_off, geom_off = make_tiny_model_and_geometry(seed=504, config=cfg)
    model_off.cuda()
    geom_off.to("cuda")
    with model_off.build_memory(
        images[:2], backend="accelerated_w8a16_kv8", quantize="off"
    ) as mem_off:
        assert has_w8a16_weights(model_off) is False
        stats_off = mem_off.backend_stats()
        assert stats_off["uses_w8a16"] is False
        assert isinstance(mem_off._backend, AcceleratedMemoryBackend)
        assert mem_off._backend.embedding_bank is None
        assert mem_off._backend._pending_raw_embeddings is not None
        assert mem_off._backend._pending_raw_embeddings.device.type == "cpu"

        mem_off.extend(images[2:4])
        assert mem_off.has_causal_cache is True
        assert mem_off._backend._pending_raw_embeddings is None
        assert mem_off._backend.embedding_bank is not None
        assert mem_off._backend.embedding_bank.device.type == "cuda"
        _assert_geometry_finite(geom_off.decode(mem_off), views=4, hw=(32, 32))
        assert geom_off.vct_stats(mem_off)["use_kv_int8"] is False

    # 2. Default quantize="auto" on accelerated_w8a16_kv8 quantizes W8A16 + KV-INT8,
    #    retains raw pending embeddings on CPU (no eager EmbeddingBank), and lazily builds
    #    and promotes EmbeddingBank on CUDA upon extend().
    model_auto, geom_auto = make_tiny_model_and_geometry(seed=504, config=cfg)
    model_auto.cuda()
    geom_auto.to("cuda")
    with model_auto.build_memory(images[:2], backend="accelerated_w8a16_kv8") as mem_auto:
        assert has_w8a16_weights(model_auto) is True
        stats_auto = mem_auto.backend_stats()
        assert stats_auto["uses_w8a16"] is True
        assert isinstance(mem_auto._backend, AcceleratedMemoryBackend)
        assert mem_auto._backend.embedding_bank is None
        assert mem_auto._backend._pending_raw_embeddings is not None
        assert mem_auto._backend._pending_raw_embeddings.device.type == "cpu"

        s0 = geom_auto.scale(mem_auto).clone()
        _ = geom_auto.decode_poses(mem_auto)
        assert geom_auto.vct_stats(mem_auto)["use_kv_int8"] is True
        assert mem_auto.get_cached(geom_auto._poses_cache_key) is not None

        mem_auto.extend(images[2:4])
        assert mem_auto.has_causal_cache is True
        assert mem_auto._backend._pending_raw_embeddings is None
        assert mem_auto._backend.embedding_bank is not None
        assert mem_auto._backend.embedding_bank.device.type == "cuda"
        assert mem_auto.get_cached(geom_auto._scale_cache_key) is None
        assert mem_auto.get_cached(geom_auto._poses_cache_key) is None
        assert not torch.equal(geom_auto.scale(mem_auto), s0)
        _assert_geometry_finite(geom_auto.decode(mem_auto), views=4, hw=(32, 32))


@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_accelerated_matches_exact_optimized_and_exact_eager_cpu(routing: str) -> None:
    cfg = make_tiny_config(
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    gen = torch.Generator().manual_seed(505)
    images = torch.rand(8, 3, 32, 32, generator=gen)

    ref_model, ref_geom = make_tiny_model_and_geometry(seed=505, config=cfg)
    acc_model, acc_geom = copy.deepcopy(ref_model), copy.deepcopy(ref_geom)

    eager_bi = ref_model.reconstruct(
        images,
        geometry=ref_geom,
        config=InferenceConfig(backend="exact_eager", routing=routing),  # type: ignore[arg-type]
    )
    opt_bi = ref_model.reconstruct(
        images,
        geometry=ref_geom,
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            embedding_dtype=torch.float32,
        ),
    )
    acc_bi = acc_model.reconstruct(
        images,
        geometry=acc_geom,
        config=InferenceConfig(
            backend="accelerated",
            routing=routing,  # type: ignore[arg-type]
            quantize="off",
            embedding_dtype=torch.float32,
            accelerated=AcceleratedConfig.from_preset(
                "accelerated", vct_dense_token_threshold=100_000
            ),
        ),
    )
    _assert_geometry_close(acc_bi, eager_bi, atol_pose=1e-4, atol_pts=2e-4, atol_scale=1e-4)
    _assert_geometry_close(acc_bi, opt_bi, atol_pose=1e-4, atol_pts=2e-4, atol_scale=1e-4)

    with ref_model.build_memory(
        images[:3],
        config=InferenceConfig(backend="exact_eager", routing=routing),  # type: ignore[arg-type]
    ) as eager_mem:
        eager_mem.extend(images[3:6]).extend(images[6:8])
        eager_ext = ref_geom.decode(eager_mem)

    with acc_model.build_memory(
        images[:3],
        config=InferenceConfig(
            backend="accelerated",
            routing=routing,  # type: ignore[arg-type]
            quantize="off",
            embedding_dtype=torch.float32,
            accelerated=AcceleratedConfig.from_preset(
                "accelerated", vct_dense_token_threshold=100_000
            ),
        ),
    ) as acc_mem:
        acc_mem.extend(images[3:6]).extend(images[6:8])
        acc_ext = acc_geom.decode(acc_mem)
        assert acc_geom.vct_stats(acc_mem)["vct_reads"]["asap3r"] == 0

    _assert_geometry_close(acc_ext, eager_ext, atol_pose=1e-4, atol_pts=2e-4, atol_scale=1e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_accelerated_matches_exact_optimized_and_exact_eager_cuda(routing: str) -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    gen = torch.Generator().manual_seed(506)
    images = torch.rand(10, 3, 32, 32, generator=gen)

    ref_model, ref_geom = make_tiny_model_and_geometry(seed=506, config=cfg)
    ref_model.cuda()
    ref_geom.to("cuda")
    acc_model, acc_geom = copy.deepcopy(ref_model), copy.deepcopy(ref_geom)

    eager_bi = ref_model.reconstruct(
        images,
        geometry=ref_geom,
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    )
    opt_bi = ref_model.reconstruct(
        images,
        geometry=ref_geom,
        config=InferenceConfig(
            backend="exact_optimized",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
            embedding_dtype=torch.bfloat16,
        ),
    )
    dev_cfg = InferenceConfig(
        backend="accelerated",
        routing=routing,  # type: ignore[arg-type]
        compute_dtype=torch.bfloat16,
        embedding_dtype=torch.bfloat16,
        quantize="off",
        accelerated=AcceleratedConfig.from_preset(
            "accelerated",
            vct_dense_token_threshold=100_000,
            host_residual_above_tokens=None,
            projection_chunk_views=2,
            query_chunk_tokens=13,
        ),
    )
    host_cfg = InferenceConfig(
        backend="accelerated",
        routing=routing,  # type: ignore[arg-type]
        compute_dtype=torch.bfloat16,
        embedding_dtype=torch.bfloat16,
        quantize="off",
        accelerated=AcceleratedConfig.from_preset(
            "accelerated",
            vct_dense_token_threshold=100_000,
            host_residual_above_tokens=0,
            projection_chunk_views=2,
            query_chunk_tokens=13,
        ),
    )

    with acc_model.build_memory(images, config=dev_cfg) as mem_dev:
        assert mem_dev.backend_stats()["used_host_residual"] is False
        acc_dev = acc_geom.decode(mem_dev)
        assert acc_geom.vct_stats(mem_dev)["vct_reads"]["asap3r"] == 0

    with acc_model.build_memory(images, config=host_cfg) as mem_host:
        assert mem_host.backend_stats()["used_host_residual"] is True
        assert isinstance(mem_host._backend, AcceleratedMemoryBackend)
        assert mem_host._backend.embedding_bank is None
        assert mem_host._backend._pending_raw_embeddings is not None
        assert mem_host._backend._pending_raw_embeddings.device.type == "cpu"
        acc_host = acc_geom.decode(mem_host)

    assert torch.equal(acc_host.camera_to_world, acc_dev.camera_to_world)
    assert torch.equal(acc_host.local_points, acc_dev.local_points)
    assert torch.equal(acc_host.points, acc_dev.points)
    assert acc_host.scale is not None and acc_dev.scale is not None
    assert torch.equal(acc_host.scale, acc_dev.scale)

    _assert_geometry_close(acc_dev, eager_bi, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)
    _assert_geometry_close(acc_dev, opt_bi, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)

    with ref_model.build_memory(
        images[:4],
        config=InferenceConfig(
            backend="exact_eager",
            routing=routing,  # type: ignore[arg-type]
            compute_dtype=torch.bfloat16,
        ),
    ) as eager_mem:
        eager_mem.extend(images[4:7]).extend(images[7:10])
        eager_ext = ref_geom.decode(eager_mem)

    with acc_model.build_memory(images[:4], config=host_cfg) as acc_mem:
        assert isinstance(acc_mem._backend, AcceleratedMemoryBackend)
        assert acc_mem._backend.embedding_bank is None
        assert acc_mem._backend._pending_raw_embeddings is not None
        assert acc_mem._backend._pending_raw_embeddings.device.type == "cpu"
        acc_mem.extend(images[4:7]).extend(images[7:10])
        assert acc_mem._backend._pending_raw_embeddings is None
        assert acc_mem._backend.embedding_bank is not None
        assert acc_mem._backend.embedding_bank.device.type == "cuda"
        acc_ext = acc_geom.decode(acc_mem)
        assert acc_geom.vct_stats(acc_mem)["vct_reads"]["asap3r"] == 0

    _assert_geometry_close(acc_ext, eager_ext, atol_pose=5e-3, atol_pts=2e-2, atol_scale=5e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("quantize", ["off", "kv_int8", "w8a16_kv8"])
def test_accelerated_live_asap3r_activation_and_exact_scale_pose_cuda(
    quantize: str,
) -> None:
    skip_if_no_cuda()
    cfg = make_tiny_config(embed_dim=128, num_heads=2, vct_depth=2)
    model, geometry = make_tiny_model_and_geometry(seed=507, config=cfg)
    model.cuda()
    geometry.to("cuda")
    gen = torch.Generator().manual_seed(507)
    images = torch.rand(4, 3, 64, 64, generator=gen)

    accel_cfg = AcceleratedConfig.from_preset(
        "accelerated",
        vct_dense_token_threshold=0,
        vct_min_sampled_keys=16,
        vct_budget=0.5,
        pose_dense_token_threshold=2_000_000,
    )
    inf_cfg = InferenceConfig(
        backend="accelerated",
        routing="dense",
        compute_dtype=torch.bfloat16,
        quantize=quantize,  # type: ignore[arg-type]
        accelerated=accel_cfg,
    )

    with model.build_memory(images, config=inf_cfg) as mem:
        assert geometry.vct_stats(mem)["vct_reads"] == {"dense": 0, "asap3r": 0}

        # 1. decode_scale() stays strictly exact dense.
        scale_pred = geometry.decode_scale(mem)
        assert scale_pred.scale.dtype == torch.float32 and scale_pred.scale.item() > 0.0
        reads_after_scale = geometry.vct_stats(mem)["vct_reads"]
        assert reads_after_scale["dense"] == cfg.vct_depth
        assert reads_after_scale["asap3r"] == 0

        # 2. decode_poses() stays strictly exact dense (scale is cached -> only poses read).
        poses_pred = geometry.decode_poses(mem)
        assert poses_pred.camera_to_world.shape == (4, 4, 4)
        assert torch.isfinite(poses_pred.camera_to_world).all()
        reads_after_poses = geometry.vct_stats(mem)["vct_reads"]
        assert reads_after_poses["dense"] == 2 * cfg.vct_depth
        assert reads_after_poses["asap3r"] == 0

        # 3. decode() activates ASAP3R for pointmaps while reusing cached poses!
        geom = geometry.decode(mem)
        _assert_geometry_finite(geom, views=4, hw=(64, 64))
        reads_after_geom = geometry.vct_stats(mem)["vct_reads"]
        assert reads_after_geom["asap3r"] == cfg.vct_depth
        assert reads_after_geom["dense"] == 2 * cfg.vct_depth

        # 4. Subsequent decode_poses() hits read-through pose cache (0 extra VCT reads);
        # clearing the pose cache confirms pose decoding still routes strictly through exact dense.
        _ = geometry.decode_poses(mem)
        assert geometry.vct_stats(mem)["vct_reads"] == reads_after_geom
        mem.clear_cached(geometry._poses_cache_key)
        _ = geometry.decode_poses(mem)
        reads_final = geometry.vct_stats(mem)["vct_reads"]
        assert reads_final["asap3r"] == cfg.vct_depth
        assert reads_final["dense"] == 3 * cfg.vct_depth


@pytest.mark.parametrize("backend", ["accelerated", "accelerated_w8a16_kv8"])
@pytest.mark.parametrize("quantize", ["off", "w8a16", "kv_int8", "w8a16_kv8"])
def test_accelerated_all_backends_and_quantize_modes_end_to_end_cpu(
    backend: str,
    quantize: str,
) -> None:
    cfg = make_tiny_config(
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=508, config=cfg)
    gen = torch.Generator().manual_seed(508)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    expected_w8 = quantize in ("w8a16", "w8a16_kv8")
    expected_kv8 = quantize in ("kv_int8", "w8a16_kv8")

    with model.build_memory(
        images[:3],
        backend=backend,  # type: ignore[arg-type]
        quantize=quantize,  # type: ignore[arg-type]
    ) as mem:
        assert mem.backend == backend
        assert has_w8a16_weights(model) is expected_w8
        stats = mem.backend_stats()
        assert stats["uses_w8a16"] is expected_w8
        assert stats["has_causal_cache"] is False
        _assert_geometry_finite(geometry.decode(mem), views=3, hw=(32, 32))
        assert geometry.vct_stats(mem)["use_kv_int8"] is expected_kv8

        mem.extend(images[3:6])
        assert mem.has_causal_cache is True
        _assert_geometry_finite(geometry.decode(mem), views=6, hw=(32, 32))


@pytest.mark.cuda
@pytest.mark.parametrize("backend", ["accelerated", "accelerated_w8a16_kv8"])
@pytest.mark.parametrize("quantize", ["off", "w8a16", "kv_int8", "w8a16_kv8"])
def test_accelerated_all_backends_and_quantize_modes_end_to_end_cuda(
    backend: str,
    quantize: str,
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
    model, geometry = make_tiny_model_and_geometry(seed=509, config=cfg)
    model.cuda()
    geometry.to("cuda")
    gen = torch.Generator().manual_seed(509)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    expected_w8 = quantize in ("w8a16", "w8a16_kv8")
    expected_kv8 = quantize in ("kv_int8", "w8a16_kv8")

    with model.build_memory(
        images[:3],
        backend=backend,  # type: ignore[arg-type]
        quantize=quantize,  # type: ignore[arg-type]
    ) as mem:
        assert mem.backend == backend
        assert has_w8a16_weights(model) is expected_w8
        stats = mem.backend_stats()
        assert stats["uses_w8a16"] is expected_w8
        assert stats["has_causal_cache"] is False
        _assert_geometry_finite(geometry.decode(mem), views=3, hw=(32, 32))
        assert geometry.vct_stats(mem)["use_kv_int8"] is expected_kv8

        mem.extend(images[3:6])
        assert mem.has_causal_cache is True
        _assert_geometry_finite(geometry.decode(mem), views=6, hw=(32, 32))


@pytest.mark.parametrize("use_kv_int8", [False, True])
def test_shared_vct_memory_bank_geometric_growth_and_active_slices_cpu(use_kv_int8: bool) -> None:
    cfg = make_tiny_config(embed_dim=64, num_heads=4, vct_depth=2)
    ref_model, ref_geom = make_tiny_model_and_geometry(seed=510, config=cfg)
    acc_model, acc_geom = copy.deepcopy(ref_model), copy.deepcopy(ref_geom)
    gen = torch.Generator().manual_seed(510)
    images = torch.rand(8, 3, 32, 32, generator=gen)

    ppv, tpv = 4, 5
    feats = torch.randn(1, 8 * tpv, cfg.embed_dim, generator=gen)
    bank = SharedVCTMemoryBank(
        ref_geom.vct_kv_exporter,
        AcceleratedConfig.from_preset("accelerated"),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        use_kv_int8=use_kv_int8,
    )
    bank.populate_from_aat_features(
        feats[:, : 2 * tpv], num_views=2, tokens_per_view=tpv, patches_per_view=ppv, chunk_views=2
    )
    assert bank.num_views == 2 and bank.capacity_views == 2
    assert bank.storage_bytes() == bank.active_storage_bytes()

    assert bank._k_cand_buf is not None
    prev_ptr = bank._k_cand_buf.data_ptr()
    reallocs = 0
    capacities = [bank.capacity_views]
    for view_idx in range(2, 8):
        bank.append_aat_features(
            feats[:, view_idx * tpv : (view_idx + 1) * tpv], num_new_views=1, chunk_views=1
        )
        assert bank._k_cand_buf is not None
        new_ptr = bank._k_cand_buf.data_ptr()
        if new_ptr != prev_ptr:
            reallocs += 1
            prev_ptr = new_ptr
        capacities.append(bank.capacity_views)
        assert bank.num_views == view_idx + 1
        assert bank.k_cand is not None and bank.k_cand.shape == (
            cfg.num_heads,
            (view_idx + 1) * ppv,
            cfg.head_dim,
        )
        assert bank.k_special is not None and bank.k_special.shape == (
            cfg.num_heads,
            view_idx + 1,
            cfg.head_dim,
        )
        assert bank.storage_bytes() >= bank.active_storage_bytes() > 0

        if bank.num_views < bank.capacity_views:
            assert bank._k_special_buf is not None and bank._v_special_buf is not None
            assert bank._v_cand_buf is not None
            bank._k_special_buf[:, bank.num_views :].fill_(float("nan"))
            bank._v_special_buf[:, bank.num_views :].fill_(float("nan"))
            if use_kv_int8:
                assert bank._k_cand_s_buf is not None and bank._v_cand_s_buf is not None
                bank._k_cand_s_buf[:, bank.num_views * ppv :].fill_(float("nan"))
                bank._v_cand_s_buf[:, bank.num_views * ppv :].fill_(float("nan"))
            else:
                bank._k_cand_buf[:, bank.num_views * ppv :].fill_(float("nan"))
                bank._v_cand_buf[:, bank.num_views * ppv :].fill_(float("nan"))
            q = torch.randn(7, cfg.num_heads, cfg.head_dim, generator=gen)
            out = bank._attend_dense_all(q, cfg.head_dim**-0.5)
            assert torch.isfinite(out).all()

    assert capacities == [2, 4, 4, 8, 8, 8, 8]
    assert reallocs == 2 and reallocs < 6

    ref_bank = SharedVCTMemoryBank(
        ref_geom.vct_kv_exporter,
        AcceleratedConfig.from_preset("accelerated"),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        use_kv_int8=use_kv_int8,
    )
    ref_bank.populate_from_aat_features(
        feats, num_views=8, tokens_per_view=tpv, patches_per_view=ppv, chunk_views=4
    )
    assert bank.k_cand is not None and ref_bank.k_cand is not None
    assert bank.k_special is not None and ref_bank.k_special is not None
    if use_kv_int8:
        torch.testing.assert_close(bank.k_cand.float(), ref_bank.k_cand.float(), atol=1.0, rtol=0.0)
        torch.testing.assert_close(bank.k_special, ref_bank.k_special, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(bank.k_cand, ref_bank.k_cand, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(bank.k_special, ref_bank.k_special, atol=1e-5, rtol=1e-5)

    # 2. End-to-end 6 consecutive 1-view extend() calls matching exact_eager in dense regime.
    if not use_kv_int8:
        with ref_model.build_memory(images[:2], backend="exact_eager", routing="dense") as eager_m:
            for v in range(2, 8):
                eager_m.extend(images[v : v + 1])
            eager_geom = ref_geom.decode(eager_m)

        acc_cfg = InferenceConfig(
            backend="accelerated",
            routing="dense",
            quantize="off",
            embedding_dtype=torch.float32,
            accelerated=AcceleratedConfig.from_preset(
                "accelerated", vct_dense_token_threshold=100_000
            ),
        )
        with acc_model.build_memory(images[:2], config=acc_cfg) as acc_m:
            assert isinstance(acc_m._backend, AcceleratedMemoryBackend)
            # Trigger initial VCT bank on 2 views, then incrementally append 1 view at a time!
            vct_bank = acc_geom.get_vct_bank(acc_m)
            assert isinstance(vct_bank, SharedVCTMemoryBank)
            assert vct_bank.capacity_views == 2 and vct_bank._k_cand_buf is not None
            prev_buf_ptr = vct_bank._k_cand_buf.data_ptr()
            ext_reallocs = 0
            for v in range(2, 8):
                acc_m.extend(images[v : v + 1])
                vct_bank = acc_geom.get_vct_bank(acc_m)
                assert isinstance(vct_bank, SharedVCTMemoryBank)
                assert vct_bank._k_cand_buf is not None
                cur_ptr = vct_bank._k_cand_buf.data_ptr()
                if cur_ptr != prev_buf_ptr:
                    ext_reallocs += 1
                    prev_buf_ptr = cur_ptr
            assert ext_reallocs == 2 and vct_bank.capacity_views == 8
            acc_out = acc_geom.decode(acc_m)
            _assert_geometry_finite(acc_out, views=8, hw=(32, 32))
            _assert_geometry_close(
                acc_out, eager_geom, atol_pose=1e-4, atol_pts=2e-4, atol_scale=1e-4
            )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("backend", "quantize", "atol_pose", "atol_pts", "atol_scale"),
    [
        ("accelerated", "off", 5e-3, 2e-2, 5e-3),
        ("accelerated", "kv_int8", 8e-3, 3e-2, 8e-3),
        ("accelerated_w8a16_kv8", "auto", 2e-2, 8e-2, 2e-2),
    ],
)
def test_accelerated_post_extend_live_asap3r_and_subset_cuda(
    backend: str,
    quantize: str,
    atol_pose: float,
    atol_pts: float,
    atol_scale: float,
) -> None:
    """Build 2 views, extend +2 +2 (6 total, capacity=8), run live ASAP3R matching exact_eager."""
    skip_if_no_cuda()
    cfg = make_tiny_config(embed_dim=128, num_heads=2, vct_depth=2)
    ref_model, ref_geom = make_tiny_model_and_geometry(seed=511, config=cfg)
    ref_model.cuda()
    ref_geom.to("cuda")
    acc_model, acc_geom = copy.deepcopy(ref_model), copy.deepcopy(ref_geom)
    gen = torch.Generator().manual_seed(511)
    images = torch.rand(6, 3, 64, 64, generator=gen)

    with ref_model.build_memory(
        images[:2],
        config=InferenceConfig(
            backend="exact_eager",
            routing="dense",
            compute_dtype=torch.bfloat16,
        ),
    ) as eager_m:
        eager_m.extend(images[2:4]).extend(images[4:6])
        eager_geom = ref_geom.decode(eager_m)
        eager_sub = ref_geom.decode(eager_m, view_indices=[1, 4, 5])

    accel_cfg = AcceleratedConfig.from_preset(
        backend,  # type: ignore[arg-type]
        vct_dense_token_threshold=0,
        vct_min_sampled_keys=16,
        vct_budget=1.0,
        pose_dense_token_threshold=2_000_000,
    )
    inf_cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        routing="dense",
        compute_dtype=torch.bfloat16,
        embedding_dtype=torch.bfloat16,
        quantize=quantize,  # type: ignore[arg-type]
        accelerated=accel_cfg,
    )

    with acc_model.build_memory(images[:2], config=inf_cfg) as acc_m:
        # Project initial 2 views, extend +2 (cap=4), project, extend +2 (cap=8) -> over-allocated!
        _ = acc_geom.get_vct_bank(acc_m)
        acc_m.extend(images[2:4])
        _ = acc_geom.get_vct_bank(acc_m)
        acc_m.extend(images[4:6])
        vct_bank = acc_geom.get_vct_bank(acc_m)
        assert isinstance(vct_bank, SharedVCTMemoryBank)
        assert vct_bank.num_views == 6 and vct_bank.capacity_views == 8

        assert vct_bank._k_special_buf is not None and vct_bank._v_special_buf is not None
        assert vct_bank._k_cand_buf is not None and vct_bank._v_cand_buf is not None
        ppv = vct_bank.patches_per_view
        vct_bank._k_special_buf[:, 6:].fill_(float("nan"))
        vct_bank._v_special_buf[:, 6:].fill_(float("nan"))
        if vct_bank.use_kv_int8:
            assert vct_bank._k_cand_s_buf is not None and vct_bank._v_cand_s_buf is not None
            vct_bank._k_cand_s_buf[:, 6 * ppv :].fill_(float("nan"))
            vct_bank._v_cand_s_buf[:, 6 * ppv :].fill_(float("nan"))
        else:
            vct_bank._k_cand_buf[:, 6 * ppv :].fill_(float("nan"))
            vct_bank._v_cand_buf[:, 6 * ppv :].fill_(float("nan"))

        geom = acc_geom.decode(acc_m)
        _assert_geometry_finite(geom, views=6, hw=(64, 64))
        reads = acc_geom.vct_stats(acc_m)["vct_reads"]
        assert reads["asap3r"] == cfg.vct_depth
        assert reads["dense"] == 2 * cfg.vct_depth
        _assert_geometry_close(
            geom, eager_geom, atol_pose=atol_pose, atol_pts=atol_pts, atol_scale=atol_scale
        )

        sub_geom = acc_geom.decode(acc_m, view_indices=[1, 4, 5])
        _assert_geometry_finite(sub_geom, views=3, hw=(64, 64))
        assert acc_geom.vct_stats(acc_m)["vct_reads"]["asap3r"] == 2 * cfg.vct_depth
        _assert_geometry_close(
            sub_geom, eager_sub, atol_pose=atol_pose, atol_pts=atol_pts, atol_scale=atol_scale
        )


@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_accelerated_intermediate_step_decode_parity_cpu(routing: str) -> None:
    """Decode after group 1, extend, decode after group 2, extend, decode after group 3."""
    cfg = make_tiny_config(
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    ref_model, ref_geom = make_tiny_model_and_geometry(seed=512, config=cfg)
    acc_model, acc_geom = copy.deepcopy(ref_model), copy.deepcopy(ref_geom)
    gen = torch.Generator().manual_seed(512)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    eager_cfg = InferenceConfig(backend="exact_eager", routing=routing)  # type: ignore[arg-type]
    acc_cfg = InferenceConfig(
        backend="accelerated",
        routing=routing,  # type: ignore[arg-type]
        quantize="off",
        embedding_dtype=torch.float32,
        accelerated=AcceleratedConfig.from_preset("accelerated", vct_dense_token_threshold=100_000),
    )

    with (
        ref_model.build_memory(images[:2], config=eager_cfg) as eager_m,
        acc_model.build_memory(images[:2], config=acc_cfg) as acc_m,
    ):
        _assert_geometry_close(
            acc_geom.decode(acc_m),
            ref_geom.decode(eager_m),
            atol_pose=1e-4,
            atol_pts=2e-4,
            atol_scale=1e-4,
        )
        eager_m.extend(images[2:4])
        acc_m.extend(images[2:4])
        _assert_geometry_close(
            acc_geom.decode(acc_m),
            ref_geom.decode(eager_m),
            atol_pose=1e-4,
            atol_pts=2e-4,
            atol_scale=1e-4,
        )
        eager_m.extend(images[4:6])
        acc_m.extend(images[4:6])
        _assert_geometry_close(
            acc_geom.decode(acc_m),
            ref_geom.decode(eager_m),
            atol_pose=1e-4,
            atol_pts=2e-4,
            atol_scale=1e-4,
        )


@pytest.mark.cuda
@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_accelerated_intermediate_step_decode_parity_cuda(routing: str) -> None:
    """CUDA A100 intermediate-step decode parity across build -> extend -> extend."""
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    ref_model, ref_geom = make_tiny_model_and_geometry(seed=513, config=cfg)
    ref_model.cuda()
    ref_geom.to("cuda")
    acc_model, acc_geom = copy.deepcopy(ref_model), copy.deepcopy(ref_geom)
    gen = torch.Generator().manual_seed(513)
    images = torch.rand(6, 3, 32, 32, generator=gen)

    eager_cfg = InferenceConfig(
        backend="exact_eager",
        routing=routing,  # type: ignore[arg-type]
        compute_dtype=torch.bfloat16,
    )
    acc_cfg = InferenceConfig(
        backend="accelerated",
        routing=routing,  # type: ignore[arg-type]
        compute_dtype=torch.bfloat16,
        embedding_dtype=torch.bfloat16,
        quantize="off",
        accelerated=AcceleratedConfig.from_preset("accelerated", vct_dense_token_threshold=100_000),
    )

    with (
        ref_model.build_memory(images[:2], config=eager_cfg) as eager_m,
        acc_model.build_memory(images[:2], config=acc_cfg) as acc_m,
    ):
        _assert_geometry_close(
            acc_geom.decode(acc_m),
            ref_geom.decode(eager_m),
            atol_pose=5e-3,
            atol_pts=2e-2,
            atol_scale=5e-3,
        )
        eager_m.extend(images[2:4])
        acc_m.extend(images[2:4])
        _assert_geometry_close(
            acc_geom.decode(acc_m),
            ref_geom.decode(eager_m),
            atol_pose=5e-3,
            atol_pts=2e-2,
            atol_scale=5e-3,
        )
        eager_m.extend(images[4:6])
        acc_m.extend(images[4:6])
        _assert_geometry_close(
            acc_geom.decode(acc_m),
            ref_geom.decode(eager_m),
            atol_pose=5e-3,
            atol_pts=2e-2,
            atol_scale=5e-3,
        )


@pytest.mark.cuda
def test_embedding_bank_cuda_to_cpu_append_is_bitwise_exact() -> None:
    """Regression: raw GPU->CPU append stays un-clobbered with exact lazy norm_stats."""
    skip_if_no_cuda()
    from memor.engine.exact_optimized import EmbeddingBank

    dim = 512
    num_tokens = 8192
    eps = 1e-5
    gen = torch.Generator(device="cuda").manual_seed(2026)

    for _ in range(5):
        raw = torch.randn(num_tokens, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
        features = (raw * 1.37 + 0.25).contiguous()

        bank = EmbeddingBank(
            embedding_dim=dim,
            norm_eps=eps,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            initial_capacity=num_tokens,
        )
        bank.append(features)
        # 1. Raw append transfers synchronously with zero D2H race and zero eager stats work.
        assert bank._stats_tokens == 0
        raw_cpu = features.cpu()
        assert torch.equal(bank.storage[: bank.num_tokens], raw_cpu)

        # 2. Lazy standardized_view() computes FP32 norm_stats WITHOUT clobbering raw storage!
        expected_cpu = torch.nn.functional.layer_norm(raw_cpu.float(), (dim,), eps=eps).to(
            torch.bfloat16
        )
        view_cpu = bank.standardized_view()
        assert bank._stats_tokens == num_tokens
        assert torch.equal(bank.storage[: bank.num_tokens], raw_cpu)  # raw tokens untouched!
        torch.testing.assert_close(view_cpu.float(), expected_cpu.float(), atol=2e-2, rtol=2e-2)

        # 3. Subsequent append + promotion to CUDA lazily computes stats ONLY for new tail.
        tail = (
            torch.randn(1024, dim, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9 - 0.5
        ).contiguous()
        bank.append(tail)
        assert bank._stats_tokens == num_tokens
        assert bank.num_tokens == num_tokens + 1024
        bank.to(torch.device("cuda"))
        assert bank._stats_tokens == num_tokens
        expected_tail_cuda = torch.nn.functional.layer_norm(tail.float(), (dim,), eps=eps).to(
            torch.bfloat16
        )
        view_cuda = bank.standardized_view()
        assert bank._stats_tokens == num_tokens + 1024
        torch.cuda.synchronize()
        assert torch.equal(bank.storage[:num_tokens].cpu(), raw_cpu)  # still raw!
        assert torch.equal(bank.storage[num_tokens : num_tokens + 1024], tail)
        torch.testing.assert_close(
            view_cuda[:num_tokens].cpu().float(), expected_cpu.float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            view_cuda[num_tokens:].float(), expected_tail_cuda.float(), atol=2e-2, rtol=2e-2
        )


# ---------------------------------------------------------------------------
# Dynamic GPU-aware AAT cache sizing and live AAT cache resize/free
# ---------------------------------------------------------------------------


def test_aat_cache_auto_sizing_and_cli_parsing_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    from memor.cli._arguments import build_inference_config, optional_nonnegative_float
    from memor.engine.exact_optimized import _resolve_aat_cache_budget

    # 1. InferenceConfig defaults and CLI helpers.
    default_cfg = InferenceConfig()
    assert default_cfg.aat_cache_bytes is None
    assert default_cfg.aat_cache_free_fraction == pytest.approx(0.30)
    assert default_cfg.vct_cache_bytes is None
    assert default_cfg.projection_chunk_views == 16
    assert default_cfg.query_chunk_tokens == 8192
    assert default_cfg.decode_chunk_views == 32

    cli_default = build_inference_config()
    assert cli_default.aat_cache_bytes is None
    assert cli_default.aat_cache_free_fraction == pytest.approx(0.30)
    assert cli_default.vct_cache_bytes is None
    assert cli_default.projection_chunk_views == 16
    assert cli_default.query_chunk_tokens == 8192
    assert cli_default.decode_chunk_views == 32
    assert build_inference_config(aat_cache_bytes=0).aat_cache_bytes == 0
    assert build_inference_config(aat_cache_bytes=1234).aat_cache_bytes == 1234
    assert build_inference_config(vct_cache_bytes=0).vct_cache_bytes == 0
    assert build_inference_config(vct_cache_bytes=1234).vct_cache_bytes == 1234
    assert build_inference_config(aat_cache_free_fraction=0.25).aat_cache_free_fraction == (
        pytest.approx(0.25)
    )

    assert optional_nonnegative_float("auto") is None
    assert optional_nonnegative_float("NONE") is None
    assert optional_nonnegative_float("0") == 0.0
    assert optional_nonnegative_float("8.5") == pytest.approx(8.5)
    with pytest.raises(argparse.ArgumentTypeError):
        optional_nonnegative_float("-1.0")

    # 2. CPU auto default is 4 GiB; explicit integer overrides it (including 0).
    cpu = torch.device("cpu")
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=None, reserve_bytes=None, free_fraction=0.50, device=cpu
        )
        == 4 << 30
    )
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=None, reserve_bytes=1 << 30, free_fraction=0.50, device=cpu
        )
        == 4 << 30
    )
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=0, reserve_bytes=None, free_fraction=0.50, device=cpu
        )
        == 0
    )
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=64 << 20, reserve_bytes=None, free_fraction=0.50, device=cpu
        )
        == 64 << 20
    )

    # 3. Simulated CUDA mem_get_info across 80 GiB A100, 24 GiB 4090, and tight-VRAM GPUs.
    cuda = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    # 80 GiB A100 with 55 GiB free: floor = min(6 GiB, 16 GiB) = 6 GiB -> (55 - 6) * 0.50 = 24.5 GiB
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (55 << 30, 80 << 30))
    a100_budget = _resolve_aat_cache_budget(
        configured_bytes=None, reserve_bytes=None, free_fraction=0.50, device=cuda
    )
    assert a100_budget == int((55 - 6) * (1 << 30) * 0.50)

    # Custom fraction scales proportionally.
    a100_quarter = _resolve_aat_cache_budget(
        configured_bytes=None, reserve_bytes=None, free_fraction=0.25, device=cuda
    )
    assert a100_quarter == int((55 - 6) * (1 << 30) * 0.25)

    # 24 GiB RTX 4090 with 14 GiB free: floor = min(6 GiB, 4.8 GiB) = 4.8 GiB -> ~4.6 GiB
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (14 << 30, 24 << 30))
    floor_4090 = int(0.20 * (24 << 30))
    rtx4090_budget = _resolve_aat_cache_budget(
        configured_bytes=None, reserve_bytes=None, free_fraction=0.50, device=cuda
    )
    assert rtx4090_budget == int(((14 << 30) - floor_4090) * 0.50)
    assert 0 < rtx4090_budget < (6 << 30)

    # Tight VRAM below floor clamps cleanly to 0 (pure on-the-fly reprojection).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (3 << 30, 24 << 30))
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=None, reserve_bytes=None, free_fraction=0.50, device=cuda
        )
        == 0
    )

    # cache_reserve_bytes on CUDA takes precedence over free_fraction when aat_cache_bytes=None.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (55 << 30, 80 << 30))
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=None, reserve_bytes=10 << 30, free_fraction=0.50, device=cuda
        )
        == 45 << 30
    )
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=None, reserve_bytes=60 << 30, free_fraction=0.50, device=cuda
        )
        == 0
    )

    # Explicit aat_cache_bytes overrides auto sizing and cache_reserve_bytes on CUDA.
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=128 << 20, reserve_bytes=60 << 30, free_fraction=0.50, device=cuda
        )
        == 128 << 20
    )
    assert (
        _resolve_aat_cache_budget(
            configured_bytes=0, reserve_bytes=None, free_fraction=1.0, device=cuda
        )
        == 0
    )


@pytest.mark.cuda
def test_aat_cache_auto_sizing_cuda() -> None:
    skip_if_no_cuda()
    from memor.engine.exact_optimized import _resolve_aat_cache_budget

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    floor_bytes = min(6 << 30, int(0.20 * total_bytes))

    budget_half = _resolve_aat_cache_budget(
        configured_bytes=None, reserve_bytes=None, free_fraction=0.50, device=device
    )
    budget_quarter = _resolve_aat_cache_budget(
        configured_bytes=None, reserve_bytes=None, free_fraction=0.25, device=device
    )
    if free_bytes > floor_bytes:
        assert 0 < budget_quarter < budget_half <= free_bytes
    else:
        assert budget_half == 0 and budget_quarter == 0

    cfg = make_tiny_config(embed_dim=128, num_heads=2, sparse_block_size=16, sparse_topk=2)
    model = make_tiny_model(seed=520, config=cfg).cuda()
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(520))

    for backend in ("exact_optimized", "accelerated"):
        # Default aat_cache_bytes=None auto-sizes positively on CUDA.
        with model.build_memory(
            images[:2],
            config=InferenceConfig(
                backend=backend,  # type: ignore[arg-type]
                routing="dense",
                compute_dtype=torch.bfloat16,
            ),
        ) as mem:
            assert mem.backend_stats()["aat_cache_capacity"] == 0
            assert mem.backend_stats()["aat_cache_bytes"] == 0
            mem.extend(images[2:4])
            aat_cache = mem._backend.aat_cache  # type: ignore[attr-defined]
            assert aat_cache is not None
            assert aat_cache.budget_bytes > 0
            assert aat_cache.budget_bytes <= total_bytes
            stats = mem.backend_stats()
            assert stats["aat_cache_capacity"] == aat_cache.capacity > 0
            assert stats["aat_cache_bytes"] == aat_cache.capacity * aat_cache.item_bytes

        # Explicit aat_cache_bytes=0 overrides auto-sizing to zero resident pages.
        with model.build_memory(
            images[:2],
            config=InferenceConfig(
                backend=backend,  # type: ignore[arg-type]
                routing="dense",
                compute_dtype=torch.bfloat16,
                aat_cache_bytes=0,
            ),
        ) as zero_mem:
            zero_mem.extend(images[2:4])
            stats = zero_mem.backend_stats()
            assert stats["aat_cache_capacity"] == 0
            assert stats["aat_cache_bytes"] == 0


@pytest.mark.cuda
@pytest.mark.parametrize("backend", ["exact_optimized", "accelerated"])
@pytest.mark.parametrize("routing", ["dense", "sparse"])
def test_live_aat_cache_resize_and_free_parity_cuda(backend: str, routing: str) -> None:
    """Exercise build -> extend -> free -> decode -> small -> large -> shrink -> extend parity."""
    skip_if_no_cuda()
    cfg = make_tiny_config(
        embed_dim=128,
        num_heads=2,
        sparse_block_size=16,
        sparse_topk=2,
        sparse_dense_below_views=1,
        sparse_dense_below_prefix_views=1,
    )
    model, geometry = make_tiny_model_and_geometry(seed=521, config=cfg)
    model.cuda()
    geometry.to("cuda")
    images = torch.rand(11, 3, 32, 32, generator=torch.Generator().manual_seed(521))
    page_bytes = 2 * cfg.sparse_block_size * cfg.head_dim * 2  # bf16 pages

    inf_cfg = InferenceConfig(
        backend=backend,  # type: ignore[arg-type]
        routing=routing,  # type: ignore[arg-type]
        compute_dtype=torch.bfloat16,
        embedding_dtype=torch.bfloat16,
        quantize="off",
        accelerated=(
            AcceleratedConfig.from_preset("accelerated", vct_dense_token_threshold=100_000)
            if backend == "accelerated"
            else None
        ),
    )

    # 1. Unresized streaming reference.
    with model.build_memory(images[:3], config=inf_cfg) as ref_mem:
        ref_mem.extend(images[3:5])
        ref_mid = geometry.decode(ref_mem)
        ref_mem.extend(images[5:7]).extend(images[7:9]).extend(images[9:11])
        ref_final = geometry.decode(ref_mem)

    # 2. Live free -> small -> large -> shrink resize cycle during streaming (under inference_mode).
    with torch.inference_mode():
        with model.build_memory(images[:3], config=inf_cfg) as mem:
            mem.extend(images[3:5])
            assert mem.has_causal_cache is True
            assert mem.backend_stats()["aat_cache_capacity"] > 0
            assert mem.backend_stats()["aat_cache_bytes"] > 0

            # Free resident AAT KV pages completely; SceneMemory stays open and decodable!
            mem.free_aat_cache()
            assert mem.has_causal_cache is True
            assert mem.backend_stats()["aat_cache_capacity"] == 0
            assert mem.backend_stats()["aat_cache_bytes"] == 0
            mid_after_free = geometry.decode(mem)
            _assert_geometry_close(
                mid_after_free, ref_mid, atol_pose=1e-5, atol_pts=1e-5, atol_scale=1e-5
            )

            # Resize up to a tiny 2-page pool -> extend (triggers eviction & on-miss reprojection).
            cap_small = mem.resize_aat_cache(2 * page_bytes)
            assert cap_small == 2
            assert mem.backend_stats()["aat_cache_capacity"] == 2
            assert mem.backend_stats()["aat_cache_bytes"] == 2 * page_bytes
            mem.extend(images[5:7])
            assert mem.backend_stats()["aat_cache_capacity"] == 2

            # Expand to a larger 6-page pool -> extend (populates all 6 slots).
            cap_large = mem.resize_aat_cache(6 * page_bytes)
            assert cap_large == 6
            assert mem.backend_stats()["aat_cache_capacity"] == 6
            assert mem.backend_stats()["aat_cache_bytes"] == 6 * page_bytes
            mem.extend(images[7:9])

            # Shrink live pool below current resident count (6 -> 3) -> extend -> exact parity!
            aat_cache = mem._backend.aat_cache  # type: ignore[attr-defined]
            assert aat_cache is not None and aat_cache.resident_keys.numel() == 6
            cap_shrunk = mem.resize_aat_cache(3 * page_bytes)
            assert cap_shrunk == 3
            assert aat_cache.resident_keys.numel() == 3
            assert mem.backend_stats()["aat_cache_capacity"] == 3
            assert mem.backend_stats()["aat_cache_bytes"] == 3 * page_bytes
            mem.extend(images[9:11])

            got_final = geometry.decode(mem)
            _assert_geometry_close(
                got_final, ref_final, atol_pose=1e-4, atol_pts=5e-4, atol_scale=1e-4
            )


def test_shared_vct_bank_and_embedding_bank_bounded_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    """SharedVCTMemoryBank (+128v cap) and EmbeddingBank (+65,536t cap) preserve data cleanly."""
    from memor.engine.accelerated import SharedVCTMemoryBank, _grow_head_major_buffer
    from memor.engine.exact_optimized import EmbeddingBank
    from memor.models.decoders import VCTKVExporter

    # 1. SharedVCTMemoryBank bounded growth trajectory: 53 -> 106 -> 212 -> 340 -> 468 -> 596
    exporter = VCTKVExporter(make_tiny_config(embed_dim=16, num_heads=2)).eval()
    bank = SharedVCTMemoryBank(
        exporter,
        AcceleratedConfig(),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        use_kv_int8=False,
    )
    gen = torch.Generator().manual_seed(7)
    all_rows = torch.randn(509 * 3, 16, generator=gen)
    bank.populate_from_aat_features(
        all_rows[: 53 * 3], num_views=53, tokens_per_view=3, patches_per_view=2
    )
    assert bank.capacity_views == 53

    # Step through the exact 13-prime schedule totaling 509 views.
    primes = [37, 61, 19, 47, 29, 59, 23, 43, 31, 53, 17, 37]
    off = 53
    for step in primes:
        bank.append_aat_features(all_rows[off * 3 : (off + step) * 3], num_new_views=step)
        off += step
    assert off == 509 and bank.num_views == 509
    # Capped +128 growth ends at 596 instead of doubling 424 -> 848!
    assert bank.capacity_views == 596

    ref_bank = SharedVCTMemoryBank(
        exporter,
        AcceleratedConfig(),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        use_kv_int8=False,
    )
    ref_bank.populate_from_aat_features(
        all_rows, num_views=509, tokens_per_view=3, patches_per_view=2
    )
    assert bank.k_cand is not None and ref_bank.k_cand is not None
    assert bank.v_cand is not None and ref_bank.v_cand is not None
    assert bank.k_special is not None and ref_bank.k_special is not None
    assert bank.v_special is not None and ref_bank.v_special is not None
    torch.testing.assert_close(bank.k_cand, ref_bank.k_cand, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bank.v_cand, ref_bank.v_cand, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bank.k_special, ref_bank.k_special, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bank.v_special, ref_bank.v_special, atol=1e-6, rtol=1e-6)

    # 2. Verify _grow_head_major_buffer drops old buffer before allocating new one.
    dropped = []
    old = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    grown = _grow_head_major_buffer(
        old,
        shape=(2, 7, 3),
        old_cols=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        release_old=lambda: dropped.append(True),
    )
    assert dropped == [True]
    torch.testing.assert_close(grown[:, :4], old)

    # 3. EmbeddingBank bounded growth: 70,000 -> 70,000 + 65,536 = 135,536 (not 140,000).
    eb = EmbeddingBank(
        initial_capacity=70_000, embedding_dim=4, device=torch.device("cpu"), dtype=torch.float32
    )
    initial = torch.randn(70_000, 4, generator=gen)
    tail = torch.randn(5, 4, generator=gen)
    eb.append(initial)
    eb.append(tail)
    assert eb.num_tokens == 70_005
    assert eb.capacity == 70_000 + EmbeddingBank._MAX_GROWTH_STEP_TOKENS
    torch.testing.assert_close(eb.storage[:70_000], initial)
    torch.testing.assert_close(eb.storage[70_000:70_005], tail)

    # 4. CUDA host-spill path in both _grow_head_major_buffer and EmbeddingBank._ensure_capacity.
    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda")
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (1 << 20, 80 << 30))
        old_gpu = torch.randn(2, 4, 8, device=cuda_dev, dtype=torch.bfloat16)
        expected_prefix = old_gpu.clone()
        released_gpu = []
        grown_gpu = _grow_head_major_buffer(
            old_gpu,
            shape=(2, 10, 8),
            old_cols=4,
            device=cuda_dev,
            dtype=torch.bfloat16,
            release_old=lambda: released_gpu.append(True),
        )
        assert released_gpu == [True]
        torch.testing.assert_close(grown_gpu[:, :4], expected_prefix)

        eb_gpu = EmbeddingBank(
            initial_capacity=16, embedding_dim=8, device=cuda_dev, dtype=torch.bfloat16
        )
        x0 = torch.randn(16, 8, device=cuda_dev, dtype=torch.bfloat16)
        x1 = torch.randn(4, 8, device=cuda_dev, dtype=torch.bfloat16)
        eb_gpu.append(x0)
        eb_gpu.append(x1)
        assert eb_gpu.num_tokens == 20 and eb_gpu.capacity == 32
        torch.testing.assert_close(eb_gpu.storage[:16], x0)
        torch.testing.assert_close(eb_gpu.storage[16:20], x1)
