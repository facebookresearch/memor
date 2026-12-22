# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Inference-time weight folding and compute-dtype weight storage.

- :func:`fold_model_weights` folds encoder, AAT, and VCT decoder LayerScale gains
  (``ls1`` -> ``attn.proj``, ``ls2`` -> ``cross_attn.proj`` / ``mlp.w3``,
  ``ls3`` -> ``mlp.w3``) and KV exporter LayerNorm affines (both the packed AAT
  exporter and the shared VCT exporter) in FP32, preserving the exact FP32
  function while skipping those elementwise passes at inference time.
- :func:`cast_inference_weights` stores 2D transformer projection weights in
  ``compute_dtype`` (BF16/FP16) — halving GPU weight memory while keeping all
  biases, norms, LayerScales, embeddings, patch_embed, and physical prediction
  heads in FP32.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn

from memor.models.consolidator import PackedKVExporter, SparseAAT
from memor.models.decoders import VCTKVExporter
from memor.models.encoder import DINOv3Encoder


@dataclass(frozen=True)
class InferenceWeightReport:
    """Summary of weights cast to ``compute_dtype``."""

    dtype: torch.dtype
    num_tensors: int
    num_elements: int
    bytes_saved: int


def _is_identity_affine(gamma: torch.Tensor, beta: torch.Tensor) -> bool:
    return bool((gamma == 1.0).all()) and bool((beta == 0.0).all())


def _is_identity_gamma(ls: nn.Module | None) -> bool:
    gamma = getattr(ls, "gamma", None)
    return gamma is None or bool((gamma == 1.0).all())


def _fold_linear_layer_scale(linear: nn.Module | None, ls: nn.Module | None, *, label: str) -> int:
    """Fold one LayerScale ``gamma`` into a linear projection weight/bias in FP32.

    Skips empty placeholder weights (such as W8A16-quantized modules) and already-identity
    gains (``gamma == 1``), raising ``ValueError`` only when non-identity gains remain on
    non-FP32 weights.
    """
    gamma = getattr(ls, "gamma", None)
    if gamma is None or not isinstance(linear, nn.Linear) or linear.weight.numel() == 0:
        return 0
    if bool((gamma == 1.0).all()):
        return 0
    if linear.weight.dtype != torch.float32:
        raise ValueError(
            f"Fold {label} LayerScale into FP32 weights before casting to compute_dtype."
        )
    gamma_f32 = gamma.float()
    linear.weight.mul_(gamma_f32[:, None])
    if linear.bias is not None:
        linear.bias.mul_(gamma_f32)
    gamma.fill_(1.0)
    return 1


def fold_encoder_layer_scales(encoder: DINOv3Encoder) -> int:
    """Fold every encoder block's LayerScale ``gamma`` into ``attn.proj`` and ``mlp.w3``."""
    if getattr(encoder, "layer_scale_folded", False):
        return 0
    folded = 0
    with torch.inference_mode(False), torch.no_grad():
        for block in encoder.blocks:
            folded += _fold_linear_layer_scale(block.attn.proj, block.ls1, label="encoder")
            folded += _fold_linear_layer_scale(block.mlp.w3, block.ls2, label="encoder")
    if all(
        _is_identity_gamma(block.ls1) and _is_identity_gamma(block.ls2) for block in encoder.blocks
    ):
        encoder.layer_scale_folded = True
    return folded


def fold_aat_layer_scales(consolidator: SparseAAT) -> int:
    """Fold every AAT block's LayerScale ``gamma`` into ``attn.proj`` and ``mlp.w3`` in place."""
    if consolidator.layer_scale_folded:
        return 0
    folded = 0
    with torch.inference_mode(False), torch.no_grad():
        for block in consolidator.blocks:
            folded += _fold_linear_layer_scale(block.attn.proj, block.ls1, label="AAT")
            folded += _fold_linear_layer_scale(block.mlp.w3, block.ls2, label="AAT")
    if all(
        _is_identity_gamma(block.ls1) and _is_identity_gamma(block.ls2)
        for block in consolidator.blocks
    ):
        consolidator.layer_scale_folded = True
    return folded


def fold_track_decoder(track_decoder: nn.Module) -> int:
    """Fold LayerScale gains (``ls2``, ``ls3``) on a :class:`TrackDecoder` into FP32 weights."""
    if getattr(track_decoder, "layer_scale_folded", False):
        return 0
    blocks = getattr(track_decoder, "blocks", None)
    if blocks is None:
        return 0
    folded = 0
    with torch.inference_mode(False), torch.no_grad():
        all_identity = True
        for block in blocks:
            folded += _fold_linear_layer_scale(
                block.cross_attn.proj, block.ls2, label="track_decoder"
            )
            folded += _fold_linear_layer_scale(block.mlp.w3, block.ls3, label="track_decoder")
            all_identity = (
                all_identity and _is_identity_gamma(block.ls2) and _is_identity_gamma(block.ls3)
            )
        if all_identity:
            track_decoder.layer_scale_folded = True
    return folded


def fold_navigation_decoder_weights(
    decoder: nn.Module,
    *,
    layer_scale: bool = True,
    exporter_norm: bool = True,
) -> int:
    """Fold a standalone :class:`NavigationDecoder`'s LayerScales and ``kv_exporter`` norm."""
    folded = 0
    if layer_scale and not getattr(decoder, "layer_scale_folded", False):
        blocks = getattr(decoder, "blocks", ())
        with torch.inference_mode(False), torch.no_grad():
            all_identity = True
            for block in blocks:
                if getattr(block, "with_self_attention", False):
                    folded += _fold_linear_layer_scale(
                        block.attn.proj, block.ls1, label="navigation_decoder"
                    )
                    all_identity = all_identity and _is_identity_gamma(block.ls1)
                folded += _fold_linear_layer_scale(
                    block.cross_attn.proj, block.ls2, label="navigation_decoder"
                )
                folded += _fold_linear_layer_scale(
                    block.mlp.w3, block.ls3, label="navigation_decoder"
                )
                all_identity = (
                    all_identity and _is_identity_gamma(block.ls2) and _is_identity_gamma(block.ls3)
                )
            if all_identity:
                decoder.layer_scale_folded = True
    if exporter_norm:
        kv_exporter = getattr(decoder, "kv_exporter", None)
        if isinstance(kv_exporter, VCTKVExporter):
            folded += fold_vct_exporter_norm(kv_exporter)
    return folded


def fold_vct_decoder_layer_scales(model: nn.Module) -> int:
    """Fold VCT decoder LayerScale gains (``ls1``, ``ls2``, ``ls3``) into FP32 projections."""
    folded = 0
    with torch.inference_mode(False), torch.no_grad():
        for name in ("pointmap_decoder", "pose_decoder", "scale_decoder", "navigation_decoder"):
            decoder = getattr(model, name, None)
            blocks = getattr(decoder, "blocks", None)
            if decoder is None or blocks is None or getattr(decoder, "layer_scale_folded", False):
                continue
            all_identity = True
            for block in blocks:
                if getattr(block, "with_self_attention", False):
                    folded += _fold_linear_layer_scale(block.attn.proj, block.ls1, label=f"{name}")
                    all_identity = all_identity and _is_identity_gamma(block.ls1)
                folded += _fold_linear_layer_scale(
                    block.cross_attn.proj, block.ls2, label=f"{name}"
                )
                folded += _fold_linear_layer_scale(block.mlp.w3, block.ls3, label=f"{name}")
                all_identity = (
                    all_identity and _is_identity_gamma(block.ls2) and _is_identity_gamma(block.ls3)
                )
            if all_identity:
                decoder.layer_scale_folded = True
        track_decoder = getattr(model, "track_decoder", None)
        if track_decoder is not None:
            folded += fold_track_decoder(track_decoder)
    return folded


def fold_aat_exporter_norm(exporter: PackedKVExporter) -> int:
    """Fold the packed AAT exporter's per-site LayerNorm affine into its K/V weights in place."""
    gamma = exporter.norm_weight
    beta = exporter.norm_bias
    if _is_identity_affine(gamma, beta):
        return 0
    if exporter.weight.numel() == 0:
        return 0
    if exporter.weight.dtype != torch.float32:
        raise ValueError(
            "Fold AAT exporter norm into FP32 weights before storing them in compute_dtype."
        )

    dim = exporter.dim
    sites = exporter.num_sites
    with (
        torch.inference_mode(False),
        torch.no_grad(),
        torch.autocast(device_type=exporter.weight.device.type, enabled=False),
    ):
        if exporter.bias is None:
            exporter.bias = nn.Parameter(
                exporter.weight.new_zeros(exporter.weight.shape[0]),
                requires_grad=False,
            )
        source = exporter.weight.detach().clone()
        for site in range(sites):
            site_gamma = gamma[site * dim : (site + 1) * dim]
            site_beta = beta[site * dim : (site + 1) * dim]
            for bank_site in (site, sites + site):
                rows = slice(bank_site * dim, (bank_site + 1) * dim)
                exporter.bias[rows].add_(source[rows] @ site_beta)
                exporter.weight[rows].mul_(site_gamma[None, :])
        gamma.fill_(1.0)
        beta.zero_()
    return 2 * sites


def fold_vct_exporter_norm(exporter: VCTKVExporter) -> int:
    """Fold the shared VCT exporter's ``norm_y`` affine into ``projk`` and ``projv`` in place."""
    norm = exporter.norm_y
    if _is_identity_affine(norm.weight, norm.bias):
        exporter.norm_folded = True
        return 0
    if exporter.projk.weight.numel() == 0 or exporter.projv.weight.numel() == 0:
        return 0
    if exporter.projk.weight.dtype != torch.float32 or exporter.projv.weight.dtype != torch.float32:
        raise ValueError(
            "Fold VCT exporter norm into FP32 weights before storing them in compute_dtype."
        )

    with (
        torch.inference_mode(False),
        torch.no_grad(),
        torch.autocast(device_type=norm.weight.device.type, enabled=False),
    ):
        for proj in (exporter.projk, exporter.projv):
            offset = proj.weight @ norm.bias
            if proj.bias is None:
                proj.bias = nn.Parameter(offset, requires_grad=False)
            else:
                proj.bias.add_(offset)
            proj.weight.mul_(norm.weight[None, :])
        norm.weight.fill_(1.0)
        norm.bias.zero_()
    exporter.norm_folded = True
    return 2


def fold_grounding_head(
    grounding_head: nn.Module, *, layer_scale: bool = True, exporter_norm: bool = True
) -> int:
    """Fold LayerScales and per-layer KV exporter LayerNorms on a :class:`GroundingHead`."""
    folded = 0
    with torch.inference_mode(False), torch.no_grad():
        if layer_scale and not getattr(grounding_head, "layer_scale_folded", False):
            all_identity = True
            for stream_name in ("language_blocks", "point_blocks"):
                blocks = getattr(grounding_head, stream_name, ())
                for block in blocks:
                    folded += _fold_linear_layer_scale(
                        block.cross_attn.proj, block.ls2, label=f"grounding.{stream_name}"
                    )
                    folded += _fold_linear_layer_scale(
                        block.mlp.w3, block.ls3, label=f"grounding.{stream_name}"
                    )
                    all_identity = (
                        all_identity
                        and _is_identity_gamma(block.ls2)
                        and _is_identity_gamma(block.ls3)
                    )
            if all_identity:
                grounding_head.layer_scale_folded = True
        if exporter_norm:
            for exporter in getattr(grounding_head, "kv_exporters", ()):
                folded += fold_vct_exporter_norm(exporter)
    return folded


def fold_model_weights(
    model: nn.Module,
    *,
    layer_scale: bool = True,
    exporter_norm: bool = True,
) -> int:
    """Apply inference-time weight folding to a :class:`Memor` backbone or decoder in place."""
    folded = 0
    if layer_scale:
        if hasattr(model, "encoder"):
            folded += fold_encoder_layer_scales(model.encoder)
        if hasattr(model, "consolidator"):
            folded += fold_aat_layer_scales(model.consolidator)
        folded += fold_vct_decoder_layer_scales(model)
    if exporter_norm:
        vct_exporter = getattr(model, "vct_kv_exporter", None)
        if vct_exporter is not None:
            folded += fold_vct_exporter_norm(vct_exporter)
        nav_decoder = getattr(model, "navigation_decoder", None)
        if nav_decoder is not None:
            folded += fold_vct_exporter_norm(nav_decoder.kv_exporter)
        consolidator = getattr(model, "consolidator", None)
        if consolidator is not None:
            folded += fold_aat_exporter_norm(consolidator.kv_exporter)
            if _is_identity_affine(
                consolidator.kv_exporter.norm_weight,
                consolidator.kv_exporter.norm_bias,
            ):
                consolidator.exporter_norm_folded = True
    grounding_head = getattr(model, "grounding_head", None)
    if grounding_head is not None:
        folded += fold_grounding_head(
            grounding_head,
            layer_scale=layer_scale,
            exporter_norm=exporter_norm,
        )
    return folded


def _is_transformer_stack_module(module_name: str) -> bool:
    """Select only transformer-block and KV-exporter linear projections (never physical heads)."""
    return module_name.startswith(
        (
            "encoder.blocks.",
            "consolidator.blocks.",
            "consolidator.kv_exporter",
            "vct_kv_exporter.",
            "pointmap_decoder.blocks.",
            "pose_decoder.blocks.",
            "scale_decoder.blocks.",
            "track_decoder.blocks.",
            "grounding_head.kv_exporters.",
            "grounding_head.language_blocks.",
            "grounding_head.point_blocks.",
            "navigation_decoder.kv_exporter.",
            "navigation_decoder.blocks.",
        )
    )


def _is_navigation_transformer_stack_module(module_name: str) -> bool:
    """Select VCT/KV linear projections on a standalone :class:`NavigationDecoder`."""
    return module_name.startswith(("kv_exporter.", "blocks."))


def _is_vct_blocks_module(module_name: str) -> bool:
    """Select VCT linear projections on a standalone VCT decoder (pointmap/pose/scale/track)."""
    return module_name.startswith("blocks.")


def _is_vct_exporter_module(module_name: str) -> bool:
    """Select K/V projection linears on a standalone :class:`VCTKVExporter`."""
    return module_name in ("projk", "projv")


def _is_grounding_transformer_stack_module(module_name: str) -> bool:
    """Select VCT/KV linear projections on a standalone :class:`GroundingHead`."""
    return module_name.startswith(("kv_exporters.", "language_blocks.", "point_blocks."))


def _select_transformer_stack_predicate(model: nn.Module) -> Callable[[str], bool]:
    """Select the exact transformer-stack predicate for ``Memor`` or a standalone head."""
    if hasattr(model, "encoder"):
        return _is_transformer_stack_module
    if hasattr(model, "kv_exporter") and hasattr(model, "pose_readout"):
        return _is_navigation_transformer_stack_module
    if hasattr(model, "kv_exporters") and hasattr(model, "language_blocks"):
        return _is_grounding_transformer_stack_module
    if hasattr(model, "projk") and hasattr(model, "projv"):
        return _is_vct_exporter_module
    if hasattr(model, "blocks") and (
        hasattr(model, "track_config")
        or hasattr(model, "head")
        or hasattr(model, "camera_head")
        or hasattr(model, "scale_token")
    ):
        return _is_vct_blocks_module
    return _is_transformer_stack_module


def _cast_linear_weights_by_predicate(
    model: nn.Module,
    compute_dtype: torch.dtype,
    *,
    predicate: Callable[[str], bool],
) -> InferenceWeightReport:
    if compute_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"compute_dtype must be bfloat16 or float16, got {compute_dtype}.")
    if model.training:
        raise ValueError("cast_inference_weights requires an eval-mode model.")

    converted: dict[int, nn.Parameter] = {}
    with torch.inference_mode(False), torch.no_grad():
        for module_name, module in model.named_modules():
            if not predicate(module_name):
                continue
            if isinstance(module, (nn.Linear, PackedKVExporter)):
                param = module.weight
                if param.numel() == 0 or id(param) in converted or param.dtype == compute_dtype:
                    continue
                if param.dtype != torch.float32:
                    raise ValueError(
                        f"{module_name}.weight has dtype {param.dtype}, "
                        f"expected float32 or {compute_dtype}."
                    )
                param.data = param.data.to(compute_dtype)
                param.requires_grad_(False)
                converted[id(param)] = param

    num_elements = sum(p.numel() for p in converted.values())
    bytes_per_elem = 4 - torch.empty((), dtype=compute_dtype).element_size()
    return InferenceWeightReport(
        dtype=compute_dtype,
        num_tensors=len(converted),
        num_elements=num_elements,
        bytes_saved=num_elements * bytes_per_elem,
    )


def cast_inference_weights(model: nn.Module, compute_dtype: torch.dtype) -> InferenceWeightReport:
    """Store 2D transformer projection weights in ``compute_dtype`` (BF16/FP16) in place.

    Biases, norms, LayerScales, special tokens, patch_embed, conditioning/text layers,
    and all physical output heads remain FP32. Works on both full ``Memor``
    and standalone optional heads (``TrackDecoder``, ``GroundingHead``, ``NavigationDecoder``).
    """
    return _cast_linear_weights_by_predicate(
        model,
        compute_dtype,
        predicate=_select_transformer_stack_predicate(model),
    )


def cast_navigation_decoder_weights(
    decoder: nn.Module,
    compute_dtype: torch.dtype,
) -> InferenceWeightReport:
    """Store a standalone :class:`NavigationDecoder`'s VCT/KV weights in ``compute_dtype``."""
    return _cast_linear_weights_by_predicate(
        decoder,
        compute_dtype,
        predicate=_is_navigation_transformer_stack_module,
    )
