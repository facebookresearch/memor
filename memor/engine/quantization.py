# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Inference-time symmetric 8-bit weight (W8A16) and VCT KV-bank (KV-INT8) quantization.

``W8A16`` stores transformer-stack 2-D weights (encoder blocks, consolidator
blocks and packed AAT KV exporter, shared VCT KV exporter projections, and VCT
decoder blocks) as symmetric per-output-channel ``int8`` tensors with ``float32``
scales, dequantizing each matrix to the compute dtype immediately before GEMMs.
Physical prediction layers (``patch_embed``, norms, biases, LayerScales, special
tokens, pointmap head, camera pose MLP, and metric scale MLP) remain in IEEE
``float32``.

``KV-INT8`` stores VCT patch-candidate keys and values as symmetric per-(head,
token) ``int8`` vectors with ``float16`` scales.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from memor._device import device_empty_cache, is_accelerator_device
from memor.kernels.kv_projection import ExporterSpec, PatchRoPESpec
from memor.kernels.quantization import dequantize_per_channel_int8, quantize_per_channel_int8
from memor.kernels.rope import apply_rope_2d_single
from memor.models.blocks import linear_in_dtype
from memor.models.consolidator import PackedKVExporter
from memor.models.folding import _select_transformer_stack_predicate

QUANTIZATION_MODES: tuple[str, ...] = ("auto", "off", "w8a16", "kv_int8", "w8a16_kv8")

W8_WEIGHT_BUF = "_w8_weight"
W8_SCALE_BUF = "_w8_scale"
W8_BIAS_BUF = "_w8_bias_cached"
W8_BIAS_SIG_ATTR = "_w8_bias_sig"


def normalize_quantize_option(quantize: str | bool | None) -> str:
    """Normalize ``quantize`` selector values into a canonical mode string."""
    if quantize is None or quantize is False:
        return "off"
    if quantize is True:
        return "auto"
    if not isinstance(quantize, str) or quantize not in QUANTIZATION_MODES:
        raise ValueError(f"quantize must be one of {QUANTIZATION_MODES}, got {quantize!r}.")
    return quantize


def resolve_quantization_mode(
    quantize: str | bool | None,
    *,
    backend: str = "accelerated",
) -> tuple[bool, bool]:
    """Resolve ``quantize`` into ``(use_w8a16_weights, use_kv_int8)`` for ``backend``.

    ``"auto"`` enables ``w8a16_kv8`` only for ``backend == "accelerated_w8a16_kv8"``
    and disables quantization for all other backends. Explicit ``"off"`` always
    returns ``(False, False)`` even on ``"accelerated_w8a16_kv8"``.
    """
    mode = normalize_quantize_option(quantize)
    if mode == "auto":
        mode = "w8a16_kv8" if backend == "accelerated_w8a16_kv8" else "off"
    if mode == "off":
        return False, False
    if mode == "w8a16":
        return True, False
    if mode == "kv_int8":
        return False, True
    return True, True


def _effective_linear_bias(linear: nn.Linear) -> Tensor | None:
    if linear.bias is None:
        return None
    mask = getattr(linear, "bias_mask", None)
    if mask is not None:
        return linear.bias * mask.to(device=linear.bias.device, dtype=linear.bias.dtype)
    return linear.bias


def _safe_version(tensor: Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


def _bias_signature(linear: nn.Linear, dtype: torch.dtype) -> tuple[object, ...]:
    bias = linear.bias
    mask = getattr(linear, "bias_mask", None)
    return (
        dtype,
        None if bias is None else (bias.data_ptr(), _safe_version(bias), bias.device),
        None if mask is None else (mask.data_ptr(), _safe_version(mask), mask.device),
    )


class W8A16Linear(nn.Linear):
    """``nn.Linear`` subclass storing symmetric per-channel ``int8`` weights with FP32 scales."""

    _w8_weight: Tensor
    _w8_scale: Tensor

    def _apply(self, fn: Any, recurse: bool = True) -> W8A16Linear:
        # Preserve exact float32 scales and int8 weights across dtype-casting .to(...) calls
        # while still transferring devices cleanly.
        orig_scale = self._buffers.get(W8_SCALE_BUF)
        super()._apply(fn, recurse=recurse)
        w_buf = self._buffers.get(W8_WEIGHT_BUF)
        if w_buf is not None:
            if w_buf.dtype != torch.int8:
                self._buffers[W8_WEIGHT_BUF] = w_buf.to(torch.int8)
            target_dev = self._buffers[W8_WEIGHT_BUF].device
            if orig_scale is not None:
                self._buffers[W8_SCALE_BUF] = orig_scale.to(device=target_dev, dtype=torch.float32)
        self._buffers.pop(W8_BIAS_BUF, None)
        self.__dict__.pop(W8_BIAS_SIG_ATTR, None)
        return self

    def dequantize_weight(
        self,
        dtype: torch.dtype,
        *,
        row_slice: slice | None = None,
    ) -> Tensor:
        """Dequantize the full weight matrix (or ``row_slice``) into ``dtype``."""
        w_q = self._w8_weight if row_slice is None else self._w8_weight[row_slice]
        w_s = self._w8_scale if row_slice is None else self._w8_scale[row_slice]
        return dequantize_per_channel_int8(w_q, w_s, dtype)

    def effective_bias(
        self,
        dtype: torch.dtype,
        *,
        row_slice: slice | None = None,
    ) -> Tensor | None:
        """Return cached bias cast to ``dtype`` (or ``row_slice``), invalidated on mutation."""
        if self.bias is None:
            return None
        sig = _bias_signature(self, dtype)
        cached = self._buffers.get(W8_BIAS_BUF)
        if (
            cached is None
            or getattr(self, W8_BIAS_SIG_ATTR, None) != sig
            or cached.device != self._w8_weight.device
        ):
            eff_bias = _effective_linear_bias(self)
            with torch.inference_mode(False), torch.no_grad():
                cached = (
                    None
                    if eff_bias is None
                    else eff_bias.detach()
                    .clone()
                    .to(device=self._w8_weight.device, dtype=dtype)
                    .contiguous()
                )
            self.register_buffer(W8_BIAS_BUF, cached, persistent=False)
            setattr(self, W8_BIAS_SIG_ATTR, sig)
        if cached is None or row_slice is None:
            return cached
        return cached[row_slice]

    def forward(self, input_tensor: Tensor) -> Tensor:
        dev_type = input_tensor.device.type
        if torch.is_autocast_enabled(dev_type):
            compute_dtype = torch.get_autocast_dtype(dev_type)
        else:
            compute_dtype = (
                input_tensor.dtype if input_tensor.is_floating_point() else torch.float32
            )
        x = input_tensor.to(compute_dtype) if input_tensor.dtype != compute_dtype else input_tensor
        w = self.dequantize_weight(compute_dtype)
        b = self.effective_bias(compute_dtype)
        return F.linear(x, w, b)

    def _save_to_state_dict(
        self,
        destination: dict[str, Any],
        prefix: str,
        keep_vars: bool,
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        reconstructed = self._w8_weight.detach().to(
            torch.float32
        ) * self._w8_scale.detach().unsqueeze(1)
        destination[prefix + "weight"] = (
            nn.Parameter(reconstructed, requires_grad=False) if keep_vars else reconstructed
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        weight_key = prefix + "weight"
        if weight_key not in state_dict:
            self._buffers.pop(W8_BIAS_BUF, None)
            self.__dict__.pop(W8_BIAS_SIG_ATTR, None)
            saved_param = self._parameters.pop("weight", None)
            try:
                super()._load_from_state_dict(
                    state_dict,
                    prefix,
                    local_metadata,
                    strict,
                    missing_keys,
                    unexpected_keys,
                    error_msgs,
                )
            finally:
                if saved_param is not None:
                    self._parameters["weight"] = saved_param
            missing_keys.append(weight_key)
            return

        with torch.inference_mode(False), torch.no_grad():
            fallback_weight = self.dequantize_weight(torch.float32)
            orig_cls = self.__dict__.pop("_w8_orig_class", nn.Linear)
            for attr in (W8_WEIGHT_BUF, W8_SCALE_BUF, W8_BIAS_BUF):
                self._buffers.pop(attr, None)
                self.__dict__.pop(attr, None)
            self.__dict__.pop(W8_BIAS_SIG_ATTR, None)
            self.__class__ = orig_cls
            self.weight = nn.Parameter(fallback_weight, requires_grad=False)
            before_err_count = len(error_msgs)
            orig_cls._load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
            if len(error_msgs) == before_err_count:
                quantize_linear_module_w8a16(self, target_device=self.weight.device)


class W8A16PackedKVExporter(PackedKVExporter):
    """``PackedKVExporter`` subclass storing per-channel ``int8`` weights with FP32 scales."""

    _w8_weight: Tensor
    _w8_scale: Tensor

    def _apply(self, fn: Any, recurse: bool = True) -> W8A16PackedKVExporter:
        # Preserve exact float32 scales, int8 weights, and FP32 norm/bias parameters across .to().
        orig_scale = self._buffers.get(W8_SCALE_BUF)
        orig_nw = self._parameters.get("norm_weight")
        orig_nb = self._parameters.get("norm_bias")
        orig_bias = self._parameters.get("bias")
        orig_nw_f32 = None if orig_nw is None else orig_nw.detach().to(torch.float32).clone()
        orig_nb_f32 = None if orig_nb is None else orig_nb.detach().to(torch.float32).clone()
        orig_bias_f32 = None if orig_bias is None else orig_bias.detach().to(torch.float32).clone()
        super()._apply(fn, recurse=recurse)
        w_buf = self._buffers.get(W8_WEIGHT_BUF)
        if w_buf is not None:
            if w_buf.dtype != torch.int8:
                self._buffers[W8_WEIGHT_BUF] = w_buf.to(torch.int8)
            target_dev = self._buffers[W8_WEIGHT_BUF].device
            if orig_scale is not None:
                self._buffers[W8_SCALE_BUF] = orig_scale.to(device=target_dev, dtype=torch.float32)
            if orig_nw_f32 is not None:
                self.norm_weight = nn.Parameter(
                    orig_nw_f32.to(device=target_dev, dtype=torch.float32),
                    requires_grad=False,
                )
            if orig_nb_f32 is not None:
                self.norm_bias = nn.Parameter(
                    orig_nb_f32.to(device=target_dev, dtype=torch.float32),
                    requires_grad=False,
                )
            if orig_bias_f32 is not None:
                self.bias = nn.Parameter(
                    orig_bias_f32.to(device=target_dev, dtype=torch.float32),
                    requires_grad=False,
                )
        return self

    def dequantize(
        self,
        dtype: torch.dtype,
        *,
        row_slice: slice | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Dequantize packed exporter weights (or ``row_slice``) into ``dtype``."""
        w_q = self._w8_weight if row_slice is None else self._w8_weight[row_slice]
        w_s = self._w8_scale if row_slice is None else self._w8_scale[row_slice]
        weight = dequantize_per_channel_int8(w_q, w_s, dtype)
        bias = (
            None
            if self.bias is None
            else (self.bias if row_slice is None else self.bias[row_slice])
        )
        return weight, bias

    def exporter_specs(
        self,
        *,
        num_heads: int,
        rope: PatchRoPESpec,
        norm_folded: bool = False,
        compute_dtype: torch.dtype | None = None,
    ) -> tuple[ExporterSpec, ...]:
        """Return head-major :class:`ExporterSpec` views dequantized into ``compute_dtype``."""
        target_dtype = compute_dtype if compute_dtype is not None else torch.float32
        head_dim = self.dim // num_heads
        packed_w = self.dequantize(target_dtype)[0].view(
            2, self.num_sites, num_heads, head_dim, self.dim
        )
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
                k_rows = slice(site * self.dim, (site + 1) * self.dim)
                v_rows = slice(
                    (self.num_sites + site) * self.dim, (self.num_sites + site + 1) * self.dim
                )
                k_w, k_b = self.dequantize(compute_dtype, row_slice=k_rows)
                v_w, v_b = self.dequantize(compute_dtype, row_slice=v_rows)
                site_k = linear_in_dtype(operand, k_w, k_b, compute_dtype)
                site_k = apply_rope_2d_single(
                    site_k.reshape(1, num_tokens, num_heads, head_dim),
                    rope_periods,
                    patch_grid_hw,
                    tokens_per_view=tokens_per_view,
                    specials_first=False,
                )[0]
                site_v = linear_in_dtype(operand, v_w, v_b, compute_dtype)
                keys.append(site_k)
                values.append(site_v.reshape(num_tokens, num_heads, head_dim))
        return keys, values

    def _save_to_state_dict(
        self,
        destination: dict[str, Any],
        prefix: str,
        keep_vars: bool,
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        reconstructed = self._w8_weight.detach().to(
            torch.float32
        ) * self._w8_scale.detach().unsqueeze(1)
        destination[prefix + "weight"] = (
            nn.Parameter(reconstructed, requires_grad=False) if keep_vars else reconstructed
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        weight_key = prefix + "weight"
        if weight_key not in state_dict:
            saved_param = self._parameters.pop("weight", None)
            try:
                super()._load_from_state_dict(
                    state_dict,
                    prefix,
                    local_metadata,
                    strict,
                    missing_keys,
                    unexpected_keys,
                    error_msgs,
                )
            finally:
                if saved_param is not None:
                    self._parameters["weight"] = saved_param
            missing_keys.append(weight_key)
            return

        with torch.inference_mode(False), torch.no_grad():
            fallback = self._w8_weight.detach().to(
                torch.float32
            ) * self._w8_scale.detach().unsqueeze(1)
            for attr in (W8_WEIGHT_BUF, W8_SCALE_BUF):
                self._buffers.pop(attr, None)
                self.__dict__.pop(attr, None)
            self.__class__ = PackedKVExporter
            self.weight = nn.Parameter(fallback, requires_grad=False)
            before_errs = len(error_msgs)
            PackedKVExporter._load_from_state_dict(
                self,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
            if len(error_msgs) == before_errs:
                quantize_packed_kv_exporter_w8a16(self, target_device=self.weight.device)


@dataclass(frozen=True)
class QuantizedWeightReport:
    """Summary of transformer-stack weight tensors quantized to W8A16."""

    num_tensors: int
    num_elements: int
    bytes_saved: int


def quantize_linear_module_w8a16(
    linear: nn.Linear,
    *,
    target_device: torch.device | None = None,
    shared_cache: dict[int, tuple[Tensor, Tensor]] | None = None,
) -> tuple[int, int]:
    """Quantize an ``nn.Linear`` to :class:`W8A16Linear` in place; return ``(elems, saved)``."""
    if (
        isinstance(linear, W8A16Linear)
        or type(linear) is not nn.Linear
        or linear.weight.numel() == 0
    ):
        return 0, 0
    with torch.inference_mode(False), torch.no_grad():
        orig_cls = type(linear)
        orig_param = linear.weight
        orig_dtype = orig_param.dtype
        param_id = id(orig_param)
        dev = orig_param.device if target_device is None else target_device

        if shared_cache is not None and param_id in shared_cache:
            w_i8, w_scale = shared_cache[param_id]
            counted_elements, saved_bytes = 0, 0
        else:
            old_bytes = orig_param.numel() * orig_param.element_size()
            counted_elements = orig_param.numel()
            w_i8, w_scale = quantize_per_channel_int8(orig_param, device=dev)
            new_bytes = (
                w_i8.numel() * w_i8.element_size() + w_scale.numel() * w_scale.element_size()
            )
            saved_bytes = max(0, old_bytes - new_bytes)
            if shared_cache is not None:
                shared_cache[param_id] = (w_i8, w_scale)

        linear.weight = nn.Parameter(
            torch.empty(0, device=dev, dtype=orig_dtype), requires_grad=False
        )
        del orig_param
        linear.register_buffer(W8_WEIGHT_BUF, w_i8, persistent=False)
        linear.register_buffer(W8_SCALE_BUF, w_scale, persistent=False)
        del w_i8, w_scale
        linear.__dict__["_w8_orig_class"] = orig_cls
        linear.__class__ = W8A16Linear
    return counted_elements, saved_bytes


def quantize_packed_kv_exporter_w8a16(
    exporter: PackedKVExporter,
    *,
    target_device: torch.device | None = None,
    shared_cache: dict[int, tuple[Tensor, Tensor]] | None = None,
) -> tuple[int, int]:
    """Quantize a :class:`PackedKVExporter` to :class:`W8A16PackedKVExporter` in place."""
    if isinstance(exporter, W8A16PackedKVExporter):
        return 0, 0
    weight = exporter.weight
    if weight is None or weight.ndim != 2 or weight.numel() == 0:
        return 0, 0
    with torch.inference_mode(False), torch.no_grad():
        weight_dtype = weight.dtype
        param_id = id(weight)
        dev = weight.device if target_device is None else target_device
        if shared_cache is not None and param_id in shared_cache:
            w_i8, w_scale = shared_cache[param_id]
            counted_elements, saved_bytes = 0, 0
        else:
            old_bytes = weight.numel() * weight.element_size()
            counted_elements = weight.numel()
            w_i8, w_scale = quantize_per_channel_int8(weight, device=dev)
            new_bytes = (
                w_i8.numel() * w_i8.element_size() + w_scale.numel() * w_scale.element_size()
            )
            saved_bytes = max(0, old_bytes - new_bytes)
            if shared_cache is not None:
                shared_cache[param_id] = (w_i8, w_scale)

        # Replace Parameter entry rather than mutating .data in place so shared Parameters are safe.
        exporter.weight = nn.Parameter(
            torch.empty(0, device=dev, dtype=weight_dtype), requires_grad=False
        )
        del weight
        exporter.register_buffer(W8_WEIGHT_BUF, w_i8, persistent=False)
        exporter.register_buffer(W8_SCALE_BUF, w_scale, persistent=False)
        del w_i8, w_scale
        exporter.__class__ = W8A16PackedKVExporter
    return counted_elements, saved_bytes


def has_w8a16_weights(model: nn.Module) -> bool:
    """Return whether ``model`` already holds W8A16-quantized transformer-stack weights."""
    return any(
        isinstance(module, (W8A16Linear, W8A16PackedKVExporter)) for module in model.modules()
    )


def quantize_model_weights(model: nn.Module) -> QuantizedWeightReport:
    """Quantize transformer-stack 2-D weights on an eval-mode Memor model to W8A16 in place.

    Selects ``encoder.blocks.*``, ``consolidator.blocks.*``, ``consolidator.kv_exporter``,
    ``vct_kv_exporter.{projk,projv}``, and ``{pointmap,pose,scale}_decoder.blocks.*``,
    leaving ``patch_embed``, norms, biases, LayerScales, special tokens, and physical
    prediction heads in IEEE ``float32``.
    """
    if model.training:
        raise ValueError("W8A16 quantization requires an eval-mode model.")

    select_module = _select_transformer_stack_predicate(model)

    seen_ids: set[int] = set()
    shared_param_cache: dict[int, tuple[Tensor, Tensor]] = {}
    num_tensors = 0
    total_elements = 0
    total_saved = 0
    touched_cuda = False
    module: nn.Module | None = None

    for module_name, module in model.named_modules(remove_duplicate=False):
        if not select_module(module_name):
            continue
        if id(module) in seen_ids:
            continue
        seen_ids.add(id(module))
        if isinstance(module, (W8A16Linear, W8A16PackedKVExporter)):
            continue
        if isinstance(module, nn.Linear) and type(module) is nn.Linear:
            if module.weight.is_cuda:
                touched_cuda = True
            elems, saved = quantize_linear_module_w8a16(module, shared_cache=shared_param_cache)
            if elems > 0:
                num_tensors += 1
                total_elements += elems
                total_saved += saved
        elif isinstance(module, PackedKVExporter):
            if module.weight is not None and module.weight.is_cuda:
                touched_cuda = True
            elems, saved = quantize_packed_kv_exporter_w8a16(
                module, shared_cache=shared_param_cache
            )
            if elems > 0:
                num_tensors += 1
                total_elements += elems
                total_saved += saved

    # Drop all loop-local and cache references before GC so replaced FP32 CUDA storages release
    # immediately upon return rather than waiting for a later forward pass.
    module = None
    shared_param_cache.clear()
    seen_ids.clear()

    if num_tensors > 0 and (
        touched_cuda
        or any(is_accelerator_device(param.device) for param in model.parameters())
        or any(is_accelerator_device(buf.device) for buf in model.buffers())
    ):
        gc.collect()
        device_empty_cache()
    return QuantizedWeightReport(
        num_tensors=num_tensors,
        num_elements=total_elements,
        bytes_saved=total_saved,
    )
