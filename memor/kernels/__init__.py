# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone inference kernels (PyTorch FA2, CuTe DSL, Triton on CUDA; PyTorch on CPU)."""

from ._moba_radix_selector import cute_selector_available, select_blocks_cute
from .asap3r import (
    ASAP3RPlan,
    TailRatioCorrection,
    attend_vct_asap3r,
    attend_vct_asap3r_pytorch,
    build_asap3r_plan,
    compute_exact_self_and_special_resident,
    streamed_dense_vct_attention,
    supports_asap3r_head_dim,
)
from .attention import (
    combine_attention_outputs,
    dense_attention,
    dense_attention_with_lse,
)
from .kv_projection import ExporterSpec, PatchRoPESpec, project_kv_pages
from .quantization import (
    dequantize_kv_per_token_int8,
    dequantize_per_channel_int8,
    quantize_kv_per_token_int8,
    quantize_per_channel_int8,
    triton_is_available,
    triton_is_usable,
)
from .rope import (
    apply_rope_2d,
    apply_rope_2d_single,
    make_rope_periods,
    rotate_keys_at_token_ids,
)
from .sparse_attention import (
    block_sparse_attention,
    compute_block_means,
    paged_block_sparse_attention,
    select_blocks_portable,
    select_topk_blocks,
)

__all__ = [
    "ASAP3RPlan",
    "ExporterSpec",
    "PatchRoPESpec",
    "TailRatioCorrection",
    "apply_rope_2d",
    "apply_rope_2d_single",
    "attend_vct_asap3r",
    "attend_vct_asap3r_pytorch",
    "block_sparse_attention",
    "build_asap3r_plan",
    "combine_attention_outputs",
    "compute_block_means",
    "compute_exact_self_and_special_resident",
    "cute_selector_available",
    "dense_attention",
    "dense_attention_with_lse",
    "dequantize_kv_per_token_int8",
    "dequantize_per_channel_int8",
    "make_rope_periods",
    "paged_block_sparse_attention",
    "project_kv_pages",
    "quantize_kv_per_token_int8",
    "quantize_per_channel_int8",
    "rotate_keys_at_token_ids",
    "select_blocks_cute",
    "select_blocks_portable",
    "select_topk_blocks",
    "streamed_dense_vct_attention",
    "supports_asap3r_head_dim",
    "triton_is_available",
    "triton_is_usable",
]
