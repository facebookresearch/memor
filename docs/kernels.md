# Standalone Kernels (`memor/kernels/`)

This standalone Memor release ships its own inference kernels under `memor/kernels/` with **zero** dependency on custom C++/NVCC CUDA extensions. Every primitive pairs a Triton CUDA kernel (compiled JIT via PyTorch's bundled Triton) with an exact PyTorch fallback so CPU runs (`exact_eager`, `exact_optimized`, and `accelerated*` backends), FP32 debugging, and non-power-of-two or small test shapes work without CUDA or Triton.

---

## Kernel Inventory

### 1. 2D Axial Rotary Position Embeddings (`memor/kernels/rope.py`)

Public functions: `make_rope_periods`, `apply_rope_2d`, `apply_rope_2d_single`, `rotate_keys_at_token_ids`.

- **Coordinate convention:** separate height and width bin centers in `[-1, 1]`,
  `y = ((row + 0.5) / H) * 2 - 1`, `x = ((col + 0.5) / W) * 2 - 1`, with periods `base ** (2 * arange(D // 4) / (D // 2))` (`base=100.0`). The first quarter of `head_dim` rotates with `y`, the second quarter with `x`, paired with the second half of `head_dim`.
- **Special-token layouts:** supports both **special-first** (`specials_first=True` for `DINOv3Encoder`: leading CLS + storage tokens unrotated) and **patch-first** (`specials_first=False` for `SparseAAT`: trailing CLS token unrotated).
- **CUDA Triton path (`_rope_2d_kernel`):** dispatches on CUDA when `head_dim` is a power of two (`>= 8`), contiguous in the last dim, and `dtype in {fp16, bf16, fp32}`. For paired `apply_rope_2d(q, k, ...)`, a single 3D grid launch rotates both `Q` and `K` (`PAIRED=True`) using FP32 `libdevice.sin` / `libdevice.cos` with `enable_fp_fusion=False` for numerical fidelity.
- **CPU / fallback path (`_rope_2d_pytorch`, `rotate_keys_at_token_ids`):** computes exact FP32 meshgrid angles with autocast disabled and casts back to the operand dtype.

---

### 2. Dense Attention & Exact LSE Merging (`memor/kernels/attention.py`)

Public functions: `dense_attention`, `dense_attention_with_lse`, `combine_attention_outputs`.

- **`dense_attention(q, k, v, *, scale=None)`:** wraps `torch.nn.functional.scaled_dot_product_attention` on `(B, N, H, D)` tensors (transposing to `(B, H, N, D)`), automatically dispatching to PyTorch's FlashAttention / cuDNN / memory-efficient SDPA on CUDA and math SDPA on CPU. Used for encoder blocks, local AAT blocks, bidirectional dense global layers, and single-batch VCT reads.
- **`dense_attention_with_lse(q, k, v, *, scale=None)`:** returns `(output [B, Nq, H, D], lse [B, H, Nq] FP32 natural-log LSE)` for streaming dense reads over bounded 64 MiB historical KV batches in `memor.engine.exact_optimized._attend_dense_cached`.
  - **CUDA Triton path (`_dense_attn_lse_kernel`):** FlashAttention-2 online-softmax kernel for CUDA FP16/BF16 inputs (`head_dim >= 16`), tiling `BLOCK_M x BLOCK_N` (`64x64` for `D <= 64`, `32x32` for `D > 64`) in registers so `(Nq, Nk)` score matrices are never materialized in HBM.
  - **CPU / FP32 fallback (`_dense_attention_with_lse_pytorch`):** exact FP32 online softmax chunked over `kv_chunk_size=1024` key tokens.
- **`combine_attention_outputs(out1, lse1, out2, lse2)`:** numerically stable FP32 LSE merge that handles `-inf` (empty/masked) partitions without NaNs, allowing callers to accumulate across arbitrarily many KV batches in FP32 and cast once at the end.

---

### 3. MoBA Mean-K Routing & Block-Sparse Attention (`memor/kernels/sparse_attention.py`)

Public functions: `compute_block_means`, `select_topk_blocks`, `block_sparse_attention`, `paged_block_sparse_attention`.

- **`compute_block_means(keys, block_size)`:** reduces `(B, N, H, D)` keys into `(B, ceil(N / S), H, D)` block representatives with FP32 accumulation and exact division by valid token count on partial tail blocks (`_block_means_kernel` on CUDA for power-of-two `block_size`, exact PyTorch reshape/sum fallback on CPU).
- **`select_topk_blocks(queries, current_means, topk, *, cache_means=None, ...)`:** scores queries against `[cache_means; current_means]` via head-major batched matmuls bounded by `_SCORE_WORKSPACE_BYTES = 1 GiB`. Tie-breaking (`_select_topk_exact`) packs IEEE float bit order with inverted block indices so smaller block IDs deterministically win ties and `-inf` scores map to `-1`.
- **Contiguous (`block_sparse_attention`) and paged (`paged_block_sparse_attention`) sparse attention:**
  - **CUDA Triton CSR pipeline** (dispatched for CUDA FP16/BF16, `head_dim in {16, 32, 64, 128}`, power-of-two `block_size >= 16`):
    1. `_route_keys` + stable `torch.argsort`: groups `(batch, head, query, slot)` routes by target `(batch, head, block)` so queries reading the same KV block execute together.
    2. `_pack_routes` + `_group_boundaries`: constructs CSR query-gather indices, inverse-route mapping, and `CuSeqlensQ` / `CuSeqlensK` via parallel binary search.
    3. `_sparse_block_fwd_kernel`: Tensor-Core online-softmax forward per `(group, query_tile)` outputting packed partial outputs and FP32 LSEs. Automatically switches to `COMPACT` tile-prefix-sum scheduling when `num_q >= 1024` or `groups > 65535` to avoid empty launch tiles and stay within CUDA grid limits. Supports both contiguous `(B, H, Nkv, D)` tensors (bidirectional consolidation) and paged `PageTable` indirection over `(cached_bank, scratch_bank)` `(pages, 2, S, D)` pools with per-block `PageLengths` (causal streaming via `memory.extend()`). Groups heads in windows of `_MAX_HEADS_PER_SPARSE_CALL = 8` for large queries (`num_q >= 512`) to bound temporary route workspace VRAM.
    4. `_merge_output`: merges each query's top-K block partials via FP32 union-softmax LSE.
  - **CPU / FP32 fallbacks (`_block_sparse_attention_pytorch`, `_paged_block_sparse_attention_pytorch`):** exact FP32 chunked (`q_chunk <= 64`) gather + masked softmax implementations matching the Triton kernels' masking, partial tail block handling, and `-1` sentinel semantics.

---

### 4. Fused KV Page Projection (`memor/kernels/kv_projection.py`)

Public API: `ExporterSpec`, `PatchRoPESpec`, `project_kv_pages`.

Projects requested `(head, block)` pages directly from FP32-standardized `EmbeddingBank` rows `(num_tokens, C)` (stored in `embedding_dtype`, default `bfloat16`, configurable to `float32` or `float16`) into `(P, 2, S, D)` (or K-only `(P, S, D)`) pages while preserving Memor's exact numeric pipeline:

```text
standardized EmbeddingBank row (loaded to FP32)
  -> optional LayerNorm affine (skipped when folded into weights)
  -> cast to compute_dtype
  -> head projection GEMM + optional bias -> round to compute_dtype
  -> optional zero-centered key RMSNorm (VCT exporter) -> round
  -> optional patch-first 2D axial RoPE on K (AAT exporter)
  -> zero-pad tokens >= num_tokens
```

- **CUDA Triton path (`_project_kv_pages_kernel`):** dispatches on CUDA FP16/BF16 when `head_dim` is a power of two (`>= 16`) and `block_size >= 16`. Tiles `TILE_M=16`, `TILE_K=32` Tensor-Core dot products, fuses optional affine, bias, key RMSNorm, and patch-first 2D axial RoPE (using `tl.gather` across half-dim partners with `enable_fp_fusion=False`), avoiding intermediate global-memory round trips.
- **CPU / FP32 fallback:** processes 16 pages per batch in exact PyTorch (`bmm`/`baddbmm`, FP32 RMSNorm, `rotate_keys_at_token_ids`, and valid-token zero masking).

---

### 5. Symmetric 8-Bit Weight & KV Quantization (`memor/kernels/quantization.py`)

Public functions: `triton_is_available`, `triton_is_usable`, `quantize_per_channel_int8`, `dequantize_per_channel_int8`, `quantize_kv_per_token_int8`, `dequantize_kv_per_token_int8`.

- **W8A16 weight quantization (`quantize_per_channel_int8`, `dequantize_per_channel_int8`):** stores 2-D `[N, K]` transformer-stack linear and packed KV-exporter weights as symmetric per-output-channel `int8` values in `[-127, 127]` with FP32 scales (`clamp_min(absmax, 1e-8) / 127.0`), dequantizing each matrix into `compute_dtype` immediately before GEMMs with minimal accuracy impact.
  - **CUDA Triton path (`_dequant_w8_2d_kernel`):** tiles `BLOCK_N=16, BLOCK_K=256` on CUDA when `dtype in {bfloat16, float16}`, inputs are contiguous, `triton_is_usable(device)` succeeds, and compute capability supports the target dtype (`SM >= 8` for BF16, `SM >= 7` for FP16).
  - **CPU / fallback path:** executes `(w_q.to(torch.float32) * w_scale.to(torch.float32).unsqueeze(1)).to(dtype)` in PyTorch whenever called on CPU, for FP32 outputs, on non-contiguous inputs, on pre-SM8 GPUs for BF16, or without usable Triton.
- **KV-INT8 per-token quantization (`quantize_kv_per_token_int8`, `dequantize_kv_per_token_int8`):** quantizes head-major `[H, N, D]` VCT candidate K/V tensors into symmetric per-(head, token) `int8` vectors with FP16 scales.
  - **CUDA Triton path (`_quant_kv_per_token_int8_kernel`):** tiles `BLOCK_N=64` with `libdevice.rint`, dispatching on CUDA when `head_dim` is a power of two with `1 <= head_dim <= 256`, last-dim strides are `1`, and `triton_is_usable(device)` is `True`.
  - **CPU / non-power-of-two fallback:** runs exact FP32 PyTorch quantization (`torch.round(...).clamp_(-127, 127)`) and FP32 multiplication on dequantization with autocast disabled on CPU, for non-power-of-two `head_dim`, `head_dim > 256`, non-unit last-dim strides, or without usable Triton.
- **`triton_is_usable(device)`:** verifies both Triton importability and a cached single-element probe kernel launch on the target CUDA, AMD ROCm (HIP), or Intel XPU device (returns `False` on CPU and Apple MPS). `resolve_triton_libdevice()` selects `triton.language.extra.cuda.libdevice` verbatim on NVIDIA CUDA, `triton.language.extra.hip.libdevice` on AMD ROCm, and portable Triton math fallbacks on Intel XPU.

---

### 6. Resident-Seeded ASAP3R VCT Cross-Attention (`memor/kernels/asap3r.py`)

Public API: `supports_asap3r_head_dim`, `ASAP3RPlan`, `TailRatioCorrection`, `streamed_dense_vct_attention`, `compute_exact_self_and_special_resident`, `build_asap3r_plan`, `attend_vct_asap3r`.

Builds on **ASAP3R** ([https://asap3r.github.io/](https://asap3r.github.io/)) to accelerate large-scene VCT cross-attention in `SharedVCTMemoryBank`:

- **Resident-seeded decomposition:** Memor's decoupled monocular VCT queries start from pre-AAT encoder features, so view `v`'s queries depend on view `v`'s own `P` re-encoded AAT patch keys for pixel-aligned depth and rays plus global special (CLS) tokens for scene context. `attend_vct_asap3r` therefore computes an exact batched resident seed `(out_res, log2_lse_res)` over `K_self(v) ⊔ K_exact` (`compute_exact_self_and_special_resident`), then restricts importance sampling strictly to cross-view patch keys (`kv_view != q_view`).
- **Clustered water-filled PPS sampling & consistent tail correction (`build_asap3r_plan`):** clusters queries per head (`QUERIES_PER_CLUSTER=164`, capped at `MAX_CLUSTERS=800`, with cross-layer k-means warm-starting), runs split-K water-filled PPS importance sampling over candidate patch keys, and applies a **consistent** Horvitz-Thompson ratio tail correction (`TailRatioCorrection`: `mass_gap`, `value_gap`, `sample_mass`) merged with the exact resident seed in FP32. Supports both BF16/FP16 (`_attend_sampled_resident_bf16_kernel`) and symmetric per-token `KV-INT8` (`_attend_sampled_resident_kv8_kernel`, quantizing queries to per-token `int8` on the fly) candidate banks.
- **Streamed exact dense path (`streamed_dense_vct_attention`):** attends `[k_special ; k_cand]` in bounded slices (`_DEFAULT_DENSE_SLICE_TOKENS = 131_072`), dequantizing `KV-INT8` slices on demand or passing zero-copy transposed views for BF16/FP16/FP32, and merges partials in FP32 via `combine_attention_outputs`.
- **Portable PyTorch ASAP3R & CPU / FP32 fallback rules:** On Apple Silicon MPS and non-Triton accelerators, `attend_vct_asap3r` automatically dispatches to `attend_vct_asap3r_pytorch` (vectorized PyTorch resident-seeded ASAP3R with Horvitz-Thompson ratio tail correction supporting both BF16/FP16 and `KV-INT8`). On CPU, for FP32 queries, when `not supports_asap3r_head_dim(head_dim)` (supported: power-of-two `16 <= head_dim <= 128`), or when the candidate bank is empty, `attend_vct_asap3r` falls back directly to `streamed_dense_vct_attention` (returning `centroids_fp32=None`). `SharedVCTMemoryBank` also routes directly to `streamed_dense_vct_attention` at or below `vct_dense_token_threshold` (geometry) and `pose_dense_token_threshold` (poses/scale), or when `num_cand <= vct_min_sampled_keys`.

---

## Hardware Compatibility Matrix

| Target Hardware | RoPE | Dense SDPA & Dense+LSE | MoBA Block-Sparse (Contiguous & Paged) | Fused KV Page Projection | W8A16 / KV-INT8 Quantization | Resident-Seeded ASAP3R VCT |
|---|---|---|---|---|---|---|
| **CPU (x86_64 / ARM64)** | Exact PyTorch FP32 | Math SDPA / chunked FP32 LSE | Exact PyTorch FP32 | Exact PyTorch FP32/BF16 | PyTorch FP32 | Streamed exact dense PyTorch |
| **Apple Silicon (MPS)** | PyTorch FP32 angles | MPS SDPA / chunked FP32 LSE | Exact PyTorch (BF16/FP16) | PyTorch (BF16/FP16) | PyTorch W8/KV8 (BF16/FP16) | Vectorized PyTorch ASAP3R (BF16/FP16 & KV-INT8) |
| **Intel XPU** | Triton XPU / PyTorch | XPU SDPA + Triton/PyTorch LSE | Triton CSR (`stages <= 2`) / PyTorch | Triton fused / PyTorch | Triton / PyTorch W8/KV8 | Triton (`stages <= 2`) / PyTorch ASAP3R |
| **AMD ROCm (CDNA2/3/3.5, RDNA3/4)** | Triton HIP (`hip.libdevice`) | ROCm Flash/CK SDPA + Triton LSE | Triton CSR (`stages <= 2`) / PyTorch | Triton HIP (`hip.libdevice`) | Triton HIP W8/KV8 | Triton HIP (`stages <= 2`) / PyTorch ASAP3R |
| **NVIDIA Volta/Turing (SM70–75)** | Triton CUDA (FP16) | SDPA + Triton FA2 LSE | Triton CSR (FP16) | Triton fused GEMM (FP16) | Triton W8/KV8 (FP16) | Triton ASAP3R (FP16 & KV-INT8) |
| **NVIDIA Ampere (SM80, e.g., A100)** | Triton CUDA | Flash/cuDNN SDPA + Triton FA2 LSE | Triton CSR Tensor-Core (BF16/FP16) | Triton fused GEMM (BF16/FP16) | Triton W8/KV8 (BF16/FP16) | Triton ASAP3R BF16/FP16 & KV-INT8 |
| **NVIDIA Hopper (SM90, e.g., H100/H200)** | Triton CUDA | Flash/cuDNN SDPA + Triton FA2 LSE | Triton CSR Tensor-Core (BF16/FP16) | Triton fused GEMM (BF16/FP16) | Triton W8/KV8 (BF16/FP16) | Triton ASAP3R BF16/FP16 & KV-INT8 |
| **NVIDIA Blackwell (SM100+, e.g., B200)** | Triton JIT CUDA | Flash/cuDNN SDPA + Triton JIT FA2 LSE | Triton JIT CSR Tensor-Core (BF16/FP16) | Triton JIT fused GEMM (BF16/FP16) | Triton JIT W8/KV8 (BF16/FP16) | Triton JIT ASAP3R BF16/FP16 & KV-INT8 |

Because all CUDA kernels are written in Triton Python rather than precompiled `.so` CUDA extensions, any architecture supported by your installed PyTorch + Triton toolchain (including SM80, SM90, and SM100+ Blackwell) compiles natively at runtime without rebuilding wheels or matching NVCC ABIs.

---

## Trade-Offs vs. External CUDA Extensions

This standalone release ships self-contained Triton kernels in `memor/kernels/` instead of depending on precompiled external C++/CUDA extension packages for the following reasons and trade-offs:

| Dimension | Standalone `memor/kernels/` (this repo) | External CUDA Extensions |
|---|---|---|
| **Packaging & install** | Pure-Python `py3-none-any` wheel; `pip install .` works with stock PyTorch and zero NVCC/C++ toolchain | Requires building or matching external CUDA extensions tied to exact PyTorch & CUDA ABI versions |
| **Hardware portability** | Triton JIT targets Ampere, Hopper, and Blackwell automatically; PyTorch fallbacks cover CPU and non-power-of-two shapes | Architecture-specific CUTLASS/CuTe templates require explicit SM target builds |
| **Code footprint** | 7 self-contained, auditable inference-only kernel modules | Full training + backward + multi-backend kernel library |
| **Startup latency** | One-time Triton JIT compile per `(head_dim, block_size, dtype)` (cached on disk by Triton; dynamic sequence lengths use `do_not_specialize`) | Precompiled binaries start immediately |
| **Peak H100/B200 throughput** | High Tensor-Core efficiency via CSR MoBA routing, resident-seeded ASAP3R, and fused projection, without Hopper WGMMA/TMA or Blackwell UMMA hand-tuned assembly | Hand-tuned FlashAttention-3/4 and CUTLASS fused MoBA kernels can reach higher peak FLOP utilization on very long H100/B200 sequences |
