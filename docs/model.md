# Memor Model Architecture & Contracts

Memor is organized into three cleanly separated layers:

1. **Pure PyTorch modules (`memor/models/`):** readable, inference-only modules (`Memor` scene-memory builder containing `DINOv3Encoder` + `SparseAAT` + `PackedKVExporter`; plus standalone decoder `nn.Module`s `VCTKVExporter`, `PointmapDecoder`, `PoseDecoder`, `ScaleDecoder`, `TrackDecoder`, `GroundingHead`, `NavigationHead`, and `folding.py`) with zero cache management, paging, or host-offload plumbing.
2. **Minimal AAT scene-memory engine (`memor/engine/` + `memor/memory.py`):** three task-agnostic `MemoryBackend` families powering `SceneMemory`—holding ONLY consolidated un-clobbered raw AAT memory token outputs, compact encoder view features, the lazy 8-site causal AAT cache, and a generic decoder cache (`get_cached`/`set_cached`/`clear_cached`)—with ZERO VCT projection or task-decoder imports baked in:
   - **`ExactEagerMemoryBackend`** (`backend="exact_eager"`, default on CPU via `backend="auto"`): single-pass unchunked `SparseAAT.forward_bidirectional` retaining FP32 raw AAT embeddings and lazily exporting 8-site AAT KV on `extend()`.
   - **`ExactOptimizedMemoryBackend`** (`backend="exact_optimized"`): chunked bidirectional consolidation (`run_bidirectional_chunked`), raw un-clobbered `EmbeddingBank` (storing raw `embedding_dtype` tokens + lightweight FP32 per-token `(mean, inv_std)` stats so AAT `ProjectedKVCache` standardizes on the fly without overwriting raw tokens), and lazy 8-site causal AAT `ProjectedKVCache` promotion on `extend()`.
   - **`AcceleratedMemoryBackend`** (`backend="accelerated"` [default on CUDA via `backend="auto"`], `"accelerated_w8a16_kv8"`): auto-folded weights, wide-chunk exact block-sparse MoBA bidirectional consolidation, optional pinned host residual streaming, raw un-clobbered token archive, optional `W8A16` weight quantization, and lazy 8-site causal AAT `ProjectedKVCache` promotion on `extend()`.
3. **Decoupled task decoders (`memor/decoders/`):** dedicated classes (`GeometryDecoder`, `TrackingDecoder`, `GroundingDecoder`, `NavigationDecoder`) implementing the `MemoryDecoder` protocol (`def decode(self, memory: SceneMemory, ...)`). Every decoder—including any third-party external decoder outside `memor/`—owns its own projection weights, projected KV bank (if any), and memory-scoped caches via `memory.set_cached(...)`.

---

## Default Configuration (`MemorConfig`)

| Parameter | Default | Notes |
|---|---|---|
| `embed_dim` | `4096` | Transformer hidden dimension |
| `num_heads` | `32` | `head_dim = 128` (must be divisible by 4 for 2D axial RoPE) |
| `patch_size` | `16` | Image height and width must be positive multiples of `patch_size` |
| `mlp_ratio` / `mlp_hidden_dim` | `3.0` / `8192` | DINOv3 SwiGLU width rounded up to a multiple of 8 |
| `encoder_depth` | `20` | First 20 layers of DINOv3 ViT-7B/16 |
| `consolidator_depth` | `16` | Even layers local within-view, odd layers global cross-view (8 KV sites) |
| `vct_depth` | `4` | Shared depth across Pointmap, Pose, and Scale VCT decoders |
| `num_storage_tokens` | `4` | Leading encoder register tokens (discarded after encoding) |
| `qkv_bias` | `False` | Matches DINOv3 ViT-7B/16 |
| `rope_base` | `100.0` | FP32 periods buffer `(head_dim // 4,)` |
| `norm_eps` / `qk_norm_eps` | `1e-5` / `1e-6` | LayerNorm and zero-centered QK RMSNorm epsilons |
| `pointmap_head_type` | `"linear"` | `"linear"` (pixel-shuffle linear head) or `"mogev2_conv"` (MoGe v2 DPT conv head) |
| `track_head` / `grounding` / `navigation` | `None` | Optional task configs carried in combined `config.json` files or standalone head configs |

---

## Scene-Memory Pipeline (`Memor` & `memor/engine/`)

### 1. Image Encoder (`DINOv3Encoder`)
- Accepts `(V, 3, H, W)` float RGB images in `[0, 1]` and applies ImageNet RGB normalization internally (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- Prepends `[CLS, storage_0..3]` before the `H_p * W_p` patch tokens (**special-first** layout) and runs 20 pre-norm `SelfAttentionBlock` layers with SwiGLU MLPs, `LayerScale`, and special-first 2D axial RoPE (special tokens remain unrotated).
- Returns spatial patch features `(V, C, H_p, W_p)` and CLS tokens `(V, 1, C)` with no final LayerNorm. Storage tokens are discarded after encoding.

### 2. Consolidator (`SparseAAT` & `PackedKVExporter`)
- Rearranges encoder outputs into **patch-first** tokens `[H_p * W_p patches, 1 CLS]` (`tokens_per_view = H_p * W_p + 1`) and runs 16 alternating layers with patch-first 2D axial RoPE (trailing CLS unrotated):
  - **Even layers (`0, 2, ..., 14`):** dense within-view self-attention.
  - **Odd layers (`1, 3, ..., 15`):** global cross-view attention (plus historical causal memory K/V during `memory.extend()`).
- **MoBA mean-K sparse routing (`SparseRoutingPolicy`):** `block_size=64`, `topk=64` (elevated to `topk=128` strictly above `128` views), staying dense below `dense_below_views=32` or causal prefix `< dense_below_prefix_views=48` under `routing="auto"`.
- **`PackedKVExporter`** stores the 8 independent odd-layer AAT KV projections (`[K_0..K_7, V_0..V_7]`) and per-site LayerNorm affines, touched ONLY when `memory.extend()` lazily promotes the causal AAT cache.

### 3. Un-Clobbered Raw `EmbeddingBank` & On-the-Fly Standardization
- Every `MemoryBackend` retains a single, un-clobbered store of raw consolidated AAT output tokens `(N, C)` in `InferenceConfig.embedding_dtype` (`torch.bfloat16` default = `8 KiB/token` at `C=4096`, or `float32` / `float16`).
- When `memory.extend()` promotes `EmbeddingBank` + the 8-site causal AAT `ProjectedKVCache`, `EmbeddingBank.norm_stats()` lazily computes compact FP32 per-token `(mean, inv_std)` buffers (`8 B/token` — 0.1% of storage) without mutating `EmbeddingBank.storage`, and `project_kv_pages` / Triton `_project_kv_pages_kernel` standardizes raw rows on the fly in FP32 inside the fused projection kernel.
- Because raw AAT tokens are never overwritten in place, `GeometryDecoder`, `TrackingDecoder`, `GroundingDecoder`, `NavigationDecoder`, and external third-party decoders all read the exact same single token store via `memory.iter_memory_embeddings()` / `memory.memory_tokens_slice()` with zero duplicate raw-token buffers.

### 4. Bidirectional Build -> Lazy Causal Promotion & Generic Cache
- **`build_memory(images)`** consolidates views bidirectionally and stores ONLY the raw AAT tokens and compact encoder view features (`memory.has_causal_cache is False`, zero AAT KV export, zero VCT projection).
- **`memory.extend(new_images)`** lazily instantiates the 8-site causal AAT `ProjectedKVCache` (dynamically sized via `aat_cache_bytes=None` / `aat_cache_free_fraction=0.30` on CUDA or `4 GiB` on CPU; resizable live via `resize_aat_cache` / `free_aat_cache`), increments `memory.version`, clears epoch-scoped decoder cache entries (`clear_on_extend=True`), and preserves persistent append-only decoder cache entries (`clear_on_extend=False`) so decoders like `GeometryDecoder` can incrementally append newly arrived views on next decode.

---

## Decoupled Task Decoders (`memor/decoders/`)

### 1. `GeometryDecoder` (`memor/decoders/geometry.py`)
- Owns `VCTKVExporter` + `PointmapDecoder` (4 CA-only VCT layers + linear or `mogev2_conv` DPT head) + `PoseDecoder` (4x spatial subsampling + 4 CA-then-SA VCT layers + FP64-quaternion `CameraHead`) + `ScaleDecoder` (1 learnable `scale_token` + 4 CA-only VCT layers + `ScaleMLPHead`).
- **Lazy, incrementally extensible VCT bank (`_VCTBankState`):** cached on `memory` with `clear_on_extend=False`, built on the first `decode` / `decode_poses` / `decode_scale` / `get_vct_bank` / `vct_kv_session` call, and incrementally extended (never re-projecting old views) after `memory.extend()`:
  - `exact_eager`: materialized `(K, V)` tensors.
  - `exact_optimized`: contiguous head-major `SharedVCTMemoryBank` configured strictly for exact streamed dense attention (`asap3r` disabled, `use_kv_int8=False`) by default, or budgeted paged `ProjectedKVCache` when `vct_cache_bytes` or `cache_reserve_bytes` is set.
  - `accelerated` / `accelerated_w8a16_kv8`: contiguous head-major `SharedVCTMemoryBank` (optional per-(head, token) `KV-INT8` for patch candidates, exact `compute_dtype` for special tokens; geometric `2x` growth capped at `+128` views), routing poses/scale/tracks through exact streamed dense reads and pointmap geometry through resident-seeded [ASAP3R](https://asap3r.github.io/) above `vct_dense_token_threshold`.
- Shares its VCT bank with sibling decoders via `geometry.vct_kv_session(memory, ...)` and releases all cached state via `geometry.free_cache(memory)` or automatically on `memory.close()`.

### 2. `TrackingDecoder` (`memor/decoders/tracking.py`)
- Wraps `TrackDecoder` (query-side frame-token conditioning + 4 CA-only `VCTBlock` layers + FP32 10- or 4-channel pixel-shuffle head).
- Reuses `geometry.vct_kv_session(memory, category="tracks")` (zero extra VCT projection or VRAM) via `memor.track_points(..., tracker=tracker, geometry=geometry)` or a caller-supplied `kv_read=`, or lazily projects its own VCT bank if initialized with `vct_kv_exporter`. Uses exact streamed dense VCT reads across all 4 backends so moving targets are never dropped.

### 3. `GroundingDecoder` (`memor/decoders/grounding.py`)
- Wraps `GroundingHead` (pure-PyTorch 12-layer ALiBi+GEGLU `JinaBertTextEncoder`, embedded `BertWordPieceTokenizer`, FP32 point/camera adaptors, and 4-layer dual-stream CA-only VCT decoder with 4 dedicated `GroundingLayerKVExporter` sites).
- Reconstructs grounding KV ephemerally from `memory.iter_memory_embeddings(...)` per call (all-layers, layer-by-layer, or chunk-streamed under `max_ephemeral_kv_bytes`) with zero persistent KV on `SceneMemory`, and runs without a `GeometryDecoder` whenever Memor-coordinate points are provided directly.

### 4. `NavigationDecoder` (`memor/decoders/navigation.py`)
- Wraps `NavigationHead` (1 shared `VCTKVExporter` + 4 CA-then-SA `VCTBlock` layers + FP32 velocity/goal/time/scale conditioning and pose-flow readouts).
- Projects `(K_nav, V_nav)` on the fly from `memory.iter_memory_embeddings(32_768)` and frees it in `finally:` unless `persist_kv=True` caches it via `memory.set_cached(...)` (invalidated on `extend()`, cleared by `nav.free_cache(memory)` or `memory.close()`).

---

## Coordinate Gauge, Precision & Weight-Folding Contracts

- **Default view-0 anchoring:** `GeometryDecoder.decode_poses` and `GeometryDecoder.decode` default to `relative_to_first_view=True`, left-multiplying by `inverse(c2w_0)` in FP32 via `GeometryDecoder`'s per-view pose cache on `memory`. Call `.to_memor_coordinate()` to bridge into Memor's internal metric coordinates used by `GroundingDecoder` and `NavigationDecoder`.
- **FP32 invariants:** residual streams, `LayerNorm` statistics, `LayerScale`, 2D RoPE angles, QK RMSNorm statistics, LSE merges, conditioning/text layers, and all physical prediction heads execute in IEEE FP32 with autocast disabled (including under `W8A16`).
- **Weight folding (`memor/models/folding.py`):** folds `LayerScale` gains and KV-exporter `LayerNorm` affines in FP32 on `Memor` (`model.fold_weights_()`) and independently on each decoder (`geometry.fold_weights_()`, `fold_track_decoder`, `fold_grounding_head`, `fold_navigation_decoder_weights`), always before `store_weights_in_compute_dtype_()` or `quantize_model_weights()`.

---

## Checkpoint Schema & Conversion

Standalone checkpoints remain 100% file-format compatible with zero weight duplication:

- `model.safetensors` (+ optional `config.json`): core 697-tensor (`linear`) or 819-tensor (`mogev2_conv`) checkpoint. `Memor.from_checkpoint` reads only `encoder.*` and `consolidator.*`; `GeometryDecoder.from_checkpoint` reads only `vct_kv_exporter.*`, `pointmap_decoder.*`, `pose_decoder.*`, and `scale_decoder.*` from the same file via `safe_open`. Any embedded task heads are loaded selectively by their respective decoder's `.from_checkpoint(...)`.
- Standalone head checkpoints exported by `scripts/convert_checkpoint.py`:
  - `--extract-track-head`: `track_head.safetensors` + `track_head_config.json`
  - `--extract-grounding-head` (+ `--grounding-vocab`): `grounding_head.safetensors` + `grounding_head_config.json`
  - `--navigation`: `navigation.safetensors` + `config.json`
