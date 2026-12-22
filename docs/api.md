# Memor Inference API

## Public Exports

Import directly from the top-level `memor` package:

- **Scene-Memory Builder & Runner:** `Memor`, `MemorInference`
- **Minimal Scene Memory & Protocol:** `SceneMemory`, `MemoryDecoder`
- **Decoupled Task Decoders:** `GeometryDecoder`, `TrackingDecoder`, `GroundingDecoder`, `NavigationDecoder`
- **Multi-Decoder Helpers (`memor/workflows.py`):** `track_points`, `ground_scene`, `navigate_scene`
- **Configuration:** `MemorConfig`, `TrackHeadConfig`, `GroundingConfig`, `NavigationConfig`, `InferenceConfig`, `AcceleratedConfig`, `SparseRoutingPolicy`, `PointmapHeadType`, `BackendMode`, `QuantizeMode`, `RoutingMode`, `CachePolicy`, `ResizePolicy`, `TrackFrameToken`, `TrackConditioningFrames`, `TrackConditioningCombine`, `TrackUVTarget`, `TrackCameraFrame`, `CameraEncodingType`, `CoordinateFrame`, `ScaleTargetMode`
- **Coordinate & Camera Helpers:** `look_at_camera_to_world`, `convert_camera_pose_frame`, `pose_matrix_to_7d`
- **Quantization:** `quantize_model_weights`, `has_w8a16_weights`, `QuantizedWeightReport`
- **Typed Predictions:** `ScalePrediction`, `PosePrediction`, `RelativePose`, `GeometryPrediction`, `TrackPrediction`, `GroundingPrediction`, `NavigationPrediction`
- **Image Loading:** `load_images`, `load_image_sequence`, `inference_size_hw`, `ImageSequence`, `ImageTransform`

Internal modules under `memor/models/` and `memor/engine/` (`ExactEagerMemoryBackend`, `ExactOptimizedMemoryBackend`, `AcceleratedMemoryBackend`, `SharedVCTMemoryBank`, `EmbeddingBank`, `ProjectedKVCache`) are implementation layers rather than a stable public API.

---

## Loading Images

```python
from pathlib import Path
from memor import load_image_sequence, load_images

# Tensor only: (V, 3, H, W) float32 RGB in [0, 1]
images = load_images(sorted(Path("frames").glob("*.jpg")), long_side=512)

# Tensor + per-frame EXIF & resize transforms:
seq = load_image_sequence(sorted(Path("frames").glob("*.jpg")), long_side=512, resize_policy="strict")
```

- Images are EXIF-transposed, converted to RGB, and resized via bicubic interpolation onto a shared patch-aligned `(H, W)` grid chosen from the first image via `inference_size_hw(height, width, long_side=512, patch_size=16)`.
- Under `resize_policy="strict"` (default), aspect ratios (`H / W`) across views must match the first view within 1%. Pass `resize_policy="stretch"` to stretch differing aspect ratios onto the first image's grid.
- `ImageTransform.source_to_inference` is a `3x3` float64 homogeneous matrix mapping **EXIF-oriented** source pixel centers to inference pixel centers. Left-multiply predicted intrinsics by `np.linalg.inv(transform.source_to_inference)` to express intrinsics on the oriented source grid.

---

## Loading `Memor` & Decoupled Decoders

`Memor` owns ONLY the scene-memory builder (`encoder` + `consolidator`). Every task decoder loads independently via its own `.from_checkpoint(...)` constructor (reading only its own key prefix via `safe_open`, with zero changes to existing `.safetensors` files and zero weight duplication):

```python
import torch
from memor import (
    GeometryDecoder,
    GroundingDecoder,
    Memor,
    MemorInference,
    NavigationDecoder,
    TrackingDecoder,
)

# Shared device / backend / precision options (plain dict or InferenceConfig):
opts = dict(
    device="cuda",
    backend="accelerated",
    compute_dtype=torch.bfloat16,
    fold_weights=True,
    store_weights_in_compute_dtype=True,
)

# 1. Pure scene-memory builder (loads only encoder.* and consolidator.* from "facebook/memor"):
model = Memor.from_pretrained(**opts)

# 2. Load any combination of task decoders independently with the same options:
#    Default weight package ships DPT (default) + linear; pass pointmap_head="linear" to select linear.
#    Each decoder also accepts a local directory (e.g. from `hf download facebook/memor --local-dir ./ckpt`)
#    or a direct `.safetensors` path via `.from_checkpoint(...)`.
geometry = GeometryDecoder.from_pretrained(**opts)
tracker  = TrackingDecoder.from_pretrained(**opts)
grounder = GroundingDecoder.from_pretrained(**opts)
nav      = NavigationDecoder.from_pretrained(**opts)

# Optional: release resident weights for an optional decoder and reload later from its checkpoint:
#   tracker.unload()  / tracker.reload()
#   grounder.unload() / grounder.reload()
#   nav.unload()      / nav.reload()

# Geometry-only convenience runner (loads Memor trunk + GeometryDecoder together):
runner = MemorInference.from_pretrained("facebook/memor", device="cuda")
```

Weight optimization and quantization flags:

- `fold_weights=True` folds encoder and AAT `LayerScale` gains and AAT `PackedKVExporter` LayerNorm affines in FP32 on `Memor` (and decoder LayerScale + KV-exporter norms on `GeometryDecoder`, `TrackingDecoder`, `GroundingDecoder`, and `NavigationDecoder`). Requires FP32 weights (folding pre-rounded BF16/FP16 checkpoints raises `ValueError`). All `accelerated*` backends also auto-fold FP32 weights on first use.
- `store_weights_in_compute_dtype=True` casts 2D transformer/exporter projection weights to `compute_dtype` (BF16/FP16), keeping all biases, norms, `LayerScale`, `patch_embed`, conditioning/text layers, and physical output heads in FP32.
- Pass the same `config=` (`InferenceConfig` or `dict`) or explicit `device=`, `backend=`, `quantize=`, `compute_dtype=`, `fold_weights=`, `store_weights_in_compute_dtype=` kwargs to `Memor.from_checkpoint(...)` and every decoder's `.from_checkpoint(...)` so no decoder ever depends on `Memor`.
- `quantize_model_weights(module)` / `has_w8a16_weights(module)` / `QuantizedWeightReport` work on `Memor` and on any compatible decoder (`geometry.quantize_w8a16_()`, `tracker.quantize_w8a16_()`, `grounder.quantize_w8a16_()`, `nav.quantize_w8a16_()`).

---

## Minimal `SceneMemory` & Public Readout Protocol

```python
with model.build_memory(images[:16], backend="auto", routing="auto") as memory:
    geom = geometry.decode(memory)

    # Optional lazy causal streaming (promotes 8-site AAT KV cache on first extend()):
    memory.extend(images[16:32])
    assert memory.has_causal_cache and memory.version == 1
    updated_geom = geometry.decode(memory)
```

Signature of `Memor.build_memory` and `MemorInference.build_memory`:

```python
build_memory(
    images: Tensor,
    *,
    config: InferenceConfig | None = None,
    backend: BackendMode | None = None,          # "auto" | "exact_optimized" | "exact_eager" | "accelerated" | "accelerated_w8a16_kv8"
    routing: RoutingMode | None = None,          # "auto" | "sparse" | "dense"
    compute_dtype: torch.dtype | None = None,
    embedding_dtype: torch.dtype | None = None,  # default torch.bfloat16
    host_residual_above_tokens: int | None = None,
    quantize: QuantizeMode | None = None,        # "auto" | "off" | "w8a16" | "kv_int8" | "w8a16_kv8"
) -> SceneMemory
```

`SceneMemory` is purely the scene-memory container and task-agnostic readout protocol:

- **Lifecycle & metadata:** `__enter__` / `__exit__`, idempotent `close()`, `extend(new_images)`, `num_views`, `image_hw`, `patch_grid_hw`, `tokens_per_view`, `patch_size`, `embed_dim`, `backend`, `has_causal_cache`, `version` (starts at `0`, increments on every `extend()`), `device`, `compute_dtype`, `is_closed`.
- **Consolidated AAT memory token readout (un-clobbered raw tokens across all 4 backends):**
  - `memory.total_memory_tokens: int` — total consolidated AAT memory tokens (`num_views * tokens_per_view`).
  - `memory.iter_memory_embeddings(chunk_tokens: int = 32_768) -> Iterator[tuple[Tensor, bool]]` — streams `(chunk, is_standardized=False)` slices of raw un-clobbered AAT tokens across all 4 backends without materializing the full bank in VRAM.
  - `memory.memory_tokens_slice(start_token: int, end_token: int) -> Tensor` (alias `raw_embeddings_slice`) — returns raw AAT tokens `[start_token:end_token]` on `memory.device`.
- **Archived encoder features:**
  - `memory.load_query_features(view_indices: Sequence[int]) -> Tensor` — archived encoder spatial patch features `(len(view_indices), C, H_p, W_p)`.
  - `memory.patch_means() -> Tensor` — lazy-cached `(V, C)` FP32 per-view encoder patch means.
  - `memory.cls_tokens: Tensor | None` — archived `(V, C)` FP32 encoder CLS tokens.
  - `memory.frame_summaries: Tensor` — `(V, C)` FP32 DINO `[patches, cls]` frame means.
- **Generic decoder cache on `SceneMemory`:**
  - `memory.get_cached(key, default=None)`
  - `memory.set_cached(key, value, *, clear_on_extend=True)` — epoch-scoped entries (`clear_on_extend=True`) clear automatically on `extend()`; persistent append-only entries (`clear_on_extend=False`, e.g. `GeometryDecoder`'s VCT bank) survive `extend()` for incremental append and call `.clear()` / release automatically on `memory.close()`.
  - `memory.clear_cached(key=None)`
- **Utilities & AAT cache control:**
  - `memory.resolve_view_indices(view_indices)` and `memory.resolve_chunk_views(chunk_views)` (includes adaptive tight-VRAM chunk capping).
  - `memory.resize_aat_cache(budget_bytes: int) -> int` and `memory.free_aat_cache() -> None`.
  - `memory.backend_stats() -> dict[str, Any]` — reports AAT/token stats (`backend`, `has_causal_cache`, `total_memory_tokens`, `aat_cache_capacity`, `aat_cache_bytes`, and on `accelerated*` also `quantize`, `uses_w8a16`, `folded_scales`, `used_host_residual`). VCT bank stats live on `geometry.vct_stats(memory)`.

---

## Writing a Custom Third-Party Decoder (`MemoryDecoder`)

Any external project can build a new downstream task on top of `memor` without touching `memor/` or introducing a circular dependency:

```python
import torch
import torch.nn as nn
from memor import MemoryDecoder, SceneMemory

class MyCustomSceneDecoder:
    def __init__(self, embed_dim: int = 4096) -> None:
        self.proj = nn.Linear(embed_dim, 64, bias=False).eval()

    @torch.no_grad()
    def decode(self, memory: SceneMemory) -> torch.Tensor:
        key = ("my_project.scene_summary", id(self))
        cached = memory.get_cached(key)
        if cached is not None:
            return cached
        chunks = [chunk.float() for chunk, _ in memory.iter_memory_embeddings(32_768)]
        pooled = torch.cat(chunks, dim=0).mean(dim=0)
        out = self.proj.to(memory.device)(pooled)
        memory.set_cached(key, out)  # invalidated automatically on memory.extend() & close()
        return out

assert isinstance(MyCustomSceneDecoder(), MemoryDecoder)
```

See `tests/test_external_custom_decoder.py` for complete examples of both epoch-cached and incremental private-KV external decoders across all 4 backends.

---

## Built-In Task Decoders (`memor/decoders/`)

Every decoder runs under `@torch.no_grad()`, returns FP32 tensors on `memory.device`, and provides `.to_numpy()` on its prediction dataclass with no `None` entries (`np.load(..., allow_pickle=False)` always succeeds).

### 1. `GeometryDecoder` (`memor/decoders/geometry.py`)

Owns `vct_kv_exporter`, `pointmap_decoder`, `pose_decoder`, and `scale_decoder`. On first decode against a `SceneMemory`, it lazily projects `memory`'s raw AAT tokens through `vct_kv_exporter` into its own VCT bank (exact materialized K/V on `exact_eager`, contiguous exact-dense `SharedVCTMemoryBank` or budgeted paged `ProjectedKVCache` on `exact_optimized`, and ASAP3R + optional KV-INT8 `SharedVCTMemoryBank` on `accelerated*`) and caches that bank on `memory` (`clear_on_extend=False`) for incremental append on `extend()`.

| Method | Signature | Returns |
|---|---|---|
| `decode_scale` / `scale` | `(memory)` | `ScalePrediction` / scalar FP32 `Tensor` `()` (read-through cached until `extend()`) |
| `decode_poses` | `(memory, view_indices=None, *, metric=True, relative_to_first_view=True, chunk_views=None)` | `PosePrediction` (per-view read-through cached until `extend()`) |
| `decode` | `(memory, view_indices=None, *, metric=True, relative_to_first_view=True, chunk_views=None, filter_edges=False, filter_sky=False, filter_consistency=False, ...)` | `GeometryPrediction` (`mask` is a computed boolean validity mask; `confidence` is populated when `filter_consistency=True`) |
| `first_view_to_memor` | `(memory, *, metric=True)` | Returns the `(4, 4)` FP32 c2w matrix mapping view-0 coordinates into Memor's internal world frame |
| `to_memor_coordinate` | `(memory, value, *, metric=True, relative_to_first_view=True)` | Converts `GeometryPrediction`, `PosePrediction`, `NavigationPrediction`, `(..., 3)` points, `(..., 4, 4)` SE(3) poses, or `(..., 7)` `[t, q_xyzw]` poses into Memor's internal metric coordinates |
| `from_memor_coordinate` | `(memory, value, *, metric=True, relative_to_first_view=True)` | Bidirectional inverse converting Memor internal metric points, `(..., 4, 4)`/`(..., 7)` poses, or predictions back into view-0 coordinates |
| `get_vct_bank` / `vct_kv_session` | `(memory)` / `(memory, *, category="geometry", view_indices=None)` | Returns the projected VCT bank or yields a `kv_read(query, softmax_scale)` callable for sibling decoders like `TrackingDecoder` |
| `vct_stats` / `free_cache` | `(memory)` | Returns VCT token/storage/read/KV-INT8 stats or frees this decoder's VCT bank + cached scale & poses from `memory` |

### 2. `TrackingDecoder` (`memor/decoders/tracking.py`) & `track_points` (`memor/workflows.py`)

- **Simple standalone decoder:** `TrackingDecoder` holds no reference to `GeometryDecoder`. Pass `kv_read=` (e.g. from `geometry.vct_kv_session(...)`) and `scale=` directly, or load from a combined checkpoint / pass `vct_kv_exporter=...` to run standalone.
- **Direct signature:** `tracker.decode(memory, query_points=None, *, source_view=0, target_views=None, camera_view="source", metric=True, scale=None, kv_read=None, chunk_views=None) -> TrackPrediction`.
- **Composed helper:** `track_points(memory, query_points=None, *, tracker, geometry, source_view=0, target_views=None, camera_view="source", metric=True, scale=None, chunk_views=None) -> TrackPrediction` shares `geometry`'s VCT KV bank and metric scale with zero duplicate VCT VRAM.
- **Dense vs. sparse queries:** `query_points=None` decodes `(T, H, W, ...)` for every pixel in `source_view`; `(K, 2)` `(u, v)` or `(K, 3)` `(src_view, u, v)` decodes only unique queried patches `(T, K, ...)`.

### 3. `GroundingDecoder` (`memor/decoders/grounding.py`) & `ground_scene` (`memor/workflows.py`)

- **Ephemeral KV reconstruction:** projects its 4 dedicated `GroundingLayerKVExporter` sites ephemerally from `memory.iter_memory_embeddings(...)` on each call and frees them before returning (automatically switching to layer-by-layer or chunk-streamed mode under `max_ephemeral_kv_bytes`).
- **Trained pose convention:** Memor's grounding head expects **OpenCV camera-to-world (`c2w`)** poses (`+X` right, `+Y` down, `+Z` forward) as `[tx, ty, tz, qx, qy, qz, qw]` (standardized unit `q_xyzw`) in **Memor's internal metric world frame** (`metric=True, relative_to_first_view=False`).
- **Direct signature:** `grounder.decode(memory, prompts, points, *, camera_pose=None, use_translation=True, point_batch_size=4096, prompt_batch_size=8, max_ephemeral_kv_bytes=None) -> GroundingPrediction` — pure Memor-coordinate `points` and optional `camera_pose`, zero `GeometryDecoder` reference.
- **Composed helper (`ground_scene`):** `ground_scene(memory, prompts, *, grounder, geometry, points=None, points_frame="first_view", view_indices=None, camera_index=None, camera_pose=None, camera_pose_frame="first_view", ...)` decodes scene points if omitted, resolves `camera_index` or converts any freespace OpenCV `c2w` pose (e.g. built with `look_at_camera_to_world(...)`) from view-0 metric coordinates into Memor coordinates via `geometry.to_memor_coordinate(...)`, and calls `grounder.decode(...)`.

### 4. `NavigationDecoder` (`memor/decoders/navigation.py`) & `navigate_scene` (`memor/workflows.py`)

- **On-the-fly or persistent KV (`persist_kv`):** defaults to `NavigationDecoder(..., persist_kv=False)`, projecting its single shared KV site once per `.decode(...)` call from `memory.iter_memory_embeddings(32_768)` and freeing it in `finally:`. Set `persist_kv=True` (on the decoder or per call) to cache `(K_nav, V_nav)` on `memory` until `memory.extend()`, `nav.free_cache(memory)`, or `memory.close()`.
- **Direct signature:** `nav.decode(memory, goal=None, *, memor_history_poses, scale=None, first_view_to_memor=None, goal_frame="memor", history_view_indices=None, capture_times=None, metric=True, history_poses=None, num_samples=None, steps=None, min_sigma=None, terminal_clean_projection=False, seed=None, persist_kv=None, ...) -> NavigationPrediction`.
- **Composed helper (`navigate_scene`):** `navigate_scene(memory, *, navigator, geometry, goal=None, goal_frame="memor", ...)` decodes `memor_history_poses`, metric `scale`, and `first_view_to_memor` from `geometry` and passes them cleanly to `navigator.decode(...)`.

---

## Geometry Conventions and Output Dataclasses

- **Axes:** OpenCV camera frame (`+X` right, `+Y` down, `+Z` forward).
- **Poses:** `camera_to_world` (`c2w`) SE(3) transforms mapping camera coordinates to world coordinates: `p_world = R @ p_camera + t`. Quaternions use scalar-last `(x, y, z, w)` order.
- **Relative poses:** `poses.relative(pairs)` computes analytical pairwise transforms `source_to_target = inverse(c2w_target) @ c2w_source` in FP32.
- **Intrinsics:** zero-skew pinhole `(V, 3, 3)` estimated from camera ray directions using integer pixel centers `(0..W-1, 0..H-1)`.
- **Metric scaling:** when `metric=True` (default), translations and 3D points are multiplied by `geometry.scale(memory)` (meters).

### Dataclass Fields & Derived Properties

- **`ScalePrediction`**: `scale: Tensor` `()` FP32 scalar.
- **`PosePrediction`**: `camera_to_world`, `translation`, `quaternion`, `scale`, `metric`, `relative_to_first_view`, `first_view_to_memor`; methods `.relative(pairs)`, `.to_memor_coordinate(...)`, `.to_numpy()`.
- **`RelativePose`**: `pairs`, `source_to_target`, `translation`, `quaternion`, `scale`, `metric`; `.to_numpy()`.
- **`GeometryPrediction`**: `camera_to_world`, `local_points`, `points`, `mask`, `scale`, `metric`, `relative_to_first_view`, `first_view_to_memor`; properties `.translation`, `.quaternion`, `.depth`, `.depth_along_ray`, `.ray_directions`, `.intrinsics`; methods `.to_memor_coordinate(...)`, `.to_numpy()`.
- **`TrackPrediction`**: `points`, `visibility`, optional `confidence`, `uv`, `displacement`, plus `target_views`, `camera_view`, `source_view`, `query_views`, `query_uv`, `scale`, `metric`; properties `.visible`, `.is_dense`; `.to_numpy()`.
- **`GroundingPrediction`**: `prompts`, `logits`, `scores`, `valid_mask`, `camera_index`, `camera_pose`; `.to_numpy()`.
- **`NavigationPrediction`**: `trajectories`, `timestamps`, `medoid_index`, `log_rms`, `scale`, `goal_frame`, `metric`, `history_view_indices`, `goal_memor`, `alignment`, `first_view_to_memor`, `current_camera_to_memor`; `.medoid_trajectory`, `.to_memor_coordinate(...)`, `.to_first_view_coordinate()`, `.to_numpy()`.

---

## `InferenceConfig` & `AcceleratedConfig` Reference

`InferenceConfig` is task-agnostic:

```python
import torch
from memor import AcceleratedConfig, InferenceConfig

cfg = InferenceConfig(
    backend="auto",                    # "auto" | "exact_optimized" | "exact_eager" | "accelerated" | "accelerated_w8a16_kv8"
    routing="auto",                    # "auto" | "sparse" | "dense"
    compute_dtype=None,                # None -> BF16 (or FP16) on CUDA/ROCm/XPU/MPS, FP32 on CPU
    embedding_dtype=torch.bfloat16,    # Raw AAT token storage dtype (8 KiB/token at C=4096; or float32 / float16)
    encode_chunk_views=32,             # encoder batch chunk size (exact_eager/exact_optimized)
    projection_chunk_views=16,         # bidirectional AAT Q/KV projection chunk size (exact_optimized)
    query_chunk_tokens=8192,           # query token chunk size for global/cached attention (exact_optimized)
    decode_chunk_views=32,             # decoder view chunk size (exact_eager/exact_optimized)
    aat_cache_bytes=None,              # causal AAT KV cache budget (None -> auto from free accelerator memory, 4 GiB on CPU; 0 -> on-the-fly)
    aat_cache_free_fraction=0.30,      # fraction of post-floor free accelerator memory for auto AAT cache sizing in (0, 1]
    vct_cache_bytes=None,              # GeometryDecoder VCT mode: None -> contiguous exact-dense SharedVCTMemoryBank; int >= 0 -> paged ProjectedKVCache
    cache_reserve_bytes=None,          # optional free accelerator memory reserve overriding auto AAT budget and selecting paged VCT cache
    cache_policy="reader_ewma",        # "lru" | "ewma" | "reader_ewma"
    half_life_steps=8.0,               # EWMA decay half-life in steps
    host_residual_above_tokens=None,   # offload bidirectional FP32 residual to pinned CPU RAM above N tokens (discrete GPUs)
    offload_query_features_to_cpu=True,# archive per-view encoder patch features on CPU (auto-disabled on Apple MPS unified memory)
    quantize="auto",                   # "auto" | "off" | "w8a16" | "kv_int8" | "w8a16_kv8"
    accelerated=None,                  # optional AcceleratedConfig overriding preset defaults
)
```

`BackendMode = Literal["auto", "exact_optimized", "exact_eager", "accelerated", "accelerated_w8a16_kv8"]` (`"auto"` resolves to `"accelerated"` on CUDA/ROCm/XPU/MPS and `"exact_eager"` on CPU). `QuantizeMode = Literal["auto", "off", "w8a16", "kv_int8", "w8a16_kv8"]` (`kv_int8` / `w8a16_kv8` require an `accelerated*` backend). Use `AcceleratedConfig.from_preset("accelerated" | "accelerated_w8a16_kv8", **overrides)` to tune ASAP3R budgets, chunk sizes, and host-residual thresholds.
