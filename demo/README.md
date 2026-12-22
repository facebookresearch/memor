# Memor Demos and CLI Tools

Usage guide for the interactive Gradio demo and the installed Memor command-line tools. All commands assume Memor is installed in your environment (see [docs/installation.md](../docs/installation.md)).

## Interactive web demo (Gradio)

Upload overlapping images or a video in the browser, build a `SceneMemory` in one bidirectional pass (or stream chunks via `memory.extend()`), decode metric 3D geometry via `GeometryDecoder.decode(memory)`, filter depth/surface-normal discontinuity edges (`memor.utils.edges.non_edge_masks`), inspect the 3D scene in Gradio's interactive GLB viewer, and download NPZ, PLY, or COLMAP binary archives.

```bash
python -m pip install -e ".[demo]"
python demo/demo_gradio.py --checkpoint model.safetensors \
    --backend accelerated --quantize auto --port 7860
```

Pass `--backend` (`auto`, `exact_optimized`, `exact_eager`, `accelerated`, `accelerated_w8a16_kv8`) and `--quantize` (`auto`, `off`, `w8a16`, `kv_int8`, `w8a16_kv8`) to set the startup defaults; both can also be adjusted from the **Consolidation & Decoding** panel in the UI.

On a remote GPU machine, forward the port (`ssh -L 7860:localhost:7860 <machine>`) and open `http://localhost:7860`.

## End-to-end scene memory demo (`memor-demo`)

`memor-demo` consolidates a folder of images into one `SceneMemory` via `with runner.build_memory(...) as memory:` (plus optional `--stream-chunk N` streaming via `memory.extend()`), queries `runner.geometry_decoder.scale(memory)`, `runner.geometry_decoder.decode_poses(memory)`, and `runner.geometry_decoder.decode(memory)`, and writes `geometry.npz`, `poses.npz`, `geometry.ply`, and `summary.json` into a new or empty directory:

```bash
# Single-pass bidirectional SceneMemory -> geometry.npz, poses.npz, geometry.ply, summary.json:
memor-demo --checkpoint model.safetensors --images frames/ --output out/

# Simulated online streaming (build on first 16 frames, then loop memory.extend() in chunks of 16):
memor-demo --checkpoint model.safetensors --images frames/ \
    --stream-chunk 16 --output out-stream/
```

## Flexible inference CLI (`memor-infer`)

Build a `SceneMemory` from an image directory or video file (video requires `opencv-python-headless`, included in `.[demo]`) and decode any target (`geometry`, `poses`, or `scale`):

```bash
# Full metric 3D geometry (anchored to view 0 by default) to NPZ and binary PLY:
memor-infer --checkpoint model.safetensors --images frames/ \
    --output scene.npz --ply scene.ply --filter-edges

# Poses only with streaming chunks, folded weights, and native model gauge:
memor-infer --checkpoint model.safetensors --images frames/ \
    --stream-chunk 16 --routing auto --decode poses \
    --model-gauge --fold-weights --output poses.npz

# Video input (every 10th frame) on CPU (auto-selects exact_eager backend):
memor-infer --checkpoint model.safetensors --images clip.mp4 --video-every 10 \
    --device cpu --output video.npz
```

Key flags shared across CLIs:

- `--backend auto|exact_optimized|exact_eager|accelerated|accelerated_w8a16_kv8` — `auto` picks `accelerated` on CUDA and `exact_eager` on CPU; `accelerated` (exact MoBA + resident-seeded ASAP3R VCT) and `accelerated_w8a16_kv8` (exact MoBA + tighter chunks, earlier pinned host residual, CPU `EmbeddingBank`, and default `w8a16_kv8`) select the single-GPU accelerated presets.
- `--quantize auto|off|w8a16|kv_int8|w8a16_kv8` — symmetric 8-bit quantization control (`auto` enables `w8a16_kv8` only for `accelerated_w8a16_kv8` and `off` otherwise; `w8a16` works on every backend, while `kv_int8` and `w8a16_kv8` require an `accelerated*` backend).
- `--stream-chunk N` — optional online-streaming simulation: builds on `images[:N]` then loops `memory.extend(images[i:i+N])`, lazily triggering the 8-site causal AAT KV cache on the first `extend()`.
- `--embedding-dtype bfloat16|float32|float16` — `EmbeddingBank` storage dtype for the `exact_optimized` and `accelerated*` backends (default: `bfloat16`, 8 KiB/token at `embed_dim=4096`).
- `--cache-reserve-gib FLOAT` — optional free CUDA VRAM headroom for dynamic KV-cache budgeting (`InferenceConfig.cache_reserve_bytes`).
- `--model-gauge` — opt-in flag setting `relative_to_first_view=False` to output poses and world points in the model's native coordinate gauge instead of anchoring view 0 to identity.

### NPZ and PLY output format

Load any saved NPZ with `numpy.load(path, allow_pickle=False)`. Every per-view array shares the same view order:

- `images`: float32 RGB `(V, 3, H, W)` in `[0, 1]` at inference resolution (`geometry` / `infer`)
- `frames`: Unicode string array of source image basenames (or `000000.png`, ... for video frames)
- `camera_to_world`: `(V, 4, 4)` float32 OpenCV camera-to-world poses (`+X` right, `+Y` down, `+Z` forward)
- `translation`: `(V, 3)` float32 camera positions; `quaternion`: `(V, 4)` float32 unit XYZW quaternions (`decode=poses`)
- `intrinsics`: `(V, 3, 3)` float32 pinhole intrinsics at inference resolution (integer pixel centers, `decode=geometry`)
- `local_points`: `(V, H, W, 3)` float32 camera-frame XYZ points (`decode=geometry`)
- `points`: `(V, H, W, 3)` float32 world-frame XYZ points (`decode=geometry`)
- `depth`: `(V, H, W)` float32 z-depth; `depth_along_ray`: `(V, H, W)` float32 Euclidean ray distance (`decode=geometry`)
- `ray_directions`: `(V, H, W, 3)` float32 unit camera-frame ray directions (`decode=geometry`)
- `mask`: `(V, H, W)` bool validity mask (`decode=geometry`; finite positive-depth pixels intersected with requested `--filter-edges`, `--filter-sky`, and `--filter-consistency` filters)
- `scale`: scalar float32 metric scale factor (omitted when `--no-metric` is set)
- `metric`: bool scalar; `relative_to_first_view`: bool scalar (`decode=geometry|poses`)

PLY files use binary little-endian XYZ + uint8 RGB and retain finite pixels passing the requested `GeometryDecoder.decode(...)` validity mask filters (`--filter-edges`, `--filter-sky`, `--filter-consistency`).

## COLMAP binary export (`memor-export-colmap`)

Export either a saved geometry `.npz` or reconstruct directly from images/video into a COLMAP binary ZIP archive (`sparse/0/{cameras,images,points3D,rigs,frames}.bin` and `images/frame_*.png`):

```bash
# Convert an existing geometry NPZ:
memor-export-colmap scene.npz scene.zip --max-points 100000

# Reconstruct and export directly in one command:
memor-export-colmap --checkpoint model.safetensors --images frames/ \
    --output scene.zip --backend exact_optimized --filter-edges --max-points 100000
```

- Intrinsics and 2D observations are shifted by `+0.5` pixels to COLMAP's pixel-center convention.
- `--max-points` is a global budget split as evenly across views as valid pixels allow (`--max-points 0` writes only cameras and images).

## Synthetic memory & latency benchmark (`memor-benchmark-memory`)

Measure pure bidirectional `build_memory()` vs streaming `--stream-chunk N` (`build_memory` + `extend` loop) and decode latency plus peak CUDA VRAM (or CPU RSS), `SceneMemory.backend_stats()` (`quantize`, `uses_w8a16`, `uses_kv_int8`), and `GeometryDecoder.vct_stats(memory)` (`vct_storage_bytes`, `vct_reads`) across view counts:

```bash
# Pure bidirectional benchmark on GPU with accelerated backend:
memor-benchmark-memory --checkpoint model.safetensors \
    --views 8 16 32 64 --height 384 --width 512 \
    --backend accelerated --quantize off

# Quantized lower-VRAM accelerated preset with JSON output:
memor-benchmark-memory --checkpoint model.safetensors \
    --views 32 64 --height 384 --width 512 \
    --backend accelerated_w8a16_kv8 --json

# Compare streaming extend() chunks and host residual offload (omit --checkpoint for synthetic weights):
memor-benchmark-memory --views 16 32 --height 384 --width 512 \
    --backend exact_optimized --stream-chunk 8 --cache-reserve-gib 4.0 \
    --host-residual-above-tokens 65536
```

## Compatibility wrappers

From a repository checkout or extracted source distribution, `python demo/demo.py`, `python scripts/infer.py`, `python scripts/export_colmap.py`, and `python scripts/benchmark_memory.py` forward directly to the corresponding installed commands.
