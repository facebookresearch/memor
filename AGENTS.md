# Agent Guidelines for Memor

- Ask before pushing, opening PRs, commenting on GitHub, or creating local commits.
- Run CPU tests with `python -m pytest -m 'not cuda'`. Install `.[dev,colmap-test]` to include the `pycolmap` binary reader and `.[demo]` for the Gradio app and video loading.
- `ruff check --config ruff.toml` and `ruff format --check --config ruff.toml` are read-only; Ruff is pinned to `0.15.21` in `pyproject.toml` and `.pre-commit-config.yaml`.
- **Standalone invariant:** keep `memor/`, `scripts/`, `demo/`, and `pyproject.toml` free of external CUDA-extension or model-framework dependencies (`flash_attn`, `quack`, `hydra`, `omegaconf`, `transformers`, `tokenizers`). Core runtime dependencies are strictly `torch`, `numpy`, `pillow`, `safetensors`, `scipy`, and `huggingface_hub`.
- **Decoupled minimal-memory invariant:** `memor/memory.py` (`SceneMemory`) and `memor/models/memor.py` (`Memor`) must never import task decoders or bake in VCT projection. `Memor` builds scene memory (`encoder` + `consolidator` only); `SceneMemory` holds un-clobbered raw AAT memory token outputs, compact encoder view features, the lazy 8-site causal AAT cache, and the generic decoder cache (`get_cached` / `set_cached` / `clear_cached`). Every task decoder lives under `memor/decoders/` (or in an external downstream project) and owns its own projection and cache.

## Repository Layout

| Path | Contents |
|---|---|
| `memor/config.py` | Task-agnostic `InferenceConfig` (`backend`, `quantize`, `routing`, AAT/VCT cache tuning), `MemorConfig`, `TrackHeadConfig`, `GroundingConfig`, `NavigationConfig`, `SparseRoutingPolicy`, `AcceleratedConfig`, and config enums/literals |
| `memor/models/memor.py` | `Memor`: pure scene-memory builder (`encoder` + `consolidator` only), checkpoint/Hub loading (reads only `encoder.*` and `consolidator.*` via `safe_open`), `encode_views`, `build_memory`, and `reconstruct` convenience wrapper |
| `memor/models/encoder.py` | `DINOv3Encoder`: first 20 layers of DINOv3 ViT-7B/16 with special-first 2D axial RoPE |
| `memor/models/consolidator.py` | `SparseAAT` (16-layer local/global consolidator) and `PackedKVExporter` (8 independent AAT KV sites) |
| `memor/models/decoders.py` | Low-level `VCTKVExporter` (with `is_standardized` fast-path), `PointmapDecoder`, `PoseDecoder` (`CameraHead`), `ScaleDecoder`, and 4D `TrackDecoder` `nn.Module`s |
| `memor/models/grounding.py` | Low-level `GroundingHead` & `GroundingLayerKVExporter` `nn.Module`s |
| `memor/models/grounding_text.py` | Standalone pure-PyTorch `JinaBertTextEncoder` (ALiBi + GEGLU) and `BertWordPieceTokenizer` |
| `memor/models/navigation.py` | Low-level `NavigationHead` (alias `NavigationDecoder = NavigationHead`) 4-layer VCT temporal SE(3) pose-flow `nn.Module` and pure-PyTorch FP64 geometry helpers (`compute_history_velocity`, `align_history_poses`, `medoid_trajectory_index`, `nominal_capture_times`) |
| `memor/models/blocks.py` | Shared transformer blocks (`SelfAttentionBlock`, `VCTBlock`, `SwiGLU`, `LayerScale`, `ZeroCenteredHeadwiseRMSNorm`) |
| `memor/models/folding.py` | FP32 weight folding (`fold_model_weights`, `fold_vct_decoder_layer_scales`, `fold_vct_exporter_norm`, `fold_track_decoder`, `fold_grounding_head`, `fold_navigation_decoder_weights`) and compute-dtype weight storage (`cast_inference_weights`, `cast_navigation_decoder_weights`) |
| `memor/engine/` | Minimal AAT-only `SceneMemory` execution backends and quantization: `ExactEagerMemoryBackend` (`exact_eager.py`), `ExactOptimizedMemoryBackend` & un-clobbered raw `EmbeddingBank` + `ProjectedKVCache` (`exact_optimized.py`), `AcceleratedMemoryBackend` & reusable `SharedVCTMemoryBank` (`accelerated.py`, consumed by `GeometryDecoder`), and symmetric 8-bit quantization (`quantization.py`) |
| `memor/memory.py` | Minimal, task-agnostic `SceneMemory` container + public readout protocol (`total_memory_tokens`, `iter_memory_embeddings`, `memory_tokens_slice`, `load_query_features`, `patch_means`, `cls_tokens`, `frame_summaries`, `version`, `get_cached`/`set_cached`/`clear_cached`, `extend`, `close`, `backend_stats`, `resize_aat_cache`, `free_aat_cache`) and `build_scene_memory` |
| `memor/decoders/` | Standalone decoupled task decoders taking `memory: SceneMemory` with zero cross-decoder references: `MemoryDecoder` protocol (`base.py`), `GeometryDecoder` (`geometry.py`), `TrackingDecoder` (`tracking.py`), `GroundingDecoder` (`grounding.py`), and `NavigationDecoder` (`navigation.py`), plus all `*Prediction` dataclasses |
| `memor/workflows.py` | Concise external orchestration helpers composing `GeometryDecoder` with sibling decoders (`track_points`, `ground_scene`, `navigate_scene`) |
| `memor/inference.py` | EXIF-aware image loading (`load_images`, `load_image_sequence`) and `MemorInference` convenience runner pairing `Memor` + `GeometryDecoder` |
| `memor/kernels/` | Standalone Triton CUDA kernels + exact PyTorch CPU fallbacks (`rope.py`, `attention.py`, `sparse_attention.py`, `kv_projection.py` with on-the-fly FP32 standardization, `quantization.py` W8A16/KV-INT8, and `asap3r.py` resident-seeded ASAP3R VCT cross-attention) |
| `memor/utils/` | Geometry/SE(3) helpers, PLY export, COLMAP binary ZIP export (`write_colmap_zip`), depth/normal edge filter (`non_edge_masks`) |
| `memor/cli/` | Installed commands: `memor-infer`, `memor-demo`, `memor-export-colmap`, `memor-benchmark-memory` |
| `scripts/` | Training `.pth` -> standalone `.safetensors` converter (`convert_checkpoint.py`, supporting full trunks plus `--extract-track-head`, `--extract-grounding-head`, and `--navigation`), CLI wrappers, and `check_release.py` |
| `demo/` | Gradio web demo (`demo_gradio.py`), CLI demo wrapper (`demo.py`), and `demo/README.md` |
| `docs/` | API, architecture/model contracts, standalone kernels, installation, and release checks |
| `tests/` | pytest suite (including `tests/test_external_custom_decoder.py` demonstrating external extensibility) |

Checkpoints are single `.safetensors` state dicts paired with an optional `config.json` (shared cleanly by `Memor.from_pretrained` / `from_checkpoint` and `GeometryDecoder.from_pretrained` / `from_checkpoint` via `safe_open` with zero weight duplication), plus optional standalone task decoder checkpoints under `tracking/`, `grounding/`, and `navigation/` on Hugging Face Hub (`facebook/memor`, or local `model.safetensors` / legacy `track_head.safetensors`, `grounding_head.safetensors`, `navigation.safetensors`).

## Conventions

- Image sizes use `(height, width)` and are named `*_hw`. Pixel coordinates use `(x, y)` with integer pixel centers `(0..W-1, 0..H-1)`.
- Camera axes follow **OpenCV** (`+X` right, `+Y` down, `+Z` forward). Absolute poses are **camera-to-world (`c2w`)**: `p_world = R @ p_camera + t`. `GeometryDecoder.decode_poses` and `GeometryDecoder.decode` default to `relative_to_first_view=True` (anchoring scene frame `0` to identity, consistent across subset `view_indices` via `GeometryDecoder`'s read-through per-view pose cache on `memory`); pass `relative_to_first_view=False` for the model's native gauge, or call `.to_memor_coordinate()` when bridging into Memor's internal metric coordinates for `GroundingDecoder` and `NavigationDecoder`. Relative transforms `source -> target` are `inverse(c2w_target) @ c2w_source`. Quaternions use scalar-last `(x, y, z, w)` order.
- Residual streams, LayerNorms, RoPE angles, LSE reductions, and physical prediction heads (pointmaps, camera pose MLP with FP64 quaternion normalization, metric scale MLP, 4D track head, grounding readout, navigation readout) always run in IEEE FP32 with autocast disabled.
- Avoid device-to-host synchronization in CUDA hot paths (`.item()`, Python control flow on CUDA values) unless explicitly intended.
- Save `.npz` files without `None` values so `numpy.load(..., allow_pickle=False)` always succeeds cleanly.
