<div align="center">

<img src="assets/logo.svg#gh-light-mode-only" width="360" alt="Memor">
<img src="assets/logo_dark.svg#gh-dark-mode-only" width="360" alt="Memor">

<h3>Scaling Flexible Memory Decoding for Spatial Intelligence</h3>

<a href="https://facebookresearch.github.io/memor/assets/memor_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://arxiv.org/abs/2612.38632"><img src="https://img.shields.io/badge/arXiv-2612.38632-b31b1b" alt="arXiv:2612.38632"></a>
<a href="https://facebookresearch.github.io/memor/"><img src="https://img.shields.io/badge/Project_Page-Memor-007ec6" alt="Project Page"></a>
<a href="https://huggingface.co/facebook/memor"><img src="https://img.shields.io/badge/Hugging_Face-Weights-orange" alt="Hugging Face Weights"></a>

<p>
  <a href="https://nik-v9.github.io/">Nikhil Keetha</a><sup>1,2</sup> &nbsp;
  <a href="https://infinity1096.github.io/">Yuchen Zhang</a><sup>1,2</sup> &nbsp;
  <a href="https://demuc.de/">Johannes Schönberger</a><sup>1</sup> &nbsp;
  <a href="https://www.linkedin.com/in/duncan-zauss/">Duncan Zauss</a><sup>1</sup> &nbsp;
  <a href="https://m.lopezantequera.com/">Manuel Lopez-Antequera</a><sup>1</sup>
  <br>
  <a href="https://meharkhurana03.github.io/">Mehar Khurana</a><sup>2</sup> &nbsp;
  <a href="https://www.linkedin.com/in/darshil-jariwala/">Darshil Jariwala</a><sup>2</sup> &nbsp;
  <a href="https://msjeon.me/">Minsik Jeon</a><sup>2</sup> &nbsp;
  <a href="https://thelowesttype.github.io/">Saksham Sharma</a><sup>2</sup> &nbsp;
  <a href="https://jaykarhade.github.io/">Jay Karhade</a><sup>2</sup> &nbsp;
  <a href="https://oasisartisan.github.io/">Omar Alama</a><sup>2</sup>
  <br>
  <a href="https://scholar.google.com/citations?user=f-4YHeMAAAAJ">Lorenzo Bertoni</a><sup>1</sup> &nbsp;
  <a href="https://lpanaf.github.io/">Linfei Pan</a><sup>1</sup> &nbsp;
  <a href="https://www.linkedin.com/in/kevin-sheridan-7552b9106/">Kevin Sheridan</a><sup>1</sup> &nbsp;
  <a href="https://kvuong2711.github.io/">Khiem Vuong</a><sup>1,2</sup> &nbsp;
  <a href="https://jensenzhou.com/research/">Jensen Zhou</a><sup>1</sup>
  <br>
  <a href="https://richardt.name/">Christian Richardt</a><sup>1</sup> &nbsp;
  <a href="https://phogzone.com/">Peter Hedman</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=484sccEAAAAJ">Samuel Rota Bulò</a><sup>1</sup> &nbsp;
  <a href="https://shubhtuls.github.io/">Shubham Tulsiani</a><sup>2</sup>
  <br>
  <a href="https://theairlab.org/team/sebastian/">Sebastian Scherer</a><sup>2</sup> &nbsp;
  <a href="https://theairlab.org/team/wenshan/">Wenshan Wang</a><sup>2</sup> &nbsp;
  <a href="https://www.cs.cmu.edu/~deva/">Deva Ramanan</a><sup>2</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=CxbDDRMAAAAJ">Peter Kontschieder</a><sup>1</sup>
</p>

<sup>1</sup>Meta &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University

</div>

<p align="center">
  <a href="https://facebookresearch.github.io/memor/">
    <img src="assets/teaser.jpg" width="100%" alt="Memor: One visual memory for many spatial tasks">
  </a>
  <br>
  <sub><b>One visual memory for many spatial tasks.</b> Explore interactive 3D reconstructions, 4D tracking, language grounding, navigation, and novel view synthesis on the <a href="https://facebookresearch.github.io/memor/">project website</a>.</sub>
</p>

---

**Build Scene Memory Once Offline or Online. Decode Any Task.**

Memor encodes RGB images into a shared set of scene memory tokens (**`SceneMemory`**), which can then be decoded by independent task heads (**`GeometryDecoder`**, **`TrackingDecoder`**, **`GroundingDecoder`**, **`NavigationDecoder`**, or your own custom decoder).

```python
from pathlib import Path
from memor import *

# Optional shared device/backend dict (works identically for the encoder and every decoder):
opts = dict(device="cuda", backend="accelerated")

# 1. Load the scene-memory encoder from Hugging Face Hub (defaults to "facebook/memor"):
model = Memor.from_pretrained(**opts)

# 2. Load each task decoder independently (default package ships DPT + linear; pass pointmap_head="linear" for linear):
geometry = GeometryDecoder.from_pretrained(**opts)
tracker  = TrackingDecoder.from_pretrained(**opts)
grounder = GroundingDecoder.from_pretrained(**opts)
nav      = NavigationDecoder.from_pretrained(**opts)

images = load_images(sorted(Path("frames").glob("*.jpg")))

# 3. Build scene memory once — then decode any task from it:
with model.build_memory(images[:16]) as memory:
    scale  = geometry.scale(memory)                                        # Metric scale ()
    poses  = geometry.decode_poses(memory)                                 # Camera-to-world SE(3)
    geom   = geometry.decode(memory)                                       # Dense 3D points, depth, K
    tracks = track_points(memory, [[128, 96], [256, 144]],                 # 4D point trajectories
                          tracker=tracker, geometry=geometry)
    path   = navigate_scene(memory, goal=[0.0, 0.0, 3.0],                  # Future SE(3) paths
                            navigator=nav, geometry=geometry)
    mask   = ground_scene(memory, "the red chair",                         # 3D language grounding
                          grounder=grounder, geometry=geometry,
                          points=geom, camera_index=0)

    # Stream more views into the same memory:
    memory.extend(images[16:32])
    updated_geom = geometry.decode(memory)
```

### Key Highlights

<p align="center">
  <img src="assets/architecture.webp" width="100%" alt="Memor architecture: Input Images -> Memory Backbone -> Memory Tokens -> Cross Attention Decoders -> Task Heads">
</p>

- **Images → Encoder → Memory → Many Tasks:** Input images are encoded once into a single set of `SceneMemory` tokens, which feeds multiple task decoders without re-encoding the scene.
- **Unified bidirectional and streaming inference with arbitrary chunking:** One checkpoint supports both bidirectional inference (`build_memory`) and causal streaming (`memory.extend`) with arbitrary chunk sizes (for example, 32 views followed by 16 views). Views within each chunk are permutation-invariant, natively supporting multi-camera rigs.
- **A 3D-grounded memory for new tasks:** Because decoders are separate from the memory representation, you can train your own task decoder on top of Memor's tokens, starting from a strong 3D geometry prior.

---

## 🚧 Roadmap (Alpha Release)

Memor v1.0 is an **alpha release**. Upcoming updates planned for this repository include:

- **Q1 2027 MIT release:** re-releasing the codebase under the MIT license.
- **Looping:** iterative memory refinement building on [LoopMap](https://github.com/facebookresearch/loopmap).
- **Model family & additional decoders:** a suite of checkpoints spanning the efficiency-vs-performance Pareto frontier (including compact models for edge deployment), alongside additional task decoders beyond the initial release set.
- **Training scripts:** training scripts for Memor and downstream task decoders.
- **Benchmarks:** evaluation suites for **TDX**, **Long-Context**, and **SLAM** benchmarks in this repository.

---

## Decoders

Each decoder takes a `SceneMemory` and produces its task output (see [docs/api.md](docs/api.md) for full signatures):

| Decoder | Query Input | Output |
|---|---|---|
| `GeometryDecoder` | None (optional `view_indices`) | Metric scale, camera-to-world SE(3) poses, dense 3D points, depth, validity mask, and pinhole intrinsics |
| `TrackingDecoder` | Query pixel coordinates (sparse `(x, y)` or dense grid) | 4D point trajectories across views, visibility, and confidence |
| `GroundingDecoder` | Text prompt(s), 3D query points, and optional camera pose (input view or arbitrary freespace pose) | Per-point grounding logits and `[0, 1]` scores |
| `NavigationDecoder` | 3D goal position (optional capture times / history poses) | Sampled future SE(3) trajectories and medoid trajectory |
| Custom decoder | Any task-specific query | Any user-defined prediction |

---

## Installation

Requires Python >= 3.10 and a matching [PyTorch](https://pytorch.org/get-started/locally/) >= 2.4 build (NVIDIA CUDA, AMD ROCm, Intel XPU, Apple Silicon MPS, or CPU):

```bash
conda create -n memor python=3.12 -y
conda activate memor
# Install PyTorch for your platform (CUDA, ROCm, XPU, macOS MPS, or CPU), then:
python -m pip install .
```

Optional extras:

- `python -m pip install -e ".[demo]"` — interactive Gradio web demo, GLB export (`trimesh`), and video loading (`opencv-python-headless`)
- `python -m pip install -e ".[dev,colmap-test]"` — test suite, Ruff (`0.15.21`), pre-commit, and `pycolmap` binary-reader verification

See [docs/installation.md](docs/installation.md) for wheel installs, CPU-only usage, and offline wheelhouses.

---

## Execution Backends

Select a backend via `backend=...` (or `--backend` in the CLI); `backend="auto"` uses `accelerated` on GPU/ML accelerators (CUDA, ROCm, XPU, MPS) and `exact_eager` on CPU:

| Backend | Precision | Summary |
|---|---|---|
| `exact_eager` | Exact (full precision) | Unchunked reference PyTorch implementation; matches `exact_optimized` numerically |
| `exact_optimized` | Exact (full precision) | Same exact values as `exact_eager`, with chunked execution and dynamic KV caching for lower memory |
| `accelerated` | Accelerated (sparse readout) | Default on GPUs; auto-folded weights with [ASAP3R](https://asap3r.github.io/)-style sparse readout for long sequences |
| `accelerated_w8a16_kv8` | Accelerated + 8-bit quantized | Adds `W8A16` weights and `KV-INT8` caches on top of `accelerated` for lower VRAM |

See [docs/kernels.md](docs/kernels.md) and [docs/api.md](docs/api.md) for the full backend/quantization matrix and platform details.

---

## CLI Tools & Demos

Installing Memor registers four console commands:

- **`memor-infer`** — build a `SceneMemory` from an image folder or video and decode `--decode geometry|poses|scale` via `GeometryDecoder` into `.npz` (and optional `.ply`), supporting `--backend`, `--quantize`, `--stream-chunk N`, `--routing`, `--embedding-dtype`, `--cache-reserve-gib`, `--model-gauge`, `--fold-weights`, and `--compute-dtype`.
- **`memor-demo`** — end-to-end demo running `with runner.build_memory(...) as memory:` (plus optional `--stream-chunk` calling `memory.extend()`), saving `geometry.npz`, `poses.npz`, `geometry.ply`, and `summary.json`.
- **`memor-export-colmap`** — convert a saved geometry `.npz` or reconstruct images directly into a COLMAP binary ZIP (`sparse/0/*.bin` + `images/`), supporting `--backend` and `--quantize`.
- **`memor-benchmark-memory`** — GPU/CPU peak memory and latency benchmark comparing bidirectional `build_memory()` vs streaming `--stream-chunk N` across backends, `--quantize`, and `--views`.
- **Interactive Gradio web demo:**
  ```bash
  python -m pip install -e ".[demo]"
  python demo/demo_gradio.py --backend accelerated --port 7860
  ```

See [demo/README.md](demo/README.md) for complete CLI examples, NPZ/PLY schemas, and COLMAP export details.

---

## Coordinate Conventions

All outputs are FP32 tensors on `memory.device` (`result.to_numpy()` exports pickle-free NumPy arrays). Camera coordinates follow **OpenCV axes** (`+X` right, `+Y` down, `+Z` forward), absolute poses are **camera-to-world (`c2w`)**, and metric geometry is in **meters**:

- `geometry.decode_poses(memory)` and `geometry.decode(memory)` anchor view `0` to identity by default (`relative_to_first_view=True`; pass `relative_to_first_view=False` for Memor's native gauge).
- `grounder.decode(memory, ...)` and `nav.decode(memory, ...)` operate in Memor's internal metric coordinate system; use `ground_scene(...)` / `navigate_scene(...)` for automatic coordinate handling, or convert explicitly with `geom.to_memor_coordinate()`, `geometry.to_memor_coordinate(memory, ...)`, `geometry.from_memor_coordinate(memory, ...)`, and `nav_pred.to_first_view_coordinate()`.

See [docs/api.md](docs/api.md) for the complete API reference, including checkpoint conversion (`scripts/convert_checkpoint.py`) and the `SceneMemory` readout protocol for writing custom decoders.

---

## Documentation

- [Inference API](docs/api.md) — `Memor`, `SceneMemory`, `MemoryDecoder`, all built-in decoders, `MemorInference`, quantization helpers, and `InferenceConfig`
- [Model Architecture & Contracts](docs/model.md) — model layout, memory backends, decoder caching, weight folding, and precision rules
- [Standalone Kernels](docs/kernels.md) — shipped Triton kernels, PyTorch fallbacks, supported platforms, and design trade-offs
- [Installation](docs/installation.md) — environment setup, extras, CPU/offline use
- [Release Checks](docs/release.md) — sdist/wheel verification and standalone metadata checks

---

## License

Memor is currently licensed under the FAIR Noncommercial Research License (see [LICENSE](LICENSE)), which governs both this codebase and the Memor v1.0 model weights. We plan to re-license the codebase under the **MIT license** in Q1 2027 (model weights will remain under the FAIR Noncommercial Research License).

## Citation

If you find Memor useful in your research, please cite:

```bibtex
@article{keetha2026memor,
  title   = {{Memor}: Scaling Flexible Memory Decoding for Spatial Intelligence},
  author  = {Nikhil Keetha and Yuchen Zhang and Johannes Sch{\"o}nberger and Duncan Zauss
             and Manuel Lopez-Antequera and Mehar Khurana and Darshil Jariwala and Minsik Jeon
             and Saksham Sharma and Jay Karhade and Omar Alama and Lorenzo Bertoni
             and Linfei Pan and Kevin Sheridan and Khiem Vuong and Jensen Zhou
             and Christian Richardt and Peter Hedman and Samuel Rota Bul{\`o}
             and Shubham Tulsiani and Sebastian Scherer and Wenshan Wang
             and Deva Ramanan and Peter Kontschieder},
  journal = {arXiv preprint arXiv:2612.38632},
  year    = {2026},
  eprint  = {2612.38632},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi     = {10.48550/arXiv.2612.38632},
  url     = {https://arxiv.org/abs/2612.38632}
}
```

Memor builds on [MapAnything](https://github.com/facebookresearch/map-anything), [DINOv2](https://github.com/facebookresearch/dinov2), and [DINOv3](https://github.com/facebookresearch/dinov3), and uses VGGT's sky segmentation (`JianyuanWang/skyseg`, MIT) for optional sky filtering:

```bibtex
@inproceedings{keetha2026mapanything,
  title     = {{MapAnything}: Universal Feed-Forward Metric {3D} Reconstruction},
  author    = {Nikhil Keetha and Norman M{\"u}ller and Johannes Sch{\"o}nberger and Lorenzo Porzi
               and Yuchen Zhang and Tobias Fischer and Arno Knapitsch and Duncan Zauss
               and Ethan Weber and Nelson Antunes and Jonathon Luiten
               and Manuel Lopez-Antequera and Samuel Rota Bul{\`o} and Christian Richardt
               and Deva Ramanan and Sebastian Scherer and Peter Kontschieder},
  booktitle = {3DV},
  year      = {2026}
}
```
