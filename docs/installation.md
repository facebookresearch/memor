# Installation Guide

This standalone Memor package has **zero custom C++/CUDA-extension or external framework dependencies**—it installs cleanly with stock PyTorch (`torch`, `numpy`, `pillow`, `safetensors`, `scipy`, `huggingface_hub`) and does not require `flash_attn`, `quack`, `hydra`, `omegaconf`, `transformers`, or `tokenizers`. All CUDA kernels are written in pure Python using Triton (bundled with CUDA PyTorch wheels) with exact PyTorch CPU fallbacks.

## Standard Install

Requires Python >= 3.10 and a matching [PyTorch](https://pytorch.org/get-started/locally/) >= 2.4 build (NVIDIA CUDA, AMD ROCm, Intel XPU, Apple Silicon MPS, or CPU). PyTorch is not pinned in `pyproject.toml` so you can install the wheel matching your hardware platform.

```bash
conda create -n memor python=3.12 -y
conda activate memor
# Install PyTorch for your platform (https://pytorch.org/get-started/locally/), then:
python -m pip install .
```

### Multi-Platform Support

- **NVIDIA CUDA (SM70+):** Install a CUDA PyTorch build (`triton` is bundled on Linux). SM80+ GPUs run BF16 with Triton; SM70–75 GPUs run FP16 with Triton or the portable PyTorch fallback.
- **AMD ROCm (Linux):** Install a ROCm PyTorch build (`torch.version.hip` enabled, with Triton). All Triton kernels (2D RoPE, KV projection, W8A16/KV-INT8, MoBA block-sparse attention, and ASAP3R VCT cross-attention) run natively on ROCm using `triton.language.extra.hip.libdevice` and `num_stages <= 2` via `--device cuda` (PyTorch's ROCm device namespace), with automatic fallback to portable PyTorch when Triton is unavailable.
- **Intel XPU:** Install a PyTorch XPU build and pass `--device xpu` (or omit `--device` to auto-detect). Uses Triton when available and falls back cleanly to portable PyTorch otherwise.
- **Apple Silicon (macOS MPS):** Standard macOS PyTorch wheels enable `--device mps` automatically with BF16/FP16 compute, unified-memory policy (no host offload or `pin_memory`), portable vectorized PyTorch ASAP3R, W8A16 + KV-INT8 (`--backend accelerated_w8a16_kv8` fits the 7B trunk in ~7.7 GiB weights), and automatic IEEE FP64 precision for pose/navigation geometry across all four decoupled decoders (`GeometryDecoder`, `TrackingDecoder`, `GroundingDecoder`, `NavigationDecoder`).

To install from a prebuilt wheel:

```bash
python -m pip install ./dist/memor-*.whl
```

Core dependencies installed automatically: `torch>=2.4`, `numpy`, `pillow`, `safetensors`, `scipy`, and `huggingface_hub`. Installing the package registers four console commands: `memor-infer`, `memor-demo`, `memor-export-colmap`, and `memor-benchmark-memory`.

## Optional Extras

- **Gradio demo, 3D GLB export, and video loading:**
  ```bash
  python -m pip install -e ".[demo]"
  ```
  Installs `gradio>=5`, `trimesh`, and `opencv-python-headless`.
- **Development, linting, and COLMAP verification tests:**
  ```bash
  python -m pip install -e ".[dev,colmap-test]"
  python -m pytest -m "not cuda"
  ```
  Installs `pytest`, `pre-commit`, `ruff==0.15.21`, `trimesh`, and `pycolmap>=3.10`.

## CPU and Offline Use

- **CPU inference:** pass `--device cpu` to `memor-infer`, `memor-demo`, `memor-export-colmap`, or `memor-benchmark-memory` (or `device="cpu"` in Python). With the default `backend="auto"`, CPU automatically selects `ExactEagerMemoryBackend` (`backend="exact_eager"`) and CUDA selects `AcceleratedMemoryBackend` (`backend="accelerated"`). CPU installs of PyTorch do not require Triton; every kernel in `memor/kernels/` automatically executes its exact FP32 PyTorch implementation.
- **Offline wheelhouse:** build or download wheels on a connected host matching the target OS, Python version, and PyTorch build, then install offline:
  ```bash
  python -m pip install --no-index --find-links /path/to/wheelhouse memor
  ```
- **Offline checkpoints:** download the model directory (`model.safetensors` + `config.json`) ahead of time and pass the local path to `--checkpoint`, `Memor.from_checkpoint(...)`, or `MemorInference.from_pretrained(..., local_files_only=True)`.

See [docs/release.md](release.md) for sdist/wheel verification steps.
