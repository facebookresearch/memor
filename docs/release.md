# Release Checks

These checks verify packaging integrity without requiring a GPU or pretrained weights. Run them in a clean environment with a CPU PyTorch build:

```bash
python -m pip install '.[dev,colmap-test]' build
ruff check --config ruff.toml memor demo scripts tests
ruff format --check --config ruff.toml memor demo scripts tests
python -m pytest -m 'not cuda'
rm -rf dist
python -m build
python scripts/check_release.py dist
python -m pip install --force-reinstall --no-deps dist/*.whl
```

Verify the installed console entry points from outside the repository checkout (for example, `cd /tmp`):

```bash
memor-infer --help
memor-demo --help
memor-export-colmap --help
memor-benchmark-memory --help
```

Extract the built source distribution into a temporary directory and verify that `pytest` collects the test suite cleanly:

```bash
tar -xf dist/memor-*.tar.gz -C /tmp
cd /tmp/memor-*
python -m pytest -q --collect-only tests
```

## What `scripts/check_release.py` Verifies

1. **Archive completeness:** the sdist includes `README.md`, `LICENSE`, `AGENTS.md`, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `pyproject.toml`, `pytest.ini`, `ruff.toml`, `.pre-commit-config.yaml`, `demo/`, `docs/`, `scripts/` (including `convert_checkpoint.py`), `tests/`, and all `memor/` modules; the wheel includes all `memor/` package modules (including `memor/models/`, `memor/decoders/`, `memor/engine/` with `exact_eager.py`, `exact_optimized.py`, `accelerated.py`, and `quantization.py`, `memor/kernels/` with `rope.py`, `attention.py`, `sparse_attention.py`, `kv_projection.py`, `quantization.py`, and `asap3r.py`, `memor/utils/`, and `memor/cli/`), `entry_points.txt`, and `licenses/LICENSE`.
2. **Metadata accuracy:** wheel `Version` matches `memor/_version.py`, `License-File` is `LICENSE`, `License-Expression` is `LicenseRef-FAIR-Noncommercial-Research`, and `console_scripts` exactly match `memor-infer`, `memor-demo`, `memor-export-colmap`, and `memor-benchmark-memory`.
3. **Standalone purity:** wheel `Requires-Dist` core metadata is strictly restricted to `torch`, `numpy`, `pillow`, `safetensors`, `scipy`, and `huggingface-hub` (zero references to `flash-attn`, `quack`, `hydra`, `hydra-core`, `omegaconf`, `transformers`, or `tokenizers`), and AST inspection of every `.py` file inside the wheel confirms only minimal standalone imports are used.
