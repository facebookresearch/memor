# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify the standalone release has zero external CUDA-extension or framework dependencies.

Summary of tests in this file:
- test_static_ast_standalone_imports: parses every Python file under ``memor/``
  (including ``memor/decoders/``, ``memor/engine/``, ``memor/kernels/``, and
  ``memor/models/``) and ``scripts/`` via AST and proves every top-level import
  belongs to the minimal standalone allowlist (no ``flash_attn``, ``quack``,
  ``hydra``, ``omegaconf``, ``transformers``, ``tokenizers``, or unapproved
  third-party packages), and verifies ``memor/memory.py`` and
  ``memor/models/memor.py`` never import task decoders.
- test_runtime_meta_path_blocker_in_process: blocks disallowed external modules
  via ``sys.meta_path`` while importing all decoupled decoders and task heads,
  building ``SceneMemory`` under ``exact_eager`` and ``exact_optimized``,
  extending with ``extend()``, and decoding scale, poses, and geometry.
- test_runtime_meta_path_blocker_fresh_subprocess: verifies the exact backends
  in a fresh Python subprocess with the import blocker installed before
  ``import memor``.
- test_runtime_meta_path_blocker_fresh_subprocess_accelerated_backends: verifies
  ``accelerated`` and ``accelerated_w8a16_kv8`` in a fresh Python subprocess.
"""

from __future__ import annotations

import ast
import importlib.abc
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

FORBIDDEN_TOP_LEVEL = frozenset(
    {
        "flash_attn",
        "quack",
        "hydra",
        "omegaconf",
        "transformers",
        "tokenizers",
    }
)
ALLOWED_TOP_LEVEL = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "PIL",
        "cutlass",
        "cv2",
        "gradio",
        "huggingface_hub",
        "memor",
        "numpy",
        "onnxruntime",
        "safetensors",
        "scipy",
        "torch",
        "trimesh",
        "triton",
    }
)
REPO_ROOT = Path(__file__).resolve().parents[1]


def _root_module(name: str) -> str:
    return name.split(".", 1)[0]


def _find_disallowed_imports_in_file(path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, module_name)`` for any disallowed import in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _root_module(alias.name)
                if root in FORBIDDEN_TOP_LEVEL or root not in ALLOWED_TOP_LEVEL:
                    violations.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                root = _root_module(node.module)
                if root in FORBIDDEN_TOP_LEVEL or root not in ALLOWED_TOP_LEVEL:
                    violations.append((node.lineno, node.module))
        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in ("__import__", "import_module") and node.args:
                arg = node.args[0]
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and (
                        _root_module(arg.value) in FORBIDDEN_TOP_LEVEL
                        or _root_module(arg.value) not in ALLOWED_TOP_LEVEL
                    )
                ):
                    violations.append((node.lineno, arg.value))
    return violations


class _ForbiddenImportBlocker(importlib.abc.MetaPathFinder):
    """Import hook that raises ``ImportError`` on any disallowed top-level package."""

    def __init__(self, forbidden: frozenset[str]) -> None:
        self.forbidden = forbidden

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        if _root_module(fullname) in self.forbidden:
            raise ImportError(
                f"Blocked disallowed external dependency import in standalone Memor: {fullname!r}"
            )
        return None


def test_static_ast_standalone_imports() -> None:
    """Every ``.py`` file under ``memor/`` and ``scripts/`` uses only standalone dependencies."""
    py_files: list[Path] = []
    for folder in ("memor", "scripts"):
        root = REPO_ROOT / folder
        if root.is_dir():
            py_files.extend(sorted(root.rglob("*.py")))

    assert py_files, f"Expected Python files under {REPO_ROOT / 'memor'}"
    rel_paths = {p.relative_to(REPO_ROOT).as_posix() for p in py_files}
    for required in (
        "memor/decoders/__init__.py",
        "memor/decoders/base.py",
        "memor/decoders/geometry.py",
        "memor/decoders/grounding.py",
        "memor/decoders/navigation.py",
        "memor/decoders/tracking.py",
        "memor/engine/__init__.py",
        "memor/engine/accelerated.py",
        "memor/engine/exact_eager.py",
        "memor/engine/exact_optimized.py",
        "memor/engine/quantization.py",
        "memor/kernels/__init__.py",
        "memor/kernels/_moba_radix_selector.py",
        "memor/kernels/asap3r.py",
        "memor/kernels/attention.py",
        "memor/kernels/kv_projection.py",
        "memor/kernels/quantization.py",
        "memor/kernels/rope.py",
        "memor/kernels/sparse_attention.py",
        "memor/models/grounding.py",
        "memor/models/grounding_text.py",
        "memor/models/navigation.py",
    ):
        assert required in rel_paths, f"Expected {required} to be scanned by AST check."

    # Enforce minimal decoupled architecture: memory.py & models/memor.py never import decoders.
    for minimal_rel in ("memor/memory.py", "memor/models/memor.py"):
        tree = ast.parse(
            (REPO_ROOT / minimal_rel).read_text(encoding="utf-8"), filename=minimal_rel
        )
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith(
                    (
                        "memor.models.decoders",
                        "memor.models.grounding",
                        "memor.models.navigation",
                    )
                )
            ):
                raise AssertionError(
                    f"{minimal_rel}:{node.lineno} must not import task head {node.module}"
                )

    all_violations: list[str] = []
    for file_path in py_files:
        for lineno, mod_name in _find_disallowed_imports_in_file(file_path):
            rel = file_path.relative_to(REPO_ROOT)
            all_violations.append(f"{rel}:{lineno}: imports {mod_name!r}")

    assert not all_violations, "Found disallowed imports:\n" + "\n".join(all_violations)


def test_runtime_meta_path_blocker_in_process() -> None:
    """Both exact backends run build_memory, extend, and decoupled decoders cleanly."""
    from tests.conftest import make_tiny_model_and_geometry

    blocker = _ForbiddenImportBlocker(FORBIDDEN_TOP_LEVEL)
    sys.meta_path.insert(0, blocker)
    try:
        for pkg in sorted(FORBIDDEN_TOP_LEVEL):
            if pkg not in sys.modules:
                with pytest.raises(ImportError, match="Blocked disallowed external dependency"):
                    __import__(pkg)

        from memor.decoders import (
            GeometryDecoder,
            GroundingDecoder,
            MemoryDecoder,
            NavigationDecoder,
            TrackingDecoder,
        )
        from memor.models import (
            GroundingHead,
            NavigationHead,
            TrackDecoder,
        )

        for head_cls in (TrackDecoder, GroundingHead, NavigationHead):
            assert issubclass(head_cls, torch.nn.Module)
        for dec_cls in (
            GeometryDecoder,
            TrackingDecoder,
            GroundingDecoder,
            NavigationDecoder,
        ):
            assert hasattr(dec_cls, "decode")
        assert MemoryDecoder is not None

        model, geometry = make_tiny_model_and_geometry(seed=11)
        assert isinstance(geometry, MemoryDecoder)
        gen = torch.Generator().manual_seed(11)
        images = torch.rand(4, 3, 32, 32, generator=gen)

        for backend in ("exact_eager", "exact_optimized"):
            with model.build_memory(images[:2], backend=backend, routing="dense") as mem:
                assert mem.backend == backend
                assert mem.has_causal_cache is False
                scale_pred = geometry.decode_scale(mem)
                assert scale_pred.scale is geometry.scale(mem) and scale_pred.scale.item() > 0.0
                poses = geometry.decode_poses(mem)
                assert poses.camera_to_world.shape == (2, 4, 4)
                assert poses.relative([(0, 1)]).source_to_target.shape == (1, 4, 4)
                geom = geometry.decode(mem)
                assert geom.points.shape == (2, 32, 32, 3)

                mem.extend(images[2:])
                assert mem.has_causal_cache is True
                poses_ext = geometry.decode_poses(mem)
                assert poses_ext.camera_to_world.shape == (4, 4, 4)
                assert poses_ext.relative([(0, 1), (2, 3)]).source_to_target.shape == (2, 4, 4)
                geom_ext = geometry.decode(mem)
                assert geom_ext.points.shape == (4, 32, 32, 3)
            assert mem.is_closed is True
    finally:
        sys.meta_path.remove(blocker)


def test_runtime_meta_path_blocker_fresh_subprocess() -> None:
    """A clean Python process with external deps blocked before import runs both exact backends."""
    script = """
import importlib.abc
import sys

FORBIDDEN = frozenset(
    {
        "flash_attn",
        "quack",
        "hydra",
        "omegaconf",
        "transformers",
        "tokenizers",
    }
)

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in FORBIDDEN:
            raise ImportError(f"Blocked forbidden import: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())

import torch
import memor
from memor import (
    GeometryDecoder,
    GeometryPrediction,
    GroundingDecoder,
    Memor,
    MemorConfig,
    MemorInference,
    NavigationDecoder,
    TrackingDecoder,
)
from memor.models import (
    GroundingHead,
    NavigationHead,
    TrackDecoder,
)

for head_cls in (TrackDecoder, GroundingHead, NavigationHead):
    assert issubclass(head_cls, torch.nn.Module)
for dec_cls in (
    GeometryDecoder,
    TrackingDecoder,
    GroundingDecoder,
    NavigationDecoder,
):
    assert hasattr(dec_cls, "decode")

cfg = MemorConfig(
    embed_dim=64,
    num_heads=4,
    patch_size=16,
    encoder_depth=1,
    consolidator_depth=2,
    vct_depth=1,
    pose_query_downsample=2,
    pose_head_hidden_dim=32,
    scale_head_hidden_dim=32,
    sparse_block_size=16,
    sparse_topk=2,
    sparse_dense_below_views=1,
    sparse_dense_below_prefix_views=1,
)
torch.manual_seed(0)
model = Memor(cfg).eval()
geometry = GeometryDecoder.from_config(cfg).eval()
with torch.no_grad():
    torch.nn.init.normal_(model.consolidator.kv_exporter.weight, std=0.05)
    p2 = cfg.patch_size * cfg.patch_size
    geometry.pointmap_decoder.head.bias[2 * p2 : 3 * p2].add_(2.0)

runner = MemorInference(model, geometry_decoder=geometry, device="cpu")
images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(1))

for backend in ("exact_eager", "exact_optimized"):
    with runner.build_memory(images[:2], backend=backend) as mem:
        assert mem.backend == backend
        assert not mem.has_causal_cache
        s = geometry.decode_scale(mem)
        p = geometry.decode_poses(mem)
        rp = p.relative([(0, 1)])
        g = geometry.decode(mem)
        assert s.scale is geometry.scale(mem) and s.scale.ndim == 0 and torch.isfinite(s.scale)
        assert p.camera_to_world.shape == (2, 4, 4)
        assert rp.source_to_target.shape == (1, 4, 4)
        assert isinstance(g, GeometryPrediction) and g.points.shape == (2, 32, 32, 3)

        mem.extend(images[2:])
        assert mem.has_causal_cache
        g2 = geometry.decode(mem)
        assert g2.points.shape == (4, 32, 32, 3)
        assert g2.depth.shape == (4, 32, 32)
    assert mem.is_closed

recon = runner.reconstruct(images)
assert isinstance(recon, GeometryPrediction) and recon.points.shape == (4, 32, 32, 3)

loaded_forbidden = [m for m in sys.modules if m.split(".", 1)[0] in FORBIDDEN]
assert not loaded_forbidden, f"Forbidden modules loaded: {loaded_forbidden}"
print("OK")
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip().endswith("OK")


def test_runtime_meta_path_blocker_fresh_subprocess_accelerated_backends() -> None:
    """Clean subprocess with external deps blocked runs both accelerated backends."""
    script = """
import importlib.abc
import sys

FORBIDDEN = frozenset(
    {
        "flash_attn",
        "quack",
        "hydra",
        "omegaconf",
        "transformers",
        "tokenizers",
    }
)

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in FORBIDDEN:
            raise ImportError(f"Blocked forbidden import: {fullname}")
        return None

sys.meta_path.insert(0, Blocker())

import torch
import memor
from memor import (
    GeometryDecoder,
    GeometryPrediction,
    Memor,
    MemorConfig,
    MemorInference,
    has_w8a16_weights,
)

cfg = MemorConfig(
    embed_dim=64,
    num_heads=4,
    patch_size=16,
    encoder_depth=1,
    consolidator_depth=2,
    vct_depth=1,
    pose_query_downsample=2,
    pose_head_hidden_dim=32,
    scale_head_hidden_dim=32,
    sparse_block_size=16,
    sparse_topk=2,
    sparse_dense_below_views=1,
    sparse_dense_below_prefix_views=1,
)

def make_pair():
    torch.manual_seed(0)
    m = Memor(cfg).eval()
    g = GeometryDecoder.from_config(cfg).eval()
    with torch.no_grad():
        torch.nn.init.normal_(m.consolidator.kv_exporter.weight, std=0.05)
        p2 = cfg.patch_size * cfg.patch_size
        g.pointmap_decoder.head.bias[2 * p2 : 3 * p2].add_(2.0)
    return m, g

images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(2))

for backend in ("accelerated", "accelerated_w8a16_kv8"):
    model, geometry = make_pair()
    runner = MemorInference(model, geometry_decoder=geometry, device="cpu")
    with runner.build_memory(images[:2], backend=backend) as mem:
        assert mem.backend == backend
        assert not mem.has_causal_cache
        assert has_w8a16_weights(model) is (backend == "accelerated_w8a16_kv8")

        s = geometry.decode_scale(mem)
        p = geometry.decode_poses(mem)
        rp = p.relative([(0, 1)])
        g = geometry.decode(mem)
        assert s.scale is geometry.scale(mem) and s.scale.ndim == 0 and torch.isfinite(s.scale)
        assert p.camera_to_world.shape == (2, 4, 4)
        assert rp.source_to_target.shape == (1, 4, 4)
        assert isinstance(g, GeometryPrediction) and g.points.shape == (2, 32, 32, 3)

        mem.extend(images[2:])
        assert mem.has_causal_cache
        p2 = geometry.decode_poses(mem)
        g2 = geometry.decode(mem)
        assert p2.camera_to_world.shape == (4, 4, 4)
        assert g2.points.shape == (4, 32, 32, 3)
        assert g2.depth.shape == (4, 32, 32)
        assert torch.isfinite(g2.points).all()
    assert mem.is_closed

loaded_forbidden = [m for m in sys.modules if m.split(".", 1)[0] in FORBIDDEN]
assert not loaded_forbidden, f"Forbidden modules loaded: {loaded_forbidden}"
print("OK")
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip().endswith("OK")
