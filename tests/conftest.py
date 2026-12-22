# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared pytest fixtures and helpers for the standalone Memor test suite."""

from __future__ import annotations

import importlib.util
import json
import types
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from memor import GeometryDecoder, Memor, MemorConfig

TINY_MEMOR_CONFIG = MemorConfig(
    embed_dim=64,
    num_heads=4,
    patch_size=16,
    mlp_ratio=3.0,
    encoder_depth=2,
    consolidator_depth=4,
    vct_depth=2,
    num_storage_tokens=4,
    qkv_bias=False,
    layer_scale_init=0.2,
    norm_eps=1e-5,
    qk_norm_eps=1e-6,
    rope_base=100.0,
    pose_query_downsample=2,
    pose_head_hidden_dim=32,
    pose_head_num_mlp_layers=2,
    scale_head_hidden_dim=32,
    scale_head_num_mlp_layers=2,
    sparse_block_size=16,
    sparse_topk=2,
    sparse_topk_above_views={8: 4},
    sparse_dense_below_views=4,
    sparse_dense_below_prefix_views=4,
)


def pytest_configure(config: pytest.Config) -> None:
    """Register hardware pytest markers."""
    config.addinivalue_line("markers", "cuda: tests requiring a CUDA GPU")


def load_convert_checkpoint_module() -> types.ModuleType:
    """Load ``scripts/convert_checkpoint.py`` directly by file path."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "convert_checkpoint.py"
    spec = importlib.util.spec_from_file_location("_memor_convert_checkpoint", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def skip_if_no_cuda(reason: str = "CUDA GPU is required") -> None:
    """Skip the current test cleanly when no CUDA device is available."""
    if not torch.cuda.is_available():
        pytest.skip(reason)


def make_tiny_config(**overrides: Any) -> MemorConfig:
    """Return a tiny MemorConfig with optional field overrides."""
    if not overrides:
        return TINY_MEMOR_CONFIG
    return replace(TINY_MEMOR_CONFIG, **overrides)


def _init_well_conditioned_backbone(model: Memor) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("kv_exporter.weight"):
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
            elif name.endswith("norm_weight"):
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif name.endswith(("norm_bias", "k_norm.weight", "q_norm.weight")):
                param.copy_(0.1 * torch.randn_like(param))
            elif name.endswith(".gamma"):
                param.copy_(0.2 + 0.05 * torch.randn_like(param))
            elif name.endswith(("cls_token", "storage_tokens")):
                param.copy_(0.1 * torch.randn_like(param))


def _init_well_conditioned_geometry(geometry: GeometryDecoder, cfg: MemorConfig) -> None:
    with torch.no_grad():
        for mod in (
            geometry.vct_kv_exporter,
            geometry.pointmap_decoder,
            geometry.pose_decoder,
            geometry.scale_decoder,
        ):
            for name, param in mod.named_parameters():
                if name.endswith("norm_y.weight"):
                    param.copy_(1.0 + 0.1 * torch.randn_like(param))
                elif name.endswith(("norm_y.bias", "k_norm.weight", "q_norm.weight")):
                    param.copy_(0.1 * torch.randn_like(param))
                elif name.endswith(".gamma"):
                    param.copy_(0.2 + 0.05 * torch.randn_like(param))
                elif name.endswith("scale_token"):
                    param.copy_(0.1 * torch.randn_like(param))

        # Keep pointmap z-depth reliably positive so ray directions and pinhole
        # intrinsics recovery are well-conditioned on synthetic test inputs.
        if isinstance(geometry.pointmap_decoder.head, torch.nn.Linear):
            p2 = cfg.patch_size * cfg.patch_size
            geometry.pointmap_decoder.head.bias[2 * p2 : 3 * p2].add_(2.5)
        else:
            pts_out = geometry.pointmap_decoder.head.sub_heads["points"].output_blocks[-1]
            assert isinstance(pts_out, torch.nn.Conv2d) and pts_out.bias is not None
            pts_out.bias[2].add_(2.5)

        # Give camera head non-trivial translation bias and unit-ish identity quat.
        cam_final = geometry.pose_decoder.camera_head.mlp[-1]
        assert isinstance(cam_final, torch.nn.Linear)
        cam_final.bias[:3].copy_(torch.tensor([0.2, -0.1, 0.3]))
        cam_final.bias[3:].copy_(torch.tensor([0.05, -0.05, 0.02, 1.0]))

        # Keep scale exponent well within a safe positive range.
        geometry.scale_decoder.mlp.output_proj.weight.mul_(0.1)
        geometry.scale_decoder.mlp.output_proj.bias.fill_(0.2)


def make_tiny_model_and_geometry(
    seed: int = 0,
    config: MemorConfig | None = None,
) -> tuple[Memor, GeometryDecoder]:
    """Build deterministic tiny ``(Memor, GeometryDecoder)`` pair with well-conditioned weights."""
    cfg = config or TINY_MEMOR_CONFIG
    torch.manual_seed(seed)
    model = Memor(cfg)
    _init_well_conditioned_backbone(model)
    geometry = GeometryDecoder.from_config(cfg)
    _init_well_conditioned_geometry(geometry, cfg)
    return (
        model.eval().requires_grad_(False),
        geometry.eval().requires_grad_(False),
    )


def make_tiny_model(seed: int = 0, config: MemorConfig | None = None) -> Memor:
    """Build a deterministic tiny Memor backbone with well-conditioned weights."""
    model, _ = make_tiny_model_and_geometry(seed=seed, config=config)
    return model


def make_tiny_geometry(seed: int = 0, config: MemorConfig | None = None) -> GeometryDecoder:
    """Build a deterministic tiny GeometryDecoder matching :func:`make_tiny_model` for ``seed``."""
    _, geometry = make_tiny_model_and_geometry(seed=seed, config=config)
    return geometry


def save_standalone_checkpoint(
    model: Memor,
    directory: Path,
    *,
    geometry: GeometryDecoder | None = None,
    extra_state: Mapping[str, torch.Tensor] | None = None,
    metadata: dict[str, str] | None = None,
    filename: str = "model.safetensors",
    write_config: bool = True,
) -> Path:
    """Write ``model`` (+ ``geometry`` and optional ``extra_state``) to ``directory / filename``."""
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / filename
    state_dict: dict[str, torch.Tensor] = {
        k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
    }
    if geometry is not None:
        for k, v in geometry.state_dict().items():
            state_dict[k] = v.detach().cpu().contiguous()
    if extra_state is not None:
        for k, v in extra_state.items():
            state_dict[k] = v.detach().cpu().contiguous()
    save_file(state_dict, str(weights_path), metadata=metadata)
    if write_config:
        payload = {
            "model_type": "memor",
            "architectures": ["Memor"],
            **model.config.to_dict(),
        }
        (directory / "config.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return weights_path


@pytest.fixture
def tiny_config() -> MemorConfig:
    return TINY_MEMOR_CONFIG


@pytest.fixture
def tiny_model_and_geometry() -> tuple[Memor, GeometryDecoder]:
    return make_tiny_model_and_geometry(seed=0)


@pytest.fixture
def tiny_model(tiny_model_and_geometry: tuple[Memor, GeometryDecoder]) -> Memor:
    return tiny_model_and_geometry[0]


@pytest.fixture
def tiny_geometry(tiny_model_and_geometry: tuple[Memor, GeometryDecoder]) -> GeometryDecoder:
    return tiny_model_and_geometry[1]


@pytest.fixture
def tiny_checkpoint_dir(
    tiny_model: Memor,
    tiny_geometry: GeometryDecoder,
    tmp_path: Path,
) -> Path:
    repo_dir = tmp_path / "tiny_memor_ckpt"
    save_standalone_checkpoint(tiny_model, repo_dir, geometry=tiny_geometry)
    return repo_dir


@pytest.fixture
def tiny_checkpoint_path(tiny_checkpoint_dir: Path) -> Path:
    return tiny_checkpoint_dir / "model.safetensors"
