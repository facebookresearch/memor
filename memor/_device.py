# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-architecture PyTorch device capability and runtime helpers.

Supports NVIDIA CUDA (SM70+), AMD ROCm (HIP), Intel XPU, Apple Silicon MPS,
and CPU while keeping the NVIDIA SM80+ CUDA hot path unchanged.
"""

from __future__ import annotations

import contextlib
import platform
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F


def is_xpu_available() -> bool:
    """Return whether Intel XPU is compiled and has at least one device."""
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def is_mps_available() -> bool:
    """Return whether Apple Silicon MPS is available."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def default_device() -> str:
    """Pick the best available PyTorch device string."""
    if torch.cuda.is_available():
        return "cuda"
    if is_xpu_available():
        return "xpu"
    if is_mps_available():
        return "mps"
    return "cpu"


def is_rocm_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an AMD ROCm (HIP) GPU."""
    return (
        device is not None
        and device.type == "cuda"
        and getattr(torch.version, "hip", None) is not None
    )


def is_nvidia_cuda_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an NVIDIA CUDA GPU."""
    return (
        device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
    )


def is_xpu_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an Intel XPU GPU."""
    return device is not None and device.type == "xpu" and is_xpu_available()


def is_mps_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is an Apple Silicon MPS GPU."""
    return device is not None and device.type == "mps" and is_mps_available()


def is_accelerator_device(device: torch.device | None) -> bool:
    """Return whether ``device`` is a GPU/ML accelerator (CUDA/ROCm/XPU/MPS)."""
    return device is not None and device.type in ("cuda", "xpu", "mps")


def is_unified_memory_device(device: torch.device | None) -> bool:
    """Return whether host and device share unified physical RAM (Apple MPS)."""
    return device is not None and device.type == "mps"


def pin_memory_supported(device: torch.device | None) -> bool:
    """Return whether host page-locked pinning is beneficial for ``device``."""
    if device is None:
        return False
    if device.type == "cuda":
        return bool(torch.cuda.is_available())
    if device.type == "xpu":
        return is_xpu_available()
    return False


def device_supports_fp64(device: torch.device | None) -> bool:
    """Return whether ``device`` supports native IEEE ``float64`` tensors."""
    return device is None or device.type != "mps"


def fp64_device(device: torch.device) -> torch.device:
    """Return ``device`` if it supports FP64 natively, else CPU (for Apple MPS)."""
    return device if device_supports_fp64(device) else torch.device("cpu")


def to_fp64(tensor: torch.Tensor) -> torch.Tensor:
    """Cast ``tensor`` to IEEE ``float64`` on ``fp64_device(tensor.device)`` safely."""
    if device_supports_fp64(tensor.device):
        return tensor.to(dtype=torch.float64)
    return tensor.to(device="cpu").to(dtype=torch.float64)


def normalize_device(device: torch.device) -> torch.device:
    """Normalize an unindexed ``cuda``/``xpu`` device to its active index."""
    if device.type == "cuda" and device.index is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cuda", 0)
    if device.type == "xpu" and device.index is None:
        if is_xpu_available():
            return torch.device("xpu", torch.xpu.current_device())
        return torch.device("xpu", 0)
    return device


@contextlib.contextmanager
def device_context(device: torch.device) -> Iterator[None]:
    """Select ``device`` as the active accelerator context when supported."""
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            yield
        return
    if device.type == "xpu" and is_xpu_available():
        with torch.xpu.device(device):
            yield
        return
    yield


@lru_cache(maxsize=1)
def _probe_mps_bf16() -> bool:
    """Verify Apple Silicon MPS supports BF16 linear compute and autocast."""
    if not is_mps_available():
        return False
    try:
        if not torch.amp.autocast_mode.is_autocast_available("mps"):
            return False
        x = torch.zeros(2, 4, device="mps", dtype=torch.bfloat16)
        w = torch.zeros(4, 4, device="mps", dtype=torch.bfloat16)
        y = F.linear(x, w)
        return y.dtype == torch.bfloat16
    except Exception:
        return False


def device_supports_bf16(device: torch.device | None) -> bool:
    """Return whether ``device`` natively supports BF16 compute and autocast."""
    if device is None:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        if getattr(torch.version, "hip", None) is not None:
            return bool(torch.cuda.is_bf16_supported())
        return bool(torch.cuda.is_bf16_supported())
    if device.type == "xpu":
        if not is_xpu_available():
            return False
        fn = getattr(torch.xpu, "is_bf16_supported", None)
        return bool(fn()) if fn is not None else True
    if device.type == "mps":
        return _probe_mps_bf16()
    return False


def device_supports_fp16(device: torch.device | None) -> bool:
    """Return whether ``device`` supports fast FP16 compute and autocast."""
    if device is None:
        return False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False
        if getattr(torch.version, "hip", None) is not None:
            return True
        idx = torch.cuda.current_device() if device.index is None else device.index
        major, _ = torch.cuda.get_device_capability(idx)
        return major >= 7
    if device.type == "xpu":
        return is_xpu_available()
    if device.type == "mps":
        return is_mps_available()
    return False


def device_compute_dtype(device: torch.device | None) -> torch.dtype:
    """Select the default transformer compute dtype for ``device``."""
    if device is None or device.type == "cpu":
        return torch.float32
    if device_supports_bf16(device):
        return torch.bfloat16
    if device_supports_fp16(device):
        return torch.float16
    return torch.float32


def device_synchronize(device: torch.device | None = None) -> None:
    """Synchronize the active stream for ``device``."""
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif is_xpu_available():
            torch.xpu.synchronize()
        elif is_mps_available():
            torch.mps.synchronize()
        return
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and is_xpu_available():
        torch.xpu.synchronize(device)
    elif device.type == "mps" and is_mps_available():
        torch.mps.synchronize()


def device_empty_cache(device: torch.device | None = None) -> None:
    """Release cached allocator memory for ``device`` when supported."""
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if is_xpu_available():
            torch.xpu.empty_cache()
        if is_mps_available():
            torch.mps.empty_cache()
        return
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "xpu" and is_xpu_available():
        torch.xpu.empty_cache()
    elif device.type == "mps" and is_mps_available():
        torch.mps.empty_cache()


def device_free_memory_bytes(device: torch.device) -> tuple[int, int] | None:
    """Return ``(free_bytes, total_bytes)`` for ``device``, or ``None`` if unavailable."""
    try:
        if device.type == "cuda":
            free_b, total_b = torch.cuda.mem_get_info(device)
            return int(free_b), int(total_b)
        if device.type == "xpu" and is_xpu_available():
            mem_info = getattr(torch.xpu, "mem_get_info", None)
            if mem_info is not None:
                free_b, total_b = mem_info(device)
                return int(free_b), int(total_b)
        if device.type == "mps" and is_mps_available():
            rec_max = getattr(torch.mps, "recommended_max_memory", None)
            cur_alloc = getattr(torch.mps, "current_allocated_memory", None)
            if rec_max is not None and cur_alloc is not None:
                total_b = int(rec_max())
                used_b = int(cur_alloc())
                return max(0, total_b - used_b), total_b
    except (RuntimeError, OSError, AssertionError):
        return None
    return None


def device_memory_allocated(device: torch.device) -> int:
    """Return currently allocated device memory in bytes."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.memory_allocated(device))
    if device.type == "xpu" and is_xpu_available():
        return int(torch.xpu.memory_allocated(device))
    if device.type == "mps" and is_mps_available():
        fn = getattr(torch.mps, "current_allocated_memory", None)
        return int(fn()) if fn is not None else 0
    return 0


def device_max_memory_allocated(device: torch.device) -> int:
    """Return peak allocated device memory in bytes (or current on MPS)."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "xpu" and is_xpu_available():
        return int(torch.xpu.max_memory_allocated(device))
    if device.type == "mps" and is_mps_available():
        fn = getattr(torch.mps, "current_allocated_memory", None)
        return int(fn()) if fn is not None else 0
    return 0


def device_max_memory_reserved(device: torch.device) -> int:
    """Return peak reserved / driver-allocated device memory in bytes."""
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_reserved(device))
    if device.type == "xpu" and is_xpu_available():
        return int(torch.xpu.max_memory_reserved(device))
    if device.type == "mps" and is_mps_available():
        fn = getattr(torch.mps, "driver_allocated_memory", None)
        return int(fn()) if fn is not None else 0
    return 0


def device_reset_peak_memory_stats(device: torch.device) -> None:
    """Reset peak memory counters for ``device`` when supported."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "xpu" and is_xpu_available():
        reset_fn = getattr(torch.xpu, "reset_peak_memory_stats", None)
        if reset_fn is not None:
            reset_fn(device)


def device_name(device: torch.device) -> str:
    """Return a human-readable hardware name for ``device``."""
    if device.type == "cuda" and torch.cuda.is_available():
        return str(torch.cuda.get_device_name(device))
    if device.type == "xpu" and is_xpu_available():
        fn = getattr(torch.xpu, "get_device_name", None)
        return str(fn(device)) if fn is not None else "Intel XPU"
    if device.type == "mps":
        chip = platform.processor() or platform.machine()
        return f"Apple Silicon MPS ({chip})"
    return f"CPU ({platform.processor() or platform.machine()})"


def device_multiprocessor_count(device: torch.device) -> int:
    """Return SM / CU / Xe-core count for kernel split heuristics."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = torch.cuda.current_device() if device.index is None else device.index
        return int(torch.cuda.get_device_properties(idx).multi_processor_count)
    if device.type == "xpu" and is_xpu_available():
        idx = torch.xpu.current_device() if device.index is None else device.index
        props = torch.xpu.get_device_properties(idx)
        for attr in ("gpu_subslice_count", "max_compute_units", "multi_processor_count"):
            val = getattr(props, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return 64


def make_device_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a seeded ``torch.Generator`` on ``device`` (CPU fallback if unsupported)."""
    try:
        gen = torch.Generator(device=device)
    except (RuntimeError, NotImplementedError):
        gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


def oom_error_types() -> tuple[type[BaseException], ...]:
    """Return the tuple of PyTorch OOM exception classes for all backends."""
    types: list[type[BaseException]] = []
    oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom, type) and issubclass(oom, BaseException):
        types.append(oom)
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if isinstance(cuda_oom, type) and issubclass(cuda_oom, BaseException) and cuda_oom not in types:
        types.append(cuda_oom)
    return tuple(types) if types else (RuntimeError,)


def triton_num_stages(device: torch.device, nvidia_stages: int) -> int:
    """Keep NVIDIA software-pipelining stages verbatim; cap to <= 2 on ROCm/XPU."""
    if is_nvidia_cuda_device(device):
        return nvidia_stages
    return min(nvidia_stages, 2)


def resolve_triton_libdevice() -> Any:
    """Return the active Triton ``libdevice`` module (CUDA on NVIDIA, HIP on ROCm, else fallback).

    Returns ``triton.language.extra.cuda.libdevice`` verbatim on NVIDIA CUDA builds
    so generated PTX stays bit-for-bit identical, ``triton.language.extra.hip.libdevice``
    on AMD ROCm builds, and ``triton.language.extra.libdevice`` (or ``None``) otherwise.
    """
    if getattr(torch.version, "hip", None) is not None:
        try:
            from triton.language.extra.hip import libdevice as hip_libdevice

            return hip_libdevice
        except ImportError:
            pass
    else:
        try:
            from triton.language.extra.cuda import libdevice as cuda_libdevice

            return cuda_libdevice
        except ImportError:
            pass
    try:
        from triton.language.extra import libdevice as generic_libdevice

        return generic_libdevice
    except ImportError:
        return None
