# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark Memor build_memory(), extend(), and decode latency / peak memory.

Benchmarks pure bidirectional ``build_memory()`` or online streaming via
``--stream-chunk N`` (``build_memory(images[:N])`` followed by ``memory.extend()``
chunks) across
``--backend auto|exact_optimized|exact_eager|accelerated|accelerated_w8a16_kv8``,
``--quantize auto|off|w8a16|kv_int8|w8a16_kv8``, ``--embedding-dtype``,
``--routing``, ``--fold-weights``, ``--host-residual-above-tokens``, and view counts.

Reports peak allocated and reserved VRAM in GiB on CUDA or peak RSS in GiB on CPU,
along with ``SceneMemory.backend_stats()`` (quantization flags) and
``GeometryDecoder.vct_stats(memory)`` (``vct_storage_bytes`` and ``vct_reads``).
If ``--checkpoint`` is omitted, instantiates an uninitialized ``Memor(MemorConfig())``.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from typing import Any

import torch

from memor._device import (
    default_device,
    device_empty_cache,
    device_max_memory_allocated,
    device_max_memory_reserved,
    device_memory_allocated,
    device_reset_peak_memory_stats,
    device_synchronize,
    is_accelerator_device,
    oom_error_types,
)
from memor._device import device_name as get_device_name
from memor.cli._arguments import (
    BACKEND_MODES,
    COMPUTE_DTYPES,
    EMBEDDING_DTYPES,
    GIB,
    QUANTIZE_MODES,
    ROUTING_MODES,
    build_inference_config,
    gib_to_bytes,
    load_runner,
    nonnegative_float,
    nonnegative_int,
    optional_nonnegative_float,
    parse_compute_dtype,
    parse_embedding_dtype,
    patch_multiple,
    positive_int,
    validate_device,
)
from memor.config import ACCELERATED_BACKENDS, MemorConfig
from memor.decoders.geometry import GeometryDecoder
from memor.inference import MemorInference
from memor.memory import SceneMemory
from memor.models.memor import Memor


def _peak_rss_gib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    rss_bytes = usage if sys.platform == "darwin" else usage * 1024
    return rss_bytes / GIB


def _format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "-"
    if num_bytes >= GIB:
        return f"{num_bytes / GIB:.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.2f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _format_vct_reads(vct_reads: dict[str, int] | None) -> str:
    if not isinstance(vct_reads, dict):
        return "-"
    return f"{vct_reads.get('dense', 0)}/{vct_reads.get('asap3r', 0)}"


def _run_decode(
    geometry: GeometryDecoder,
    memory: SceneMemory,
    decode: str,
    *,
    chunk_views: int | None,
    relative_to_first_view: bool,
) -> Any:
    if decode == "none":
        return None
    if decode == "scale":
        return geometry.decode_scale(memory)
    if decode == "poses":
        return geometry.decode_poses(
            memory,
            relative_to_first_view=relative_to_first_view,
            chunk_views=chunk_views,
        )
    if decode == "geometry":
        return geometry.decode(
            memory,
            relative_to_first_view=relative_to_first_view,
            chunk_views=chunk_views,
        )
    raise ValueError(f"Unsupported decode mode: {decode!r}")


def _format_table(records: list[dict[str, Any]], *, is_cuda: bool) -> str:
    show_vct_stats = any(
        r.get("vct_storage_bytes") is not None or r.get("vct_reads") is not None for r in records
    )
    extra_headers: tuple[str, ...] = ("VCT Bank", "VCT Reads (D/A)") if show_vct_stats else ()

    if is_cuda:
        headers = (
            "Views",
            "Status",
            "Build (s)",
            "Decode (s)",
            "Total (s)",
            "Peak Alloc (GiB)",
            "Peak Rsrv (GiB)",
            *extra_headers,
        )
        rows = [
            (
                str(r["views"]),
                str(r["status"]),
                f"{r['build_seconds']:.3f}" if r["build_seconds"] is not None else "-",
                f"{r['decode_seconds']:.3f}" if r["decode_seconds"] is not None else "-",
                f"{r['total_seconds']:.3f}" if r["total_seconds"] is not None else "-",
                f"{r['peak_allocated_gib']:.2f}",
                f"{r['peak_reserved_gib']:.2f}",
                *(
                    (
                        _format_bytes(r.get("vct_storage_bytes")),
                        _format_vct_reads(r.get("vct_reads")),
                    )
                    if show_vct_stats
                    else ()
                ),
            )
            for r in records
        ]
    else:
        headers = (
            "Views",
            "Status",
            "Build (s)",
            "Decode (s)",
            "Total (s)",
            "Peak RSS (GiB)",
            *extra_headers,
        )
        rows = [
            (
                str(r["views"]),
                str(r["status"]),
                f"{r['build_seconds']:.3f}" if r["build_seconds"] is not None else "-",
                f"{r['decode_seconds']:.3f}" if r["decode_seconds"] is not None else "-",
                f"{r['total_seconds']:.3f}" if r["total_seconds"] is not None else "-",
                f"{r['peak_rss_gib']:.2f}",
                *(
                    (
                        _format_bytes(r.get("vct_storage_bytes")),
                        _format_vct_reads(r.get("vct_reads")),
                    )
                    if show_vct_stats
                    else ()
                ),
            )
            for r in records
        ]

    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    sep = " | ".join("-" * w for w in widths)
    lines = [
        " | ".join(h.rjust(w) for h, w in zip(headers, widths, strict=True)),
        sep,
    ]
    for row in rows:
        lines.append(" | ".join(cell.rjust(w) for cell, w in zip(row, widths, strict=True)))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="optional Memor .safetensors file, model dir, or Hub repo ID "
        "(default: fresh MemorConfig() weights)",
    )
    parser.add_argument(
        "--views",
        type=positive_int,
        nargs="+",
        default=[4, 8, 16],
        help="view counts to benchmark (default: 4 8 16)",
    )
    parser.add_argument(
        "--height",
        type=patch_multiple,
        default=384,
        help="synthetic image height, multiple of 16 (default: 384)",
    )
    parser.add_argument(
        "--width",
        type=patch_multiple,
        default=512,
        help="synthetic image width, multiple of 16 (default: 512)",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_MODES,
        default="auto",
        help=(
            "SceneMemory execution backend (auto selects accelerated on CUDA, "
            "exact_eager on CPU; accelerated* enables single-GPU accelerated presets)"
        ),
    )
    parser.add_argument(
        "--quantize",
        choices=QUANTIZE_MODES,
        default="auto",
        help=(
            "symmetric 8-bit weight/KV quantization mode (auto enables w8a16_kv8 on "
            "accelerated_w8a16_kv8, off otherwise)"
        ),
    )
    parser.add_argument(
        "--stream-chunk",
        type=positive_int,
        default=None,
        help="optional streaming chunk size N: build_memory(images[:N]) then loop memory.extend()",
    )
    parser.add_argument(
        "--routing",
        choices=ROUTING_MODES,
        default="auto",
        help="global AAT routing mode (default: auto)",
    )
    parser.add_argument(
        "--encode-chunk-views",
        type=positive_int,
        default=32,
        help="views per encoder chunk (default: 32)",
    )
    parser.add_argument(
        "--projection-chunk-views",
        type=positive_int,
        default=16,
        help="views per bidirectional AAT projection chunk (default: 16)",
    )
    parser.add_argument(
        "--query-chunk-tokens",
        type=positive_int,
        default=8192,
        help="query tokens per attention chunk (default: 8192)",
    )
    parser.add_argument(
        "--decode-chunk-views",
        type=positive_int,
        default=None,
        help=(
            "views per decoder chunk (default: backend preset, 32 for exact_eager/exact_optimized)"
        ),
    )
    parser.add_argument(
        "--fold-weights",
        action="store_true",
        help=(
            "fold encoder, AAT, and VCT decoder LayerScales plus KV exporter LayerNorm "
            "affines into FP32 weights"
        ),
    )
    parser.add_argument(
        "--store-weights-in-compute-dtype",
        action="store_true",
        help="store 2D transformer projection weights in compute dtype (BF16/FP16 on CUDA)",
    )
    parser.add_argument(
        "--compute-dtype",
        choices=COMPUTE_DTYPES,
        default="auto",
        help="compute dtype for transformer projections/attention (default: auto)",
    )
    parser.add_argument(
        "--embedding-dtype",
        choices=EMBEDDING_DTYPES,
        default="bfloat16",
        help="EmbeddingBank storage dtype for exact_optimized backend (default: bfloat16)",
    )
    parser.add_argument(
        "--host-residual-above-tokens",
        type=nonnegative_int,
        default=None,
        help="offload bidirectional AAT FP32 residual stream to pinned host RAM above N tokens",
    )
    parser.add_argument(
        "--aat-cache-gib",
        type=optional_nonnegative_float,
        default=None,
        help=(
            "causal AAT projected-KV cache budget in GiB, or 'auto' "
            "(default: auto from free CUDA VRAM, or 4 GiB on CPU)"
        ),
    )
    parser.add_argument(
        "--vct-cache-gib",
        type=optional_nonnegative_float,
        default=None,
        help=(
            "shared VCT projected-KV cache budget in GiB, or 'auto'/'none' "
            "(default: auto contiguous exact-dense bank on exact_optimized)"
        ),
    )
    parser.add_argument(
        "--cache-reserve-gib",
        type=nonnegative_float,
        default=None,
        help="optional free CUDA VRAM headroom in GiB for dynamic KV-cache budgeting",
    )
    parser.add_argument(
        "--decode",
        choices=("none", "geometry", "poses", "scale"),
        default="geometry",
        help="decode stage to time after memory build (default: geometry)",
    )
    parser.add_argument(
        "--model-gauge",
        action="store_true",
        help="decode in model native gauge instead of anchoring view 0",
    )
    parser.add_argument(
        "--warmup",
        type=nonnegative_int,
        default=1,
        help="number of warmup passes before timing (default: 1)",
    )
    parser.add_argument(
        "--device",
        default=default_device(),
        help="PyTorch device (default: best available accelerator, else cpu)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit one JSON object per view count instead of a formatted table",
    )
    args = parser.parse_args()

    try:
        validate_device(args.device)
        compute_dtype = parse_compute_dtype(args.compute_dtype)
        embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
        device = torch.device(args.device)
        is_accel = is_accelerator_device(device)
        inference_config = build_inference_config(
            backend=args.backend,
            quantize=args.quantize,
            routing=args.routing,
            compute_dtype=compute_dtype,
            embedding_dtype=embedding_dtype,
            encode_chunk_views=args.encode_chunk_views,
            projection_chunk_views=args.projection_chunk_views,
            query_chunk_tokens=args.query_chunk_tokens,
            decode_chunk_views=args.decode_chunk_views,
            host_residual_above_tokens=args.host_residual_above_tokens,
            aat_cache_bytes=gib_to_bytes(args.aat_cache_gib),
            vct_cache_bytes=gib_to_bytes(args.vct_cache_gib),
            cache_reserve_bytes=gib_to_bytes(args.cache_reserve_gib),
        )
        resolved_backend = inference_config.resolve_backend(device)
        uses_w8a16, uses_kv_int8 = inference_config.resolve_quantization(resolved_backend)
    except ValueError as error:
        parser.error(str(error))

    accel_cfg = (
        inference_config.resolve_accelerated_config(resolved_backend)
        if resolved_backend in ACCELERATED_BACKENDS
        else None
    )
    effective_decode_chunk_views = (
        args.decode_chunk_views
        if args.decode_chunk_views is not None
        else (
            accel_cfg.decode_chunk_views
            if accel_cfg is not None
            else inference_config.decode_chunk_views
        )
    )
    relative_to_first_view = not args.model_gauge

    if device.type == "cuda":
        torch.cuda.init()
    if is_accel:
        device_reset_peak_memory_stats(device)

    try:
        if args.checkpoint is not None:
            runner = load_runner(
                args.checkpoint,
                device=args.device,
                compute_dtype=compute_dtype,
                fold_weights=args.fold_weights,
                store_weights_in_compute_dtype=args.store_weights_in_compute_dtype,
                inference_config=inference_config,
                quantize=args.quantize,
            )
        else:
            bench_cfg = MemorConfig()
            model = Memor(bench_cfg).to(device).eval().requires_grad_(False)
            geom_dec = (
                GeometryDecoder.from_config(bench_cfg).to(device).eval().requires_grad_(False)
            )
            runner = MemorInference(
                model,
                geometry_decoder=geom_dec,
                inference_config=inference_config,
                fold_weights=args.fold_weights,
                store_weights_in_compute_dtype=args.store_weights_in_compute_dtype,
                quantize=args.quantize,
            )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    resolved_dtype = inference_config.resolve_compute_dtype(device)
    weights_gib = 0.0
    load_peak_gib = 0.0
    load_reserved_gib = 0.0
    device_name = get_device_name(device)
    if is_accel:
        device_synchronize(device)
        weights_gib = device_memory_allocated(device) / GIB
        load_peak_gib = device_max_memory_allocated(device) / GIB
        load_reserved_gib = device_max_memory_reserved(device) / GIB

    for _ in range(args.warmup):
        warmup_views = min(2, min(args.views))
        warmup_images = torch.rand(
            warmup_views, 3, args.height, args.width, dtype=torch.float32, device="cpu"
        )
        warm_stream = args.stream_chunk is not None and warmup_views > 1
        warm_init = warmup_images[:1] if warm_stream else warmup_images
        with runner.build_memory(warm_init) as warm_mem:
            if warm_stream:
                warm_mem.extend(warmup_images[1:])
            _run_decode(
                runner.geometry_decoder,
                warm_mem,
                args.decode,
                chunk_views=args.decode_chunk_views,
                relative_to_first_view=relative_to_first_view,
            )
        del warmup_images
        if is_accel:
            device_synchronize(device)

    cfg = runner.model.config
    if not args.json:
        dtype_label = str(resolved_dtype).removeprefix("torch.")
        stream_label = f"stream({args.stream_chunk})" if args.stream_chunk else "bidirectional"
        print(
            f"Memor benchmark | device={device_name} | backend={resolved_backend} | "
            f"quantize={args.quantize} (w8a16={uses_w8a16}, kv_int8={uses_kv_int8}) | "
            f"dtype={dtype_label} | emb={args.embedding_dtype} | res={args.height}x{args.width} | "
            f"schedule={stream_label} | routing={args.routing} | decode={args.decode}"
        )
        print(
            f"Model: dim={cfg.embed_dim}, heads={cfg.num_heads}, "
            f"depths=({cfg.encoder_depth}/{cfg.consolidator_depth}/{cfg.vct_depth}), "
            f"fold={args.fold_weights}, host_residual_above={args.host_residual_above_tokens}"
            + (
                f", cache_reserve={args.cache_reserve_gib:.2f} GiB"
                if args.cache_reserve_gib is not None
                else ""
            )
            + (f", weights={weights_gib:.2f} GiB" if is_accel else "")
        )

    records: list[dict[str, Any]] = []
    for num_views in args.views:
        gc.collect()
        if is_accel:
            device_empty_cache(device)
            device_reset_peak_memory_stats(device)

        images = torch.rand(
            num_views, 3, args.height, args.width, dtype=torch.float32, device="cpu"
        )
        record: dict[str, Any] = {
            "views": num_views,
            "size_hw": [args.height, args.width],
            "backend": resolved_backend,
            "quantize": args.quantize,
            "uses_w8a16": uses_w8a16,
            "uses_kv_int8": uses_kv_int8,
            "vct_storage_bytes": None,
            "vct_reads": None,
            "backend_stats": None,
            "stream_chunk": args.stream_chunk,
            "has_causal_cache": False,
            "routing": args.routing,
            "decode": args.decode,
            "device": device_name,
            "compute_dtype": str(resolved_dtype).removeprefix("torch."),
            "embedding_dtype": args.embedding_dtype,
            "fold_weights": args.fold_weights,
            "host_residual_above_tokens": args.host_residual_above_tokens,
            "aat_cache_gib": args.aat_cache_gib,
            "vct_cache_gib": args.vct_cache_gib,
            "cache_reserve_gib": args.cache_reserve_gib,
            "query_chunk_tokens": args.query_chunk_tokens,
            "projection_chunk_views": args.projection_chunk_views,
            "decode_chunk_views": effective_decode_chunk_views,
            "host_input_gib": round(num_views * 3 * args.height * args.width * 4 / GIB, 3),
            "build_seconds": None,
            "extend_seconds": None,
            "decode_seconds": None,
            "total_seconds": None,
            "status": "ok",
        }
        decoded = None
        try:
            initial_images = (
                images[: args.stream_chunk]
                if args.stream_chunk is not None and args.stream_chunk < num_views
                else images
            )
            t_start = time.perf_counter()
            with runner.build_memory(initial_images) as memory:
                if is_accel:
                    device_synchronize(device)
                t_init = time.perf_counter()
                if args.stream_chunk is not None and args.stream_chunk < num_views:
                    for start in range(args.stream_chunk, num_views, args.stream_chunk):
                        memory.extend(images[start : start + args.stream_chunk])
                    if is_accel:
                        device_synchronize(device)
                t_built = time.perf_counter()
                record["has_causal_cache"] = memory.has_causal_cache
                decoded = _run_decode(
                    runner.geometry_decoder,
                    memory,
                    args.decode,
                    chunk_views=args.decode_chunk_views,
                    relative_to_first_view=relative_to_first_view,
                )
                if is_accel:
                    device_synchronize(device)
                t_end = time.perf_counter()
                stats = memory.backend_stats()
                vct_stats = runner.geometry_decoder.vct_stats(memory)
                record["backend_stats"] = {**stats, **vct_stats}
                record["quantize"] = stats.get("quantize", args.quantize)
                record["uses_w8a16"] = stats.get("uses_w8a16", uses_w8a16)
                record["uses_kv_int8"] = stats.get("uses_kv_int8", uses_kv_int8)
                record["vct_storage_bytes"] = vct_stats.get("vct_storage_bytes")
                record["vct_reads"] = vct_stats.get("vct_reads")
            record["build_seconds"] = round(t_built - t_start, 4)
            record["extend_seconds"] = round(t_built - t_init, 4)
            record["decode_seconds"] = round(t_end - t_built, 4)
            record["total_seconds"] = round(t_end - t_start, 4)
        except oom_error_types():
            record["status"] = "OOM"

        if is_accel:
            record["weights_gib"] = round(weights_gib, 3)
            record["peak_allocated_gib"] = round(
                max(device_max_memory_allocated(device) / GIB, load_peak_gib), 3
            )
            record["peak_reserved_gib"] = round(
                max(device_max_memory_reserved(device) / GIB, load_reserved_gib), 3
            )
        else:
            record["peak_rss_gib"] = round(_peak_rss_gib(), 3)

        del decoded, images
        records.append(record)
        if args.json:
            print(json.dumps(record), flush=True)
        if record["status"] == "OOM":
            break

    if not args.json and records:
        print()
        print(_format_table(records, is_cuda=is_accel))


if __name__ == "__main__":
    main()
