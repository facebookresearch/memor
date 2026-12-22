# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end Memor demo showcasing SceneMemory build, optional streaming, and decoding.

Encodes a folder of images into one ``SceneMemory`` via ``with runner.build_memory(...)``
(plus optional ``--stream-chunk N`` streaming via ``memory.extend()``) and demonstrates
``geometry.scale(memory)``, ``geometry.decode_poses(memory)``, and ``geometry.decode(memory)``
without re-consolidating the scene.

Writes ``geometry.npz``, ``poses.npz``, optional ``geometry.ply``, and ``summary.json``
into a new or empty output directory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from memor._device import default_device, device_synchronize
from memor.cli._arguments import (
    BACKEND_MODES,
    COMPUTE_DTYPES,
    EMBEDDING_DTYPES,
    QUANTIZE_MODES,
    RESIZE_POLICIES,
    ROUTING_MODES,
    build_inference_config,
    build_point_cloud_mask,
    empty_output_directory,
    gib_to_bytes,
    image_paths,
    load_runner,
    nonnegative_float,
    npz_payload,
    parse_compute_dtype,
    parse_embedding_dtype,
    patch_multiple,
    positive_int,
    unit_interval_float,
    validate_device,
)
from memor.inference import load_images
from memor.models.memor import DEFAULT_HUB_REPO_ID
from memor.utils.export import point_cloud, write_ply


def _sync_if_cuda(device: torch.device) -> None:
    device_synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_HUB_REPO_ID,
        type=str,
        help=(
            "Memor .safetensors file, local model directory, or Hugging Face repo ID "
            f"(default: {DEFAULT_HUB_REPO_ID})"
        ),
    )
    parser.add_argument(
        "--images",
        required=True,
        type=Path,
        help="image directory (sorted by name)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new or empty output directory",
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
        help="global AAT attention routing (default: auto)",
    )
    parser.add_argument(
        "--chunk-views",
        type=positive_int,
        help="override encode/projection/decode chunk size in views",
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
        "--cache-reserve-gib",
        type=nonnegative_float,
        default=None,
        help="optional free CUDA VRAM headroom in GiB for dynamic KV-cache budgeting",
    )
    parser.add_argument(
        "--no-metric",
        action="store_true",
        help="decode up-to-scale geometry instead of metric meters",
    )
    parser.add_argument(
        "--model-gauge",
        action="store_true",
        help="return poses/points in the model's native gauge instead of anchoring view 0",
    )
    parser.add_argument(
        "--long-side",
        type=patch_multiple,
        default=512,
        help="input long side (positive multiple of 16, default: 512)",
    )
    parser.add_argument(
        "--resize-policy",
        choices=RESIZE_POLICIES,
        default="strict",
        help="strict rejects mixed aspect ratios; stretch resizes to view 0",
    )
    parser.add_argument(
        "--filter-edges",
        action="store_true",
        help="mask depth/surface-normal discontinuity edges in GeometryPrediction.mask",
    )
    parser.add_argument(
        "--filter-sky",
        action="store_true",
        help="mask sky pixels using VGGT-Omega / LoopMap skyseg.onnx (requires onnxruntime)",
    )
    parser.add_argument(
        "--sky-model",
        type=Path,
        default=None,
        help="optional path to local skyseg.onnx (default: $MEMOR_SKYSEG_MODEL or HF Hub)",
    )
    parser.add_argument(
        "--filter-consistency",
        action="store_true",
        help="mask pixels using MapAnything-style multi-view depth consistency confidence",
    )
    parser.add_argument(
        "--consistency-percentile",
        type=float,
        default=10.0,
        help=(
            "bottom confidence percentile dropped per view when --filter-consistency is set "
            "(default: 10.0)"
        ),
    )
    parser.add_argument(
        "--consistency-threshold",
        type=unit_interval_float,
        default=None,
        help="optional explicit minimum consistency confidence in [0, 1] (overrides percentile)",
    )
    parser.add_argument(
        "--no-ply",
        action="store_true",
        help="skip writing geometry.ply",
    )
    parser.add_argument(
        "--device",
        default=default_device(),
        help="PyTorch device (default: best available accelerator, else cpu)",
    )
    args = parser.parse_args()

    try:
        validate_device(args.device)
        compute_dtype = parse_compute_dtype(args.compute_dtype)
        embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
        empty_output_directory(args.output)
        paths = image_paths(args.images)
        images = load_images(
            paths,
            long_side=args.long_side,
            resize_policy=args.resize_policy,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print(f"Loaded {len(paths)} images at {images.shape[-2]}x{images.shape[-1]}")

    metric = not args.no_metric
    relative_to_first_view = not args.model_gauge
    timings: dict[str, float] = {}
    try:
        inference_config = build_inference_config(
            backend=args.backend,
            quantize=args.quantize,
            routing=args.routing,
            compute_dtype=compute_dtype,
            embedding_dtype=embedding_dtype,
            chunk_views=args.chunk_views,
            cache_reserve_bytes=gib_to_bytes(args.cache_reserve_gib),
        )
        runner = load_runner(
            args.checkpoint,
            device=args.device,
            compute_dtype=compute_dtype,
            fold_weights=args.fold_weights,
            store_weights_in_compute_dtype=args.store_weights_in_compute_dtype,
            inference_config=inference_config,
            quantize=args.quantize,
        )
        device = runner.device
        initial_images = (
            images[: args.stream_chunk]
            if args.stream_chunk is not None and args.stream_chunk < images.shape[0]
            else images
        )

        t0 = time.perf_counter()
        with runner.build_memory(initial_images) as memory:
            _sync_if_cuda(device)
            timings["build_memory"] = time.perf_counter() - t0
            print(
                f"build_memory (backend={memory.backend}, quantize={args.quantize}, "
                f"{memory.num_views} views, {memory.tokens_per_view} tokens/view): "
                f"{timings['build_memory']:.3f} s"
            )

            if args.stream_chunk is not None and args.stream_chunk < images.shape[0]:
                t0 = time.perf_counter()
                extend_chunks = 0
                for start in range(args.stream_chunk, images.shape[0], args.stream_chunk):
                    memory.extend(images[start : start + args.stream_chunk])
                    extend_chunks += 1
                _sync_if_cuda(device)
                timings["extend"] = time.perf_counter() - t0
                print(
                    f"extend ({extend_chunks} chunk(s), total={memory.num_views} views, "
                    f"has_causal_cache={memory.has_causal_cache}): {timings['extend']:.3f} s"
                )

            resolved_backend = memory.backend
            has_causal_cache = memory.has_causal_cache
            geometry = runner.geometry_decoder

            t0 = time.perf_counter()
            scale_tensor = geometry.scale(memory)
            _sync_if_cuda(device)
            timings["scale"] = time.perf_counter() - t0
            scale_value = float(scale_tensor.detach().cpu().item())
            print(f"geometry.scale: {scale_value:.4f} ({timings['scale']:.3f} s)")

            t0 = time.perf_counter()
            poses_pred = geometry.decode_poses(
                memory,
                metric=metric,
                relative_to_first_view=relative_to_first_view,
                chunk_views=args.chunk_views,
            )
            _sync_if_cuda(device)
            timings["decode_poses"] = time.perf_counter() - t0
            print(
                f"geometry.decode_poses: {tuple(poses_pred.camera_to_world.shape)} "
                f"({timings['decode_poses']:.3f} s)"
            )

            t0 = time.perf_counter()
            geom_pred = geometry.decode(
                memory,
                metric=metric,
                relative_to_first_view=relative_to_first_view,
                chunk_views=args.chunk_views,
                filter_edges=args.filter_edges,
                filter_sky=args.filter_sky,
                sky_model_path=args.sky_model,
                filter_consistency=args.filter_consistency,
                consistency_percentile=args.consistency_percentile,
                consistency_threshold=args.consistency_threshold,
            )
            _sync_if_cuda(device)
            timings["decode_geometry"] = time.perf_counter() - t0
            print(
                f"geometry.decode: {tuple(geom_pred.points.shape)} "
                f"({timings['decode_geometry']:.3f} s)"
            )

            backend_stats = {**memory.backend_stats(), **geometry.vct_stats(memory)}
            geom_arrays = npz_payload(geom_pred.to_numpy())
            poses_arrays = npz_payload(poses_pred.to_numpy())
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    output = args.output
    try:
        empty_output_directory(output)
        output.mkdir(parents=True, exist_ok=True)

        image_array = images.numpy()
        names = [path.name for path in paths]
        files: list[str] = []

        np.savez_compressed(
            output / "geometry.npz",
            images=image_array,
            frames=np.array(names),
            **geom_arrays,
        )
        files.append("geometry.npz")

        np.savez_compressed(
            output / "poses.npz",
            frames=np.array(names),
            **poses_arrays,
        )
        files.append("poses.npz")

        num_points: int | None = None
        if not args.no_ply:
            keep_mask = build_point_cloud_mask(
                geom_arrays["points"],
                geom_arrays["camera_to_world"],
                geom_arrays["mask"],
            )
            pts, cols = point_cloud(geom_arrays["points"], image_array, mask=keep_mask)
            write_ply(output / "geometry.ply", pts, cols)
            files.append("geometry.ply")
            num_points = len(pts)
            print(f"Wrote {num_points} points -> {output / 'geometry.ply'}")

        uses_w8a16, uses_kv_int8 = inference_config.resolve_quantization(resolved_backend)
        summary = {
            "images": names,
            "resolution_hw": list(images.shape[-2:]),
            "backend": resolved_backend,
            "quantize": backend_stats.get("quantize", args.quantize),
            "uses_w8a16": backend_stats.get("uses_w8a16", uses_w8a16),
            "uses_kv_int8": backend_stats.get("uses_kv_int8", uses_kv_int8),
            "vct_storage_bytes": backend_stats.get("vct_storage_bytes"),
            "vct_reads": backend_stats.get("vct_reads"),
            "backend_stats": backend_stats,
            "routing": args.routing,
            "embedding_dtype": args.embedding_dtype,
            "stream_chunk": args.stream_chunk,
            "has_causal_cache": has_causal_cache,
            "metric": metric,
            "relative_to_first_view": relative_to_first_view,
            "scale": scale_value,
            "num_points": num_points,
            "timings_seconds": {key: round(val, 4) for key, val in timings.items()},
            "files": files,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved outputs to {output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
