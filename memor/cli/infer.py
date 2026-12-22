# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build a Memor SceneMemory from images or video and decode geometric outputs.

    memor-infer --checkpoint model.safetensors \\
        --images frames/ --output scene.npz [--ply scene.ply]

Runs bidirectional consolidation via ``build_memory()`` by default, or simulates
online streaming with ``--stream-chunk N`` (building on ``images[:N]`` and
calling ``memory.extend()`` on each subsequent chunk). Supports backend
selection (``--backend auto|exact_optimized|exact_eager|accelerated|accelerated_w8a16_kv8``),
orthogonal quantization (``--quantize auto|off|w8a16|kv_int8|w8a16_kv8``),
sparse MoBA routing (``--routing``), and modular decoding via
``--decode geometry|poses|scale``.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from memor._device import default_device
from memor.cli._arguments import (
    BACKEND_MODES,
    COMPUTE_DTYPES,
    DECODE_TARGETS,
    EMBEDDING_DTYPES,
    POINTMAP_HEAD_CHOICES,
    QUANTIZE_MODES,
    RESIZE_POLICIES,
    ROUTING_MODES,
    build_inference_config,
    build_point_cloud_mask,
    gib_to_bytes,
    image_paths,
    load_runner,
    nonnegative_float,
    npz_payload,
    output_file,
    parse_compute_dtype,
    parse_embedding_dtype,
    patch_multiple,
    positive_int,
    unit_interval_float,
    validate_device,
    video_frames,
)
from memor.decoders.geometry import GeometryDecoder
from memor.inference import load_images
from memor.memory import SceneMemory
from memor.models.memor import DEFAULT_HUB_REPO_ID
from memor.utils.export import point_cloud, write_ply


def _decode_target(
    geometry: GeometryDecoder,
    memory: SceneMemory,
    target: str,
    *,
    metric: bool,
    relative_to_first_view: bool,
    chunk_views: int | None,
    filter_edges: bool = False,
    filter_sky: bool = False,
    sky_model_path: Path | None = None,
    filter_consistency: bool = False,
    consistency_percentile: float = 10.0,
    consistency_threshold: float | None = None,
) -> Any:
    if target == "scale":
        return geometry.decode_scale(memory)
    if target == "poses":
        return geometry.decode_poses(
            memory,
            metric=metric,
            relative_to_first_view=relative_to_first_view,
            chunk_views=chunk_views,
        )
    if target == "geometry":
        return geometry.decode(
            memory,
            metric=metric,
            relative_to_first_view=relative_to_first_view,
            chunk_views=chunk_views,
            filter_edges=filter_edges,
            filter_sky=filter_sky,
            sky_model_path=sky_model_path,
            filter_consistency=filter_consistency,
            consistency_percentile=consistency_percentile,
            consistency_threshold=consistency_threshold,
        )
    raise ValueError(f"Unsupported decode target: {target!r}")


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
        help="image directory or video file (video requires opencv-python-headless)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="output .npz path",
    )
    parser.add_argument(
        "--ply",
        type=Path,
        help="also write a binary colored PLY point cloud (requires --decode geometry)",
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
        "--decode",
        choices=DECODE_TARGETS,
        default="geometry",
        help="SceneMemory decode target (default: geometry)",
    )
    parser.add_argument(
        "--pointmap-head",
        choices=POINTMAP_HEAD_CHOICES,
        default="auto",
        help=(
            "pointmap head to load from the checkpoint "
            "(default: auto -> dpt if present, else linear)"
        ),
    )
    parser.add_argument(
        "--no-metric",
        action="store_true",
        help="return up-to-scale predictions without multiplying by decoded metric scale",
    )
    parser.add_argument(
        "--model-gauge",
        action="store_true",
        help="return poses/points in the model's native gauge instead of anchoring view 0",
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
        "--video-every",
        type=positive_int,
        default=10,
        help="keep every n-th video frame (default: 10)",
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
        "--device",
        default=default_device(),
        help="PyTorch device (default: best available accelerator, else cpu)",
    )
    args = parser.parse_args()

    source = args.images
    output = args.output
    try:
        validate_device(args.device)
        compute_dtype = parse_compute_dtype(args.compute_dtype)
        embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
        if args.ply and args.decode != "geometry":
            raise ValueError(f"--ply requires --decode geometry, got --decode {args.decode}")
        if not output.name or output.is_dir():
            raise ValueError(f"output is not a regular file: {output}")
        if not output.suffix:
            output = output.with_suffix(".npz")
        elif output.suffix.lower() != ".npz":
            raise ValueError("--output must end in .npz (or omit the extension)")
        if not source.is_dir() and not source.is_file():
            raise ValueError(f"image directory or video file not found: {source}")
        output_file(output)
        if args.ply:
            output_file(args.ply)
        destinations = [output, *([args.ply] if args.ply else [])]
        resolved = {path.resolve() for path in destinations}
        if len(resolved) != len(destinations):
            raise ValueError("--output and --ply must be different files")
        protected = {source.resolve()}
        ckpt_path = Path(args.checkpoint).expanduser()
        if ckpt_path.exists():
            protected.add(ckpt_path.resolve())
        if resolved & protected:
            raise ValueError("outputs must not overwrite the input or checkpoint")

        with tempfile.TemporaryDirectory() as temporary:
            paths = (
                image_paths(source)
                if source.is_dir()
                else video_frames(source, args.video_every, Path(temporary))
            )
            if source.is_dir() and resolved & {path.resolve() for path in paths}:
                raise ValueError("outputs must not overwrite input images")
            images = load_images(
                paths,
                long_side=args.long_side,
                resize_policy=args.resize_policy,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    relative_to_first_view = not args.model_gauge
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
            pointmap_head=None if args.pointmap_head == "auto" else args.pointmap_head,
            compute_dtype=compute_dtype,
            fold_weights=args.fold_weights,
            store_weights_in_compute_dtype=args.store_weights_in_compute_dtype,
            inference_config=inference_config,
            quantize=args.quantize,
        )
        initial_images = (
            images[: args.stream_chunk]
            if args.stream_chunk is not None and args.stream_chunk < images.shape[0]
            else images
        )
        with runner.build_memory(initial_images) as memory:
            if args.stream_chunk is not None:
                for start in range(args.stream_chunk, images.shape[0], args.stream_chunk):
                    memory.extend(images[start : start + args.stream_chunk])
            resolved_backend = memory.backend
            prediction = _decode_target(
                runner.geometry_decoder,
                memory,
                args.decode,
                metric=not args.no_metric,
                relative_to_first_view=relative_to_first_view,
                chunk_views=args.chunk_views,
                filter_edges=args.filter_edges,
                filter_sky=args.filter_sky,
                sky_model_path=args.sky_model,
                filter_consistency=args.filter_consistency,
                consistency_percentile=args.consistency_percentile,
                consistency_threshold=args.consistency_threshold,
            )
            arrays = npz_payload(prediction.to_numpy())
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    image_array = images.numpy()
    ply_points = ply_colors = None
    if args.ply:
        keep_mask = build_point_cloud_mask(
            arrays["points"],
            arrays.get("camera_to_world"),
            arrays.get("mask"),
        )
        ply_points, ply_colors = point_cloud(arrays["points"], image_array, mask=keep_mask)

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "scene.npz"
            np.savez_compressed(
                staging,
                images=image_array,
                frames=np.array([path.name for path in paths]),
                **arrays,
            )
            staging.replace(output)
        if args.ply:
            assert ply_points is not None and ply_colors is not None
            args.ply.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.ply.parent) as temporary:
                staging = Path(temporary) / "scene.ply"
                write_ply(staging, ply_points, ply_colors)
                staging.replace(args.ply)
    except OSError as error:
        parser.error(str(error))

    stream_note = f", stream_chunk={args.stream_chunk}" if args.stream_chunk is not None else ""
    print(
        f"{len(paths)} views (backend={resolved_backend}, quantize={args.quantize}"
        f"{stream_note}, decode={args.decode}, "
        f"resolution={images.shape[-2]}x{images.shape[-1]}) -> {output}"
    )
    if args.ply and ply_points is not None:
        print(f"{len(ply_points)} points -> {args.ply}")


if __name__ == "__main__":
    main()
