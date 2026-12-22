# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruct a scene or convert a saved Memor NPZ to a COLMAP binary ZIP archive.

Convert a saved geometry NPZ::

    memor-export-colmap scene.npz scene.zip [--max-points 100000]

Or reconstruct images/video and export directly to COLMAP binary ZIP::

    memor-export-colmap --checkpoint model.safetensors \\
        --images frames/ --output scene.zip \\
        [--backend auto|exact_optimized|exact_eager|accelerated|accelerated_w8a16_kv8] \\
        [--quantize auto|off|w8a16|kv_int8|w8a16_kv8] [--stream-chunk N]
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from memor._device import default_device
from memor.cli._arguments import (
    BACKEND_MODES,
    COMPUTE_DTYPES,
    EMBEDDING_DTYPES,
    QUANTIZE_MODES,
    RESIZE_POLICIES,
    ROUTING_MODES,
    build_inference_config,
    build_point_cloud_mask,
    gib_to_bytes,
    image_paths,
    load_runner,
    nonnegative_float,
    nonnegative_int,
    output_file,
    parse_compute_dtype,
    parse_embedding_dtype,
    patch_multiple,
    positive_int,
    unit_interval_float,
    validate_device,
    video_frames,
)
from memor.inference import load_images
from memor.utils.colmap import write_colmap_zip

REQUIRED_ARRAYS = ("camera_to_world", "intrinsics", "points", "images")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_npz",
        nargs="?",
        type=Path,
        help="saved Memor geometry .npz (positional form)",
    )
    parser.add_argument(
        "output_zip",
        nargs="?",
        type=Path,
        help="destination .zip archive (positional form)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        dest="input_flag",
        help="saved Memor geometry .npz (alternative to --checkpoint/--images)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        dest="output_flag",
        help="destination .zip archive",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Memor .safetensors file, local model directory, or Hugging Face repo ID",
    )
    parser.add_argument(
        "--images",
        type=Path,
        help="image directory or video file for direct reconstruction",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_MODES,
        default="auto",
        help=(
            "SceneMemory execution backend when reconstructing directly "
            "(auto selects accelerated on CUDA, exact_eager on CPU; accelerated* enables "
            "single-GPU accelerated presets)"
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
        help="export up-to-scale geometry without metric scaling",
    )
    parser.add_argument(
        "--model-gauge",
        action="store_true",
        help="export poses/points in the model's native gauge instead of anchoring view 0",
    )
    parser.add_argument(
        "--long-side",
        type=patch_multiple,
        default=512,
        help="input long side when reconstructing directly (default: 512)",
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
        "--device",
        default=default_device(),
        help="PyTorch device when reconstructing directly",
    )
    parser.add_argument(
        "--max-points",
        type=nonnegative_int,
        default=100_000,
        help="maximum total 3D points sampled across all views (default: 100000)",
    )
    parser.add_argument(
        "--filter-edges",
        action="store_true",
        help="drop depth/surface-normal discontinuity edges before sampling points",
    )
    parser.add_argument(
        "--filter-sky",
        action="store_true",
        help="mask sky pixels using VGGT-Omega / LoopMap skyseg.onnx (when reconstructing)",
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
        help="mask pixels via MapAnything multi-view depth consistency (when reconstructing)",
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
        "--filter-black",
        action="store_true",
        help="exclude near-black background pixels from sampled 3D points",
    )
    parser.add_argument(
        "--filter-white",
        action="store_true",
        help="exclude near-white background pixels from sampled 3D points",
    )
    args = parser.parse_args()

    if args.input_npz is not None and args.input_flag is not None:
        parser.error("pass input NPZ either positionally or via --input, not both")
    if args.output_zip is not None and args.output_flag is not None:
        parser.error("pass output ZIP either positionally or via --output, not both")

    npz_source = args.input_npz or args.input_flag
    output = args.output_zip or args.output_flag
    direct_mode = args.checkpoint is not None or args.images is not None

    if direct_mode and npz_source is not None:
        parser.error("do not mix --checkpoint/--images with an input .npz file")
    if direct_mode:
        if args.checkpoint is None or args.images is None:
            parser.error("direct reconstruction requires both --checkpoint and --images")
    elif npz_source is None:
        parser.error("provide either <input.npz> <output.zip> or --checkpoint/--images/--output")

    if output is None:
        parser.error("destination .zip path is required (positional or --output)")
    if output.suffix.lower() != ".zip":
        parser.error("output must end in .zip")

    try:
        output_file(output)
        if npz_source is not None:
            if npz_source.resolve() == output.resolve():
                raise ValueError("input and output must be different files")
            data = np.load(npz_source, allow_pickle=False)
            if not isinstance(data, NpzFile):
                raise ValueError("input must be a Memor .npz archive")
            with data:
                missing = [key for key in REQUIRED_ARRAYS if key not in data.files]
                if missing:
                    raise ValueError(f"NPZ is missing required arrays: {', '.join(missing)}")
                camera_to_world = data["camera_to_world"]
                intrinsics = data["intrinsics"]
                points = data["points"]
                images_np = data["images"]
                validity_mask = data["mask"] if "mask" in data.files else None
        else:
            assert args.checkpoint is not None and args.images is not None
            validate_device(args.device)
            compute_dtype = parse_compute_dtype(args.compute_dtype)
            embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
            source = args.images
            if not source.is_dir() and not source.is_file():
                raise ValueError(f"image directory or video file not found: {source}")
            with tempfile.TemporaryDirectory() as temporary:
                paths = (
                    image_paths(source)
                    if source.is_dir()
                    else video_frames(source, args.video_every, Path(temporary))
                )
                images = load_images(
                    paths,
                    long_side=args.long_side,
                    resize_policy=args.resize_policy,
                )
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
            initial_images = (
                images[: args.stream_chunk]
                if args.stream_chunk is not None and args.stream_chunk < images.shape[0]
                else images
            )
            with runner.build_memory(initial_images) as memory:
                if args.stream_chunk is not None:
                    for start in range(args.stream_chunk, images.shape[0], args.stream_chunk):
                        memory.extend(images[start : start + args.stream_chunk])
                geom = runner.geometry_decoder.decode(
                    memory,
                    metric=not args.no_metric,
                    relative_to_first_view=not args.model_gauge,
                    chunk_views=args.chunk_views,
                    filter_edges=args.filter_edges,
                    filter_sky=args.filter_sky,
                    sky_model_path=args.sky_model,
                    filter_consistency=args.filter_consistency,
                    consistency_percentile=args.consistency_percentile,
                    consistency_threshold=args.consistency_threshold,
                )
                arrays = geom.to_numpy()
            camera_to_world = arrays["camera_to_world"]
            intrinsics = arrays["intrinsics"]
            points = arrays["points"]
            images_np = images.numpy()
            validity_mask = arrays["mask"]

        keep_mask = build_point_cloud_mask(
            points,
            camera_to_world,
            validity_mask,
            filter_edges=args.filter_edges if args.input_npz or args.input_flag else False,
        )
        write_colmap_zip(
            output,
            camera_to_world=camera_to_world,
            intrinsics=intrinsics,
            points=points,
            images=images_np,
            max_points=args.max_points,
            keep_mask=keep_mask,
            filter_black=args.filter_black,
            filter_white=args.filter_white,
        )
    except (BadZipFile, EOFError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(f"Wrote {output} ({len(images_np)} views)")


if __name__ == "__main__":
    main()
