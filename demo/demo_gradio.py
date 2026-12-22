#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates and Carnegie Mellon University.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interactive Gradio web demo for Memor.

Install the demo extra and launch::

    python -m pip install -e ".[demo]"
    python demo/demo_gradio.py --checkpoint model.safetensors --port 7860

Supports uploading overlapping images or a video, building a ``SceneMemory``
via ``build_memory()`` (optionally streaming chunks with ``memory.extend()``),
decoding ``GeometryPrediction`` via ``GeometryDecoder.decode()``, filtering by
validity mask and depth/surface-normal edges (``memor.utils.edges.non_edge_masks``),
previewing as an interactive 3D GLB (via ``trimesh`` + ``gr.Model3D``), and
exporting NPZ, PLY, GLB, and COLMAP binary ZIP files.
"""

from __future__ import annotations

import argparse
import gc
import os
import secrets
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from memor._device import default_device, device_empty_cache, device_synchronize
from memor.cli._arguments import (
    BACKEND_MODES,
    COMPUTE_DTYPES,
    EMBEDDING_DTYPES,
    IMAGE_SUFFIXES,
    QUANTIZE_MODES,
    ROUTING_MODES,
    build_inference_config,
    gib_to_bytes,
    load_runner,
    nonnegative_float,
    npz_payload,
    parse_compute_dtype,
    parse_embedding_dtype,
    patch_multiple,
    positive_int,
    validate_device,
    video_frames,
)
from memor.inference import MemorInference, load_images
from memor.models.memor import DEFAULT_HUB_REPO_ID
from memor.utils.colmap import write_colmap_zip
from memor.utils.edges import non_edge_masks
from memor.utils.export import point_cloud, write_ply

_MODEL: MemorInference | None = None
_MODEL_LOCK = threading.Lock()


def filter_reconstruction_points(
    points: np.ndarray,
    images: np.ndarray,
    camera_to_world: np.ndarray,
    validity_mask: np.ndarray | None,
    *,
    mask_threshold: float = 0.0,
    filter_edges: bool = True,
    filter_black: bool = False,
    filter_white: bool = False,
    max_points: int = 500_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Filter ``(V, H, W, 3)`` points by validity mask, depth edges, and brightness.

    Returns:
        ``(xyz [N, 3] float32, rgb [N, 3] uint8, keep_mask [V, H, W] bool | None)``
        where ``xyz`` and ``rgb`` are uniformly subsampled to at most ``max_points``.
    """
    keep: np.ndarray | None = None
    if validity_mask is not None:
        arr = np.asarray(validity_mask)
        if arr.dtype == np.bool_:
            keep = arr.copy()
        elif mask_threshold > 0.0:
            keep = arr >= mask_threshold
    if filter_edges:
        edges = non_edge_masks(points, camera_to_world)
        keep = edges if keep is None else (keep & edges)
    if filter_black or filter_white:
        brightness = np.clip(images, 0.0, 1.0).sum(axis=1)
        bg = np.ones(brightness.shape, dtype=bool)
        if filter_black:
            bg &= brightness > 3.0 * 16.0 / 255.0
        if filter_white:
            bg &= brightness < 3.0 * 240.0 / 255.0
        keep = bg if keep is None else (keep & bg)

    xyz, rgb = point_cloud(points, images, mask=keep)
    if max_points > 0 and len(xyz) > max_points:
        rng = np.random.default_rng(0)
        indices = np.sort(rng.choice(len(xyz), size=max_points, replace=False))
        xyz = xyz[indices]
        rgb = rgb[indices]
    return xyz, rgb, keep


def _camera_frustum_segments(
    camera_to_world: np.ndarray,
    intrinsics: np.ndarray,
    image_hw: tuple[int, int],
    *,
    scale: float,
) -> np.ndarray:
    """Build ``(E, 2, 3)`` wireframe segments for OpenCV camera frustums."""
    height, width = image_hw
    segments: list[np.ndarray] = []
    for c2w, k_mat in zip(camera_to_world, intrinsics, strict=True):
        fx = float(max(k_mat[0, 0], 1e-3))
        fy = float(max(k_mat[1, 1], 1e-3))
        cx = float(k_mat[0, 2])
        cy = float(k_mat[1, 2])
        corners_px = np.array(
            [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
            dtype=np.float64,
        )
        cam_corners = np.stack(
            [
                (corners_px[:, 0] - cx) / fx * scale,
                (corners_px[:, 1] - cy) / fy * scale,
                np.full(4, scale, dtype=np.float64),
            ],
            axis=1,
        )
        rot = c2w[:3, :3].astype(np.float64)
        center = c2w[:3, 3].astype(np.float64)
        world_corners = cam_corners @ rot.T + center
        for idx in range(4):
            segments.append(np.stack([center, world_corners[idx]], axis=0))
            segments.append(np.stack([world_corners[idx], world_corners[(idx + 1) % 4]], axis=0))
    return np.asarray(segments, dtype=np.float32) if segments else np.empty((0, 2, 3), np.float32)


def build_glb_scene(
    points: np.ndarray,
    colors: np.ndarray,
    camera_to_world: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    image_hw: tuple[int, int] | None = None,
    *,
    show_cameras: bool = True,
) -> Any:
    """Create a ``trimesh.Scene`` with a colored point cloud and optional camera frustums."""
    import trimesh

    scene = trimesh.Scene()
    center = np.median(points, axis=0) if len(points) else np.zeros(3, dtype=np.float32)
    centered_points = (points - center).astype(np.float32, copy=False) if len(points) else points

    # Flip OpenCV (+Y down, +Z forward) into glTF (+Y up, -Z forward) for upright viewing.
    opencv_to_gltf = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    if len(centered_points):
        rgba = np.concatenate(
            [colors, np.full((len(colors), 1), 255, dtype=np.uint8)],
            axis=1,
        )
        cloud = trimesh.points.PointCloud(centered_points @ opencv_to_gltf.T, colors=rgba)
        scene.add_geometry(cloud, node_name="points")

    if (
        show_cameras
        and camera_to_world is not None
        and intrinsics is not None
        and image_hw is not None
        and len(camera_to_world) > 0
    ):
        extent = (
            float(np.percentile(np.linalg.norm(centered_points, axis=1), 90))
            if len(centered_points)
            else 1.0
        )
        frustum_scale = 0.08 * max(extent, 1e-3)
        shifted_c2w = camera_to_world.copy()
        shifted_c2w[:, :3, 3] -= center
        segments = _camera_frustum_segments(shifted_c2w, intrinsics, image_hw, scale=frustum_scale)
        if len(segments):
            segments_gltf = segments @ opencv_to_gltf.T
            path = trimesh.load_path(segments_gltf)
            frustum_rgba = np.array([255, 110, 64, 255], dtype=np.uint8)
            path.colors = np.tile(frustum_rgba, (len(path.entities), 1))
            scene.add_geometry(path, node_name="cameras")

    return scene


def export_glb(
    output_path: Path,
    points: np.ndarray,
    colors: np.ndarray,
    camera_to_world: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    image_hw: tuple[int, int] | None = None,
    *,
    show_cameras: bool = True,
) -> Path:
    """Export a filtered point cloud and optional cameras as a binary GLB file."""
    scene = build_glb_scene(
        points,
        colors,
        camera_to_world=camera_to_world,
        intrinsics=intrinsics,
        image_hw=image_hw,
        show_cameras=show_cameras,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, prefix=".scene_", suffix=".glb")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        scene.export(tmp_path, file_type="glb")
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _file_path(item: Any) -> str:
    return item if isinstance(item, str) else getattr(item, "name", None) or item["name"]


def _get_model(args: argparse.Namespace) -> MemorInference:
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            print(f"Loading Memor checkpoint {args.checkpoint} on {args.device} ...")
            compute_dtype = parse_compute_dtype(args.compute_dtype)
            embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
            init_cfg = build_inference_config(
                backend=args.backend,
                quantize=args.quantize,
                compute_dtype=compute_dtype,
                embedding_dtype=embedding_dtype,
                cache_reserve_bytes=gib_to_bytes(args.cache_reserve_gib),
            )
            _MODEL = load_runner(
                args.checkpoint,
                device=args.device,
                compute_dtype=compute_dtype,
                fold_weights=args.fold_weights,
                store_weights_in_compute_dtype=args.store_weights_in_compute_dtype,
                inference_config=init_cfg,
                quantize=args.quantize,
            )
        return _MODEL


def build_app(args: argparse.Namespace) -> Any:
    """Construct the Gradio Blocks application."""
    import gradio as gr

    workdir = Path(args.workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    def _resolve_run(run_dir_str: str) -> Path:
        if not run_dir_str:
            raise gr.Error("Upload images or a video and click Reconstruct first.")
        run_dir = Path(run_dir_str).resolve()
        if run_dir == workdir or not run_dir.is_relative_to(workdir):
            raise gr.Error("Invalid run directory.")
        return run_dir

    def render_outputs(
        run_dir_str: str,
        filter_edges: bool,
        filter_black: bool,
        filter_white: bool,
        show_cameras: bool,
        max_points: int,
    ) -> tuple[str | None, str | None, str | None, str | None, str]:
        if not run_dir_str:
            return None, None, None, None, "No reconstruction yet."
        run_dir = _resolve_run(run_dir_str)
        npz_path = run_dir / "geometry.npz"
        if not npz_path.is_file():
            return None, None, None, None, "No geometry saved in this run."

        with np.load(npz_path, allow_pickle=False) as data:
            points = data["points"]
            images = data["images"]
            c2w = data["camera_to_world"]
            intrinsics = data["intrinsics"]
            validity_mask = data["mask"] if "mask" in data.files else None
            depth = data["depth"] if "depth" in data.files else None

        xyz, rgb, keep_mask = filter_reconstruction_points(
            points,
            images,
            c2w,
            validity_mask,
            filter_edges=bool(filter_edges),
            filter_black=bool(filter_black),
            filter_white=bool(filter_white),
            max_points=int(max_points),
        )

        ply_path = run_dir / "geometry.ply"
        write_ply(ply_path, xyz, rgb)

        colmap_path = run_dir / "colmap.zip"
        write_colmap_zip(
            colmap_path,
            camera_to_world=c2w,
            intrinsics=intrinsics,
            points=points,
            images=images,
            max_points=min(int(max_points), 100_000),
            keep_mask=keep_mask,
            filter_black=bool(filter_black),
            filter_white=bool(filter_white),
        )

        glb_str: str | None = None
        try:
            glb_path = export_glb(
                run_dir / f"scene_{secrets.token_hex(4)}.glb",
                xyz,
                rgb,
                camera_to_world=c2w,
                intrinsics=intrinsics,
                image_hw=(int(images.shape[2]), int(images.shape[3])),
                show_cameras=bool(show_cameras),
            )
            glb_str = str(glb_path)
            for stale in run_dir.glob("scene_*.glb"):
                if stale != glb_path:
                    stale.unlink(missing_ok=True)
        except ImportError:
            gr.Warning("Install `trimesh` (`pip install 'memor[demo]'`) for 3D GLB preview.")

        depth_note = ""
        if depth is not None:
            valid_depth = depth[np.isfinite(depth) & (depth > 0)]
            if valid_depth.size:
                depth_note = f" (median depth={float(np.median(valid_depth)):.2f})"

        return (
            glb_str,
            str(npz_path),
            str(ply_path),
            str(colmap_path),
            f"Rendered {len(xyz):,} points across {len(images)} views{depth_note}.",
        )

    def run_reconstruction(
        uploaded_files: list[Any] | None,
        uploaded_video: Any | None,
        video_every: int,
        backend: str,
        quantize: str,
        stream_chunk: int,
        routing: str,
        metric: bool,
        model_gauge: bool,
        stretch_aspect: bool,
        filter_sky: bool,
        filter_consistency: bool,
        consistency_percentile: float,
        filter_edges: bool,
        filter_black: bool,
        filter_white: bool,
        show_cameras: bool,
        max_points: int,
    ):
        stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = workdir / f"{stamp}_{secrets.token_hex(4)}"
        images_dir = run_dir / "images"
        images_dir.mkdir(parents=True)

        image_files: list[Path] = []
        for idx, item in enumerate(uploaded_files or []):
            src = Path(_file_path(item))
            if src.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            dst = images_dir / f"{idx:04d}_{src.name}"
            shutil.copy(src, dst)
            image_files.append(dst)

        if uploaded_video is not None:
            video_src = Path(_file_path(uploaded_video))
            try:
                extracted = video_frames(video_src, max(1, int(video_every)), images_dir)
            except (OSError, ValueError) as error:
                raise gr.Error(str(error)) from error
            image_files.extend(extracted)

        image_files = sorted(image_files)
        if not image_files:
            raise gr.Error("Upload at least one image or video file.")

        resize_policy = "stretch" if stretch_aspect else "strict"
        try:
            images = load_images(
                image_files,
                long_side=args.long_side,
                resize_policy=resize_policy,
            )
        except (OSError, ValueError) as error:
            raise gr.Error(f"Could not load images: {error}") from error

        compute_dtype = parse_compute_dtype(args.compute_dtype)
        embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
        try:
            inf_cfg = build_inference_config(
                backend=backend,  # type: ignore[arg-type]
                quantize=quantize,  # type: ignore[arg-type]
                routing=routing,  # type: ignore[arg-type]
                compute_dtype=compute_dtype,
                embedding_dtype=embedding_dtype,
                cache_reserve_bytes=gib_to_bytes(args.cache_reserve_gib),
            )
        except ValueError as error:
            raise gr.Error(str(error)) from error
        chunk = int(stream_chunk) if int(stream_chunk) > 0 else None
        runner = _get_model(args)

        t0 = time.perf_counter()
        try:
            with _MODEL_LOCK:
                initial_images = (
                    images[:chunk] if chunk is not None and chunk < images.shape[0] else images
                )
                with runner.build_memory(initial_images, config=inf_cfg) as memory:
                    if chunk is not None:
                        for start in range(chunk, images.shape[0], chunk):
                            memory.extend(images[start : start + chunk])
                    resolved_backend = memory.backend
                    has_causal_cache = memory.has_causal_cache
                    geom = runner.geometry_decoder.decode(
                        memory,
                        metric=bool(metric),
                        relative_to_first_view=not bool(model_gauge),
                        filter_sky=bool(filter_sky),
                        filter_consistency=bool(filter_consistency),
                        consistency_percentile=float(consistency_percentile),
                    )
                    device_synchronize(runner.device)
                    stats = memory.backend_stats()
                    arrays = npz_payload(geom.to_numpy())
        except torch.OutOfMemoryError as error:
            gc.collect()
            device_empty_cache(runner.device)
            raise gr.Error(
                "GPU out of memory. Try fewer images or set a positive streaming chunk size."
            ) from error
        except (OSError, RuntimeError, ValueError) as error:
            raise gr.Error(f"Reconstruction failed: {error}") from error
        elapsed = time.perf_counter() - t0

        npz_path = run_dir / "geometry.npz"
        np.savez_compressed(
            npz_path,
            images=images.numpy(),
            frames=np.array([path.name for path in image_files]),
            **arrays,
        )
        scale_note = (
            f", metric scale={float(arrays['scale']):.4f}"
            if "scale" in arrays
            else " (up-to-scale)"
        )
        schedule_note = f"stream({chunk})" if has_causal_cache else "bidirectional"
        quant_note = f", quantize={stats.get('quantize', quantize)}"

        glb_str, npz_str, ply_str, colmap_str, render_msg = render_outputs(
            str(run_dir),
            filter_edges,
            filter_black,
            filter_white,
            show_cameras,
            max_points,
        )
        status = (
            f"Built SceneMemory (backend={resolved_backend}{quant_note}, "
            f"{schedule_note}, routing={routing}) "
            f"for {len(image_files)} views at {images.shape[-2]}x{images.shape[-1]} "
            f"in {elapsed:.2f} s{scale_note}. {render_msg}"
        )
        return (
            str(run_dir),
            [str(p) for p in image_files[:60]],
            glb_str,
            npz_str,
            ply_str,
            colmap_str,
            status,
        )

    with gr.Blocks(title="Memor — Scene Memory 3D Reconstruction") as demo:
        run_dir_state = gr.State("")
        gr.Markdown(
            "# Memor — Scene Memory Transformer\n"
            "Upload overlapping images or a video to build a `SceneMemory`, optionally stream "
            "chunks with `memory.extend()`, inspect the metric 3D geometry, filter depth edges, "
            "and export NPZ / PLY / COLMAP."
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.File(
                    label="Input images",
                    file_count="multiple",
                    file_types=["image"],
                )
                video_input = gr.Video(label="Or input video (optional)")
                video_every = gr.Slider(
                    1, 60, value=10, step=1, label="Video frame stride (keep every N-th frame)"
                )

                with gr.Accordion("Consolidation & Decoding", open=True):
                    backend = gr.Dropdown(
                        list(BACKEND_MODES),
                        value=args.backend,
                        label="Execution backend",
                    )
                    quantize = gr.Dropdown(
                        list(QUANTIZE_MODES),
                        value=args.quantize,
                        label="Quantization (W8A16 / KV-INT8)",
                    )
                    stream_chunk = gr.Slider(
                        0,
                        64,
                        value=0,
                        step=1,
                        label="Streaming chunk size (0 = single bidirectional pass; >0 = extend())",
                    )
                    routing = gr.Radio(
                        list(ROUTING_MODES),
                        value="auto",
                        label="Sparse attention routing",
                    )
                    metric = gr.Checkbox(value=True, label="Apply metric scale (meters)")
                    model_gauge = gr.Checkbox(
                        value=False, label="Use model native gauge (disable view-0 anchor)"
                    )
                    stretch_aspect = gr.Checkbox(value=False, label="Stretch mixed aspect ratios")

                reconstruct_btn = gr.Button("Reconstruct", variant="primary")

                with gr.Accordion("Visualization & Export Filters", open=True):
                    filter_sky = gr.Checkbox(
                        value=False, label="Filter sky (VGGT-Omega / LoopMap skyseg.onnx)"
                    )
                    filter_consistency = gr.Checkbox(
                        value=False, label="Filter multi-view depth consistency (MapAnything)"
                    )
                    consistency_percentile = gr.Slider(
                        0.0,
                        50.0,
                        value=10.0,
                        step=1.0,
                        label="Multi-view consistency drop percentile (%)",
                    )
                    filter_edges = gr.Checkbox(
                        value=True, label="Filter depth & normal edges (non_edge_masks)"
                    )
                    filter_black = gr.Checkbox(value=False, label="Filter near-black pixels")
                    filter_white = gr.Checkbox(value=False, label="Filter near-white pixels")
                    show_cameras = gr.Checkbox(value=True, label="Show camera frustums")
                    max_points = gr.Slider(
                        50_000,
                        2_000_000,
                        value=args.max_points,
                        step=50_000,
                        label="Max viewer / PLY points",
                    )
                    refilter_btn = gr.Button("Update filters")

            with gr.Column(scale=2):
                viewer = gr.Model3D(label="Interactive 3D Geometry (GLB)")
                status_box = gr.Textbox(label="Status", lines=2)
                gallery = gr.Gallery(label="Input frames", columns=6, height=160)
                with gr.Row():
                    npz_file = gr.File(label="Geometry (.npz)")
                    ply_file = gr.File(label="Point cloud (.ply)")
                    colmap_file = gr.File(label="COLMAP binary (.zip)")

        reconstruct_btn.click(
            run_reconstruction,
            inputs=[
                image_input,
                video_input,
                video_every,
                backend,
                quantize,
                stream_chunk,
                routing,
                metric,
                model_gauge,
                stretch_aspect,
                filter_sky,
                filter_consistency,
                consistency_percentile,
                filter_edges,
                filter_black,
                filter_white,
                show_cameras,
                max_points,
            ],
            outputs=[
                run_dir_state,
                gallery,
                viewer,
                npz_file,
                ply_file,
                colmap_file,
                status_box,
            ],
        )

        refilter_btn.click(
            render_outputs,
            inputs=[
                run_dir_state,
                filter_edges,
                filter_black,
                filter_white,
                show_cameras,
                max_points,
            ],
            outputs=[viewer, npz_file, ply_file, colmap_file, status_box],
        )

    return demo


def parse_args() -> argparse.Namespace:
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
        "--device",
        default=default_device(),
        help="PyTorch device (default: best available accelerator, else cpu)",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_MODES,
        default="auto",
        help=(
            "default SceneMemory execution backend (auto selects accelerated on CUDA, "
            "exact_eager on CPU; accelerated* enables single-GPU accelerated presets)"
        ),
    )
    parser.add_argument(
        "--quantize",
        choices=QUANTIZE_MODES,
        default="auto",
        help=(
            "default symmetric 8-bit weight/KV quantization mode (auto enables w8a16_kv8 "
            "on accelerated_w8a16_kv8, off otherwise)"
        ),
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
        "--long-side",
        type=patch_multiple,
        default=512,
        help="input long side (positive multiple of 16, default: 512)",
    )
    parser.add_argument(
        "--max-points",
        type=positive_int,
        default=500_000,
        help="default viewer point budget (default: 500000)",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("runs/gradio"),
        help="working directory for run outputs (default: runs/gradio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="server bind host (default: 127.0.0.1)")
    parser.add_argument(
        "--port", type=positive_int, default=7860, help="server port (default: 7860)"
    )
    parser.add_argument("--share", action="store_true", help="create a public Gradio share link")
    args = parser.parse_args()
    try:
        validate_device(args.device)
        compute_dtype = parse_compute_dtype(args.compute_dtype)
        embedding_dtype = parse_embedding_dtype(args.embedding_dtype)
        build_inference_config(
            backend=args.backend,
            quantize=args.quantize,
            compute_dtype=compute_dtype,
            embedding_dtype=embedding_dtype,
            cache_reserve_bytes=gib_to_bytes(args.cache_reserve_gib),
        )
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    args = parse_args()
    try:
        import gradio  # noqa: F401
    except ImportError as error:
        raise SystemExit(
            "demo_gradio.py requires Gradio >= 5. Install it with: pip install -e '.[demo]'"
        ) from error

    app = build_app(args)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(Path(args.workdir).expanduser().resolve())],
    )


if __name__ == "__main__":
    main()
