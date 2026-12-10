###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Build the HyperSim 20% training folder from Apple's public scene zips.

    python -m primus.backends.vision.data_prep.hypersim \
        --manifest examples/vision/benchmark/subset/hypersim_manifest.json \
        --frame-cache examples/vision/benchmark/subset/frame_lists.json \
        --out /data/hypersim_sub20 --workers 8

What it builds
    ``<out>/<scene>/<cam>/NNNNNN_{rgb.png, depth.npy, cam.npz}``, the layout that ``HyperSim_Multi`` reads.
    ``cam.npz`` holds ``intrinsics`` (3x3, pixels) and ``pose`` (4x4 camera to world, OpenCV axes, meters).
    ``depth.npy`` is planar (z) depth in meters.

Which scenes and frames
    ``--manifest`` is the HunyuanWorld-Mirror 20% subset manifest (``selected_scenes`` is a list of
    ``<scene>/<cam>``; 152 sub-scenes in 131 scenes, chosen with seed 42 by the subset authors).
    ``--frame-cache`` is ``subset/frame_lists.json`` (or a folder with the subset's
    ``cached_metadata_hypersim_{train,test}.h5``). Both list the exact frame ids of every sub-scene, so the rebuilt
    folder has the same frames.

Where the pixels come from
    Apple's scene zips (``SCENE_URL``, 2 to 8 GB each, entries stored uncompressed). The zip is opened over
    HTTP and only the entries that are needed are fetched with range requests, so nothing large is
    downloaded or kept. Use ``--local-zip-dir`` to read zips you already have.

Conventions (the upstream CUT3R ``datasets_preprocess/preprocess_hypersim.py``, which the
HunyuanWorld-Mirror README points to for training data)
    * Intrinsics from the projection matrix ``M_proj`` in ml-hypersim's ``metadata_camera_parameters.csv``:
      ``fx = M00*W/2``, ``fy = M11*H/2``, ``cx = (1-M02)*W/2``, ``cy = (1+M12)*H/2``. Lens tilt is not
      modelled. A scene whose skew is not zero is skipped, as upstream does.
    * Pose: ``orientation @ diag(1, -1, -1)`` (OpenGL to OpenCV), translation ``position * meters_per_asset_unit``.
    * Depth: HyperSim stores Euclidean distance. Planar depth is ``distance / ||(x, y, f)|| * f`` with
      ``f = (fx + fy) / 2`` and ``x = col + 0.5 - W/2``.
    * RGB: HyperSim stores linear HDR color. Brightness ``0.3 R + 0.59 G + 0.11 B``, scaled so the 90th
      percentile of valid pixels is 0.8, gamma 1/2.2, truncated to 8 bit. Valid means ``render_entity_id != -1``.
    * A frame whose pose is not finite is skipped.

Needs numpy, h5py and Pillow. A frame is finished when its ``cam.npz`` exists, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import time
import traceback
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

SCENE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip"
CAMERA_CSV_URL = (
    "https://raw.githubusercontent.com/apple/ml-hypersim/master/contrib/mikeroberts3000/"
    "metadata_camera_parameters.csv"
)
GAMMA = 1.0 / 2.2
PERCENTILE = 90
BRIGHT_TARGET = 0.8

_CAMERA_ROWS: dict | None = None


def _np():
    import numpy as np

    return np


def open_scene_zip(src: str) -> zipfile.ZipFile:
    """``src`` is a URL (range requests) or a path to a local scene zip."""
    if src.startswith(("http://", "https://")):
        from primus.backends.vision.data_prep.remote_zip import open_remote_zip

        return open_remote_zip(src)
    return zipfile.ZipFile(src)


def read_h5(zf: zipfile.ZipFile, name: str):
    import h5py

    with h5py.File(io.BytesIO(zf.read(name)), "r") as handle:
        return handle["dataset"][:]


def read_scene_units(zf: zipfile.ZipFile, scene: str) -> float:
    rows = csv.DictReader(io.StringIO(zf.read(f"{scene}/_detail/metadata_scene.csv").decode()))
    for row in rows:
        if row["parameter_name"] == "meters_per_asset_unit":
            return float(row["parameter_value"])
    raise KeyError("meters_per_asset_unit")


def read_keyframes(zf: zipfile.ZipFile, scene: str, cam: str):
    np = _np()
    base = f"{scene}/_detail/{cam}"
    return (
        read_h5(zf, f"{base}/camera_keyframe_frame_indices.hdf5").astype(np.int64),
        read_h5(zf, f"{base}/camera_keyframe_positions.hdf5").astype(np.float64),
        read_h5(zf, f"{base}/camera_keyframe_orientations.hdf5").astype(np.float64),
    )


def load_camera_rows(path: str) -> dict:
    """``scene_name`` -> row of ml-hypersim's camera parameter CSV. Downloaded to ``path`` if missing."""
    global _CAMERA_ROWS
    if _CAMERA_ROWS is None:
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            urllib.request.urlretrieve(CAMERA_CSV_URL, path)
        with open(path) as handle:
            _CAMERA_ROWS = {row["scene_name"]: row for row in csv.DictReader(handle)}
    return _CAMERA_ROWS


def upstream_intrinsics(row: dict):
    """3x3 pixel intrinsics, width and height from one row of the camera CSV (CUT3R convention)."""
    np = _np()
    width = int(float(row["settings_output_img_width"]))
    height = int(float(row["settings_output_img_height"]))

    def m(i: int, j: int) -> float:
        return float(row[f"M_proj_{i}{j}"])

    intrinsics = np.array(
        [
            [m(0, 0) * width / 2.0, -m(0, 1) * width / 2.0, (1.0 - m(0, 2)) * width / 2.0],
            [0.0, m(1, 1) * height / 2.0, (1.0 + m(1, 2)) * height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return intrinsics, width, height


def tonemap(color, valid):
    """Linear HDR float color (H, W, 3) to 8-bit RGB, as CUT3R does it."""
    np = _np()
    brightness = 0.3 * color[:, :, 0] + 0.59 * color[:, :, 1] + 0.11 * color[:, :, 2]
    if valid.sum() == 0:
        scale = 1.0
    else:
        percentile = np.percentile(brightness[valid], PERCENTILE)
        scale = 0.0 if percentile < 0.0001 else np.power(BRIGHT_TARGET, 1.0 / GAMMA) / percentile
    out = np.clip(np.power(np.maximum(scale * color, 0), GAMMA), 0.0, 1.0)
    return (out * 255).astype(np.uint8)


def planar_depth(distance, focal: float, width: int, height: int):
    """Euclidean distance (H, W) to planar z depth with the pixel-center ray."""
    np = _np()
    xg = np.arange(width, dtype=np.float64) + 0.5 - width / 2.0
    yg = np.arange(height, dtype=np.float64) + 0.5 - height / 2.0
    norm = np.sqrt(xg[None, :] ** 2 + yg[:, None] ** 2 + focal * focal)
    return (distance.astype(np.float64) / norm * focal).astype(np.float32)


def convert_camera(zf, scene: str, cam: str, fids: list[int], out_root: str, row: dict) -> dict:
    np = _np()
    from PIL import Image

    out_dir = os.path.join(out_root, scene, cam)
    os.makedirs(out_dir, exist_ok=True)
    intrinsics, width, height = upstream_intrinsics(row)
    focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2.0
    units = read_scene_units(zf, scene)
    kf_idx, kf_pos, kf_rot = read_keyframes(zf, scene, cam)
    frame_to_kf = {int(k): i for i, k in enumerate(kf_idx)}
    opengl_to_opencv = np.diag([1.0, -1.0, -1.0])

    stats = {
        "scene": scene,
        "cam": cam,
        "frames_total": len(fids),
        "K": [
            float(intrinsics[0, 0]),
            float(intrinsics[1, 1]),
            float(intrinsics[0, 2]),
            float(intrinsics[1, 2]),
        ],
        "skipped_nonfinite_pose": [],
        "skipped_existing": 0,
        "frames_written": 0,
    }
    base = f"{scene}/images"
    for fid in fids:
        stem = os.path.join(out_dir, f"{fid:06d}")
        if os.path.exists(stem + "_cam.npz"):
            stats["skipped_existing"] += 1
            continue
        kf = frame_to_kf[fid]
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = kf_rot[kf] @ opengl_to_opencv
        pose[:3, 3] = kf_pos[kf] * units
        if not np.isfinite(pose).all():
            stats["skipped_nonfinite_pose"].append(fid)
            continue
        color = read_h5(zf, f"{base}/scene_{cam}_final_hdf5/frame.{fid:04d}.color.hdf5").astype(np.float32)
        distance = read_h5(zf, f"{base}/scene_{cam}_geometry_hdf5/frame.{fid:04d}.depth_meters.hdf5")
        entity = read_h5(zf, f"{base}/scene_{cam}_geometry_hdf5/frame.{fid:04d}.render_entity_id.hdf5")
        rgb = tonemap(color, entity.astype(np.int32) != -1)
        Image.fromarray(rgb).save(stem + "_rgb.png")
        np.save(stem + "_depth.npy", planar_depth(distance, focal, width, height))
        np.savez(
            stem + "_cam.npz", intrinsics=intrinsics.astype(np.float32), pose=pose
        )  # last: marks it done
        stats["frames_written"] += 1
    return stats


def convert_scene(src: str, scene: str, frames_by_cam: dict, out_root: str, camera_csv: str) -> list[dict]:
    row = load_camera_rows(camera_csv)[scene]
    intrinsics, _, _ = upstream_intrinsics(row)
    if abs(intrinsics[0, 1]) > 0:
        return [{"scene": scene, "excluded": True, "reason": "nonzero skew (upstream skip rule)"}]
    zf = open_scene_zip(src)
    return [
        convert_camera(zf, scene, cam, sorted(fids), out_root, row)
        for cam, fids in sorted(frames_by_cam.items())
    ]


def frames_from_cache(cache: str) -> dict:
    """``{scene: {cam: {frame ids}}}`` for the frame lists of the subset.

    ``cache`` is either a ``frame_lists.json`` file (what the repo ships, see ``subset/make_frame_lists.py``) or a
    folder with the subset's ``cached_metadata_hypersim_{train,test}.h5`` files.
    """
    by_scene: dict = collections.defaultdict(lambda: collections.defaultdict(set))
    if cache.endswith(".json"):
        with open(cache) as handle:
            sub_scenes = json.load(handle)["sub_scenes"]
        for key, frame_ids in sub_scenes.items():
            scene, cam = key.split("/")  # "<scene>/<cam>"
            by_scene[scene][cam].update(int(f) for f in frame_ids)
        if not by_scene:
            raise FileNotFoundError(f"No sub-scenes in {cache}")
        return by_scene

    import h5py

    cache_dir = cache
    for split in ("train", "test"):
        path = os.path.join(cache_dir, f"cached_metadata_hypersim_{split}.h5")
        if not os.path.exists(path):
            continue
        with h5py.File(path, "r") as handle:
            scenes = [s.decode() for s in handle["scenes"][:]]
            scene_ids = handle["sceneids"][:]
            images = [s.decode() for s in handle["images"][:]]
        for scene_id, name in zip(scene_ids, images):
            scene, cam = scenes[scene_id].split("/")  # "<scene>/<cam>"
            by_scene[scene][cam].add(int(name.split("_")[0]))
    if not by_scene:
        raise FileNotFoundError(f"No cached_metadata_hypersim_{{train,test}}.h5 in {cache_dir}")
    return by_scene


def plan_jobs(manifest_path: str, cache_dir: str, only_scenes: list[str] | None = None) -> dict:
    """``{scene: {cam: [frame ids]}}`` for the manifest's sub-scenes that the frame cache knows."""
    with open(manifest_path) as handle:
        wanted = set(json.load(handle)["selected_scenes"])
    jobs: dict = {}
    for scene, cams in sorted(frames_from_cache(cache_dir).items()):
        if only_scenes and scene not in only_scenes:
            continue
        frames = {cam: sorted(ids) for cam, ids in cams.items() if f"{scene}/{cam}" in wanted}
        if frames:
            jobs[scene] = frames
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True, help="_subset_manifest_hypersim*.json")
    parser.add_argument(
        "--frame-cache",
        required=True,
        help="frame_lists.json, or a folder with cached_metadata_hypersim_*.h5",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scenes", nargs="*", default=None, help="only these scenes (for a test)")
    parser.add_argument("--local-zip-dir", default="", help="use <dir>/<scene>.zip when it exists")
    parser.add_argument("--camera-csv", default="", help="default: <out>/_metadata_camera_parameters.csv")
    parser.add_argument("--report", default="", help="default: <out>/_report.jsonl")
    args = parser.parse_args()

    camera_csv = args.camera_csv or os.path.join(args.out, "_metadata_camera_parameters.csv")
    report = args.report or os.path.join(args.out, "_report.jsonl")
    jobs = plan_jobs(args.manifest, args.frame_cache, args.scenes)
    if not jobs:
        raise SystemExit("Nothing to convert: the manifest and the frame cache share no sub-scenes.")
    os.makedirs(args.out, exist_ok=True)
    load_camera_rows(camera_csv)  # download once, before the workers start
    print(
        f"scenes={len(jobs)} sub-scenes={sum(len(v) for v in jobs.values())} "
        f"frames={sum(len(f) for v in jobs.values() for f in v.values())}",
        flush=True,
    )

    start = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for scene, frames in jobs.items():
            local = os.path.join(args.local_zip_dir, f"{scene}.zip") if args.local_zip_dir else ""
            src = local if local and os.path.exists(local) else SCENE_URL.format(scene=scene)
            futures[pool.submit(convert_scene, src, scene, frames, args.out, camera_csv)] = scene
        for future in as_completed(futures):
            scene = futures[future]
            done += 1
            try:
                stats = future.result()
                with open(report, "a") as handle:
                    for item in stats:
                        handle.write(json.dumps(item) + "\n")
                print(f"[{done}/{len(jobs)}] {scene} ok ({time.time() - start:.0f}s)", flush=True)
            except Exception:
                print(f"[{done}/{len(jobs)}] {scene} FAILED\n{traceback.format_exc()}", flush=True)
                with open(report, "a") as handle:
                    handle.write(json.dumps({"scene": scene, "error": traceback.format_exc()[-800:]}) + "\n")
    print(f"finished in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
