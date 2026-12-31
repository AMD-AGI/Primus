###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Convert a subset of TartanAir (public, BSD-3, Hugging Face ``theairlabcmu/tartanair``).

Reads only the chosen frames out of the remote ``image_left.zip`` and ``depth_left.zip`` of each
environment and difficulty level, so a subset costs a few GB, not the full archives.

    python -m primus.backends.vision.data_prep.tartanair --out /data/tartanair \
        --envs japanesealley,carwelding,endofworld --level Hard

Output: ``<out>/<env>_<level>/<trajectory>/NNNNNN_{rgb.png,depth.npy,cam.npz}``.
TartanAir depth is metric. Intrinsics are the fixed TartanAir pinhole (fx = fy = 320, cx = 320, cy = 240).
Sky and other far pixels (depth above ``--max-depth``) are written as invalid (0).
"""

from __future__ import annotations

import argparse
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from primus.backends.vision.data_prep.remote_zip import open_remote_zip

HF_BASE = "https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/main"
INTRINSICS = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
# TartanAir camera axes are x forward, y right, z down. OpenCV camera axes are x right, y down, z forward.
# A point in OpenCV camera axes (xc, yc, zc) has TartanAir camera axes (zc, xc, yc).
_CV_TO_NED_CAMERA = np.array(
    [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)


def quaternion_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose_line_to_opencv_c2w(values) -> np.ndarray:
    """One ``pose_left.txt`` line (tx ty tz qx qy qz qw) to a camera-to-world matrix with OpenCV axes."""
    tx, ty, tz, qx, qy, qz, qw = (float(v) for v in values)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = quaternion_to_matrix(qx, qy, qz, qw)
    pose[:3, 3] = (tx, ty, tz)
    return (pose @ _CV_TO_NED_CAMERA).astype(np.float32)


def select_indices(num_frames: int, stride: int, max_frames: int) -> list[int]:
    return list(range(0, num_frames, max(stride, 1)))[: max(max_frames, 0)]


class _Reader(threading.local):
    """Per-thread zip handles, because a remote file keeps its own read position."""

    image_zip = None
    depth_zip = None


def convert_environment(
    env: str,
    level: str,
    out_root: str,
    *,
    trajectories: int,
    stride: int,
    max_frames: int,
    max_depth: float,
    workers: int,
) -> int:
    image_url = f"{HF_BASE}/{env}/{level}/image_left.zip"
    depth_url = f"{HF_BASE}/{env}/{level}/depth_left.zip"
    main_zip = open_remote_zip(image_url)
    names = main_zip.namelist()
    prefix = f"{env}/{level}/"
    found = {n[len(prefix) :].split("/")[0] for n in names if n.startswith(prefix)}
    trajectory_ids = sorted(t for t in found if t.startswith("P"))[: max(trajectories, 0)]
    local = _Reader()
    written = 0

    def work(job):
        traj, frame_idx, pose, index = job
        if local.image_zip is None:
            local.image_zip = open_remote_zip(image_url)
            local.depth_zip = open_remote_zip(depth_url)
        stem = f"{frame_idx:06d}"
        rgb_bytes = local.image_zip.read(f"{prefix}{traj}/image_left/{stem}_left.png")
        depth = np.load(io.BytesIO(local.depth_zip.read(f"{prefix}{traj}/depth_left/{stem}_left_depth.npy")))
        depth = depth.astype(np.float32)
        depth[~np.isfinite(depth) | (depth > max_depth) | (depth <= 0)] = 0.0
        out_dir = os.path.join(out_root, f"{env}_{level}", traj)
        with open(os.path.join(out_dir, f"{index:06d}_rgb.png"), "wb") as handle:
            handle.write(rgb_bytes)
        np.save(os.path.join(out_dir, f"{index:06d}_depth.npy"), depth)
        np.savez(os.path.join(out_dir, f"{index:06d}_cam.npz"), intrinsics=INTRINSICS, pose=pose)
        return 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for traj in trajectory_ids:
            pose_lines = main_zip.read(f"{prefix}{traj}/pose_left.txt").decode().strip().splitlines()
            indices = select_indices(len(pose_lines), stride, max_frames)
            out_dir = os.path.join(out_root, f"{env}_{level}", traj)
            os.makedirs(out_dir, exist_ok=True)
            jobs = [
                (traj, i, pose_line_to_opencv_c2w(pose_lines[i].split()), n) for n, i in enumerate(indices)
            ]
            written += sum(pool.map(work, jobs))
            print(f"[tartanair] {env}/{level}/{traj}: {len(indices)} frames", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--envs", required=True, help="comma separated, e.g. japanesealley,carwelding")
    parser.add_argument("--level", default="Hard", choices=["Easy", "Hard"])
    parser.add_argument("--trajectories", type=int, default=3, help="trajectories per environment")
    parser.add_argument("--stride", type=int, default=3, help="keep every Nth frame")
    parser.add_argument("--max-frames", type=int, default=160, help="frames kept per trajectory")
    parser.add_argument("--max-depth", type=float, default=200.0, help="depth above this is marked invalid")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    total = 0
    for env in [e.strip() for e in args.envs.split(",") if e.strip()]:
        total += convert_environment(
            env,
            args.level,
            args.out,
            trajectories=args.trajectories,
            stride=args.stride,
            max_frames=args.max_frames,
            max_depth=args.max_depth,
            workers=args.workers,
        )
    print(f"[tartanair] wrote {total} frames under {args.out}")


if __name__ == "__main__":
    main()
