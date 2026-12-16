###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Convert TUM RGB-D "freiburg3" sequences (public, CC BY 4.0, cvg.cit.tum.de/data/datasets/rgbd-dataset).

    python -m primus.backends.vision.data_prep.tum_rgbd --out /data/tum \
        --sequences rgbd_dataset_freiburg3_long_office_household,rgbd_dataset_freiburg3_structure_texture_far

Only freiburg3 is supported: its images are already undistorted (all distortion coefficients are 0),
so the published pinhole intrinsics are exact. freiburg1 and freiburg2 need an undistortion step first.
Output: ``<out>/<sequence>/0/NNNNNN_{rgb.png,depth.npy,cam.npz}``. Depth is metric (16-bit PNG / 5000).
The ground-truth pose is the camera pose in the motion-capture frame, with the OpenCV optical axes.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import tarfile
import urllib.request

import cv2
import numpy as np

from primus.backends.vision.data_prep.tartanair import quaternion_to_matrix

BASE_URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg3"
# freiburg3 calibration from the dataset page (RGB camera, undistorted).
INTRINSICS = np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]], dtype=np.float32)
DEPTH_SCALE = 5000.0


def read_list(path: str) -> list[tuple[float, list[str]]]:
    """Rows of a TUM text file as (timestamp, remaining fields), skipping comments."""
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            rows.append((float(fields[0]), fields[1:]))
    return rows


def nearest(times: np.ndarray, value: float, max_gap: float) -> int | None:
    """Index of the timestamp closest to ``value`` within ``max_gap`` seconds, else None."""
    if len(times) == 0:
        return None
    index = int(np.searchsorted(times, value))
    best = None
    for candidate in (index - 1, index):
        if 0 <= candidate < len(times) and abs(times[candidate] - value) <= max_gap:
            if best is None or abs(times[candidate] - value) < abs(times[best] - value):
                best = candidate
    return best


def associate(rgb, depth, poses, max_gap: float = 0.02) -> list[tuple[str, str, list[str]]]:
    """Match each RGB frame to its nearest depth frame and ground-truth pose."""
    depth_times = np.array([t for t, _ in depth])
    pose_times = np.array([t for t, _ in poses])
    matches = []
    for stamp, fields in rgb:
        d = nearest(depth_times, stamp, max_gap)
        p = nearest(pose_times, stamp, max_gap)
        if d is None or p is None:
            continue
        matches.append((fields[0], depth[d][1][0], poses[p][1]))
    return matches


def pose_fields_to_c2w(fields: list[str]) -> np.ndarray:
    tx, ty, tz, qx, qy, qz, qw = (float(v) for v in fields[:7])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = quaternion_to_matrix(qx, qy, qz, qw)
    pose[:3, 3] = (tx, ty, tz)
    return pose.astype(np.float32)


def download(name: str, work_dir: str) -> str:
    os.makedirs(work_dir, exist_ok=True)
    archive = os.path.join(work_dir, f"{name}.tgz")
    if not os.path.exists(archive):
        partial = archive + ".part"
        urllib.request.urlretrieve(f"{BASE_URL}/{name}.tgz", partial)
        os.replace(partial, archive)
    return archive


def convert_sequence(
    name: str, out_root: str, work_dir: str, *, stride: int, max_frames: int, max_depth: float
) -> int:
    if "freiburg3" not in name:
        raise ValueError(f"{name}: only freiburg3 sequences are undistorted. Use one of those.")
    archive = download(name, work_dir)
    extract_dir = os.path.join(work_dir, name)
    if not os.path.isdir(extract_dir):
        with tarfile.open(archive) as handle:
            try:
                handle.extractall(work_dir, filter="data")
            except TypeError:  # Python before 3.12 has no extraction filter
                handle.extractall(work_dir)
    rgb = read_list(os.path.join(extract_dir, "rgb.txt"))
    depth = read_list(os.path.join(extract_dir, "depth.txt"))
    poses = read_list(os.path.join(extract_dir, "groundtruth.txt"))
    matches = associate(rgb, depth, poses)[:: max(stride, 1)][: max(max_frames, 0)]
    out_dir = os.path.join(out_root, name, "0")
    os.makedirs(out_dir, exist_ok=True)
    for index, (rgb_file, depth_file, pose_fields) in enumerate(matches):
        shutil.copyfile(os.path.join(extract_dir, rgb_file), os.path.join(out_dir, f"{index:06d}_rgb.png"))
        raw = cv2.imread(os.path.join(extract_dir, depth_file), cv2.IMREAD_UNCHANGED)
        meters = raw.astype(np.float32) / DEPTH_SCALE
        meters[(meters <= 0) | (meters > max_depth) | ~np.isfinite(meters)] = 0.0
        np.save(os.path.join(out_dir, f"{index:06d}_depth.npy"), meters)
        np.savez(
            os.path.join(out_dir, f"{index:06d}_cam.npz"),
            intrinsics=INTRINSICS,
            pose=pose_fields_to_c2w(pose_fields),
        )
    print(f"[tum] {name}: {len(matches)} frames", flush=True)
    return len(matches)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--sequences", required=True, help="comma separated freiburg3 sequence names")
    parser.add_argument("--work-dir", default=None, help="scratch for archives (default <out>/_raw)")
    parser.add_argument("--stride", type=int, default=5, help="keep every Nth matched frame")
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--max-depth", type=float, default=8.0, help="depth above this is marked invalid")
    parser.add_argument(
        "--keep-raw", action="store_true", help="keep the archives and extracted folders this run created"
    )
    args = parser.parse_args()
    work_dir = args.work_dir or os.path.join(args.out, "_raw")
    work_dir_existed = os.path.isdir(work_dir)
    created: list[str] = []
    total = 0
    for name in [s.strip() for s in args.sequences.split(",") if s.strip()]:
        raw = [os.path.join(work_dir, f"{name}.tgz"), os.path.join(work_dir, name)]
        created += [path for path in raw if not os.path.exists(path)]
        total += convert_sequence(
            name,
            args.out,
            work_dir,
            stride=args.stride,
            max_frames=args.max_frames,
            max_depth=args.max_depth,
        )
    if not args.keep_raw:
        # Only what this run downloaded or extracted. Files already in --work-dir are never removed.
        for path in created:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.isfile(path):
                os.remove(path)
        if not work_dir_existed:
            with contextlib.suppress(OSError):
                os.rmdir(work_dir)
    print(f"[tum] wrote {total} frames under {args.out}")


if __name__ == "__main__":
    main()
