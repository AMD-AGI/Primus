###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import json
import os

import pytest

from primus.backends.vision.data_prep.split import make_split, split_scenes


def test_split_is_by_scene_seeded_and_never_empty():
    scenes = [f"ai_{i:03d}" for i in range(30)]
    train, val = split_scenes(scenes, 0.1, seed=42)
    assert len(val) == 3 and len(train) == 27
    assert not set(train) & set(val)
    assert (train, val) == split_scenes(list(reversed(scenes)), 0.1, seed=42)
    assert split_scenes(scenes, 0.1, seed=1)[1] != val
    # Tiny sets still keep one scene on each side.
    train, val = split_scenes(["a", "b", "c"], 0.01, seed=0)
    assert len(val) == 1 and len(train) == 2
    with pytest.raises(ValueError):
        split_scenes(["only"], 0.1, seed=0)


def test_make_split_links_whole_scenes(tmp_path):
    src = tmp_path / "src"
    for scene in ("ai_001", "ai_002", "ai_003", "ai_004"):
        (src / scene / "cam_00").mkdir(parents=True)
        (src / scene / "cam_00" / "000000_rgb.png").write_bytes(b"x")
    (src / "cached_metadata_hypersim_train.h5").write_bytes(b"cache")
    out = tmp_path / "out"
    record = make_split(str(src), str(out), 0.25, seed=7)
    assert len(record["val"]) == 1 and len(record["train"]) == 3
    for name in record["train"]:
        assert os.path.islink(out / "train" / name)
        assert (out / "train" / name / "cam_00" / "000000_rgb.png").is_file()
    assert not (out / "train" / "cached_metadata_hypersim_train.h5").exists()
    assert sorted(os.listdir(out / "val")) == record["val"]
    assert json.loads((out / "split.json").read_text())["val"] == record["val"]


def test_volume_split_keeps_volumes_together_and_rerun_replaces_links(tmp_path):
    from primus.backends.vision.data_prep.split import volume_of

    assert volume_of("ai_004_006") == "ai_004" and volume_of("ai_004") == "ai_004"
    src = tmp_path / "src"
    scenes = [f"ai_{v:03d}_{s:03d}" for v in range(1, 11) for s in range(1, 1 + (v % 3) + 1)]
    for scene in scenes:
        (src / scene).mkdir(parents=True)
    out = tmp_path / "out"
    record = make_split(str(src), str(out), 0.2, seed=3, by_volume=True)
    assert len(record["val_volumes"]) == 2
    assert not {volume_of(s) for s in record["train"]} & {volume_of(s) for s in record["val"]}
    assert sorted(record["train"] + record["val"]) == sorted(scenes)
    # A re-run with another seed leaves exactly the new split on disk, and real files are untouched.
    (out / "train" / "keep.txt").write_text("x")
    record2 = make_split(str(src), str(out), 0.2, seed=4, by_volume=True)
    assert sorted(n for n in os.listdir(out / "val")) == record2["val"]
    assert sorted(n for n in os.listdir(out / "train") if n != "keep.txt") == record2["train"]
    assert (out / "train" / "keep.txt").exists()


def test_tartanair_pose_maps_the_forward_axis_to_opencv_z():
    np = pytest.importorskip("numpy")
    from primus.backends.vision.data_prep.tartanair import (
        pose_line_to_opencv_c2w,
        select_indices,
    )

    # Identity rotation, camera at (1, 2, 3). TartanAir looks along +x (north).
    c2w = pose_line_to_opencv_c2w(["1", "2", "3", "0", "0", "0", "1"])
    assert np.allclose(c2w[:3, 3], [1, 2, 3])
    # The OpenCV optical axis (0, 0, 1) points along the TartanAir forward axis (+x) in the world.
    assert np.allclose(c2w[:3, :3] @ np.array([0, 0, 1.0]), [1, 0, 0])
    # OpenCV x (right) is TartanAir y (east), OpenCV y (down) is TartanAir z (down).
    assert np.allclose(c2w[:3, :3] @ np.array([1.0, 0, 0]), [0, 1, 0])
    assert np.allclose(c2w[:3, :3] @ np.array([0, 1.0, 0]), [0, 0, 1])
    assert np.isclose(np.linalg.det(c2w[:3, :3]), 1.0)
    assert select_indices(10, 3, 3) == [0, 3, 6]
    assert select_indices(5, 1, 100) == [0, 1, 2, 3, 4]


def test_tum_association_uses_the_nearest_depth_and_pose():
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from primus.backends.vision.data_prep.tum_rgbd import associate, nearest

    rgb = [(1.00, ["rgb/a.png"]), (2.00, ["rgb/b.png"]), (3.00, ["rgb/c.png"])]
    depth = [(1.01, ["depth/a.png"]), (2.5, ["depth/x.png"]), (2.99, ["depth/c.png"])]
    poses = [(0.995, ["0"] * 7), (2.01, ["1"] * 7), (3.0, ["2"] * 7)]
    matches = associate(rgb, depth, poses, max_gap=0.02)
    # b.png has no depth within 20 ms, so it is dropped.
    assert [m[0] for m in matches] == ["rgb/a.png", "rgb/c.png"]
    assert [m[1] for m in matches] == ["depth/a.png", "depth/c.png"]
    assert [m[2][0] for m in matches] == ["0", "2"]
    import numpy as np

    assert nearest(np.array([1.0, 2.0]), 5.0, 0.02) is None
