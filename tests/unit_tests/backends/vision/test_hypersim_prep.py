###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import io
import json
import zipfile

import pytest

np = pytest.importorskip("numpy")
h5py = pytest.importorskip("h5py")
pytest.importorskip("PIL")

from primus.backends.vision.data_prep import hypersim  # noqa: E402

WIDTH, HEIGHT = 16, 12


def _row(scene="ai_001_001", skew=0.0):
    focal_ndc_x = 2 * 14.0 / WIDTH  # fx = 14 px
    focal_ndc_y = 2 * 14.0 / HEIGHT
    row = {
        "scene_name": scene,
        "settings_output_img_width": str(WIDTH),
        "settings_output_img_height": str(HEIGHT),
    }
    for i in range(4):
        for j in range(4):
            row[f"M_proj_{i}{j}"] = "0"
    row.update({"M_proj_00": str(focal_ndc_x), "M_proj_11": str(focal_ndc_y), "M_proj_01": str(skew)})
    return row


def _h5_bytes(array):
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as handle:
        handle.create_dataset("dataset", data=array)
    return buffer.getvalue()


def _scene_zip(path, scene, cam, fid):
    rng = np.random.default_rng(0)
    distance = rng.uniform(1.0, 3.0, size=(HEIGHT, WIDTH)).astype(np.float32)
    entity = np.ones((HEIGHT, WIDTH), dtype=np.int32)
    entity[0, 0] = -1
    color = rng.uniform(0.0, 2.0, size=(HEIGHT, WIDTH, 3)).astype(np.float16)
    units = "parameter_name,parameter_value\nmeters_per_asset_unit,0.5\n"
    entries = {
        f"{scene}/_detail/metadata_scene.csv": units.encode(),
        f"{scene}/_detail/{cam}/camera_keyframe_frame_indices.hdf5": _h5_bytes(np.array([fid])),
        f"{scene}/_detail/{cam}/camera_keyframe_positions.hdf5": _h5_bytes(np.array([[2.0, 4.0, 6.0]])),
        f"{scene}/_detail/{cam}/camera_keyframe_orientations.hdf5": _h5_bytes(np.eye(3)[None]),
        f"{scene}/images/scene_{cam}_final_hdf5/frame.{fid:04d}.color.hdf5": _h5_bytes(color),
        f"{scene}/images/scene_{cam}_geometry_hdf5/frame.{fid:04d}.depth_meters.hdf5": _h5_bytes(distance),
        f"{scene}/images/scene_{cam}_geometry_hdf5/frame.{fid:04d}.render_entity_id.hdf5": _h5_bytes(entity),
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return distance


def test_intrinsics_follow_the_projection_matrix():
    intrinsics, width, height = hypersim.upstream_intrinsics(_row())
    assert (width, height) == (WIDTH, HEIGHT)
    np.testing.assert_allclose(
        intrinsics, [[14.0, 0.0, WIDTH / 2], [0.0, 14.0, HEIGHT / 2], [0.0, 0.0, 1.0]], atol=1e-9
    )
    skewed, _, _ = hypersim.upstream_intrinsics(_row(skew=0.1))
    assert abs(skewed[0, 1]) > 0


def test_planar_depth_inverts_the_pixel_ray():
    focal = 14.0
    xg = np.arange(WIDTH) + 0.5 - WIDTH / 2.0
    yg = np.arange(HEIGHT) + 0.5 - HEIGHT / 2.0
    ray = np.sqrt(xg[None, :] ** 2 + yg[:, None] ** 2 + focal**2) / focal
    distance = 2.5 * ray  # a flat wall 2.5 m in front of the camera
    np.testing.assert_allclose(hypersim.planar_depth(distance, focal, WIDTH, HEIGHT), 2.5, rtol=1e-6)


def test_tonemap_puts_the_90th_percentile_at_point_eight():
    color = np.full((4, 4, 3), 0.5, dtype=np.float32)
    rgb = hypersim.tonemap(color, np.ones((4, 4), dtype=bool))
    assert rgb.dtype == np.uint8 and abs(int(rgb[0, 0, 0]) - 204) <= 1
    # No valid pixel: the scale stays 1, so the output is the gamma-corrected input.
    dark = hypersim.tonemap(color, np.zeros((4, 4), dtype=bool))
    assert abs(int(dark[0, 0, 0]) - int((0.5 ** (1 / 2.2)) * 255)) <= 1


def test_plan_jobs_keeps_manifest_sub_scenes_and_cached_frames(tmp_path):
    for split, items in {"train": [(0, 0), (0, 1)], "test": [(1, 5)]}.items():
        with h5py.File(tmp_path / f"cached_metadata_hypersim_{split}.h5", "w") as handle:
            handle["scenes"] = np.array([b"ai_001_001/cam_00", b"ai_001_001/cam_01"])
            handle["sceneids"] = np.array([sid for sid, _ in items])
            handle["images"] = np.array([f"{fid:06d}_rgb.png".encode() for _, fid in items])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"selected_scenes": ["ai_001_001/cam_00", "ai_009_009/cam_00"]}))
    jobs = hypersim.plan_jobs(str(manifest), str(tmp_path))
    # Both train rows are cam_00 frames. cam_01 (frame 5) is not in the manifest, ai_009_009 not in the cache.
    assert jobs == {"ai_001_001": {"cam_00": [0, 1]}}
    with pytest.raises(FileNotFoundError):
        hypersim.frames_from_cache(str(tmp_path / "missing"))


def test_convert_scene_writes_the_loader_layout(tmp_path):
    scene, cam, fid = "ai_001_001", "cam_00", 3
    distance = _scene_zip(tmp_path / f"{scene}.zip", scene, cam, fid)
    csv_path = tmp_path / "cameras.csv"
    row = _row(scene)
    csv_path.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n")
    hypersim._CAMERA_ROWS = None
    out = tmp_path / "out"
    stats = hypersim.convert_scene(
        str(tmp_path / f"{scene}.zip"), scene, {cam: [fid]}, str(out), str(csv_path)
    )
    assert stats[0]["frames_written"] == 1

    stem = out / scene / cam / f"{fid:06d}"
    camera = np.load(str(stem) + "_cam.npz")
    np.testing.assert_allclose(camera["intrinsics"][0, 0], 14.0, atol=1e-5)
    np.testing.assert_allclose(camera["pose"][:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-6)
    np.testing.assert_allclose(camera["pose"][:3, 3], [1.0, 2.0, 3.0])  # position * meters_per_asset_unit
    depth = np.load(str(stem) + "_depth.npy")
    assert depth.shape == (HEIGHT, WIDTH) and depth.dtype == np.float32
    assert np.all(depth <= distance + 1e-6)  # planar depth is never longer than the distance
    from PIL import Image

    assert Image.open(str(stem) + "_rgb.png").size == (WIDTH, HEIGHT)

    # A second run finds the finished frame and does not redo it.
    again = hypersim.convert_scene(
        str(tmp_path / f"{scene}.zip"), scene, {cam: [fid]}, str(out), str(csv_path)
    )
    assert again[0]["frames_written"] == 0 and again[0]["skipped_existing"] == 1


def test_scene_with_skew_is_excluded(tmp_path):
    csv_path = tmp_path / "cameras.csv"
    row = _row("ai_002_002", skew=0.2)
    csv_path.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n")
    hypersim._CAMERA_ROWS = None
    stats = hypersim.convert_scene(
        "unused.zip", "ai_002_002", {"cam_00": [0]}, str(tmp_path / "o"), str(csv_path)
    )
    assert stats[0]["excluded"] is True


def test_frame_lists_json_gives_the_same_plan_as_the_h5_cache(tmp_path):
    for split, items in {"train": [(0, 0), (0, 1)], "test": [(1, 5)]}.items():
        with h5py.File(tmp_path / f"cached_metadata_hypersim_{split}.h5", "w") as handle:
            handle["scenes"] = np.array([b"ai_001_001/cam_00", b"ai_001_001/cam_01"])
            handle["sceneids"] = np.array([sid for sid, _ in items])
            handle["images"] = np.array([f"{fid:06d}_rgb.png".encode() for _, fid in items])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"selected_scenes": ["ai_001_001/cam_00", "ai_009_009/cam_00"]}))
    from_h5 = hypersim.plan_jobs(str(manifest), str(tmp_path))

    lists = tmp_path / "frame_lists.json"
    lists.write_text(json.dumps({"sub_scenes": {"ai_001_001/cam_00": [1, 0], "ai_001_001/cam_01": [5]}}))
    assert hypersim.plan_jobs(str(manifest), str(lists)) == from_h5 == {"ai_001_001": {"cam_00": [0, 1]}}
