###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Write the HyperSim frame lists of the 20% subset as one plain JSON file.

    python3 examples/vision/benchmark/subset/make_frame_lists.py <folder with cached_metadata_hypersim_*.h5> \
        examples/vision/benchmark/subset/frame_lists.json

The subset ships these lists as two HDF5 files. ``data_prep/hypersim.py`` reads the JSON instead, so the repo
does not need binary files. The JSON holds the same frame ids for every sub-scene ``<scene>/<cam>``.
Needs h5py. Run it once inside the Primus container.
"""

import collections
import json
import os
import sys

import h5py


def read_h5_lists(folder: str) -> dict:
    by_sub_scene: dict = collections.defaultdict(set)
    for split in ("train", "test"):
        path = os.path.join(folder, f"cached_metadata_hypersim_{split}.h5")
        with h5py.File(path, "r") as handle:
            scenes = [s.decode() for s in handle["scenes"][:]]
            scene_ids = handle["sceneids"][:]
            images = [s.decode() for s in handle["images"][:]]
        for scene_id, name in zip(scene_ids, images):
            by_sub_scene[scenes[scene_id]].add(int(name.split("_")[0]))
    return by_sub_scene


def main() -> None:
    folder, out = sys.argv[1], sys.argv[2]
    by_sub_scene = read_h5_lists(folder)
    payload = {
        "description": (
            "Frame ids of the HyperSim part of the HunyuanWorld-Mirror 20% subset (amd/hywm-3dwm-subset20), one list "
            "per sub-scene <scene>/<cam>. Copied from the subset's cached_metadata_hypersim_{train,test}.h5 by "
            "make_frame_lists.py."
        ),
        "sub_scenes": {key: sorted(ids) for key, ids in sorted(by_sub_scene.items())},
    }
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    frames = sum(len(v) for v in payload["sub_scenes"].values())
    print(f"wrote {out}: {len(payload['sub_scenes'])} sub-scenes, {frames} frames")


if __name__ == "__main__":
    main()
