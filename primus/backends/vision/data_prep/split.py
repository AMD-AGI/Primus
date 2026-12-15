###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Split a dataset root into train and validation roots, using symlinks.

    python -m primus.backends.vision.data_prep.split --src /data/hypersim --out /data/splits/hypersim \
        --val-fraction 0.1 --group-by-volume

Makes ``<out>/train`` and ``<out>/val``. Each holds one symlink per top-level scene directory of
``--src``, so a scene (with all its cameras or trajectories) is entirely in one split and nothing is
copied. Re-running removes the symlinks of an earlier run first, and the loader's ``cached_metadata_*.h5``
scene index in ``train`` and ``val`` so it is rebuilt for the new split. No other file is touched.

``--group-by-volume`` keeps every scene of one Hypersim volume (``ai_004_006`` belongs to volume
``ai_004``) in the same split, because scenes of one volume share their 3D assets and a scene-level
split would leak them into validation. The choice is seeded and written to ``<out>/split.json``. Point
``data.hypersim_dir`` (or a ``FrameFolder_Multi`` ROOT) at ``train`` and ``data.val_hypersim_dir`` at ``val``.
"""

from __future__ import annotations

import argparse
import json
import os
import random


def volume_of(scene: str) -> str:
    """``ai_004_006`` -> ``ai_004``. Names without a trailing ``_<scene>`` are their own volume."""
    parts = scene.split("_")
    return "_".join(parts[:-1]) if len(parts) > 2 else scene


def group_by_volume(scenes: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for scene in sorted(scenes):
        groups.setdefault(volume_of(scene), []).append(scene)
    return groups


def split_scenes(
    scenes: list[str], val_fraction: float, seed: int, min_val: int = 1, by_volume: bool = False
) -> tuple[list, list]:
    """Pick the validation scenes. With ``by_volume`` the unit that is sampled is a whole volume."""
    groups = group_by_volume(scenes) if by_volume else {scene: [scene] for scene in sorted(scenes)}
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("Need at least two scenes (or volumes) to make a train and a validation split.")
    count = min(max(int(round(len(keys) * val_fraction)), min_val), len(keys) - 1)
    val_keys = set(random.Random(seed).sample(keys, count))
    val = sorted(scene for key in val_keys for scene in groups[key])
    train = sorted(scene for key in keys if key not in val_keys for scene in groups[key])
    return train, val


def _clear_links(directory: str) -> None:
    """Remove the symlinks and the loader's scene index of an earlier run. Other files are left alone.

    The Hypersim loader caches its scene list as ``cached_metadata_*.h5`` in the split directory, so an index
    left from an earlier split would still list that split's scenes.
    """
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.islink(path):
            os.remove(path)
        elif os.path.isfile(path) and name.startswith("cached_metadata_") and name.endswith(".h5"):
            os.remove(path)


def make_split(
    src: str, out: str, val_fraction: float, seed: int, min_val: int = 1, by_volume: bool = False
) -> dict:
    scenes = [
        name
        for name in sorted(os.listdir(src))
        if os.path.isdir(os.path.join(src, name)) and not name.startswith(("_", "."))
    ]
    train, val = split_scenes(scenes, val_fraction, seed, min_val, by_volume)
    for split, names in (("train", train), ("val", val)):
        target = os.path.join(out, split)
        os.makedirs(target, exist_ok=True)
        _clear_links(target)
        for name in names:
            os.symlink(os.path.abspath(os.path.join(src, name)), os.path.join(target, name))
    record = {
        "src": os.path.abspath(src),
        "seed": seed,
        "val_fraction": val_fraction,
        "group_by_volume": by_volume,
        "train": train,
        "val": val,
    }
    if by_volume:
        record["val_volumes"] = sorted({volume_of(scene) for scene in val})
        record["train_volumes"] = sorted({volume_of(scene) for scene in train})
    with open(os.path.join(out, "split.json"), "w") as handle:
        json.dump(record, handle, indent=1)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--min-val", type=int, default=1, help="at least this many validation scenes/volumes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-by-volume", action="store_true", help="keep all scenes of a Hypersim volume together"
    )
    args = parser.parse_args()
    record = make_split(args.src, args.out, args.val_fraction, args.seed, args.min_val, args.group_by_volume)
    print(f"[split] train={len(record['train'])} val={len(record['val'])} scenes -> {args.out}")
    print(f"[split] val scenes: {', '.join(record['val'])}")


if __name__ == "__main__":
    main()
