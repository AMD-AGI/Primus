#!/usr/bin/env python3
"""Shard lists of the FLUX study subset (Plan B). usage: flux_shards.py <list>|files_<list>|stats
train130: 130 of the 4,762 CC12M shards, evenly spread: round(i * 4762 / 130), i = 0..129
train16:  entries round(j * 130 / 16), j = 0..15, of train130 (16 shards, evenly spread) = the first download / smoke subset
train_rest: train130 minus train16 (114 shards)
train570: single-epoch set (2,048 steps x GBS 64 = 131,072 samples, each seen once): the 130 shards of train130 (already
          downloaded, reused) + 440 more taken evenly from the 570-grid round(i * 4762 / 570), i = 0..569, minus train130
          (552 candidates; entry round(j * 552 / 440), j = 0..439), sorted by shard index. ~570 x 231 = ~131.6k rows
train570_new: train570 minus train130 (440 shards to download)
coco:     4 of the 129 COCO shards, spread: 0, 43, 86, 128 (all 8 timesteps must be present: make_subset.py stats)"""
import sys

T130 = [round(i * 4762 / 130) for i in range(130)]
T16 = [T130[round(j * 130 / 16)] for j in range(16)]
_G570 = [i for i in (round(k * 4762 / 570) for k in range(570)) if i not in set(T130)]
T570_NEW = [_G570[round(j * len(_G570) / 440)] for j in range(440)]
T570 = sorted(set(T130) | set(T570_NEW))
assert len(T570) == 570 and len(T570_NEW) == 440
L = {"train130": T130, "train16": T16, "train_rest": [i for i in T130 if i not in T16], "coco": [0, 43, 86, 128],
     "train570": T570, "train570_new": T570_NEW}
w = sys.argv[1]
if w == "stats":
    mb = 2.165  # MB per sample; ~231 samples per CC12M shard
    for k in ("train130", "train570", "train570_new"):
        n = len(L[k])
        print(f"{k}: {n} shards, ~{n * 231:,} samples, ~{n * 231 * mb / 1000:.1f} GB")
    gaps = [b - a for a, b in zip(T570, T570[1:])]
    print(f"train570 spacing: min {min(gaps)} max {max(gaps)} mean {sum(gaps) / len(gaps):.2f} (4762/570 = {4762 / 570:.2f})")
elif w.startswith("files_"):
    print(",".join(f"data-{i:05d}-of-04762.arrow" for i in L[w[6:]]))
else:
    print(",".join(str(i) for i in L[w]))
