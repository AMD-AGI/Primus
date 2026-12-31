#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# Build the HyperSim 20% folder and its train / held-out split for the WorldMirror benchmark.
#
#   OUT=/data/hypersim_sub20 bash examples/vision/benchmark/prepare_hypersim.sh
#
# MANIFEST and FRAME_CACHE default to the copies in examples/vision/benchmark/subset/ (no download needed).
#
# Step 1 downloads only the needed frames of the 131 HyperSim scenes from Apple (range requests, nothing large is
#        stored) and converts them to <OUT>/hypersim/<scene>/<cam>/NNNNNN_{rgb.png,depth.npy,cam.npz}.
#        About 57 GB and 14,571 frames. It needs numpy, h5py and Pillow, and resumes if it is stopped.
# Step 2 splits that folder by HyperSim volume (seed 42, 10% of the volumes held out) into
#        <OUT>/split/train and <OUT>/split/val, as symlinks, and writes <OUT>/split/split.json.
#
# Then train with HYPERSIM_TRAIN_DIR=<OUT>/split/train and HYPERSIM_VAL_DIR=<OUT>/split/val.
#
# MANIFEST: the HyperSim part of the 20% subset manifest (the 152 selected sub-scenes). Copied from the
#           HunyuanWorld-Mirror 20% subset (amd/hywm-3dwm-subset20) into subset/hypersim_manifest.json.
# FRAME_CACHE: the frame ids of every sub-scene, as subset/frame_lists.json (made by subset/make_frame_lists.py
#           from the subset's cached_metadata_hypersim_{train,test}.h5).

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MANIFEST=${MANIFEST:-$HERE/subset/hypersim_manifest.json}
FRAME_CACHE=${FRAME_CACHE:-$HERE/subset/frame_lists.json}
OUT=${OUT:?set OUT}
WORKERS=${WORKERS:-8}

python3 -m primus.backends.vision.data_prep.hypersim \
    --manifest "$MANIFEST" --frame-cache "$FRAME_CACHE" --out "$OUT/hypersim" --workers "$WORKERS"

python3 -m primus.backends.vision.data_prep.split \
    --src "$OUT/hypersim" --out "$OUT/split" --val-fraction 0.1 --seed 42 --group-by-volume
