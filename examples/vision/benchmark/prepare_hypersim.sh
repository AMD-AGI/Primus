#!/bin/bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# Build the HyperSim 20% folder and its train / held-out split for the WorldMirror benchmark.
#
#   MANIFEST=/data/hywm-3dwm-subset20/_subset_manifest_hypersim.dryrun.json \
#   FRAME_CACHE=/data/hywm-3dwm-sub20/hypersim \
#   OUT=/data/hypersim_sub20 \
#   bash examples/vision/benchmark/prepare_hypersim.sh
#
# Step 1 downloads only the needed frames of the 131 HyperSim scenes from Apple (range requests, nothing large is
#        stored) and converts them to <OUT>/hypersim/<scene>/<cam>/NNNNNN_{rgb.png,depth.npy,cam.npz}.
#        About 57 GB and 14,571 frames. It needs numpy, h5py and Pillow, and resumes if it is stopped.
# Step 2 splits that folder by HyperSim volume (seed 42, 10% of the volumes held out) into
#        <OUT>/split/train and <OUT>/split/val, as symlinks, and writes <OUT>/split/split.json.
#
# Then train with HYPERSIM_TRAIN_DIR=<OUT>/split/train and HYPERSIM_VAL_DIR=<OUT>/split/val.
#
# MANIFEST is the subset manifest from https://huggingface.co/datasets/amd/hywm-3dwm-subset20.
# FRAME_CACHE is a folder that holds that subset's cached_metadata_hypersim_{train,test}.h5 (the frame ids).

set -euo pipefail

MANIFEST=${MANIFEST:?set MANIFEST}
FRAME_CACHE=${FRAME_CACHE:?set FRAME_CACHE}
OUT=${OUT:?set OUT}
WORKERS=${WORKERS:-8}

python3 -m primus.backends.vision.data_prep.hypersim \
    --manifest "$MANIFEST" --frame-cache "$FRAME_CACHE" --out "$OUT/hypersim" --workers "$WORKERS"

python3 -m primus.backends.vision.data_prep.split \
    --src "$OUT/hypersim" --out "$OUT/split" --val-fraction 0.1 --seed 42 --group-by-volume
