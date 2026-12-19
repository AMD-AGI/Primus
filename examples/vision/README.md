# Vision backend

Primus owns the training loop for multi-view geometry models. A model is a
registered builder, selected by `model.name`, the same way Flux and Wan are
selected in the diffusion backend. VGGT and WorldMirror are the first two.
`synthetic` is a tiny in-tree model for checking the loop.

The trainer supports DDP and FSDP2, bf16 autocast, AdamW with parameter groups,
a warmup-cosine schedule, gradient accumulation, and safetensors export. It
does not call WorldMirror's Lightning trainer or VGGT's trainer.

VGGT and WorldMirror are in the vision package
(`primus/backends/vision/vggt_model/` and `primus/backends/vision/worldmirror/`).
Published checkpoints still load: `facebook/VGGT-1B` and
`tencent/HunyuanWorld-Mirror`.

Stage 2's Gaussian renderer needs the `gsplat` package. Set
`VISION_BUILD_GSPLAT=1` so the install hook builds gsplat v1.5.3 from a
temporary copy, with the ROCm fixes and GLM. Stage 1 does not import it. The
first build takes several minutes. Set `PYTORCH_ROCM_ARCH` (for example
`gfx950` on MI355X) to compile for one GPU architecture.

```bash
export NNODES=${NNODES:-1}
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29500}
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
```

VGGT is post-training. It loads `facebook/VGGT-1B` and continues on Co3D.
`CO3D_ANNOTATION_DIR` holds VGGT's `{category}_{split}.jgz` files.

```bash
CO3D_DIR=/shared_nfs/3dwm/hywm-3dwm-sub20/co3d \
CO3D_ANNOTATION_DIR=/path/to/vggt_co3d_annotations \
MAX_STEPS=20 \
./primus-cli direct -- train posttrain \
  --config examples/vision/configs/MI355X/vggt-posttrain.yaml
```

WorldMirror is post-training. Both stages use `train posttrain`. Stage 1 trains
the geometry transformer and the camera, point, depth, and normal heads on the
Hypersim `train` split. The Gaussian head stays off.

The paper ([arXiv 2510.10726](https://arxiv.org/abs/2510.10726), "Decoupled
Sequential Training") starts stage 1 from pretrained VGGT weights, not from a
WorldMirror checkpoint. The loaders copy tensors by exact name and VGGT uses
different module names, so rename the VGGT file first. The new modules (depth,
pose and ray embeds, normal head, Gaussian head) keep their random
initialisation.

```bash
python3 examples/vision/convert_vggt_to_worldmirror.py \
  /path/to/VGGT-1B/model.safetensors /path/to/vggt_as_worldmirror.safetensors
```

Point `PRETRAINED_PATH` at the converted file. The trainer prints
`loaded N/M WorldMirror tensors` at start-up. `PRETRAINED_PATH` has no default: the
published `tencent/HunyuanWorld-Mirror` weights are already fully trained, so a run from them
(a fine-tune of the final model, not the paper recipe) must name them, and `random` starts from
random weights.

```bash
PRETRAINED_PATH=/path/to/vggt_as_worldmirror.safetensors \
HYPERSIM_TRAIN_DIR=/path/to/hypersim_split/train \
HYPERSIM_VAL_DIR=/path/to/hypersim_split/val \
MAX_STEPS=20 SAVE_STEPS=20 \
./primus-cli direct -- train posttrain \
  --config examples/vision/configs/MI355X/worldmirror-stage1-posttrain.yaml
```

Stage 2 loads the stage-1 weights, freezes the geometry backbone, and trains
the Gaussian head. `PRETRAINED_CKPT` is required. `VISION_BUILD_GSPLAT=1`
builds the renderer.

```bash
VISION_BUILD_GSPLAT=1 \
PRETRAINED_CKPT=./output/worldmirror-benchmark/stage1/model.safetensors \
HYPERSIM_TRAIN_DIR=/path/to/hypersim_split/train \
HYPERSIM_VAL_DIR=/path/to/hypersim_split/val \
MAX_STEPS=20 SAVE_STEPS=20 \
./primus-cli direct -- train posttrain \
  --config examples/vision/configs/MI355X/worldmirror-stage2-posttrain.yaml
```

`PARALLELISM_MODE=fsdp2` shards each transformer block, then the rest of the
model. On one process the trainer leaves the model unsharded.

## WorldMirror benchmark

`examples/vision/benchmark/` holds a WorldMirror benchmark on a 20% subset of
HyperSim, built to be repeated with different seeds. Stage 1 runs 1500 steps and
Stage 2 runs 400, and each stage has one score on rooms held out from training:

- **Geometry score** (Stage 1, lower is better): the held-out Stage 1 loss with
  the two confidence terms removed.
- **Novel-view PSNR** (Stage 2, higher is better): the PSNR of rendered target
  photos against the real ones.

The [benchmark README](benchmark/README.md) has the full detail: how both scores
are calculated and why they were chosen, how the data was built, and what a
training step looks like in each stage. The two parts below are the short version
for trying the example.

### Dataset structure

**The words used for the data**

- **Scene** = one room (a 3D environment). HyperSim has many.
- **Volume** = a shelf of related rooms that share furniture and layouts. Rooms on
  the same shelf are named with the same prefix, like `ai_004_006` and `ai_004_001`
  both on shelf `ai_004`.
- **Sub-scene** = one walk-through of a room by a camera. Each room can have several
  walk-throughs.
- **Frame** = one snapshot from a walk-through. Each snapshot has a color photo, a
  depth map (how far each pixel is from the camera), and the camera's position and
  direction.

**The benchmark's dataset.** It uses a 20% sample of HyperSim. That is 152
walk-throughs from 131 rooms, with 14,571 snapshots in total.

**The split.** Whole shelves go either to training or to testing, never both. This
keeps test rooms from sharing furniture with training rooms.

| | Shelves (volumes) | Rooms (scenes) | Walk-throughs | Snapshots |
|---|---|---|---|---|
| Training | 44 | 118 | 137 | 13,171 |
| Testing (held-out) | 5 | 13 | 15 | 1,400 |

**How training uses it.** The model is shown a few snapshots from one walk-through
and asked to predict some of the ones it has not seen. Stage 1 learns the 3D shape
of the scene. Stage 2 learns to draw new views from the camera angles it has not
been shown.

**On disk.** The data goes through three forms. Each is made by one script, and the trainer
only reads the last one.

```text
Apple's HyperSim scene zips            131 scenes, 2 to 8 GB each, read over HTTP,
 (docs-assets.developer.apple.com)     only the needed frames are fetched
        |   data_prep/hypersim.py        (needs the subset manifest and frame lists)
        v
<OUT>/hypersim/                        one folder per scene, 14,571 frames, about 57 GB
  ai_001_005/                            a scene (HyperSim names: ai_<volume>_<scene>)
    cam_01/                              a sub-scene: one camera path, about 100 frames
      000000_rgb.png                     8-bit color photo
      000000_depth.npy                   planar depth in meters, float32
      000000_cam.npz                     intrinsics (3x3) and pose (4x4, camera to world)
      000001_rgb.png ...
  ai_001_010/ ...
        |   data_prep/split.py --group-by-volume
        v
<OUT>/split/                           symlinks only, nothing is copied
  train/   ai_001_005 -> ...             44 volumes, 118 scenes, 13,171 frames
  val/     ai_002_001 -> ...             5 held-out volumes, 13 scenes, 1,400 frames
  split.json                             which volumes went where (seed 42)
```

- The held-out volumes (shelves) are `ai_002`, `ai_008`, `ai_019`, `ai_046` and
  `ai_054`.
- The trainer takes `data.hypersim_dir` (`split/train`) and `data.val_hypersim_dir`
  (`split/val`). On first use it writes `cached_metadata_hypersim_<split>.h5` into
  each folder, an index of the photos that it rebuilds when missing.
- Any other dataset in the same `<scene>/<sequence>/NNNNNN_{rgb.png,depth.npy,cam.npz}`
  layout can be read with `frame_folder.py` (see `data_prep/tartanair.py` and
  `data_prep/tum_rgbd.py` for two converters).

### Try the example, step by step

Run everything from the Primus root, inside the Primus container, on a node with 8
GPUs. `h5py`, `Pillow` and `numpy` must be importable (the vision requirements
install them). Stage 2 also needs `VISION_BUILD_GSPLAT=1` once.

**Step 1. Build the data (once, about 57 GB).** The script needs two small
files from the 20% subset, and the repo already has both in
`examples/vision/benchmark/subset/`: the HyperSim manifest (the 152 sub-scenes) and
`frame_lists.json` (the frame ids of each sub-scene). They come from
[`amd/hywm-3dwm-subset20`](https://huggingface.co/datasets/amd/hywm-3dwm-subset20),
which may need access. You don't need that page to build the data.

```bash
OUT=/data/hypersim_sub20 \
bash examples/vision/benchmark/prepare_hypersim.sh
```

It converts the frames, then makes `split/train` and `split/val`. If it stops,
run it again: finished frames are skipped.

**Step 2. Rename the VGGT weights** to WorldMirror names. Stage 1 starts from them.

```bash
python3 examples/vision/convert_vggt_to_worldmirror.py \
  /path/to/VGGT-1B/model.safetensors /data/vggt_as_worldmirror.safetensors
```

**Step 3. Check the whole flow with a short run** (20 steps per stage):

```bash
STAGE1_STEPS=20 STAGE2_STEPS=20 \
HYPERSIM_TRAIN_DIR=/data/hypersim_sub20/split/train \
HYPERSIM_VAL_DIR=/data/hypersim_sub20/split/val \
PRETRAINED_PATH=/data/vggt_as_worldmirror.safetensors \
OUT=./output/worldmirror-benchmark/smoke \
VISION_BUILD_GSPLAT=1 \
bash examples/vision/benchmark/run_worldmirror_benchmark.sh
```

**Step 4. Run the benchmark** with the same command and without `STAGE1_STEPS`
and `STAGE2_STEPS` (defaults 1500 and 400). Each run draws a random seed; change `OUT` for each run.

**What the run script does:**

```text
run_worldmirror_benchmark.sh
 1. Stage 1   primus-cli train posttrain  --config .../MI355X/worldmirror-stage1-posttrain.yaml
                loads  PRETRAINED_PATH (VGGT-1B as WorldMirror)
                trains 1500 steps, logs the train loss every step, evaluates on the
                held-out volumes every 10 steps, writes stage1/metrics.jsonl and the
                weights stage1/model.safetensors at the last step
 2. Stage 2   primus-cli train posttrain  --config .../MI355X/worldmirror-stage2-posttrain.yaml
                loads  stage1/model.safetensors, freezes the geometry modules,
                trains 400 steps (Gaussian head only), same logging and evaluation,
                writes stage2/metrics.jsonl
 3. Score     score_worldmirror.py  ->  score.json
 4. Cleanup   after a successful score, deletes every checkpoint and exported weight
              (KEEP_CHECKPOINTS=1 keeps them; a failed score keeps them too)
```

**Step 5. Read the result.** In `OUT`:

| File | Content |
|---|---|
| `score.json` | `stage1.geometry_score` and `stage2.nvs_psnr` (plus SSIM, LPIPS, the plateau check, and run checks such as skipped steps) |
| `stage1/metrics.jsonl`, `stage2/metrics.jsonl` | One JSON line per train step (`"type": "train"`) and per evaluation (`"type": "eval"`, keys start with `eval_`). Plot these for the loss curves. |
| `logs/stage1.log`, `logs/stage2.log`, `logs/phase.log` | Trainer output and the run script's timeline |

A run is clean when `score.json` shows no skipped steps, all values finite and
`complete: true` for both stages.
