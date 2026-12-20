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

## MapAnything post-training on BlendedMVS

MapAnything is a multi-view geometry model. The MI355X example post-trains the
public checkpoint on BlendedMVS scenes in WAI format. Evaluation runs inside
training: there is no separate test command.

Config: `examples/vision/configs/MI355X/mapanything-posttrain.yaml`.

### Requirements

- A Primus container for MI355X (`gfx950`) with the vision dependencies installed,
  on one node with 8 GPUs. The example was run with `GPUS_PER_NODE=8` and DDP.
- The posttrain install hook (`runner/helpers/hooks/train/posttrain/vision/00_install_requirements.sh`)
  installs `requirements-vision.txt` and `requirements-mapanything.txt` (which pins
  `opencv-python==4.10.0.84` for OpenEXR depth support and adds `uniception==0.1.7`,
  `python-box`, `trimesh`, `plyfile`, and `orjson`). Set `PRIMUS_SKIP_PIP=1` to skip
  this when the packages are already installed.
- Reading and writing EXR depth files needs OpenCV with OpenEXR support (dropped in
  OpenCV 5.x), which is why `opencv-python==4.10.0.84` is pinned in
  `requirements-mapanything.txt`. The data builder sets `OPENCV_IO_ENABLE_OPENEXR=1`.
- The first run downloads `facebook/map-anything-apache` from Hugging Face and the
  DINOv2 ViT-g/14 encoder from torch hub (GitHub). Set `HF_TOKEN` to avoid anonymous
  rate limits. Set `TORCH_HOME` to a persistent cache so the encoder is not fetched again.
- `aiter` ships in the image and is the default attention backend
  (`ATTENTION_BACKEND=aiter`). The first step is slow while aiter kernels compile.

### Download the raw BlendedMVS scenes

The raw set is `infinity1096/blendedmvs_processed` on Hugging Face. It is public and
not gated, so no token is needed. It has 502 scenes, one zip per scene at the root of
the repo, named `<scene_id>.zip` (24 hex characters). The whole set is about 171 GB
compressed. The example uses 100 scenes (20%), about 5.6 GB compressed.

Prerequisites: `curl`, `unzip`, `python3`, and `xargs`. Use a directory with enough free
space for the extracted scenes. Set `RAW` to that directory.

**Step 1. List the scenes** (from the Hugging Face API):

```bash
RAW=/data/blendedmvs_raw
mkdir -p "$RAW"
curl -s https://huggingface.co/api/datasets/infinity1096/blendedmvs_processed \
  | python3 -c 'import sys,json; [print(s["rfilename"][:-4]) for s in json.load(sys.stdin)["siblings"] if s["rfilename"].endswith(".zip")]' \
  > "$RAW/all_scenes.txt"
wc -l < "$RAW/all_scenes.txt"   # 502
```

**Step 2. Pick the 20% subset.** Read each zip's size with a HEAD request, then keep the
100 smallest. This reproduces the subset used in the example: it matches the 100 scene
IDs of the example run exactly.

```bash
xargs -P 16 -I{} sh -c 'n=$(curl -sIL "https://huggingface.co/datasets/infinity1096/blendedmvs_processed/resolve/main/{}.zip" | tr -d "\r" | awk "tolower(\$1)==\"content-length:\"{s=\$2} END{print s}"); echo "$n {}"' \
  < "$RAW/all_scenes.txt" > "$RAW/sizes.txt"
sort -n "$RAW/sizes.txt" | head -n 100 | awk '{print $2}' > "$RAW/subset_20pct.txt"
```

Skip this step to download all 502 scenes (about 171 GB) and use the full list in
`all_scenes.txt`.

**Step 3. Download and extract.** Each scene is one zip, and extraction creates a folder
named after the scene ID. Failed downloads are retried, and an existing scene folder is
skipped, so the command can be run again:

```bash
cat "$RAW/subset_20pct.txt" | xargs -P 12 -I{} bash -c '
  sid="$1"; raw="$2"
  if [ ! -d "$raw/$sid" ]; then
    curl -fsSL --retry 5 --retry-delay 2 \
      "https://huggingface.co/datasets/infinity1096/blendedmvs_processed/resolve/main/${sid}.zip" \
      -o "$raw/${sid}.zip"
    unzip -qo "$raw/${sid}.zip" -d "$raw" && rm -f "$raw/${sid}.zip"
  fi
' _ {} "$RAW"
```

**Step 4. Check the result.** Each scene folder should contain frames as `.jpg` files,
each with a matching `.exr` depth file and a `.npz` camera file. The example conversion
used every scene that had at least 8 such frames.

```bash
ls -d "$RAW"/*/ | wc -l                        # 100 for the 20% subset
ls "$RAW/<scene_id>" | head                    # *.jpg, *.exr, *.npz with matching stems
```

The `.npz` file holds `intrinsics`, `R_cam2world` and `t_cam2world`, which the WAI
conversion reads. The next step is the conversion to WAI format described below.

### Dataset: BlendedMVS in WAI format

The raw data is the processed BlendedMVS set (`infinity1096/blendedmvs_processed` on
Hugging Face, one zip per scene, 502 scenes). The repo does not include a converter.
The layout below is what `BlendedMVSWAI` reads.

Scene folder (`ROOT_DATA_DIR/<scene_id>/`):

```text
scene_meta.json
images/<frame>.jpg
depth/<frame>.exr
pred_mask/moge2/<frame>.png          binary mask, 255 = valid depth
covisibility/v0/covisibility.npy     float32 n x n, written with store_data(..., "mmap")
```

Scene lists (`METADATA_DIR`). Each is a numpy object array of scene folder names:

```text
<METADATA_DIR>/train/blendedmvs_scene_list_train.npy
<METADATA_DIR>/val/blendedmvs_scene_list_val.npy
```

`scene_meta.json` fields:

- `scene_name`, `dataset_name` (`"blendedmvs"`), `version` (`"0.1"`),
  `camera_model` (`"PINHOLE"`), `camera_convention` (`"opencv"`), `scale_type` (`"colmap"`),
  `shared_intrinsics` (`false`).
- `frames`: a list of `{frame_name, image, file_path, depth, pred_mask_moge2,
  transform_matrix, h, w, fl_x, fl_y, cx, cy}`. `transform_matrix` is the 4x4
  camera-to-world matrix. The loader adds `frame_names` (name to index) automatically.
- `frame_modalities`: `{"image": {"frame_key": "image", "format": "image"},
  "depth": {"frame_key": "depth", "format": "depth"},
  "pred_mask": {"moge2": {"frame_key": "pred_mask_moge2", "format": "binary"}}}`.
  The mask must be nested under `pred_mask.moge2`, or the loader fails with
  `Modality 'pred_mask' not found`.

How the example conversion built these files:

- Take the first 32 sorted JPGs per scene that have matching `.exr` and `.npz` files.
  Keep scenes with at least 8 valid frames.
- Intrinsics come from `npz["intrinsics"]`. The camera-to-world pose comes from
  `R_cam2world` and `t_cam2world`.
- The mask is `isfinite(depth) & depth > 0`.
- The covisibility map in the 100-scene run was a frame-index falloff,
  `max(0, 1 - |i - j| / 8)`, not geometric covisibility. Compute real covisibility
  before drawing conclusions from the data.
- The 100-scene subset is the 100 smallest of the 502 scene IDs (20%).

### Train

```bash
ROOT_DATA_DIR=/data/bmvs20_wai/blendedmvs \
METADATA_DIR=/data/bmvs20_wai/metadata \
MAX_STEPS=100 \
OUTPUT_DIR=./output/mapanything-bmvs \
./primus-cli direct -- train posttrain \
  --config examples/vision/configs/MI355X/mapanything-posttrain.yaml
```

Environment variables, with the config defaults:

| Variable | Default | Meaning |
|---|---|---|
| `ROOT_DATA_DIR` | empty (required) | Folder containing the scene folders |
| `METADATA_DIR` | empty (required) | Folder containing `train/` and `val/` scene lists |
| `VAL_ROOT_DATA_DIR` | empty | Validation scene folder; evaluation is off without it |
| `DATASET_CLASS` | `BlendedMVSWAI` | Dataset class |
| `MAX_STEPS` | `100` | Training steps |
| `OUTPUT_DIR` | `./output/mapanything` | Where checkpoints and metrics are written |
| `SAVE_STEPS` | `100` | Checkpoint every N steps (`0` = off) |
| `EVAL_STEPS` | `0` | Evaluate every N steps (`0` = off) |
| `MAX_IMAGES_PER_GPU` | `48` | Per-GPU image budget per step (dynamic batch, not a fixed sample count) |
| `NUM_VIEWS` | `4` | Views per sample |
| `WARMUP_STEPS` | `10` | Cosine schedule warmup |
| `ATTENTION_BACKEND` | `aiter` | Attention kernel |
| `PARALLELISM_MODE` | `ddp` | Distributed mode |
| `GRADIENT_CHECKPOINTING` | `false` | Activation checkpointing |
| `SEED` | `42` | Seed for sampling and augmentation |
| `PRETRAINED_PATH` | `facebook/map-anything-apache` | Hugging Face repo id, local `.pt`/`.pth`/`.safetensors`, or `random` |

Fixed settings in the config (not environment variables):

- AdamW with lr `1e-4`, encoder lr `5e-6`, weight decay `0.05`, betas `(0.9, 0.95)`,
  gradient clipping `1.0`. Cosine schedule with `eta_min` ratio `0.01`.
- bf16. Resolution `518 x 392`. DINOv2 normalization. Augmentation
  `colorjitter+grayscale+gaublur`, `aug_crop 16`. Covisibility threshold `0.25`.
- `variable_num_views: true`. This is not an environment variable. To match the
  100-step comparison runs, set it to `false` in the YAML, and use
  `WARMUP_STEPS=0 SAVE_STEPS=0` on the command line.
- Loss: the training objective includes confidence-weighted terms, so `loss_all` can
  go negative. Use `geom_loss_no_conf` (the loss with the confidence term removed) to
  compare runs. Every training row in `metrics.jsonl` includes it, together with
  `pts3d`, `depth`, `pose_t` and `mask`.

Outputs in `OUTPUT_DIR`:

| File | Content |
|---|---|
| `metrics.jsonl` | One `"type": "train"` row per step, `"type": "eval"` rows at evaluation steps |
| `logs/post_trainer/rank-N/info.log` | Per-rank trainer logs, written under the workspace (`PRIMUS_WORKSPACE`, default `./output`). To keep a single stdout file, pipe the command through `tee run.log` |
| `step_<N>.pt` | Periodic full checkpoints (model, optimizer, scheduler). Only the newest `save_total_limit` (2) are kept |
| `last.pt` | Full training state at the final step. Resuming loads this file. About 15 GB for this model |
| `model.safetensors` | Weights only, exported at the end (about 5 GB). Use this for inference or as a starting point |

### Test: evaluation on held-out BlendedMVS scenes

Evaluation is the only test path. It runs during training on a fixed list of
validation batches. Use scenes that are not in the training list.

1. Put the validation scenes in the same WAI layout under `VAL_ROOT_DATA_DIR`.
2. Write `METADATA_DIR/val/blendedmvs_scene_list_val.npy`, listing the validation scene folder names.
3. Set `VAL_ROOT_DATA_DIR` and `EVAL_STEPS`:

```bash
ROOT_DATA_DIR=/data/bmvs20_wai/blendedmvs \
METADATA_DIR=/data/bmvs20_wai/metadata \
VAL_ROOT_DATA_DIR=/data/bmvs_val_wai/blendedmvs \
MAX_STEPS=100 EVAL_STEPS=25 \
OUTPUT_DIR=./output/mapanything-bmvs \
./primus-cli direct -- train posttrain \
  --config examples/vision/configs/MI355X/mapanything-posttrain.yaml
```

How evaluation is set up:

- `eval_at_start: true` runs one baseline evaluation before training. It is written to
  `metrics.jsonl` only.
- The eval list is fixed by `eval_total_batches: 16` and `eval_seed: 1234`, so every
  evaluation sees the same batches whatever the GPU count.
- Validation uses the `val` split, the `imgnorm` transform, no augmentation
  (`aug_crop 0`), and the same `NUM_VIEWS` (`variable_num_views` is false for val).
- If `VAL_ROOT_DATA_DIR` is empty, evaluation is off and the log says so.

Each evaluation writes one `"type": "eval"` row to `metrics.jsonl`:

- `step`, `samples`, `eval_loss_all`, `eval_time_s`, `eval_batches_total`,
  `eval_nonfinite_batches`.
- One `eval_<component>` key per loss component, sorted by name.

A clean evaluation has `eval_nonfinite_batches` equal to `0`. The loss components
depend on the model's loss, so check the first eval row for the names present.

There is no standalone test or inference command for MapAnything in this repo.
`primus/backends/vision/mapanything/utils/inference.py` has helpers, but no CLI wraps them.

### Troubleshooting

- `Modality 'pred_mask' not found`: nest the mask under `pred_mask.moge2` in `frame_modalities`.
- Empty scene list, or a division by zero in a data worker: no scene has at least 8
  valid frames. Check the scene list and the frame filters above.
- Slow first step: aiter compiles its kernels on first use. Rank 0 compiles before the
  other ranks start, so the other ranks wait.
- Hugging Face rate limit or `401`: set `HF_TOKEN`.
- `torchvision` cannot decode PNG (no libPNG): the loader falls back to PIL
  automatically.
