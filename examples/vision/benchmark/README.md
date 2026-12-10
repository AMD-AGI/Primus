# WorldMirror benchmark (HyperSim 20%)

A benchmark for the Primus vision backend: train WorldMirror in its two stages on a 20% subset of HyperSim, then
score the result on rooms the model never trained on. Anyone can run it with a different seed and compare the two
scores below. Each run takes about 2 hours on one node with 8 GPUs.

| | Stage 1 | Stage 2 |
|---|---|---|
| What it trains | The geometry: camera, depth, 3D points, normals. Starts from VGGT-1B. | The Gaussian-splatting head only. Starts from this seed's Stage 1 weights. |
| Steps | 1500 | 400 |
| Score | **Geometry score**, lower is better | **Novel-view PSNR**, higher is better |
| Pilot result (5 seeds, mean) | 0.4540 | 20.34 dB |
| Config | `configs/MI355X/benchmark/stage1-posttrain.yaml` | `configs/MI355X/benchmark/stage2-posttrain.yaml` |

Both scores are measured on 5 held-out HyperSim volumes. Each is the mean of the last 10 held-out evaluations of
its stage, with no checkpoint selection. The loss curves are in [section 5](#5-loss-curves-and-convergence).

## Run it

```bash
# 1. Build the data and the train / held-out split (section 1). About 57 GB.
MANIFEST=/data/hywm-3dwm-subset20/_subset_manifest_hypersim.dryrun.json \
FRAME_CACHE=/data/hywm-3dwm-sub20/hypersim \
OUT=/data/hypersim_sub20 \
bash examples/vision/benchmark/prepare_hypersim.sh

# 2. VGGT-1B weights renamed to WorldMirror names (Stage 1 starts here).
python3 examples/vision/convert_vggt_to_worldmirror.py \
  /path/to/VGGT-1B/model.safetensors /data/vggt_as_worldmirror.safetensors

# 3. One seed, both stages, then the score. Writes $OUT/score.json.
SEED=1 \
HYPERSIM_TRAIN_DIR=/data/hypersim_sub20/split/train \
HYPERSIM_VAL_DIR=/data/hypersim_sub20/split/val \
PRETRAINED_PATH=/data/vggt_as_worldmirror.safetensors \
OUT=./output/worldmirror-benchmark/seed1 \
VISION_BUILD_GSPLAT=1 \
bash examples/vision/benchmark/run_worldmirror_benchmark.sh
```

Change `SEED` for each run. The seed sets the data order, the choice of photos, the augmentation and the random
start of the new modules. `STAGE1_STEPS`, `STAGE2_STEPS` and `EVAL_STEPS` change the schedule, and so the scores:
the numbers in this file are for 1500, 400 and 10.

The run script keeps `stage1/metrics.jsonl`, `stage2/metrics.jsonl`, `logs/` and `score.json`, and deletes every
checkpoint and exported weight once the next step no longer needs it. Set `KEEP_CHECKPOINTS=1` to keep them.
`score_worldmirror.py <run_dir>` recomputes `score.json` from the two metrics files.

## 1. The data

### 1.0 The words used for the data

- **Scene** = one room (a 3D environment). HyperSim has many.
- **Volume** = a shelf of related rooms that share furniture and layouts. Rooms on the same shelf are named with the
  same prefix, like `ai_004_006` and `ai_004_001` both on shelf `ai_004`.
- **Sub-scene** = one walk-through of a room by a camera. Each room can have several walk-throughs.
- **Frame** = one snapshot from a walk-through. Each snapshot has a color photo, a depth map (how far each pixel is
  from the camera), and the camera's position and direction.

**The benchmark's dataset.** It uses a 20% sample of HyperSim. That is 152 walk-throughs from 131 rooms, with 14,571
snapshots in total.

**The split.** Whole shelves go either to training or to testing, never both. This keeps test rooms from sharing
furniture with training rooms. The numbers are in [section 1.4](#14-train-and-held-out-split).

**How training uses it.** The model is shown a few snapshots from one walk-through and asked to predict some of the
ones it has not seen. Stage 1 learns the 3D shape of the scene. Stage 2 learns to draw new views from the camera
angles it has not been shown.

### 1.1 What the 20% subset is

The HunyuanWorld-Mirror authors published a stratified 20% subset of their 12-dataset training mixture
([`amd/hywm-3dwm-subset20`](https://huggingface.co/datasets/amd/hywm-3dwm-subset20); its README describes how it was
chosen, with seed 42). The HyperSim part is 152 of the 759 HyperSim sub-scenes (a sub-scene is one camera path, such
as `ai_001_005/cam_01`). They belong to 131 scenes. The exact list is `selected_scenes` in the subset's
`_subset_manifest_hypersim*.json`, and the frames of each sub-scene are listed in its
`cached_metadata_hypersim_{train,test}.h5`. Together that is **14,571 frames**, each with a color photo, a depth map
and a camera.

### 1.2 How the folder was built here

The HyperSim folder inside the shared copy of the subset was unusable: it held symlinks to a directory that no longer
exists. So the folder was rebuilt from the original data, with the same sub-scenes and the same frames.

`primus/backends/vision/data_prep/hypersim.py` does that:

1. It reads the manifest and the frame lists, which say which sub-scenes and which frames to build.
2. For every scene it opens Apple's public zip
   (`https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/<scene>.zip`, 2 to 8 GB each)
   over HTTP and fetches only the entries it needs with range requests. Nothing large is downloaded or kept: 131
   scenes would be about 290 GB as whole zips.
3. It converts each frame to the training layout (below), with the conventions of CUT3R's
   `preprocess_hypersim.py`, which the HunyuanWorld-Mirror README points to for its training data.

| Output | From HyperSim |
|---|---|
| `NNNNNN_rgb.png` | The linear HDR color image, tone-mapped: brightness scaled so the 90th percentile of valid pixels is 0.8, gamma 1/2.2, 8 bit. |
| `NNNNNN_depth.npy` | HyperSim stores the distance along each pixel's ray. The converter turns it into planar depth `z`: `distance / norm(x, y, f) * f`. Meters. |
| `NNNNNN_cam.npz` | `intrinsics`: 3x3 from the projection matrix in ml-hypersim's `metadata_camera_parameters.csv`, with the principal point at the image center. `pose`: 4x4 camera to world, OpenCV axes, meters. |

Three builds were made before this one was accepted. The first two modelled the camera differently (one fitted the
intrinsics from the position maps, the other modelled the tilted lens that 83 of the 131 scenes have). Both failed
the loaders' checks, which assume zero skew and a centered principal point, as the CUT3R data has. The third follows
CUT3R exactly and is the data behind every number in this file.

The original conversion scripts lived in a scratch folder that was deleted later. `hypersim.py` is a cleaned
rewrite of them. To check it, two scenes (`ai_001_005` and `ai_013_002`, 400 frames) were converted again from
Apple's zips with `hypersim.py` and compared with the folder the benchmark trained on: all 1,200 files (RGB, depth,
intrinsics, pose) are identical, with a maximum difference of 0.

Two limits. The authors' own conversion output is not available, so this folder follows their documented recipe
and is not guaranteed to be bit-identical to theirs. And a scene is skipped when its projection matrix has a
nonzero skew (the upstream rule). None of the 131 scenes in this subset is.

### 1.3 Layout and how the trainer reads it

```text
hypersim_sub20/hypersim/<scene>/<cam>/000000_rgb.png
                                      000000_depth.npy
                                      000000_cam.npz
```

`HyperSim_Multi` (`worldmirror/training/data/train/hypersim.py`) lists the scenes and sub-scenes on disk, builds a
`cached_metadata_hypersim_<split>.h5` index in that folder on first use (rank 0 writes it), and then serves groups
of photos from one sub-scene. The config keys are:

```yaml
data:
  hypersim_dir: ${HYPERSIM_TRAIN_DIR:}      # <split>/train
  val_hypersim_dir: ${HYPERSIM_VAL_DIR:}    # <split>/val, the held-out half
```

### 1.4 Train and held-out split

`data_prep/split.py --group-by-volume --val-fraction 0.1 --seed 42` makes `train/` and `val/` as symlinks. HyperSim
scenes of one volume share their 3D assets (`ai_004_006` is in volume `ai_004`), so splitting by scene would leak
furniture and layouts into the held-out half. The split is therefore by **volume**, and `split.json` records it.

| | Shelves (volumes) | Rooms (scenes) | Walk-throughs (sub-scenes) | Snapshots (frames) |
|---|---|---|---|---|
| Training | 44 | 118 | 137 | 13,171 |
| Testing (held-out) | 5 (`ai_002`, `ai_008`, `ai_019`, `ai_046`, `ai_054`) | 13 | 15 | 1,400 |

Held-out rooms are never used for training. They are used for one thing: the evaluation that produces the scores.

## 2. What one training step looks like

Both stages use the same sampler and the same data settings.

- Each sample is a group of **photos of one sub-scene**. The dynamic sampler draws the number of photos per sample
  from 2 to 24, then fills a GPU batch with `floor(24 / photos)` samples of that photo count (at least 1). All
  samples in one GPU batch have the same photo count, so a GPU sees at most 24 photos per step. Eight GPUs see
  about 160 photos per step in total.
- Photos are resized to an aspect ratio between 0.5 and 2.0 and 100k to 250k pixels, with augmentation.
- About 1 sample in 5 (`allview_p=0.2`) uses every photo as input and has nothing to render. The rest hide some of
  their photos from the model. Those hidden photos are the **target photos**.
  - Stage 1 predicts geometry for all photos of the sample.
  - Stage 2 predicts Gaussians from the input photos and renders them at the target photos' cameras.
- Optimizer: AdamW (betas 0.9 and 0.95, weight decay 0.1). Learning rate 2e-5 for the pretrained VGGT weights,
  1e-4 for the backbone and 2e-4 for new modules, with a cosine decay to 0.1x and no warmup. No gradient clipping.
  bf16 autocast, DDP on 8 GPUs.

**Held-out evaluation** runs every 10 steps with no gradients, on **16 fixed batches** (2 per GPU, evaluation seed
1234) of the held-out volumes. The batches are the same at every evaluation and in every run, so scores compare
fairly across steps and seeds. The training loss is logged at every step.

## 3. The two stages

### Stage 1: geometry

Trains the geometry transformer and the camera, point, depth and normal heads. The Gaussian head is off.

```text
loss_all = 5 * (R + T + 0.5 * FL)                        camera: rotation, translation, focal length
         + point (regression + confidence + gradient)
         + depth (regression + confidence + gradient)
         + normal
```

- The regression terms compare the prediction with the ground truth. Depth and points are weighted by a predicted
  confidence: `gamma * error * confidence - alpha * log(confidence)` with `alpha = 0.2`. The model can lower this
  by being less sure of hard pixels, and the total can go **negative**.
- The gradient terms compare how fast the prediction and the ground truth change from pixel to pixel, which keeps
  edges sharp.
- The normal loss is an angle between predicted normals and normals computed from the depth.

### Stage 2: Gaussian-splatting head

Loads the Stage 1 weights of the same seed and freezes `visual_geometry_transformer`, `cam_head`, `pts_head`,
`depth_head` and `norm_head`. Only the Gaussian head trains.

```text
loss_all = 0.1 * GSDepth + 1.0 * RenderMSE + 0.05 * LPIPS(VGG) + 0.1 * RenderDepth
```

`RenderMSE` and `LPIPS` compare the rendered image with the real target photo and use the target photos only. The
two depth terms use the input and the target photos.

## 4. The two scores

### Stage 1 score: held-out geometry score (lower is better)

```text
geometry_score = eval_loss_all - eval_loss_conf_depth - eval_loss_conf_point
               = 5 * (R + T + 0.5 * FL) + depth(regression + gradient) + point(regression + gradient) + normal
```

It is the Stage 1 training loss, measured on the held-out batches, **with the two confidence terms taken out**. The
two forms above are equal (checked to 3e-8 on every evaluation of a 3000-step reference run). `score_worldmirror.py`
computes it from the metrics file.

*Why it is the right number.* The confidence terms can fall without the geometry getting better, so the raw total
is a poor score. In the 3000-step reference run the raw held-out total went from 1.388 to -0.190 while the depth
regression went only from 0.018 to 0.016, and the raw total varied by 27% from one evaluation to the next. The
geometry score varied by 2.4%. It still covers everything Stage 1 trains (camera, depth, points, normals) and keeps
the camera weight of 5 that training uses.

*Worked example (pilot seed 1, mean of the last 10 evaluations).*

| Part | Value |
|---|---|
| Camera, `5 * (R + T + 0.5 * FL)` | 0.0757 |
| Depth, regression + gradient | 0.0254 |
| Points, regression + gradient | 0.0873 |
| Normal | 0.2718 |
| **Geometry score** | **0.4602** |
| (Raw held-out `loss_all`, with the confidence terms) | -0.3096 |

Over the run the score of that seed went 2.369 (step 0), 1.298 (100), 0.686 (500), 0.529 (1000), 0.463 (1500).

### Stage 2 score: held-out novel-view PSNR (higher is better)

For each target photo, render it from the predicted Gaussians and compare it with the real photo (pixels in
[0, 1], valid pixels only, average over the 3 color channels):

```text
mse  = mean over valid pixels and channels of (rendered - real)^2
PSNR = -10 * log10(mse)             in dB, per target photo
score = mean of PSNR over the target photos of the held-out batches
```

`primus/backends/vision/models/nvs_metrics.py` computes it (`psnr`, together with `ssim` with an 11x11 Gaussian
window, and `lpips_per_image`). SSIM and LPIPS are reported next to it and are not the pass number.

*Why it is the right number.* Stage 2 exists to render views the model has not seen, and PSNR is measured only on
those target photos, from the same renders the render loss uses, on rooms that were never trained on. It is also
the standard novel-view number in the paper. It varied by 0.7% from one evaluation to the next in the reference run,
against 4.2% for the held-out total loss.

*Worked example (pilot seed 1).* PSNR was 10.99 dB at step 0 (random Gaussian head), 18.09 at step 50, 18.96 at 100,
19.95 at 200 and 20.39 at 400. The score is the mean of the last 10 evaluations, **20.35 dB**.

### How a score is taken

The mean of the last 10 held-out evaluations of the stage (the last 100 steps). The model at the final step is the
one scored. Nothing is selected from the middle of training. The train loss is not the score: a single Stage 2
train step ranged from 0.0012 to 0.149 in the reference run.

## 5. Loss curves and convergence

Raw held-out points, one per evaluation, no smoothing, one line per seed:

![Stage 1 geometry score](figures/geometry_score_raw.svg)

![Stage 1 geometry score, last 500 steps](figures/geometry_score_zoom_raw.svg)

![Stage 2 novel-view PSNR](figures/nvs_psnr_raw.svg)

`score_worldmirror.py` also reports a plateau check: the mean of the last 20% of evaluations against the mean of the
preceding 20%. "Flat" means within 5%. It also reports the mean train loss over the last 200 steps, the number of
logged steps and evaluations, skipped steps, and whether every logged value is finite.

## 6. Pilot results

Five seeds, Stage 1 for 1500 steps and Stage 2 for 400, evaluation every 10 steps, image `rocm/primus:v26.9`, one
node of 8 GPUs per seed.

| Seed | Geometry score | PSNR (dB) | SSIM | LPIPS | Stage 1 wall | Stage 2 wall |
|---|---|---|---|---|---|---|
| 1 | 0.4602 | 20.352 | 0.7634 | 0.4369 | 88.3 min | 29.9 min |
| 2 | 0.4531 | 20.266 | 0.7604 | 0.4347 | 90.4 min | 30.0 min |
| 3 | 0.4500 | 20.248 | 0.7616 | 0.4350 | 86.8 min | 29.3 min |
| 4 | 0.4512 | 20.348 | 0.7695 | 0.4336 | 86.9 min | 29.7 min |
| 5 | 0.4552 | 20.473 | 0.7734 | 0.4313 | 87.6 min | 29.4 min |
| **Mean** | **0.4540** | **20.337** | 0.7649 | 0.4343 | | |
| **Std (n=5)** | **0.0040 (0.9%)** | **0.089 (0.4%)** | 0.0053 | 0.0019 | | |

All five runs had 0 skipped steps, all values finite, and both stages ended with exit code 0.

Plateau check (change between the last two 20% windows of evaluations):

| Seed | Stage 1 geometry score | Stage 2 PSNR |
|---|---|---|
| 1 | 11.5% (not flat) | -0.5% (flat) |
| 2 | 9.6% (not flat) | -0.9% (flat) |
| 3 | 11.9% (not flat) | -0.9% (flat) |
| 4 | 11.4% (not flat) | -1.4% (flat) |
| 5 | 8.9% (not flat) | -0.7% (flat) |

Stage 2 PSNR is flat. **Stage 1 is still improving at step 1500 in every seed**, so the geometry score depends on
the 1500-step schedule: a longer Stage 1 gives a lower score. A 3000-step reference run reached 0.463 on a
different schedule, close to this pilot.

## 7. Not decided yet

- **Pass thresholds.** There is no numeric pass line yet. The proposal is the mean plus or minus 3 standard
  deviations over reference seeds, and a run passes when both scores meet their lines. Five seeds is a small
  sample, so the thresholds wait for more seeds.
- **How the pilot was launched.** The five pilot runs used a Slurm and Docker wrapper from the cluster they ran on,
  and seed-specific initial weights built outside this repo (the VGGT tensors fixed, the new modules and the
  Gaussian head drawn from the seed). `run_worldmirror_benchmark.sh` uses the same configs and the documented
  loading path (`PRETRAINED_PATH` for Stage 1, `PRETRAINED_CKPT` for Stage 2), where the new modules start from the
  trainer's seeded random initialization instead. The script was run end to end once as a smoke test (seed 7, 20 steps
  per stage, about 10 minutes including start-up): both stages exited 0, Stage 2 started from the Stage 1 weights,
  `score.json` was written with no skipped steps and all values finite, and the checkpoints were deleted. A full
  1500 / 400 run through this script has not been done, so the pilot table below was not produced by it.

## 8. Files

| Path | What it is |
|---|---|
| `configs/MI355X/benchmark/stage1-posttrain.yaml`, `stage2-posttrain.yaml` | The benchmark configs (1500 and 400 steps). |
| `benchmark/prepare_hypersim.sh` | Builds the HyperSim folder and the volume split. |
| `benchmark/run_worldmirror_benchmark.sh` | One seed, both stages, score, checkpoint cleanup. |
| `benchmark/score_worldmirror.py` | Reads the two metrics files and writes `score.json`. |
| `benchmark/figures/` | The pilot loss curves. |
| `primus/backends/vision/data_prep/hypersim.py` | HyperSim zips to the training layout. |
| `primus/backends/vision/data_prep/split.py` | Train and held-out split by volume. |
| `primus/backends/vision/models/nvs_metrics.py` | PSNR, SSIM and LPIPS on target photos. |
| `primus/backends/vision/trainers/fsdp2.py` | The held-out evaluation loop and metrics logging. |
