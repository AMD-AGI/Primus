# WorldMirror benchmark (HyperSim 20%)

A benchmark for the Primus vision backend: train WorldMirror in its two stages on a 20% subset of HyperSim, then
score the result on rooms the model never trained on. Anyone can run it with a different seed and compare the two
scores.

| | Stage 1 | Stage 2 |
|---|---|---|
| What it trains | The geometry: camera, depth, 3D points, normals. Starts from VGGT-1B. | The Gaussian-splatting head only. Starts from the same seed's Stage 1 weights. |
| Steps | 1500 | 400 |
| Score | **Geometry score**, lower is better | **Novel-view PSNR**, higher is better |
| Config | `configs/MI355X/worldmirror-stage1-posttrain.yaml` | `configs/MI355X/worldmirror-stage2-posttrain.yaml` |

Both scores are measured on 5 held-out HyperSim volumes. Each is the mean of the last 10 held-out evaluations of its
stage, with no checkpoint selection. Each run writes its loss curves to `metrics.jsonl` (see [section 5](#5-loss-curves-and-convergence)).

## Run it

```bash
# 1. Build the data and the train / held-out split (section 1). The manifest and frame lists are in subset/.
OUT=/data/hypersim_sub20 \
bash examples/vision/benchmark/prepare_hypersim.sh

# 2. VGGT-1B weights renamed to WorldMirror names (Stage 1 starts here).
python3 examples/vision/convert_vggt_to_worldmirror.py \
  /path/to/VGGT-1B/model.safetensors /data/vggt_as_worldmirror.safetensors

# 3. One run (random seed), both stages, then the score. Writes $OUT/score.json.
HYPERSIM_TRAIN_DIR=/data/hypersim_sub20/split/train \
HYPERSIM_VAL_DIR=/data/hypersim_sub20/split/val \
PRETRAINED_PATH=/data/vggt_as_worldmirror.safetensors \
OUT=./output/worldmirror-benchmark/run1 \
VISION_BUILD_GSPLAT=1 \
bash examples/vision/benchmark/run_worldmirror_benchmark.sh
```

Each run draws a random seed and logs it (`phase.log`, and `seed` in the MLPerf log); set `SEED` only to repeat a run.
The seed sets the training data order, the source and target split of each sample (and, with the dynamic sampler,
the view counts and shapes it draws), the choice of photos
inside each training clip, the augmentation and the random start of the new modules. It does not change the held-out
batches. `STAGE1_STEPS`, `STAGE2_STEPS` and `EVAL_STEPS` change the schedule, and so the scores. The defaults in this
file are 1500, 400 and 10.

**Quality targets and MLPerf logging.** `STAGE1_TARGET` (a geometry score, lower is better) and `STAGE2_TARGET` (a PSNR
in dB, higher is better) make a stage stop at the first evaluation that meets its target; the step count becomes a cap
and the learning-rate schedule keeps its full length. The stage writes a `run_stop` row (`success` or `aborted`) to its
`metrics.jsonl`. A target metric that the evaluation does not produce stops the run at the first evaluation. The
step-0 baseline evaluation (`eval_at_start`) is only a reference point: it runs before `run_start`, is not in the
MLPerf log and never counts as meeting the target. `MLPERF_LOGGING=1` also writes `<stage>/mlperf_result.log` in the
MLPerf Training mllog format (`init_start` .. `run_stop`, `eval_accuracy` with `samples_count`), which needs the
`mlperf-logging` package; it cannot be combined with `resume_from_checkpoint`. No target value is decided yet
(section 7). The optimizer events come from the built optimizer: `opt_name`, the AdamW betas and epsilon,
`opt_base_learning_rate` (the highest group rate, the 2e-4 new-module rate), `opt_adamw_weight_decay` (0.1), and
`opt_param_groups`, which lists every group with its rate, weight decay and parameter count. `MLPERF_SUBMISSION_ORG`,
`MLPERF_DIVISION`, `MLPERF_STATUS` and `MLPERF_PLATFORM` set the submission fields (defaults
`reference_implementation`, `closed`, `onprem` and `<GPUs>xGPU`). With `MLPERF_LOGGING=1` the script also drops the
host page cache before each stage (`DROP_CACHES`, which needs root and affects every process on the host);
`cache_clear` is `true` in the log only when that succeeded.

The run script keeps `stage1/metrics.jsonl`, `stage2/metrics.jsonl`, `logs/` and `score.json`. Once `score.json` is
written it deletes every checkpoint and exported weight; if scoring fails they are kept. Set `KEEP_CHECKPOINTS=1` to
keep them always. `score_worldmirror.py <run_dir> --stage1-steps N --stage2-steps M` recomputes `score.json` from the
two metrics files (the step counts default to 1500 and 400).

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
([`amd/hywm-3dwm-subset20`](https://huggingface.co/datasets/amd/hywm-3dwm-subset20), which may need access; its README
describes how it was chosen, with seed 42). The HyperSim part is 152 of the 759 HyperSim sub-scenes. They belong to
131 scenes. The exact list is `selected_scenes` in `subset/hypersim_manifest.json`, and the frames of each sub-scene
are listed in `subset/frame_lists.json`. Both files are in the repo, and `subset/make_frame_lists.py` writes the JSON
from the subset's original `.h5` files.

### 1.2 How the folder is built

`primus/backends/vision/data_prep/hypersim.py` builds the folder from the public HyperSim data:

1. It reads the manifest and the frame lists, which say which sub-scenes and which frames to build.
2. For every scene it opens Apple's public zip
   (`https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/<scene>.zip`, 2 to 8 GB each)
   over HTTP and fetches only the entries it needs with range requests. Nothing large is downloaded or kept.
3. It converts each frame to the training layout (below), with the conventions of CUT3R's
   `preprocess_hypersim.py`, which the HunyuanWorld-Mirror README points to for its training data.

| Output | From HyperSim |
|---|---|
| `NNNNNN_rgb.png` | The linear HDR color image, tone-mapped: brightness scaled so the 90th percentile of valid pixels is 0.8, gamma 1/2.2, 8 bit. |
| `NNNNNN_depth.npy` | HyperSim stores the distance along each pixel's ray. The converter turns it into planar depth `z`: `distance / norm(x, y, f) * f`. Meters. |
| `NNNNNN_cam.npz` | `intrinsics`: 3x3 from the projection matrix in ml-hypersim's `metadata_camera_parameters.csv`, with the principal point at the image center. `pose`: 4x4 camera to world, OpenCV axes, meters. |

The converter follows CUT3R's conventions. The authors' own conversion output is not available, so the result is not
guaranteed to be bit-identical to theirs. A scene is skipped when its projection matrix has a nonzero skew (the
upstream rule).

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

- Each sample is a group of **8 photos of one sub-scene** at **518x392** (4:3, the HyperSim aspect), with
  augmentation. Every image has the same shape, and the held-out batches use it too. The settings are
  `data.fixed_num_views` (`FIXED_NUM_VIEWS`) and `data.fixed_resolution`.
- **Global batch size.** `data.global_batch_size` (`GLOBAL_BATCH_SIZE`) is the number of samples per optimizer step
  over all GPUs; each GPU takes `global_batch_size / (GPUs x gradient_accumulation_steps)` samples per step, which
  must fit in `max_images_per_gpu` (24 images, so at most 3 samples of 8 photos). Unset, each GPU takes 3 samples, so
  the global batch is 24 on 8 GPUs. The MLPerf log records it as `global_batch_size`.
- **Every step is full.** An epoch is 384 samples drawn from the training scenes with replacement
  (`data.samples_per_epoch`; 400 with the dynamic sampler), split evenly over the GPUs. 384 is 2^7 x 3, so the global
  batches 16, 24, 32, 48, 64, 96, 128, 192 and 384 divide it (256 does not). On 8 GPUs with the default batch of 24
  an epoch is 16 full steps. Startup fails if `global_batch_size` does not divide the epoch, so an optimizer step is
  never short and never crosses an epoch, with or without gradient accumulation; the error lists the batch sizes that
  work on that setup. Reference convergence points should use batch sizes from that list. Held-out batches do not
  depend on the global batch size.
- **Which batch sizes fit.** At 8 photos a GPU holds at most 3 samples, so `global_batch_size` can be at most
  3 x GPUs x `gradient_accumulation_steps`, and it must be a multiple of GPUs x `gradient_accumulation_steps`. Without
  accumulation that is 16 or 24 on 8 GPUs, up to 48 on 16, 96 on 32 and 192 on 64. Larger batches need more GPUs or
  `training.gradient_accumulation_steps` (the shipped configs use 1).
- `FIXED_NUM_VIEWS=0` switches back to the paper's dynamic sampler: 2 to 24 photos per sample drawn every step,
  `floor(24 / photos)` samples per GPU (at least 1), an aspect ratio between 0.5 and 2.0 and 100k to 250k pixels.
  The batch size and the step cost then change from step to step, so there is no single global batch size.
- About 1 sample in 5 (`allview_p=0.2`) uses every photo as input and has nothing to render. The rest hide some of
  their photos from the model. Those hidden photos are the **target photos**.
  - Stage 1 predicts geometry for all photos of the sample.
  - Stage 2 predicts Gaussians from the input photos and renders them at the target photos' cameras.
- Optimizer: AdamW (betas 0.9 and 0.95, weight decay 0.1). Learning rate 2e-5 for the pretrained VGGT weights,
  1e-4 for the backbone and 2e-4 for new modules, with a cosine decay to 0.1x and no warmup. No gradient clipping.
  bf16 autocast, DDP on 8 GPUs.

**Held-out evaluation** runs every 10 steps with no gradients, on **one fixed list of 16 batches**
(`training.eval_total_batches`) of the held-out volumes. Every GPU builds the same list with the held-out loader's own
seed (`data.val_seed`, default 1234), keeps batches `rank, rank + world, ...` of it, and the metrics are summed over all
GPUs and divided by 16. Each batch is seeded from its position in the list (`eval_seed + index`, for the Python, NumPy
and torch random generators), so the random condition flags of a batch are the same whichever GPU runs it;
`training.eval_condition_flags` can fix them instead.
The score is therefore the same on 1, 8 or 64 GPUs, at every evaluation and in every run whatever the training seed.
Evaluation batches whose loss is not finite are counted (`eval_nonfinite_batches`) and an evaluation with any of them
cannot meet the quality target. The training loss is logged at every step.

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
two forms above are algebraically equal. `score_worldmirror.py` computes it from the metrics file.

*Why it is the right number.* The confidence terms can fall without the geometry getting better, so the raw total
is a poor score: it can go negative, and it moves a lot from one evaluation to the next. The geometry score removes
that effect and is much steadier. It still covers everything Stage 1 trains (camera, depth, points, normals) and
keeps the camera weight of 5 that training uses.

*Parts of the score.* The score is the sum of four parts: camera, depth (regression + gradient), points (regression +
gradient) and normal. Reading the parts separately shows which one is changing.

### Stage 2 score: held-out novel-view PSNR (higher is better)

For each target photo, render it from the predicted Gaussians and compare it with the real photo (pixels in
[0, 1], valid pixels only, average over the 3 color channels):

```text
mse  = mean over valid pixels and channels of (rendered - real)^2
PSNR = -10 * log10(mse)             in dB, per target photo
score = mean of PSNR over the target photos of the held-out batches
```

`primus/backends/vision/models/nvs_metrics.py` computes it (`psnr`, together with `ssim` with an 11x11 Gaussian
window averaged over the windows that hold only valid pixels, and `lpips_per_image`). A target photo with no valid
pixel is left out of the mean. Each metric is averaged over the held-out batches that have target photos. SSIM and
LPIPS are reported next to it and are not the pass number.

*Why it is the right number.* Stage 2 exists to render views the model has not seen, and PSNR is measured only on
those target photos, from the same renders the render loss uses, on rooms that were never trained on. It is also
the standard novel-view number in the paper. Train loss is not used for it: a single Stage 2 train step varies a lot
from step to step, and it includes terms that are not about the rendered image.

### How a score is taken

The mean of the last 10 held-out evaluations of the stage (the last 100 steps). The model at the final step is the
one scored. Nothing is selected from the middle of training.

## 5. Loss curves and convergence

Each run writes every train step and every held-out evaluation to `stage1/metrics.jsonl` and `stage2/metrics.jsonl`
(one JSON line each, no smoothing). Plot the raw values to see the curves.

`score_worldmirror.py` also reports a plateau check: the mean of the last 20% of evaluations against the mean of the
preceding 20%. "Flat" means within 5%. It also reports the mean train loss over the last 200 steps, the number of
logged steps and evaluations, skipped steps, whether every logged value is finite, and `complete` (the log reaches
the expected step count, or the stage stopped at its quality target; `converged_step` and `converged_samples` say
when). A fresh run in a used output directory moves the old log to `metrics.prev.jsonl`. A
resumed run appends, and the scorer keeps the last row of any step logged twice.

## 6. Results

This document does not include results. Each run writes its own `score.json`, and the checks in it (skipped steps,
finite values, `complete`, and the plateau check) say whether the run is usable.

## 7. Not decided yet

- **Pass thresholds.** There is no numeric pass line yet. A possible rule is the mean plus or minus 3 standard
  deviations over several reference seeds, with a run passing when both scores meet their lines. The thresholds
  need more reference runs first, and those runs must be made with `run_worldmirror_benchmark.sh` as shipped. The
  earlier reference runs (next item) used a helper that is not in this repo, so they cannot be reproduced from it
  and must not be used to set a pass line.
- **Quality target values.** The trainer can stop at a target (`STAGE1_TARGET`, `STAGE2_TARGET`), but the values are
  not chosen. They should come from reference runs at several batch sizes, as MLPerf reference convergence points.
- **Fixed shape against the paper's quality.** The paper trains with the dynamic sampler. Whether 8 photos at
  518x392 reach the same quality is not measured yet, and runs with the two settings are not comparable.
- **Schedule length.** The scores depend on the schedule. A different `STAGE1_STEPS` gives a different geometry score,
  so compare runs only with the same steps and `EVAL_STEPS`. The run script sets `LR_SCHEDULE_STEPS` to the step count.
- **How the reference runs were launched.** Those runs used seed-specific starting weights built with a helper
  outside this repo (the VGGT tensors fixed, the new modules and the Gaussian head drawn from the seed). The run
  script uses the documented loading path instead (`PRETRAINED_PATH` for Stage 1, `PRETRAINED_CKPT` for Stage 2),
  where the new modules start from the trainer's seeded random initialization. Scores from the two paths are not
  expected to match exactly.

## 8. Files

| Path | What it is |
|---|---|
| `configs/MI355X/worldmirror-stage1-posttrain.yaml`, `worldmirror-stage2-posttrain.yaml` | The benchmark configs (1500 and 400 steps). |
| `benchmark/prepare_hypersim.sh` | Builds the HyperSim folder and the volume split. |
| `benchmark/run_worldmirror_benchmark.sh` | One seed, both stages, score, checkpoint cleanup. |
| `benchmark/score_worldmirror.py` | Reads the two metrics files and writes `score.json`. |
| `primus/backends/vision/data_prep/hypersim.py` | HyperSim zips to the training layout. |
| `primus/backends/vision/data_prep/split.py` | Train and held-out split by volume. |
| `primus/backends/vision/models/nvs_metrics.py` | PSNR, SSIM and LPIPS on target photos. |
| `primus/backends/vision/trainers/fsdp2.py` | The held-out evaluation loop and metrics logging. |
