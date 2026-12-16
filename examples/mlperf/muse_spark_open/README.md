# Muse Spark Open TextVQA SFT (MLPerf Training reference, Primus)

Reference implementation of the proposed MLPerf Training benchmark: supervised fine-tuning of
**meta-models/Muse-Spark-Open-816B-A42B** on **TextVQA** image question answering, on Primus's
native Megatron backend.

| | |
|---|---|
| Model | `meta-models/Muse-Spark-Open-816B-A42B` @ `0fb02478b02565b2ce7fc57e6051c91172774ac9` (822B parameters, MoE text decoder + 50-layer vision tower; the audio tower is not built) |
| Trained | the language model, the vision tower and its projector (`muse_spark_vision_trainable: true`) |
| Data | `facebook/textvqa` (CC BY 4.0), parquet conversion @ `adeddaaa993f9f09c7ba460762c03628f37aa298`: 34,602 train / 5,000 validation questions |
| Loss | cross entropy on the answer tokens and the end of the assistant turn, **averaged per question**: the mean over the global batch's questions of each answer's mean token loss, at any micro-batch size ([Loss](#loss)) |
| Optimizer | AdamW (Megatron `adam`, decoupled weight decay 0.1, betas 0.9 / 0.95), cosine schedule |
| Quality metric | TextVQA accuracy (the standard soft VQA accuracy, TextVQA's answer normalization) of greedy answers on the validation set |
| Target | **not set yet**; proposed: 0.900 on the first 1,000 validation questions at LR 1.25e-6 (every seed reaches it in 0.4-0.8 epoch; see [Full model](#full-model-16-nodes)); `TARGET_ACCURACY` |

## Status

| Piece | State |
|---|---|
| Single node, 4-layer cut (`config_MI355X_1x8x1_cut4.sh`) | **Runs end to end** (tested on 8x MI325X): conversion with the vision tower, trainable tower, TextVQA data, evaluation by generation, MLLOG |
| Full model, 16 nodes (`config_MI355X_16x8x1.sh`) | **Runs** on 16 x 8 MI355X: zero-shot evaluation, three one-epoch pilots, save and reload, HF export of the trained model |
| One MI455X, 1-layer cut (`configs/MI455X/config_MI455X_1x1x1_cut1.sh`) | **Not run yet**: the configuration and launcher ([MI455X](#mi455x)) |
| Quality target | not set yet: zero-shot 79.6 %, one epoch at LR 1.25e-6 90.0-90.8 % (4 seeds, 1,000 questions); proposed 0.900 |

The checks behind the implementation (each against Hugging Face `transformers` 5.20, the
numerical reference) are listed under [Validation](#validation).

## Files

- `configs/MI355X/muse_spark_open_textvqa_sft.yaml`: the experiment (`post_trainer`, native Megatron
  SFT, `sft_conversation_format: image_qa`). Values that differ between systems come from the
  config script's environment.
- `config_MI355X_1x8x1_cut4.sh`: one node, a 4-layer cut of the checkpoint (development and CI size).
- `config_MI355X_16x8x1.sh`: the full model on 16 nodes.
- `configs/MI455X/`: one MI455X (gfx1250) with a 1-layer cut: the experiment
  (`muse_spark_open_textvqa_sft.yaml`), its config script (`config_MI455X_1x1x1_cut1.sh`), data and model
  setup (`setup_MI455X_1x1x1_cut1.sh`) and launcher (`run_MI455X_1x1x1_cut1.sh`). `run_with_docker.sh` finds a config script next to itself or under
  `configs/<GPU model>/`.
- `run_with_docker.sh`: host-side launcher, N timed trials in one container (as the other recipes).
- `run_and_time.sh`: the timed run inside the container (`primus-cli direct -- train posttrain`).
- `runtime_tunables.sh`: optional host tuning before each trial (`RUN_RUNTIME_TUNABLES=1`).
- `scripts/prepare_textvqa.py`: downloads and checks the pinned TextVQA, writes images and JSONL.
- `scripts/make_hf_cut.py`: a depth cut of the checkpoint, downloading only the kept tensors.
- `scripts/make_random_hf_cut.py`: the same cut with random weights (speed runs).
- `scripts/hf_textvqa_eval.py`: the same evaluation with Hugging Face (zero-shot baseline, cross-check).

The code it uses: `primus/backends/megatron/sft/image_qa_dataset.py` (data),
`sft/image_qa_eval.py` and `patches/image_qa_eval_patches.py` (evaluation by generation),
`sft/vqa_metric.py` (metric and answer rule), `patches/mlperf_logging_patches.py` (MLLOG), and the
Muse Spark model with its vision tower (`primus/backends/megatron/core/models/muse_spark/`).

## 1. Data and model

Everything goes under one host directory, mounted at `/data` in the container.

```bash
export DATADIR=/data/mlperf_muse_spark_open
# TextVQA: ~7 GB of parquet, checked against the pinned sha256s; ~7 GB of images and JSONL
python examples/mlperf/muse_spark_open/scripts/prepare_textvqa.py --out ${DATADIR}/textvqa
# single node: a 4-layer cut (~116 GB of the 1.6 TB checkpoint; HF_TOKEN with access to the model)
HF_TOKEN=... python examples/mlperf/muse_spark_open/scripts/make_hf_cut.py \
    --out ${DATADIR}/Muse-Spark-Open-816B-A42B-cut4 --layers 4
```

The scripts need `huggingface_hub`, `pyarrow`, `requests` and Pillow (all in `rocm/primus:v26.9`).

**TextVQA preparation.** Each question becomes one row
`{question_id, image, question, answer, answers}`: `answers` are the 10 human answers (for the
accuracy), `answer` is the training target, chosen by a fixed rule
(`vqa_metric.training_answer`): the most frequent answer after TextVQA's normalization, ties to
the earliest, written as its first raw occurrence. `manifest.json` records the revision, the
shard checksums, the row counts and the JSONL checksums. Expected:

| split | rows | images | `jsonl_sha256` (first 16) |
|---|---|---|---|
| train | 34,602 | 21,953 | `efedf97b0e4fb953` |
| validation | 5,000 | 3,166 | `5439f4eda788568e` |

**Prompt.** Muse Spark's own processor and chat template build every sample: the user turn holds
the image and the question, the assistant turn the answer, ended by the template's `<|eot|>`.
The template's inputs from the environment are pinned
(`sft_chat_template_kwargs: {"current_date": "2026-01-04", "reasoning_effort": "low"}`; its
default date is the day of the run), so the tokens are the same every day. Every question ends
with the usual short-answer instruction for TextVQA with chat models
(`sft_image_qa_question_suffix: "\nAnswer the question using a single word or phrase."`), in
training and in evaluation: without it the released model answers in sentences ("The camera in
the image is a **Dakota Digital Single-Use Camera**"), which never match the human answers
(0 % zero-shot on 1,000 validation questions). Image tokens: Muse Spark's processor gives an image up to 4,096
tokens (14-pixel patches, merged 2 x 2). 99 % of TextVQA's images are at most 1 MP (at most about
1,340 tokens), but a few are up to 24 MP; `sft_image_max_tokens: 1600` caps an image's tokens (the
processor resizes it down: 7 training and 4 validation images), so the system prompt, the image,
the question and the answer always fit in `seq_length` 2048.

<a id="loss"></a>**Loss.** Each question's answer-token cross entropy is averaged over its own tokens, and
those means are averaged over the global batch's questions (`sft_loss_average: sample` with
`calculate_per_token_loss: true`; docs/04-technical-guides/native-sft-lora.md, "Loss averaging").
Every question weighs the same, as in the metric (TextVQA accuracy is a mean over questions),
whatever its answer length (1 to about 10 tokens plus `<|eot|>`), and the objective does not change
with the micro-batch size, the DP size or the number of micro-batches: a submission may raise
`micro_batch_size` for throughput without changing what is trained. At micro-batch size 1 this is
exactly what the pilots and the validation below ran (Megatron's default averaging,
`calculate_per_token_loss: false`, at micro-batch size 1); the default averaging was not kept
because at a larger micro-batch size it becomes a token mean inside each micro-batch.

**Data order.** The training rows are read in a seeded permutation per epoch (seed: the run's
`SEED`), in order (`dataloader_type: single`), so the global order is the same at any layout;
Megatron's random sampler (`cyclic`, the SFT default) would shard the rows per data-parallel rank
and make it depend on the number of ranks. The validation rows are read in file order.

## 2. Run

```bash
export DATADIR=/data/mlperf_muse_spark_open
export LOGDIR=${DATADIR}/results
export DGXSYSTEM=MI355X_1x8x1_cut4          # or MI355X_16x8x1 (multi-node launcher: not provided yet)
export CONT=rocm/primus:v26.9
export NEXP=1                               # timed trials
# export SEED=1234                          # same seed for every trial (default: random per trial)
bash examples/mlperf/muse_spark_open/run_with_docker.sh
```

The first trial converts the checkpoint (the posttrain hook, with the vision tower) into
`${DATADIR}/megatron_checkpoints/`; later trials reuse that conversion. The container gets
`transformers==5.20.0` (Muse Spark support) and `mlperf-logging` (`MLPERF_LOGGING_REF`).

Inside an existing container (as `run_with_docker.sh` does):

```bash
source /workspace/Primus/examples/mlperf/muse_spark_open/config_MI355X_1x8x1_cut4.sh
MUSE_SPARK_HF_PATH=/data/Muse-Spark-Open-816B-A42B-cut4 TEXTVQA_DIR=/data/textvqa \
    bash /workspace/Primus/examples/mlperf/muse_spark_open/run_and_time.sh
```

<a id="mi455x"></a>**MI455X.** One GPU with a 1-layer cut of the checkpoint, the same flow as the 4-layer cut
on MI355X (conversion with the vision tower, trainable tower, TextVQA, evaluation by generation,
MLLOG). Differences from the MI355X experiment: EP 1 (all 256 experts on the GPU); the decoder's
attention on Primus-Turbo's gfx1250 FlyDSL kernel; the Muse Spark norm regions compiled and the fused
QK norm + RoPE kernel; Primus' fused HIP Adam with the in-kernel gradient clip; the grouped GEMMs on
Primus-Turbo's default backend. The global batch is 12 at micro-batch size 1, the 12 micro-batches per
step per GPU of the MAIDAS projection's Config 1, so step times compare with the projection directly.

```bash
export DATADIR=/data/mlperf_muse_spark_open LOGDIR=${DATADIR}/results
bash examples/mlperf/muse_spark_open/configs/MI455X/setup_MI455X_1x1x1_cut1.sh   # CPU only
bash examples/mlperf/muse_spark_open/configs/MI455X/run_MI455X_1x1x1_cut1.sh
```

`setup_MI455X_1x1x1_cut1.sh` makes the 1-layer cut and TextVQA under `DATADIR` in CPU-only containers
of the run's image, each step logged to `${DATADIR}/setup_logs/`. The cut's weights
(`MUSE_SPARK_WEIGHTS`): `unsloth` (default), the released bf16 weights from
`unsloth/Muse-Spark-Open-816B-A42B`, an ungated upload (pinned commit; the same config, processor and
chat template as the revision `make_hf_cut.py` pins: for speed runs, not the accuracy reference);
`meta`, the gated repository (`HF_TOKEN`); `random`, random weights (`scripts/make_random_hf_cut.py`)
with the same model files, converted and trained as the released ones. About 35 GB for the cut, as
much again for its conversion on the first run, and 14 GB for TextVQA.

The launcher sets `DGXSYSTEM=MI455X_1x1x1_cut1`, an image with gfx1250 builds of torch and
Primus-Turbo (`CONT`), and pins `flydsl==0.3.4.1` in the container (`CONT_SETUP`): Primus-Turbo's
gfx1250 attention accepts flydsl 0.3.4.x only.

Useful overrides (environment, read by the config scripts):

| Variable | Meaning |
|---|---|
| `PRIMUS_TRAIN_ITERS`, `PRIMUS_GLOBAL_BATCH_SIZE`, `PRIMUS_LR`, `PRIMUS_MIN_LR`, `PRIMUS_LR_WARMUP_ITERS` | schedule |
| `PRIMUS_EVAL_INTERVAL`, `PRIMUS_EVAL_SAMPLES` (0: all 5,000) | evaluation cadence and size |
| `TARGET_ACCURACY` | the quality target (the run stops at the first evaluation that reaches it) |
| `PRIMUS_TP`, `PRIMUS_PP`, `PRIMUS_EP`, `PRIMUS_SP` | layout |
| `PRIMUS_PRETRAINED_CHECKPOINT` | a Megatron conversion made beforehand (`config_MI355X_16x8x1.sh` sets it; empty: the posttrain hook converts `MUSE_SPARK_HF_PATH` first). The hook reads it from the experiment file, so a `--pretrained_checkpoint` in `EXTRA_ARGS` does not stop the conversion |
| `EXTRA_ARGS` | more Primus CLI overrides, e.g. `--sft_eval_predictions_dir /results/predictions`, `--skip_train true` (evaluation only: the zero-shot baseline), `--save <dir> --save_interval N` |

## 3. Evaluation

After every evaluation step (`eval_interval`), the training model answers the validation
questions by greedy decoding (at most 16 new tokens, stopping at `<|eot|>` or EOS) through
Megatron's forward-only pipeline schedule, so any TP / PP / EP layout the training uses works.
The answers are scored with TextVQA's soft accuracy (`min(#matching human answers / 3, 1)`,
averaged over the 10 leave-one-out subsets, after TextVQA's answer normalization) and logged as
`eval_accuracy`; the teacher-forced validation loss is logged too. The run stops at the first
evaluation that reaches `TARGET_ACCURACY` (`run_stop` `success`), else at `train_iters`
(`run_stop` `aborted`).

`scripts/hf_textvqa_eval.py` runs the same evaluation with Hugging Face `transformers` (same
prompts, stops, limit and metric), for the zero-shot baseline of the released model and as a
cross-check of the Primus evaluation:

```bash
python examples/mlperf/muse_spark_open/scripts/hf_textvqa_eval.py \
    --model /data/Muse-Spark-Open-816B-A42B-cut4 --data /data/textvqa/validation.jsonl \
    --samples 128 --predictions hf.jsonl
```

## 4. MLPerf logging

`mlperf_mode: true` installs `patches/mlperf_logging_patches.py`: `:::MLLOG` lines on stdout and
in `MLLOG_OUTPUT_FILE` (`/results/mlperf_logging.out`): `init_start`, `submission_*`
(`submission_benchmark: muse_spark_open`), `target_accuracy`, `seed`, the hyperparameters,
`init_stop` / `run_start`, `tracked_stats` (train loss), `block_*`, `eval_start` /
`eval_accuracy` / `eval_stop`, `throughput`, and `run_stop`. MLPerf's compliance checker has no
ruleset for this benchmark yet (`CHECK_COMPLIANCE=1` runs it, non-blocking).

## Validation

On 8x MI325X, `rocm/primus:v26.9`, transformers 5.20, the 4-layer cut of the released checkpoint
unless stated:

- **Vision tower against HF** (`get_image_features`): 50 TextVQA validation images, fp32 median
  relative error 2.0e-5 (HF's own eager-vs-sdpa floor 1.8e-5), bf16 within HF's bf16 floor.
- **Image-conditioned log-probabilities** against HF: max abs error 1.7e-5, 85/85 top-5.
- **Training forward against HF**: the iteration-1 loss of 8 TextVQA samples is 15.07680 in
  Primus and 15.07500 in HF fp32 (15.07264 in HF bf16); the same loss at TP 1, TP 2 + SP, TP 4,
  PP 2.
- **Vision-tower gradients against HF** (small config, 2–4 GPUs): every gradient shard equal to
  HF's (≤ 1.5e-6 relative) at TP 1 / 2 / 4, with and without sequence parallelism, with the
  `local` and `te` linear backends.
- **Checkpoint save and resume** with optimizer states (TP 1, and TP 2 + PP 2 + EP 4): the
  resumed steps equal the original run's.
- **Evaluation by generation against HF** (128 validation rows, the untrained cut, 16 new
  tokens): against HF fp32, Primus bf16 decodes as closely as HF's own bf16 (first token equal on
  117 / 128 rows vs HF bf16's 119; mean common prefix 8.8 of 16 tokens, the same as HF bf16's);
  PP 2 decodes token for token as TP 1. (An untrained cut's top tokens are near ties, so bf16
  rounding alone changes some answers.)
- **The recipe** (`config_MI355X_1x8x1_cut4.sh`, the full TextVQA training set, GBS 32,
  100 steps): train loss 13.5 -> 5.0; TextVQA accuracy on 512 validation rows 5.4 % at step 50,
  5.8 % at step 100 (a 4-layer cut learns the answer prior: mostly "yes"); one `eval_accuracy` per
  evaluation, `run_stop` `aborted` at `train_iters`. With `TARGET_ACCURACY=0.03` the run stops at
  the first evaluation that reaches it (step 25, `run_stop` `success`).
- **The launcher**: `run_with_docker.sh` on the host (container, pinned packages, conversion on
  the first trial, the timed run, `RESULT` line, MLLOG artifacts, the host's `SEED`).
- **Data and cut scripts**: `prepare_textvqa.py` reproduces the counts and checksums above;
  `make_hf_cut.py --layers 1` gives the expected config and tensors, byte-identical to the same
  tensors of the 4-layer cut.

### Full model, 16 nodes

On 16 x 8 MI355X (TP 8, PP 2, EP 64, DP 8; GBS 128, MBS 1, `rocm/primus:v26.9`), the released
checkpoint converted once with the vision tower:

- **Zero-shot** (evaluation only, `--skip_train true`): TextVQA accuracy **78.96 %** on the 5,000
  validation questions (79.63 % on the first 1,000). The same evaluation in HF `transformers`
  (bf16, one node) on the first 500: 79.94 %, Primus 80.50 %, the same answer on 472 of 500
  (the rest bf16 near ties: "KICKER" / "Kicker", "5" / "Five"). Without the short-answer
  instruction the model answers in sentences: 0 %.
- **LR sweep, one epoch each** (270 steps, cosine LR to 0, 10 warmup steps, MBS 1): TextVQA
  accuracy on the first 1,000 validation questions (zero-shot 79.6 %), every 27 or 54 steps:

  | LR | seeds | step 27 | step 54 | step 108 | step 162 | step 216 | step 270 |
  |---|---|---|---|---|---|---|---|
  | 1e-5 | 1234 | | 79.7 | 84.2 | 83.6 | 85.4 | 86.6 |
  | 5e-6 | 1234, 4321, 101, 202, 303 | | 82.6-85.4 | 82.2-87.0 | 86.8-88.5 | 87.9-89.2 | 87.5-89.4 |
  | 2.5e-6 | 1234, 4321, 101, 202 | 88.7-89.3 | 87.4-88.8 | 88.1-89.4 | 88.8-89.7 | 88.9-90.2 | 89.4-90.3 |
  | **1.25e-6** | 1234, 4321, 101, 202 | 88.9-89.6 | 89.3-89.8 | 89.7-90.0 | 89.5-90.5 | 90.0-91.0 | **90.0-90.8** |
  | 6.25e-7 | 1234 | 88.1 | 89.8 | 89.5 | 90.0 | 90.3 | 90.3 |

  LR 1.25e-6 is the highest and the steadiest (no dip below 88.9 % after step 27, where 2.5e-6
  dips to 87.2 %); 6.25e-7 is no better. Every 1.25e-6 seed first reaches 0.900 between steps
  108 and 216 (0.4-0.8 epoch) and 0.895 between steps 27 and 81. Train loss at 5e-6: 2.77 at
  step 1, 0.21 over the last 27 steps. A 5e-6 run (seed 4321) at step 270: **87.83 %** on all
  5,000 questions, against 87.49 % on the first 1,000.
- **Micro-batch size** (`sft_loss_average: sample`, seed 1234, the 5e-6 warmup): at MBS 2 and at
  MBS 4 the losses of steps 1 and 2 are exactly the MBS-1 pilot's (2.7674, 2.7376; step 2 follows
  step 1's update), so a larger micro-batch trains the same objective. MBS 4 fits (TP 8, PP 2,
  EP 64). Throughput over 12 steps: 13.4 samples/s at both MBS 2 and MBS 4 (no MBS-1 number on the
  same footing yet).
- **Save and reload**: the step-270 save, loaded into an evaluation-only run, answers the 1,000
  questions exactly as the training run did at step 270.
- **Save and resume** with optimizer states (20 steps, saved at step 10 to Lustre in 2.6 min;
  resumed with `--load <save> --finetune false`): the resumed step 11 has the uninterrupted run's
  loss exactly (0.2429), the LR schedule and sample count continue, and steps 12-20 stay within
  the run-to-run spread of two uninterrupted runs (training is not bitwise deterministic here:
  two fresh runs agree on steps 1-2 and differ by up to 44 % by step 6). The recipe sets
  `finetune: true` (a fine-tune starts at iteration 0 from the converted weights), so a resume
  must pass `--finetune false`, else it restarts at iteration 0 without optimizer states.
- **HF export of the trained model** (`muse_spark_hf_export --verify`, all 2,000 tensors; the
  round trip back to Megatron exact in all 33,162 tensors, the fp32 residual gates kept fp32):
  HF `transformers` on the export scores 87.60 % on the first 500 questions (Primus 87.24 %),
  the same answer on 490 of 500.
- **Time**: about 10 s per step; evaluation of 1,000 questions about 6.5 min (eval micro-batch
  4), of 5,000 about 28 min; checkpoint load 3 min, save without optimizer states 54 s.

`--save` is routed to `$PRIMUS_WORKSPACE/<team>/<user>/<exp>/checkpoints`: on several nodes
point `PRIMUS_WORKSPACE` at storage every node shares, or each node keeps only its own shards.
