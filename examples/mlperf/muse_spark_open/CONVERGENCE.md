# Matched TextVQA convergence runs on MI355X

Use these settings to compare the shape of the validation curves for full SFT and
LoRA on Muse Spark Open. Both start from the same converted 62-layer checkpoint.
The original 16-node LoRA and SFT configurations retain their defaults.

| Recipe | Nodes × GPUs | TP / PP / EP | Sequence parallel | Peak LR | Minimum LR |
| --- | --- | --- | --- | --- | --- |
| [Full SFT](config_MI355X_16x8x1_sft_curve.sh) | 16 × 8 | 8 / 2 / 64 | On | 1.25e-7 | 1.25e-8 |
| [LoRA, steep early accuracy rise](config_MI355X_4x8x1_lora_curve.sh) | 4 × 8 | 1 / 1 / 32 | Off | 1e-4 | 1e-5 |
| LoRA, smoother validation loss | 4 × 8 | 1 / 1 / 32 | Off | 2.5e-5 | 2.5e-6 |

These are single-seed experimental settings. The full SFT rate was selected for
an early decline in loss followed by a plateau. The two LoRA choices emphasize
different curve shapes. The lower LoRA rate also yielded higher final accuracy
in this comparison. A different seed can change the ranking.

- Use seed 56842545, global batch 64, microbatch 1 and 1,080 optimizer steps.
  This covers 69,120 examples, just under two passes over the 34,602 training
  questions. The step count stays fixed so every 54th step is an evaluation.
- Use distributed AdamW with betas 0.9 and 0.95, weight decay 0.1, gradient
  clipping 1.0, 20 warmup steps and cosine decay to 10% of peak LR.
- Full SFT trains the vision tower, projector and decoder. LoRA trains rank-16
  adapters on the decoder attention projections with alpha 32 and dropout 0.1,
  plus the full vision projector. The [LoRA experiment](configs/GB300/muse_spark_open_textvqa_lora.yaml)
  disables Primus Turbo and inherits the MI355X data and objective settings.
- Evaluate both teacher-forced loss and greedy TextVQA accuracy on the same
  first 1,000 validation questions every 3,456 training samples. Inspect the
  20 scheduled pairs without smoothing. Changing parallelism can change
  floating-point results, even with a fixed seed.

## Run with SPUR

Follow [the input preparation instructions](LORA.md#inputs) and the
[SPUR setup](LORA.md#spur-with-docker). Run from the Primus checkout on shared
storage with the six absolute paths used by the launcher. Set the account,
partition and QoS for your cluster. Submit one recipe at a time.

```bash
recipe=examples/mlperf/muse_spark_open
export SEED=56842545
inputs=("$PWD" "$MODEL" "$CHECKPOINT" "$TEXTVQA" "$LOGGING" "$RESULTS")
resources=(-A "$ACCOUNT" -p "$PARTITION" -q "$QOS" --ntasks-per-node=1
           --gpus-per-node=8 --exclusive -c 128 --mem=1600G -t 14:00:00)

# Full SFT
sbatch "${resources[@]}" -N16 -n16 -J muse-sft \
  "$recipe/run_with_spur.sh" --config MI355X_16x8x1_sft_curve "${inputs[@]}"
```

Use the same shell variables for either LoRA choice.

```bash
# LoRA with the steeper early accuracy rise
sbatch "${resources[@]}" -N4 -n4 -J muse-lora \
  "$recipe/run_with_spur.sh" --config MI355X_4x8x1_lora_curve "${inputs[@]}"

# Alternative LoRA rate for smoother loss
sbatch "${resources[@]}" -N4 -n4 -J muse-lora-low \
  "$recipe/run_with_spur.sh" --config MI355X_4x8x1_lora_curve "${inputs[@]}" \
  PRIMUS_LR=2.5e-5 PRIMUS_MIN_LR=2.5e-6
```

The SPUR launcher also accepts the original invocation without `--config`.
That selects the original `MI355X_16x8x1_lora` layout. For
[Slurm](README.md#several-nodes-slurm), set `DGXSYSTEM` to the new config name
and explicitly export `SEED=56842545` in the submitting shell.

## Check the schedule and output

Preview the command locally from the repository root without starting training.

```bash
for config in MI355X_16x8x1_sft_curve MI355X_4x8x1_lora_curve; do
  (
    export PRIMUS_PATH="$PWD"
    source "examples/mlperf/muse_spark_open/config_${config}.sh"
    MLPERF_DRY_RUN=1 bash examples/mlperf/muse_spark_open/run_and_time.sh
  )
done
```

Read `$RESULTS/<job-id>/node-0/console.log` for `validation loss` per question
and per token and `TextVQA accuracy`. Use the per-question value for the loss
curve. The MLLOG `eval_accuracy` event carries the fractional accuracy and
sample count. Each step represents 64 training samples. The 1.0 target
keeps the schedule running through the last evaluation. MLLOG can report
`aborted` if the target is unmet. Check process exit status and all 20 pairs
before accepting a run. The recipes do not save training checkpoints.
