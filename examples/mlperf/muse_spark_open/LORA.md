# Muse Spark Open LoRA on 16 MI355X nodes

For four-node LoRA with paired validation loss and accuracy at global batch 64,
see the [matched SFT and LoRA recipes](CONVERGENCE.md).

Use `DGXSYSTEM=MI355X_16x8x1_lora` with [the Slurm launcher](README.md#several-nodes-slurm)
or use the SPUR example below. This is a TextVQA training recipe. The 16-node layout
has been checked with simulated launcher tasks. The original GPU smoke test used eight
nodes with a local Megatron checkpoint workaround.

The [config](config_MI355X_16x8x1_lora.sh) uses the same
[LoRA experiment](configs/GB300/muse_spark_open_textvqa_lora.yaml) as the GB300
recipe, including the inherited MI355X data and loss settings. LoRA trains rank-16
adapters on `linear_qkv` and `linear_proj` across 62 decoder layers. All three vision
projector matrices train in full. The vision encoder and original decoder weights stay
frozen. At the defaults, 42,663,936 adapter and 75,497,472 projector parameters train.

- 16 nodes × 8 GPUs, TP 1, PP 1, EP 64, sequence parallelism off. The 128 ranks
  form two expert replica groups. Each rank handles one sample per optimizer step.
- Global batch 128, microbatch 1, AdamW, peak LR 1e-4, minimum LR 1e-5, ten
  warmup steps, 540 steps by default. These are pilot values.
- By default the recipe evaluates all 5,000 validation questions every 54 steps.
  The placeholder target is 1.0. MLPerf can log `aborted` at the step limit even
  when the training process exits successfully. The reference disables checkpoint
  saving. Keep the logs for the loss curve.

## Inputs

Use the [reference instructions](README.md) to prepare the model, data and vision
checkpoint. Initialize the pinned `third_party/Megatron-LM` and
`third_party/Megatron-Bridge` submodules. The PEFT pre-wrap loader filters the
unsupported `strides` argument from temporary metadata tensors on the affected
PyTorch versions. The normal checkpoint validation remains enabled. There is no
need to edit the Megatron checkout or mount a patched source file.

## SPUR with Docker

Run from the Primus root on shared storage. Supply absolute paths for the HF
processor directory, converted checkpoint root (containing `release/.metadata`),
prepared TextVQA directory, MLCommons logging checkout and output directory.
The launcher uses one task per host, the `ens3` control interface, common active
`ionic` RoCE ports, and the MI355X RCCL topology installed on the compute nodes.
It uses `rocm/primus:v26.9` and installs the pinned processor packages inside
each container. Preload the image on the nodes or optionally set
`MUSE_IMAGE_ARCHIVE` to a shared Docker image archive.

```bash
recipe=examples/mlperf/muse_spark_open
sbatch -A "$ACCOUNT" -p "$PARTITION" -q "$QOS" \
  -N16 -n16 --ntasks-per-node=1 --gpus-per-node=8 --exclusive \
  -c 128 --mem=1600G -t 01:00:00 -J muse-lora \
  "$recipe/run_with_spur.sh" "$PWD" "$MODEL" "$CHECKPOINT" "$TEXTVQA" "$LOGGING" "$RESULTS" \
  PRIMUS_TRAIN_ITERS=5 PRIMUS_LR_WARMUP_ITERS=1 PRIMUS_EVAL_INTERVAL=5 PRIMUS_EVAL_SAMPLES=128
```

For the longer schedule, omit the four trailing overrides and request enough
wall time for training and evaluation. The launcher chooses one seed per job and
records it in `$RESULTS/$job/seed`. It also accepts `PRIMUS_LR`, `PRIMUS_MIN_LR`
and `TARGET_ACCURACY` as trailing overrides. Keep the processor and the checkpoint
from the same model revision.

## Check a run

In `$RESULTS/$job/node-0/console.log`, check for a successful base weight load,
`LoRA Summary`, the trainable parameter count and finite `step` losses. The fraction
printed by the trainer is local to one rank because the experts are sharded.
Check per-rank prediction files under each node's `predictions/` directory.
Extract the unsmoothed training loss from a single MLPerf log with

```bash
sed -n 's/^:::MLLOG //p' "$RESULTS/$job/node-0/mlperf_logging.out" |
  jq -r 'select(.key == "tracked_stats" and .value.train_loss != null) |
         [.metadata.step, .metadata.samples_count, .value.train_loss, .metadata.lr] | @csv'
```
