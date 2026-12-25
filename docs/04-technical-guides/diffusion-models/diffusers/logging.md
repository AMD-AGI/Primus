# Diffusers backend: metric sinks

The diffusers backend logs the per-step metrics (loss, grad_norm, lr, step time, samples/s, TFLOPs/GPU, MFU, memory,
resilience counters) to the console and, optionally, to MLflow, TensorBoard and Weights & Biases. All sinks are YAML
options in the `primus_diffusion_metrics` section; Primus adds no environment variables. W&B credentials
come from wandb's own login (`wandb login`, or wandb's own API-key variable), not from Primus.

```yaml
primus_diffusion_metrics:
  sinks: [tensorboard, wandb]      # any of: mlflow, tensorboard, wandb (default: none)
  sinks_log_interval: 1            # TensorBoard / W&B: log every N steps
  tensorboard_dir: /out/tb         # default: <output_dir>/tensorboard
  wandb_project: flux-pretrain
  wandb_entity: my-team
  wandb_run_name: run-001
  wandb_dir: /out/wandb            # default: <output_dir>
  wandb_mode: offline              # online | offline | disabled (default: wandb's own default)
  canonical_names: false           # also log the shared perf/* names (default: false)
```

## Behaviour

- **Same metric set.** Every sink receives the same metric dict, after the throughput / MFU / memory callbacks and the
  resilience counters have added their keys. The names are identical in MLflow, TensorBoard and W&B (`loss`,
  `grad_norm`, `lr`, `mfu`, ...). Non-numeric and non-finite entries are dropped.
- **Rank 0 only.** Only rank 0 opens a writer or a run.
- **No added synchronisation.** In the sync-free loop the sinks ignore the end-of-step event (the numbers are still on
  the device) and log from `on_metrics`, when the values have reached the host. A device tensor reaching a sink raises
  `TypeError`, as it does for MLflow.
- **Run parameters.** The loop settings and every loaded `primus_diffusion_*` option are logged once at the start
  (W&B config; a `run/params` text entry in TensorBoard; MLflow parameters).
- **Failures do not stop training.** A tracking backend that fails to start is logged once and that sink stays off.
  TensorBoard and W&B also turn off after a failed write: the failure is logged once, they write nothing more, and a
  W&B run is still finished at the end. MLflow keeps its warn-and-continue behaviour: a failed write logs a traceback
  and logging continues on the next step.
- **Missing package.** `sinks: [tensorboard]` without an importable `torch.utils.tensorboard`, or `sinks: [wandb]`
  without the `wandb` package, is refused at setup, before the model is built. (The legacy `mlflow: true` without the
  `mlflow` package keeps its warn-and-continue behaviour.) A bad `canonical_names` value is refused at setup on every
  rank, together with the other options.
- **Validation.** `sinks` must be a list of known names without duplicates; `sinks: [mlflow]` together with
  `mlflow: false` is refused; `wandb_mode` must be one of the listed values.
- **Restarts and W&B.** There is no W&B run-id / resume option: each restart opens a new W&B run. Steps stay
  monotone across a resume, so the charts are still correct. After a loss-guard rollback the loop replays step numbers
  that were already logged, and W&B drops a step lower than its current one; the W&B sink therefore logs the replayed
  values at the next free W&B step. From the first replayed step on, W&B steps run ahead of the training step, so
  every entry from then on carries a `train_step` metric holding the training step. TensorBoard and MLflow keep the
  training step.
- **W&B online start.** Rank 0 calls `wandb.init`; if it stalls, the other ranks wait at their next collective until
  wandb's own timeout. Use `wandb_mode: offline` on nodes without network access.
- **Shared names.** With `canonical_names: true` the sinks also log the `perf/*` names of `primus.tools.metrics`
  (`perf/iteration_time_ms`, `perf/samples_per_sec_per_gpu`, `perf/tps_tokens_per_sec_per_gpu`,
  `perf/throughput_tflops_per_gpu`, `perf/max_memory_allocated_gb`) next to the existing keys; none is renamed or
  dropped. The shared names are per GPU, so global samples/s and tokens/s are divided by the world size. The TFLOP/s
  figure counts model FLOPs (for DPO an estimate with a fixed factor), and the run parameters carry
  `tflops_convention=model_flops` beside it whenever `canonical_names` is on. In the sync-free loop the step-time
  values at step N, and every shared name built from them (`perf/iteration_time_ms`, `perf/samples_per_sec_per_gpu`,
  `perf/tps_tokens_per_sec_per_gpu` and the FLOP-rate name), belong to an earlier step: `step_time_step` names it, and the
  shared names do not carry it. Only `perf/max_memory_allocated_gb` is read at the current step.
- **MLflow.** `sinks: [mlflow]` is the same as the legacy `mlflow: true`; the `mlflow_*` options are unchanged.

## Option names

The diffusers option names differ from the Megatron path: `wandb_run_name` / `wandb_dir` / `sinks_log_interval` here,
`wandb_exp_name` / `wandb_save_dir` / `tensorboard_log_interval` there. The diffusers section has its own
`primus_diffusion_metrics` namespace, one interval covers both sinks, and `run_name` / `dir` match the wandb API
arguments.
