# Megatron backend configuration reference

This page lists the flat configuration keys exposed by Primus when `framework: megatron`. Unless a section says otherwise, values are the defaults from `primus/configs/modules/megatron/trainer_base.yaml` and related model presets. The effective pretraining preset is `pre_trainer.yaml`, which extends `trainer_base.yaml` and overrides several high-impact training defaults.

**Where parameters live.** Set overrides under `modules.pre_trainer.overrides:` in your experiment YAML. Model architecture keys usually come from `models.<role>.overrides:` (or your chosen model preset), but the same names map to Megatron’s argparse namespace either way.

**Presets.**

- Module presets: `primus/configs/modules/megatron/` (the main pretraining bundle is `pre_trainer.yaml`, which extends `trainer_base.yaml` and Primus Megatron add-ons).
- Model presets: `primus/configs/models/megatron/` (for example `language_model.yaml`).

**Mapping to Megatron-LM.** Keys are passed through **1:1** to Megatron’s training arguments (same names as `argparse` / `Namespace`). Primus builds that namespace with `MegatronArgBuilder`.

**Upstream reference.** Full flag semantics and newer options are defined in Megatron-LM: [`megatron/training/arguments.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/arguments.py).

### Example (experiment YAML)

```yaml
framework: megatron

modules:
  pre_trainer:
    overrides:
      global_batch_size: 256
      train_iters: 50000
      tensor_model_parallel_size: 2

models:
  pre_train:
    overrides:
      hidden_size: 2048
      num_layers: 32
```

---

## 1. Base module parameters

*Source: `primus/configs/modules/module_base.yaml` (merged into Megatron presets; `trainer_base.yaml` sets `trainable: true`).*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `trainable` | `true` | When `true`, this module participates in training workflows. (`module_base.yaml` alone defaults to `false`; Megatron `trainer_base.yaml` overrides to `true`.) |
| `sink_level` | `null` | Log level for the structured sink (Primus module plumbing); `null` uses framework default. |
| `file_sink_level` | `DEBUG` | Minimum level for file-backed logging. |
| `stderr_sink_level` | `INFO` | Minimum level for stderr logging. |

---

## 2. Training and batching

*Source: `primus/configs/modules/megatron/trainer_base.yaml`; effective `pre_trainer.yaml` overrides are noted where they differ.*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `yaml_cfg` | `null` | Reserved; not supported as a Megatron override in this preset. |
| `spec` | `null` | Optional trainer spec hook (unused in defaults). |
| `micro_batch_size` | `2` | Samples per microbatch per data-parallel rank (per forward/backward step before gradient accumulation). |
| `batch_size` | `null` | Deprecated; use `micro_batch_size` / `global_batch_size`. |
| `global_batch_size` | `128` (`16` in `pre_trainer.yaml`) | Total batch size across the data-parallel world (before or after splitting, per Megatron semantics). |
| `rampup_batch_size` | `null` | Optional batch-size ramp schedule string / config. |
| `decrease_batch_size_if_needed` | `false` | Allow shrinking batch if memory is insufficient. |
| `check_for_nan_in_loss_and_grad` | `true` | Abort on NaNs in loss or gradients. |
| `defer_nan_check` | *(removed)* | Removed with its patch; Megatron's own NaN / Inf checks (`check_for_nan_in_loss_and_grad`) still run. Primus no longer reads this key. |
| `check_for_spiky_loss` | `false` | Detect abnormal loss spikes. |
| `check_for_large_grads` | `false` | Detect abnormally large gradients. |
| `make_vocab_size_divisible_by` | `128` | Pads vocabulary size for efficient kernels / partitioning. |
| `exit_signal_handler` | `false` | Install handlers for graceful shutdown signals. |
| `exit_duration_in_mins` | `null` | Stop training after this many minutes. |
| `exit_interval` | `null` | Exit after this many iterations (if set). |
| `onnx_safe` | `null` | ONNX export compatibility tweaks. |
| `bert_binary_head` | `true` | Use BERT binary classification head when applicable. |
| `use_flash_attn` | `false` (`true` in `pre_trainer.yaml`) | Prefer FlashAttention kernels when available. |
| `seed` | `1234` | RNG seed for reproducibility. |
| `data_parallel_random_init` | `false` | Random init that varies across data-parallel ranks. |
| `init_method_xavier_uniform` | `false` | Use Xavier uniform for some weights. |
| `test_mode` | `false` | Lightweight test path (fewer steps / checks). |
| `train_iters` | `null` (`1000` in `pre_trainer.yaml`) | Total training iterations (mutually exclusive with sample-based stopping in typical setups). |
| `train_samples` | `null` | Total training samples (when using sample-based training). |
| `eval_iters` | `32` (`0` in `pre_trainer.yaml`) | Validation iterations per eval. Overridden by `eval_budget_samples` when that is set, including `eval_iters: 0`. |
| `eval_interval` | `2000` (`1000` in `pre_trainer.yaml`) | Run validation every this many iterations. |
| `eval_budget_samples` | `null` | *Primus:* size each evaluation in samples. Must be a positive multiple of `eval_global_batch_size`; any other value is refused at startup with the nearest reachable counts. `eval_iters` is then `eval_budget_samples / eval_global_batch_size`, so the budget stays the same when the batch size changes. It overrides `eval_iters`, including `eval_iters: 0`. `null` keeps `eval_iters`. |
| `val_num_workers` | `0` | *Primus:* DataLoader workers for the Energon validation loader only. Energon splits each rank's batch quota (`eval_iters` x microbatches per iteration) across its workers, and when that does not divide evenly the workers with the shorter quota leave samples unread. `0` reads every sample of the evaluation budget; a larger value that would give some worker a partial microbatch quota is refused at startup for Energon validation, and the error lists the counts that work. |
| `eval_timestep_source` | `equidistant` | *Primus (Flux):* where validation timesteps come from. `dataset`: every validation batch must carry a per-sample `timestep` field (the MLPerf validation split pairs each image with one fixed timestep), and a batch without it raises. `equidistant`: inject `t = index % 8` into a batch that has no `timestep` field; it covers all eight timesteps only when the validation batch width is a multiple of 8. A `timestep` field in the batch is used under either value, and any other value is refused at startup. Under `mlperf_mode` with evaluation on, any value other than `dataset` is refused at startup. |
| `eval_global_batch_size` | `null` (= `global_batch_size`) | Samples per validation iteration. Lets evaluation read a split the training global batch does not divide. Must be divisible by `eval_micro_batch_size` x data-parallel size (Megatron checks this at startup). |
| `eval_micro_batch_size` | `null` (= `micro_batch_size`) | Microbatch size during validation; a forward-only pass can often afford a larger one. The loss is token-weighted, so over the same samples it changes only by reduction order. With `dataloader_type: cyclic` Megatron shuffles a set truncated to a multiple of the microbatch size, so a different value can select different validation samples; `single` reads them in order. A value different from `micro_batch_size` is rejected at startup with `turbo_sync_free_moe_stage >= 2`, `turbo_deepep_worst_case_recv`, `tp_comm_overlap` or `cuda_graph_impl: local` / `transformer_engine`: their buffers are sized from `micro_batch_size` at init. |
| `full_validation` | `false` | Run a full pass over validation data. |
| `multiple_validation_sets` | `false` | Multiple validation datasets / passes. |
| `skip_train` | `false` | Only run eval / test, no training updates. |
| `train_sync_interval` | `null` | Periodic distributed sync barrier for debugging. |
| `adlr_autoresume` | `false` | ADLR autoresume integration. |
| `adlr_autoresume_interval` | `1000` | Autoresume checkpoint interval. |
| `manual_gc` | `false` | Force Python GC on a schedule. |
| `manual_gc_interval` | `1` | GC every N steps when `manual_gc` is enabled. |
| `manual_gc_eval` | `false` | Run manual GC during evaluation. |
| `mask_type` | `random` | Masking strategy for MLM / similar objectives. |
| `mask_factor` | `1.0` | Masking strength multiplier. |
| `iter_per_epoch` | `1250` | Iterations interpreted as one “epoch” for logging. |

---

## 3. Mixed precision

*Source: `trainer_base.yaml`.*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fp16` | `false` | Enable FP16 mixed precision training. |
| `bf16` | `true` | Enable BF16 mixed precision training. |
| `grad_reduce_in_bf16` | `false` | All-reduce gradients in BF16 (saves bandwidth). |
| `calculate_per_token_loss` | `false` | Normalize loss per token instead of per sample. |
| `loss_scale` | `null` | Static loss scale for FP16; `null` uses dynamic scaling. |
| `initial_loss_scale` | `4294967296` | Initial dynamic loss scale. |
| `min_loss_scale` | `1.0` | Floor for dynamic loss scale. |
| `loss_scale_window` | `1000` | Window for dynamic loss scaling updates. |
| `hysteresis` | `2` | Hysteresis steps for loss-scale decreases. |
| `accumulate_allreduce_grads_in_fp32` | `false` | Accumulate and reduce gradients in FP32. |
| `fp16_lm_cross_entropy` | `false` | Compute LM cross-entropy in FP16. |
| `fp8` | `null` | FP8 recipe selection (`e4m3`, `hybrid`, etc.); `null` disables. |
| `fp8_margin` | `0` | FP8 scaling margin. |
| `fp8_recipe` | `delayed` | FP8 recipe variant (e.g. delayed scaling). |
| `fp8_interval` | `1` | Deprecated FP8 interval (kept for compatibility). |
| `fp8_amax_history_len` | `1024` | History length for FP8 amax statistics. |
| `fp8_amax_compute_algo` | `"max"` | How to combine amax history (`max`, etc.). |
| `fp8_wgrad` | `true` | Run weight gradients in FP8 where supported. |
| `fp8_param_gather` | `false` | FP8 parameter gather for distributed optimizer paths. |
| `te_rng_tracker` | `false` | Transformer Engine RNG tracker for FP8. |
| `inference_rng_tracker` | `false` | Separate RNG tracker for inference FP8. |
| `fp4` | `null` | FP4 mode; `null` disables. |
| `fp4_recipe` | `nvfp4` | FP4 recipe name. |
| `fp4_param_gather` | `false` | Store parameters in FP4. |
| `first_last_layers_bf16` | `false` | Keep first/last layers in BF16 for stability. |
| `num_layers_at_start_in_bf16` | `1` | Count of early layers forced to BF16 when enabled. |
| `num_layers_at_end_in_bf16` | `1` | Count of final layers forced to BF16 when enabled. |
| `no_fp8_weight_transpose_cache` | `false` | *Primus:* disable FP8 weight transpose cache (see `primus_megatron_module.yaml`). |

---

## 4. Optimizer and learning rate

*Source: `trainer_base.yaml`.*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `optimizer` | `adam` | Optimizer family (`adam`, `sgd`, etc.). |
| `lr` | `2.5e-4` (`2.0e-05` in `pre_trainer.yaml`) | Peak learning rate. |
| `lr_decay_style` | `cosine` | LR decay schedule (`cosine`, `linear`, `constant`, WSD, etc.). |
| `lr_decay_iters` | `null` | Decay duration in iterations. |
| `lr_decay_samples` | `null` | Decay duration in samples. |
| `lr_warmup_fraction` | `null` | Warmup as a fraction of total train steps. |
| `lr_warmup_iters` | `0` (`40` in `pre_trainer.yaml`) | Linear warmup steps. |
| `lr_warmup_samples` | `0` | Warmup in samples. |
| `lr_warmup_init` | `0.0` | LR at the start of warmup. |
| `reference_lr_warmup` | `false` | *Primus:* use the MLPerf Flux reference's warmup, `lr = peak * (step + 1) / lr_warmup_iters` for the 0-indexed step below `lr_warmup_iters` (the reference's torchtitan `LambdaLR`), instead of Megatron's `num_steps / lr_warmup_steps`, which runs the first step at LR 0 and lags the reference by one step. Refused at startup together with `nemo_aligned_lr_warmup`, which is a different formula, `(step + 1) / (warmup + 1)`, with `rampup_batch_size` (the factor assumes a fixed batch size), with `lr_warmup_init` other than `0.0`, and when no warmup is configured (`lr_warmup_iters` 0, `lr_warmup_samples` 0 and `lr_warmup_fraction` null or 0), because the patch only replaces the warmup branch of the scheduler's `get_lr`, which such a run never enters. |
| `min_lr` | `2.5e-5` (`0.0` in `pre_trainer.yaml`) | Minimum LR after decay. |
| `lr_wsd_decay_style` | `exponential` | Weight-decay schedule style for WSD when used. |
| `lr_wsd_decay_samples` | `null` | WSD decay window in samples. |
| `lr_wsd_decay_iters` | `null` | WSD decay window in iterations. |
| `head_lr_mult` | `1.0` | LR multiplier for attention/head modules when supported. |
| `weight_decay` | `0.01` (`0.0` in `pre_trainer.yaml`) | AdamW / L2-style weight decay. |
| `reference_weight_decay` | `false` | *Primus:* apply weight decay to every parameter, as the MLPerf Flux reference's single AdamW group does. Megatron's standard optimizer overrides set `wd_mult = 0` for biases and 1-D parameters (for Flux: the linear, AdaLN-modulation and embedder biases and the QK-norm weights); this drops that skip and keeps every other override, such as `decoupled_lr`. `false` keeps Megatron's skip. No effect with the FSDP2 custom optimizers (`use_fsdp2_fp32_param_optimizer`, `use_fsdp2_bf16_master_weight_optimizer`): they do not read these overrides and, without a no-decay condition, already decay every parameter. |
| `start_weight_decay` | `null` | Starting weight decay for schedules. |
| `end_weight_decay` | `null` | Ending weight decay for schedules. |
| `weight_decay_incr_style` | `constant` | How weight decay changes between start/end. |
| `clip_grad` | `1.0` | Global gradient norm clip. |
| `adam_beta1` | `0.9` | Adam first moment decay. |
| `adam_beta2` | `0.95` (`0.999` in `pre_trainer.yaml`) | Adam second moment decay. |
| `adam_eps` | `1.0e-08` | Adam epsilon. |
| `sgd_momentum` | `0.9` | SGD momentum when `optimizer` is SGD. |
| `override_opt_param_scheduler` | `false` (`true` in `pre_trainer.yaml`) | Override optimizer parameter groups’ schedulers. |
| `use_checkpoint_opt_param_scheduler` | `false` | Load optimizer scheduler state strictly from checkpoint. |
| `warmup` | `null` | Alternate warmup specification (legacy / schedule hooks). |
| `decoupled_lr` | `null` | Decoupled LR for certain param groups. |
| `decoupled_min_lr` | `null` | Minimum for decoupled LR. |
| `muon_extra_scale_factor` | `1.0` | Muon optimizer scaling. |
| `muon_scale_mode` | `"spectral"` | Muon scaling mode. |
| `muon_fp32_matmul_prec` | `"medium"` | Muon matmul precision hint. |
| `muon_num_ns_steps` | `5` | Muon Newton–Schulz iterations. |
| `muon_tp_mode` | `"blockwise"` | Muon tensor-parallel mode. |
| `muon_nesterov` | `false` | Muon Nesterov momentum. |
| `muon_split_qkv` | `true` | Split QKV for Muon. |
| `muon_momentum` | `0.95` | Muon momentum. |
| `muon_weight_decay` | `0.01` | Muon-specific decay. |
| `muon_weight_decay_method` | `"decoupled"` | How Muon applies decay. |
| `optimizer_cpu_offload` | `false` | Offload optimizer state to CPU. |
| `optimizer_offload_fraction` | `1.0` | Fraction of optimizer state offloaded. |
| `use_torch_optimizer_for_cpu_offload` | `false` | Use PyTorch optimizer for offload path. |
| `overlap_cpu_optimizer_d2h_h2d` | `false` | Overlap CPU optimizer device transfers. |
| `pin_cpu_grads` | `true` | Pin memory for CPU gradients. |
| `pin_cpu_params` | `true` | Pin memory for CPU params in offload. |
| `use_precision_aware_optimizer` | `false` | Use precision-aware optimizer (main grads/params in lower precision). |
| `main_grads_dtype` | `fp32` | Dtype for main gradients (`fp32`, `bf16`). |
| `main_params_dtype` | `fp32` | Dtype for master params. |
| `exp_avg_dtype` | `fp32` | Optimizer first moment dtype (`fp32`, `fp16`, `fp8`). |
| `exp_avg_sq_dtype` | `fp32` | Optimizer second moment dtype. |
| `use_triton_fused_adam` | `true` | Build Adam from `TritonFusedAdam` (Triton kernel with a device-sized grid) instead of TE `FusedAdam`. Matters for TE builds on the generic `multi_tensor_apply` launcher (capped at 320 workgroups per launch); ROCm TE builds with the custom Adam kernel are already uncapped. Precision-aware, capturable and FP8-param paths fall back to TE. Set `false` to keep TE `FusedAdam`. |

---

## 5. Parallelism and distribution

*Sources: `trainer_base.yaml` (distributed runtime) and `primus/configs/models/megatron/language_model.yaml` (model-parallel sizes and TP communication).*

### 5.1 Data / distributed runtime (trainer)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `overlap_p2p_comm` | `true` | Overlap pipeline P2P with compute. |
| `distributed_backend` | `nccl` | Process-group backend (`nccl`, `gloo`, …). |
| `distributed_timeout_minutes` | `10` (`60` in `pre_trainer.yaml`) | Collective timeout. |
| `defer_embedding_wgrad_compute` | `false` | Defer embedding weight gradients. |
| `wgrad_deferral_limit` | `0` | Max deferred embedding wgrad steps. |
| `align_grad_reduce` | `true` | Align gradient reductions for efficiency. |
| `ddp_num_buckets` | `null` | Number of DDP buckets. |
| `ddp_bucket_size` | `null` | DDP bucket size in elements. |
| `ddp_pad_buckets_for_high_nccl_busbw` | `false` | Pad buckets for NCCL bus bandwidth. |
| `ddp_average_in_collective` | `false` | Average inside collective vs outside. |
| `overlap_grad_reduce` | `false` | Overlap gradient all-reduce with backward. |
| `overlap_param_gather` | `false` | Overlap param all-gather (distributed optimizer). |
| `overlap_param_gather_with_optimizer_step` | `false` | Overlap param gather with optimizer step. |
| `ddp_head_bucket_size` | `0` | *Primus:* 0 = off. > 0 cuts the first-forward parameters into DDP buckets of this many elements, then ×`ddp_head_bucket_ramp` each, up to the bucket size; the remainder bucket lands at the tail. Any value > 0 changes the layout (the remainder moves to the tail even without a ramp), and a first parameter larger than this size absorbs the ramp cuts. With the per-bucket distributed-optimizer checkpoint format (default), resume only with the same values, or save with `dist_ckpt_optim_fully_reshardable: true`. |
| `ddp_head_bucket_ramp` | `1.4` | *Primus:* growth factor of the head-bucket ramp (> 1; values near 1 give many small buckets). Used with `ddp_head_bucket_size`; the gather option below works without it. |
| `ddp_param_gather_after_optimizer` | `0` | *Primus:* 0 = off. With `overlap_param_gather`, dispatch the param all-gathers of the first N bucket groups of each model chunk (dense and expert-parallel groups counted separately), in forward order, at the end of the optimizer step; -1 = all. Refused without `overlap_param_gather` and with `overlap_param_gather_with_optimizer_step`, `warmup_train_steps` > 0, `qk_clip` or `reuse_grad_buf_for_mxfp8_param_ag`. |
| `optimizer_head_first` | `0` | *Primus:* with `ddp_param_gather_after_optimizer`, step the params of the first N bucket groups of each model chunk (dense and expert-parallel groups counted separately, as for `ddp_param_gather_after_optimizer`) first and dispatch their gathers before stepping the rest, so they run under the rest of the step. Helps when the first forward's parameter all-gathers are exposed right after the optimizer step; where they are already hidden it can cost a little (the optimizer kernels run in two passes). Needs `ddp_param_gather_after_optimizer` -1 or >= N and the precision-aware optimizer writing the model params (no FP8 / NVFP4 main-param handling), with Transformer Engine FusedAdam as the only supported inner optimizer, and without `optimizer_cpu_offload` or a capturable (CUDA-graph) optimizer step. Must be 0 or positive. |
| `ddp_skip_single_rank_grad_reduce` | `false` | *Primus:* skip the distributed optimizer's gradient reduce-scatter and parameter all-gather for the buckets whose data-parallel group is a single rank (e.g. the experts at EP = DP), which RCCL runs as kernels that read and rewrite the whole bucket for an identity result. What `start_grad_sync` does before the collective (gradient scaling, held-gradient flushes) still runs. Groups of two or more ranks, other reduce ops and the all-reduce path are unchanged (patch `megatron.ddp.skip_single_rank_grad_reduce`). |
| `align_param_gather` | `true` | Align param gather for distributed optimizer. |
| `use_ring_exchange_p2p` | `false` | Ring-exchange P2P for PP. |
| `local_rank` | `null` | Local rank override (normally from launcher). |
| `lazy_mpu_init` | `null` | Defer Megatron parallel state init. |
| `account_for_embedding_in_pipeline_split` | `false` | Account for embedding in PP partition. |
| `account_for_loss_in_pipeline_split` | `false` | Account for loss partition in PP. |
| `empty_unused_memory_level` | `0` | Aggressiveness of `torch.cuda.empty_cache`. |
| `standalone_embedding_stage` | `false` | Dedicated PP stage for embeddings. |
| `use_distributed_optimizer` | `false` (`true` in `pre_trainer.yaml`) | Shard optimizer state across data parallel. |
| `use_sharp` | `false` | Use SHARP for collectives when available. |
| `sharp_enabled_group` | `null` | Which group SHARP applies to (`dp`, `dp_replica`). |
| `use_custom_fsdp` | `false` | Custom FSDP integration path. |
| `use_megatron_fsdp` | `false` | Megatron FSDP path. |
| `init_model_with_meta_device` | `false` | Build model on `meta` device first. |
| `data_parallel_sharding_strategy` | `no_shard` | FSDP / ZeRO style sharding (`no_shard`, `optim`, …). |
| `gradient_reduce_div_fusion` | `true` | Fuse division into reduce-scatter. |
| `suggested_communication_unit_size` | `400000000` | Suggested communication chunk size. |
| `keep_fp8_transpose_cache_when_using_custom_fsdp` | `false` | Keep FP8 transpose cache with custom FSDP. |
| `num_distributed_optimizer_instances` | `1` | Sharded optimizer instances per rank group. |
| `use_torch_fsdp2` | `false` | Use PyTorch FSDP2 integration. |
| `nccl_communicator_config_path` | `null` | JSON config for NCCL communicators. |
| `use_tp_pp_dp_mapping` | `false` | Custom TP/PP/DP process mapping. |
| `replication` | `false` | Data replication mode for certain schedules. |
| `replication_jump` | `null` | Stride between replicated ranks. |
| `replication_factor` | `null` | Replication factor. |
| `deterministic_mode` | `false` | Prefer deterministic algorithms (slower). |
| `check_weight_hash_across_dp_replicas_interval` | `null` | Periodically hash weights across DP replicas for debugging. |
| `overlap_moe_expert_parallel_comm` | `false` | Overlap MoE expert-parallel communication. |
| `decoder_pipeline_manual_split_list` | `null` | *Primus:* manual PP split points for decoder (list of ints). |
| `patch_moe_overlap` | `false` | *Primus:* patch MoE compute/comm overlap. |

### 5.2 Model parallelism (model preset)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_parallel_size` | `null` | Legacy combined MP size override. |
| `tensor_model_parallel_size` | `1` | Tensor parallelism degree (intra-layer split). |
| `encoder_tensor_model_parallel_size` | `0` | Encoder TP size when encoder/decoder differ. |
| `pipeline_model_parallel_size` | `1` | Pipeline parallelism stages. |
| `pipeline_model_parallel_layout` | `null` | Optional explicit PP layout string. |
| `pipeline_model_parallel_comm_backend` | `null` | `nccl` or `ucc` for PP collectives. |
| `encoder_pipeline_model_parallel_size` | `0` | Encoder PP stages (encoder–decoder models). |
| `pipeline_model_parallel_split_rank` | `null` | Rank where encoder/decoder split. |
| `decoder_first_pipeline_num_layers` | `null` | Layers on first decoder PP stage. |
| `decoder_last_pipeline_num_layers` | `null` | Layers on last decoder PP stage. |
| `virtual_pipeline_model_parallel_size` | `null` | Virtual PP (interleaved) depth. |
| `num_layers_per_virtual_pipeline_stage` | `null` | Layers per virtual stage. |
| `num_virtual_stages_per_pipeline_rank` | `null` | Virtual stages per physical PP rank. |
| `microbatch_group_size_per_vp_stage` | `null` | Microbatch grouping for interleaved PP. |
| `sequence_parallel` | `true` | Sequence parallelism when TP > 1. |
| `context_parallel_size` | `1` | Context (sequence) parallelism degree. |
| `cp_comm_type` | `p2p` | Context-parallel comm pattern (`p2p`, `a2a`, `allgather`, `a2a+p2p`). |
| `hierarchical_context_parallel_sizes` | `null` | Hierarchical CP group sizes. |
| `expert_model_parallel_size` | `1` | Expert parallelism for MoE. |
| `expert_tensor_parallel_size` | `null` | Expert tensor-parallel degree. |
| `high_priority_stream_groups` | `[]` | Named groups that get high-priority CUDA streams. |

### 5.3 Tensor-parallel communication overlap (model)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `async_tensor_model_parallel_allreduce` | `true` | Async TP all-reduces for column-parallel layers. |
| `tp_comm_overlap` | `false` | Enable TP communication overlap planner. |
| `tp_comm_overlap_cfg` | `null` | Extra JSON / path for overlap configuration. |
| `tp_comm_overlap_ag` | `true` | Overlap all-gather in TP backward. |
| `tp_comm_overlap_rs` | `true` | Overlap reduce-scatter in TP backward. |
| `tp_comm_overlap_rs_dgrad` | `false` | Overlap RS for data-grad path. |
| `tp_comm_split_ag` | `true` | Split all-gather for overlap. |
| `tp_comm_split_rs` | `true` | Split reduce-scatter for overlap. |
| `tp_comm_bulk_wgrad` | `true` | Bulk weight-gradient path for TP comm. |
| `tp_comm_bulk_dgrad` | `true` | Bulk data-gradient path for TP comm. |
| `barrier_with_L1_time` | `true` | Barrier using L1 timing hooks for TP comm profiling. |
| `tp_comm_bootstrap_backend` | `nccl` | Backend used to bootstrap TP communicators. |

---

## 6. Checkpointing

*Source: `trainer_base.yaml`.*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `save` | `null` | Path prefix / pattern for checkpoints to write. |
| `save_interval` | `20000` (`1000` in `pre_trainer.yaml`) | Save every N iterations. |
| `save_retain_interval` | `null` | Retain checkpoints at this interval. |
| `no_save_optim` | `null` | Skip optimizer state in checkpoints when truthy. |
| `no_save_rng` | `null` | Skip RNG state in checkpoints when truthy. |
| `load` | `null` | Checkpoint path to load. |
| `load_main_params_from_ckpt` | `false` | Load only main parameters. |
| `no_load_optim` | `null` | Skip loading optimizer state. |
| `no_load_rng` | `null` | Skip loading RNG state. |
| `finetune` | `false` (`true` in `pre_trainer.yaml`) | Finetune mode (do not require full optimizer match). |
| `use_checkpoint_args` | `false` | When `true`, restore training args from checkpoint metadata. |
| `use_mp_args_from_checkpoint_args` | `false` | Restore model-parallel args from checkpoint. |
| `use_tokenizer_model_from_checkpoint_args` | `true` | Restore tokenizer path from checkpoint args. |
| `exit_on_missing_checkpoint` | `true` | Fail if `load` is set but checkpoint is missing. |
| `non_persistent_save_interval` | `null` | Ephemeral checkpoint interval. |
| `non_persistent_ckpt_type` | `null` | `global`, `local`, `in_memory`, or `null`. |
| `non_persistent_global_ckpt_dir` | `null` | Directory for non-persistent global checkpoints. |
| `non_persistent_local_ckpt_dir` | `null` | Directory for non-persistent local checkpoints. |
| `non_persistent_local_ckpt_algo` | `"fully_parallel"` | `fully_parallel` or `atomic`. |
| `pretrained_checkpoint` | `null` | Load weights from a pretrained checkpoint path. |
| `ckpt_step` | `null` | Specific step to load within a distributed checkpoint. |
| `use_dist_ckpt_deprecated` | `false` | Use deprecated distributed checkpoint format. |
| `use_persistent_ckpt_worker` | `false` | Background worker for checkpoint IO. |
| `auto_detect_ckpt_format` | `false` | Infer checkpoint format automatically. |
| `dist_ckpt_format_deprecated` | `null` | Legacy format hint. |
| `ckpt_format` | `torch_dist` | `torch`, `torch_dist`, or `zarr`. |
| `ckpt_convert_format` | `null` | Target format for one-shot conversion. |
| `ckpt_convert_save` | `null` | Output path for conversion. |
| `ckpt_convert_update_legacy_dist_opt_format` | `false` | Update legacy distributed-optimizer layout when converting. |
| `ckpt_fully_parallel_save_deprecated` | `false` | Deprecated fully-parallel save toggle. |
| `ckpt_fully_parallel_save` | `true` | Save shards in parallel across ranks. |
| `async_save` | `null` | Async checkpoint save (`null` = framework default). |
| `ckpt_fully_parallel_load` | `false` | Load shards in parallel. |
| `ckpt_assume_constant_structure` | `false` | Assume identical layer structure across ranks. |
| `dist_ckpt_strictness` | `assume_ok_unexpected` | How to handle unexpected keys in distributed ckpt. |
| `dataloader_save` | `null` | Directory where Megatron writes each data-parallel rank's dataloader state (`train_dataloader_dprankNNN.pt`) at every checkpoint, for dataloaders that can save their state (Energon). With `require_dataloader_restore` the Energon state is saved in an envelope that records the data-parallel rank and size; without it the plain Energon state is saved. Layout: `<dataloader_save>/iter_N/mp_rank_00[_000]/train_dataloader_dprankNNN.pt` (the `_000` pipeline suffix appears when PP > 1). |
| `require_dataloader_restore` | `false` | *Primus:* a resumed Energon run (a non-finetune load at iteration > 0) restores each rank's dataloader state from `dataloader_save` and fails if it is missing, malformed or saved under another data-parallel layout. Needs `dataloader_save`. Every segment of a job needs the key: it enables the state envelope, and a plain state saved without it is refused on restore. A finetune load restarts at iteration 0, so nothing is restored. Exact RNG continuity of a resumed diffusion run also needs `per_step_rng_reseed: true`. Turns off the delayed-scaling HtoD batch prefetch, which reads one batch ahead. Without it a resumed Energon run replays its sample order from the start (with a warning). |
| `dist_ckpt_save_pre_mcore_014` | `null` | Compatibility flag for older Megatron-Core checkpoints. |
| `dist_ckpt_optim_fully_reshardable` | `null` | Optimizer state fully reshardable layout. |
| `auto_continue_train` | `false` | *Primus:* resume from latest checkpoint in the save directory when enabled. |
| `disable_last_saving` | `false` | *Primus:* skip writing the final checkpoint at shutdown. |

---

## 7. Data

*Source: `trainer_base.yaml`.*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data_path` | `null` | Single blended dataset path / list. |
| `data_sharding` | `true` | Shard data across ranks. |
| `split` | `"99,1,0"` (`null` in `pre_trainer.yaml`) | Train/valid/test split ratios as comma string. |
| `train_data_path` | `null` | Training data blend. |
| `valid_data_path` | `null` | Validation data blend. |
| `test_data_path` | `null` | Test data blend. |
| `data_args_path` | `null` | External JSON/YAML of dataset arguments. |
| `per_split_data_args_path` | `null` | Per-split dataset args file. |
| `data_cache_path` | `null` | On-disk cache for indexed datasets. |
| `mock_data` | `false` | Use synthetic data (no real files). |
| `merge_file` | `null` | Merge file for blended datasets. |
| `seq_length` | `4096` (`1024` in `pre_trainer.yaml`) | Training sequence length. |
| `encoder_seq_length` | `null` | Encoder sequence length (encoder–decoder). |
| `decoder_seq_length` | `null` | Decoder sequence length. |
| `retriever_seq_length` | `256` | Sequence length for retriever models. |
| `sample_rate` | `1.0` | Sampling rate for dataset blending. |
| `mask_prob` | `0.15` | MLM mask probability. |
| `short_seq_prob` | `0.1` | Probability of shorter sequences in BERT-style data. |
| `num_workers` | `8` | DataLoader worker processes per rank. |
| `reset_position_ids` | `false` | Reset position IDs at document boundaries. |
| `reset_attention_mask` | `false` | Reset attention mask at boundaries. |
| `eod_mask_loss` | `false` | Mask loss at end-of-document tokens. |
| `dataloader_type` | `null` (`cyclic` in `pre_trainer.yaml`) | Dataloader implementation (`single`, `cyclic`, `external`, …). |
| `mmap_bin_files` | `true` | Memory-map `.bin` index files when supported. |
| `create_attention_mask_in_dataloader` | `true` | Build attention masks in the dataloader. |
| `num_dataset_builder_threads` | `1` | Threads to build dataset indices. |

---

## 8. Recomputation (activation checkpointing)

*Sources: `trainer_base.yaml` and `primus_megatron_module.yaml`.*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `recompute_activations` | `false` | Enable activation recomputation globally. |
| `recompute_granularity` | `null` | `full` or `selective` checkpointing. |
| `recompute_method` | `null` | `uniform` or `block` selective recomputation. |
| `recompute_num_layers` | `null` | Layers to recompute per block / schedule. |
| `recompute_layer_ids` | `null` | *Primus:* explicit **global** layer indices to recompute. Decoder layers are `0 … num_layers-1`; the MTP depths continue the numbering, so depth *d* is `num_layers + d`. Requires `recompute_granularity: full` and `recompute_method: null`. |
| `distribute_saved_activations` | `false` | Distribute saved activations across TP/PP for memory balance. |
| `checkpoint_activations` | `false` | Deprecated alias for activation checkpointing. |
| `moe_layer_recompute` | `false` | Recompute MoE layer activations (model preset). |

---

## 9. Logging and profiling

*Sources: `trainer_base.yaml` and `primus_megatron_module.yaml`.*

### 9.1 Logging

| Parameter | Default | Description |
|-----------|---------|-------------|
| `log_avg_skip_iterations` | `2` | Skip first N iterations for throughput averaging. |
| `log_avg_reset_interval` | `10` | Reset moving averages periodically. |
| `log_params_norm` | `false` | Log L2 norms of parameters. |
| `log_num_zeros_in_grad` | `false` | Log fraction of zero gradients. |
| `log_throughput` | `false` (`true` in `pre_trainer.yaml`) | Log tokens/sec and timing. |
| `log_progress` | `false` | Verbose progress logging. |
| `timing_log_level` | `0` | Verbosity for timing logs. |
| `timing_log_option` | `minmax` | Aggregate style for timing (`minmax`, `all`, …). |
| `tensorboard_log_interval` | `1` | Steps between TensorBoard scalars. |
| `tensorboard_queue_size` | `1000` | TensorBoard event queue size. |
| `log_timers_to_tensorboard` | `false` (`true` in `pre_trainer.yaml`) | Write timer stats to TensorBoard. |
| `log_batch_size_to_tensorboard` | `false` (`true` in `pre_trainer.yaml`) | Log batch size. |
| `log_learning_rate_to_tensorboard` | `true` | Log LR. |
| `log_validation_ppl_to_tensorboard` | `false` | Log validation perplexity. |
| `log_memory_to_tensorboard` | `false` | Log memory usage. |
| `log_world_size_to_tensorboard` | `false` | Log distributed world size. |
| `log_loss_scale_to_tensorboard` | `true` | Log FP16/FP8 loss scale. |
| `wandb_project` | `null` | Weights & Biases project name. |
| `wandb_exp_name` | `null` | W&B run name. |
| `wandb_save_dir` | `null` | W&B local directory. |
| `wandb_entity` | `null` | W&B entity / team. |
| `enable_one_logger` | `true` | Enable NVIDIA OneLogger integration. |
| `one_logger_project` | `megatron-lm` | OneLogger project string. |
| `one_logger_run_name` | `null` | OneLogger run name. |
| `log_interval` | `100` (`1` in `pre_trainer.yaml`) | Console log interval in iterations. |
| `tensorboard_dir` | `null` | TensorBoard output directory. |
| `logging_level` | `null` | Python logging level override. |
| `config_logger_dir` | `""` | Directory for dumped config logs. |
| `one_logger_async` | `false` | Async OneLogger flushing. |
| `app_tag_run_name` | `null` | Application tag for telemetry. |
| `app_tag_run_version` | `0.0.0` | Application tag version. |
| `disable_tensorboard` | `true` | *Primus:* disable TensorBoard integration in Primus-wrapped runs. |
| `disable_wandb` | `true` | *Primus:* disable W&B. |
| `disable_mlflow` | `true` | *Primus:* disable MLflow. |
| `mlflow_run_name` | `null` | *Primus:* MLflow run name. |
| `mlflow_experiment_name` | `null` | *Primus:* MLflow experiment name. |
| `use_rocm_mem_info` | `false` | *Primus:* collect ROCm memory info via `rocm-smi` every step when `true`. |
| `use_rocm_mem_info_iters` | `[1, 2]` | *Primus:* iterations at which to log memory if `use_rocm_mem_info` is `false`. |

### 9.2 Profiling

| Parameter | Default | Description |
|-----------|---------|-------------|
| `profile` | `false` | Enable lightweight Nsight / CUDA profiling hooks. |
| `use_pytorch_profiler` | `false` | Enable `torch.profiler` regions. |
| `profile_ranks` | `[0]` | Ranks to profile. |
| `profile_step_start` | `10` | First step to profile. |
| `profile_step_end` | `12` | Last step to profile. |
| `iterations_to_skip` | `null` | Skip listed iterations in profiling. |
| `result_rejected_tracker_filename` | `null` | Log rejected samples to this file. |
| `use_gloo_process_groups` | `true` | Create auxiliary Gloo groups for CPU-side ops. |
| `record_memory_history` | `false` | Record CUDA memory history (debug). |
| `memory_snapshot_path` | `snapshot.pickle` | Path for memory snapshot dumps. |
| `disable_profiler_activity_cpu` | `false` | *Primus:* omit CPU activities from profiler traces. |
| `torch_profiler_record_shapes` | `true` | *Primus:* record tensor shapes in PyTorch profiler. |
| `torch_profiler_with_stack` | `true` | *Primus:* capture Python stacks in profiler. |
| `torch_profiler_use_gzip` | `false` | *Primus:* gzip profiler outputs. |

---

## 10. Model architecture

*Sources: `primus/configs/models/megatron/language_model.yaml` and `primus/configs/models/megatron/primus_megatron_model.yaml`.*

### 10.1 Core architecture

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_legacy_models` | `false` | Use legacy Megatron model code paths. |
| `deprecated_use_mcore_models` | `false` | Deprecated flag for Megatron-Core models; prefer current `transformer_impl` + stack. |
| `model_type` | `gpt` | `gpt` or `mamba` family. *Primus:* also model-specific values that `get_model_provider` builds (e.g. `deepseek_v4`, `kimi_k3`, `glm5_next`, `zaya1`, `inkling`); `muse_spark` is the Muse Spark text decoder (set by `muse_spark_base.yaml`; §11.5); `mistral_large4` is the Mistral Large 4 text decoder (set by `mistral_large4_base.yaml`; §10.8). |
| `num_layers` | `24` | Transformer layers (decoder or unified stack). |
| `encoder_num_layers` | `null` | Encoder depth (encoder–decoder). |
| `decoder_num_layers` | `null` | Decoder depth. |
| `hidden_size` | `1024` | Hidden / model width. |
| `num_attention_heads` | `16` | Attention heads. |
| `attention_backend` | `auto` | Attention kernel backend selection. |
| `group_query_attention` | `false` | Enable grouped-query attention (GQA). |
| `qk_layernorm` | `false` | LayerNorm on Q/K projections. |
| `qk_l2_norm` | `false` | L2-normalize Q/K vectors. |
| `num_query_groups` | `null` | Number of query groups for GQA; `null` means MHA. |
| `add_position_embedding` | `false` | Add absolute position embeddings (non-RoPE stacks). |
| `position_embedding_type` | `learned_absolute` | Position embedding style. |
| `max_position_embeddings` | `null` | Maximum sequence positions (context length cap). |
| `original_max_position_embeddings` | `null` | Original pretrained length for interpolation / scaling. |
| `untie_embeddings_and_output_weights` | `true` | Separate input embedding and LM head weights. |
| `ffn_hidden_size` | `null` | FFN hidden size; `null` often defaults via `hidden_size` heuristics. |
| `kv_channels` | `null` | Per-head KV channels override. |
| `hidden_dropout` | `0.1` | Dropout on residual / hidden states. |
| `attention_dropout` | `0.1` | Attention dropout. |
| `fp32_residual_connection` | `false` | Accumulate residuals in FP32. |
| `apply_residual_connection_post_layernorm` | `false` | Apply residual after (vs before) norm where supported. |
| `add_bias_linear` | `false` | Biases in linear / column-parallel layers. |
| `add_qkv_bias` | `false` | Biases in QKV projections. |
| `swiglu` | `true` | SwiGLU activation in FFN. |
| `quick_geglu` | `false` | Faster GeGLU path. |
| `openai_gelu` | `false` | OpenAI GELU variant. |
| `squared_relu` | `false` | Squared ReLU activation. |
| `rotary_base` | `10000` | RoPE base frequency. |
| `rotary_percent` | `1.0` | Fraction of head dim spanned by RoPE. |
| `rotary_interleaved` | `false` | Interleaved RoPE layout. |
| `rotary_seq_len_interpolation_factor` | `null` | Positional interpolation factor for long contexts. |
| `use_rotary_position_embeddings` | `null` | Force RoPE on/off; `null` follows model type. |
| `use_rope_scaling` | `false` | Enable LLaMA-style rope scaling. |
| `rope_scaling_factor` | `8.0` | Scaling factor for extended contexts (LLaMA-3 style). |
| `transformer_impl` | `transformer_engine` | Backend library (`transformer_engine`, `local`, …). |
| `rope_type` | `null` | `rope` or `yarn` style extensions. |
| `norm_epsilon` | `1.0e-05` | LayerNorm / RMSNorm epsilon. |
| `normalization` | `"LayerNorm"` | Norm type (`LayerNorm`, `RMSNorm` with TE, …). |
| `apply_layernorm_1p` | `false` | LayerNorm with +1 offset trick. |
| `clone_scatter_output_in_embedding` | `true` | Clone embedding scatter for autograd safety. |
| `perform_initialization` | `true` | Run weight initialization. |
| `use_cpu_initialization` | `null` | Initialize on CPU then move to GPU. |
| `use_te_activation_func` | `false` | Use Transformer Engine activation kernels. |
| `gradient_accumulation_fusion` | `true` | Fuse gradient accumulation kernels. |
| `delay_wgrad_compute` | `false` | Delay weight-gradient computation for scheduling. |

### 10.2 Tokenizer and vocabulary

| Parameter | Default | Description |
|-----------|---------|-------------|
| `tokenizer_type` | `null` | Tokenizer class name (`GPT2BPETokenizer`, `HuggingFaceTokenizer`, …). |
| `tokenizer_model` | `null` | Path to tokenizer model / vocabulary file. |
| `vocab_size` | `null` | Vocabulary size (often inferred from tokenizer). |
| `vocab_file` | `null` | Vocabulary file path for BPE/WP tokenizers. |
| `vocab_extra_ids` | `0` | Extra reserved token slots. |
| `tiktoken_pattern` | `null` | Regex pattern for tiktoken. |
| `tiktoken_num_special_tokens` | `1000` | Special token count for tiktoken setup. |
| `legacy_tokenizer` | `false` | Legacy tokenizer behavior. |
| `trust_remote_code` | `false` | `trust_remote_code` for Hugging Face tokenizers. |

### 10.3 Initialization and attention numerics

| Parameter | Default | Description |
|-----------|---------|-------------|
| `init_method_std` | `0.02` | Standard deviation for weight init. |
| `apply_query_key_layer_scaling` | `false` | Scale Q/K by layer index (deprecated GPT-3 trick). |
| `attention_softmax_in_fp32` | `false` | Force softmax in FP32. |
| `single_block_reference_init` | `false` | *Primus (Flux, `flux_base.yaml`):* initialize the single blocks' split linears (QKV, `fc1` and attention projection, `fc2`) from the Xavier bound of the reference's fused `linear1` / `linear2`; Megatron's per-piece Xavier bound is 1.10x to 1.73x wider. The draw is made in fp32 and copied into the weights (a draw straight into a bf16 tensor is biased). The redraw consumes the default RNG stream, so later draws from it differ from a run without the key (`per_step_rng_reseed` keeps the training noise independent of it). Refused at startup with `tensor_model_parallel_size` above 1, or `pipeline_model_parallel_size` above 1 (Flux does not support pipeline parallelism). |

### 10.4 Kernel fusion flags

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bias_gelu_fusion` | `true` | Fuse bias + GELU. |
| `cross_entropy_loss_fusion` | `false` | Fused cross-entropy + softmax. |
| `cross_entropy_fusion_impl` | `"native"` | `native` or `te` fused CE. |
| `bias_swiglu_fusion` | `true` | Fuse bias + SwiGLU. |
| `masked_softmax_fusion` | `true` | Fused masked softmax. |
| `no_persist_layer_norm` | `false` | Non-persistent LayerNorm mode in TE. |
| `bias_dropout_fusion` | `true` | Fuse bias + dropout. |
| `apply_rope_fusion` | `true` | Fused RoPE kernels. |

### 10.5 Multi-latent attention (MLA)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `multi_latent_attention` | `false` | Enable MLA blocks instead of standard MHA. |
| `q_lora_rank` | `null` | Low-rank query projection rank. |
| `kv_lora_rank` | `32` | Low-rank KV compression rank. |
| `qk_head_dim` | `128` | Q/K head dimension for MLA. |
| `qk_pos_emb_head_dim` | `64` | Positional head dimension for MLA. |
| `v_head_dim` | `128` | Value head dimension for MLA. |
| `rotary_scaling_factor` | `1.0` | RoPE scaling inside MLA (distinct from `rope_scaling_factor` above). |
| `mscale` | `1.0` | Yarn / scaling m-factor. |
| `mscale_all_dim` | `1.0` | Yarn scaling on all dims. |

### 10.6 Mixture-of-experts (MoE)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_experts` | `null` | Experts per MoE layer; `null` means dense model. |
| `moe_layer_freq` | `1` | Every Nth layer is MoE (1 = every layer). |
| `moe_ffn_hidden_size` | `null` | Expert FFN hidden size. |
| `moe_shared_expert_overlap` | `false` | Shared expert overlaps routing. |
| `moe_shared_expert_intermediate_size` | `null` | Shared expert FFN size. |
| `moe_grouped_gemm` | `false` | Grouped GEMM for experts. |
| `moe_router_load_balancing_type` | `"aux_loss"` | Router balancing (`aux_loss`, `seq_aux_loss`, `sinkhorn`, `none`). |
| `moe_router_dtype` | `null` | Router activation dtype (`fp32`, `fp64`). |
| `moe_router_score_function` | `softmax` | `softmax` or `sigmoid` routing scores. |
| `moe_router_topk` | `2` | Experts to select per token. |
| `moe_router_pre_softmax` | `false` | Apply softmax before top-k. |
| `moe_router_num_groups` | `null` | Group-limited routing: number of expert groups. |
| `moe_router_group_topk` | `null` | Groups to pick before top-k inside groups. |
| `moe_router_topk_scaling_factor` | `null` | Scaling for routing logits. |
| `moe_router_enable_expert_bias` | `false` | Learnable per-expert bias. |
| `moe_router_bias_update_rate` | `1.0e-03` | Update rate for expert bias. |
| `moe_use_legacy_grouped_gemm` | `false` | Legacy grouped GEMM path. |
| `moe_aux_loss_coeff` | `0.0` | Auxiliary load-balancing loss weight. |
| `moe_z_loss_coeff` | `null` | Router z-loss coefficient. |
| `moe_input_jitter_eps` | `null` | Input jitter for router stability. |
| `moe_token_dispatcher_type` | `allgather` | Token dispatch algorithm (`allgather`, `alltoall`, `flex`, `alltoall_seq`). |
| `moe_enable_deepep` | `false` | DeepEP-style expert parallelism. |
| `moe_per_layer_logging` | `false` | Per-layer MoE statistics logging. |
| `moe_expert_capacity_factor` | `null` | Capacity factor for token dropping / padding. |
| `moe_pad_expert_input_to_capacity` | `false` | Pad expert batches to capacity. |
| `moe_token_drop_policy` | `probs` | Token dropping policy when over capacity. |
| `moe_extended_tp` | `false` | Extended tensor-parallel for experts. |
| `moe_use_upcycling` | `false` | Expert upcycling initialization. |
| `moe_permute_fusion` | `false` | Fuse token permutation for MoE. |
| `disable_primus_topk_router` | `false` | *Primus:* disable Primus top-k router patch. |
| `moe_router_force_load_balancing` | `false` | *Primus:* force load-balanced routing. |
| `use_deprecated_20241209_moe_layer` | `false` | *Primus:* legacy MoE layer implementation. |
| `moe_router_force_load_balancing_type` | `even` | *Primus:* Control the force load balancing type for the MoE router. Choices: even, uniform. |
| `moe_router_triton_gemm` | `false` | *Primus:* run an FP32 router's gating GEMM and its backward on Triton kernels, as accurate as Megatron's FP32 GEMMs (BF16 input and weight, no bias, 16-256 experts, hidden a multiple of 256; other calls keep Megatron's path). Not together with `moe_router_bwd_bf16`. |
| `moe_skip_idle_dtoh_sync` | `false` | *Primus:* the all-to-all dispatcher skips its device-to-host event wait in a dispatch that copied nothing to the host (EP = TP = 1, dropless routing, `moe_permute_fusion`, and `use_turbo_grouped_gemm` keeping `tokens_per_expert` on the device); any host copy keeps the wait. Removes one host block per MoE layer; no numerical change. |
| `moe_router_fwd_flydsl` | *(removed)* | Removed with its gfx1250 FlyDSL kernel; an FP32 router's logits GEMM is Megatron's again unless `moe_router_triton_gemm` is set. Primus no longer reads this key. |
| `moe_replica_planner` | `null` | *Primus:* dynamic expert replication: copy hot experts into replica slots on lightly loaded EP ranks (`ultraep` or `moonep`; `null` is off). Turbo DeepEP or Megatron's alltoall dispatcher, BF16 Turbo grouped GEMM only. See [MoE expert replication](../04-technical-guides/moe-expert-replication.md). |
| `moe_replica_placement` | `per_step` | *Primus:* plan replicas once per optimizer step (`per_step`) or every micro-batch (`per_microbatch`). |
| `moe_replica_slots` | `4` | *Primus:* replica slots per rank and expert linear; `moonep` needs at least `num_experts / expert_model_parallel_size`. |
| `moe_replica_min_rows` | `1024` | *Primus:* `ultraep`: rows a new replica must take. |
| `moe_replica_min_gain` | `0.1` | *Primus:* `ultraep`: build replicas only if the busiest rank drops by this fraction of the mean load. |
| `moe_replica_cost` | `0` | *Primus:* `ultraep`: rows a new replica costs its rank. |
| `moe_replica_scope` | `ep` | *Primus:* place replicas anywhere in the EP group (`ep`) or only inside the owner's node (`node`). |
| `moe_replica_cross_node_cost` | `null` | *Primus:* `ultraep`: rows a new replica on a rank outside its owner's node costs that rank; `null` is `moe_replica_cost`. |
| `moe_replica_block` | `1` | *Primus:* `ultraep`: quotas in multiples of this many rows. |
| `moe_replica_replan_above` | `0.0` | *Primus:* `per_microbatch`: keep the slots while the busiest rank stays within this multiple of the mean load (with `moe_replica_scope: node`, of the busiest node's mean load); `0` plans every micro-batch. |
| `moe_replica_async_comm` | `true` | *Primus:* push slot weights right after planning and return slot gradients overlapped with the backward. |
| `moe_replica_log_interval` | `0` | *Primus:* log the busiest rank's load before and after planning, the replicas (and how many are on another node than their owner) and the slot transfer times every N plans; `0` is off. |


### 10.7 Logit softcapping (Primus / Grok-style)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `final_logit_softcapping` | `null` | Softcap value for final logits; `null` disables. |
| `attn_logit_softcapping` | `null` | Softcap for attention logits. |
| `router_logit_softcapping` | `null` | Softcap for MoE router logits. |

### 10.8 Mistral Large 4 (`model_type: mistral_large4`, `models/megatron/mistral_large4_base.yaml`)

`model_type: mistral_large4` selects the Mistral Large 4 text decoder (BF16 or FP8 training, FP4 refused; no KV-cache inference; the sparse DSA path, sequence > `index_topk`, does not run with context parallelism; with pipeline parallelism each stage starts on a `full` indexer layer); the list of `model_type` values is in the `model_type` row of §10.1. All keys below are *Primus:* keys (Primus' Mistral Large 4 config, not upstream Megatron arguments). The defaults below are Primus's config defaults; the released model's values are set in its presets: `mistral_large4_base.yaml` (e.g. `index_norm_eps`, `freeze_routed_experts`) and `mistral_Large_4_1T_A52B.yaml` (e.g. `index_n_heads`, `index_head_dim`, `index_topk`, `first_k_dense_replace`).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `no_rope_layers` | `null` | *Primus:* Per-layer list (note the polarity, as in the release's config: `1` = rope layer, `0` = NoPE layer). A rope layer's q/k head is `qk_head_dim` content + `qk_pos_emb_head_dim` rotary dims (64 + 64 in the release); a NoPE layer folds them into one content head of the same total width (128) with no rotary part. `null` = all rope. |
| `indexer_types` | `null` | *Primus:* Per-layer list of `"full"` (own DSA indexer) or `"shared"` (reuse the top-k of the last full layer). `null` = all full. |
| `kv_source_layers` | `null` | *Primus:* Per-layer list: index of the layer whose normalized KV latent a layer uses (itself unless shared). `null` = no sharing. |
| `index_n_heads` / `index_head_dim` | `32` / `128` | *Primus:* DSA lightning indexer heads and head size. |
| `index_topk` | `2048` | *Primus:* Keys each query keeps on the sparse path (sequence > `index_topk`); a sequence of at most `index_topk` tokens (equal included) runs dense attention. |
| `index_norm_eps` | `1.0e-06` | *Primus:* Epsilon of the indexer's LayerNorms. |
| `first_k_dense_replace` | `1` | *Primus:* First layers with a dense MLP; the rest are MoE (`moe_layer_freq` is derived from it). |
| `freeze_routed_experts` | `false` | *Primus:* Fine-tuning: freeze the routed experts (router, shared expert and the rest stay trainable). |
| `allow_untrained_indexer` | `false` | *Primus:* Accept `seq_length` > `index_topk` without a checkpoint: the frozen DSA indexer stays random (code-path tests only). |
| `fused_lerope` | `false` (`true` in `mistral_large4_base.yaml`) | *Primus:* Run the rotary embedding through the fused LeRoPE kernel (Triton): the angles are computed in the kernel from the positions and the YaRN inverse frequencies times `exp(lerope.alpha)`. `alpha` is a frozen buffer loaded from the checkpoint (not trained), so the kernel's gradient to the frequencies is not computed in training. `false`, or a CPU tensor: the eager path with a precomputed table. `mistral_large4_base.yaml` sets `true`; a config built without the preset (e.g. the converter's) keeps `false`. |
| `fp8_experts_only` | `false` | *Primus:* With `fp8` set (`e4m3` or `hybrid`; `fp8_recipe` `tensorwise` or `blockwise`), put only the routed experts in Megatron's FP8 context (the experts-only selection): attention projections, the dense and shared-expert MLPs stay BF16. `false`: each layer runs in its FP8 context, entered per layer by the model's decoder block (and in its full-recompute chunks), as Megatron's own layer loop does. The router and the DSA indexer stay fp32 and the core attention BF16 either way. Needs `fp8`, a per-layer recipe (not `delayed`) and no FP8 parameters (`fp8_param_gather` off; Megatron's `fp8_param`, set from it, would build the dense linears in FP8). |

In `deterministic_mode` the model runs Transformer Engine's attention and RMSNorm instead of Primus-Turbo's (`use_turbo_attention` / `use_turbo_rms_norm` are set to `false`): those two Turbo kernels gave different losses from run to run on this model even in that mode. Primus-Turbo grouped GEMM and DeepEP stay on.

`use_turbo_gemm` (Primus-Turbo) decides where the dense linears (attention projections, dense and shared-expert MLPs) run; the model never changes it. Transformer Engine builds for gfx950 (MI355X) may lack a blockwise FP8 GEMM (TE then reports `kittens_blockwise_fp8_gemm: not implemented for this GPU arch`), so a run with `fp8_recipe: blockwise` and the dense linears on Transformer Engine gets a warning from patch `megatron.mistral_large4.fp8_blockwise_te_check` (setup) naming the fix: `use_turbo_gemm: true` (Primus-Turbo's FP8 GEMM, TP 1 only; the one-node `*-sft-reduced.yaml` examples set it, `PRIMUS_TURBO_GEMM=false` turns it off), or with TP > 1 `fp8_recipe: tensorwise` or `fp8_experts_only: true`.

The SFT examples set `use_turbo_attention: false` while the pretrain examples use Primus-Turbo attention: the native converter writes Transformer Engine's core-attention `_extra_state`, which matches Transformer Engine's attention module, so the SFT examples keep it. The core attention has no weights. The pretrain examples save the legacy `ckpt_format: torch` (one file per rank): such a checkpoint loads only into the same TP / PP / EP layout and the same attention backend. To continue a pretrain run in the SFT recipe, keep `use_turbo_attention` and the layout the checkpoint was saved with. A `torch_dist` checkpoint (the SFT examples', and the converter's) can be resharded to another layout, but load it with the attention backend it was saved with. Do not relax `dist_ckpt_strictness` to switch the backend: it is global and would also hide missing decoder tensors (experts, indexer, LeRoPE `alpha`), which would then keep their random initialisation.

With `context_parallel_size` > 1 the model also runs Transformer Engine's core attention (patch `megatron.mistral_large4.turbo_attention_cp` sets `use_turbo_attention` to `false`, with a log line): Primus-Turbo attention runs context parallelism as Ulysses all-to-all, which does not match the p2p ring Megatron's MLA uses.

When the routed experts run on TE GEMMs (not on Primus-Turbo's grouped GEMM: `SequentialMLP`, or TE's grouped GEMM), patch `megatron.mistral_large4.te_gemm_workspace` (before_train) enlarges TE's hipBLASLt workspace in process to 512 MiB (the fix for hipBLASLt error 6 on gfx950), or to `PRIMUS_TE_GEMM_WORKSPACE_MIB` when the user sets it. It applies the size itself, through the code of the base patch `megatron.te.hipblaslt_gemm_workspace` (`primus/backends/megatron/patches/te_patches/hipblaslt_workspace_patches.py`), so it does not depend on the base patch; it does not write the environment. `PRIMUS_TE_GEMM_WORKSPACE_MIB` <= 0 turns it off (as leaving the patch id out of the `PRIMUS_PATCHES` allow-list does); it applies only on this TE-GEMM expert path, so running the experts on Primus-Turbo's grouped GEMM (the default) avoids it. A `PRIMUS_TE_GEMM_WORKSPACE_MIB` below 512 is honoured with a warning (these GEMMs failed with hipBLASLt error 6 below it); an invalid value is ignored with a warning, and 512 MiB applies. Resizes only enlarge a workspace TE reports; when TE's size getter cannot be read, the size of the workspace TE already holds is used, and when TE holds none a request below TE's 64 MiB default is not applied. Memory: Transformer Engine holds one workspace plus one per cuBLAS stream (the grouped-GEMM workspaces), so 512 MiB costs 512 MiB x (1 + number of streams) per GPU, more with userbuffers; the default layouts run the experts on Primus-Turbo's grouped GEMM and do not take this path.

---

## 11. Primus extensions

### 11.1 Build and compile

| Parameter | Default | Description |
|-----------|---------|-------------|
| `disable_compile_dependencies` | `true` | *Primus:* avoid compiling dependency stacks in the trainer wrapper. |

### 11.2 Primus-Turbo (`primus_turbo.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_primus_turbo` | `false` | Master switch for Primus-Turbo integrations. Many sub-features require this plus specific kernels. |
| `use_turbo_attention` | `false` | Turbo attention implementation. |
| `use_sink_attention` | `false` | GPT-OSS-style learned sink attention. |
| `sink_sliding_window` | `0` | Sliding-window size for sink attention (GPT-OSS uses `128`). |
| `sink_window_even_layers_only` | `true` | Apply the sliding window only to even layers (GPT-OSS pattern). |
| `use_turbo_gemm` | `false` | Active Turbo GEMM flag for Dense paths. |
| `use_turbo_parallel_linear` | *(removed)* | Removed—use `use_turbo_gemm`. Passing this key now raises an assertion error (`use_turbo_parallel_linear has been removed; please use use_turbo_gemm instead`). |
| `use_turbo_grouped_gemm` | `false` | Active Turbo grouped GEMM flag for MoE paths. |
| `use_turbo_grouped_mlp` | *(removed)* | Removed—use `use_turbo_grouped_gemm`. Passing this key now raises an assertion error (`use_turbo_grouped_mlp has been removed; please use use_turbo_grouped_gemm instead`). |
| `moe_use_fused_router_with_aux_score` | `false` | Fused MoE router with auxiliary scores. |
| `enable_turbo_attention_float8` | `false` | FP8 path inside Turbo attention (spacing in YAML is normalized to this key). |
| `turbo_attention_backend` | `default` | Backend of Turbo attention (`use_turbo_attention`). `default` keeps Primus-Turbo's choice (or `PRIMUS_TURBO_ATTN_BACKEND` from the environment). A Primus-Turbo backend (`flydsl`, `aiter`, `triton`, ..., or per precision as `fp8:triton,other:flydsl`) is published as `PRIMUS_TURBO_ATTN_BACKEND`. `xattention` (experimental) runs xAttention's kernels: needs `enable_primus_turbo`, `use_turbo_attention` and an xAttention build (`XATTENTION_ROOT`, or `BUILD_XATTENTION=1`; see [environment variables](./environment-variables.md)); CP 1, no attention offload, one head dim for q/k/v: up to 128 on MI455X (gfx1250), 64 or 128 on MI355X (gfx950). Its precision follows `enable_turbo_attention_float8`: `false` is bf16, whose backward has an open issue that returns wrong gradients in a small share of calls; `true` is per-tensor FP8 (E4M3) q/k/v, output and output gradient inside the 16-bit model. MI355X (gfx950) has FP8 kernels only: set `enable_turbo_attention_float8: true` there. |
| `xattention_fp8_ds_guard` | `sync` | `turbo_attention_backend: xattention` with FP8 only. `sync` checks after each attention backward that its dS intermediate fit the FP8 range and redoes the backward if not (one host/device synchronization per backward); `async` does not read in the backward, and an overflow raises at the next forward pass (one synchronization per microbatch), after its gradients have been used. |
| `xattention_fp8_ds_headroom` | `8.0` | `turbo_attention_backend: xattention` with FP8 only. Factor by which dS may grow between two steps before it overflows. |
| `use_turbo_deepep` | `false` | Turbo DeepEP expert communication. |
| `turbo_deepep_num_cu` | `32` | DeepEP compute units / channels. |
| `turbo_deepep_use_comm_stream` | `false` | Use a dedicated communication stream for DeepEP. |
| `turbo_deepep_worst_case_recv` | `false` | *Primus:* DeepEP receive buffers sized for every token of every EP rank, so the dispatch does not wait on the host for the received token count (the worst-case buffers of `turbo_sync_free_moe_stage` 2, without the fused router that every sync-free stage turns on). Bit-identical. Needs `use_turbo_deepep` and `use_turbo_grouped_gemm`; rejected with an `eval_micro_batch_size` different from `micro_batch_size`. |
| `turbo_sync_free_moe_stage` | `0` | Stage selector for sync-free MoE. |
| `turbo_mega_moe_balance` | `false` | MegaMoE (`enable_primus_turbo`, `use_turbo_mega_moe`, `bf16`, bf16 experts, `1 < expert_model_parallel_size <= 8`, TP 1, gfx1250, no `add_bias_linear`, CUDA graphs, `delay_wgrad_compute`, `patch_zero_bubble`, `patch_primus_pipeline` or `enable_odc_lb_mini`, not `deepseek_v4`): Primus-Turbo's in-kernel expert balance. With skewed routing the busiest EP rank lends its hot experts to weight slots on other ranks inside the fused launch; every MoE layer gathers the lent experts' gradients on the step's last micro-batch. See [MegaMoE](../04-technical-guides/mega-moe.md#in-kernel-expert-balance-turbo_mega_moe_balance). |
| `turbo_mega_moe_balance_slots` | `4` | `turbo_mega_moe_balance` only: weight slots per EP rank and MoE layer that can hold another rank's expert. At least 1. |
| `turbo_mega_moe_balance_max_lend` | `8` | `turbo_mega_moe_balance` only: experts one rank lends per step at most. At least 0. |
| `use_turbo_fused_act_with_probs` | `false` | Fuse activation + probability tensors to remove redundant work. |
| `use_turbo_rms_norm` | `false` | Turbo RMSNorm kernels. |

### 11.3 Zero-bubble pipeline (`zero_bubble.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `patch_zero_bubble` | `false` | Install Primus zero-bubble PP patches when `true`. |
| `debug_scheduler_table` | `false` | Print PP scheduler tables (also in `primus_pipeline.yaml`; last merge wins—defaults match). |
| `enable_zb_runtime` | `true` | Unified runtime for zero-bubble and related schedules. |
| `pre_communication_optimization` | `false` | Issue a tiny comm before real comm to tune overlap. |
| `zero_bubble_pipeline_timers_start_iter` | `100` | Start iter for auto-scheduler timers. |
| `zero_bubble_pipeline_timers_end_iter` | `110` | End iter for auto-scheduler timers. |
| `zero_bubble_max_pending_backward` | `auto` | Max pending backward ops (ZB1p vs ZB2p style); `auto` adapts. |
| `zero_bubble_adaptive_memory_limit_percentile` | `85` | GPU memory percentile cap for adaptive ZB. |
| `enable_optimizer_post_validation` | `false` | Post-optimizer validation step (needs FSDP path). |
| `enable_exactly_numeric_match` | `true` | Require bitwise match in post validation when enabled. |
| `enable_zero_bubble` | `true` | Enable zero-bubble schedule features in the ZB runtime. |
| `zero_bubble_v_schedule` | `false` | Zero-bubble “V” schedule without extra memory vs some baselines. |
| `zero_bubble_v_schedule_mem_setup` | `half` | Memory setup variant: `half`, `min`, or `zb`. |
| `enable_1f1b_v` | `false` | 1F1B-V schedule variant. |
| `allow_padding_num_layers` | `true` | Allow PP layer padding for divisibility. |
| `profile_memory_iter` | `-1` | Iteration to profile memory (`-1` disables). |
| `interleave_group_size` | `0` | Interleaved PP group size. |
| `offload_chunk_num` | `0` | Activation offload chunk count. |
| `offload_time` | `1.0` | Time budget for offload (scheduler hint). |
| `auto_offload_time` | `true` | Auto-tune offload timing. |
| `offload_overlap_sr` | `true` | Overlap save/resume in offload path. |
| `num_seq_splits` | `1` | Splits along sequence dimension for ZB. |
| `cpu_offload` | `false` | CPU offload of activations in ZB path. |

### 11.4 Primus pipeline (`primus_pipeline.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `patch_primus_pipeline` | `false` | Enable Primus pipeline scheduling patches. |
| `pp_algorithm` | `"1f1b-interleaved"` | Schedule name (`1f1b`, `1f1b-interleaved`, `zero-bubble`, `zero-bubble-heuristic`, `zbv-formatted`, `v-half`, `v-min`). |
| `communication_method` | `"async_p2p"` | `async_p2p` or `batch_p2p` PP transfers. |
| `offload` | `false` | Generic PP activation offload toggle in Primus pipeline. |
| `offload_ops` | `""` | Comma-separated offload targets (`attn` today; other ops listed in-file are not supported yet). |
| `pp_max_mem` | `null` | `zero-bubble-heuristic` only: max activation memory per stage (`null` = unlimited). |
| `pp_cost_f` | `null` | `zero-bubble-heuristic` only: forward cost per stage (scalar or list; `null` = default 1000). |
| `pp_cost_b` | `null` | `zero-bubble-heuristic` only: backward cost per stage (scalar or list; `null` = default 1000). |
| `pp_cost_w` | `null` | `zero-bubble-heuristic` only: weight-grad cost per stage (scalar or list; `null` = default 1000). |

`pp_warmup`, `light_log_sync`, `light_log_sync_events`, `nccl_lazy_init` and `dump_pp_data` are *Primus* helpers defined in `primus_megatron_module.yaml` (not `primus_pipeline.yaml`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `pp_warmup` | `false` | *Primus:* warm-up PP stages to reduce first-iteration latency. |
| `light_log_sync` | `false` | *Primus:* per-step logging off the NCCL queue: the `interval-time` timer's barrier and the single-node log forwarding use a gloo group, that timer syncs the compute stream only, and `training_log`'s zero accumulators need no host copy. Other timers are untouched; logged loss, lr and grad norm are unchanged. Requires `enable_gloo_process_groups`. |
| `light_log_sync_events` | `false` | *Primus:* requires `light_log_sync`. `training_log` is written one step late from asynchronous device-to-host copies; the interval time is the GPU time between CUDA events (rank-local). The logging itself adds no host sync, but Megatron's learning-rate reduction over the model-parallel group (`all_reduce` then `.item()`; skipped when TP=PP=1) and `train()`'s per-step `optimizer.get_loss_scale().item()` still do. Refused with MTP, the DSA indexer loss, RL steps, and an MoE model that records a metric in the MoE metrics tracker: a load-balancing auxiliary loss, the z-loss (`moe_z_loss_coeff` set, also to 0), the DeepSeek-V4 or MiniMax-M3 indexer loss. MoE without them (a `moe_router_load_balancing_type` without `aux_loss`, such as `none` or `sinkhorn`, and no `moe_z_loss_coeff`) is supported; a metric that shows up in the tracker anyway stops the run at the next `training_log`. |
| `nccl_lazy_init` | `null` | *Primus:* the NCCL process groups Megatron creates through `parallel_state.create_group` get `pg_options.lazy_init`, so a group's communicator is created at its first collective instead of at group creation (PyTorch >= 2.17 creates it at creation; one RCCL communicator holds about 2.1 GiB of device memory on gfx1250). `null`: on for a single gfx1250 GPU only (world size 1); `true`: on for every GPU and world size; `false`: off. No effect on a PyTorch without `lazy_init`. Validated on one GPU only. |
| `dump_pp_data` | `false` | *Primus:* dump PP tensors for debugging. |

### 11.5 Muse Spark (`models/megatron/muse_spark/muse_spark_base.yaml`)

These settings (YAML keys in `muse_spark_base.yaml`) apply only to a Muse Spark model (`model_type: muse_spark`). `muse_spark` is one of the Primus values of `model_type` (row `model_type` in §10.1, next to `deepseek_v4`, `kimi_k3`, `glm5_next`, `zaya1`, `inkling` and `mistral_large4`), beside the `gpt` / `mamba` of §10.1; `muse_spark_base.yaml` sets it, so a Muse Spark preset gets it by `extends`.

Vocabulary padding: a Muse Spark model does not read `make_vocab_size_divisible_by` (§2). Its embedding and output layers have `vocab_size` rounded up to a multiple of 64 rows at every TP (202048 for the released model), the same rule as the native converter. The `muse_spark_vocab` patch sets Megatron's padded vocabulary size that way, so the converted checkpoint has the same embedding shape at every TP. The vocabulary-parallel layers also need the rows to divide by TP (202048 = 2^6 x 7 x 11 x 41). TP must also divide the 16 query groups, so the usable TPs are 1, 2, 4, 8 and 16 (both checks pass); Megatron's query-group check refuses another TP (e.g. 3, 6 or 12) before the vocabulary is sized. A refusal from a Muse Spark patch stops the run with `SystemExit` (the `ValueError` is its cause). Training at TP 2 is tested; for the TP a converted checkpoint is tested to load at, see §11.6.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `muse_spark_skip_memory_check` | `false` | *Primus:* `true` skips the `before_train` check that fails fast when weights + grads + optimizer states per GPU exceed GPU memory. A string value follows the rule given under the table. |
| `muse_spark_turbo_deepep_internode` | `false` | *Primus:* Turbo DeepEP (`use_turbo_deepep`) runs only inside one node unless Primus-Turbo is built with rocSHMEM. When an expert group (expert TP x EP consecutive ranks) spans nodes, because it is larger than the ranks of a node or the ranks per node are not a multiple of it (e.g. EP 3 or 6 with 8 ranks per node; ranks per node is `WORLD_SIZE / NNODES`, else `WORLD_SIZE` on one node, else `GPUS_PER_NODE`), Muse Spark turns DeepEP off and uses the `alltoall` dispatcher, with a warning. Set `true` to keep DeepEP across nodes with a rocSHMEM build. At EP >= 16, `turbo_deepep_num_cu` must be <= 32. |
| `muse_spark_fused_post_expert_norm` | `true` | *Primus:* run the per-expert `post_expert_norm` (input-scaled RMSNorm) and the routing-prob multiply as one Triton kernel per pass (`transformer/muse_spark/post_expert_norm.py`) on GPU, with the eager path's bf16 roundings. It keeps only the expert output, the norm weight, the probs and one fp32 value per row for the backward. The same kernel runs the input-scaled post-MoE norm of the gated residual. `false` runs the eager norm modules and the multiply. |
| `muse_spark_fused_attn_norm` | `true` | *Primus:* run the weightless attention norms (the attention `post_norm`, the per-head `o_norm` and the Q / K norms) with the same Triton kernel (a constant zero weight, no probs, no weight gradient) on GPU. `false` runs the eager fp32 formula. With `muse_spark_vision`, the vision projector's weightless norm (`perception_emb_norm`) follows the same flag. It is independent of `muse_spark_fused_post_expert_norm`. |
| `muse_spark_fused_centered_norm` | `true` | *Primus:* run the centered `(1 + w)` RMSNorms (the input and pre-MLP norms and the MoE `pre_expert_norm`) as one forward and one backward kernel on GPU (`transformer/muse_spark/centered_norm.py`): Primus-Turbo's `rmsnorm` (deterministic weight gradient) when it is installed (0.4 or later, the builds with its `zero_centered` argument), else Primus's Triton RMSNorm. `false` runs the eager fp32 formula. Every path uses HF's gain `(1.0 + w).float()`: `1 + w` is formed in the weight's dtype (rounded to bf16 in a bf16 model, as in HF and torchtitan's eager `MuseSparkRMSNorm`), then the math is fp32 and the output is rounded once; the input-scaled post norms (`post_feedforward_layernorm`, `post_expert_norm`) use the same gain. |
| `muse_spark_mega_moe` | `false` | *Primus:* run the routed experts as Primus-Turbo Mega MoE in place of the token dispatcher and the grouped experts: dispatch, combine and the expert GEMMs fused, with the post-norm stage2 that applies the routing weight after the per-expert `post_expert_norm` (gfx1250). Needs Primus-Turbo grouped GEMM experts (`use_turbo_grouped_gemm`), bf16 parameters, expert parallelism within one node (EP 2 to 8), the plain SiLU-SwiGLU (no clamp, no GLU offset) and no `overlap_moe_expert_parallel_comm`; otherwise the run stops with a `ValueError`. Dynamic expert replication (`moe_replica_planner`) refuses it. The 4-GPU EP4 proxy turns it on with `MOE=megamoe`. |
| `muse_spark_mega_moe_post_norm_overlap` | `true` | *Primus:* with `muse_spark_mega_moe`, the post-norm stage2 hides its communication in fused launches (the L2 GEMM with the combine; the dy dispatch with the norm backward and the dgrad). `false` runs them one after another, which the 4-GPU EP4 proxy sets (faster with balanced routing; `PRIMUS_MUSE_MEGA_POST_NORM_OVERLAP=true` there for the fused launches). |
| `muse_spark_mega_moe_wgrad_accum_merge` | `null` | *Primus:* with `muse_spark_mega_moe`, at most this many micro-batches per merged expert weight gradient: Primus-Turbo's `PRIMUS_TURBO_WGRAD_ACCUM_MERGE` is lowered to it when it is higher (`null`: no cap). The 4-GPU EP4 proxy sets 4, as the fused launches leave less device memory for the held micro-batches. |
| `muse_spark_vision` | `false` | *Primus:* build the vision tower (50-layer NaViT perception encoder) and its projector (`vision_adapter`, `vision_projection`, weightless RMSNorm) on the first pipeline stage (`MuseSparkModel.vision`). `MuseSparkModel.get_image_features` gives HF `get_image_features`'s features, and `MuseSparkModel.forward_with_images` gives the logits of the text after its images (HF's placeholder merge: image, video and audio ids become token 0 before the lookup, the image features replace the image placeholders; video and audio placeholders are refused, not ported). The training forward merges images too when the batch carries `pixel_values` / `image_grid_thw` (the SFT `image_qa` format); the tower is frozen (`requires_grad=False`, kept in eval mode) unless `muse_spark_vision_trainable` is set. `forward_with_images` takes unpadded sequences (positions `0 .. s-1`), gathers the vocab-parallel logits at TP > 1, and refuses sequence and context parallelism. The memory check counts its weights on the first stage (no grads or optimizer states when frozen). A posttrain conversion of a fine-tune with `true` maps the checkpoint's vision tower too and records its sizes in `<checkpoint>/muse_spark_vision.json`. Training reads that record in Megatron's load order: `load` when it holds a checkpoint (a resume), else `pretrained_checkpoint` when it holds one. Only the record of the checkpoint Megatron loads is read: a run whose loaded checkpoint has no record is refused up front, naming that directory, unless `muse_spark_vision_fields` gives the tower's sizes (they are then recorded in `save`). The record also holds the checkpoint's image / video / audio placeholder ids, which the run takes from it. The posttrain hook does not reuse an existing conversion without a conversion record or a `muse_spark_vision.json` for a fine-tune with `true`. A `pretrained_checkpoint` that holds no checkpoint (no tracker file) stops the run with a `ValueError`. Experimental. The tower's weights must come from a checkpoint: (1) a run that loads no checkpoint (from scratch) stops with a `ValueError` before the build; (2) a load that leaves a `vision.*` parameter missing (a text-only conversion, or a save with `false`) stops with a `RuntimeError` under any `dist_ckpt_strictness`; (3) a checkpoint with `vision.*` tensors loads into a run with `false` under the default `dist_ckpt_strictness: assume_ok_unexpected` (the extra keys are ignored). To carry the frozen tower through a text fine-tune (it is not trained, but its weights are loaded and saved, and it costs about 3.6 GiB of bf16 weights on each first-stage rank at the released sizes, split over TP for the parallel linears), let the posttrain hook convert with `true` (it converts into its own `_vision` directory). When the loaded checkpoint has a `muse_spark_vision.json` record, local rank 0 of each node copies it into `save`, so a resume from the run's own saves builds the same tower; a `save` that records another tower (or other placeholder ids) and holds checkpoints, or that already holds checkpoints without a record, stops the run with a ValueError; a `save` without checkpoints gets this run's record. |
| `muse_spark_vision_fields` | `null` | *Primus:* the vision tower's sizes, a dict (or its JSON text) with the keys `num_layers`, `hidden_size`, `num_attention_heads`, `ffn_hidden_size`, `layernorm_epsilon`, `patch_size`, `patch_temporal`, `pos_emb_size`, `merge_size`, `vision_rope_theta`, `out_hidden_size`, `projector_hidden_size`, `text_hidden_size`, `perception_norm_eps`, and `vision_layer_types` (one `window_attention` / `full_attention` per layer; it may be left out only at the released depth of 50 layers, and an empty list is refused). `null` (or blank) uses the loaded checkpoint's `muse_spark_vision.json` record; a loaded checkpoint without a record is then refused. `text_hidden_size` and `perception_norm_eps` may be left out (the text model's width and eps replace them), and float values may be written as YAML reads them (`1e-5`). It is usually left unset: the posttrain conversion records the sizes and training reads them. Set it only for a checkpoint converted without a record. It is checked on every rank: missing or unknown keys, sizes that are not positive integers, heads that do not divide `hidden_size`, a head width (`hidden_size / num_attention_heads`) that is not a multiple of 4 (the 2D axial RoPE), `out_hidden_size` != `hidden_size * merge_size**2`, or layer types that are missing at another depth stop the run with a `ValueError`. With a record in the loaded checkpoint, it must build the same tower (both cut to `muse_spark_vision_num_layers`). `text_hidden_size` and `perception_norm_eps` are always taken from the text model. |
| `muse_spark_vision_num_layers` | `null` | *Primus:* with `muse_spark_vision`, build (and convert) only the tower's first N layers; `null` builds all. The converter refuses a cut without the vision tower. A positive integer; a value above the tower's depth, a fraction or a boolean stops the run with a `ValueError`. |
| `muse_spark_image_token_id`, `muse_spark_video_token_id`, `muse_spark_audio_token_id` | `200092`, `200091`, `200038` | *Primus:* the placeholder ids of the image path (HF `image_token_id`, `video_token_id`, `audio_token_id`; the converter copies them from the checkpoint's config). `forward_with_images` puts the image features at the image id; an input with the video or audio id raises `NotImplementedError` (not ported). Each must be a non-negative integer (a string such as `"200092"` is parsed); any other value stops the run with a `ValueError`. |
| `muse_spark_vision_trainable` | `false` | *Primus:* with `muse_spark_vision`, train the vision tower and projector: their parameters take gradients (and the optimizer states, sharded as the text model's dense parameters; the memory check counts them) and the tower follows the model's train / eval mode. Images reach the training forward as `pixel_values` / `image_grid_thw` (the SFT `image_qa` format, see the native SFT guide); the first pipeline stage merges the image features into the text embedding with gradients (gathered and scattered again under sequence parallelism; context parallelism is not supported with images yet). A micro-batch without images runs a zero-weight pass through the tower so its gradient buckets reduce. `false` keeps the tower frozen. |
| `muse_spark_vision_fp32` | `false` | *Primus:* with `muse_spark_vision`, keep the vision tower and projector in fp32 in a bf16 model: their parameters, compute and gradients stay fp32 through `Float16Module`'s cast (the tower skips half casts), the pixels are cast to fp32 on the way in and the features to the decoder's dtype where they are merged. The released tower is numerically fragile in bf16: against fp32, HF's own bf16 tower gives 13 % feature error and a median 92 % error in the tower's parameter gradients, so a trainable tower should be fp32. Costs about 1.9B x 2 more bytes of weights (and fp32 grads) on the first stage; the memory check counts them. |
| `muse_spark_vision_flydsl_attention` | `false` | *Primus:* the vision tower's attention runs on Primus-Turbo's gfx1250 FlyDSL varlen flash-attention kernels (bf16 operands on the matrix cores, fp32 accumulation, no attention matrix in memory; head dims 64 / 96 / 128, segments of any length) instead of `scaled_dot_product_attention`: the windows or frames of a layer are the segments of one kernel call. The kernels take and return bf16: a bf16 tower loses nothing, an fp32 tower (`muse_spark_vision_fp32`) rounds its queries, keys, values and attention output to bf16 there (about 2.5e-3 relative error per attention output and gradient) while its weights, residual stream and norms stay fp32. A problem the kernels do not take (another GPU, no Primus-Turbo, another head dim) stops the run with an error: there is no fallback. |
| `muse_spark_vision_fused_attention` | `false` | *Primus:* with `muse_spark_vision_flydsl_attention` (the config raises without it), everything between a vision layer's QKV and output linears is one operation: one Triton kernel for the QKV split and the 2D RoPE (fp32 math, rounded to bf16 once, written as the varlen kernels' operands), the varlen kernels, and one Triton kernel that takes their three gradients back through the rotation into the QKV gradient. That is two launches around the attention kernels instead of about forty small tensor ops per layer and pass, which is what bounds a bf16 tower's speed once the attention itself is fast (the step is host-bound). The result is the flag-off result up to the rounding of the RoPE rotation (the kernel may contract its multiply-add; a bf16 tower's rotation is rounded once instead of at every step). A layer whose attention is not the tower's plain self-attention (q/k layer norm, grouped queries, interleaved RoPE, checkpointed or offloaded attention), tensors on the CPU, and a host without Triton keep Megatron's forward around the same kernels. |
| `muse_spark_vision_bf16x3_gemm` | `false` | *Primus:* the fp32 vision tower's linear layers (the QKV and output projections and the MLP of every layer) run their GEMMs on bf16 matrix cores: gfx1250 has none for fp32. Each fp32 operand is split into two bf16 pieces (`hi = bf16(x)`, `lo = bf16(x - hi)`: 16 significant bits) and `x W^T` is computed as `x_hi W_hi^T + x_hi W_lo^T + x_lo W_hi^T`, three bf16 GEMMs with fp32 output and accumulation; the backward does the same with the output gradient for the input and weight gradients, and the weight gradient is summed straight into the weight's fp32 `main_grad` when Megatron's DDP holds one. Per GEMM the result differs from the fp32 GEMM by a few 1e-6 of its norm (an fp32 GEMM's own rounding is about 1e-6, a bf16 GEMM's about 2e-3). The weight's pieces are kept on the linear and formed again after every optimizer step of the process, when the parameter's version counter moves and when its storage does; a weight written through `.data` outside an optimizer step is not seen (`PRIMUS_MUSE_VISION_BF16X3_VERIFY=1` compares the kept pieces with fresh ones on every use, for debugging). gfx1250 with Primus-Turbo and the `local` linear backend; a bf16 tower, any other GPU, the CPU and tensor-parallel work inside the linear (sequence parallelism) run as without the flag. |
| `muse_spark_vision_bf16x1_backward` | `false` | *Primus:* with `muse_spark_vision_bf16x3_gemm` (the config raises without it), a precision / speed tier of the fp32 vision tower: the backward GEMMs of its linear layers use the leading bf16 pieces alone, `dx = g_hi W_hi` and `dW = g_hi^T x_hi` (`g`: the output gradient), one bf16 GEMM each instead of three, so a linear costs five GEMMs instead of nine. The forward keeps its three GEMMs: the features, and with them the loss, are the fp32 tower's. The gradients carry the rounding of bf16 operands, about 1e-3 of each GEMM's result, with fp32 accumulation and an fp32 residual stream (a bf16 tower rounds every operand, result and the residual stream to bf16). The bias gradients and the weight gradient's summation into `main_grad` are unchanged. Off by default: with it the tower's gradients are no longer fp32-level. |
| `muse_spark_vision_lean_layers` | `false` | *Primus:* with `muse_spark_vision_fused_attention` (the config raises without it), the vision layers run as one loop over the built modules' weights (norm, QKV linear, fused attention, output linear, residual, norm, MLP, residual) instead of through Megatron's `TransformerBlock` / `TransformerLayer` / `SelfAttention` / `MLP` / parallel-linear modules. Every GEMM, bias addition, norm, GELU and residual addition is the one those modules launch, on the same values in the same order, so features and gradients are the same bits; what goes away is about a millisecond of host time per layer between the launches (module calls and their hooks, context managers, the tensor-parallel wrappers, a ten-argument autograd function per linear), which bounds the tower's forward once its attention is on the FlyDSL kernels. The forward pre-hooks of the four linears still run before their weights are read (Megatron DDP's `overlap_param_gather` waits there), and the norms are called as modules. The loop takes only the stack the tower builds: torch LayerNorm, the fused attention, biased `local` linears at tensor-parallel size 1, the exact-GELU MLP, no dropout, recompute, activation offloading, CUDA graphs or fp32 residual, under autograd. A method replaced by a patch or a subclass, a replaced module, any other hook on a module the loop does not call, or a global module hook keeps the layers on Megatron's block (checked on every call; the reason for a structural mismatch is logged once). |
| `muse_spark_vision_linear_backend` | `local` | *Primus:* the vision tower's linears and norms: `local` (Megatron's column / row parallel linears and torch LayerNorm, any device) or `te` (Transformer Engine's linears and `TENorm`). The weight tensors (names and shapes) are the same; TE's modules add `_extra_state` entries, so the two directions differ. A `te` checkpoint loads into `local` under the non-strict default `dist_ckpt_strictness: assume_ok_unexpected` (the `_extra_state` keys are unexpected). A `local` checkpoint, such as a fresh conversion (the converter builds `local`), does not load into `te` under the default strictness, because TE's `_extra_state` keys are then missing: train a converted checkpoint with `local` (the default), and use `te` for checkpoints a `te` run saved. Do not relax `dist_ckpt_strictness` for this: it is global and would also hide missing text-decoder weights. |

`muse_spark_skip_memory_check`, `muse_spark_turbo_deepep_internode`, `muse_spark_fused_post_expert_norm`, `muse_spark_fused_attn_norm`, `muse_spark_fused_centered_norm`, `muse_spark_mega_moe`, `muse_spark_mega_moe_post_norm_overlap` and `muse_spark_vision` are booleans. A string is true for `1` / `true` / `yes` / `on` and false for `0` / `false` / `no` / `off` (any case, surrounding whitespace ignored); an empty or unset value means the key's default (so the fused-kernel keys stay on). Any other value (e.g. a `ture` typo, `2`) stops the run with a `ValueError`.

The Muse Spark example configs set `PRIMUS_TE_GEMM_WORKSPACE_MIB: "512"` in their `env:` block. The base patch `megatron.te.hipblaslt_gemm_workspace` (`te_patches/hipblaslt_workspace_patches.py`) reads it and enlarges TE's hipBLASLt GEMM workspace, which the large-K / small-N GEMMs of the latent MoE need on gfx950 ("HIPBLASLT Error: 6"). Muse Spark adds no workspace code of its own.

A Muse Spark patch that rejects a setting (the fused Turbo router, the memory check, an a2a+p2p CP layout, ...) stops the run with `SystemExit` and the reason; the patch runner does not log it and continue.

### 11.6 Muse Spark checkpoint conversion (`sft_trainer` / `post_trainer`)

The post-training hook `runner/helpers/hooks/train/posttrain/megatron/01_convert_checkpoints.py` finds a Muse Spark checkpoint by the `architectures` / `model_type` of `<hf_path>/config.json` and runs `primus/backends/megatron/checkpoint/native_loader_muse_spark_text.py` (a thin entry point; the code is in `native_loader_muse_spark.py`). For Muse Spark the converter writes a torch_dist checkpoint. Limitations of this path:

- The HF source (`hf_path`, else `tokenizer_model`) must be a local HF directory. The hook does not download a Hub id; a Hub id falls back to Megatron-Bridge, which has no Muse Spark model.
- The converter runs in one process. It builds the model with TP=PP=EP=1 and keeps the weights in host memory (CPU), then saves a `torch_dist` checkpoint, which Megatron reshards on load to the training layout (tested layout: a 4-layer cut of the released checkpoint, converted by the posttrain hook and fine-tuned with `primus-cli direct -- train posttrain` from the MI355X SFT example on one node at TP 1 / EP 8; loading a converted checkpoint at TP > 1 is not yet tested). It still needs one visible GPU: Megatron's argument module imports `mamba_ssm`, which reads the GPU at import, and the router allocates its small expert-bias buffers on the current device. It does not run on a GPU-less login node.
- The converter copies the weights into the built model one decoder layer at a time, so host RAM holds one copy of the model plus one layer (about 2 bytes per parameter in bf16 / fp16, about 4 in fp32), not a second full state dict. The torch_dist save writes each expert's `linear_fc1` as one shard (the same global tensor), so the save copies no weights. Before the build, the converter compares this need (plus 5 %) with the host's available memory (`MemAvailable`, or the cgroup limit when lower) and stops with an error when it does not fit. The full model (822B parameters, the checkpoint's count; 816B is the release name) needs about 1.5 TiB (1.64 TB) in bf16, plus the 5 % margin. The optional `sft_trainer` / `post_trainer` param `native_ckpt_max_params` (a positive integer parameter count; the hook passes it to the converter) adds a cap on the estimated parameter count (with `muse_spark_vision: true` the count includes the vision tower and projector, about 1.93B at the released sizes); it is unset by default.
- The Megatron checkpoint is finished when it has `latest_checkpointed_iteration.txt` (Megatron writes it last). The hook skips the conversion only then; it converts again into a directory without it. While it converts, the converter keeps a marker `.muse_spark_conversion_in_progress` (host and process id) in the output directory, touches it every 60 s, and removes it after the save. The torch_dist checkpoint is written into `<checkpoint>/release/`, then the tracker names `release`. On a rerun, it removes a tracker-less `release/` only when that marker belongs to a killed conversion: a process of the same host that no longer runs, or another host's marker whose heartbeat has not moved for 900 s on the file server's clock (never when that clock cannot be read). It does so only after its argument and memory checks passed. It refuses a finished checkpoint (a tracker naming `release`), a directory with another checkpoint (a tracker naming an iteration, or an `iter_*` directory), a directory that another running conversion is writing, and any other tracker-less `release/` (remove it by hand).
- In a multi-node job, the hook's other nodes follow node 0's Muse Spark conversion through the converter's marker (`wait_for_hook_conversion`), not the hook's 600 s timeout of the other families. They wait as long as the marker keeps changing (node 0 touches it every 60 s; hours at full size). They measure that on their own monotonic clock, not against file times. They finish when the hook's `<checkpoint>.done` and the checkpoint's `latest_checkpointed_iteration.txt` exist and node 0's `<checkpoint>.converting.lock` (the hook's lock file) is gone. They print a progress line every 10 minutes on their own node. They stop at once when node 0's conversion writes its failure record `<checkpoint>.failed` (also for a refusal before the lock is seen, e.g. the memory check). A record already there when a node starts waiting counts at once only if it carries this launch's id (the optional `PRIMUS_CONVERT_RUN_ID`, one new value per launch on every node, set by you) and was written less than 1800 s ago. That age is the record's mtime against the mtime of a file written now in the same directory (the file server's clock); when that directory cannot be written, the record does not count (see [environment variables](environment-variables.md#2-primus-core)). They also stop with an error when node 0's lock is gone for 60 s without a finished checkpoint (the conversion failed), when node 0's marker has not changed for 900 s (node 0 was killed), or when node 0 has not started (its `.converting.lock` and a new marker) within 1800 s. A killed run's leftover marker or `.done` does not count. Converting first and setting `pretrained_checkpoint` skips the conversion on every node.
- When the fine-tune's `num_layers` is below the HF checkpoint's (for example `--num_layers 4` against the released 62-layer checkpoint), the family's prepare step passes the depth to the converter (`convert(num_layers=...)`). The converter converts only the first layers into `<hf dir name>_native_<format>_layers<N>` and records the depth in `<checkpoint>.muse_spark_layers`. A checkpoint recorded at another depth is not reused. A `num_layers` above the checkpoint's is refused before the conversion. A HF checkpoint that already has only those layers also works (no cut).
- `MuseSparkForConditionalGeneration` checkpoints (and `model_type` `muse_spark` / `muse_spark_text`) are routed to this converter, which converts the text decoder, and the vision tower with its adapter and projection when the fine-tune sets `muse_spark_vision: true` (the hook then passes `convert(vision=True, vision_num_layers=<muse_spark_vision_num_layers>)` and converts into its own directory, suffix `_vision` or `_vision<N>`). The audio tower weights are always skipped, with a log line; the vision weights too when `muse_spark_vision` is false. The family is registered in `primus/backends/megatron/checkpoint/native_families/muse_spark.py` (the native converter's family registry); `python -m primus.backends.megatron.checkpoint.native_registry` lists it with its option `native_ckpt_max_params`.
- The conversion dtype is `native_ckpt_dtype` when set, else the top-level `torch_dtype`, else `text_config`'s `dtype` / `torch_dtype`, else the top-level `dtype` (transformers >= 4.56 writes `dtype`), else bf16. When the top-level `torch_dtype` and `text_config`'s dtype differ, the hook stops and asks for `native_ckpt_dtype`.
- Node 0 writes `<checkpoint>.started` (this launch's id) when it takes the lock. A node that starts waiting after node 0 already failed and removed its lock (for example in the convert-phase patches, before the converter runs) reads it and stops within 60 s instead of 1800 s. Any failure inside the converter's `convert()` writes `<checkpoint>.failed`.
- The audio tower is not ported: its tensors (`model.audio_tower.*`) are logged with their count and not converted. Without `muse_spark_vision` the vision tensors (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`) are set aside the same way, and the checkpoint's `vision_config` is not read; with it they are converted (a cut tower converts its first `muse_spark_vision_num_layers` layers and sets the others aside). Any other HF tensor the converter does not map fails the conversion.

### 11.7 hipBLASLt tuning file per build (`primus_megatron_module.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hipblaslt_tuning_match_build` | `true` | *Primus:* gfx1250 tuning files only. A hipBLASLt tuning file names kernels by their solution index in one hipBLASLt build, and another build drops the rows whose index no longer names the same kernel, without a message. The gfx1250 files are named `<name>-gfx1250-hipblaslt_<build>-rocm_<version>.txt`, with `<build>` spelled as `HIPBLASLT_VERSION_TWEAK` in `$ROCM_PATH/include/hipblaslt/hipblaslt-version.h` (the commit; a `-dirty` suffix does not count). When `HIPBLASLT_TUNING_OVERRIDE_FILE` names such a file of another build than the installed one, whether a launch script, the shell or a recipe's `env:` set it, the run uses the installed build's file in the same directory (the last in name order if there are several) and logs the switch. If the directory has none, or the header gives no commit, the run keeps the file and the log says why. Any other value of the variable is left as it is, without a log line. The header has to be the one of the hipBLASLt library the run loads. `false`: off, the variable is used as set. |

---

## 12. Reinforcement learning and GRPO-related settings

*Source: `trainer_base.yaml`. Names follow Megatron’s `grpo_*` / `rl_*` prefixes (there is no `rl_grpo` single flag in these presets).*

| Parameter | Default | Description |
|-----------|---------|-------------|
| `perform_rl_step` | `false` | Run RL / preference optimization steps (GRPO / LangRL integration). |
| `rl_prompts_per_eval` | `32` | Prompts per RL evaluation pass. |
| `grpo_prompts_per_step` | `32` | GRPO prompts sampled per training step. |
| `grpo_group_size` | `2` | Samples per prompt group for GRPO. |
| `grpo_iterations` | `2` | Inner GRPO iterations. |
| `grpo_clamp_eps_lower` | `0.01` | PPO-style lower clip epsilon. |
| `grpo_clamp_eps_upper` | `0.01` | Upper clip epsilon. |
| `grpo_kl_beta` | `0.001` | KL penalty weight toward reference policy. |
| `grpo_entropy_term_weight` | `0.0` | Entropy bonus weight. |
| `grpo_filter_groups_with_same_reward` | `false` | Drop groups with identical rewards. |
| `grpo_default_temperature` | `1.0` | Default softmax temperature for rollouts. |
| `grpo_default_top_p` | `0` | Top-p sampling (`0` often means disabled / greedy—see Megatron RL docs). |
| `langrl_inference_server_type` | `inplace_megatron` | LangRL inference backend. |
| `langrl_inference_server_conversation_template` | `null` | Conversation template path / name. |
| `langrl_env_config` | `null` | Environment / task YAML for LangRL. |
| `rl_offload_optimizer_during_inference` | `false` | Offload optimizer to CPU during rollout inference. |
| `rl_offload_kv_cache_during_training` | `false` | Offload KV cache while training forward runs. |
| `rl_remove_kv_cache_during_training` | `false` | Drop KV cache between RL phases to save memory. |
| `rl_reset_cuda_graphs` | `false` | Reset CUDA graphs when switching RL phases. |
| `rl_partial_rollouts` | `false` | Partial sequence rollouts. |
| `rl_inference_logprobs_is_correction` | `false` | Interpret inference logprobs as IS correction term. |
| `rl_importance_sampling_truncation_coef` | `null` | Truncate importance ratios at this value. |
| `rl_calculate_intra_group_similarity` | `false` | Log similarity within GRPO groups. |

---

## 13. Additional specialized parameters

*Source: `trainer_base.yaml` (remaining domains).*

### 13.1 Vision pretraining

| Parameter | Default | Description |
|-----------|---------|-------------|
| `vision_pretraining` | `false` | Enable vision backbone pretraining. |
| `vision_pretraining_type` | `classify` | Objective (`classify`, etc.). |
| `vision_backbone_type` | `vit` | Vision backbone family. |
| `swin_backbone_type` | `tiny` | Swin variant size. |
| `num_classes` | `1000` | Classification classes. |
| `img_h` | `224` | Image height. |
| `img_w` | `224` | Image width. |
| `num_channels` | `3` | Input channels. |
| `patch_dim` | `16` | ViT patch size. |
| `classes_fraction` | `1.0` | Fraction of classes used. |
| `data_per_class_fraction` | `1.0` | Fraction of data per class. |

### 13.2 RETRO

| Parameter | Default | Description |
|-----------|---------|-------------|
| `retro_project_dir` | `null` | RETRO project directory with indices. |
| `retro_add_retriever` | `false` | Add frozen retriever tower. |
| `retro_cyclic_train_iters` | `null` | Cyclic iterator length. |
| `retro_encoder_layers` | `2` | Retriever encoder layers. |
| `retro_encoder_hidden_dropout` | `0.1` | Retriever dropout. |
| `retro_encoder_attention_dropout` | `0.1` | Retriever attention dropout. |
| `retro_num_neighbors` | `2` | Neighbors per query chunk. |
| `retro_num_retrieved_chunks` | `2` | Chunks concatenated per neighbor set. |
| `retro_attention_gate` | `1` | Gating between retrieval and LM. |
| `retro_verify_neighbor_count` | `true` | Assert neighbor counts for debugging. |

### 13.3 DINO self-supervised

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dino_local_img_size` | `96` | Local crop size. |
| `dino_local_crops_number` | `10` | Number of local crops. |
| `dino_head_hidden_size` | `2048` | Projection head width. |
| `dino_bottleneck_size` | `256` | Bottleneck dimension. |
| `dino_freeze_last_layer` | `1` | Freeze last layer epochs. |
| `dino_norm_last_layer` | `false` | Normalize last layer weights. |
| `dino_warmup_teacher_temp` | `0.04` | Teacher temperature warmup start. |
| `dino_teacher_temp` | `0.07` | Teacher temperature. |
| `dino_warmup_teacher_temp_epochs` | `30` | Epochs to warm teacher temperature. |

### 13.4 Biencoder / ICT / retriever utilities

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ict_head_size` | `null` | ICT projection head width. |
| `biencoder_projection_dim` | `0` | Biencoder shared projection dimension. |
| `biencoder_shared_query_context_model` | `false` | Share query/context encoders. |
| `ict_load` | `null` | ICT checkpoint path. |
| `bert_load` | `null` | BERT encoder checkpoint for biencoder. |
| `titles_data_path` | `null` | Titles file for ICT datasets. |
| `query_in_block_prob` | `0.1` | Probability of in-block queries. |
| `use_one_sent_docs` | `false` | Single-sentence pseudo documents. |
| `evidence_data_path` | `null` | Evidence passages for open-domain QA. |
| `retriever_report_topk_accuracies` | `[]` | k values for top-k accuracy logging. |
| `retriever_score_scaling` | `false` | Scale retriever scores. |
| `block_data_path` | `null` | Block JSON data for retrieval. |
| `embedding_path` | `null` | Precomputed embeddings path. |
| `indexer_batch_size` | `128` | Batch size when building ANN index. |
| `indexer_log_interval` | `1000` | Indexer progress log interval. |

### 13.5 Straggler detection

| Parameter | Default | Description |
|-----------|---------|-------------|
| `log_straggler` | `false` | Log straggler diagnostics. |
| `disable_straggler_on_startup` | `false` | Skip straggler detection at startup. |
| `straggler_ctrlr_port` | `65535` | Controller port for straggler service. |
| `straggler_minmax_count` | `1` | Min/max samples for straggler stats. |

### 13.6 Inference-oriented options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `inference_batch_times_seqlen_threshold` | `-1` | Heuristic threshold tying batch and sequence length. |
| `inference_dynamic_batching` | `false` | Dynamic batching for inference server. |
| `inference_dynamic_batching_buffer_size_gb` | `40.0` | GPU buffer budget (GB). |
| `inference_dynamic_batching_buffer_guaranteed_fraction` | `0.2` | Minimum reserved fraction of buffer. |
| `inference_dynamic_batching_buffer_overflow_factor` | `null` | Overflow growth factor. |
| `inference_dynamic_batching_max_requests_override` | `null` | Hard cap on concurrent requests. |
| `inference_dynamic_batching_max_tokens_override` | `null` | Hard cap on tokens in flight. |
| `max_tokens_to_oom` | `12000` | Token limit guard before OOM abort. |
| `output_bert_embeddings` | `false` | Return BERT pooled embeddings. |
| `bert_embedder_type` | `megatron` | `megatron` or `huggingface` embedder. |
| `flash_decode` | `false` | Flash decode kernels for incremental generation. |
| `cuda_graph_impl` | `none` | CUDA (HIP) graph implementation for training: `none`, `local`, `transformer_engine`, or `full_iteration`. See [CUDA graphs](../04-technical-guides/cuda-graphs.md). |
| `cuda_graph_modules` | `[]` | Per-layer capture coverage for `local` / `transformer_engine`: any of `attn`, `mlp`, `moe`, `moe_router`, `moe_preprocess`, `mamba`; empty captures whole layers. Set `cuda_graph_scope: null` when you set this. |
| `cuda_graph_warmup_steps` | `3` | Eager steps before graphs are captured. |
| `enable_cuda_graph` | `false` | Deprecated alias for `cuda_graph_impl: local`. |
| `external_cuda_graph` | `false` | Deprecated alias for `cuda_graph_impl: transformer_engine`. |
| `cuda_graph_scope` | `full` | Deprecated name of `cuda_graph_modules` (`full` = whole layer). Must be `null` when `cuda_graph_modules` is set. |
| `inference_max_requests` | `8` | Max concurrent requests. |
| `inference_max_seq_length` | `2560` | Max prefill + decode tokens per request. |

### 13.7 Fault tolerance package and tooling

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_ft_package` | `false` | NVIDIA fault-tolerance package hooks. |
| `calc_ft_timeouts` | `false` | Auto-calculate FT timeouts. |
| `run_workload_inspector_server` | `false` | Run workload inspector sidecar. |

### 13.8 Heterogeneous layers and process resilience

| Parameter | Default | Description |
|-----------|---------|-------------|
| `heterogeneous_layers_config_path` | `null` | JSON describing variable layer widths/types per layer. |
| `heterogeneous_layers_config_encoded_json` | `null` | Inline base64/JSON blob for heterogeneous layers. |
| `inprocess_restart` | `false` | In-process restart for fault recovery experiments. |

### 13.9 Experimental and rerun controls

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_experimental` | `false` | Gate experimental Megatron features. |
| `error_injection_rate` | `0` | Fraction of iterations with injected errors (testing). |
| `error_injection_type` | `transient_error` | `correct_result`, `transient_error`, or `persistent_error`. |
| `rerun_mode` | `disabled` | `disabled`, `validate_results`, or `report_stats` for rerun harness. |

---

### Related documentation

- Megatron-LM argument definitions: [`megatron/training/arguments.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/arguments.py)
- Primus Megatron presets: `primus/configs/modules/megatron/`
- Primus Megatron model presets: `primus/configs/models/megatron/`
