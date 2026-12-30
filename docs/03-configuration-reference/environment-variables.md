# Environment variables reference

This document catalogs the main environment variables you might encounter when running Primus on AMD GPUs: distributed launchers, Primus runners and CLI, YAML substitution, libraries (NCCL/RCCL, ROCm, PyTorch, JAX), and optional integrations (Hugging Face, WandB, MLflow). It is a practical reference, not a complete list of every variable accepted by upstream libraries.

**Legend**

- **Required**: Must be set for the stated workflow; otherwise the job fails or mis-ranks.
- **Optional**: Has a safe default or is only needed for specific features.
- **Set by**: Typical source (launcher, `runner/helpers/envs/*.sh`, user shell, container host).
- **Used in**: Representative Primus paths; many variables are also read by NVIDIA NCCL, AMD RCCL, PyTorch, or JAX without Primus wrapping them.

---

## 1. PyTorch distributed

Set by `torchrun`, Slurm launchers, or `runner/primus-cli-direct.sh` / `runner/primus-cli-slurm-entry.sh`. Consumed by PyTorch distributed, RCCL, and Primus helpers.

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `MASTER_ADDR` | `localhost` (direct / `base_env.sh`) | User, Slurm entry (`primus-cli-slurm-entry.sh`), or validation fallback (`runner/lib/validation.sh`) | `primus/pretrain.py`, `primus/core/base_module.py`, `primus/core/utils/env.py`, `primus/tools/preflight/network/network_probe.py`, PyTorch rendezvous | Rendezvous hostname or IP for process group initialization. **Required** for multi-node if not using Slurm auto-detection. |
| `MASTER_PORT` | `1234` (direct), `29500` in some Python defaults | Config / CLI / user | Same as `MASTER_ADDR`; `validation.sh` enforces 1024–65535 | TCP port for the store backing `torch.distributed`. |
| `RANK` | `0` if unset in helpers | `torchrun` | `primus/tools/utils.py`, `primus/tools/preflight/global_vars.py`, projection and profiler code | Global rank index. |
| `WORLD_SIZE` | `1` | `torchrun` | Preflight, projection, `primus/core/base_module.py` | Total number of processes. |
| `LOCAL_RANK` | `0` | `torchrun` | `primus/core/base_module.py`, GPU selection in benchmarks and trainers | GPU index on this node. |
| `LOCAL_WORLD_SIZE` | `1` (Python) / `8` in benchmarks default | `torchrun` | `primus/tools/preflight/*.py`, `strided_allgather_bench.py` | Processes (GPUs) per node. |
| `NODE_RANK` | `0` | `primus-cli-direct` / `primus-cli-slurm-entry.sh` | `primus/pretrain.py`, logging in `runner/lib/common.sh` | Zero-based node index in multi-node jobs. |
| `NNODES` | `1` | Direct config (`runner/.primus.yaml`), `primus-cli-slurm-entry.sh` | `primus/pretrain.py`, `primus/core/projection/training_config.py` | Number of nodes in the job. |
| `GPUS_PER_NODE` | `8` | `runner/.primus.yaml` direct section, `primus-cli-slurm-entry.sh`, `validation.sh` | `primus/core/projection/module_profilers/*.py`, training config helpers | GPUs per node for world-size math and binding. |

---

## 2. Primus core

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `PRIMUS_PATCHES` | `""` / `"all"` | User | `primus/core/patches/patch_runner.py` | `"all"` or empty enables all patches; `"none"` disables; comma list enables subset. |
| `PRIMUS_TP_GROUP_TRACE_FIX` | `1` | User | `primus/backends/megatron/patches/tp_group_trace_warning_patches.py` | Skips Megatron's `tp_group is None` deprecation warning while Dynamo traces, which otherwise breaks the graph in every `RowParallelLinear` forward. The other deprecation warnings in `megatron.core.utils` are skipped while tracing too; eager still warns. `0`, `false`, `no` or `off` restores the unpatched shim, for A/B measurement of the breaks; any other value keeps it on. Patch id `megatron.tp_group_trace_warning`. |
| `PRIMUS_LOG_LEVEL` | `INFO` | User; debug paths in `runner/primus-cli-*.sh` set `DEBUG` | `runner/lib/common.sh` | Log verbosity: `DEBUG`, `INFO`, `WARN`, `ERROR`. |
| `PRIMUS_LOG_TIMESTAMP` | `1` | User | `runner/lib/common.sh` | `1` prefixes logs with timestamps; `0` disables. |
| `PRIMUS_LOG_COLOR` | `1` (auto-off if not a TTY) | User; tests may set `0` | `runner/lib/common.sh` | ANSI colors in runner logs. |
| `PRIMUS_VERBOSE_FILELOCK` | `0` | User | `primus/core/utils/logger.py` | `1` keeps the `filelock` library's DEBUG lines (one per 0.05 s poll while a rank waits on a lock, e.g. during a torch extension build), which Primus otherwise hides by raising that logger to INFO. Only `1` is honored; it does not lower a stricter level set elsewhere (MLPerf quiet mode, `PRIMUS_LOG_SUPPRESSION=1`, sets ERROR). `PRIMUS_LOG_LEVEL` and `stderr_sink_level` do not bring the lines back. |
| `PRIMUS_DEBUG` | `0` | User | `runner/helpers/envs/primus-env.sh` | `1` enables `set -x` in the env loader for shell tracing. |
| `PRIMUS_SKIP_VALIDATION` | `0` | User / tests | `runner/helpers/envs/primus-env.sh` | `1` skips `validate_distributed_params` (not recommended). |
| `PRIMUS_EXPECT_IB` | (unset) | User | `primus/tools/preflight/network/network_standard.py` | When `1`, preflight treats InfiniBand as expected for validation. |
| `PRIMUS_CLUSTER` | `amd-aig-poolside` (CLI default) | User | `primus/tools/benchmark/rccl_bench_args.py` | Cluster label for RCCL benchmark tooling. |
| `PRIMUS_GPU_ARCH` | (auto / `"mi300x"` in simulators) | User / CLI | `primus/core/projection/simulation_backends/origami_backend.py`, `sdpa_simulator.py`, `projection.py` CLI | GPU architecture string for performance projection. |
| `PRIMUS_GPU_CLOCK_MHZ` | (unset) | User | Same as `PRIMUS_GPU_ARCH` | Optional clock override for projection. |
| `PRIMUS_OP_MODELS` | `1` | User | `primus/core/projection/op_models/registry.py` | `0`, `false`, `no` or `off` (any case) disables every op model, so the projection uses only its built-in profilers (for A/B comparison). |
| `PRIMUS_OP_MODEL_DIRS` | (unset) | User; op bring-up adds its `<op-out-dir>/op_models` | `primus/core/projection/op_models/registry.py`, `coverage.py` | Extra directories of op-model files (and `acknowledged.yaml`) to load besides `generated/`, separated by commas or `os.pathsep`. Every `*.py` in them is imported. |
| `PRIMUS_OP_COVERAGE` | `1` | User | `primus/core/projection/op_models/coverage.py` | Every projection (performance, memory, the op-model validator) checks the model config for ops it does not price and prints `[Primus:OpCoverage]` lines plus one `PRIMUS_OP_GAP` marker per gap on rank 0. `0`, `false`, `no` or `off` turns the report and the markers off; op bring-up then finds no gaps from projection output. |
| `PRIMUS_OP_LLM_MODEL` | (unset) | User | `primus/agents/projection_agent/bringup.py` | LiteLLM model string (e.g. `anthropic/claude-opus-4-5`) for the op bring-up LLM coder. Read before `LLM_MODEL`; `--op-llm-model` overrides both. |
| `PRIMUS_OP_PR_AUTHOR` | (unset) | User | `primus/agents/projection_agent/cli.py` | `Name <email>` for op bring-up commits (`--op-pr`) when git has no identity configured; default of `--op-pr-author`. |
| `PRIMUS_GPU_DEVICE` | `0` | User | `origami_backend.py` | GPU index for hardware detection in projection. |
| `PRIMUS_GEMM_BACKEND` | (unset) | User | `primus/core/projection/simulation_backends/factory.py` | Selects GEMM simulation backend by name. |
| `PRIMUS_PREFLIGHT_MIN_FREE_MEM_GB` | `1` | User | `primus/tools/preflight/gpu/utils.py` | Minimum free GPU memory (GB) for preflight checks. |
| `PRIMUS_PREFLIGHT_MIN_TFLOPS` | `10.0` | User | `primus/tools/preflight/gpu/utils.py` | Minimum TFLOPS threshold for preflight GEMM checks. |
| `PRIMUS_TURBO_AUTO_TUNE` | (unset) | User / tests | `tests/trainer/test_megatron_trainer.py` (integration) | Enables Turbo auto-tuning in supported Turbo/Megatron test flows; not referenced in core `primus/` Python outside tests. **Optional**. |
| `PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND` | `TURBO` | User; hooks may set `DEEP_EP` | `primus/backends/megatron/patches/args/rocm_arg_validation.py`, `runner/helpers/hooks/05_using_uep.sh` | MoE dispatch/combine backend selector. |
| `PRIMUS_IMAGE_QA_LENGTH_WORKERS` | `8` | User / experiment YAML `env` | `primus/backends/megatron/sft/image_qa_dataset.py` | Data loader workers that encode the rows of an image-QA SFT dataset once to build its length index (read by `sft_image_qa_length_bucket`, cached next to the pack cache, `PRIMUS_PACK_CACHE_DIR`); `0` encodes in the main process. |
| `PRIMUS_CONVERT_RUN_ID` | (unset) | User | `primus/backends/megatron/checkpoint/native_loader_muse_spark.py` (`conversion_run_tag`) | Optional launch id for a multi-node Muse Spark checkpoint conversion. Set one new value per launch, the same on every node (for example `${SLURM_JOB_ID}.${SLURM_STEP_ID}`). With it, the waiting nodes see a failure of node 0 at once, also one that happened before they started waiting. Without it, such a failure is seen after 1800 s. The conversion's markers and records are in the checkpoint directory (`DATA_PATH`), which must be on storage that every node shares. Under `primus-cli container` it reaches the container without any setting: `runner/primus-cli-container.sh` passes every `PRIMUS_*` variable that is set on the host. See [Megatron parameters §11.6](megatron-parameters.md). |

### Fused Adam with in-kernel gradient clipping (Megatron)

These switch on and extend Primus's HIP Adam (patch id `megatron.optimizer.te_fused_adam_clip`), which replaces the
kernel of Transformer Engine's `FusedAdam`. Only the value `1` turns a switch on. The switches below the first one
have no effect without `PRIMUS_FUSED_ADAM_CLIP=1`. Unmet requirements stop the run with an error naming the switch
(`PRIMUS_STATIC_BF16_LOSS_SCALE_CPU` and `PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE` instead keep the usual path where
they do not apply). The log line `[Patch:megatron.optimizer.te_fused_adam_clip] enabled: ...` lists what is active.

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `PRIMUS_FUSED_ADAM_CLIP` | `0` | User / experiment YAML `env` | `primus/backends/megatron/patches/te_patches/fused_adam_clip_patches.py` | `1` keeps Megatron's global gradient norm on the device and applies the clip coefficient inside the Adam kernel, so there is no separate clip pass over the gradients and no host sync for the norm (Megatron then logs no grad norm). Needs Transformer Engine `FusedAdam` (the Triton fused AdamW steps aside with a warning while this patch is installed), FP32 or BF16 gradients and moments, FP32 optimizer parameters (with `use_precision_aware_optimizer` that takes `PRIMUS_FUSED_ADAM_MCORE_MASTER=1`: otherwise TE keeps the FP32 masters as BF16 parameters with int16 remainders, `store_param_remainders`, whose Adam this patch does not replace), and no AMP `GradScaler` (no FP16 loss scaling). |
| `PRIMUS_FUSED_ADAM_BF16_WRITEBACK` | `0` | User / experiment YAML `env` | Same | `1` also writes the updated BF16 model parameters from the Adam kernel, instead of a separate FP32-master to BF16 copy after the step. Needs BF16 model parameters with separate FP32 master parameters (Megatron's own; with `use_precision_aware_optimizer` that takes `PRIMUS_FUSED_ADAM_MCORE_MASTER=1`) and Megatron's distributed optimizer without Megatron-FSDP. |
| `PRIMUS_FUSED_ADAM_BF16_GRAD` | `0` | User / experiment YAML `env` | Same | `1` lets Adam read the BF16 DDP gradient shards directly (TE's decoupled gradients), instead of first copying them into FP32 main gradients. Needs BF16 or FP32 DDP gradients and the distributed optimizer without Megatron-FSDP. |
| `PRIMUS_FUSED_ADAM_MCORE_MASTER` | `0` | User / experiment YAML `env` | Same | `1` keeps Megatron-core's FP32 master shards when `use_precision_aware_optimizer` is set, using precision-aware mode only to select BF16 Adam moments. Needs `use_precision_aware_optimizer` and an FP32 `main_params_dtype`. |
| `PRIMUS_STATIC_BF16_LOSS_SCALE_CPU` | `0` | User / experiment YAML `env` | Same | `1` returns the unscaled loss and a CPU loss scale of 1 when every optimizer is BF16 without a grad scaler, so the loss-scale logging does not sync with the GPU. Other configurations are unchanged. |
| `PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE` | `0` | User / experiment YAML `env` | Same | `1` moves DDP's expert gradient scaling (`expert_dp / dp` with `ddp_average_in_collective`, else `1 / dp`) from a pass over the expert gradient buffers into the Adam kernel's clip multiply. The expert buffers hold unscaled gradients until Adam, and the global gradient norm weights the expert part by the factor, so the update is unchanged. That saves one read and write of every expert gradient per step; with one rank in the expert data-parallel group (e.g. EP equal to the data-parallel size) the scaling pass was all that ran on those buffers before their reduction. Needs Megatron's distributed optimizer (not Megatron-FSDP), with expert and dense parameters in separate optimizers (Megatron's default). |
| `PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE` | `0` | User / experiment YAML `env` | Same | `1` moves the gradient scaling of a per-token loss (`calculate_per_token_loss`: `1 / num_tokens` over every gradient buffer after the backward) into the Adam kernel's clip multiply. `DistributedDataParallel.scale_gradients` only remembers the factor; the chained optimizer step multiplies the global gradient norm by it and Adam applies it with the clip coefficient, so the buffers hold unscaled gradients until Adam and one read and write of every gradient per step is saved. The update differs from the scaled-buffer one by the rounding of one fp32 multiply instead of two. The factor is read on the host (the Adam kernel takes a scalar): the host waits for the backward once per step before it launches the optimizer, so the switch is not for a step captured in a CUDA graph. Where the factor cannot be deferred the gradient buffers are scaled as without the switch: an optimizer that is not a chain of Megatron distributed optimizers over exactly the model chunks that deferred, chunks with different factors, or a step that does not go through the chained optimizer's step. |

---

## 3. Primus YAML substitution

Parsed by `primus/core/config/yaml_loader.py` for patterns `${VAR}` (required) and `${VAR:default}` (optional). Typical experiment YAMLs under `examples/` use these for sweep-friendly overrides.

| Variable | Typical default in YAML | Where set | Where used | Description |
|----------|-------------------------|-----------|------------|-------------|
| `PRIMUS_TEAM` | `"amd"` | User | Resolved before module merge in experiment YAML | Work group / team segment in paths. |
| `PRIMUS_USER` | `"root"` | User | Experiment YAML | User name segment. |
| `PRIMUS_EXP_NAME` | per-example | User | Experiment YAML | Experiment folder name. |
| `PRIMUS_WORKSPACE` | `"./output"` | User | Experiment YAML | Root workspace for artifacts. |
| `PRIMUS_TP` | `1` | User | Megatron example YAMLs | `tensor_model_parallel_size` override. |
| `PRIMUS_PP` | `1` | User | Megatron example YAMLs | `pipeline_model_parallel_size` override. |
| `PRIMUS_EP` | `1` | User | Megatron example YAMLs | `expert_model_parallel_size` override. |
| `PRIMUS_CP` | `1` | User | Megatron example YAMLs (e.g. Mistral Large 4) | `context_parallel_size` override. |
| `PRIMUS_ETP` | `1` | User | Mistral Large 4 example YAMLs | `expert_tensor_parallel_size` override. |
| `PRIMUS_SP` | `true` | User | Mistral Large 4 example YAMLs | `sequence_parallel` override (needed with TP > 1 for MoE training). |
| `PRIMUS_MBS` | `1` | User | Megatron example YAMLs (e.g. Mistral Large 4) | `micro_batch_size` override. |
| `PRIMUS_GBS` | per-recipe | User | Megatron example YAMLs (e.g. Mistral Large 4) | `global_batch_size` override. |
| `PRIMUS_TRAIN_ITERS` | per-recipe | User | Megatron example YAMLs (e.g. Mistral Large 4) | `train_iters` override. |
| `PRIMUS_LR` / `PRIMUS_MIN_LR` / `PRIMUS_LR_WARMUP_ITERS` | per-recipe | User | Mistral Large 4 pretrain YAMLs | `lr`, `min_lr` and `lr_warmup_iters` overrides. |
| `PRIMUS_FREEZE_ROUTED_EXPERTS` | per-recipe | User | Mistral Large 4 SFT YAMLs | `freeze_routed_experts` override: `true` freezes the 128 routed experts (fine-tuning on few GPUs). |
| `PRIMUS_TURBO_ATTENTION` | `true` | User | Mistral Large 4 pretrain YAMLs | `use_turbo_attention` override: `false` saves a checkpoint the SFT recipes (TE attention) can load; Turbo's `core_attention._extra_state` differs from TE's. |
| `PRIMUS_TURBO_DEEPEP` | `false` | User | Megatron MoE example YAMLs (e.g. Mistral Large 4) | `use_turbo_deepep` override: Primus-Turbo DeepEP token dispatch. |
| `PRIMUS_TURBO_DEEPEP_NUM_CU` | `32` | User | Mistral Large 4 example YAMLs | `turbo_deepep_num_cu` override: CUs used by DeepEP (at most 32 at EP >= 16; the EP8 recipe in the header uses 64). |
| `PRIMUS_TURBO_GEMM` | per-SKU | User | Mistral Large 4 SFT YAMLs | `use_turbo_gemm` override: Primus-Turbo's dense GEMM (default `true` on MI355X, `false` on MI300X / MI325X). |
| `PRIMUS_SEQ_LENGTH` | per-model | User | Megatron example YAMLs | Sequence length override. |
| `PRIMUS_MAX_POSITION_EMBEDDINGS` | `4096` or `131072` | User | `examples/megatron/**/*.yaml`, tests | Position embedding cap override. |
| `PRIMUS_GLOBAL_BATCH_SIZE` | per-model | User | Megatron example YAMLs | Global batch override. |
| `PRIMUS_NUM_LAYERS` | per-model | User | Tests and MoE examples | Transformer layer count override. |
| `PRIMUS_MOE_LAYER_FREQ` | MoE patterns | User | MoE examples / tests | MoE layer frequency pattern. |
| `PRIMUS_TOKENIZED_DATA_PATH` | `null` | User | Megatron example YAML interpolation | Existing tokenized training prefix consumed by configs that reference this variable. Unlike `TOKENIZED_*_DATA_PATH`, it does not select where the preparation hook writes generated BookCorpus data. |
| `PRIMUS_MODEL` | per-stack | User | Megatron examples | Model preset stem (e.g. `llama3_8B`). |
| `PRIMUS_VPP` | `null` | User | `tests/trainer/test_megatron_trainer.yaml` | Virtual pipeline stages override. |

---

## 4. NCCL / RCCL

Primus seeds many of these in `runner/helpers/envs/base_env.sh`. RCCL honors NCCL-compatible variables on AMD GPUs. See [NCCL environment](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) and [RCCL environment](https://rocm.docs.amd.com/projects/rccl/en/develop/api-reference/env-variables.html).

| Variable | Default (Primus base) | Where set | Where used | Description |
|----------|------------------------|-----------|------------|-------------|
| `NCCL_DEBUG` | unset | User / `base_env.sh` empty default | Preflight reports, RCCL runtime | Log verbosity: `NONE`, `WARN`, `INFO`, `TRACE`, etc. **Optional** unless debugging comms. |
| `NCCL_SOCKET_IFNAME` | derived from `IP_INTERFACE` | `base_env.sh` | `primus/tools/preflight/network/*.py`, GPU topology helpers | Socket NIC for host networking. |
| `GLOO_SOCKET_IFNAME` | same as NCCL if unset | `base_env.sh` | Preflight | Gloo TCP backend interface. |
| `NCCL_IB_HCA` | auto via `runner/helpers/envs/get_nccl_ib_hca.sh` if empty | `base_env.sh`, container passthrough | Preflight, multi-node tuning | InfiniBand HCAs to use. |
| `NCCL_IB_GID_INDEX` | `3` | `base_env.sh` | RCCL | GID index for IB/RoCE; many sites use `1` for RoCE v2 (override as needed). |
| `NCCL_IB_TC` | (unset) | User | RCCL | InfiniBand traffic class. |
| `NCCL_IB_FIFO_TC` | (unset) | User | RCCL | InfiniBand FIFO traffic class. |
| `NCCL_IB_ROCE_VERSION_NUM` | (unset) | User | RCCL | RoCE version selection. |
| `NCCL_PXN_DISABLE` | `1` | `base_env.sh` | RCCL | Disable PXN (PCIe cross-NIC); set `0` to enable. |
| `NCCL_P2P_NET_CHUNKSIZE` | `524288` | `base_env.sh` | RCCL | P2P network chunk size tuning. |
| `NCCL_PROTO` | (unset) | User | RCCL | Protocol selection (e.g. `Simple`, `LL`, `LL128`). |
| `NCCL_CROSS_NIC` | `0` | `base_env.sh` | RCCL | Cross-NIC communication policy. |
| `NCCL_IB_RETRY_CNT` | (unset) | User | RCCL | IB retry count. |
| `NCCL_IB_TIMEOUT` | (unset) | User | RCCL | IB timeout. |
| `NCCL_NET_GDR_LEVEL` | (unset) | User | Preflight summaries | GPUDirect RDMA level. |
| `NCCL_IB_DISABLE` | `0` | User / env | Preflight | Disable IB; use sockets only. |
| `NCCL_DMABUF_ENABLE` | (unset) | User | RCCL | DMA-BUF registration path. |
| `NCCL_IGNORE_CPU_AFFINITY` | (unset) | User | RCCL | Ignore CPU affinity hints. |
| `NCCL_IB_QPS_PER_CONNECTION` | (unset) | User | RCCL | IB QPs per connection. |
| `NCCL_MAX_P2P_CHANNELS` | (unset) | User | RCCL | Cap P2P channels. |
| `NCCL_GDR_FLUSH_DISABLE` | (unset) | User | RCCL | Disable GDR flush. |
| `NCCL_IB_USE_INLINE` | (unset) | User | RCCL | Inline IB sends. |
| `NCCL_NET_PLUGIN` | (unset) | User | RCCL | Alternate network plugin (e.g. `librccl-anp.so`). |
| `RCCL_MSCCL_ENABLE` | `0` | `base_env.sh` | RCCL | Enable MSCCL algorithms. |
| `RCCL_MSCCLPP_THRESHOLD` | `1GiB` default | `base_env.sh` | RCCL | MSCCL++ message-size threshold. |
| `RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING` | `0` in hooks | `runner/helpers/hooks/03_enable_ainic.sh` | RCCL | Stricter GDR flush memory ordering; relevant for some NIC/GPU combos. |
| `MEGATRON_PARAM_GATHER_BACKEND` | unset | User; `06_enable_sdma_all_gather.sh` forwards it | Megatron Primus patch | Set to `rccl_sdma` to allocate distributed-optimizer parameter buffers from symmetric memory and use the dedicated zero-CTA process group for parameter AllGather. Requires `NCCL_CTA_POLICY` to be unset. |
| `MEGATRON_GRAD_REDUCE_BACKEND` | unset | User; `06_enable_sdma_all_gather.sh` forwards it | Megatron Primus patch | Set to `rccl_sdma` to opt gradient ReduceScatter into the same group. Requires `MEGATRON_PARAM_GATHER_BACKEND=rccl_sdma` and `RCCL_CE_REDUCESCATTER=1`. |
| `RCCL_CE_REDUCESCATTER` | `0` in RCCL | Primus hook sets `1` for the gradient selector | RCCL | Enables CE ReduceScatter, subject to RCCL eligibility checks. |
| `RCCL_FORCE_CE_REDUCESCATTER` | `0` in RCCL | User | RCCL | Bypasses the zero-CTA, registered-user-buffer, and tuned-size gates; useful for staged large-message testing. Still requires `RCCL_CE_REDUCESCATTER=1`. |
| `RCCL_CE_REDUCE_PER_CHUNK` | `0` in RCCL | User | RCCL | Uses a finite reducer after each staged chunk instead of a persistent reduction grid. This mode uses 12 staging slots. |
| `RCCL_CE_REDUCE_MAX_BLOCKS` | `46` in RCCL | User | RCCL | Caps the local CE reduction kernel from 1 through 92 blocks. This affects the reduction phase, not copy-engine scatter movement. |
| `RCCL_CE_AR_STAGING_BYTES` | `268435456` in RCCL | User | RCCL | Per-slot staging capacity shared by CE AllReduce and CE ReduceScatter. Increasing it raises per-rank HBM use. |
| `RCCL_DDA_ENABLE` | `1` in RCCL | User | RCCL | Enables DDA collectives. Keep enabled for the optimized AllGather path; disabling it is mainly useful when a profiler cannot observe DDA operations. |
| `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK` | `0` | `base_env.sh` | PyTorch + RCCL | Tensor allocator hook for NCCL registration. |
| `TORCH_NCCL_HIGH_PRIORITY` | `1` | `base_env.sh` | PyTorch | High-priority NCCL streams. |

---

## 5. ROCm / HSA / HIP

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `HSA_ENABLE_SDMA` | `1` | `base_env.sh` | ROCm runtime | Enable SDMA engines for copies. |
| `HSA_NO_SCRATCH_RECLAIM` | `1` | `base_env.sh`, container passthrough | ROCm runtime; documented for MoE stability | `1` keeps scratch allocated (often used for MoE stability). See [ROCR environment](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/docs-7.1.1/environment_variables.html). |
| `HIP_VISIBLE_DEVICES` | `0..GPUS_PER_NODE-1` | `base_env.sh` | ROCm device visibility | Restricts which GPU indices ROCm exposes. |
| `HIP_MEM_POOL_USE_VM` | (unset); `0` on hosts with amdgpu DRM < 3.64 | `runner/helpers/hooks/05_check_amdgpu_vm_timeline.py`; a user-set value is kept | HIP runtime (`hipMallocAsync` pools) | `0` backs HIP memory pools with plain allocations instead of virtual-memory mappings. ROCm 10.x on amdgpu drivers older than DRM 3.64 otherwise blocks forever in the first pool allocation (e.g. Primus Turbo's MoE permute) ([ROCm/rocm-systems#9820](https://github.com/ROCm/rocm-systems/issues/9820)). |
| `ROCBLAS_DEFAULT_ATOMICS_MODE` | (unset) | User | `primus/backends/megatron/patches/args/rocm_arg_validation.py` | Read for deterministic / accuracy-sensitive GEMM behavior. |
| `TORCH_COMPILE_CACHE_KEY_TAG` | (unset) | `primus/core/patches/triton_bufops_war_patches.py`, on ROCm only | torch.compile caching | Gets `primus-bufops-war-v<N>` appended so graphs compiled before (or under a different version of) the workaround are not reused. An existing value is appended to, not replaced. |

---

## 6. CUDA / PyTorch

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `CUDA_DEVICE_MAX_CONNECTIONS` | `1` | `base_env.sh`; Megatron patches may adjust | `primus/backends/megatron/patches/env_patches.py`, Megatron patches | Limits concurrent CUDA connections; often `1` for TP/PP overlap. |
| `TORCH_COMPILE_DISABLE` | `0` | User | `primus/backends/megatron/patches/args/rocm_arg_validation.py` | Disable `torch.compile` when `1`. |

---

## 7. Transformer engine

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `NVTE_ROCM_ENABLE_MXFP8` | `1` | `base_env.sh` | Transformer Engine on ROCm | Enable MXFP8 paths. |
| `NVTE_CK_USES_BWD_V3` | `1` | `base_env.sh`, container passthrough | TE / CK | Use CK backward v3 kernels. |
| `NVTE_CK_IS_V3_ATOMIC_FP32` | (unset; examples print `0`) | User / container passthrough (`runner/.primus.yaml`) | TE / CK | Atomic FP32 mode for CK v3 backward. |
| `PATCH_TE_FLASH_ATTN` | `0` | `base_env.sh`, container passthrough | `runner/helpers/hooks/01_patch_te_flash_attn_max_version.sh` | Trigger TE flash-attn patch hook when `1`. |

---

## 8. Caches and authentication

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `HF_HOME` | `${DATA_PATH}/huggingface` | `base_env.sh`, `primus/core/utils/env_setup.py`, `primus/pretrain.py` | Hugging Face libraries | Cache for models and datasets. |
| `HF_TOKEN` | (unset) | User, container passthrough | Hugging Face Hub | Auth for gated models. **Required** for private/gated assets. |
| `TORCH_HOME` | under workspace | `primus/core/utils/env_setup.py` | PyTorch Hub | Torch Hub cache root. |
| `TRANSFORMERS_CACHE` | aligned with HF layout | `primus/core/utils/env_setup.py` | `transformers` | Model cache for Transformers. |
| `WANDB_API_KEY` | (unset) | User, container passthrough | Weights & Biases client, Megatron trainer checks | API key for logging. **Required** for Weights & Biases when enabled. |
| `WANDB_PROJECT` | (unset) | User / TorchTitan patch | `primus/backends/torchtitan/patches/wandb_patches.py` | Project name. |
| `WANDB_RUN_NAME` | (unset) | User / patches | Same | Run display name. |
| `WANDB_TEAM` | (unset) | User | TorchTitan metrics (entity) | WandB team/entity. |
| `DATABRICKS_HOST` | (unset) | User | `mlflow` client (via `primus/backends/megatron/training/global_vars.py` MLflow setup) | Required for Databricks-hosted MLflow when MLflow logging is enabled. |
| `DATABRICKS_TOKEN` | (unset) | User | Databricks APIs | Auth token paired with host. |
| `MLFLOW_TRACKING_URI` | (unset) | User | `mlflow` (via Megatron integrations) | MLflow tracking server URI. **Optional** unless using MLflow. |
| `MLFLOW_REGISTRY_URI` | (unset) | User | MLflow | Model registry endpoint. |
| `NLTK_DATA` | (unset) | User | `runner/helpers/hooks/train/pretrain/megatron/preprocess_data.py`, Megatron-LM tools | Punkt and other tokenizer data for preprocessing. |
| `TOKENIZED_DATA_PATH` | per-hook default | User | `runner/helpers/hooks/train/pretrain/megatron/prepare.py` | Final Megatron indexed-data prefix (`.bin`/`.idx` omitted). Used for the whole corpus when validation is not requested and as the validation-flow training fallback. |
| `TOKENIZED_TRAIN_DATA_PATH` | per-hook default | User | `runner/helpers/hooks/train/pretrain/megatron/prepare.py` | Final training prefix when the hook must create a held-out validation split; overrides `TOKENIZED_DATA_PATH`. |
| `TOKENIZED_EVAL_DATA_PATH` | per-hook default | User | `runner/helpers/hooks/train/pretrain/megatron/prepare.py` | Final validation/test prefix generated for a held-out split. |
| `PRIMUS_DATA_PREP_TIMEOUT_SECONDS` | `3600` | User | `runner/helpers/hooks/train/pretrain/megatron/prepare.py` | Maximum time a nonzero node rank waits for rank 0 data preparation. Tokenized prefixes and their completion/failure markers must be on storage shared by all nodes. |
| `PRIMUS_SKIP_PIP` | `0` | User | Backend requirement hooks | `1` skips per-run requirement installation and uses dependencies already present in the image/environment. Backend preparation still runs. |

---

## 9. hipBLASLt tuning

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `PRIMUS_HIPBLASLT_TUNING` | `0` | User | `runner/helpers/hooks/train/pretrain/prepare_experiment.sh` | **Master switch** for the HipBLASLt tuning flow (`1` enables). Must be set before `PRIMUS_HIPBLASLT_TUNING_STAGE` takes effect, and is mutually exclusive with deterministic mode (`PRIMUS_DETERMINISTIC=1`). |
| `PRIMUS_HIPBLASLT_TUNING_STAGE` | `0` | User | `runner/helpers/hooks/train/pretrain/prepare_experiment.sh` | Stages `0` off, `1` dump shapes, `2` offline tune, `3` apply tuned kernels. |
| `HIPBLASLT_TUNING_OVERRIDE_FILE` | (unset) | User / tuning scripts | `runner/helpers/hooks/train/pretrain/prepare_experiment.sh`, `primus/backends/megatron/patches/hipblaslt_tuning_build_patches.py` | Path to tuned-kernel override file for stage `3`. The Megatron backend replaces a gfx1250 file named after another hipBLASLt build by the file of the installed build next to it (`hipblaslt_tuning_match_build`, see [Megatron parameters §11.7](megatron-parameters.md)). |
| `TE_HIPBLASLT_TUNING_RUN_COUNT` | varies | User | `runner/helpers/hooks/train/pretrain/prepare_experiment.sh` | Number of benchmark runs per shape during TE hipBLASLt tuning. |
| `TE_HIPBLASLT_TUNING_ALGO_COUNT` | varies | User | `runner/helpers/hooks/train/pretrain/prepare_experiment.sh` | Transformer Engine hipBLASLt search breadth. |
| `TE_HIPBLASLT_ALGO_SELECTION` | (unset; TE uses the first result) | User | Transformer Engine | Index into hipBLASLt's ranked solution list. TE launches the first entry by default; set `1` to take the second. Needed for Mamba 370M on MI355X, where the top-ranked solution fails at launch — see [Megatron-LM training → Known issues](../02-user-guide/megatron-lm-training.md#known-issues). Not auto-forwarded into containers (the allowlist covers `HIPBLASLT_*`, not `TE_*`), so pass it with `--env`. |
| `TE_HIPBLASLT_TUNING_ALGO_FILE` | (unset) | User | TE + HipBLASLt | Algorithm file for TE tuning flows. |
| `PRIMUS_TE_GEMM_WORKSPACE_MIB` | unset | User / experiment `env:` | `primus/backends/megatron/patches/te_patches/hipblaslt_workspace_patches.py` (patch `megatron.te.hipblaslt_gemm_workspace`, Megatron backend) | Size in MiB of Transformer Engine's hipBLASLt GEMM workspace, for any Megatron-backend model; a larger workspace fixes `HIPBLASLT Error: 6` on large-K / small-N GEMMs. Unset: TE's workspace is not changed. Set: the workspace only grows, to this size (a value at or below TE's current size changes nothing; when TE's size cannot be read, a value below TE's 64 MiB default is not applied). A value that is not a positive whole number is ignored, with a warning. TE sizes its per-stream grouped-GEMM workspaces from the same getter (`cpp_extensions.gemm` in TE 2.21, the rocm/primus images; `module.base` in older TE such as 2.8), so the cost per GPU is the size x (1 + streams), e.g. 512 MiB x 5 = 2.5 GiB with TE 2.x's 4 streams; userbuffers (`tp_comm_overlap`) add more. The size can change which hipBLASLt solution is picked. Leaving `megatron.te.hipblaslt_gemm_workspace` out of `PRIMUS_PATCHES` turns this variable off. GLM-5.3's own patch reads `PRIMUS_TE_GEMM_WORKSPACE_MB` (in MiB) through the same helpers: unset or blank is 512 MiB, a value <= 0 turns its resize off, and a malformed value is warned about and 512 MiB is used. Mistral Large 4 has its own patch, `megatron.mistral_large4.te_gemm_workspace`, which applies this value itself (also when the base patch is left out) only when its routed experts run on TE GEMMs (not on Primus-Turbo's grouped GEMM, the default), with 512 MiB when the variable is unset; a value <= 0 turns it off, and a value below 512 is honoured with a warning, since those GEMMs failed with hipBLASLt error 6 below it: [Megatron parameters §10.8](megatron-parameters.md#108-mistral-large-4-model_type-mistral_large4-modelsmegatronmistral_large4_baseyaml). |
| `TE_HIPBLASLT_TUNING` | (unset) | User | `runner/helpers/hooks/train/pretrain/prepare_experiment.sh` | When set, interacts with deterministic mode and tuning stages (disable conflicting modes per hook comments). |
| `HIPBLASLT_LOG_LEVEL` | (unset) | User | HipBLASLt | Library log level. |
| `HIPBLASLT_LOG_MASK` | (unset) | User | HipBLASLt | Bitmask for log categories. |

---

## 10. Build and rebuild

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `REBUILD_PRIMUS_TURBO` | `0` | User, container passthrough | `runner/helpers/hooks/00_rebuild_primus_turbo.sh` | `1` rebuilds Primus-Turbo on startup. |
| `GPU_ARCHS` | `gfx942;gfx950` | User, container passthrough | `runner/helpers/hooks/00_rebuild_primus_turbo.sh` | Semicolon-separated GPU targets compiled into a Primus-Turbo rebuild. |
| `BUILD_XATTENTION` | `0` | User, container passthrough | `runner/helpers/hooks/07_build_xattention.sh` | `1` builds xAttention for the node's GPU on startup: the checkout at `XATTENTION_ROOT`, or a clone of `XATTENTION_REPO` at `XATTENTION_REF`. A checkout the hook cloned is rebuilt only when its revision, its files, the architecture or the Python/torch build change; any other checkout goes through an incremental build on every launch. Either way a change, committed or not, drops the kernels xAttention compiled at run time (`build/kernels`), so do not change a checkout that a running job uses. |
| `XATTENTION_ROOT` | (unset; `/tmp/primus_xattention` when the hook clones) | User, container passthrough | `runner/helpers/hooks/07_build_xattention.sh`, `primus/backends/megatron/core/extensions/xattention_attention.py` | xAttention checkout that `turbo_attention_backend: xattention` loads its kernels from. In a container it is a path inside the container: mount the checkout (`--volume`), or let the hook clone it. One checkout serves one GPU architecture at a time. |
| `XATTENTION_REPO` | (unset) | User, container passthrough | `runner/helpers/hooks/07_build_xattention.sh` | Git remote that `BUILD_XATTENTION=1` clones into `XATTENTION_ROOT` when no checkout is there; needs `XATTENTION_REF`. Git runs where the hook runs (inside the container, on every node) without prompts, so access must come from a credential helper or SSH key available there, or from a token in the URL. The hook neither prints the URL nor keeps its credentials in the clone, but `primus-cli container` logs forwarded variables with their values and passes them on a command line: with a token, prefer a pre-cloned, mounted `XATTENTION_ROOT`. |
| `XATTENTION_REF` | (unset) | User, container passthrough | `runner/helpers/hooks/07_build_xattention.sh` | Commit, tag or branch of xAttention to build; required with `XATTENTION_REPO`. A full commit hash is reproducible and is not fetched again once present; a tag or branch is fetched on every launch. The hook moves a checkout it cloned to it; it fails rather than move a checkout it did not clone. |
| `XATTENTION_GPU_ARCH` | (detected) | User, container passthrough | `runner/helpers/hooks/07_build_xattention.sh` | xAttention kernel architecture to build, `cdna4` (gfx950) or `cdna5` (gfx1250), when the hook cannot see the GPU. |
| `REBUILD_BNXT` | `0` | User, container passthrough | `runner/helpers/hooks/02_rebuild_bnxt.sh` | `1` rebuilds BNXT driver artifacts when packaged. |
| `USING_AINIC` | (unset) | User | `runner/helpers/hooks/03_enable_ainic.sh` | `1` enables AINIC-oriented networking hooks. |
| `MAX_JOBS` | (unset) | User / tooling | `tools/daily/safe_wrapper.py` | Parallel compile jobs for pip builds. |
| `BACKEND_PATH` | (unset) | User | `primus/pretrain.py`, `primus/core/backend/backend_adapter.py` | Override checkout path for third-party backends (Megatron, TorchTitan, MaxText). |

---

## 11. Container passthrough

`runner/.primus.yaml` lists names forwarded from the host into training containers (`container.options.env`). Primus does not assign values here; it only allowlists keys for `--env` forwarding.

Forwarded keys:

`MASTER_ADDR`, `MASTER_PORT`, `NNODES`, `NODE_RANK`, `GPUS_PER_NODE`, `DOCKER_IMAGE`, `HF_TOKEN`, `WANDB_API_KEY`, `DATABRICKS_TOKEN`, `DATABRICKS_HOST`, `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI`, `MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING`, `ENABLE_NUMA_BINDING`, `REBUILD_PRIMUS_TURBO`, `GPU_ARCHS`, `BUILD_XATTENTION`, `XATTENTION_ROOT`, `XATTENTION_REPO`, `XATTENTION_REF`, `XATTENTION_GPU_ARCH`, `USING_UEP`, `REBUILD_UEP`, `USING_AINIC`, `PATCH_TE_FLASH_ATTN`, `REBUILD_BNXT`, `HSA_NO_SCRATCH_RECLAIM`, `NVTE_CK_USES_BWD_V3`, `GPU_MAX_HW_QUEUES`, `HSA_KERNARG_POOL_SIZE`, `PRIMUS_TURBO_DEEPEP_TIMEOUT`, `NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, `NCCL_IB_GID_INDEX`, `PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32`, `NVTE_CK_IS_V3_ATOMIC_FP32`, `PATH_TO_BNXT_TAR_PACKAGE`, `ANP_HOME_DIR`, `RCCL_HOME_DIR`, `MPI_HOME_DIR`, `DUMP_HLO`, `DUMP_HLO_DIR`, `PRIMUS_DETERMINISTIC`, `PRIMUS_HIPBLASLT_TUNING`, `PRIMUS_HIPBLASLT_TUNING_STAGE`, `TE_HIPBLASLT_TUNING_RUN_COUNT`, `TE_HIPBLASLT_TUNING_ALGO_COUNT`, `HIPBLASLT_LOG_MASK`, `HIPBLASLT_LOG_FILE`, `HIPBLASLT_LOG_LEVEL`, `HIPBLASLT_TUNING_OVERRIDE_FILE`

---

## 12. Slurm

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `SLURM_NNODES` / `SLURM_JOB_NUM_NODES` | job-dependent | Slurm | `primus-cli-slurm-entry.sh` (`NNODES` export), preflight probes | Node count for the allocation. |
| `SLURM_NODEID` | job-dependent | Slurm | Mapped to `NODE_RANK` in `primus-cli-slurm-entry.sh` | Node index. |
| `SLURM_PROCID` | job-dependent | Slurm | Fallback for `NODE_RANK` when `SLURM_NODEID` is unset | Process ID within the Slurm step (entry script). |
| `SLURM_JOB_ID` | job-dependent | Slurm | `primus/tools/preflight/host/host_probe.py` | Job identifier string. |

---

## 13. Debug and pipeline

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `DUMP_PP_DIR` | `output/pp_data` | User | `primus/backends/megatron/megatron_pretrain_trainer.py`, `primus/backends/megatron/patches/pp_dump_data_patches.py` | Directory for pipeline-parallel debug dumps. |
| `DEBUG_SIMULATOR` | `0` | User | `primus/core/projection/performance_projection/simulator.py` | `1` enables verbose projection simulator logging. |
| `RECORD_OFFLOAD_MEMORY_INFO` | `0` | User | `primus/core/pipeline_parallel/handler/offload_handler.py` | Record offload memory stats when `1`. |
| `RECORD_OFFLOAD_MEMORY_INFO_DIR` | `output` | User | `primus/core/pipeline_parallel/scheduler/scheduler.py` | Output directory for offload memory logs. |
| `USE_PINNED_OFFLOAD` | `0` | User | `offload_handler.py` | Use pinned host memory for offload buffers when `1`. |

---

## 14. JAX / XLA (MaxText)

Primus owns these defaults in one place per backend: `primus/backends/<backend>/env_spec.py`. They are applied by the backend adapter before `import jax`. For how to override them from a config, see [Environment and XLA flags](../02-user-guide/environment-and-xla-flags.md).

| Variable | Default | Where set | Where used | Description |
|----------|---------|-----------|------------|-------------|
| `XLA_FLAGS` | managed string (see below) | `primus/backends/maxtext/env_spec.py`; may also be image-baked | JAX / XLA compiler | Space-separated XLA compiler flags. Primus **appends** its managed flags to whatever was inherited, so its values win (XLA honors the last occurrence). Setting this in a config `env:` block takes full ownership and skips the managed defaults. |
| `XLA_FLAGS_APPEND` | (unset) | User (config `env:` or CLI `--env`) | `apply_xla_flags_append` in `primus/core/backend/env_registry.py` | Appended onto `XLA_FLAGS` as the final layer, so it overrides any single managed flag without replacing the rest. Consumed on use. **Preferred override mechanism.** |
| `XLA_GPU_AUTOTUNE_LEVEL` | `3` | User | `primus/backends/maxtext/env_spec.py` | Parameterizes `--xla_gpu_autotune_level` in the managed string. Must be `>= 1`: at `0` XLA picks a default fp8 GEMM kernel that overflows on fine-grained MoE expert einsums, giving NaN loss on fp8 runs. Defaults to `3` because level `4` adds autotuner correctness checks that intermittently abort compilation on the JAX 0.11.1 / ROCm 10.2 images. Set `4` if fp8 MoE runs show NaN loss (plain fp8 on MI355X is not yet verified at `3`). Under `primus-cli container`, pass it with `--env`; a host `export` is not forwarded. |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | `.97` | `env_spec.py` (setdefault) | JAX / XLA allocator | Fraction of GPU memory pre-allocated for JAX. Raised from the JAX default to avoid HSA OOM during multi-node runs. |
| `TF_CPP_MIN_LOG_LEVEL` | `2` | `env_spec.py` (setdefault) | JAX / TF logging | Suppresses benign JAX/MaxText shutdown errors. |
| `DUMP_HLO` | `0` | User | `env_spec.py` → `--xla_dump_to` | `1` enables HLO dumping. Prefer this over adding `--xla_dump_to` by hand. |
| `DUMP_HLO_DIR` | `output/xla_dump_hlo` | User | `env_spec.py` → `--xla_dump_to` | Destination directory when `DUMP_HLO=1`. |
| `JAX_COORDINATOR_IP` | `MASTER_ADDR` | `env_spec.py` when `NNODES > 1` | `jax.distributed.initialize` | Coordinator host. Left unset on single-node runs so MaxText uses the local single-controller path. |
| `JAX_COORDINATOR_PORT` | `MASTER_PORT` (`1234`) | `env_spec.py` when `NNODES > 1` | `jax.distributed.initialize` | Coordinator port. |

**Managed `XLA_FLAGS` for MaxText** (see `_build_xla_flags` for the authoritative string): `--xla_gpu_memory_limit_slop_factor=95`, `--xla_gpu_reduce_scatter_combine_threshold_bytes=8589934592`, `--xla_gpu_all_gather_combine_threshold_bytes=8589934592`, `--xla_gpu_enable_command_buffer=''`, `--xla_gpu_enable_latency_hiding_scheduler=true`, `--xla_gpu_enable_triton_gemm=false`, `--xla_gpu_enable_cublaslt=true`, `--xla_gpu_autotune_level=3`, `--xla_gpu_enable_all_gather_combine_by_dim=false`.

**Note:** The MaxDiffusion backend declares no XLA defaults; its example configs set `XLA_FLAGS` themselves and are used verbatim. MaxText and JAX also read many additional knobs upstream that Primus does not wrap; see the MaxText sources for those.

---

## 15. SpecForge (ROCm overlay)

SpecForge env, YAML, and CLI live in the [SpecForge configuration reference](../04-technical-guides/specforge/configuration.md). That page lists Primus-owned names (`RUN_ID`, `CONSUMER_STATE_DIR`, `PRIMUS_SPECFORGE_*`, …) and points SpecForge Hydra keys at the SpecForge AMD ROCm tutorial.
