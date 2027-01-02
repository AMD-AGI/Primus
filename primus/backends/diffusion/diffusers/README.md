# Diffusers path (`model.impl: diffusers`)

A diffusers-based training path next to the native diffusion backend. The native path
(including the MLPerf Flux recipe) is untouched and stays the default: its code never reaches this path's install. Its Python
environment is not kept apart, though: a `model.impl: diffusers` run installs the pinned diffusers, transformers and peft into the
running container (see `docs/04-technical-guides/diffusion-models/diffusers/dependencies.md`), and a native run later in the
same container finds them there.

* Inside this package `import diffusers` is still the external library: only the full path
  `primus.backends.diffusion.diffusers` names this package (`tests/.../test_library_not_shadowed.py` guards it).
  Hazard: do not run Python with the working directory `primus/backends/diffusion/`, where `import diffusers` finds this
  package instead of the library (the guard test pins it). Run from the repository root.
* Pinned environment: `requirements.txt`. The diffusion prepare hook installs diffusers, transformers and peft from it, only for
  this impl (`pip install --no-deps -c requirements.txt`). It never installs torchao: it stops with a message when the image's
  torchao is older than the pin. `PRIMUS_SKIP_PIP=1` skips the install and that check, but not the check in a fresh process
  that follows: an installed package that misses its pin (an old torchao, say) still stops the run.
* Image: every released `rocm/primus` image (v26.8 to v26.11) ships torchao 0.15, below the pin, so a `model.impl: diffusers`
  run on any of them stops at that check, before anything is installed. The image that passes is one built from
  `.github/workflows/docker/Dockerfile`: it builds torchao from source for ROCm and installs the pinned diffusers, torchao and
  peft on top of the base image (see `docs/04-technical-guides/diffusion-models/diffusers/dependencies.md`).
* Everything is imported through registries and protocols, so a package never edits another one.

## Configuration: what each section does

Every key of a YAML is either read by something, rejected with an error, or (once on rank 0, for the sampler section) warned
about. Option combinations that would drop a setting are errors too (`weighting` with `dpo`, `rejected_path` without a pair
source, `ring_degree > 1` with FP8 or torch SDPA attention). There are no environment variables.

**Public sections** (`args.py`, `PUBLIC_KEYS`). `finalize()` checks the structure (mappings, removed sections, TP/PP/EP keys);
`DiffusersTrainer.setup()` checks the keys after `components.load_all()`, so a component's own keys are known (an unknown key
raises with a did-you-mean hint and the accepted list):

| Section | Keys |
|---|---|
| `training` | `steps`, `gradient_accumulation_steps`, `output_dir`, `save_steps`, `seed` |
| `data` | `source`, `path`, `rejected_path` (`preference_pairs` only) |
| `parallelism` | `dp_replicate` (HSDP groups), `sp_size` (context-parallel degree), `ring_degree` (ring part of `sp_size`, default 1), `tp_size` (tensor-parallel degree, default 1; TP 2 is supported for Wan 2.2 A14B (loss-curve check) and verified in fp32 for Flux (step-1 gradients and the optimizer path, not training steps) and Qwen-Image (step-1 gradients on synthetic input, not training steps or real data), in the configurations listed under "Support levels" in `docs/04-technical-guides/diffusion-models/diffusers/tensor_parallel.md`, every other use is experimental), `tp_sequence_parallel` (opt-in sequence parallelism over the TP group, default false, Wan only; not the context-parallel degree), `pp_size` (pipeline-parallel degree, default 1; experimental, GPU validation pending, see `docs/04-technical-guides/diffusion-models/diffusers/pipeline_parallel.md`; stages are cut by `primus_diffusion_pp.{schedule, split, stage_metadata, first_stage_blocks, last_stage_blocks, balance, prologue_cost, epilogue_cost, build, virtual_stages}` (`virtual_stages: 2` puts two chunks on each rank and runs torch's interleaved 1F1B), micro-batches are `training.gradient_accumulation_steps`), `ep_size` (expert-parallel degree, default 1; experimental, see `docs/04-technical-guides/diffusion-models/diffusers/expert_parallel.md`) |
| `optimizer` | `lr`, `weight_decay`, `betas`, `eps`, `max_grad_norm` (a positive number clips to that norm; `null` turns clipping off; zero or a negative number is refused at setup), `impl` (`torch` default: `torch.optim.AdamW`; `local_shard`: fused AdamW run on each FSDP2 shard's local tensor, a port of native `LocalShardAdamW`, same `state_dict`; `fused`: `AdamW(fused=True)` on plain tensors; `auto`: `local_shard` when every parameter is a Shard/Replicate DTensor, else `fused`, else `torch` with the reason logged; the impl is re-applied after a checkpoint load, so a resume under the other impl runs the configured one) |
| `lr_scheduler` | `type` (`constant` default, or `linear_warmup`), `warmup_steps` (a positive value needs `type: linear_warmup`; with `constant` it is refused at setup) |
| `checkpoint` | `resume` |

* Context parallelism is configured in one place: `parallelism.sp_size` is the total degree, `parallelism.ring_degree` the ring part
  (Ulysses degree = `sp_size / ring_degree`). `primus_diffusion_attention.cp_ulysses_degree` / `cp_ring_degree` do not exist (use the
  two keys above); they fail validation as unknown keys.
* TP is `parallelism.tp_size` and its opt-in
  `parallelism.tp_sequence_parallel` (experimental outside the supported Wan 2.2 A14B configuration listed under "Support levels" of the TP guide; compile under TP is the other opt-in), PP is `parallelism.pp_size` only (experimental, opt-in, no
  interleaved schedules) and EP is `parallelism.ep_size` only (experimental, opt-in; see
  `docs/04-technical-guides/diffusion-models/diffusers/expert_parallel.md`); other tensor- and pipeline-parallel keys raise.
* `runtime` and `metrics` top-level sections were never read and are rejected; use `primus_diffusion_resilience.*` and
  `primus_diffusion_metrics.*`.
* A component that reads a new public key declares it at import with `args.declare_public_keys(section, key)` (a data source
  reading `data.<key>`, say); no edit of `args.py` is needed.

**`primus_diffusion_<area>` sections** (declared by their owner; `options.validate()` fails on an unknown key):

| Section | Consumer in a trainer run |
|---|---|
| `attention`, `precision`, `parallel`, `lora`, `resilience`, `metrics`, `data` | build hooks, engine, callbacks, data sources: read at setup / train begin |
| `objective` | the trainer: `name` (`flow_matching` default, `dpo`), timestep and weighting options |
| `dpo` | the `dpo` objective; setting it with another objective is an error |
| `perf` | the perf-safe defaults, one switch: `policy: performance | conservative` (see "Performance policy" below); `fold_grad_clip` (override), `sync_free` (the sync-free loop, see "Sync-free loop" below), `sync_census` (`off | count | warn | error`) |
| `parallel` (FSDP policy) | `activation_checkpointing`, `reshard_after_forward` (true), `bf16_all_gather` (false | `blocks` | true: `blocks` gathers the wrap units in bf16 and keeps the root fp32, true gathers every unit in bf16); `reduce_dtype` (`float32` default or `bfloat16`), `param_dtype` (`float32` default: fp32 master weights under bf16 autocast, bit for bit as before; `bfloat16`: parameters, gradients and AdamW state in bf16 and no autocast, as the AutoModel recipes with `torch_dtype == compute_dtype`; the clip fold then pins off because the gradients are not fp32; throughput / parity setting, not for convergence runs), `reshard_root_after_forward` (unset: same as `reshard_after_forward`), `no_reshard_units` (indices, -1 = the last, into the model's `fsdp_wrap_units()` kept unsharded after forward). `keep_self_attention_outputs` / `keep_ffn_up_outputs` (false; need `activation_checkpointing`; selective checkpointing that saves each self-attention output / each FFN up-projection output and recomputes the rest, gradients bitwise equal to full AC; `keep_ffn_up_outputs` is Wan only and is accepted with `primus_diffusion_compile` (that pair has run on MI355X GPUs on this backend: kept counts, and loss and gradient norm within twice the run-to-run spread of compiled runs without the key; with LoRA, a keep key and compile make the compile hook pass Inductor `inplace_buffers: false` and `allow_buffer_reuse: false` for every block, because Inductor otherwise overwrote a kept output of block 0 before the backward read it and the gradients came out wrong with no error, and a compile `mode` is refused with that combination, see `kept-turbo-ops.md`); `keep_qkv_outputs` (false; Wan only; the same for each block's self-attention `to_q` / `to_k` / `to_v`, three outputs per block, or one `to_qkv` output with `primus_diffusion_wan.fused_qkv`; with LoRA under `primus_diffusion_compile` it gets the same two Inductor options and the same compile `mode` refusal, see `kept-turbo-ops.md`; refused with `sp_size > 1`, `tp_size > 1` or `pp_size > 1`); the Wan option `primus_diffusion_wan.ffn_down_fused` (false; Primus-Turbo >= v0.8.0, needs `activation_checkpointing`, refused with `sp_size > 1`) keeps the fused FFN-down output, see `kept-turbo-ops.md`; setting either without `activation_checkpointing` is refused at setup. Rank 0 logs the block count and, at the first backward, how many self-attention / FFN-up outputs the first forward kept (0 for an enabled kind: nothing matched). Caveats: `keep_self_attention_outputs` with `primus_diffusion_compile` is accepted and has run on a GPU, as a compiled kept count and as one of the keys of `wan2.2_t2v_a14b_diffusers-automodel-parity-480p29f-pretrain.yaml` (which enables it with `keep_ffn_up_outputs`, `keep_qkv_outputs` and `ffn_down_fused` through its `performance` policy; a short run of that preset kept the expected counts with finite loss and gradient norm), but its loss has not been compared with the eager run; only the attention ops in `selective_ac.ATTENTION_FORWARD_OPS` are kept, so under context parallelism (`sp_size > 1`, USP kernels) nothing may be kept, silently; a call Turbo cannot serve (mask, dropout, grouped-query heads, an unsupported dtype) runs on torch SDPA, and only a call SDPA cannot express (`return_lse`, a sliding window, a ring context-parallel call) keeps diffusers' FLASH function, which needs the `flash_attn` package; GPU gradients are not bitwise equal to full AC (the Turbo backward is non-deterministic), compare to a tolerance). `activation_checkpointing_skip_last_blocks` (int, default 0, 0 <= N <= number of blocks; with `activation_checkpointing`, the last N blocks get no checkpoint wrapper: no recompute for them, about one block's worth of activation memory more per block (the size depends on the model and the micro-batch); they stay FSDP-wrapped under FSDP and are compiled when compile is on (compile is pinned off under `ddp` / `zero1` and under a quantized linear / fp8 attention backend other than a pure `mxfp6` linear); ignored, with a rank-0 warning, without `activation_checkpointing`; rank 0 logs `AC: N of M blocks run without checkpointing`). Defaults leave the FSDP calls unchanged; the five FSDP-only options `reshard_after_forward`, `bf16_all_gather`, `reduce_dtype`, `reshard_root_after_forward` and `no_reshard_units` are ignored, with a warning when set explicitly, where FSDP is not applied: a single process, or `sharding: ddp` / `zero1` / `zero1_flat` (`ddp` and `zero1` read `reduce_dtype`, see below, and do not warn about it when DDP is applied; in a single process they do; `zero1_flat` reads `reduce_dtype` (bfloat16 or unset) and the two copy-engine options `all_gather_backend` and `sdma_modules` of the next rows, and does not warn about them when it builds its flat buckets, which needs a device mesh: in a single process it warns about all three; the two copy-engine options also get the warning in a single process under the other layouts and are refused under `ddp` / `zero1`) |
| `parallel.sharding` | `zero3` (default: FSDP2 as always) \| `zero2` (FSDP2 without reshard after forward on every unit and the root; an explicit `reshard_after_forward: true` / `reshard_root_after_forward: true` is refused) \| `zero1` (DDP plus `ZeroRedundancyOptimizer`: optimizer state partitioned, weights and gradients replicated; checkpoint = consolidated state written by rank 0 synchronously, so `resilience.async_checkpoint: true` is refused; the clip is not folded and sync-free is pinned off; a resume loads the whole consolidated state (weights plus full Adam state) into host RAM on every rank) \| `ddp` (`DistributedDataParallel` over the data-parallel group, plain tensors, replicated optimizer; `optimizer.impl: local_shard` is refused) \| `zero1_flat` (pure PyTorch, Megatron-style: the bf16 weights are views of flat per-bucket buffers on every rank, the bf16 gradients are copied into flat buckets in the backward and reduce-scattered per bucket (strict bucket order, bf16 reduce), the fp32 master weights and the Adam state are sharded 1/DP, and the post-step all-gather per bucket is overlapped with the next forward (a forward-pre-hook on each wrap unit waits for it); no per-parameter copies, so the FSDP2 copy-in / copy-out kernels are gone. Per-block compile stays on (the units' `forward` is compiled, the hooks stay eager); `zero1_flat` does not block the sync-free loop, which the performance policy keeps off while compile is on, so it takes an explicit `sync_free: true` as under `zero3`; the clip is folded into the fused optimizer as for `zero3`. Needs `param_dtype: float32` (the default; an explicit `reduce_dtype` other than `bfloat16` is refused: the reduce is always bf16) and `optimizer.impl` `torch` / `fused` / `auto` (`local_shard` is refused); `parallelism.dp_replicate > 1`, `cp > 1`, `tp_size`, `pp_size` or `ep_size` > 1 (read by name; refused at setup, so a run that sets one fails there, not in the first step), LoRA, an engine `sampler=`, `add_frozen_role(None)` (it copies the policy; a module passed in is fine), `engine.to()` and the `dpo` objective are refused; code that reads or traces a weight outside the owning module's forward, where the all-gather wait sits, is not supported. `primus_diffusion_precision.mxfp6_prequant_gather: true` with `zero1_flat` gathers the weights as packed MXFP6 GEMM operands (the key's own recipe rules apply, see its section; the layout and the extra refusals are in the paragraph after the key's description). `parallel.flat_bucket_size_mb` (256) sets the bucket cap; a wrap unit is never split. A trainable parameter that gets no gradient in a step is handled (its view is zeroed), but its bucket never completes in the backward, so that bucket's reduce-scatter and those of every later bucket start when the backward ends instead of overlapping it; rank 0 logs the first such parameter once per run. A model that declares parameters without a gradient (`grad_free_prefixes()`: Qwen-Image's last-block text stream) is refused at build instead: the zeroed view gives such a parameter a zero gradient, and the optimizer's weight decay moves it every step (`zero3`, `zero2`, `zero1` and `ddp` leave it unchanged). A parameter whose gradient is exactly zero but not missing (it is in the graph) is not refused: it gets its gradient in the backward like any other, its bucket completes there, and weight decay shrinks it by `1 - lr * weight_decay` per step, as under `zero3`, `zero2`, `zero1` and `ddp`. `parallel.flat_small_grad_bytes` (default 0 = off; needs `zero1_flat`, refused with any other sharding) holds the gradient of every parameter whose bucket view is under that many bytes until its bucket is complete and copies the held ones in with one `torch._foreach_copy_` (one `torch._foreach_add_` for the parameters that accumulate in a last micro-batch after a `no_sync` one) just before the bucket's reduce-scatter, instead of one copy kernel per parameter; a `no_sync` micro-batch keeps the per-parameter copy; the bucket contents are bit for bit the same. `parallel.flat_fused_wgrad` (default false; needs `zero1_flat`, refused with any other sharding) has Primus-Turbo's ops write the weight gradients of the MXFP6 linears (`Float6Linear`, `mlp_fp6`, `mlp_proj_fp6`: `fuse_bgrad_accum_pattern="megatron"`, `wgrad_overwrite=True`, `bgrad_into_main_grad=False`) and of the 76 bf16 adaLN modulation linears (swapped to `MainGradLinear` by the build hook `flux_main_grad_linear`, order 280; Turbo's `linear_main_grad`) straight into their views of the bucket's gradient buffer (`weight.main_grad`, `grad_added_to_main_grad` static), so the backward has no copy kernel for them; biases and every other weight keep the normal path (`flat_small_grad_bytes` batches the small ones). The ops overwrite, so `gradient_accumulation_steps > 1` (`no_sync`) is refused, as are a Primus-Turbo without the `main_grad` ops (signature probe), a Parameter reachable from two modules, a weight that is not a trainable flat parameter, `compile.mode` values that capture CUDA graphs (`reduce-overhead`, `max-autotune`), a `compile.backend` other than `inductor` / `eager` (AOTAutograd without Inductor's reinplace pass would run the ops on a clone of the buffer) and a backward captured in a CUDA graph. `zero_grad` tells Turbo's `core.grad_ownership` which views the ops will overwrite and each reduce-scatter is preceded by `validate_overwritten`, so a store that did not happen raises instead of reducing last step's gradient. A weight that one module uses twice in a step is not detected (the second store would erase the first gradient). The CPU tests (fake ops with Turbo's schemas) compare the gradient buffers, the reduce-scatter outputs, the masters and the weights with the copy-in path bit for bit; with Turbo's own kernels the two paths are compared on a GPU. `all_gather_backend: rccl_sdma` with `sdma_modules` moves the all-gather of the buckets under those prefixes to the GPU copy engines (next row). The build ends with one all-gather of the rounded masters, so the resident bf16 weights of every rank match the masters whatever each rank's initialisation was. Gradient accumulation (`gradient_accumulation_steps > 1`) accumulates in the bf16 gradient buckets and reduce-scatters once per step on the last micro-batch (FSDP2's default `reduce_dtype` accumulates in fp32; the MLPerf Flux recipe uses `gradient_accumulation_steps: 1`). Checkpoint: DCP, every rank writes its own master / Adam shard; a resume needs the same DP size and bucket layout (checked); the bf16 weights are rebuilt from the masters. `final/` and the export (`save_pretrained`, `get_per_tensor_param`) write the resident **bf16** weights, not the fp32 masters (`export.dtype: float32` only upcasts them); they wait for the last step's all-gathers first). `ddp` / `zero1` hold a full replica per rank (small models), are refused with `parallelism.dp_replicate > 1` and `sp_size > 1`, keep compile pinned off (an explicit `compile.enable: true` is refused), pin sync-free off (an explicit `perf.sync_free: true` is refused), are refused with the `dpo` objective and with an engine `sampler=` (RL: several forwards with gradient before one backward fail through DDP), warn on rank 0 when the parameters alone exceed 50 % of the device memory (CUDA only; a lower bound) and reduce gradients once per optimizer step under gradient accumulation (`no_sync` on the non-final micro-batches). The DDP, flat-bucket and FSDP hooks (all order 400) are mutually exclusive. DDP hygiene (YAML only, no env vars): `gradient_as_bucket_view=True` always (one gradient copy less), `ZeroRedundancyOptimizer(parameters_as_bucket_view=True)` under `zero1` (refused with mixed trainable dtypes), `parallel.ddp_bucket_cap_mb` (positive MiB; unset = not passed to DDP, so torch's own default and its small first bucket stay; checked at setup for every sharding; ignored with a rank-0 warning when DDP is not applied), and `parallel.reduce_dtype: bfloat16` also applies to `ddp` / `zero1` through torch's `bf16_compress_hook` (the key was ignored under `ddp` / `zero1` before; rank 0 logs the hook; the gradient all-reduce moves bf16, the optimizer still sees fp32 gradients; rounding differs from the fp32 reduce, so losses are close, not bit-equal; with no device mesh, a single process, the key is ignored with a rank-0 warning). CPU evidence for `ddp` / `zero1`: 2-process gloo fp32 equals the single-process run, and the hygiene defaults are bit-equal to the previous DDP. CPU evidence for `zero1_flat` (`tests/unit_tests/backends/diffusion/diffusers/distributed/test_flat_cpu.py`, 2 and 4 gloo processes): the fp32 masters equal a single-process AdamW on the same reduced gradients, the gradients equal `zero3`'s within bf16 reduce-order noise, a DCP checkpoint resumes bit for bit, per-block compile has no graph break. GPU evidence for `ddp` / `zero1`: at an earlier head of this branch, `ddp` and `zero1`, each with and without `reduce_dtype: bfloat16`, trained 10 steps on 2 GPUs with moving losses, and the `zero1` loss was compared with the `ddp` loss per step, not bit for bit. Not run on a GPU: the current head, more than 2 GPUs, and a check whether the fixed bucket views (`gradient_as_bucket_view`, `parameters_as_bucket_view`) ever need turning off |
| `parallel.all_gather_backend`, `parallel.sdma_modules` | `all_gather_backend`: `nccl` (default: the FSDP2 parameter all-gather runs as an RCCL kernel) \| `rccl_sdma` (the wrap units named by `sdma_modules` gather on the GPU copy engines: RCCL's zero-CTA all-gather over symmetric memory on a twin of each FSDP group, so the gather takes no CUs from the GEMMs and quantize kernels; the same bytes move, no value changes). `sdma_modules`: module-path prefixes under the model (a list or a comma-separated string, e.g. `[single_transformer_blocks]` for Flux's 38 single-stream blocks); required with `rccl_sdma`, refused without it; a prefix that matches no wrap unit, a unit with more than one FSDP parameter group, a torch without `SymmMemAllGather` / `NCCL_CTA_POLICY_ZERO` / `set_custom_all_gather`, and `sharding: ddp` / `zero1` are refused at setup. The root and the units not named keep the kernel gather; the reduce-scatter is unchanged. Mirrors the native trainer's `FSDP_ALL_GATHER_BACKEND=rccl_sdma` / `FSDP_SDMA_MODULES` / `FSDP_ALL_GATHER_IMPL=symm` (this package may not import it, so `distributed/sdma_all_gather.py` carries the small group / attach logic). RCCL's own runtime settings are not read by the package: the launch command sets `FSDP_ALL_GATHER_BACKEND=rccl_sdma` for the launcher hook `runner/helpers/hooks/06_enable_sdma_all_gather.sh` (it exports `NCCL_CUMEM_ENABLE=1`, `NCCL_LOCAL_REGISTER=0`, `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=true`, `NCCL_CTA_POLICY=2` and builds the `LD_PRELOAD` interposer with gcc; needs Linux >= 6.8) and `NCCL_CROSS_NIC=2 NCCL_SYM_GIN_KERNELS_ENABLE=0 NCCL_DMABUF_ENABLE=1 NCCL_HIER_CE_COLL_NUM_CTX=1`. The two halves are not checked against each other (the package checks the torch symbols and reads no environment variable); set both or neither. With the YAML keys on and `FSDP_ALL_GATHER_BACKEND` unset, the twin group still carries the zero-CTA policy in its own options, but cuMem, the allocator hook, the interposer and the process-wide policy are not set; what the first gather does then (an error at the first rendezvous, or a gather that is not on the copy engines) was run on 2 GPUs at an earlier head of this branch: no error was raised, the attach line was logged and 8 steps ran with a finite loss and gradient norm; whether the gather used the copy engines was not checked. With the variable set and the YAML keys off, `NCCL_CTA_POLICY=2` is exported for the whole process, so every NCCL group of the run takes it, while no unit takes the copy-engine path. Rank 0 logs `FSDP2/SDMA: copy-engine all-gather (symm) attached to N modules`. With `sharding: zero1_flat` the backend takes the flat buckets instead of wrap units: a bucket is selected when every parameter in it lies under a prefix; the selected buckets' bf16 `param_buf` is allocated from torch's symmetric-memory pool at build (one rendezvous each, on the zero-CTA twin of the data-parallel group) and their post-step all-gather runs on the copy engines, while every bucket gathers in place (the rank's chunk of `param_buf` is the input and `shard_buf` is only the reduce-scatter output) and the unselected ones keep the RCCL kernel (the copy-engine gathers are launched in one high-priority side stream that the compute stream waits for with an event; launched from the compute stream they serialise with the compute queued behind them); the same bytes move, no value changes. A prefix that matches no bucket, a bucket that mixes selected and other parameters (lower `parallel.flat_bucket_size_mb`), and `rccl_sdma` without `sdma_modules` (or the reverse) are refused; rank 0 logs `zero1_flat/SDMA: copy-engine all-gather (symm) attached to N of M buckets`. CPU evidence: gloo with a fake symmetric pool, the in-place path is bit-equal to the out-of-place one over three steps. Default off |
| `parallel.flat_optimizer` | `stock` (default) \| `overlap` \| `fused`; needs `sharding: zero1_flat` (refused with any other sharding, and in a run without flat buckets) and `optimizer.impl` `auto` / `fused` (the foreach AdamW is refused). `stock`: one `AdamW(fused=True)` step over all buckets, then a step post hook casts each master to bf16 and launches that bucket's all-gather, so the first gather starts after the last Adam kernel. `overlap`: `FlatAdamW` (`distributed/flat_optim.py`, a `torch.optim.AdamW` subclass) walks the buckets in forward-need order (the last bucket first) and per bucket runs torch's fused AdamW kernel on that bucket's master and then casts and launches its all-gather at once, so the gathers overlap the remaining Adam kernels; same arithmetic per element, so masters, both Adam moments, the Adam step and `param_buf` are bit-equal to `stock`. `fused`: per bucket Primus-Turbo's `flat_adamw_` reads the bucket's bf16 gradient shard (the reduce-scatter output), applies the folded clip (`grad_scale`) and `found_inf`, steps the master and both moments and writes the bf16 weights straight into the rank's chunk of `param_buf` in one pass; then the all-gather alone. No fp32 gradient shard is allocated (`grad32` is dropped: about 4 bytes per shard element, about 5.6 GiB per rank for a 12 B model over 8 ranks), the gradient norm is `vector_norm` of the bf16 store accumulated in fp32 (the same value, not necessarily the same bits as the norm of an fp32 copy), every bucket gathers in place, and the clip must be folded (`perf.fold_grad_clip: true`, the `performance` policy's default; a finite `optimizer.max_grad_norm` without it is refused). Turbo's op is probed by signature at build (`flat_adamw_(master_fp32, exp_avg, exp_avg_sq, grad_bf16, out_bf16, step, lr, beta1, beta2, eps, weight_decay, grad_scale, found_inf)`); a Turbo without it is refused. `grad_scale` and `found_inf` are the engine's (`_step_on_device`), the param-group hyper-parameters and the state keys are `AdamW(fused=True)`'s, so `state_dict` and the DCP checkpoint load between `stock`, `overlap` and `fused` in both directions. CPU evidence: 2-process gloo, `overlap` is bit-equal to `stock` for three steps with the clip folded and explicit, without a clip and with a dropped step (also with the fake symmetric pool), `fused` with a torch stand-in for the op likewise, checkpoints load between every pair of modes and the next step is bit-equal. Default off |
| `compile` | per-block `torch.compile`, default off: `enable`, `strategy` (`per_block` only), `backend` (`inductor`), `mode` (unset = default; the native MLPerf recipe uses `max-autotune-no-cudagraphs`), `fullgraph` (true; a model with MoE layers compiles with `false`, and an explicit `true` is refused for it), `dynamic` (false), `options` (unset; a mapping of Inductor config names to scalar values passed as `torch.compile(options=...)`, e.g. `{combo_kernels: true}`; every unit gets it; refused with a `mode` other than `default` (torch accepts a mode or options, not both) and with a backend other than `inductor`; an empty mapping leaves the call exactly as it was; Inductor itself refuses an unknown name or a value of the wrong type at the compile call). Two model-build hooks: `compile_prepare` (order 290, before activation checkpointing and FSDP wrap the blocks) runs the model's `prepare_for_compile()`, and `compile` (order 500, after FSDP) calls `nn.Module.compile` on every `fsdp_wrap_units()` block, as native does. **Recompile budget**: each block class is its own compile unit with its own cache of `torch._dynamo.config.recompile_limit` (default 8) entries (a Flux model has two: the double-block and the single-block class), so the budget is per block class, not shared. Every distinct input shape, stride layout and grad mode (train / eval) is one entry. At the limit, `fullgraph: true` (default) raises `FailOnRecompileLimitHit` and there is no eager fallback; only `fullgraph: false` falls back to eager silently. Flux's single blocks are switched to a variant with contiguous outputs when compile is on (stock diffusers returns slices of the joint tensor, which would be a second stride-keyed entry per mode); the tiny-Flux CPU count is 2 graphs per mode (6 for train, eval batch 2, eval tail 1), also under activation checkpointing and FSDP2; the swap raises if a block cannot be swapped. The hook logs a one-time warning; check `TORCH_LOGS=recompiles`. There is no option to raise the limit. `primus_diffusion_compile.enable` is refused with context parallelism (`parallelism.sp_size > 1`): not validated yet (the root cause of the compile problems is to be investigated, not worked around). Run on 8 GPUs under `fullgraph`: compile with the Turbo MXFP6 linears (`linear: mxfp6`). With pipeline parallelism (`parallelism.pp_size > 1`) it is accepted (CPU-tested on the tiny Wan with `1f1b`, `gpipe`, the interleaved 1F1B and `dualpipev`, and on the tiny Nucleus with `dualpipev` and `zbv` only; tiny-model GPU smokes validated locally on an AMD GPU container; real sizes pending; a step-time check on a reduced token-choice Nucleus under pipeline parallelism, with `dualpipev` and `defer_wgrad` and with the interleaved 1F1B, on one AMD GPU node found compile faster than eager on both) for `schedule: 1f1b`, `gpipe`, the interleaved 1F1B (`virtual_stages: 2`), `dualpipev` and `zbv` with `primus_diffusion_pp.defer_wgrad: true`, and refused for `zbv` without `defer_wgrad` (its W steps would be empty), `primus_diffusion_pp.stage_metadata: dynamic`, the slice run, a CUDA-graph `mode` (`reduce-overhead`, `max-autotune`) and `backend: cudagraphs`; the stage-metadata dry run runs eagerly and rank 0 logs the dynamo graph counts after steps 1 and 2 (see `docs/04-technical-guides/diffusion-models/diffusers/pipeline_parallel.md`). The performance policy turns it on by default under pipeline parallelism for `schedule: 1f1b` (one chunk or interleaved) and `dualpipev` with `defer_wgrad: true`; `gpipe`, `zbv` and `dualpipev` without `defer_wgrad` stay opt-in. A model with MoE layers (Nucleus: either router, any `ep_size`) accepts it as an opt-in, and the performance policy turns it on by default for `router: token_choice` under pipeline parallelism with those schedules, and without pipeline parallelism for what a step-time check timed (token choice with `expert_backend: grouped_mm` at `ep_size` 4, expert choice with the model's own experts at `ep_size` 1, no activation checkpointing, `fullgraph` unset or false); other runs stay opt-in, among them expert choice under pipeline parallelism (CPU-tested on the tiny Nucleus; a tiny token-choice Nucleus, and a tiny expert-choice Nucleus at `ep_size` 2 without pipeline parallelism, validated locally on an AMD GPU container; a compile on / off step-time check on a reduced Nucleus without pipeline parallelism found compile faster than eager for both routers; expert choice under pipeline parallelism on a GPU pending): each MoE layer runs eagerly behind one graph break and the block compiles in two graphs, and an explicit `fullgraph: true` is refused when the model is built (see `docs/04-technical-guides/diffusion-models/diffusers/expert_parallel.md`). Untested: compile with the fp8 / mxfp8 / mxfp4 Turbo ops, with LoRA `disable_adapter` |
| `export` | the end-of-training export (the section present, even empty, means export with the defaults): `<output_dir>/export/diffusion_pytorch_model.safetensors` (or `pytorch_lora_weights.safetensors`) with `dtype` and `lora_only` applied, written atomically (tmp file, fsync, rename; all ranks then barrier) by rank 0 (`export/writer.py`); needs `training.output_dir`; `lora_only: true` needs LoRA and `lora_only: false` with LoRA is refused (the adapter is not merged, the file would hold the untrained base). Rank 0 holds the whole exported state in host memory (fp32: Wan 14B ~56 GB, Qwen-Image 20B ~80 GB; half with `dtype: bfloat16`; a LoRA export is small); shard-wise writing is a follow-up. The diffusers-loadable `final/` directory is written regardless (it follows `dtype` too: unset keeps the stored dtype, which is fp32 for a run with fp32 master weights, so set `dtype: bfloat16` to release a bf16 checkpoint; under `sharding: zero1_flat` the stored weights are the resident bf16 ones, so `final/` and the export are bf16 whatever `dtype` says and an fp32 `dtype` only upcasts them) |
| `validation` | validation sampling during training: `every_n_steps` (0 = off), `num_samples`, `num_steps`, `seed` (sample `i` uses `seed + i`, the same noise at every validation), `conditioning_path` (a `torch.save` of conditioning dicts, or `{"conditioning": [...], "negative_conditioning": {...}}`; unset: prompt `i` of the latest training batch for sample `i`, starting again at the first when `num_samples` is larger than the batch, each data-parallel rank its own slice; every rank samples `num_samples` times whatever its batch size), `guidance_scale` (embedded, Flux dev), `cfg_scale`, `output_dir` (default `<training.output_dir>/validation`), `decode` (`flux` or `wan`, with `pipeline_path`: a stock pipeline with the VAE, loaded on rank 0 only, writes PNGs / frames next to the `.pt` latents). Every rank samples (a sharded forward is a collective), rank 0 writes; the schedule is `primus_diffusion_sampler` (Flux: `sigma_schedule: linspace`). Refused with context parallelism, with tensor parallelism and with a timestep-expert model (Wan 2.2 A14B: the one expert would denoise the whole schedule). CPU-tested on 2 FSDP2 ranks with LoRA |
| `generate` | read by the generation CLI only: `python -m primus.backends.diffusion.diffusers.generate --config gen.yaml [--set key=value]` (prompt -> image / video from a diffusers-format export or `final/` directory, optionally a LoRA-only checkpoint; `model` flux or wan, `model_path`, `pipeline_path`, `lora_path`, `prompt`, `negative_prompt`, `height`, `width`, `frames`, `num_steps`, `guidance_scale`, `cfg_scale`, `seed`, `dtype`, `device`, `output_dir`, `save_latents`). Deterministic ODE sampler: a seed reproduces the output. Wan uses Euler on the pipeline's `flow_shift` (not UniPC); Wan 2.2 A14B is refused; DCP step checkpoints are not read |
| `sampler` | **no consumer in the trainer loop** (it builds samplers for `DiffusersEngine(sampler=...)` / RL callers): setting it logs one warning |

#### Sharding modes and the Megatron DistributedOptimizer

| `parallel.sharding` | Parameters | Gradients | Optimizer state |
|---|---|---|---|
| `zero3` (default) | sharded (FSDP2) | sharded | sharded |
| `zero2` | sharded at rest, gathered from forward through backward | sharded | sharded |
| `zero1` | replicated | replicated (DDP all-reduce) | sharded (`ZeroRedundancyOptimizer`) |
| `ddp` | replicated | replicated | replicated |

`zero1` is optimizer-state sharding only. It is not Megatron's `DistributedOptimizer`: there are no flat bf16 parameter and
gradient buffers, no reduce-scatter plus all-gather split, and no fp32 main-parameter shard; gradients are all-reduced in
full. The closest equivalent of Megatron's `use_distributed_optimizer` with bf16 gradient reduction is
`sharding: zero2` with `bf16_all_gather: blocks` and `reduce_dtype: bfloat16`. It is the closest equivalent, not an
identical one: the collective bytes match only at gradient accumulation 1 and with `bf16_all_gather: true` (`blocks`
gathers the root in fp32; FSDP2 reduce-scatters and re-gathers on every micro-batch, Megatron once per step), and the
memory layout differs (Megatron keeps a full bf16 parameter replica and a full-size gradient buffer). This has not been
measured: a GPU A/B has not run yet.

**`primus_diffusion_varlen.enable`** (default `false`): packed variable-length text batches for Wan 2.1 / 2.2 A14B and Qwen-Image (Flux is refused at setup); the
text padding of a batch is ignored by attention. For Wan this changes the model function against the stock
padding behaviour. Refused with context, tensor, pipeline and expert parallelism, `torch.compile`, fp8 attention and
validation sampling. See `docs/04-technical-guides/diffusion-models/diffusers/varlen.md`.

**`primus_diffusion_objective.profile`** (flow matching only; `dpo` and `flux_mlperf` refuse a profile other than `generic`):
the recipe that draws the timestep and builds the noise, target and loss weight. It defaults to `generic` for every
model; the Wan 2.1 example presets set `wan_reference`, so a config that extends one of them (the 14B preset, a
measurement recipe) inherits it.

**`primus_diffusion_attention.backend`** (`sdpa` | `flash` | `fp8`, default `flash`): `flash` is Primus-Turbo bf16 flash
attention, rebinding diffusers' FLASH backend. Calls Turbo cannot serve (a mask, dropout, odd shapes) run on torch SDPA,
diffusers' native backend. It is the default because torch SDPA's backward runs AOTriton kernels, which are much slower
than the aiter backward behind Turbo flash for Wan 2.1 14B self-attention. `sdpa` leaves the Turbo hook off and runs
plain torch SDPA. With the key unset, a Primus-Turbo that cannot be used (it does not import, finds no GPU, another
override owns the diffusers backends, or diffusers has no `flash_attn` for its FLASH name) logs a warning and runs torch
SDPA; an explicit `flash` / `fp8` raises at model build instead (there is no silent fallback).
Both `flash` and `fp8` select
diffusers' FLASH backend through `set_attention_backend("flash")`, and diffusers refuses that unless the `flash-attn`
package is installed (the kernel that runs is Turbo's); model build then fails, and the hook puts the diffusers
backends back as they were. With `fp8`, a call whose key length is not a multiple of 64 runs the bf16 Primus-Turbo
kernel (the FP8 kernel cannot take it; a Wan 2.1 self-attention at 480x832x81 has 32760 keys), and a causal call whose query
length is not a multiple of 64 runs on torch SDPA; each logs a one-time warning. Under Ulysses context parallelism
(`sp_size > 1`) the length that counts is the gathered one, the local length times `sp_size`: Turbo's FP8 USP kernel
block-scales the gathered sequence, so a gathered length that is not a multiple of 64 runs Turbo's bf16 USP kernel
(`flash_attn_usp_func`) with the same one-time warning, and an FP8 context-parallel call needs both USP functions in
Primus-Turbo to be served by it at all.

| Profile | What it does |
|---|---|
| `generic` (default) | `timestep_scheme` (`logit_normal` default, `uniform`, ...), `shift` (default 1), `logit_mean` / `logit_std` and `weighting` (`none` or `shift_linear`) are yours to set. One continuous timestep per sample, noise and target in the latents' dtype, the model's own timestep convention (sigma x 1000 for Wan). |
| `wan_reference` (Wan 2.1 T2V only: 16 input channels, no image conditioning) | Reproduces the native Wan 2.1 T2V recipe: a uniform 1000-step grid with shift 5 (`shift` may be overridden), BSMNTW loss weights (mean 1), one timestep per batch (`timestep_draw: per_batch` default, `per_sample` available), latents / noise / target in fp32, sigma drawn before the noise, model input sigma x 1000. It fixes `timestep_scheme`, `logit_mean`, `logit_std` and `weighting`: setting one is an error. |

An old name is refused with a hint (`native_t2v` -> `wan_reference`, `hf_default` -> `generic`; `native_amdb` was removed).
Resuming from a checkpoint whose `primus_wan.json` records another profile logs a warning and uses the configured one.

**`stage`**: `pretrain` and `sft` are flow matching. `posttrain` requires an explicit `primus_diffusion_objective.name`. A
registered objective declares the stages it runs in (`register_objective(name, factory, stages=(...))`): `dpo` requires
`stage: posttrain`; `flux_mlperf` runs with `stage: pretrain` (or `posttrain`).

## Performance policy

`primus_diffusion_perf.policy: performance | conservative` is one switch for the perf-safe defaults. **A run without the key
is `conservative`** (today's behaviour, bit for bit). The `performance` policy is set explicitly in the three user presets: Wan 2.1 14B pretrain, Flux synthetic-pretrain and Wan 2.2 A14B pretrain
(`wan2.1_t2v_14b_diffusers-pretrain.yaml`, `flux.1_schnell_t2i_diffusers-synthetic-pretrain.yaml`, `wan2.2_t2v_a14b_diffusers-pretrain.yaml`); no
model or code default turns it on. The measurement recipes (the 12,480 / 37,440 token Wan 14B, the Flux bench and the Wan 2.2 A14B synthetic-480p29f
examples) set `conservative`; the same file with `policy: performance` is the comparison run.
The three user presets also set `sync_free: false` explicitly: sync-free + compile have never run together and sync-free
never at real size (not validated). A checkpoint saved before the defaults flip resumes with the new
defaults; `trainer_state.pt` stores the resolved record of the run that saved it.

`flux.1_schnell_t2i_diffusers-automodel-parity-256px-pretrain.yaml` is the Flux synthetic-pretrain cell (256 x 256, micro-batch 32)
with the FSDP, precision, compile and loop settings of the NeMo AutoModel FLUX.1-schnell recipe (its optimizer, schedule, objective and data are not the
recipe's: learning rate, weight decay, betas, schedule and objective differ, and the engine has no cosine scheduler to match it; the header of the preset lists them): no activation checkpointing, `reshard_after_forward: false` (units and root),
bf16 reduce and all-gather including the root, bf16 parameter storage (`primus_diffusion_parallel.param_dtype: bfloat16`: parameters, gradients and
AdamW state in bf16, no autocast; the default is fp32 master weights; not for convergence runs), per-block compile in the default mode, the `performance` policy with `sync_free: true`,
and the recipe's environment block. Unlike the other Flux presets it sets `sync_free: true`, and the `performance` policy then resolves per-block
compile on: sync-free with per-block compile and bf16 gradients has no GPU run (the three user presets keep `sync_free: false`: sync-free and
compile have never run together, and sync-free never at real size). Run the preset on 8 GPUs before relying on it. `param_dtype: bfloat16` is refused with
FSDP for a model that keeps trainable modules in fp32 (the Wan classes; Flux loads all in bf16), at the FSDP hook and with MLPerf mode at setup,
and a checkpoint resumes only under the `param_dtype` it was written with. With LoRA (`primus_diffusion_lora`) the adapters follow `param_dtype`:
bf16 under `bfloat16` (their gradients and AdamW state too, and no fp32 master copy; PEFT would keep them in fp32 on a bf16 base), fp32 otherwise. It does not set fused q/k/v or fused
Primus-Turbo Flux ops. Opt-in keys; no other preset changes.

| Knob | `conservative` (the old code) | `performance` | Safety condition (a failure pins the knob to the conservative value, with a logged reason) |
|---|---|---|---|
| FSDP param gather (`parallel.bf16_all_gather`) | off (fp32 gather) | `blocks`: wrap units gather in bf16, the root (embedders, final norm / projection) stays fp32; masters stay fp32 | no quantized linear / fp8 attention backend (they read the parameters directly); no `autocast_dtype: fp32` (no autocast dtype to gather in); no FSDP: inert |
| Root and last unit resharding (`parallel.reshard_root_after_forward`, `no_reshard_units`) | resharded | `false` and `[-1]`: not resharded | no FSDP: inert; a model without wrap units pins the last-unit default off (recorded as pinned) |
| `optimizer.impl` | `torch` (foreach) | `auto`: `local_shard` under FSDP2, `fused` for plain tensors (on one GPU `auto` -> `fused` is not bitwise equal to `torch`, the foreach AdamW) | at build: DTensor Shard/Replicate params, or fused supported; else `torch` with the reason |
| Gradient clip (`perf.fold_grad_clip`) | explicit `clip_grad_norm_` (grads multiplied) | folded: the fused kernel divides the grads by `grad_scale = 1/c` (c = the clip coefficient) and writes the clipped gradient back into `p.grad`; the post-step state matches the explicit clip | `impl` is `local_shard` or `fused` on plain tensors; fp32 gradients checked at every step; else the explicit clip |
| Compile (`compile.enable`) | off; at the recompile limit `fullgraph: true` raises, `fullgraph: false` falls back to eager | per-block compile for CP = 1 (`perf.policy.COMPILE_DEFAULT_ON` is true); under `parallelism.pp_size > 1` also for `pp.schedule: 1f1b` (one chunk or the interleaved 1F1B) and `dualpipev` with `pp.defer_wgrad: true` (`perf.policy.COMPILE_PP_DEFAULT_ON` is true; the schedules are `COMPILE_PP_DEFAULT_SCHEDULES`), and for a model with MoE layers only with `primus_diffusion_moe.router: token_choice` under those schedules (changed default: it was off under pipeline parallelism), and without pipeline parallelism only for what a step-time check timed (`perf.policy.COMPILE_MOE_DEFAULT_ON` is true; token choice with `expert_backend: grouped_mm` at `ep_size` 4, expert choice with the model's own experts at `ep_size` 1; changed default, see the next column) | CP > 1, TP > 1 (`perf.policy.COMPILE_TP_DEFAULT_ON` is false until the GPU checks listed in `perf/policy.py`; an explicit `compile.enable: true` with TP is honoured, with CP > 1 refused), `parallelism.pp_size > 1` with `gpipe`, `zbv` with `defer_wgrad`, or `dualpipev` without `defer_wgrad` (opt-in, no step-time check: an explicit `true` is honoured for them and for the schedules above, and refused for `zbv` without `defer_wgrad`, `pp.stage_metadata: dynamic`, the slice run, a CUDA-graph `compile.mode` and `compile.backend: cudagraphs`; those refusals also pin the default off, and so does a run that sets `pp.record_pipeline` or `pp.record_actions`: the slice replay is bitwise only against an eager rank), single-process (no FSDP) and `parallel.sharding: ddp` / `zero1` runs are pinned off (an explicit `compile.enable: true` with `ddp` / `zero1` is refused) (`zero1_flat` is not pinned: it compiles each unit's `forward`, with the flat-bucket hooks outside the compiled region); a model that declares MoE layers (Nucleus, also when built without MoE layers) pins the compile default off, except `router: token_choice` under pipeline parallelism with `1f1b` or `dualpipev` with `defer_wgrad`, no activation checkpointing and no explicit `compile.fullgraph: true`, and without pipeline parallelism (`perf.policy.COMPILE_MOE_DEFAULT_ON` is true) token choice with `expert_backend: grouped_mm` at `ep_size` 4 and expert choice with the model's own experts at `ep_size` 1, with no activation checkpointing and `fullgraph` unset or false (so expert choice under pipeline parallelism, any other `ep_size` or expert backend without it (token choice with `loop`, its default), activation checkpointing, and an explicit `compile.fullgraph: true`, which setup refuses once compile is on, stay opt-in: an explicit `true` compiles with each MoE layer run eagerly; changed default: without pipeline parallelism the default was off for every model with MoE layers, and before that pin `performance` compiled Nucleus with expert choice at `ep_size: 1` as a whole-block graph and left token choice and `ep_size > 1` uncompiled; the default does not depend on the other differences from the timed runs, which are covered without a step-time check: model size and shapes, gradient accumulation, resharding after forward (`parallel.reshard_after_forward`, true by default; the check ran without it), the optimizer implementation (`local_shard` under the policy; the check ran `torch`), the folded clip (expert choice at `ep_size` 1 gets it from the policy; the check ran the explicit clip), the sync-free loop (the policy default keeps it off while compile is on, so the default runs the sync loop the check ran; an explicit `sync_free: true` next to compile has no step-time check), autocast dtype, gather dtype and `router_dtype`, attention backend, compile backend / mode / dynamic); a quantized linear or fp8 attention backend pins the compile default off (logged; an explicit `true` is honoured) unless every linear mode in use is `mxfp6` (`linear: mxfp6`, or `groups` modes all `mxfp6` or `bf16`) and the attention backend is not `fp8` (`perf.policy.COMPILE_EVIDENCE_MODES`: the MXFP6 forward / MXFP4 backward Flux run compiled 57 units with no recompile and no graph break on 8 GPUs; the policy keys on the mode name `mxfp6` alone, so every mxfp6 variant takes the compile default without a compile run of its own: `mxfp6_backward: mxfp6` (the same `gemm_fp6` function with another config), each `mxfp6_backend`, `mxfp6_fprop_weight: mxfp4` (the A6W4 forward, another config of the same function), and any later variant of the mxfp6 linear); fp8, mxfp8, mxfp4 and fp8 attention have no compile run on this backend yet. The recompile at the `fprop_switch_step` (the forward changes precision, so the graph changes) is expected; the MLPerf warm-up builds it before step 0 (`precompile_scope`); not validated on a GPU yet |
| Sync-free loop (`perf.sync_free`) | off | on (`perf.policy.SYNC_FREE_DEFAULT_ON` is true) | `optimizer.impl` is not `torch` (the fused kernel's `found_inf` gates the update); `parallel.sharding` is not `ddp` / `zero1` (pinned off; an explicit `true` is refused); no loss-spike guard with `spike_action: skip`; per-block compile is not on (the default does not combine the two, because the loop has not been run together with compile; an explicit `true` is honoured next to compile); else pinned off. An explicit `true` that fails one of the first three conditions is refused at setup |

Known compile caveat: `compile/config.py` uses `fullgraph: true`, `dynamic: false`, so a run whose batch shapes vary
(multi-shape or bucketed data) recompiles per shape and raises at the recompile limit; set `compile.enable: false` or
`fullgraph: false` for such data. The compile evidence is fixed-shape synthetic data only.

An **explicit option always wins** over the policy (`parallel.*`, `compile.*`, `optimizer.impl`, `perf.fold_grad_clip`); an
explicit setting the other knobs cannot honour is refused at setup (`fold_grad_clip: true` with `optimizer.impl: torch`).
The resolved effective values (value, source `default | policy | explicit | pinned | placeholder`, note) are logged once
from rank 0, written into `run_summary.json` as `perf_policy`, and into `trainer_state.pt` of every checkpoint; a decision taken at step time (the fold pinned off by a non-fp32 gradient) is written into the record too. Resuming under a different policy is not refused: the differing knobs are logged as a warning and stored in `run_summary.json` `perf_policy.resumed_diff` (`unknown` for a checkpoint without a record). `run_summary.options` also lists the injected defaults; `perf_policy.sources` tells them from the values you set. The folded
clip is bitwise equal to the explicit one when the step does not clip (a division by exactly 1.0) and within 2 ulp per
gradient element when it does (a division by `grad_scale = 1/c` against a multiplication by `c`) (50-step tiny loss history within 1e-6 relative). GPU gates that the CPU tests cannot decide
(Adam-view check of the bf16 gather, peak memory of the non-resharded units, compile smoke) are still open.

## Sync-free loop

`primus_diffusion_perf.sync_free: true` (an explicit `true` works under either policy; it needs `optimizer.impl` `auto`,
`local_shard` or `fused`). The step makes **no host read of a device value**: the loss (accumulated in fp64 on the device,
the same arithmetic as the host sum of the sync loop), the global gradient norm and the finite flag stay on the device,
and the optimizer update is gated by the fused kernel's `found_inf`. A non-finite step leaves the parameters, both Adam
moments and the Adam `step` untouched; the LR schedule **advances** (the sync loop holds it; a step the host knows it dropped, a guard's `skip` before the update, holds it in both loops); `engine.global_step`
(`engine_step` in a checkpoint) and `engine.skipped_steps` are device counters read at a save and at the train end.

**Lagged metrics** (`sync_free/pipeline.py`). Each step's device values go into a ring; every
`primus_diffusion_metrics.log_interval` steps (default 1, by step number so all ranks agree) the window is packed into one
fp64 matrix, gathered with a single all-reduce (loss and objective metrics averaged over the data-parallel ranks, the norm,
the finite flag, and the memory peaks as a max: **the memory metric no longer has a collective of its own**; the sync loop
(`sync_free: false`) averages only `loss` over the ranks, and logs each other objective metric as the value of the last
micro-batch on that rank), copied to
pinned host memory and read when its CUDA event reports `query() == True`. Nothing blocks mid-run; a window is read at
least one step after it was enqueued. Blocking reads happen only at a checkpoint, an evaluation, the train end and (for a
loss guard, below). `history`, the log line, MLflow and `run_summary.json` get the numbers in
`on_metrics` (a new optional callback event; `on_step_end` still fires at the step with the host part of the metrics: `lr`,
data wait, device-event step time). Throughput numbers are computed from the device-event step time (`step_time_s`,
`samples_per_s` carry the `step_time_step` lag), not from host time. MLflow raises on a device tensor instead of dropping it.

| situation | behaviour |
|---|---|
| MLPerf mode (`skip_nonfinite_grad` false) | the update is still gated on the device (the weights stay clean); the loop **raises `FloatingPointError` at the lagged read**, exactly one step after the bad one (the next step has already been enqueued; the read waits for the previous step's window by step number, not by event timing, so every rank raises at the same step). An evaluation boundary flushes first **and reads the finite flag of the step being evaluated** (one scalar, at a boundary that blocks anyway; the step's window is not sent yet), so the raise comes before the eval and no `EVAL_ACCURACY` or `RUN_STOP` is logged after a non-finite step |
| a guard that decides without the loss (`needs_loss = False`, e.g. stop-at-target) | asked before the update with a NaN loss, exactly like the sync loop |
| a loss guard (`needs_loss` true; the spike guard when `spike_factor > 0`) | handed the real loss one step late; with such a guard `log_interval` is forced to 1 (logged once at setup; a window sent every N steps would delay the decision by up to N) and the read is held to exactly one step behind by step number (`poll(keep=1)`: it waits for all but the newest window and never asks the event whether it is done; blocking, but the next step is already queued: no GPU bubble), so every rank decides at the same step whatever its GPU timing |
| lagged `stop` at step k | the loop ends after the step being completed (k+1): the weights saved are those of step k+1, not k |
| lagged `rollback` at step k | the last complete checkpoint is restored, the window up to k is skipped on the data, steps after k are replayed, the pending metrics are dropped. A periodic save is made after the boundary flush, so it never holds weights a guard rejected; a rollback decided in that flush replaces the save |
| lagged `skip` | cannot be undone (applied); logged once and recorded as `skip_late`. `spike_action: skip` with sync-free is refused at setup (non-finite steps need no guard) |
| rank-local exception | the pending metrics are dropped, no collective, nothing is read; `SystemExit` resolves the windows already sent **and already complete** (a non-blocking poll: a wait could hang on an all-reduce a peer never joins), not the rest and not the partial one |
| checkpoint, resume | the metrics are flushed before a save, the counters are exact in `trainer_state.pt` (`engine_step`, `skipped_steps`) |

`sync_census: count | warn | error` (under either policy) counts the host syncs per step (`sync_free/census.py`: `item`,
`tolist`, `float`/`int`/`bool` of a tensor, `.cpu()`, `.to(cpu)`, `cuda.synchronize`, training thread only; on a GPU `warn`/`error`
also set `torch.cuda.set_sync_debug_mode`, and in `warn` mode **every** PyTorch sync warning is counted as
`cuda_sync_debug`: the census runs under `simplefilter("always")`, since Python prints each call site once) and logs the
total and the steady-state count at the train end. Evaluation reads the host
once (the per-batch data-parallel mean and the Flux timestep check are gone; the loss sum and count are one packed fp64
all-reduce). Parity note: the eval loss is now
accumulated in fp64 (the per-batch value is still fp32), so eval histories differ from the earlier fp32 ones at about 1e-7
relative and are not bitwise equal; compare with a tolerance. Still blocking by design: the straggler report (every `straggler_interval` steps), `StepTimingCallback`'s train-end
wait, `torch.cuda.synchronize` after the MLPerf warm-up, and the Flux data path's H2D `ev.synchronize()` (in the
prefetch thread, not the training thread).

The objectives' CPU-generator draws (Flux noise twice and the training timesteps; the generic noise and sigma; DPO noise) are copied
to the device from pinned memory with `non_blocking=True` (`objectives/h2d.py`): a pageable copy would synchronize the compute
stream three times per micro-batch. The values are bitwise the same. `engine._to_device` (used when the data source does not prefetch to the device) moves a CPU batch the same way (pinned,
`non_blocking`, `record_stream`), also bitwise.

## Layout

| Package | What |
|---|---|
| `interface.py`, `registry.py`, `protocols.py` | the model contract, the registry, protocols for objective / sampler / engine / exporter / extension points |
| `options.py`, `args.py` | declared `primus_diffusion_<area>` options and the argument builder |
| `components.py` | discovery of the components that register themselves through a `register` module |
| `attention/` | attention processor base (SDPA default), the Primus-Turbo attention backends and context parallelism |
| `compile/` | per-block `torch.compile` as a model-build hook that runs after FSDP, and its options (default off) |
| `data/` | data sources `latents`, `online`, `synthetic_latents` and `preference_pairs`: shape bucketing, data-parallel slices, exact resume |
| `distributed/` | device-mesh state, the DDP / ZeRO-1 wrapper, FSDP2 / HSDP wrapping and activation checkpointing (full, or keeping chosen outputs) |
| `engine/` | the training engine: optimizer and LR schedule, checkpoint save and resume, `save_pretrained` |
| `export/` | weight export with diffusers names and the end-of-training safetensors writer |
| `generate/` | prompt-to-sample generation with the backend's own sampler (`python -m ...diffusers.generate`) and the validation sampler |
| `metrics/` | FLOPs, MFU, throughput, memory and profiler metrics, the run summary and MLflow logging |
| `mlperf/` | MLPerf Training mode: validation loss at fixed timesteps, the MLPerf log, warm-up and stop at the target |
| `objectives/` | the flow-matching objective, the timestep sampler and the DPO objective |
| `perf/` | `primus_diffusion_perf.policy` (`conservative` by default, or `performance`): resolves the performance defaults |
| `quantization/` | FP8 / MXFP8 / MXFP4 linear swaps on Primus-Turbo and the precision schedule |
| `resilience/` | checkpoint retention, the hang watchdog, the loss-spike guard and their options |
| `samplers/` | ODE / SDE flow-matching samplers with per-step log-probabilities |
| `sync_free/` | device-resident step metrics for the sync-free loop |
| `trainer/` | the trainer, the training loop and the data-source registry |
| `models/<name>/` | model classes: Wan 2.1, Wan 2.2 A14B, Qwen-Image and FLUX.1 |

## Add a model

A model is a subclass of a stock diffusers class plus the `PrimusDiffusionModel` hooks. You only add
files under `models/<name>/`, a preset, an example config and tests.

1. `primus/backends/diffusion/diffusers/models/<name>/model.py`:

   ```python
   from diffusers import FooTransformer2DModel
   from primus.backends.diffusion.diffusers.interface import Capabilities, PrimusDiffusionModel, QuantFilters
   from primus.backends.diffusion.diffusers.registry import register_model

   @register_model(FooTransformer2DModel, name="foo")
   class PrimusFooTransformer(PrimusDiffusionModel, FooTransformer2DModel):
       INTERFACE_VERSION = 1
       capabilities = Capabilities(cp=True, fp8=True, lora=True)   # declare only what you tested

       def predict(self, latents, timestep, conditioning, guidance=None):
           # timestep is a float [batch] in [0, 1] for every model; convert inside if the network wants 0..1000
           return self(hidden_states=latents, timestep=timestep * 1000, ..., return_dict=False)[0]  # never a loss

       def fsdp_wrap_units(self):             # required: usually the transformer blocks
           return list(self.transformer_blocks)
       def conditioning_adapter(self): ...   # raw batch -> (clean latents, conditioning); needed for training
       # optional: normalize/denormalize_latents, pack/unpack_latents, load(), activation_checkpoint_units,
       #           cp_plan, check_context_parallel (raise for a context-parallel run the model cannot do),
       #           check_backward_outside_autocast (raise when the backward of compute_log_probs, started outside
       #           autocast, would fail on this model's attention), tp_plan, quant_filters, export_map;
       #           the class flag attention_dispatch (step 3)
   ```

2. Import it from `models/<name>/__init__.py` (`from . import model  # noqa: F401`). `models.load_all()` discovers every subpackage, so no shared file is edited.
   A model in another package is registered through the `primus.diffusion.models` entry-point group instead (see
   `docs/04-technical-guides/diffusion-models/diffusers/model_api.md`); it must set `capabilities` in its own class body.
3. Attention needs nothing from the model: the stock diffusers attention modules go through diffusers' dispatch, and
   `primus_diffusion_attention.backend` makes the build hook rebind it to Primus-Turbo and call
   `set_attention_backend`. A model with its own attention module calls `attention.base.get_processor(name)` by name
   (`sdpa`, `flash` or `fp8`) rather than a kernel; the option does not change that call. A model whose attention
   processor calls torch SDPA directly and does not go through that dispatch sets `attention_dispatch = False`: with
   the backend key unset the run records `sdpa` for it. The flag does not stop an explicit `flash` or `fp8`: the hook
   still installs Turbo, calls `set_attention_backend("flash")` on the model and records `flash`. So the model's own
   `set_attention_backend` must refuse every backend but `native`, as Mochi's does; then an explicit `flash` or `fp8`
   fails at setup. Without the flag the model is treated as dispatching.
4. Config: a preset with `model: {name: foo, impl: diffusers, config: {...}}` and an example under
   `examples/diffusion/configs/MI355X/` named `*_diffusers*`. Options go in declared
   `primus_diffusion_<area>` sections, never in environment variables.
5. Tests under `tests/unit_tests/backends/diffusion/diffusers/models/<name>/`: copy the checks of
   `tests/unit_tests/backends/diffusion/diffusers/test_fixtures.py` (forward and backward on a tiny random-init
   config, hooks, registry lookup, checkpoint loads in stock diffusers). Add a tiny config for your model
   next to the existing fixtures (the Wan and Qwen-Image fixtures are empty subclasses of the real classes, so every
   hook is the production one; do the same) in `tests/unit_tests/backends/diffusion/diffusers/fixtures/`.
6. Verify what you declared: `registry.validate_requests(model, {"cp": 2, "fp8": True, ...})`.
7. Loading: the default `PrimusDiffusionModel.load` reads `model.config.load_from_pretrained_path` (and `subfolder`) with
   `from_pretrained` and refuses a checkpoint whose keys differ from the model's, naming the keys: stock diffusers only
   warns, so a missing key leaves a parameter on the meta device and an extra key is dropped. A model that has to load
   such a checkpoint on purpose (dropped keys, a weight conversion) overrides `load`.

Known stock-diffusers behaviour to account for in equivalence tests: Qwen-Image's last block computes
a text stream whose output is dropped, so those parameters get no gradient (`PrimusQwenImageTransformer.grad_free_prefixes()`). Their AdamW state is created at
checkpoint time (`DiffusersEngine._init_unstepped_optimizer_state`), or a checkpoint would not load into a fresh engine.
Its text query (`attn.add_q_proj`, `attn.norm_added_q`) is in the graph and gets a gradient of exactly zero, not `None`;
`grad_zero_prefixes()` declares it separately, because those modules still run their backward (the FLOPs count and the
DDP unused-parameter flag read only `grad_free_prefixes()`). A check that wants a non-zero gradient on every parameter
should skip both declared sets. Nucleus-Image declares one such module per block in `grad_free_prefixes()`: the stock attention
builds a text-query norm (`attn.norm_added_q`) that its processor never applies.

### Rules for a model that runs sharded (FSDP2, HSDP, context parallelism)

* Return direct block instances from `fsdp_wrap_units()`; do not list a block and one of its sub-blocks.
* Every wrap unit must run on every rank in every step. A model that picks an expert or branch from the
  timestep must make that choice identically on all data-parallel ranks, or keep both experts in
  the graph; otherwise ranks run different FSDP units and the collectives hang. Wan 2.2 A14B avoids the choice: one
  expert per run, fixed by the configuration (see "Wan 2.2 A14B").
* `predict` must go through `self(...)` so the root's FSDP hooks gather the parameters. Do not read root
  parameters or cache parameter references in `__init__` (they become DTensors).
* `from_config(config)` must build under the meta device (no I/O, no `.item()` in `__init__`), and the
  `state_dict` keys must equal the plain class's: the sharded export loads the gathered weights into such a copy.
* Name CP-plan modules as they are after LoRA, and gather the output before the loss (else use `cp_mean`).
* Do not shard, seed, create process groups or read the mesh in model code.
* Data sources read `dp_rank` / `dp_size` from their config (`data_source.dp_slice`); one that ignores them
  feeds every data-parallel rank the same samples.

## Flux fused projections and Turbo ops (`primus_diffusion_flux.*`)

All opt-in, default off, no kernels and no environment variables (`models/flux/fused_qkv.py`, `models/flux/fused_ops.py`).
`fused_qkv` fuses every attention's `to_q/to_k/to_v` into `to_qkv` and a double block's text-stream `add_q/k/v_proj` into
`to_added_qkv` (originals deleted; the build hook is `distributed/projection_fusion.py`, order 150: after the attention backend,
before quantization, LoRA, CP, AC and FSDP; `save_pretrained` and the weight export write the stock diffusers names, the
fused rows are split back; a DCP resume checkpoint keeps the fused names, so a resume needs the same value, and a mismatch
is refused at resume; refused with LoRA, DTensor or non-plain projections, `primus_diffusion_precision.groups`, context,
tensor and pipeline parallelism, and a quantized precision other than `linear: mxfp6`, see below). `fused_gelu` (Turbo `linear_gelu`: MLP
up-projection + tanh GELU of both block types, and the single-stream concat), `fused_adaln` (`adaln_modulate`, needs
`fused_gelu`, gfx950 only) and `fused_adaln_dual` (`gated_residual_adaln`, gfx950 only) bind the AutoModel backend's
fused block forwards to the block instances of the model (build hook `flux_fused_ops`, order 160), so no diffusers class
is patched. A request that cannot be honoured raises at build: Primus-Turbo missing an op, not gfx950, a diffusers
forward other than 0.38.0's to 0.43.0's, a quantized, frozen, LoRA-wrapped or DTensor linear, an existing instance
`forward`. Per call, a non-CUDA activation or a block with a hook or another norm keeps diffusers' forward; a shape the
adaLN ops cannot tile (sequence lengths that are multiples of 128, hidden size a multiple of 512 for `fused_adaln`; 32 and
1536 for `fused_adaln_dual`) raises on the first CUDA call with that shape, naming the key. Flux's hidden size (3072) and
its usual token counts (256 / 512 text, 256 / 1024 / 4096 image) pass. `fused_adaln` needs `fused_gelu`, which is refused at
setup. The Turbo ops take BF16 operands only and are not
autocast-aware, so the op forwards hand their operands over per call: under the trainer's default precision
(FP32 master weights under BF16 autocast) the FP32 parameters and the
FP32 outputs of autocast's LayerNorm are cast to BF16 with a differentiable cast (as autocast does for a linear; the
gradient reaches the FP32 master), BF16 parameters (`bf16_all_gather`, `zero1_flat` or `param_dtype: bfloat16`) are used
as they are, and a call whose operands are not BF16 without BF16 autocast, or that runs under autocast in another dtype,
raises with the key and the operand named, instead of running diffusers' forward unfused. `fused_qkv` is plain PyTorch
and needs none of this. The three op keys are not bit-identical to the unfused forward under autocast: an op rounds the
modulated LayerNorm output (`norm(x) * (1 + scale) + shift`) to BF16 once, inside the kernel, where the unfused forward
keeps it in FP32 until the next linear's input cast, and an op rounds the gated residual (`x + gate * attn`) once, where
the unfused forward rounds `gate * attn` and then the sum. The difference is BF16 rounding, and the op rounds less.
Confirm in a trace that the ops ran.

With a quantized precision (`primus_diffusion_precision`): `linear: mxfp6` composes with `fused_qkv`, `fused_adaln_dual`,
`fused_ln_modulate_bwd` and `fused_qk_norm_rope`. Their ops have no linear inside: they take the BF16
outputs of the MXFP6 projections and hand a BF16 tensor to the next one (the q/k op adds the projection bias itself, after
`Float6Linear.forward_without_bias`), and the concatenated `to_qkv` projection keeps every 32-element MXFP6 scale block,
because the blocks run along the contraction dimension. Still refused at build, with a message that names the allowed keys:
`fused_gelu` and `fused_adaln` with any quantized precision (Turbo's `linear_gelu` needs a stock BF16 `nn.Linear`, and a
quantized linear is a subclass, so the call would fall back silently), every quantized mode other than `mxfp6` (also as a
`groups` entry), and `primus_diffusion_precision.groups` together with `fused_qkv` (the groups name the stock q/k/v linears
that fusing replaces).

`fused_qk_norm_rope` (Turbo `dit_qk_norm_rope`, `models/flux/fused_qk_norm_rope.py`; the same build hook, order 160) replaces
every attention's processor with one that hands the fused q/k/v projection output to the op: one kernel per direction adds
the projection bias, RMS-normalizes and rotates q and k (interleaved RoPE from the fp32 tables diffusers builds), copies v
and writes `[B, S_txt + S_img, H, D]` (a double block passes both streams in one call, text first); the backward writes
`d(qkv)` and the norm-weight and bias gradients. It needs `fused_qkv`, Primus-Turbo with the op, the stock
`FluxAttnProcessor` of the pinned diffusers 0.43.0 source, weighted `nn.RMSNorm` q/k norms of one eps over the head
dimension (a power of two in [16, 256]), and plain `nn.Linear` projections (or the MXFP6 `Float6Linear`, where a build hook
lets `linear: mxfp6` through); anything else raises at build. A norm weight or bias whose dtype differs from the activation
dtype is cast to it under autocast in that dtype (FP32 master weights, the default precision; the cast is differentiable, so
the gradient returns to the master) and raises per call without autocast (run with BF16 parameters). With FP32 masters this
means the q/k RMSNorm weights, and the projection bias the op adds, are rounded to BF16 at every call, by design (the op
needs them in the dtype of the projection output, here BF16; the unfused path normalizes against the FP32 master weight,
and rounds the bias to BF16 as autocast does for every linear). The gradients of the norm weights are BF16 too: the op
returns them in that dtype, so the FP32 masters receive BF16-valued norm-weight gradients, where without the key they have
FP32 precision. The bias gradient is BF16-valued on both paths. The key has not been validated for convergence: no
convergence run with it has been made, so run one at the intended precision before relying on it. Refused with LoRA,
context, tensor and pipeline parallelism.
`fused_qk_norm_rope_tables` (`float32` default: diffusers' own tables, exact; `bfloat16`: Megatron's convention, the only
case that can use Turbo's FlyDSL backward) picks the cos / sin dtype the op reads. Rank 0 logs
`fused qk_norm_rope: N attentions (a double, b single), cos/sin tables <dtype>`; the arithmetic is the unfused path's up
to rounding (norm and RoPE in fp32, one rounding per output) but not bit for bit. Confirm in a trace that
`dit_qk_norm_rope_*` ran (per attention one forward kernel, and one backward kernel plus a reducer for the norm-weight and
bias gradients: `reduce_partials_kernel` behind the Triton backward, `colsum_kernel` behind the FlyDSL one). No kernels, no
environment variables.

`fused_ln_modulate_bwd` (Turbo `adaln_modulate_bsh_rows_alias`; Triton, so not gfx950-only) replaces the LayerNorm + adaLN
modulation of the double blocks' `norm1` and `norm1_context` (and `norm2` / `norm2_context` unless `fused_adaln_dual` is on)
and of the single block's `norm` with one op whose backward reads the gradient and the input once in chunks of 32 rows per
program (the per-chunk column sums of the modulation gradients are reduced in a fixed order by a second small kernel). It has
no `linear_gelu` and no linear inside: the blocks are diffusers' forwards with only the norms replaced, so the op itself does
not depend on the type of the linears, and it composes with `linear: mxfp6` (see above). It is refused together with
`fused_gelu` / `fused_adaln` (they bind the single block's whole forward). Per call it needs a BF16 CUDA contiguous
`[B, S, H]` stream, an FP32 modulation operand and a stock norm; anything else keeps diffusers' forward, and the first such call
of an eager run logs its reason once (a compiled run decides at trace time and logs nothing: confirm in a trace that the op
ran). With `fused_adaln_dual` on, a call the dual op declines is served by this key's forward, which takes all four norms.
The double blocks' first norm re-implements `AdaLayerNormZero.forward` as it is in diffusers 0.43.0 only (a digest of that
source is checked at model build, and any other version raises there); the other Flux keys accept diffusers 0.38.0 to 0.43.0.
`models/flux/fused_ops.py` lists which norm each key replaces. Its forward is the stock block's arithmetic (`1 + scale`
formed in the dtype of `scale`, as diffusers forms it) except that the result is rounded to BF16 before the next linear, and
its backward sums in another order than the unfused block. With `fused_single_mlp` the single block's modulated stream goes to
its two consumers (the attention projections and `proj_mlp`) as two aliases of one tensor (Turbo `adaln_modulate_bsh_rows_split`),
so the backward adds the two gradients in registers instead of the compiled graph summing them in a pass of its own. The single
block's residual is likewise handed over as two views, the text rows and the image rows (Turbo `res_rows`), and the block's two
outputs are each `residual part + projection part` (with `fused_gated_residual`, one `gated_bias_residual` call with `resid2`),
so the gradients of the two outputs reach the backward as they are; one joined residual makes the compiled single block slower
than without the op (`fused_single_mlp.LN_RESIDUAL_HALVES`). Off by default.

`fused_mlp` (`models/flux/fused_mlp.py`, build hook `flux_fused_mlp`, order 210) runs the feed-forward of each double-block
stream (`ff`, `ff_context`) as Turbo's `mlp_fp6`: fc1, tanh GELU and fc2 on MXFP6 GEMMs, with fc1's bias and the GELU
(forward), and the GELU's gradient with fc1's bias gradient (backward), applied inside the MXFP6 packers, so the activation
and its gradient never reach HBM. It needs `primus_diffusion_precision.linear: mxfp6` on every double-block feed-forward
linear (the MXFP6 or MXFP4 backward, the GEMM backend and the operand layout are those linears' `Float6QuantConfig`) and
refuses, at build, any other precision, a `groups` entry in another mode (all double-block streams share one config, and
a stream whose `fprop_override` is already set at build is refused; the A6W4 -> FP8 switch sets it later and the fused forward follows it per call), Primus-Turbo without
`mlp_fp6`, LoRA, a frozen, hooked or DTensor linear, an existing instance `forward`, and context, tensor or pipeline
parallelism. Per call, extra
arguments, a non-CUDA or non-BF16 activation, tokens below `min_tokens`, `eval()` mode with `eval_precision: bf16` and the
forward of the A6W4 -> FP8 switch (read on every call, from `fprop_switch_step` on) keep the stock `Float6Linear` path. The single-stream blocks are `fused_single_mlp`'s (below). The result is not bit-identical to the
unfused chain: Turbo's packer evaluates the GELU as `2 / (1 + exp(-2u))` (a few packed codes per million differ by one step),
and fc1's bias gradient is summed in another fp32 order; run the precision gate before relying on it. The activation is rounded
to BF16 as in the unfused chain (the packer rounds the bias add and the GELU result to BF16 in registers before it packs
them); it is only not written to memory. Confirm in a trace that the op ran: the GELU kernels of the double blocks are gone and
the fused packers (`quantize_mxfp6_kernel` with the BIAS_GELU and BIAS_GELU_BACKWARD prologues) appear once per
feed-forward and pass.

With the A6W4 forward (`mxfp6_fprop_weight: mxfp4`) the same call runs the A6W4 branch of `mlp_fp6`: the linears' config chooses
the recipe and the operands are the same (tokens padded to 256). The trace of an A6W4 run does not show those A6W6 kernels. It shows,
per feed-forward and step, one `gemm_a6w4` for fc1 with the GELU-dual epilogue (the activation packer after a plain GEMM where
the kernel declines the store for a shape) and the dGELU pack with the column sum (`dual_bias_dgelu`) in the backward.

`fused_single_mlp` (`models/flux/fused_single_mlp.py`, build hook `flux_fused_single_mlp`, order 215) runs the MLP and the
out-projection of every single-stream block as Turbo's `mlp_proj_fp6`: `proj_out` contracts over `[attention output | tanh
GELU(proj_mlp(x))]`, so its weight splits by columns and the projection is the sum of an attention-half GEMM and an
activation-half GEMM on MXFP6 operands (the composition Megatron's local MXFP6 single block uses). `proj_mlp`'s bias and the
GELU (forward), and the GELU's gradient with `proj_mlp`'s bias gradient (backward), are applied inside the MXFP6 packers, so
the activation, its gradient and the `[tokens, 15360]` concatenation never reach HBM. It is not bit-identical to the
unfused block (the MXFP6 forward: the K split sums two bf16-rounded GEMM outputs; the packer's GELU rounding differs by a few
packed codes per million), so check the numerics before relying on it. At build it splits each `proj_out` into two parameters (the reverse
of `fused_qkv`; `models/flux/split_proj_out.py`): `proj_out_attn` (`weight [H, Ko]`, the bias) and `proj_out_mlp` (`weight
[H, F]`), both `Float6Linear`s of `proj_out`'s config and bitwise copies of its columns, so the op reads the halves in place
(no copy of a weight half per forward, no concatenation of the weight gradient per backward) and the live `Float6Linear`
count is one per single block higher than the swap's census line. Exports and `save_pretrained` write the stock `proj_out`
back (the halves concatenated); a DCP resume checkpoint keeps the split names and must be resumed with the same setting
(`check_resume_state` refuses a mismatch). It needs `primus_diffusion_precision.linear: mxfp6` on every
single-block `proj_mlp` / `proj_out` (the MXFP6 or MXFP4 backward, the GEMM backend and the operand layout are those linears'
`Float6QuantConfig`) and refuses, at build, any other precision or a `groups` entry in another mode, a linear whose
`fprop_override` is already set (the A6W4 -> FP8 switch sets it later and the fused forward follows it per call), Primus-Turbo without `mlp_proj_fp6`, LoRA, a frozen, hooked or DTensor linear, an existing instance
`forward`, and context, tensor or pipeline parallelism. Per call, a non-CUDA or non-BF16 activation, tokens below `min_tokens`,
`eval()` mode with `eval_precision: bf16` and the forward of the A6W4 -> FP8 switch (from `fprop_switch_step` on) do not run the op. With the A6W6 recipe they run the K-split sum `proj_out_attn(attn_output) +
proj_out_mlp(act)` through each half's own `Float6Linear` path. That sum rounds the two halves separately, where the block
without the key runs one `proj_out` GEMM over the joint width, so such a call is not bit-identical to the model without the
key (it is the stock expression of the split block, not of the original one); with the A6W4 forward `proj_out` is whole and the call runs diffusers' expression over it, as the model without the key does. `fused_mlp`'s fallbacks keep the original
`Float6Linear` path and are bit-identical. The double blocks are `fused_mlp`'s. Confirm in a
trace that the op ran: the single block's `add_cat_gelu_quantize` and `gelu_backward_slice` kernels and its full-width
(`K = 15360`) pack are gone, and the fused packers (`quantize_mxfp6_kernel` with the BIAS_GELU and BIAS_GELU_BACKWARD
prologues) appear once per single block and pass.

With the A6W4 forward (`mxfp6_fprop_weight: mxfp4`) the key runs the A6W4 branch of `mlp_proj_fp6`, which contracts `proj_out` in
one GEMM over `[attention | MLP]` (the unfused block's layout) instead of the sum of two, so **`proj_out` is not split**: the block
keeps its `proj_out` (`weight [H, Ko + F]`), the op takes that weight whole and returns the gradient of the whole weight, the
model's split flag is not set, exports, `save_pretrained` and the resume record are the stock ones (a checkpoint of an A6W4 run
with the key resumes with the key off, and the other way round; one written with a split `proj_out` by an A6W6 run does not
resume under A6W4, and `check_resume_state` says so), and a call the op does not take runs diffusers' expression, `proj_out` over
the concatenation. The live `Float6Linear` count equals the swap's census line. Turbo's operand rules for the A6W4 op are checked
at build: the contraction of each part of `proj_out`, the attention width and the MLP width, must be a multiple of 1024 (the A6W6
split needs 256). The op does not write `main_grad`. It returns the
gradient of the attention output as a column view of the projection's input gradient (row stride `Ko + F`), not a copy. A trace of
an A6W4 run shows, per single block and step, one legs pack of `[attention output | activation]` and one `gemm_a6w4` with
`K = Ko + F` for `proj_out` (and no split linears), and `dual_bias_dgelu` in the backward; the A6W6 kernels named in the
paragraph above are not there.

`fused_single_act_pack` (opt-in, default off; needs `fused_single_mlp`) also packs the attention output with the activation:
Turbo's `mlp_proj_fp6(..., merged_act_pack=True)` replaces the single block's two forward packs, the plain dual pack of the
attention output (before fc1) and the `BIAS_GELU` fused pack of fc1's output (after it), with one kernel that reads both once,
after fc1, and writes the bytes of the two it replaces (same operands, same results, bit for bit; one launch and one read
fewer per single block). It applies to the training forward; it needs `primus_diffusion_precision.mxfp6_backward: mxfp4` and
`mxfp6_backend: flydsl_hybrid` (the MXFP6 tilescale rows and MXFP4 columns that kernel writes), and refuses, at build, a
Primus-Turbo whose `mlp_proj_fp6` has no `merged_act_pack` and a linear config that is not that recipe. The kernel takes a padded
token count whose 256-row tiles are even in number and at least four (for Flux, B x (text + image tokens) padded to 256); any
other count keeps the two separate packs, which write the same bytes (one launch and one read more), so the key does not raise
on a shape. Together with `fused_linear1` under the A6W6 recipe it has no effect on the output or the op calls: Turbo's `mlp_proj_fp6` ignores `merged_act_pack` on that path,
where the joined pack of `[o | activation]` is already one launch at the token counts the merged kernel takes. Confirm in a trace, at a token count the kernel takes, that it ran: the single block's `quantize_mxfp6_kernel` launch on the attention output is gone, and the activation's BIAS_GELU pack is
replaced by one pair-pack kernel per single block. With the A6W4 forward the argument selects the A6W4 recipe's one-launch pack of
`[attention output | activation]` (off: one launch per leg, the same bytes): that recipe has no `flydsl_hybrid` backend and an MXFP4
backward by construction, and Turbo never refuses the argument for the token count, so the build checks only that `mlp_proj_fp6`
takes it. The key means the same in both recipes and the A6W4 forward does not imply it: the A6W4 launch config sets
`fused_single_act_pack: true` to get the one-launch pack, and an explicit `false` keeps one launch per leg. In an A6W4 trace the
key shows as one merged legs-pack launch per single block instead of two.

`fused_gated_residual` (`models/flux/fused_mlp.py`, `fused_single_mlp.py`; helpers in `fused_ops.py`, default off) ends each double-block
feed-forward and each single block with Turbo's `gated_bias_residual` (`resid + gate * (y + bias)`): the projection's output is saved
without the bias (fc2's bias in the double blocks, `proj_out`'s bias in the single blocks), and the backward is one Triton pass that reads
the output gradient and the saved output once and writes the gradient of the output (`gate * dy`), of the gate and of the bias, with the
single block's two outputs (text, image) handed to it as a pair, so they are not concatenated first. It needs `fused_adaln_dual`, `fused_mlp`
and `fused_single_mlp` on (the three blocks whose forwards it ends) and refuses, at build, a missing one, Primus-Turbo without
`gated_bias_residual`, and the keys' other refusals (LoRA, context / tensor / pipeline parallelism). Per call, a non-CUDA or non-BF16 activation,
operands the op's `gated_bias_residual_shape_error` declines, and the calls `mlp_fp6` / `mlp_proj_fp6` do not take keep the stock expression.
The single block with the key returns fresh outputs itself (the op's), so it does not clone them again for `prepare_for_compile`.
`fused_bias_colsum` finishes fc1's bias gradient of `mlp_fp6` / `mlp_proj_fp6` with one Triton column sum of the packer's fp32 partials (their
`triton_colsum` argument) instead of `.sum(0).to(bf16)`; it needs `fused_mlp` or `fused_single_mlp`. Neither key is bit-identical to the
stock path (column sums regroup the fp32 partials; the saved activation has no bias rounding), so check the numerics before relying on them.
The ops are opaque to the compiler: measure the whole compiled block, not the replaced kernels (a change in one block's graph can make
Inductor fuse the LayerNorm backward around it differently).

`joint_single_stream` (`models/flux/joint_single.py`, build hook `flux_joint_single_stream`, order 216, default off) keeps one joint text + image
tensor from the first single block to the last. diffusers' single block concatenates its two input streams and returns two slices of its joint
output; each slice has the joint tensor's batch stride, so in the backward AOTAutograd copies the two tangents of every compiled single block to a
contiguous layout before running it (two `maybe_strided_chunk_copy` kernels per block under `CompiledFunctionBackward`, outside every compiled graph).
With the key on the model concatenates once before the first single block and slices once after the last; `fused_single_mlp`'s forward takes the
joint tensor as `hidden_states` with `encoder_hidden_states=None` and returns the joint tensor, so the block's output tangent is the contiguous
joint gradient, the folded gated residual (`fused_gated_residual`) has no split, and every single block sees one stride layout. It runs diffusers' own
`FluxTransformer2DModel.forward` with the block list swapped, for the call, for a one-item stand-in that is the joint loop (no copy of that forward);
the forward's source is pinned by a digest (0.39.0 and 0.43.0 were read), so another source raises at build. It needs `fused_single_mlp` on, and
refuses, at build, a single block that `fused_single_mlp` does not bind, an instance `forward` on the model, diffusers' `gradient_checkpointing`, LoRA,
and context / tensor / pipeline parallelism; a call with `controlnet_single_block_samples` raises. Not bit-identical to the pair mode under
`torch.compile` (Inductor fuses a different graph), so check the numerics before relying on it. Confirm in a trace that the single blocks' strided
copies are gone (`maybe_strided_chunk_copy` under `CompiledFunctionBackward`: two per single block before, a few per step after, whatever the block count).

`fused_linear1` (`models/flux/fused_linear1.py`; wired in `fused_single_mlp.py`, default off) holds each single block's two first linears, `attn.to_qkv` and
`proj_mlp`, which multiply the same modulated stream, as ONE parameter, `linear1` (`weight [3H + F, K]` with the rows q, k, v, then the MLP, and `bias [3H + F]`:
the layout of the native Flux single block's `linear1`), and runs it as one GEMM: Turbo's `linear_act_fp6` over the one weight, one pack of the stream, one GEMM,
one gradient pack and one dgrad over the whole width. `linear1` takes `proj_mlp`'s slot in the block and `to_qkv` and `proj_mlp` are deleted, as `fused_qkv` does
for `to_q` / `to_k` / `to_v`, so no sharding layer sees two weights that have to stay adjacent (FSDP2 gathers one tensor per parameter, `ddp` holds one, and a flat-buffer
sharding such as `zero1_flat` places one range). The q/k/v columns go to the fused q/k norm and RoPE op in place (the processor takes them as `qkv_out` and the bias `linear1.bias[:3H]` as
`qkv_bias`; that op adds it) and the MLP columns reach `mlp_proj_fp6` as a pending activation, with the bias `linear1.bias[3H:]` (the tanh GELU and the bias are
applied inside that op's input pack, so the activation is never written), which contracts `[attention output | activation]` against the whole `proj_out`
(`[H, Ko + F]`: under this key the single block's `proj_out` is not split into `proj_out_attn` / `proj_out_mlp`). A call the op does not take (a non-BF16 or non-CUDA
activation, fewer rows than `min_tokens`, `eval_bf16`) is one call of `linear1` split into the q/k/v columns and the MLP columns. The parameters are renamed: weight
exports and `save_pretrained` write the stock names back (`PrimusFluxTransformer.export_splits` maps the rows of `linear1` to `to_q`, `to_k`, `to_v` and `proj_mlp`), and a DCP
resume across the key is refused (`check_resume_state` names it). The weights are built from the ones the model already holds, which the init draws on the fused
shapes in native's order, so a `linear1` holds the values native's would. The key is recipe-neutral like `fused_mlp` and `fused_single_mlp`: the precision config
alone picks the recipe, and no sharding is refused, since `linear1` is one parameter; the A6W6 recipe needs `mxfp6_backend: flydsl_hybrid`, as `fused_single_act_pack` does (the A6W4 recipe has no `flydsl_hybrid` backend and runs on `default` or `flydsl`). It composes with `mxfp6_prequant_gather` (the weight is the one pre-quantized weight a `Float6Linear`
holds: with the A6W4 forward, an A6W4 shard weight under FSDP2, one more `Float6Linear` of the wrap unit). The call-site arguments of every fused op that write a weight gradient into `main_grad` are in `quantization/wgrad_args.py`; `flat_fused_wgrad` (`sharding: zero1_flat`) sets the flag they read on `linear1` and `proj_out`, so the call passes them under that key and none without it; the A6W4 recipe has no weight gradient into `main_grad` and passes none either. The A6W4 forward runs Turbo's A6W4 branch of `linear_act_fp6`
(the bias in the GEMM epilogue, padded from the MLP's `[F]` to `[N]` by Turbo); with `fprop_switch_step` it runs for the steps before the switch and is off from it on, where the MLP runs unfused, in FP8, because the fused ops do not follow the switch
(see "A6W4 forward switch to FP8"). It refuses, as the other fused keys do, LoRA and tensor / pipeline /
context parallelism, a missing `fused_single_mlp`, `fused_qkv`, `fused_qk_norm_rope` or `linear: mxfp6`, `mxfp6_backend` other than `flydsl_hybrid` with the A6W6 recipe, a to_qkv that is not an MXFP6 `Float6Linear` of
`proj_mlp`'s config, and a Primus-Turbo without `linear_act_fp6` (with the A6W4 forward: without its A6W4 branch, or the A6W4 branch of `mlp_proj_fp6` over a pending activation, or, under the pre-quantized gather, their forms that read the gathered planes: the build checks that the dispatcher has the ops, as for `fused_mlp`). It accepts `fused_single_act_pack` (the A6W6 recipe sets both keys), which has no effect on the output or the op calls
with `fused_linear1` under A6W6: Turbo's `mlp_proj_fp6` ignores `merged_act_pack` on the unsplit path, so they are the same with and without
it (the key's build checks still apply: a Turbo whose `mlp_proj_fp6` takes `merged_act_pack`, and the MXFP4 backward); with the A6W4 forward the key has the op pack the attention output with the activation in one launch, as it does without `fused_linear1`. It composes with `fused_gated_residual`, `fused_bias_colsum` (passed to
the producer), `joint_single_stream` and `fused_ln_modulate_bwd` (the block's modulated stream has one consumer then,
so it is handed over as one alias, not as `ln_modulate_split`'s two; the residual halves belong to the split, so the residual stays one joined tensor
and the joined-residual cost given for `fused_ln_modulate_bwd` above applies to the combination). Not bit-identical to the unfused block, in the forward and
in the backward: the contraction over the whole `proj_out` (forward, so the block's output differs too) and the input gradient of the whole `3H + F` width
(backward) are single accumulations where the unfused block sums two bf16-rounded GEMM outputs, so the precision gate applies before any default flip. CPU tests (fake ops with the op contracts) cover the build, the export and
resume, the forward and backward against the unfused block, the refusals, the fallbacks, a BF16-autocast call, a fullgraph per-block compile and a 2-process gloo run
under DDP and under FSDP2 against the unfused model; Turbo's own kernels are not run there, and no GPU run of this key is part of this change.

`fused_attn_out_bias` (`models/flux/fused_forwards.py` `dual_block_forward`, `fused_qk_norm_rope.py` `pre_bias`; checks in `fused_ops.py`, default off) moves the
two attention out-projection biases of each double block (`attn.to_out[0]`, `attn.to_add_out`) into Turbo's `gated_residual_adaln` (`bias_img`,
`bias_txt`). The attention then returns the projections' outputs without the bias (`QKNormRopeAttnProcessor(pre_bias=True)`; for `Float6Linear` that is
`forward_without_bias`, for a plain `nn.Linear` the GEMM alone), and the op adds the bias in its row pass, rounded to BF16 as a separate bias add rounds
it, so the forward is bit-identical to the unfused add for an MXFP6 projection (a plain `nn.Linear` rounds the bias add separately from the GEMM, where
the epilogue would round once). The two bias adds of the forward disappear, and the backward's bias gradient (the column sum of the projection output's
gradient) is a fourth column sum of the op's backward kernel, finished by one small Triton launch instead of two separate reduction kernels. It needs
`fused_adaln_dual` and `fused_qk_norm_rope` on (the op, and the Primus processor that takes `pre_bias`; diffusers' attention would drop a keyword argument
that its processor does not take) and refuses, at build, Primus-Turbo whose `gated_residual_adaln` has no `bias_img`, an out-projection that is not a
plain `nn.Linear` with a bias, hooks on it, a dropout with `p > 0`, and the keys' other refusals (LoRA, context / tensor / pipeline parallelism). A call
the op declines (`gated_residual_adaln_shape_error`, `joint_attention_kwargs`) runs diffusers' forward, which adds the biases. The summation order of the
bias gradient differs from Inductor's reduction, so it is not bit-identical in the backward; the op is opaque to the compiler, so measure the whole
compiled block.

Switching `fused_qkv` between runs: a fused checkpoint and an unfused run refuse each other at resume, in both
directions. To change the key, take the diffusers-format directory the run wrote (`final/`, or `save_pretrained`; both use
the stock names) and start a new run with the other value and `model.config.load_from_pretrained_path` set to that
directory; the optimizer state and the data position are not carried over. The three op keys do not change the checkpoint
layout.

## Fused Wan attention projections (`primus_diffusion_wan.fused_qkv`)

Opt-in, default off (`models/wan/fused_qkv.py`; the build hook is `distributed/projection_fusion.py`, order 150: after the
attention backend, before quantization, LoRA, CP, AC and FSDP). Each block's self-attention `to_q/to_k/to_v` become one
`to_qkv` and its cross-attention `to_k/to_v` one `to_kv`; the originals are deleted and the stock diffusers processor
takes its packed path. `save_pretrained` and the weight export write the stock diffusers names (the fused rows are split
back); a DCP resume checkpoint keeps the fused names, so a resume needs the same value (a mismatch is refused at
resume). `keep_qkv_outputs` then keeps one output per block. Refused at setup or build: LoRA, DTensor or non-plain
projections, I2V (`added_kv_proj_dim`), a model already fused by diffusers' `fuse_projections()`, a partially fused model, context parallelism (`sp_size > 1`; lifted only with a CP2 parity test), and tensor or pipeline parallelism (`tp_size > 1`, `pp_size > 1`; refused at setup, lifted only with a CPU TP2 / PP2 parity test). Numerics: the weights round-trip bitwise; the GEMM
regrouping changes accumulation order only, and FP8 tensorwise scaling shares one weight scale over q/k/v. See
`kept-turbo-ops.md` for the options table. Memory: the one `to_qkv` output kept by `keep_qkv_outputs` has the same bytes as the
three separate outputs (`fused_qkv` changes the count, not the size; see "Memory" there). GPU: both `fused_qkv` and
`keep_qkv_outputs` have run on MI355X GPUs, with kept counts and with loss and gradient norm within the run-to-run spread of the run without them.

## Wan head and tail (`primus_diffusion_wan.patch_embed_linear`, `compile_head_tail`)

Opt-in, default off (`models/wan/head_tail.py`; the build hook is `wan_head_tail`, order 270: after quantization, LoRA and
context parallelism, before AC, FSDP and compile). `patch_embed_linear` runs the stride-equals-kernel patch-embedding
`Conv3d` as a reshape plus one `F.linear` (no flatten/transpose/contiguous copies of the convolution output; values match
to rounding, parameters and state dict unchanged). `compile_head_tail` runs the output head (shift/scale, fp32 LayerNorm,
modulation, `proj_out`, unpatchify) through `torch.compile` (`primus_diffusion_compile` backend, `dynamic: false`; the
per-block compile covers the blocks only). With either key the model's `forward` is replaced on the instance by a copy of
the diffusers 0.43 forward. The copy is checked against the installed `WanTransformer3DModel.forward` at build time by the
digest of its source (`head_tail.FORWARD_DIGEST`, `models/pinned_source.py`; identical in diffusers 0.40.0 to 0.43.0): a
changed or already-wrapped forward fails with the key named, so a diffusers bump cannot silently run a stale copy. A per-token
timestep (`[B, S]`, TI2V) runs the stock forward, logged once. Neither key: the stock forward, untouched. Refused at setup
(the Wan rows of `trainer.wan_key_refusals()`, before any model is built): context, tensor and pipeline parallelism, and
LoRA; also `compile_head_tail` with `sharding: ddp | zero1` and either key with `sharding: zero1_flat` on several ranks
(`head_tail.check_sharding`: under `zero1_flat` a weight is waited in a forward-pre-hook of the module that owns it, and the
linear form reads the patch embedding's weight without calling that module while the compiled head puts the hook inside the
traced region; use `zero3` or `zero2`). Refused at build: a patch embedding or `proj_out` that is not the plain module (quantized, LoRA-wrapped, DTensor).
The first forward logs which path ran. No kernels, no environment variables.

## Wan 2.2 A14B (two timestep experts)

`models/wan/a14b.py`, model name `wan2_2_a14b` (T2V; subclass of the Wan 2.1 model, same VAE, UMT5 conditioning, FSDP
units, quantization filters and FLOPs). Wan 2.2 A14B is two 14B transformers split by noise level: `transformer`
(high noise) and `transformer_2` (low noise). Stock diffusers' `WanPipeline` runs `transformer` when
`t >= boundary_ratio * 1000` and `transformer_2` otherwise (`boundary_ratio` 0.875 as released), i.e. in sigma
(`t = sigma * 1000`): `sigma >= boundary_ratio` is the high-noise expert, the boundary itself included.

**Training decision: one expert per run** (the AutoModel recipe's two-stage finetune, which Primus's AutoModel backend
(PAM, `examples/automodel`) follows; the diffusers pipeline fixes the routing rule above).

* `model.config.stage: high_noise | low_noise` selects the expert (`transformer` / `transformer_2`). The other expert
  is never loaded, so memory, FSDP2 sharding, the optimizer and the checkpoints are those of a Wan 2.1 14B run.
* The timestep sampler is restricted to the expert's window, `[boundary_ratio, 1]` or `[0, boundary_ratio]`, by the
  trainer (`PrimusDiffusionModel.sigma_window()`). `model.config.sigma_window_mode` picks how: `truncate` (default)
  draws from the scheme's distribution conditioned on the window; `clamp` is the AutoModel / PAM behaviour and puts every
  out-of-window draw on the boundary sigma (with shift 3.0 and boundary 0.875: 70 % of the high-noise and 30 % of the
  low-noise draws). **The loss curves only match PAM / AutoModel with `clamp`**; the default differs from them on
  purpose. The window is intersected with the timestep sampler's own sigma range (`[0, 1]` for `profile: generic`; there
  is no `sigma_min` / `sigma_max` option) and the result is logged; an empty intersection is refused when the model is
  loaded.
* Rank-identical by construction: the expert and window come from the configuration every rank reads; no step picks an
  expert from data, so every rank runs the same FSDP units and no collective can mismatch. Training both experts in
  one run would need a per-step choice from a generator shared by all ranks and 2x the parameter, gradient and
  optimizer memory; it is not offered (the two runs share nothing and can run side by side).
* `profile: wan_reference` is the Wan 2.1 recipe and is refused; the presets use `generic` with
  `timestep_scheme: shifted`, `shift: 3.0` (PAM's `wan2_2_t2v_a14b_480p29f-BF16-pretrain.yaml` has no loss weighting; upstream AutoModel's
  `wan2_2_t2v_flow.yaml` sets `use_loss_weighting: true`, i.e. 1 + 3 * sigma, so its loss values differ).
* `model.config.boundary_ratio` (required for a hub id; else read from the sidecar of a bare expert directory or the
  pipeline's `model_index.json`).
* `load` refuses a `model.config.subfolder` that names the other expert's stock folder (`transformer` with
  `stage: low_noise`, `transformer_2` with `stage: high_noise`) when the pipeline's `model_index.json` lists a
  `transformer_2` with a class or cannot be read, as for a hub id (a stock pipeline directory has no sidecar that would
  tell, so the wrong expert would train silently; a readable index that lists none, as in a Wan 2.1 pipeline or a
  single-expert Wan 2.2 one that writes `[null, null]`, takes the subfolder as given), a `load_from_pretrained_path`
  that is itself the other expert's stock
  folder (a `transformer` or `transformer_2` directory inside a pipeline directory whose `model_index.json` lists a
  `transformer_2` with a class, without a `primus_wan.json`: it takes its expert from the folder name, and a `stage`
  that says the other expert is refused), and any `model.config` key it does not read (a misspelled `sigma_window_mod`, say), with a did-you-mean hint.

Checkpoints and export. A run writes its expert in stock diffusers layout (`final/`, `step_N` for resume; a bare
`WanTransformer3DModel` directory) plus the `primus_wan.json` sidecar with `stage` and `boundary_ratio`. A resume (and a
load from `final/`) refuses a checkpoint of the other expert or boundary. To get one diffusers pipeline from the two runs:

```python
from primus.backends.diffusion.diffusers.models.wan.a14b import assemble_pipeline
assemble_pipeline("wan22_trained", high_noise="run_high/final", low_noise="run_low/final",
                  base_pipeline="/models/Wan2.2-T2V-A14B-Diffusers")  # vae, text_encoder, ... are linked
```

`wan22_trained/transformer` and `transformer_2` are the two experts, `model_index.json` carries `boundary_ratio`, and
the layout is what stock `WanPipeline.from_pretrained("wan22_trained")` reads (symlinks unless `copy=True`). A CPU test
loads an experts-only assembled tiny directory with `WanPipeline.from_pretrained(..., vae=None, text_encoder=None,
tokenizer=None, scheduler=None)`; loading with the real VAE, text encoder and scheduler (`base_pipeline=`) is NOT yet tested.
**LoRA runs cannot be assembled** into a two-expert pipeline: their `final/` holds only the adapter and
`assemble_pipeline` refuses it (no `config.json` in that directory).

Presets (`examples/diffusion/configs/MI355X/`): `wan2.2_t2v_a14b_diffusers-pretrain.yaml` (encoded latents, `performance`
policy and flash attention as the Wan 2.1 14B preset; low-noise expert via `overrides.model.config.stage`) and
`wan2.2_t2v_a14b_diffusers-synthetic-480p29f-pretrain.yaml` (the counterpart of PAM's `wan2_2_t2v_a14b_480p29f-BF16-pretrain.yaml`:
synthetic 16 x 8 x 60 x 104 latents, 2 samples per GPU; `conservative` base variant like the other measurement recipes);
`wan2.2_t2v_a14b_diffusers-automodel-parity-480p29f-pretrain.yaml` is the same cell with AutoModel-style choices
(`performance` policy, full AC of all blocks keeping the self-attention, fused qkv, FFN-up and fused FFN-down outputs,
`reshard_after_forward: false`, bf16 reduce and all-gather incl. the root, `fused_qkv`, `patch_embed_linear`,
`compile_head_tail`; opt-in keys, no other preset changes). It is a diffusers-backend preset, not the AutoModel
recipe: the YAML header lists the differences from the two 480p29f recipes (that recipe runs with
activation checkpointing off; `patch_embed_linear` and `compile_head_tail` have no AutoModel counterpart). **Unit-tested,
and run on MI355X GPUs as a short smoke run (finite loss and gradient norm at every step); no peak memory, step time or
convergence is claimed.** All three presets set
`primus_diffusion_parallel.activation_checkpointing: true`. AC is expected to be needed for Wan 2.2 A14B on one 288 GB
GPU (no run with AC off has been made); it costs some step time. The Wan 2.1 14B pretrain preset (32,760 tokens/sample)
sets it too: a run of that preset with it off ran out of memory in the first forward.

## Flux (MLPerf recipe on the diffusers layout)

`models/flux/`: `PrimusFluxTransformer` (stock unfused `FluxTransformer2DModel` layout), `convert.py` (native <-> diffusers
weights, both directions), `init.py` (TorchTitan init: the native rules, drawn in the native order on the native fused shapes; the unit tests check the rules, not equality with the native model), preset
`primus/configs/models/diffusion/flux.1_schnell_diffusers.yaml`, parity harness `tools/diffusion_parity/flux.py` (outside the package; it imports the native backend, the package does not).

* **What trains.** The Flux model trains with `primus_diffusion_objective.name: flux_mlperf` on Flux-layout data
  (`data.source: flux_precomputed`, or `synthetic_latents` with `pooled_dim`). Other combinations stop at the first batch
  with an error: `flow_matching` refuses that data (its `latents` are posterior means), `dpo` has no Flux data source (the
  Flux adapter reads `t5_encodings`, `clip_encodings` and `mean`, so DPO on a latents batch ends in a `KeyError`), and
  a dev model (`variant: dev`, or a FLUX.1-dev checkpoint, i.e. a model whose config has `guidance_embeds: true`) needs a
  `guidance` value that no data source or objective supplies. The preset is the schnell variant.
  To start from a stock diffusers checkpoint instead of the TorchTitan init, use a copy of the preset without `init`,
  `variant` and `qk_norm_eps`: the loader refuses `init` and `variant` whenever they are present, even as null, and an
  override cannot delete a key; `qk_norm_eps` is not refused, but `qk_norm_eps: null` would change a stock checkpoint's QK-norm
  epsilon from 1e-6 to about 1.19e-7. Put the copy in `primus/configs/models/diffusion/` and name it in `model:`: a config's
  `model:` file name is looked up in that directory, and a path that leaves `primus/configs/` is refused.
* **MLPerf mode** (`primus_diffusion_mlperf.enable: true`, package `diffusers/mlperf/`): the `flux_mlperf` objective, validation,
  the MLPerf log and stop at the target. Not validated on a GPU yet (CPU tests only).
  * *Objective* (`primus_diffusion_objective.name: flux_mlperf`, `models/flux/objective.py`): samples the posterior itself
    (`mean + exp(0.5 * logvar) * eps` in bf16, then `(x - 0.1159) * 0.3611`, then 2x2 packing; the batch's `latents` is
    ignored), `t` drawn in float32 on the CPU and cast to bf16, `x_t = (1 - t) x0 + t noise`, loss `mse(sum) / numel`;
    evaluation uses `t = timestep_id / 8`. Draws come from the loop's per-rank generator (checkpointed, rank-distinct): on CPU
    they make the same calls in the same order as native, so they should equal native's for equal seeds (the unit tests check the
    generator use and the loss, not equality with the native model); on CUDA they are CPU draws moved to the device, so
    statistically the same as native's device RNG, not bitwise. The objective options of flow matching (`profile`, `timestep_scheme`,
    `shift`, ...) are refused next to it. An MLPerf YAML uses `stage: pretrain` (the objective declares it; `posttrain`
    still works, it is only a label). `primus_diffusion_flux.noise_ahead` (default false; read by this objective only, refused
    with another one) draws the next micro-batch's `eps`, noise and `t` at the end of the current `compute_loss`, so their
    pinned host-to-device copies are issued before the optimizer step instead of after it: with `sharding: zero1_flat` and the
    copy-engine all-gather (`all_gather_backend: rccl_sdma`) the copies of a step's noise otherwise queue behind the
    all-gather calls the optimizer step launched, and the forward cannot start before its noise exists. The generator is put
    back after the early draw and moved on when the draw is used, so a checkpoint sees the key-off generator state and every
    tensor is bit for bit the key-off one; a resume, a reseed, an evaluation or a changed batch shape draws in place. One
    early draw of the last step is never used. Nothing else changes with the key off. The key moves the noise copies only:
    it helps when the batch is already on the device (`primus_diffusion_data.synthetic.device_resident: true`, or
    `primus_diffusion_data.device_lookahead: true`, which copies the next batch before the optimizer step); otherwise the
    engine issues the batch's own pinned copies at the start of the forward, after the optimizer step, and they queue behind
    the same gathers. `prefetch_to_device: true` does not avoid this: its prefetch thread copies the batch and then waits on the
    host for that copy (`ev.synchronize()`), behind the same gathers, so the wait moves to the host and the training thread still
    waits for its batch. `run_summary.json` carries
    `noise_ahead` (`early_drawn`, `early_taken`, `early_dropped` of rank 0; `null` with the key off): with the key working
    `early_taken` is `early_drawn - 1` and `early_dropped` is 0 (the MLPerf warm-up's own early draw is cleared when the warm-up ends, so it is not counted), and a run whose draws are all dropped is a key-off run.
  * *Data*: `data.source: flux_precomputed` with `sharding: contiguous`; MLPerf mode forces the sample counts
    (`primus_diffusion_mlperf.train_samples` / `eval_total_samples`, default 1,099,776 / 29,696) and refuses
    `mlperf_counts: false`. Validation reads `primus_diffusion_data.eval_path` through a private source that is rewound
    before every evaluation and is never part of a checkpoint.
  * *Run*: header and disclosure events and `INIT_START`; warm-up (`warmup_train_steps` / `warmup_val_steps`, run on
    synthetic batches and undone: gradients are dropped without an optimizer step, RNGs restored, so weights, optimizer,
    schedule and data position are untouched); `INIT_STOP`, `RUN_START`, `BLOCK_START`; every
    `ceil(eval_interval_samples / global batch)` steps `BLOCK_STOP`, `EVAL_START`, the validation loss over all
    `eval_total_samples` (sum and count all-reduced, a count mismatch raises), `EVAL_ACCURACY`, `EVAL_STOP`; at loss <=
    `target_eval_loss` the time-to-train events and `RUN_STOP` success, and the loop ends at the next step (the `stop`
    action of `check_step`: that step's gradients are dropped). Evaluation noise comes from its own generator seeded by
    `(training.seed, dp_rank, evaluation index)` and never advances the training generator (native draws it from the global
    RNG). The lowest-precision disclosure is derived from `primus_diffusion_precision` / `_attention` / `_parallel`;
    `clear_caches` and `config_filename` have no default (the log must state what the launcher did). `mlperf_logging` is
    imported only in this mode. The `primus_diffusion_mlperf` section, the objective name and the ignored objective options
    are also validated at `DiffusersTrainer.setup()` (the callback's `on_setup`), before the model is built. Leave `training.output_dir` unset for a timed run (the loop would save and export after the
    stop) and give `primus_diffusion_mlperf.output_file`. The log holds one run: by default
    (`primus_diffusion_mlperf.log_exists: refuse`) every rank refuses a log file that is not empty at setup, so in a run of several
    nodes every rank stops with the same message, and rank 0, the only writer, checks again where it opens the file, after a barrier
    (mllog appends, and the checker rejects two `RUN_START`s), so a relaunch needs a new path. Every rank looks at the path, so on
    several nodes it has to be one that every node sees (`run_with_docker_slurm.sh` puts it under `LOGDIR`, which its nodes share).
    `log_exists: append` lets the run append instead. It is for a launcher that records the file's size before each trial
    and cuts the trial's part out afterwards, as `examples/mlperf/flux1/run_with_docker_slurm.sh` does for its `NEXP` trials
    in one `MLLOG_OUTPUT_FILE`: the file then holds every trial, so only each trial's slice (one header, one `RUN_START`) goes to
    the checker. A hand run that sets `append` gets no protection against a second `RUN_START` in the file.
  * *Refused in this mode*: resuming (a complete checkpoint in `training.output_dir` with `checkpoint.resume` on, the default,
    is refused at setup, and a step > 0 at `on_train_begin` is the backstop; the timer, the evaluation index and
    the data position would not be those of a fresh run), the loss-spike guard, `spike_factor > 0` with any `spike_action` (a rollback reloads a checkpoint and rewinds the
    timed run, a skip leaves `samples_count` ahead of the updates; refused at setup), a non-bf16 compute dtype or objective dtype (sigma / t and the noise are bf16 as native; there is no `sigma_dtype` option), and, for `submission_division: closed`, an
    optimizer / clip / evaluation cadence that differs from the reference, and a start the reference does not use
(`model.config.load_from_pretrained_path`, `model.config.init: default`, `model.config.variant` other than `schnell`,
any non-empty `model.config.arch` (an override of the model's shape, even one whose values equal schnell's), LoRA with
`primus_diffusion_lora.rank > 0`, a `model.config.seed` that differs from `training.seed`; all refused at setup, the open
division may use them). `evaluation_frequency` is logged as
    `ceil(262144 / global batch) * global batch`. A non-finite gradient norm raises (`FloatingPointError`) instead of the
    engine's usual skip of the step (`EngineConfig.skip_nonfinite_grad` is turned off at the end of `on_train_begin` and restored at the end of the run). Warm-up uses synthetic batches (`warmup_text_len`,
    `warmup_latent_size`) and reads no dataset sample. The comm-precision disclosure is `fp32` unless
    `bf16_all_gather` is on or the module is bf16 (`zero1_flat` with more than one rank is `bfloat16`: bf16 buckets and a bf16 reduce-scatter, with `reduce_dtype` unset as well); an unlisted `parallel` / `precision` / `attention` option is refused
    rather than guessed. After a stop, the final checkpoint's data cursor is one step ahead of the last update.
* **Status: the model, data source, objective, sync-free loop, precision recipe and MLPerf mode exist; the MLPerf-mode
  recipe YAML (an example config that sets `primus_diffusion_mlperf`) is still missing.**
* **Init** (`init: torchtitan`) uses `model.config.seed`, which defaults to `training.seed` when unset (Flux only; skipped with `load_from_pretrained_path`; without either seed it is an error, and a missing `training.seed` is not defaulted to 0 here although the trainer itself uses 0) and
  is drawn on `init_device` (default: the run's device, the CPU in a gloo run, else the current CUDA device) with that device's generator, as native does; the CUDA and CPU
  streams differ. `init: default` (the stock diffusers init) draws from the global generators, which the trainer seeds with `training.seed` (0 when unset) before the
  build: the same weights on every rank and in every process. A full-size model is 48 GB in fp32 on that device. `init_device: cpu` keeps the GPU free but costs 48 GB of
  host memory **per process** (8 ranks: 384 GB), so use it only for a single process.
* **QK-norm epsilon**: `qk_norm_eps: null` is the native `nn.RMSNorm(eps=None)` (aten uses its fp32 compute eps 1.19e-7, also
  for bf16); absent keeps the stock diffusers 1e-6. It is not part of the diffusers config: `save_pretrained` writes it to
  `primus_flux.json` next to the weights and `load` reads it back (stock diffusers ignores the file).
* **Parity**: `tools/diffusion_parity/tests/test_flux_parity.py` (CPU, tiny) and `test_flux_gpu.py` (one GPU,
  full size; run by hand on a GPU). fp32 is the correctness gate (rel < 1e-4); bf16 is judged against an fp32 reference
  built from the same bf16-rounded weights, because two correct bf16 implementations differ by rounding noise.

### Reporting a loss-trajectory comparison against native

On a GPU the diffusers Flux objective draws its noise (`eps`, `noise`, `t`) on the **CPU** generator and moves it to the device;
native draws `eps` / `noise` from the device RNG and `t` from the CPU RNG. The two are statistically equal, **not
bitwise**, so a comparison of loss curves is a statistical one (compare distributions and the trend, not step-by-step
values). **Each report must state which device each variant draws its random numbers on** (and the seeds).

For a diagnostic where both variants must see the same random numbers, use the lockstep mode in `tools/diffusion_parity/flux.py`: wrap the
objective in `GlobalRngObjective(objective)` (it calls the objective with `generator=None`, so it draws from the global
RNGs as native does) and seed with `seed_global_rngs(seed, dp_rank)` (native re-seeds at its first `forward_step` with
`seed + 100 * dp_rank`). Conditions: native's train warm-up advances the RNG while the diffusers MLPerf warm-up restores it (run the
native variant without train warm-up, or re-seed after the same number of draws); native eval draws from the global RNG while diffusers
eval has its own generator, so the streams diverge after the first evaluation in the window; the MLPerf callback refuses the
wrapper, so lockstep is outside MLPerf mode only. The draws are not checkpointed.

## Data

Sources are registered by `data/register.py` (`data.source` picks one, `data.path` the dataset) and read the options of
`primus_diffusion_data`. No environment variables.

| Source | Reads | Notes |
|---|---|---|
| `latents` | the encoded-Wan cache: `<path>[/<split>]/metadata.json` + `metadata_shard_*.json` + `<W>x<H>/<name>.meta` (`torch.save` dict with `video_latents` `[1,C,T,H',W']`, `text_embeddings` `[1,L,D]`, `prompt`, `video_path`) | compact index: an int32 shape id and the `.meta` basename (fixed-width bytes, ~45 B) per sample, built by every rank from the shard JSON one shard at a time (nothing is written next to the dataset); prompts are not kept, they are read with the sample; whole files are read, in shuffled order (random per file, sequential inside), by `read_threads` threads into pageable CPU tensors |
| `synthetic_latents` | no dataset: random bf16 latents and text of the shape in `primus_diffusion_data.synthetic` (`latent_c`, `latent_t`, `latent_h`, `latent_w`, `text_len`, `text_dim`; `pooled_dim` selects the Flux layout and `latent_t` is then omitted; `per_step`, `device_resident`), for step-time and memory runs | no IO and no loader thread. The batch is a pure function of `(seed, dp_rank, step)`; with `per_step: false` (default) each rank builds one batch and reuses it (zero data cost), with `true` it draws a new batch every step on the host. `device_resident: true` (needs `per_step: false`) copies that one batch to the GPU once, same values, no per-step unpinned host copy. The video layout goes through the model's adapter like a `latents` batch; the Flux layout needs the Flux adapter. Shapes have no defaults. Wan 2.1 14B cells: `16 x 8 x 60 x 104` is 12,480 and `16 x 24 x 60 x 104` is 37,440 tokens per sample (text 512 x 4096); Flux schnell 256 x 256: `16 x 32 x 32`, text 256 x 4096, `pooled_dim: 768`. Position = batches handed out; resume checks seed, rank, batch size and shape |
| `preference_pairs` | two `latents` datasets of the same prompts: `data.path` (chosen) and `data.rejected_path` (rejected) | for `dpo`; the batch gets `rejected_latents` (and `rejected_conditioning` when its embeddings differ). Both are read with the same `primus_diffusion_data` settings, so they must contain the same `.meta` file names in the same order: checked at construction (count, shape and name per sample), and again on every batch (bucket shape, prompts, latent shape). State and skip move both sources together |
| `flux_precomputed`, `flux_precomputed_eval` | the MLPerf Flux arrow dataset (`load_from_disk`: `t5_encodings` `[256,4096]`, `clip_encodings` `[768]`, `mean` / `logvar` `[16,32,32]`, bf16; the validation set adds an integer `timestep` in 0..7, required) | registered by `models/flux/data.py` (imported with the `flux` model). Batch `{"latents", "conditioning", "mean", "logvar", "requires_posterior_sampling": True[, "timestep"]}` (the stock `flow_matching` objective refuses that marker: `latents` is the posterior mean, not a sample, so train with an objective that samples `mean` / `logvar`): the Flux adapter returns the packed, normalized posterior mean as `latents` and keeps `mean` / `logvar` in the batch for an objective that samples the posterior itself. Extra options: `sharding` (`default` | `contiguous`: rank `r` reads `[r*N/D, (r+1)*N/D)` in dataset order, no shuffle, `N % D == 0` checked, same order as native's contiguous sampler, resume by position, a different `dp_size` is refused), `prompt_dropout` + `empty_encodings_path` (`t5_empty.npy`, `clip_empty.npy`; dropout draws come from a generator seeded by `(training.seed, dp_rank, epoch, step)`, and the seed and rate are part of the resume fingerprint: deterministic and resumable, an intended difference from native's Python RNG), `pin_memory` (stacked tensors allocated pinned), `prefetch_to_device` (H2D copy and adapter in the prefetch thread on a side stream; the thread waits on the host for its copy, so it does not move the copy ahead of the all-gathers of `zero1_flat` with `rccl_sdma`: use `device_lookahead` for that, the two are refused together), `mlperf_counts` (assert 1,099,776 train / 29,696 validation samples), `eval_path` (the eval source: one pass, contiguous, every sample once; batch size `primus_diffusion_mlperf.eval_batch_size` when set). Defaults differ from native: `sharding` is `default` (set `contiguous` for MLPerf) and `drop_last` is true (native's DataLoader keeps the short last batch; no difference for the MLPerf counts with power-of-two data-parallel size x batch size). These keys are ignored by the other sources, except `prompt_dropout` and `empty_encodings_path`, which `flux_online` reads too (the generic `online` source refuses a `prompt_dropout` other than 0 at setup, naming `flux_online`, instead of ignoring it) |
| `online` | raw samples from a reader (`primus_diffusion_data.online.clips_dir` + `captions`, or a `reader` callable), encoded on the fly by a VAE and a text encoder | the Wan batch layout (as `latents`). `primus_diffusion_data.online: {route: wan, model: <local pipeline dir>, ...}` selects the in-tree Wan route (`AutoencoderKLWan` + UMT5, `data/encoders.py`) and needs `normalize_latents: true` (checked); a `reader` / `vae` / `text_encoder` callable replaces its role. Unit-tested on the CPU (fake and tiny encoders); see "Online encoding" below |
| `flux_online` | the same raw samples (images), encoded on the fly by `AutoencoderKL` + T5-XXL + CLIP-L | registered by `models/flux/online.py` (imported with the `flux` model); `primus_diffusion_data.online: {route: flux, ...}`, or callables (a VAE with `posterior(pixels)`, a text encoder with `encode_flux(prompts)`). Batch contract of `flux_precomputed` (`{"latents", "conditioning", "mean", "logvar", "requires_posterior_sampling": True}`), so the same Flux objective consumes it. `prompt_dropout` + `empty_encodings_path` act as for `flux_precomputed` (same draws for the same seed, rank, epoch and step; the empty encodings replace the encoder output of a dropped sample; the seed and rate are part of the resume fingerprint when the rate is above 0); `online.route` must be `flux` |

Options (`primus_diffusion_data`): `batch_size` (1, per data-parallel rank), `seed` (0), `shuffle` (true), `bucketing`
(`shape`|`none`), `sync_shapes` (true), `drop_last` (true), `carry_leftovers` (false), `epochs` (0 = endless), `prefetch`
(2 batches, 0 = off), `read_threads` (4), `read_retries` (6), `retry_backoff_s` (1.0, doubles per attempt),
`retry_backoff_max_s` (30), `adapter` (`auto`|`model`|`none`), `normalize_latents` (false), `split` (`train`),
`text_len` (0 = the length of the first sample, 512 in the Wan cache; every batch is padded to it so shapes do not
churn), `text_encoder_device` (`auto`|`cpu`, online), `reader` / `vae` / `text_encoder` (online), `online` (the in-tree
encoder route: `route`, `model`, `clips_dir`, `captions`, ...; see `data/encoders.py`), `device_lookahead` (false).

`device_lookahead: true` keeps one batch ahead on the device: after the last backward of a step and before its optimizer step
the loop takes the next step's first micro-batch off the data stream and copies its host tensors to the GPU on the compute
stream, so the copies are issued before the optimizer step queues its all-gathers instead of after them (with `zero1_flat` and
`all_gather_backend: rccl_sdma` the batch's copies otherwise run on the copy engine behind the gathers, and the forward waits for
them). The values are the key-off values (the dtype is kept, the engine casts at use), and the data position moves when a batch
is handed to a step, not when it is staged, so checkpoints, resume, rollback and the end of the data behave as without the key.
Later micro-batches of a gradient accumulation are not staged. Refused before the first step: with `prefetch_to_device: true`
(two device paths for one batch), with `data.source: synthetic_latents`, and with a source that builds its batches on the
device or does not stream from the host (`online` on a GPU, `preference_pairs`); sources that read batches on the host
(`latents`, `flux_precomputed`) work. `run_summary.json` carries the key in `options`. The key changes the step time only when
the optimizer step queues copy-engine work (`zero1_flat` with `all_gather_backend: rccl_sdma`). With other sharding it changes
no value and keeps one more batch on the device. A step's `data_wait_ms` then includes staging the next step's batch.

**Batches.** Without a model adapter: `{"latents": [B,C,T,H',W'], "conditioning": {"text_embeds": [B,L,D], "text_mask":
[B,L] bool}, "prompts": [str], "video_paths": [str], "bucket": (height, width, frames)}`. For `latents`, `text_mask` marks
rows with any non-zero value (the cache zero-pads the text). The online source uses the text encoder's attention mask.

**How a model's conditioning adapter consumes the batch.** With `adapter: auto` (use it when the model has one) or `model`
(require it), `model.conditioning_adapter().adapt(raw)` gets the flat dict `{"latents", "text_embeds", "text_mask",
"prompt_embeds", "prompt_embeds_mask", "prompts", "video_paths", "bucket"}` (`prompt_embeds*` are aliases of
`text_embeds`/`text_mask`, the Qwen-Image names) and its `(latents, conditioning)` replace the first two keys (the extras
stay in the batch). The adapter is where a model normalizes latents and renames text fields. With
`normalize_latents: true` the source calls `conditioning_adapter(normalize_latents=True)` (the model's factory must take
that argument). An error raised inside `conditioning_adapter()` propagates; only a missing method or `NotImplementedError`
falls back to the raw batch. For `latents` the adapter runs on CPU tensors in the prefetch thread; for `online` it gets
**GPU tensors** (on the encoders' device). Either way it must be deterministic and free of collectives.

**Bucketing.** Samples are grouped by `(height, width, frames)`, so a batch has one shape. The order is a pure function of
`(seed, epoch)` built from numpy `default_rng(SeedSequence([...]))` permutations (a golden test pins it); which samples
share a batch does not depend on the number of ranks. Rank `r` of `dp_size` takes every `dp_size`-th batch of the epoch
plan (`data_source.dp_slice`), so slices are disjoint, cover the plan and have equal length; context-parallel ranks share
`dp_rank` and read the same samples. With `sync_shapes` all ranks see the same shape at a step.

**What `sync_shapes` drops.** A bucket is used in rounds of `dp_size` batches, so it needs `batch_size * dp_size` samples
per epoch; the remainder (fewer than that) is *dropped for the epoch* and a bucket below the minimum is *excluded*
entirely. Rank 0 logs a warning per epoch with the per-bucket `samples / used / carried`; `source.stats()` returns the
same and `state_dict()` carries `dropped_samples` and `excluded_shapes`. `carry_leftovers: true` (needs `drop_last`) turns
each bucket into an endless shuffled stream, epoch `e` taking window `[floor(e*n/u)*u, floor((e+1)*n/u)*u)` with `u` the
samples per round: leftovers lead the next epoch, nothing is lost over time, and a small bucket is used every few epochs
(a sample can then sit in two passes of the stream inside one epoch, even twice in one batch). It is closed-form, so a
resume needs no replay. Step-time and MFU estimates assume equal shapes across ranks, true with `sync_shapes`.

**Exact resume.** `state_dict()` is `{epoch, position, seed, batch_size, dp_rank, dp_size, num_samples, fingerprint, ...}`;
`position` counts batches the loop **received**, never the ones the prefetch thread loaded ahead. `iter(source)` always
starts from the current state: after `load_state_dict` it continues mid-epoch exactly, and calling `iter` again after
consuming N batches continues at N (the earlier iterator ends, its prefetched batches are dropped). `skip(n)` moves the
position without reading; the loop's rollback uses it (load, skip, iter) and falls back to reading `n` batches for a
source without it. `fingerprint` hashes the shard names and sizes and the index arrays: a resume against a different
dataset, seed, batch size or plan option raises. A different `dp_size` also raises (checkpoints hold the data state per
data-parallel rank), except without `sync_shapes` and `carry_leftovers`, where the global batch order does not depend on
`dp_size` and the position is remapped from the consumed global offset `position * dp_size_old` (exact when it is a
multiple of the new `dp_size`, else it raises).

**Forward randomness.** The model and the LoRA adapters are initialised with one seed on every rank, so the replicas
agree. After the engine is built, the trainer seeds the process-wide generators with
`training.seed + dp_rank` plus a fixed offset: what the forward pass draws (LoRA dropout, any module with dropout) differs
between data-parallel ranks and is shared by the ranks of a model-parallel group (the ranks that share a data-parallel
position: the context-parallel ranks, and any tensor- or pipeline-parallel ranks where those exist). The `rng` state of
a checkpoint holds that stream (CPU, and CUDA once it is initialised) next to the noise generator, in the file of one
rank of each model-parallel group and pipeline stage (`providers_dp<k>.pt` for stage 0 and for a run without a
pipeline, `providers_dp<k>_pp<s>.pt` for a later stage `s`), and the other ranks of that stage load it. After a resume
every stage therefore continues its own stream, also when the stages draw different amounts; a resume under another
pipeline size is refused, as for the weights. A checkpoint says that each stage kept its own (`providers_per_stage` in
`trainer_state.pt`), and a stage's file missing from such a checkpoint is an error. A checkpoint from before, with no such
record and stage 0's file only, still loads: a later stage reads that file, with a warning, and so does not continue its
own stream bitwise. A checkpoint from before the
process-wide generators were saved holds the noise generator only and loads as it did, leaving them as they were
seeded. A rollback reseeds the process-wide
generators together with the noise generator, so the replay does not draw the dropout masks of the window it replaces.
The count of rollbacks that picks the new stream is saved in the checkpoint, so a resumed run continues it and its next
rollback draws a new stream; an older checkpoint starts the count from 0.

**End of data.** With `epochs > 0` the source ends; the loop treats that as a clean end of run (an incomplete gradient
accumulation is dropped, then the final save and export run). A rollback whose skipped window reaches the end ends the
run cleanly at the checkpoint step. A run that ends right after a rollback, by this end of the data or by a guard's stop,
saves that checkpoint step again before it exports, with the data position past the dropped window and the noise
generators reseeded as the rollback left them, so a resume does not replay the window that caused the rollback. The new
state is written beside the old directory, into `step_N.resave`, and swapped in when complete: `step_N` is renamed to
`step_N.deleting`, `step_N.resave` to `step_N`, the directory is flushed, the old copy removed. The old checkpoint stays
the newest complete one until then, so a crash in the write or in the swap leaves one complete checkpoint to resume. The
next start that resumes (`checkpoint.resume` on, as it is by default, or under the restart wrapper, which settles before
every launch) puts a complete `step_N.resave` whose `step_N` is gone in place and removes every other `.resave` and
`.deleting`, before it picks the newest checkpoint; a start with `checkpoint.resume: false` outside the wrapper leaves
them. No loader, retention pass or restart wrapper takes one of these directories for a checkpoint: the retention pass
sweeps a leftover `.deleting`, and the wrapper settles both names.
`checkpoint.final_save: false` skips this save along with the rest of the end-of-run work: the run then ends with the old
directory, and a resume replays the dropped window.

**Shared filesystems.** Only transient errors are retried (`OSError`/`EOFError`, truncated or half-written zips) up to
`read_retries` with doubling backoff capped at `retry_backoff_max_s`, then `DataReadError`; deterministic failures
(a `weights_only` refusal, a file whose latent shape disagrees with its index row) raise at once. Every later `next()`
raises the same error again (no hang, with or without prefetch); a new `iter()` retries from the same position. Samples
are never skipped (that would change the order). Read threads are daemon threads, closed with the iterator. The read path
was validated on a local NVMe dataset, not a shared filesystem.

**Online encoding.** `reader`, `vae`, `text_encoder` are `"pkg.module:callable"` called as
`callable(config=..., device=...)` (or come from an in-tree route, below); contracts and the threading model (device bound in the prefetch thread, a dedicated
CUDA stream with event synchronisation and `record_stream` on the consumer side; both streams share the GPU's compute, so a compute-saturating encoder gains nothing from overlap, a dedicated `torch.Generator` seeded from
the batch's sample indices so the noise of sampled latents resumes exactly, up to the encoder's own GPU rounding, and the global RNG is untouched) are in `data/online.py`. The Wan VAE posterior std is small (median about 1e-4 on the test clip), below the float16 resolution of the latents, so `online.sample: true` draws the sample in float32.
The encoders are resident frozen modules (a T5/UMT5-XXL takes its parameter count times the dtype size on every rank: two
bytes per parameter in bf16 on the GPU, four in float32 on the host with `text_encoder_device: cpu`, twice as much, and
every rank holds its own copy; the `online` dtype keys `vae_dtype` and `text_dtype` apply on CUDA only, and an explicit
dtype is ignored off CUDA). The Megatron-side `AutoencoderKL` (2D Flux image VAE) and `T5XXLEncoder` (no attention mask) do not fit
Wan video or this contract and are **not** wrapped.

The in-tree routes (`primus_diffusion_data.online.route: wan | flux`) are in `data/encoders.py`: `AutoencoderKLWan` + UMT5
(with the tokenizer attention mask) for Wan, `AutoencoderKL` + T5-XXL + CLIP-L for FLUX, loaded from the subfolders of a
pipeline directory (`model`) or from per-component paths. Its module docstring is the reference for the options, for what is
the same as AutoModel's preprocessing and what differs on purpose (the Wan VAE encodes the posterior mean, as AutoModel
does; `primus_diffusion_data.online.sample: true` samples it instead, which is not the same data as an AutoModel cache of
the same clips, and `sample: true` is refused on the `flux` route, whose objective samples `mean` / `logvar` each step; no VAE
tiling or slicing; the first `frames` frames of a clip, not an even spread; FLUX caches `mean` / `logvar`), for the
defaults (FLUX `t5_max_length` is the tokenizer's 512, the MLPerf Flux data use 256; Wan `text_max_length` is 226) and for
multi-rank runs (give `model` as a local directory, not a Hub id). Every rank loads its own copy of the encoders.
Each route has its own option list: `route: flux` refuses `sample`, `text_max_length`, `frames`, `height` and `width`, and
`route: wan` refuses `t5_max_length`, `clip_max_length`, `text_encoder_2_path`, `tokenizer_2_path` and `size`, at setup,
instead of ignoring them.
The reader refuses a caption that is not a string (a `null` would be encoded as the prompt "None"), naming the line and file.
Captions are matched to files by base name: two captions with the same base name are refused, and files and captions without a partner are
not used and logged with both counts. Its resume fingerprint hashes the names and captions of every file it uses, so a resume on changed captions or other files is refused (a file
replaced under the same name is not detected: the pixels are not hashed, so the resume continues on the new pixels; keep the files of a run as they are, or rename a replaced file).

## Samplers, DPO and weight export

Each area has a `register.py` (found by `components.load_all`) and declares one options section; no environment variables.
`load_all` is strict: a component package whose `register` fails to import raises (all packages are core; one may be non-strict only by being listed in `components.OPTIONAL_PACKAGES`). After the imports it also checks that each core package registered what it provides (`components.REQUIRES`) and that none of them is missing. A run with more than one rank asserts after the build that the model is FSDP-wrapped (`trainer.assert_sharded`, unconditional: nothing else synchronises the ranks); any future engine entry point other than `DiffusersTrainer` must call it too.

**Samplers** (`samplers/`, section `primus_diffusion_sampler`). `FlowMatchSampler` implements `protocols.Sampler`:
`sample(predict, noise, conditioning, num_steps=..., negative_conditioning=, guidance_scale=, generator=, record_trajectory=)`
and `replay_log_probs(predict, trajectory, conditioning)`. `kind: ode` is Euler on the diffusers
`FlowMatchEulerDiscreteScheduler` schedule (pass the pipeline's `scheduler.config` and `mu` to match Qwen-Image's dynamic
shifting; configs of other scheduler classes are rejected, and Wan 2.1's released UniPC pipeline is substituted by Euler
with the same shift, a different solver and spacing, not a match to it; `sigma_schedule: linspace` for pipelines that pass `linspace(1, 1/N, N)`). `kind: sde` is the Flow-GRPO step
(`sde_type: sde`, or `cps`) with the log-probability of every step, reduced by `logprob_reduction` (mean, as Flow-GRPO and
VeRL-Omni; or sum). Classifier-free guidance evaluates the conditional and negative branch in one batch
(`samplers/batching.py` stacks the conditionings: tensors on dim 0; a shorter text is zero-padded and its `<key>_mask`
is rebuilt for both sides (None counts as all valid), padding without a mask key raises; lists such as Qwen `img_shapes`
are concatenated; a conditioning that cannot be batched raises); `cfg_renorm` rescales the
guided velocity to the conditional one's norm over the last axis (packed `[B, N, C]` latents only; Qwen-Image true-CFG). With `record_trajectory` the sample returns a `Trajectory`
(float32 states, sigma per step, log-probs, the schedule); `replay_log_probs` / `replay_step` recompute the log-probabilities
under another `predict` (the policy being trained), with gradients when the caller has them on. `DiffusersEngine.compute_log_probs`
calls it, and `engine.sample` runs the sampler under the engine's autocast. The recorded settings (guidance, reduction,
normalizer, noise level) travel with the trajectory and replay uses them. `sample` runs without gradients. Use `replay_step`
per step or per minibatch of steps for RL at scale: `replay_log_probs` keeps the graph of every step alive until backward.
The sampler keeps the state in float32 and does not round to bf16 between steps, unlike a bf16 pipeline.
The SDE step is adapted from VeRL-Omni `flow_match_sde.py` (Apache 2.0, (c) Bytedance Ltd.).
Options: `kind` (ode), `shift` (1.0), `sigma_schedule` (scheduler|linspace), `noise_level` (0.7), `sde_type`, `logprob_normalizer`
(true), `logprob_reduction` (mean), `guidance_scale` (off), `cfg_renorm` (false).

**DPO** (`objectives/dpo.py`, section `primus_diffusion_dpo`). Diffusion-DPO on the flow-matching error with the logits of
the Hugging Face diffusers `train_diffusion_dpo.py` (`z = beta * (ref_diff - model_diff)`, `loss = -logsigmoid(z)`, mean-MSE
per sample; that script defaults to `beta` 2500 for SD 1.5; the SDXL script scales by `0.5 * beta`). The default `beta` here,
2000, is not calibrated for flow matching: sweep it.
Batch: `latents` (chosen), `rejected_latents`, `conditioning`, optional `rejected_conditioning`, `loss_mask`. One noise draw and
sigma are shared by the pair; the policy and the reference each run one forward on the stacked batch. The reference is the
policy with the adapter off (`reference: lora_off`, the engine's `disable_adapter`; also works under FSDP2) or a frozen engine
role (`reference: frozen`, `reference_role`, added with `engine.add_frozen_role(name, module)`; `add_frozen_role(name)` with no
module copies the policy and is refused for sharded models, so a sharded run passes its own module or uses the LoRA-off
reference). `DPOObjective.from_engine(engine)` wires it. Options: `beta` (2000), `reference` (lora_off), `reference_role`
(reference), `label_smoothing` (0).
In the trainer: `stage: posttrain`, `primus_diffusion_objective.name: dpo`, `data.source: preference_pairs`, LoRA on
(`primus_diffusion_lora.rank > 0`), the default `reference: lora_off` and no `weighting`; anything else fails at setup with the
reason. `reference: frozen` stays an engine-API option: a frozen copy doubles the model memory and `add_frozen_role(name)`
refuses sharded models; `lora_off` needs no copy and is resume-safe (the base weights never change). The `preference_pairs`
datasets are checked at construction: same sample count, same shape and same `.meta` file name per sample. Throughput/MFU of a
DPO batch counts 3x the hook's per-sample FLOPs (policy forward+backward on both sides, reference forward on both; an estimate).
Example: `examples/diffusion/configs/MI355X/wan2.1_t2v_1.3b_diffusers-dpo-posttrain.yaml`.
Gap: pairs come from two aligned latent datasets (no pair-record format, no pair-aware shuffling or mixing), and `beta` is
uncalibrated.

**Export** (`export/`, section `primus_diffusion_export`). `engine.get_per_tensor_param(lora_only, dtype, to_cpu, rank0_only,
base_sync_done, layered_summon)` (or `export.exporter.export_tensors(model)`) yields `(diffusers name, full tensor)` one at a
time; unset arguments come from the options. Sharded weights are read as DTensors from `state_dict()` and gathered with
`full_tensor()` per tensor, so the extra memory is the largest tensor. The gather is a collective: every rank iterates in step;
all ranks get the full tensors unless `rank0_only` (the others gather and drop, yielding nothing); the consumer drops each
tensor before asking for the next. `dtype` casts before the gather. Full weights keep the module's names (`export_map()`
renames, also in LoRA names), so they load into a stock diffusers model. A LoRA run yields the adapter in diffusers LoRA naming
(`transformer.<module>.lora_A.weight`, loads with `load_lora_adapter(..., prefix="transformer")`) plus the PEFT config; with
`lora_only: false` or veRL's `base_sync_done=False` it yields the unmerged base weights (no config). `layered_summon` is accepted
and has no effect. Not supported: PEFT `modules_to_save` (adapter export raises) and tied weights (exported under each name).
Options: `dtype`, `to_cpu`, `rank0_only`, `lora_only` (unset: the adapter for LoRA runs). The trainer's end-of-training write
(`export/writer.py`) applies `dtype` and `lora_only` and always gathers to host memory on rank 0 (`to_cpu` / `rank0_only` describe a
streaming consumer and are overridden for a file).

## Resilience and metrics

Off by default, switched on from the YAML; no environment variables. Components register through
`resilience/register.py` and `metrics/register.py` (step callbacks and one step guard), so the trainer is unchanged
apart from the process-group timeout. Step callbacks run in ascending `priority` (resilience 50, metrics 100): the
straggler keys are in the metrics before throughput and MLflow see them.

`primus_diffusion_resilience`:

| option | default | effect |
|---|---|---|
| `async_checkpoint` | false | DCP `async_save`: the state is staged to CPU (blocking), writers run in the background, one save in flight; `COMPLETE` is written only after the writers finished on every rank (`engine.wait_for_checkpoint`); a re-save into the same directory first removes the old `COMPLETE` (the loop's end-of-run save after a rollback is written beside the old directory instead, see **End of data**). The loop waits for a pending save before resume, rollback and train end. `engine.checkpoint_stats`: `blocking_s` (what the loop was blocked, including the wait for the previous save, `wait_prev_s`), `total_s`. Host memory per save is about model + AdamW state (pinned/cached staging is a follow-up). The checkpoint gloo group uses `collective_timeout_s`, so a writer blocked on a dead peer fails instead of keeping the process alive. |
| `keep_last_n` | 0 (keep all) | checkpoint retention: keep the newest N **complete** `step_N` directories and delete older ones; applied after each save and after the final one (rank 0 deletes, then all ranks barrier). Never deleted: a directory without `COMPLETE` (an in-flight async save, a crashed save, `step_N.partial`), the newest complete checkpoint, and the rollback target. A directory is renamed to `step_N.deleting` before it is removed, so an interrupted deletion cannot leave a half-deleted checkpoint (leftovers are swept on the next prune). A checkpoint written again at the step of an existing one (the end-of-run save after a rollback) goes into `step_N.resave` and is swapped in when complete, so the old one counts as the newest complete checkpoint until then; retention does not take `.resave` for a checkpoint, and the next start that resumes (or the restart wrapper) removes a leftover one. With async saves up to N+1 directories exist while one is in flight. A failed deletion is logged and does not stop the run. |
| `keep_every_n_steps` | 0 (off) | with `keep_last_n`: also keep every checkpoint whose step is a multiple of this (e.g. milestones). Needs `keep_last_n >= 1`. |
| `hang_timeout_s` | 0 (off) | watchdog: no progress within this many seconds -> faulthandler stack dump (`<output_dir>/heartbeat/stacks_rank<r>.txt`, stderr) and abort with exit status 86 (`torchrun` lists that status in its error table and exits with 1, so a restart wrapper around `torchrun` sees a hang as any other crash). Progress is a step begin/end, every micro-batch, and the end of a long operation; the watchdog is **paused** while the loop saves, waits for a save, reloads (resume, rollback) or does the final save and export, so those never trip it (a hang inside them is left to `collective_timeout_s`). Stall sources to size the timeout for: the first step (kernel warm-up, compile), one step of a large gradient accumulation if micro-batches are slow, a slow data loader, a stuck collective, a dead peer. The thread starts with the first step, so what runs before it (the MLPerf warm-up, the MLflow setup) is not counted. The thread stops at train end and on an exception. A heartbeat file `heartbeat_rank<r>.json` (wall time, step, seconds since progress) is rewritten every `heartbeat_interval_s` (10). |
| `collective_timeout_s` | torch default | timeout of the process group, applied when the trainer creates it (and of the checkpoint group). |
| `straggler_interval` | 0 (off) | every N steps all-gather each rank's mean step time (one scalar, only with more than one rank), log the slowest rank and the spread, add `straggler_max_s`/`straggler_spread` to the metrics. Under FSDP every layer synchronizes the ranks, so step times converge to the slowest rank's: the spread mostly shows host and data-loading jitter before the first collective, **not** slow GPUs (a per-rank compute time with CUDA events is a follow-up). |
| `spike_factor` | 0 (off) | must be > 1 (0 = off). A loss above `spike_factor` x the running median (`spike_window`=50 accepted losses, at least 1 and not below `spike_min_steps`, which is refused otherwise: the median would never be taken; `spike_min_steps`=10 before any decision, 0 = no warm-up) or a non-finite loss is a spike (a non-finite loss is one even during the warm-up). With 0 nothing here acts and a NaN loss is left to the engine's non-finite-gradient skip. `spike_action` is `skip` (the default) or `rollback`: `skip` drops the step (gradients zeroed, no optimizer or LR step, `skipped=1`); `rollback` restores model, optimizer and LR schedule from the last complete checkpoint, **skips the data of the steps since it, up to and including the spiking step**, and reseeds the noise and the process-wide generators (offsets from the rollback count), so the replay does not meet the same batch, noise or dropout masks; after `max_rollbacks`=3 consecutive rollbacks without getting past the spike the run stops with an error and exit status 87 (`max_rollbacks: 0` stops at the first spike; see the restart wrapper below). Rollback needs a repositionable data source (see below) and a checkpoint, else the step is skipped. The window of accepted losses and the counters are saved in every checkpoint, so a resumed run decides as the uninterrupted one would (a checkpoint written before they were saved starts with an empty window). The checkpoint is the loop's `last_checkpoint`, known on every rank; at startup rank 0's choice of the latest checkpoint is broadcast. |
| `max_consecutive_skips` | 20 | with `spike_action: skip`: the run stops with an error (exit status 87) after this many skipped steps in a row (an accepted loss resets the count), so a permanent shift of the loss level, or a loss that stays NaN, cannot skip every later step. 0 = no cap. |

Retention notes: use **one run per `output_dir`** on a filesystem that every rank sees (rank 0 alone deletes, and the
barrier assumes the others see the result). Only checkpoints at or below the current step are candidates, so a reused
directory keeps another run's newer checkpoints (the trainer warns when it finds step directories beyond the current
step). Pruning runs inside the save, after the previous save is complete and before the next one starts, so the
`on_checkpoint` callbacks of step N fire before the pruning that step N+1's save triggers (the final prune follows the
final wait). `step_N.partial` directories (set aside by the restart wrapper) are never swept. A SIGTERM during a prune
leaves the other ranks in the barrier until `collective_timeout_s`. `engine.save_checkpoint(max_ckpt_to_keep=...)` is
refused with an error; use `keep_last_n`.

The seam for skip and rollback is `ExtensionPoints.step_guards` (`protocols.StepGuard.check(trainer, step, loss)`),
called by the loop after the forward/backward and before the optimizer update. A guard may also answer `"stop"`: the step's
gradients are dropped, the loop ends cleanly (`loop.stopped`) and the final save, export and `on_train_end` run (stop-at-target
runs); `stop` outranks `rollback`, which outranks `skip`. `on_train_abort` (optional) is
fired when the loop leaves on an exception.

**What a data source must provide for rollback.** `state_dict()` / `load_state_dict()` (the loop registers
them as the `data` provider), and `iter(source)` must restart from the restored position, so a source that is a
one-shot iterator or restarts at the epoch start cannot roll back; without a `data` provider the loop falls back to
skipping the step. Rollback advances the iterator by reading the skipped batches.

`primus_diffusion_metrics`: `throughput` (true), `peak_tflops` (override), `peak_dtype` (`bf16`|`fp8`|`fp4`),
`mlflow` (false), `mlflow_experiment`, `mlflow_run_name`, `mlflow_tracking_uri`, `mlflow_log_interval` (1),
`sinks` (list of `mlflow`|`tensorboard`|`wandb`, default none), `sinks_log_interval` (1), `canonical_names` (false),
`tensorboard_dir` (`<output_dir>/tensorboard`), `wandb_project`, `wandb_entity`, `wandb_run_name`, `wandb_dir`
(`<output_dir>`), `wandb_mode` (`online`|`offline`|`disabled`); see
`docs/04-technical-guides/diffusion-models/diffusers/logging.md`. Each
step's metrics gain `step_time_s`, `samples_per_s` and, when the model reports FLOPs, `tflops_per_gpu` and `mfu`
(achieved / peak). **Peak:** unless `peak_tflops` or `peak_dtype` is set, the row follows
`primus_diffusion_precision.linear` (fp8/mxfp8 -> fp8, mxfp4 -> fp4, else bf16). The table (`metrics/flops.py`):
MI300X bf16 1307.4, fp8 2614.9; MI355X bf16 2516.6, fp8 5033.2 and fp4 10066.4 (the fp8/fp4 values are approximate
nominal multiples). `gfx950` is assumed to be an MI355X (an MI350X is lower: set `peak_tflops`); the assumed device
and peak are logged at start; an unknown device and no override: no `mfu`. Only the quantized linears run at the
fp8/fp4 rate, so the MFU of a mixed model against that peak is conservative. MLflow is rank 0 only, imported lazily,
a no-op when the package is missing, logs asynchronously when mlflow supports it (and every
`mlflow_log_interval` steps), and records the `primus_diffusion_*` options and loop settings as parameters and the
final checkpoint path. A failing `flops_per_sample` or a missing `_base_model` logs once and reports no MFU.
The rank-0 step line (`[diffusers] step N key=value ...`) prints `loss` and `grad_norm` with 9 significant digits
(`%.9g`, so two runs' lines compare at fp32 precision) and every other metric with 5.

**Attention call counts** (`primus_diffusion_metrics.attention_calls: true`, default off). Adds `attn_calls_usp_fwd_min` / `_max`,
`attn_calls_usp_bwd_min` / `_max` and `attn_calls_fallback_max` to the step metrics: the per-rank counts of the context-parallel attention
calls served by Primus-Turbo's usp kernel (forward, the activation-checkpoint recompute included, and backward) and of the calls that took
a fallback (torch SDPA or the original kernel), as min / max over ranks (one small all-reduce per step; none when off). Not available in the sync-free loop; see
`docs/04-technical-guides/diffusion-models/diffusers/context_parallel.md`.

**Memory, timing, summary and profiler options** (`primus_diffusion_metrics`). `memory: true` adds
`mem_peak_allocated_gb` and `mem_peak_reserved_gb` to the step metrics every `memory_interval` steps (default 1; off by
default). The allocator peaks are read on the host every step (no collective, no device sync) into a running maximum
since the last report, so a `memory_interval` above 1 loses no peak, and a checkpoint save's peak is folded in when the
save ends. The maximum over ranks (one small all-reduce) is taken only at report steps and once at train end
(`mem_peak_*_final_gb`, in the log and in `run_summary.json`; the whole run including the final save). Set
`memory_interval` to the interval you want collectives at (10 in the Flux examples). With `throughput` on (default) every
step also reports `step_time_ms` and `tokens_per_s` from device events recorded at step begin and end and read only once
complete (`query`, never a sync; the end event is usually still pending when the step ends, so the line typically carries
the step before and `step_time_step` names it; `step_time_s` / `samples_per_s` keep the host clock), `step_period_ms`
(device time from one step's start event to the next one's: contiguous, sums to wall time, includes the host work
between steps; the summary's per-step array is keyed by the step it measures), and `data_wait_ms`, the host time the
loop was blocked in the data iterator. When `training.output_dir` is set, rank 0 writes `<output_dir>/run_summary.json`
at train end (schema in `metrics/summary.py`: per-step loss and times, peak memory, tokens and FLOPs per sample (image tokens, text tokens when known, and whether the count was inferred from the shape),
wall-clock first/last step stamps, git sha (or `git_unavailable_reason`), config hash and `config_hash_no_paths`, world size, the loaded `primus_diffusion_*` options, and `perf_policy`: the resolved perf-policy record, see "Performance policy"). `profile: {start_step, num_steps, ranks,
warmup_steps}` runs a torch.profiler window over steps `start_step .. start_step + num_steps - 1` (counted from 1 as in
the log; `num_steps` default 5, `ranks` default `[0]`, `warmup_steps` default 0: that many steps before the window run
under the profiler's warm-up phase and are not in the trace) and writes
`<training.output_dir>/profile/rank<R>/trace_steps_<a>-<b>.json`; it needs `training.output_dir`, a window inside
`training.steps` and ranks below the world size (all checked at setup). A failing trace export while the run is already
aborting is logged, not raised over the original error. `checkpoint.final_save: false` (default true) skips the
end-of-run checkpoint, `final/` weights and export (the periodic `save_steps` checkpoints stay; refused together with
`primus_diffusion_export`); benchmark recipes set it with `checkpoint.resume: false` and a unique `output_dir` per run.

**How a model provides FLOPs.** Override `PrimusDiffusionModel.flops_per_sample(latents, conditioning)` (default
`None`): model FLOPs of one training sample, **without** the recompute of activation checkpointing.
`metrics/flops.py` has the helpers: `matmul_flops(self, rules, default_tokens, training=True)` sums over the
`nn.Linear`/conv layers, the token count of each given by the first matching glob rule (text-stream layers get the
text tokens, modulation layers 1), counting the backward as 2x the forward for a layer with trainable weight and 1x
for a frozen one (the base layers under LoRA have no weight-gradient matmul; a layer without `requires_grad`
information counts as trainable), `attention_flops(q, kv, heads, head_dim)` adds the parameter-free attention
matmuls (3x with `training_flops`: full attention, no causal halving, softmax/RoPE ignored; the same convention for
Flux, Wan and Qwen-Image). See `PrimusWanTransformer.flops_per_sample` and `PrimusQwenImageTransformer.flops_per_sample`
(their docstrings state what is counted; they are tested against a hand count and `FlopCounterMode`). FLOPs per GPU divide the whole job's work by the
world size, so context-parallel ranks count correctly. Each step uses all of this rank's micro-batches
(`trainer.step_batches`, each with its own shapes) and assumes the other data-parallel ranks match them: with
bucketed data it is an estimate.

**Restart wrapper** for chained jobs, generic over the launch command. Run **one wrapper around the whole job
launcher** (the command that starts all nodes), not one per node:

```
python -m primus.backends.diffusion.diffusers.resilience.restart --output-dir <training.output_dir> \
    --max-restarts 5 [--backoff-s 30] -- torchrun --nproc_per_node=8 ... <your usual command>
```

Before each launch it first finishes or discards what an interrupted end-of-run save after a rollback left (`step_N.resave`
and `step_N.deleting`: a complete `step_N.resave` whose `step_N` is gone is put in place, any other one is removed, as the
trainer does at a start that resumes), so a run killed between the two renames of that swap counts as having its checkpoint; then it
renames any `step_N` without a complete checkpoint (`COMPLETE`, `.metadata`, `trainer_state.pt`) to `step_N.partial` and
relaunches; the trainer resumes from the newest complete step by itself (`checkpoint.resume`, default true). `{latest}` and `{step}` in the command are replaced for launchers that take a
resume path. It stops on exit 0, or after `--max-restarts` *consecutive* relaunches that did not reach a newer
checkpoint (a relaunch that does resets the count); `--target-step` ends the chain once the run has finished at that
step: a complete checkpoint at it and a `run_summary.json` that records at least that many steps (the summary is
written after the final checkpoint and the export, so a run killed in between is relaunched and finishes; rank 0 removes an
earlier summary of the directory when a run begins, so a stale one cannot count). `--backoff-s S` (default 0: no wait)
waits between relaunches: S seconds after the first relaunch that reached no newer checkpoint, doubling with each further
one in a row (S, 2S, 4S, ..., capped at one hour); a relaunch that did reach one does not wait, and a signal to the wrapper
ends the wait. **Exit status 87** (`NO_RETRY_EXIT_CODE` in `resilience/restart.py`) marks a stop that a relaunch cannot
change: the loss-spike guard raises it when a spike persists after its rollbacks or skips (`PersistingLossSpike`, which
`DiffusersTrainer.train()` turns into `SystemExit(87)`). The wrapper then ends the chain at once, whatever
`--max-restarts` says, and exits with 87 itself. Only a launcher that passes on its child's status hands the 87 on:
a plain `python -m ...` launch and a script that `exec`s it do, `torchrun` lists the worker's status in its
error table and exits with 1, so around `torchrun` the wrapper sees the stop as any other crash and relaunches until
`--max-restarts` is used up. SIGTERM, SIGINT, SIGHUP and SIGQUIT
(`Ctrl-\`) to the wrapper reach the child's whole process group (the child is started in its own session, so a shell
launcher and the processes below it get the signal; SIGHUP is what a shell sends its job when the terminal or the SSH
session closes) and end the chain with 128 + the signal the wrapper received, without a relaunch, also when the signal
arrives between two launches. SIGQUIT is sent to the child as SIGTERM, so that it stops the job like the others and the
ranks write no core files (torchrun stops its ranks with the signal it got, and SIGQUIT's default action is a core
dump). A wrapper started with SIGHUP ignored (`nohup`) keeps ignoring it, and SIGKILL cannot be forwarded; a child
killed by signal N is reported as 128 + N.

## Precision (FP8 / MXFP8 / MXFP4)

`quantization/` swaps `nn.Linear` for Primus-Turbo low-precision linears in place (the class changes; the
`Parameter` objects, names and `state_dict` keys do not), so fp32 master weights, the optimizer, FSDP,
checkpoints and the diffusers export keep working. It is a model-build hook at order 200 (after attention,
before LoRA, which wraps the swapped linears). All options live in `primus_diffusion_precision`; a misspelled
key fails `options.validate()`.

```yaml
primus_diffusion_precision:
  linear: mxfp4            # bf16 (default, no swap) | fp8 | mxfp8 | mxfp4
  fp8_granularity: tensorwise # fp8 only: tensorwise (the only one; rowwise and blockwise are not supported)
  fp8_format: e4m3         # fp8: e4m3 (default) | e5m2 | hybrid (also the gradient format, see below); mxfp8 takes e4m3 only (setup refuses the others)
  mxfp4_backward: fp8      # mxfp4: mxfp4 (default) | fp8 | bf16 (precision of both backward GEMMs)
  mxfp6_backward: mxfp4    # mxfp6: mxfp6 (default) | mxfp4 (MXFP6 forward, MXFP4 backward)
  mxfp6_fprop_weight: mxfp6 # experimental. mxfp6: mxfp6 (default, A6W6 forward) | mxfp4 (A6W4 forward: MXFP6 activation by MXFP4 weight; needs mxfp6_backward: mxfp4)
  mxfp6_backend: default   # mxfp6: default | flydsl | aiter | flydsl_hybrid (Float6QuantConfig.default_backend)
  mxfp4_sensitive_layers: true   # optional band of first/last blocks kept above MXFP4
  mxfp4_sensitive_start: 2       # (mxfp4_sensitive_end: 8, mxfp4_sensitive_precision: tw_fp8 | bf16)
  groups: {text: mxfp4, single: bf16}  # optional: per-group mode, first listed wins; `linear` for the rest
  fprop_switch_step: 0           # >0: from this step the forwards of the A6W4 linears (mxfp6_fprop_weight: mxfp4) run in tensorwise FP8, with the MXFP4 backward; an MXFP4 linear in fprop_after_switch
  fprop_after_switch: fp8        # A6W4: fp8 (only); an mxfp4 linear: must equal mxfp4_backward (refused: a forward-only switch needs a tensorwise-fp8 or bf16 forward with an MXFP4 backward, which no Turbo op gives)
  fprop_switch_scaling: delayed  # A6W4 switch only: delayed (the only value; Turbo's DelayedScaling recipe, stepped once per optimizer step)
  eval_precision: same           # same | bf16: forward of the quantized linears in eval() mode
  autocast_dtype: bf16           # bf16 (default) | fp32: compute dtype over the fp32 masters; fp32 = autocast off (refused with a low-precision linear, a non-sdpa attention backend, bf16_all_gather and the options that need bf16 autocast, such as the `flux_mlperf` objective, so MLPerf mode runs only with bf16)
  mxfp6_prequant_gather: false   # mxfp6: gather the shards' MXFP6 / MXFP4 packs instead of the bf16 weight (see below)
  mxfp6_prequant_gather_one_pass_copy_out: true  # A6W4 forward only: uint8 payloads and Turbo's one-pass all-gather copy-out, shards of 32 rows (see below)
```

`fp8_format` is also the format of the output gradient in the backward of a `linear: fp8` layer (Primus-Turbo's `gemm_fp8`
reads it from the same field): `e4m3` quantizes gradients as E4M3, `e5m2` runs forward and gradients in E5M2, and only
`hybrid` gives E4M3 forward with E5M2 gradients. That is the recipe `mxfp4_backward: fp8` and the sensitive band use. The default
is `e4m3`; what it does to training compared with `hybrid` has not been measured. A key set to a non-default value that no linear of the chosen recipe reads
(for example `mxfp4_sensitive_layers` under `linear: mxfp8`, or `mxfp4_sensitive_start` while the band is off) is accepted
and logs one warning at setup, naming it, so a recipe that does not do what its YAML says is visible.

`groups` names come from the model's `precision_groups()` (FQN globs). Flux (`models/flux/quant.py`, unfused layout):
`qkv` (double-block q/k/v, native's `qkv` kind), `image` and `text` (the two streams of the double blocks) and `single`
(joint blocks): 114 / 114 / 114 / 190 of the 418 eligible linears (`qkv` overlaps `image` and `text`; list it first).
`linear` stays the default mode of unlisted linears and must not be `bf16` when `groups` is set. The schedule is a
step callback (`quantization/schedule.py`): a pure function of the step, so it survives resume; steps `0 .. N-1` run
MXFP4. The MXFP6-forward / MXFP4-backward recipe is `linear: mxfp6` with `mxfp6_backward: mxfp4` below (needs a Turbo whose `Float6QuantConfig` has `dgrad_format` / `wgrad_format`). A forward-only switch of an MXFP4 linear (`fprop_switch_step`) is still refused: `gemm_fp6` gives an MXFP6 forward with an MXFP4 backward, but no Turbo op gives a tensorwise-fp8 or bf16 forward with one.

`linear: mxfp6` runs Turbo's `gemm_fp6` (MXFP6, E2M3, 32-point Hadamard) through a `Float6QuantConfig`; `mxfp6_backward: mxfp4`
sets `dgrad_format` / `wgrad_format` = `E2M1_X2` (the MXFP4 operands come from Turbo's MXFP6 packers, round to nearest, so
`mxfp4_gradient_sr` / `mxfp4_preshuffle` do not apply and `mxfp4_gradient_sr` alone is refused), and `mxfp6_backend` sets
`default_backend` (a default, not a pin). Features (in and out) must be 256-aligned or the linear stays bf16; tokens are
zero-padded to 256. The build hook checks the public Turbo symbols it needs (`ops.gemm_fp6`, `Float6QuantConfig`, its fields,
`Format.E2M1_X2`, `BackendType`) and raises, naming the key and the installed version, when one is missing. When no linear runs
mxfp4, `mxfp4_sensitive_*` and `mxfp4_preshuffle` are refused when set (any value, `0` and `false` included) and so is
`mxfp4_gradient_sr: true`, whatever `mxfp6_backward` is; an fp16 model or fp16 autocast is refused at setup (`gemm_fp6`
returns bf16 only). A change of `mxfp6_backend` on resume does not warn (it changes no bits).
The MLPerf disclosure lists `mxfp6` as the lowest linear precision, or `mxfp4` when `mxfp6_backward: mxfp4` or
`mxfp6_fprop_weight: mxfp4` (each of the two options decides it alone).

`mxfp6_fprop_weight: mxfp4` (default `mxfp6`, the A6W6 forward and the config above, byte for byte) is the A6W4 forward of every
`mxfp6` linear: an MXFP6 activation by an MXFP4 weight, both on Turbo's 16-point Hadamard along K. It sets
`Float6QuantConfig.fprop_weight_format = E2M1_X2` and nothing else (the Hadamard is part of Turbo's recipe, there is no knob; the
numerics are Turbo's `gemm_fp6`). The recipe's backward is MXFP4 on the same Hadamard, so the key needs `mxfp6_backward: mxfp4`. The key is experimental, like
Primus-Turbo's `fprop_weight_format` field it sets: both may change.
Refused at setup, naming the key, rather than run in another recipe: `mxfp6_backward` other than `mxfp4`; `mxfp6_backend` other than
`default` / `flydsl` (the A6W4 GEMMs are FlyDSL kernels); `primus_diffusion_parallel.sharding: zero1_flat`
(the zero1_flat buckets have no A6W4 weight kind, and Turbo's A6W4 ops write no weight gradient into `main_grad`); no `mxfp6` linear; a Primus-Turbo whose `Float6QuantConfig` has no `fprop_weight_format` field (a feature
check on the dataclass, never on the version number). Turbo's A6W4 operand rules need `in_features` (the forward's K) a multiple of 1024 and
`out_features` a multiple of 256: a linear the MXFP6 recipe takes (256-aligned) but A6W4 cannot is refused with its name, not left in A6W6. All
Flux block linears fit (K is 3072, 12288 or 15360). Every `mxfp6` linear gets the A6W4 forward, text stream included; a group in another
mode keeps its own. The setup check runs the A6W4 GEMM once (K = 1024). A checkpoint of an A6W4 run records the key and a resume under
another value warns; the state of a default run is unchanged. The MLPerf disclosure lists `mxfp4` for it, from the key itself and
not only from the MXFP4 backward the key requires.

`fprop_switch_step: N` with the A6W4 forward is the forward switch of the native recipe: steps `0 .. N-1` run the A6W4 forward and every step from `N` on runs
Turbo's tensorwise FP8 forward with the same MXFP4 backward. The fused MLP keys below stay on for the steps before the switch and are off from it on: the MLP then
runs unfused, in FP8. Its keys, refusals, limits, evaluation behaviour and the match against the native recipe's settings are
in "A6W4 forward switch to FP8" at the end of this section.

The Flux fused MLP keys work with the A6W4 forward, on a Primus-Turbo whose `mlp_fp6` and `mlp_proj_fp6` have the A6W4 branches: `fused_mlp`
(the double blocks' feed-forwards as `mlp_fp6`), `fused_single_mlp` (the single blocks as `mlp_proj_fp6`, with `proj_out` kept whole; see
its section), `fused_single_act_pack`, and the keys that ride on them (`joint_single_stream`, `fused_gated_residual`, `fused_bias_colsum`).
A Turbo without the A6W4 branch of the op is refused at build, naming the op: Turbo has no capability attribute for it, so the build checks that the
dispatcher has the op's A6W4 custom op (`primus_turbo::mlp_fp6_a6w4_fwd_impl`, `primus_turbo::mlp_proj_fp6_a6w4_fwd_impl`), which a Turbo that only has
`Float6QuantConfig.fprop_weight_format` lacks (its `mlp_fp6` would raise through its plan at the first call, and `mlp_proj_fp6` with an `AttributeError` on
`w_2=None`). `fused_bias_colsum` changes nothing with the A6W4 forward (Turbo's backward pack finishes fc1's bias gradient
itself). The fused A6W4 blocks are not bit-identical to the unfused A6W4 chain (Turbo documents the differences on the ops): in a double block the GELU
starts from the float32 GEMM sum and not from the bf16-rounded biased pre-activation (one rounding, so the activation can differ in
the last bf16 place); in a single block the packer's GELU can differ from torch's in the last bf16 place on near-tie values (there
is no K split: one GEMM over Ko + F, as in the unfused A6W4 block); and in both, fc1's bias gradient is summed with float32 atomics, so a
fused A6W4 run is not bitwise reproducible from run to run. The fused ops do not follow the FP8 forward switch: with `fprop_switch_step` they run for the steps before it and are off from it on (the MLP then runs unfused, in FP8).
Memory: the A6W4 autograd function saves the bf16 weight for the backward (the A6W6 function saves its MXFP4 dgrad pack). With a
bf16 parameter gather that is the live unsharded parameter and costs nothing; with float32 parameters and no bf16 gather, the bf16
copy made for the GEMM stays alive until that layer's backward. With `mxfp6_prequant_gather: true` the saved weight is the
pre-quantized weight over the gathered planes: there is no bf16 copy, the backward reads the planes.
The fused keys take `mxfp6_prequant_gather: true` with the A6W4 forward under FSDP2, on a Primus-Turbo whose `mlp_fp6`
and `mlp_proj_fp6` take pre-quantized A6W4 weights (the build refuses a Turbo that does not register their `..._a6w4_planes_fwd_impl` ops): the precision swap marks each `mxfp6` linear
with the weight class, and `fused_mlp` / `fused_single_mlp` (and the unfused linears) hand the gathered weight to the Turbo op as the
object it is, with no cast and no bf16 copy, so the ops pack no weight and use the gathered packs for the forward and the backward. The
weights of one op are both pre-quantized or both not: a weight that kept the bf16 gather (the build line of the gather names how many) next to
a pre-quantized one is refused by Turbo at the first call.

`mxfp6_prequant_gather: true` (default false) changes what FSDP2 gathers for the `mxfp6` linears of the wrap units: each rank packs
its own weight shard on the all-gather copy-in stream (Turbo's `ops.mxfp6_prequant`: the MXFP6 forward pack and the MXFP4 dgrad
pack, one packer launch per weight, or one CUDA graph replay per wrap unit: Turbo's `MXFP6UnitShardPacker` packs the shards of a unit's weights together and falls back to one packer launch per weight, with a warning, where it cannot capture; the unit's payload buffers, about two thirds of the unit's bf16 shard bytes, then stay allocated) and the packs are all-gathered instead of the bf16 weight, about two thirds of its bytes. The unsharded
parameter is then a Turbo `MXFP6PrequantizedWeight` that `gemm_fp6` / `mlp_fp6` / `mlp_proj_fp6` read in place of the bf16 weight,
so the forward no longer packs the whole weight on the compute stream and no bf16 copy of it exists. The gathered bytes are bit for
bit the full weight's packs (Turbo's `tests/pytorch/ops/test_mxfp6_prequant.py` is the gate; measured again on the Flux shapes, with
the shard packer and the unit graph packer, at every step of a 2-GPU run), so the GEMMs read the same bits as the default path and an
eager run (`compile.enable: false`) is bitwise the same with and without the key. Under per-block `torch.compile` it is not: with the
key the weight enters the compiled block as packed buffers instead of being packed inside it, Inductor generates other kernels, and
it does not reproduce its tuned reduction kernels across graphs or across cold compiles, so the two runs differ by compile noise
(see below). The collective itself is not touched: it gathers opaque per-rank buffers, so it is
independent of `all_gather_backend` (`rccl_sdma` or the RCCL kernels); `reshard_after_forward` is supported (the unsharded
parameter is refilled in place).
`distributed/mx6_prequant_gather.py` (the build hook, order 350) wraps the weights; `mx6_prequant_shard.py` is the FSDP2 extension
tensor. With the A6W4 forward (`mxfp6_fprop_weight: mxfp4`) the linears take the A6W4 packs instead (`MXFP6A6W4ShardWeight`, Turbo's
`A6W4ShardPacker`): each rank packs its `[N / world, K]` shard to the MXFP4 forward planes (the shards' planes concatenated are the full
forward pack, which FSDP2's own gather produces) and to the MXFP4 dgrad slabs `[K, ns/4]` / `[K, ns/64]` (bf16 views of the bytes), which the
hook returns as `torch.distributed.fsdp.experimental.AllGatherInput(dim=1)` records: FSDP2's copy-out concatenates them along dim 1 into the
K-major dgrad pack, and the unsharded parameter is Turbo's `MXFP6A6W4PrequantizedWeight.gather` over the gathered bytes (`a6w4h16` planes,
read in place). A torch without `AllGatherInput` gathers the slabs rank-major and Turbo regroups them into planes the weight owns (two
copies, refilled after a reshard). The K-major gather needs `torch.distributed.fsdp.experimental.AllGatherInput`, and the one-pass
copy-out below needs FSDP2's all-gather output function (`_default_all_gather_output_fn` of `torch.distributed.fsdp._fully_shard._fsdp_collectives`).
Both are in torch 2.16.0a0 (the ROCm 10.3 build the GPU evidence of this path was taken on) and neither is in a stock torch 2.11.0. On a torch
without them the CPU tests of the K-major layout and of the one-pass copy-out skip (`pytest -rs` lists them), so only the rank-major fallback
is covered there. The A6W4 weights pack one by one (no unit CUDA graph). A weight whose
shard is not a multiple of 32 rows (whole MX blocks; 64 rows with 2-D bf16 payloads, i.e. without the one-pass copy-out below on a torch that has the
records: the 2-D bf16 payloads need an even number of scale-row bytes, which N = 3072 over 32 ranks does not give; a torch without the records gathers flat
bf16 payloads, which take 32 rows, with a Turbo that has `A6W4ShardPacker(..., flat_payloads=True)`) or whose K is not a multiple of 1024 keeps the bf16 gather, and a Turbo without `A6W4ShardPacker` /
`MXFP6A6W4PrequantizedWeight` / `mxfp6_a6w4_shard_unsupported` is refused at setup naming them; the backend needs no `flydsl_hybrid` (`default` or `flydsl`).
`mxfp6_prequant_gather_one_pass_copy_out` (default true, A6W4 forward only: an explicit value without `mxfp6_prequant_gather: true` and
`mxfp6_fprop_weight: mxfp4` is refused) hands FSDP2 uint8 payloads of those bytes, which Primus-Turbo's one-pass all-gather
output function copies out in one pass over the data (torch's default copy-out makes two over the K-major slabs and copies uint8 payloads slower than the bf16
ones), as native's A6W4 gather does. The `mxfp6_a6w4_copy_out` build hook (order 450, after the FSDP wrapping, FSDP2 and HSDP alike) installs it with Turbo's
`install_a6w4_copy_out` on the param groups that hold A6W4 weights, from the YAML and with no environment variable; the shard rule is then 32 rows of the shard
group (the last mesh dimension under HSDP). A Primus-Turbo without the function, or a torch whose FSDP2 takes no all-gather output function
(`a6w4_copy_out_route()` is `none`), keeps the bf16 payloads, the 64-row rule and torch's copy-out when the key is left at its default, and a warning says so (the
same config takes 32-row shards where the function installs; on a torch without `AllGatherInput` the flat payloads take 32-row shards as well and the message is not a
warning); so does a function that cannot be installed on every A6W4 group, when every weight also takes the bf16
payloads (else the build is refused, naming the key: set it false). A key set to `true` explicitly is refused in both cases instead of falling back. `false` keeps the bf16
payloads everywhere. The bytes copied out are those of the bf16 payloads, so the numerics do not change; Turbo's function compares its bytes with torch's on the first
gather of every layout and falls back, with a warning, on a mismatch.
With `fprop_switch_step` (the A6W4 forward switch to FP8, next section) the same key follows the forward: the A6W4 weights are gathered as A6W4 payloads before the switch
step and as FP8 payloads from it on (`MXFP6A6W4ShardWeight` in both formats; Turbo's `FP8H16ShardPacker` and `FP8H16PrequantizedWeight`, `ops.fp8_prequant`): the E4M3 rows of the shard
scaled by the weight's *current global abs-max* (`scale = 448 / amax`, the native FP8 weight all-gather), the same MXFP4 dgrad slabs, and the
scale in the gather metadata. The slabs are `AllGatherInput(dim=1)` records on a torch whose FSDP2 has them (K-major: uint8 payloads, which exist only for the one-pass copy-out, so there the switch refuses
`mxfp6_prequant_gather_one_pass_copy_out: false` (at option validation, whatever the torch), a Turbo or torch with no route for the function and a group it cannot be installed on, with no fallback to the bf16
payloads; refused at the model build, see the refusal table of the next section). On a torch without the records (2.14, 2.15) the FP8 gather is rank-major: the three payloads are flat bf16 views that torch's own copy-out takes (no one-pass copy-out, no
64-row rule on the FP8 payloads), the weight keeps the stacked column slabs where FSDP2 put them and Turbo's `fp8_h16_col_regroup` builds the K-major planes the data gradient reads at its first use (the same
bytes as the K-major gather; the extra cost is that regroup, which has not been measured in a training run). The layout follows the torch, with no key; the A6W4 payloads of such a torch are flat bf16 views with shards of 32 rows when Turbo's `A6W4ShardPacker` takes `flat_payloads`
(a Turbo without it keeps the 2-D bf16 payloads and the 64-row rule),
so a weight is converted for the switch only when it is eligible for both (with `flat_payloads` every Flux A6W4 weight is, at 8 and 32 ranks; with a Turbo that lacks it, at 32 ranks on such a torch only the N = 12288
projections of Flux have shards of a multiple of 64 rows, and the others keep the bf16 gather, as below). A weight is converted when it is
eligible for both formats, i.e. also N and K multiples of 256 (`fp8_h16_shard_unsupported`); one that is only A6W4-eligible is not converted and keeps the bf16 gather throughout, where
the native recipe gathers A6W4 payloads for it before the switch and the bf16 weight after. This has no effect on the numerics, only on the communication volume before the switch: the A6W4 payloads
are bit for bit the packs of the bf16 weight, so the GEMMs read the same bytes either way (the log line counts the weights that keep the bf16 gather and says why; by the dimensions of
the Flux transformer, N a multiple of 1024 and K of 1024, none of the A6W4 projections is left out at 8 and 32 ranks: arithmetic, not a run).
Refused at setup: no `mxfp6` linear, `mxfp6_backward` other than `mxfp4`, `mxfp6_backend` other than `flydsl_hybrid` (the
tilescale layout, the only layout both packs share; not for the A6W4 forward), `eval_precision: bf16` (there is no bf16 weight), FSDP not applied
(single process, `sharding: ddp` / `zero1`; `zero1_flat` has its own gather, below), and `parallel.bf16_all_gather: false`; also when no weight is eligible. A weight stays on the bf16 gather when it is frozen, wrapped
by tensor parallelism, or its out-features do not split into whole 32-row groups over the shard group (the log line says how many
and why). A GEMM whose plan would need another pack (e.g. an MXFP4 dgrad that Turbo tiles other than 256 x 256 and runs in MXFP6)
raises naming the pack. The sharded parameter keeps the bf16/fp32 master values (`state_dict` and the optimizer see a plain
shard), so a checkpoint does not record the key.

Per-block `torch.compile` with `mxfp6_prequant_gather` has run on 2 GPUs (reduced Flux, 12 steps) without graph breaks, but the
pair is not bit for bit: with the key the run differs from the run without it by about as much as a compiled run of the default
path differs from an eager one, or as two cold-cache compiles of the same config differ from each other. The first difference is in
the gradients of the modulation linears, which are not `mxfp6` linears. The compile evidence the `performance` policy cites
(`COMPILE_EVIDENCE_MODES`, `perf/policy.py`) was taken with the default gather. The policy keys on the mode name only, so under
`policy: performance` an `mxfp6` run with the key on gets per-block compile over the gathered `MXFP6PrequantizedWeight` unless
`compile.enable: false` is set.
With `parallel.sharding: zero1_flat` the key has its own gather (`distributed/flat_prequant.py`, layout in
`distributed/flat_prequant_plan.py`; the FSDP2 hook above does not apply): each eligible `mxfp6` linear weight sits in a weight
sub-bucket of the flat buffer whose rank shards end on 256-row edges of it, next to the usual bf16 sub-bucket of the group's other
parameters (the planner picks at most three consecutive groups per bucket by padding; `flat_bucket_size_mb` still sets the cap).
The weight sub-bucket has no resident bf16 copy: it owns one byte plane per GEMM operand (the MXFP6 codes, their scale slabs and
the MXFP4 dgrad copy, as Turbo defines them) and the module's `weight` is a Turbo `MXFP6PrequantizedWeight` built over views of the
planes. After the bucket's optimizer step the rank packs the 256-row ranges it owns from its fp32 master shard (round to nearest,
so the owners' bytes equal the full weight's pack) and one all-gather per plane (coalesced on RCCL, or on the copy engines from
the symmetric pool for the buckets `all_gather_backend: rccl_sdma` selects) completes every weight; each forward pre-hook waits
for the gather and refills the interim dgrad layout of a weight a shard boundary cuts. The weight gradient still goes to the
sub-bucket's bf16 gradient buffer, reduce-scattered per sub-bucket, not coalesced. The weight is a traceable tensor subclass, so
`nn.Module.to` swaps its content and drops its post-accumulate-grad hook: the engine calls `FlatDataParallel.rearm_grad_hooks()` after its
`model.to(device)`, which gives every weight a fresh `Parameter` and registers the hook on it (a hook that is missing when a gradient
arrives raises in `finish_grad_sync` instead of training that weight on a zero gradient; call it after any other `module.to` too). `final/` and the export read a bf16 copy gathered
from the masters at the call (a collective, dropped at the next step, and made once between two steps however many readers there are), not the planes. Refused at setup, in addition to the
recipe rules of the key: a weight whose out-features or in-features are not multiples of 256, a tied weight, a Turbo without the
plane ops (`PLANE_FORMATS`, `MXFP6RangePacker`, `MXFP6PrequantizedWeight.from_planes`), and no eligible weight at all.
Only the `a6w6` plane format is built. The global gradient norm sums the fp32 gradient store in the sub-bucket order, so it can
differ from a run without the key in the last bits (a summation order); the masters and losses are bitwise equal in the CPU
test. With the other `zero1_flat` keys (`tests/.../test_flat_land_compose.py` compares every subset with the key alone, bit for bit, planes
included): `flat_fused_wgrad` wires the pre-quantized weights too (the fresh `Parameter` of `rearm_grad_hooks` is wired again with `main_grad` = its
bucket view), `flat_small_grad_bytes` is unchanged, `all_gather_backend: rccl_sdma` gathers the planes of the selected weight sub-buckets from the symmetric
pool and launches the five plane gathers from the same high-priority side stream as the bf16 gathers, and `flat_optimizer: fused` writes the fused kernel's
bf16 output of a weight sub-bucket (it has no resident bf16 copy) into one scratch shared by those buckets and still packs the planes from the fp32 master.
`finish_grad_sync` also checks once (and again after every `sync_params_from_masters`, i.e. a resume) that every parameter the manager holds is the object
the model holds: a parameter replaced after the build (`load_state_dict(assign=True)`) has no hook and would train on a zero gradient. Evidence: CPU tests with fake Turbo planes on gloo; on a GPU the flat gather
ran inside an 8-GPU training run at an earlier head of this branch, and no gathered plane was compared there with an independent pack of the whole bf16 weight.
Opting a model in: set `capabilities.fp8` (fp8) and/or `capabilities.mx` (mxfp8, mxfp6, mxfp4; `mx_formats=("mxfp8",)` with `mx=True` declares mxfp8 only, and the default `None` every MX format) **and override
`quant_filters()`** (the hook refuses a model that inherits the default, which would swap every linear). Exclude
the timestep, text and condition embedders, modulation/AdaLN linears (`*norm*`, `*_mod*`), `proj_out`/`norm_out`
and anything whose input is one vector per sample. Linears whose in/out features are not aligned (16 for fp8, 32
for mxfp8, 256 / 128 for mxfp4 with / without preshuffle) stay `nn.Linear`; see the `[precision] ... kept` log.
Only plain `nn.Linear` is swapped, not subclasses with their own `forward`.

Rowwise and blockwise FP8 are not on the option surface: Primus-Turbo's rowwise FP8 GEMM can fault (illegal memory
access) for small K or a single token, and blockwise FP8 was never validated on this path. `fp8_granularity:
rowwise|blockwise` fails in `setup()` (`Precision.from_options`) with a "not supported" message that suggests
`tensorwise`, `mxfp8` or `mxfp4`; `fp8_block_size` and `fp8_rowwise_experimental` are not options and fail
`options.validate()` as unknown keys.

**Composition.** The model-build hooks run in this order (the engine applies LoRA between the two halves):
attention 100, quantization 200, LoRA 250, context parallelism 260, activation checkpointing 300, FSDP 400.
What the options ask for is checked at `setup()` against the model's declared capabilities: every registered
build hook may implement `capability_requests(config)` (quantization: `fp8` needs `capabilities.fp8`, `mxfp8` and `mxfp4`
need `capabilities.mx` and the format in `capabilities.mx_formats`, an MXFP4 band in `tw_fp8` also `fp8`; attention: backend `fp8` needs `capabilities.fp8`) and the trainer
merges them, so a model that declares nothing refuses every low-precision mode before any weight is loaded.
No hook may use order 250: it is the engine's LoRA slot. The swapped linears keep their
`state_dict` keys, so a checkpoint holds only the trainable tensors (the adapter and the optimizer state under LoRA)
and a resume rebuilds the swap through the hook. The precision mode is recorded in the checkpoint's provider state
(`precision`); a resume under a different mode loads and logs a warning. Under autocast the Turbo attention backends cast fp32 q/k/v (the
QK norms of an fp32-master model return fp32) to the autocast dtype, as SDPA does. The chain is tested together in
`tests/unit_tests/backends/diffusion/diffusers/test_composed_hooks.py` (CPU, a fake linear stands in for Turbo) and
`tests/integration_tests/backends/diffusion/diffusers/distributed/test_composed_gpu.py` (GPU, real Turbo linears).
Kernels live in Primus-Turbo; Primus-Turbo is imported by `quantization/turbo.py`, `attention/diffusers_backend.py` and `distributed/selective_ac.py` only.

### A6W4 forward switch to FP8 (`fprop_switch_step`)

With the A6W4 forward (`linear: mxfp6`, `mxfp6_fprop_weight: mxfp4`, `mxfp6_backward: mxfp4`), `fprop_switch_step: N` is the forward switch of
the native Flux MLPerf recipe (`examples/mlperf/flux1`): the first `N` steps (indices `0 .. N-1`) run the A6W4 forward, and every step from `N`
on runs a tensorwise FP8 forward. The backward does not change.

| | steps `0 .. N-1` | steps `N ..` |
|---|---|---|
| forward of each A6W4 linear | A6W4: MXFP6 activation by MXFP4 weight, 16-point Hadamard along K | one tensorwise FP8 GEMM (E4M3 operands, no rotation), delayed scales by default |
| dgrad and wgrad of each A6W4 linear | MXFP4 on the 16-point Hadamard, every operand | the same |
| linears the swap left in bf16, embedders, modulation, attention | unchanged | unchanged |
| the Flux fused MLP keys (`fused_mlp`, `fused_single_mlp`, `fused_single_act_pack`, `fused_linear1`, and with them `fused_gated_residual` and `fused_bias_colsum`) | on: the MLP runs as Turbo's fused A6W4 ops | off: the MLP runs unfused, as the stock expression over linears that run the FP8 forward |

The FP8 forward is Primus-Turbo's `gemm_fp8` with `Float8QuantConfig(TENSORWISE, DELAYED, dgrad_format = wgrad_format = E2M1_X2)`: the
numerics are Turbo's, Primus builds the config, owns one Turbo `DelayedScaling` recipe with a forward scaling state per A6W4 linear, and steps the recipe once per
optimizer step. The schedule is a pure function of the step (a step callback, no stored cursor): a resume at a step `>= N` starts in FP8, a rollback to a step `< N`
returns to A6W4.

```yaml
primus_diffusion_precision:
  linear: mxfp6
  mxfp6_backward: mxfp4          # the A6W4 recipe
  mxfp6_fprop_weight: mxfp4
  fprop_switch_step: 1000        # the first FP8 step; 0 (default) = no switch
  fprop_switch_scaling: delayed  # default
  mxfp6_prequant_gather: true    # optional: gather A6W4 payloads, then FP8 ones (the native FP8 weight all-gather); false = bf16 gather
primus_diffusion_parallel:
  sharding: zero3                # zero3 or zero2 (FSDP2); parallelism.dp_replicate > 1 is HSDP
  activation_checkpointing: false
```

On a GPU the switch ran on a reduced Flux on one node only (see "Limits").

**FP8 weight all-gather** (`mxfp6_prequant_gather: true`, native's FP8 weight all-gather; no new key). Without it FSDP2 gathers the bf16 weight and the FP8 forward casts it with its
delayed scale (native with the FP8 all-gather off). With it the weights of the A6W4 linears are gathered pre-quantized (see "mxfp6_prequant_gather" above): A6W4 payloads for steps `0 .. N-1`, FP8
payloads from step `N` on, and the weight's FP8 scale is the *current* global amax of the weight, not a delayed one (the activation's scale stays delayed: the forward scaling state
of such a linear is Turbo's activation-only one, made with `operands=("input",)`, which Turbo's op requires for a gathered weight and refuses for any other; a linear whose weight gathers
as bf16 keeps the state of both operands). What the schedule does:

* the amax of every converted weight is measured from the fp32 master shards once per optimizer step, after the step and before the next forward: Turbo's `fp8_weight_amax`, one fused
  norm over the shards and one `all_reduce(MAX)` on the FSDP *shard* group (HSDP replicas hold the same shards, so every replica gets the value a reduction over all ranks would give;
  the collective is on every rank at the same point, never inside the gather hook). It is measured again at the start of every step from `N` on and at the start of an evaluation
  pass (`eval_scope`), so a gather always scales by the weights it gathers;
* a change of format (the flip at step `N`, a resume at a step `>= N`, a rollback to a step `< N`) sets the format on the weights and calls Turbo's `reset_fsdp2_gather_layout`
  (FSDP2 sizes a parameter's all-gather outputs on its first gather, so the 4-payload and the 3-payload formats need the layout rebuilt); the gathered FP8 weight is built once after
  the reset and refilled in place on the later gathers (FSDP2 calls the post-all-gather hook with `out=`: the refill writes the new `scale_inv`). At train begin, when nothing
  changes, the same reset is called once as a capability check, so a torch it refuses fails before step 1, not at step `N`; the end of the run puts the A6W4 format back;
* no parameter or local tensor is swapped: the shard is the same wrapper in both formats, and the format is a property of its module (`distributed/mx6_prequant_switch.py`).

This is not the native code path in five ways: the format lives in module state plus Turbo's reset, not in a swapped `_local_tensor`; the amax is reduced on the shard group, not on all
ranks (equal values, see above); it is per projection (q/k/v and the single-block fc1 are separate here and fused in native); the gather is eager (one packer launch per weight, no
gather CUDA graph, no compile); and after a resume at or after the switch step this trainer continues in FP8 at once, while native runs one A6W4 step and switches after it (read from native's
code, not run). On both sides a resume after the switch is not bit-identical to an uninterrupted run, because the delayed FP8 input scales are not checkpointed and are measured again at the first resumed forward. Needs Turbo's `ops.fp8_prequant`, `dist.reset_fsdp2_gather_layout` and `make_forward_state(operands=)` (feature-checked at model build, naming what is missing), and, on a torch whose FSDP2
has no `AllGatherInput`, Turbo's `fp8_h16_col_regroup`.

**Keys.** All are in `primus_diffusion_precision`; each is declared, so a misspelled one fails `options.validate()`.

| Key | Default | Meaning |
|---|---|---|
| `fprop_switch_step` | `0` (no switch) | `N > 0`: steps `0 .. N-1` run the A6W4 forward, step `N` and later the FP8 forward. Needs the A6W4 forward (for an `mxfp4` linear the key means something else, see above) |
| `fprop_after_switch` | `fp8` | `fp8` is the only value for an A6W4 linear: Turbo has no bf16 forward with an MXFP4 backward |
| `fprop_switch_scaling` | `delayed` | `delayed` is the only value: Turbo's tensorwise FP8 forward with an MXFP4 backward takes delayed scales only, so `dynamic` is refused. The scale of the native recipe, in Turbo's form: the schedule makes one `DelayedScaling` recipe when training begins and one forward scaling state of it per A6W4 linear (an activation scale and a weight scale, on the device of its weight). Every FP8 forward casts both operands with the scales of the last `recipe.step()` and records the maxima it saw; the schedule calls `recipe.step()` once per optimizer step (also after a step the non-finite guard skipped), which turns those maxima into the next scales. The first FP8 step has no scale yet: it casts each operand with its own maximum, as the native recipe's first call does. Under gradient accumulation all micro-batches of a step cast with the same scale and fold into one maximum (the native recipe keeps the last call's); the two agree at one micro-batch per step. The scales are per rank, with no amax reduction |
| `eval_precision` | `same` | `same`: an evaluation pass runs the FP8 forward on the scales of the last training step and puts the recipe back afterwards (see "Evaluation"); `bf16`: the quantized linears evaluate in bf16 and touch no scale |

Features (in and out) and tokens follow the A6W4 rules above (the FP8 op pads tokens to 256 itself). The scales are not saved in a checkpoint and the recipe is
reset after every weight load (a resume, a loss-spike rollback), so the first FP8 step after one measures its scales like the first FP8 step of a run.

The switched forward always runs E4M3 with tensorwise scales. `fp8_granularity` can only be `tensorwise`, and an explicit `fp8_format: e5m2` or `hybrid` is refused at
setup when no `groups` entry runs `fp8` (the key would be ignored; with such a group it is that group's format).

**Refused, naming the key**, rather than run in another recipe or ignored:

| Combination | Checked | Why |
|---|---|---|
| `fprop_after_switch` or `fprop_switch_scaling` with `fprop_switch_step: 0` | option validation | the key would be ignored |
| `fprop_switch_scaling` without an A6W4 forward | option validation | the key would be ignored |
| `fprop_switch_scaling: dynamic` | option validation | Turbo's tensorwise FP8 forward with an MXFP4 backward has delayed scales only |
| `fprop_switch_step` with neither an `mxfp4` linear nor the A6W4 forward | option validation | nothing to switch |
| `fprop_after_switch: bf16` with the A6W4 forward | option validation | no bf16 forward with an MXFP4 backward exists; use `fp8` |
| `mxfp6_prequant_gather: true` with `mxfp6_prequant_gather_one_pass_copy_out: false` | option validation | the K-major FP8 payloads exist only as the uint8 ones of Turbo's one-pass copy-out; the check does not look at the torch, so it also refuses a torch without the records, whose rank-major gather would not need the function |
| `mxfp6_prequant_gather: true` and a Turbo or torch with no route for the one-pass copy-out, or a group it cannot be installed on, on a torch with `AllGatherInput` | model build | there is no bf16-payload format for the K-major FP8 gather to fall back to (without the switch the same config keeps the bf16 payloads, with a warning) |
| `mxfp6_prequant_gather: true` and a Primus-Turbo without `ops.fp8_prequant` (`FP8H16ShardPacker`, `FP8H16PrequantizedWeight`, `fp8_h16_shard_unsupported`, `fp8_weight_amax`), `dist.reset_fsdp2_gather_layout` or `make_forward_state(operands=)`, or, on a torch whose FSDP2 has no `AllGatherInput`, a Turbo without `ops.fp8_prequant.fp8_h16_col_regroup` | model build | feature checks on the symbols, naming what is missing |
| `mxfp6_prequant_gather: true` with a reset that does not reach every converted weight, or weights that are not sharded over one process group | train begin | the format of a weight cannot change: the check fails before the first step |
| an A6W4 rule broken (`mxfp6_backward` other than `mxfp4`, `mxfp6_backend` other than `default` / `flydsl`, a linear Turbo cannot tile) | option validation, model build | the switch starts from the A6W4 recipe, see above |
| `parallel.sharding` other than `zero3` / `zero2` | setup | the scale states are per rank; the replicated layouts have not run them |
| `parallelism.sp_size` > 1 | setup | context parallelism: each rank's delayed activation scale would come from its own sequence shard, and nothing has checked that |
| `fp8_format` other than `e4m3`, when no `groups` entry runs `fp8` | setup | the switched forward is always E4M3; the key would be ignored |
| `parallel.activation_checkpointing: true` | setup | the backward recompute calls the FP8 forward again: it casts with the scales of the last `recipe.step()` and folds into the same maxima by design of Turbo's recipe, but no run has checked that here, and the native recipe does not checkpoint; turn it off |
| `primus_diffusion_objective.name: dpo` | setup | the reference forward (adapter off) runs the FP8 forward a second time per step through the same states, so its activations would fold into the maxima the next scales come from |
| `fprop_switch_step > 0` with an engine built with `sampler=` (an RL driver) | engine initialize | the switch is a step callback of the trainer loop, which an RL driver does not run, so the key would be ignored |
| a model without `capabilities.fp8` | setup | the switched forward runs FP8 kernels |
| a Primus-Turbo without the symbols the switch needs: `Float8QuantConfig` with `strategy`, `dgrad_format` and `wgrad_format`, `ScalingStrategy.DELAYED`, `ops.gemm_fp8(..., scaling_state=)`, and in `primus_turbo.pytorch.core` `DelayedScaling`, `make_forward_state` and `preserve_delayed_scaling` | model build | feature checks on the symbols, never on a version number; the message lists what is missing. The setup check then runs the FP8 op twice, eagerly, on a scratch recipe stepped in between, so a delayed state is used from its first call and from its second |
| no linear can switch at train begin | train begin | the key would do nothing (check `quant_filters()`, the alignment and `groups`) |

**Limits.**

* Evidence is one node and a reduced model. Run locally in an AMD GPU container on a reduced Flux (2 double and 4 single blocks, 44 A6W4 linears, 8 steps,
  `fprop_switch_step: 3`, `delayed` scales, eager, unfused layout) in FSDP2 on 2 GPUs and HSDP 2 x 2 on 4 GPUs, each against the same run with the key off: loss, gradient norm and
  every recorded gradient and value digest are equal until the switch step (the key-off run reproduces itself bit for bit); every A6W4 linear runs one FP8 GEMM and no A6W4 GEMM
  from it on; the recipe has stepped once per completed FP8 optimizer step and was reset only by an evaluation before its first step; and every A6W4 weight that has a non-zero
  gradient with the key off has a finite, non-zero one after the switch. Not run: more than one node, the real model size, the MLPerf mode, a resume or a rollback on a GPU (CPU tests
  only), gradient accumulation above 1, a comparison of a whole model against native, any convergence or speed measurement.
* The FP8 weight all-gather (`mxfp6_prequant_gather: true`), same reduced Flux, FSDP2 on 2 GPUs and HSDP 2 x 2 on 4 GPUs, with the real packers, the one-pass copy-out (no fallback in any step), the amax
  collective and the gather reset, against the run with the key off: equal until the switch step as above; the weight operand of every A6W4 linear is the A6W4 payload before the switch
  and the FP8 payload after it; the amax each converted weight is scaled by equals the amax of the full fp32 weight (an independent `all_gather` of the master shards) at every FP8 step on
  every rank, and changes between steps. A run with validation sampling every 2 steps equals the run without it bit for bit at every training step (4 evaluation passes per rank: the A6W4
  payload at step 2, the FP8 payload at steps 4, 6 and 8), and its recipe was reset once, by the evaluation before the first FP8 step.
  Per-site replay against the native linear (`MXFP4Linear` with its FP8 weight all-gather, on the same activations, output gradients and master shards): for the four distinct (out, in) shapes the swap
  converts, at the first three FP8 steps of one rank of the FSDP2 run (12 records), the gathered FP8 weight and its scale, the activation and weight MXFP4 column packs and their scales, the input gradient and the weight
  gradient are bit-equal to native's (96 comparisons, none differs). The FP8 activation codes are bit-equal in the 7 records whose cast multipliers are equal; in the other 5 the multipliers differ by 1 ulp
  (the activation scale convention, see "Differences") and 2 to 125 of 6.3 to 63 million codes differ, each by one code step; each convention's codes equal the E4M3 round-to-nearest-even of its own multiplier
  (checked value by value). The forward output is bit-equal to native's where no code and no activation `scale_inv` differs (5 records), and within 2.4e-5 relative L2 elsewhere; against a float64
  product the ratio of the two errors is between 0.99 and 1.01 (about 3.6e-2 to 3.7e-2 relative L2 for both). Run on CPU through real FSDP2 (gloo, 2 ranks and HSDP 2 x 2, both reshard modes; a resume at and after the
  switch step, a rollback, an evaluation pass) with a fake Primus-Turbo whose bytes check the layouts. Not run: more than one node (world 32 or 64), the real model size, HSDP at the real size,
  `all_gather_backend: rccl_sdma` with the FP8 payloads on a torch with the `AllGatherInput` records (accepted; on a torch without them it ran in the 2-GPU smoke of the rank-major gather below), `torch.compile`, the MLPerf mode, gradient accumulation above 1, `reshard_after_forward: false`, a rollback or a resume on a GPU, a whole-model comparison against native (the unfused layout has more
  GEMM sites than native's fused one), any speed or convergence measurement. A weight that is
  only A6W4-eligible is not converted (bf16 gather throughout); native gathers its A6W4 payloads before the switch, which changes the communication volume before the switch and nothing in the numerics.
  The gather is eager: no gather CUDA graph and no compile with it.
* The Flux fused MLP keys (`fused_mlp: true`, `fused_single_mlp: true`) with the switch, same reduced Flux, FSDP2 on 2 GPUs with the FP8 gather, against the run with the same keys and the switch off: the loss at steps 1-3 is
  equal (the fused A6W4 ops are not bit-reproducible, so the check is a 1e-2 relative band); before the switch the fused ops run (`gemm_fp6` is called for 28 of the 44 A6W4 linears per step, and the fused MLP ops are called); from the
  switch step on no fused A6W4 op is called and all 44 linears run `gemm_fp8`, the MLP unfused; at step 4 the loss and every A6W4 gradient digest differ from the run without the switch, every A6W4 weight with a non-zero gradient has a
  finite, non-zero one, and the recipe has stepped once per completed FP8 optimizer step. `fused_linear1`, `fused_single_act_pack`, `fused_qkv`, `fused_qk_norm_rope` and `torch.compile` with the switch were not part of that check (CPU tests only); the 2-GPU smoke of the rank-major gather below, run at an earlier head of the A6W4 recipe branch (which contains this code), had them on.
* `torch.compile` with the switch: the flip is a guard change, so one more compiled entry per block class and per mode and shape. Turbo passes the readiness of each operand
  of a forward scaling state to `gemm_fp8` as Python bools, so a switched block has two FP8 training graphs (the first forward after the states were made or reset, and every later one,
  after the first `recipe.step()`), plus the evaluation graph and the evaluation tail's. The count against the recompile budget of the `compile` row is read off those guards, not measured.
  For this code, apart from the 2-GPU smoke of the rank-major gather below (run at an earlier head of the A6W4 recipe branch, compiled blocks across the switch with `combo_kernels` only),
  no compiled run has been made on a GPU. The MLPerf warm-up builds the graphs in a second pass in the switched forward, with at least two training steps and the recipe stepped after each
  (`TrainerLoop.precompile_scope`, `warmup_step_end`; the FP8 gather payloads are put back and the recipe is reset afterwards). The MLPerf mode accepts the switch keys from this change on, so this warm-up pass is live there
  now, but it has not run on a GPU (CPU tests only); any other run builds them at the switch step. The `performance` policy keeps the compile default off for a switch run; an explicit `compile.enable: true` is honoured. No CUDA graphs.
* The rank-major FP8 gather (a torch without `AllGatherInput`), same reduced model, FSDP2 on 2 ranks and HSDP 2 x 2, both reshard modes, on CPU through real FSDP2 with a fake Primus-Turbo (the switch step, a resume at and
  after it, a rollback; the K-major cases of the same tests need a torch with the records and skip without it): the masters equal the single-process reference as with the K-major gather. The gathered rows, column planes
  and scale of every FP8 step were also compared against the K-major gather's and the full weight's packs, bit for bit, outside the test suite, with the CPU fixtures' stand-in packers (not Turbo's). Primus-Turbo's own GPU tests, with the real packers, compare the regrouped planes with the K-major
  gather and with the packs of the full weight at 8 and 32 ranks, and run the FSDP2 and HSDP gathers with the real packers on 2 and 4 GPUs. A short 2-GPU smoke on torch 2.15, at an earlier head of the A6W4 recipe branch, ran the reduced Flux with the rank-major gather, also with `all_gather_backend: rccl_sdma` and across the A6W4 to FP8 switch: 24 steps with finite loss and
  gradient norm. It used synthetic latents, the fused Flux keys (`fused_linear1`, `fused_single_act_pack`, `fused_qkv` and `fused_qk_norm_rope` among them) and `torch.compile` with the `combo_kernels`
  option only, and not the MLPerf mode. It did not compare the run with the K-major gather or check any value. Not run: that comparison, more than one node, any speed or convergence measurement; the rank-major path is not measured in a training run.
* The in-tree Flux has separate q/k/v and fc1 projections where the native one fuses them, so each tensorwise weight scale is per projection: a whole-model comparison against
  native is not expected to match, even with a perfect port.
* FSDP2 and HSDP only (`zero3`, `zero2`); no tensor, pipeline or expert parallelism on this path. Context parallelism (`parallelism.sp_size > 1`) is refused with the
  switch: each rank's delayed activation scale would come from its own sequence shard, and nothing has checked that.

**Differences from the native recipe** (beyond the settings in the table below):

* The activation scale. Turbo's recipe forms `scale = 448 / max(amax, 1e-12)` and `scale_inv = 1 / scale`; the native kernel writes `scale_inv = max(amax, 1e-12) * fl(1/448)` and casts with the
  multiplier `1 / scale_inv`. The two can differ by up to 2 ulp (from the formulas). In the per-site replay (Limits) the multiplier differed in 5 of 12 records and the activation `scale_inv` in 7, each by
  1 ulp; an FP8 activation code differs from native's by one step where the value sits on a rounding tie (2 to 125 codes of 6.3 to 63 million), and the output by the resulting roundings.
* Gradient accumulation above 1: all micro-batches of a step cast with the same scale and fold into one maximum; native keeps the maximum of its last call. The two agree at one micro-batch per step.
* Evaluation: see "Evaluation" below (validation sampling casts with a frozen scale; the MLPerf evaluation's per-batch stepping of the recipe, as native's, is live from this change, which lets the MLPerf mode accept the switch keys; CPU tests only, not run on a GPU).
* Activation checkpointing is refused with the switch (native does not checkpoint); the weight scale is delayed here and, with the FP8 gather, the current global amax of the weight.

**Evaluation.** An evaluation pass after the switch runs the same FP8 forward on the scales of the last training step, and puts the recipe back when the pass ends: the
trainer wraps a whole evaluation pass, not one batch, in `TrainerLoop.eval_scope()`, and the switch schedule runs it inside Turbo's `preserve_delayed_scaling(recipe)`, which
restores every scale, recorded maximum and ready flag, the step count and the refresh schedule in place, also when the pass raises. The first training step after a pass casts with
the scale it would have used without the evaluation. Two passes differ in what happens inside:

* The MLPerf evaluation (`primus_diffusion_mlperf.enable`) steps the recipe after each batch, as the native evaluation does (batch k casts with the maxima of batch k-1): the
  evaluation loop calls the per-batch hook `on_eval_batch_end` of the step callbacks, and the schedule steps the recipe in it, inside the preserved pass only. **Live from this
  change:** the MLPerf mode accepts the switch keys (the precision disclosure accounts for them), so this hook runs in an MLPerf evaluation with the switch. It is covered by CPU
  tests only and has not run on a GPU.
* Validation sampling (`primus_diffusion_validation.every_n_steps > 0`) has no per-batch hook: all its samples cast with the scales of the last training step and their maxima
  are discarded with the pass (a frozen scale).

`recipe.step()` runs in the schedule's `on_step_end` (priority 50), before the evaluation callbacks (MLPerf 60, sampling 70), so an evaluation after a step casts with the scales
that step made. Turbo cannot preserve a recipe that has not stepped since its states were made or reset, so a pass before the first FP8 step, and the first one after a weight
load, casts each operand with its own maximum and resets the recipe when it ends, so that nothing it recorded reaches the first training step.
`eval_precision: bf16` evaluates the quantized linears in bf16 and touches no scale. The flip happens at the start of step `N`, so an evaluation that follows step `N-1` still
runs the A6W4 forward (the native recipe switches before that evaluation). A callback with state an evaluation must not change joins the pass by defining an optional
`eval_scope(trainer)` context manager (`ExtensionPoints.eval_scope`), and one whose state advances per evaluation batch by defining `on_eval_batch_end(trainer)`. Outside the
trainer loop the switch does not run, so a standalone generation or any other forward through the engine is not wrapped; an engine built with `sampler=` (RL) refuses the switch
key, see the refusal table.

**Matching the native recipe.** The native MLPerf Flux recipe is set by environment variables (`examples/mlperf/flux1/config_common.sh` and the node configs); the
diffusers path has none (see the top of this README). *Replay* below means compared on a GPU against the native linear (`MXFP4Linear` of the native backend with its FP8 weight all-gather) in the
per-site replay of Limits: the in-tree operands of the first three FP8 steps of one rank of an FSDP2 run, for the four distinct (out, in) shapes the swap converts. *Mapped* means the same
setting by reading both sides, not compared.

| Native setting (shipped value) | Here | Status |
|---|---|---|
| `FLUX_FP4_PASSES=dgrad,wgrad`, `FLUX_FP4_FPROP_CAST=a6w4` | `linear: mxfp6`, `mxfp6_backward: mxfp4`, `mxfp6_fprop_weight: mxfp4` | mapped. After the switch the MXFP4 backward is measured (replay): the activation and weight column packs and their scales, the input gradient and the weight gradient are bit-equal to native's. The A6W4 forward before the switch is not part of that comparison |
| `FLUX_A6W4_FWD_FP4_MLP=0` | none: every `mxfp6` linear takes the A6W4 forward, MLP included | mapped. A value of 1 (MLP linears on an MXFP4 forward) is not supported |
| `FLUX_FP4_HADAMARD=16`, `FLUX_FP4_RHT=0`, `FLUX_FP4_WEIGHT_2D=0`, `FLUX_FP4_SCALE_ROUNDING=0` | none | not needed: Turbo's A6W4 and MXFP4 operations hardwire the deterministic 16-point Hadamard, 1D weight blocks and scale rounding 0. For the MXFP4 backward this is measured (replay) through the packs and gradients above; for the A6W4 forward it is mapped, not compared. Other values are not supported |
| `FLUX_FP4_SR_PASSES`, `FLUX_FP4_SR_OPERANDS` (empty) | `mxfp4_gradient_sr` (false) | not needed (off). Stochastic rounding is refused with `mxfp6_backward: mxfp4`, so it is not supported |
| `FLUX_FP4_SAVE_QUANTIZED=1` | none | not needed: the operation reuses the activation's MXFP4 column pack in the weight gradient. Measured (replay) through the column pack and the weight gradient |
| `FLUX_FP4_QKV_WGRAD_BF16`, `FLUX_FP4_BF16_FIRST_BLOCKS`, `_LAST_BLOCKS`, `_MLP_ONLY` (all 0), `FLUX_FP4_DEOSC=0` | none | not needed (all off). A bf16 band is `mxfp4_sensitive_*`, which applies to `mxfp4` linears only; weight de-oscillation is not supported |
| `FLUX_FP4_BF16_EVAL=0` | `eval_precision: same` (default) | mapped; `bf16` is the native `1` |
| `FLUX_FPROP_SWITCH_STEP` (node configs; unset on one node) | `fprop_switch_step` | mapped: both run `N` steps in the A6W4 forward, then FP8. The in-tree count was checked on a GPU at `N = 3` on the reduced Flux (all 44 A6W4 linears change from the A6W4 to the FP8 GEMM at the same step); the native trainer was not run |
| `FLUX_FPROP_SWITCH_PRECOMPILE=1` | none (always on) | mapped: the MLPerf warm-up runs a second pass in the switched forward (`FpropSwitchSchedule.precompile_scope`), so a compiled run builds the FP8 graphs before step 0; an eager run has nothing to compile. Live from this change (the MLPerf mode accepts the switch keys), not run on a GPU |
| FP8 forward: E4M3, tensorwise, FlyDSL GEMM (`FLUX_FP4_FP8_GEMM_BACKEND=flydsl`, `FLUX_FP8_GEMM_BACKEND`) | `Float8QuantConfig(TENSORWISE)`, built by Primus | not needed: Turbo's `gemm_fp8` runs the FlyDSL GEMM. Replay: the FP8 weight is bit-equal; the FP8 activation and the GEMM output are bit-equal wherever the activation scale is, and differ by one code step at ties otherwise ("Differences") |
| `FLUX_FP8_FUSE_BIAS_EPILOGUE=1`, `FLUX_FP8_CSTORE_PER_SHAPE=1` | none | not needed: the bias is added by a separate operation after the GEMM; its equality with native's fused epilogue, and the C-store variant's, were not compared in this change |
| `FLUX_FP8_DUAL_PACK=1`, `FLUX_FP8_DUAL_DELAYED=1` | `fprop_switch_scaling: delayed` (default) | replay: the E4M3 weight and its scale and both gradients are bit-equal; the activation scale differs from native's by 1 ulp in the records where it differs (up to 2 ulp by the formulas), and the activation codes are bit-equal wherever the multipliers are ("Differences") |
| `FLUX_FP8_ALL_GATHER=1`, `FLUX_FP4_ALL_GATHER=1`, `FLUX_AG_COLPACK_KMAJOR=1`, `FLUX_FP8_AG_FUSED_QUANT=1` | `mxfp6_prequant_gather: true` with the switch keys (and the one-pass copy-out at its default) | mapped. Run on a GPU on the reduced Flux (FSDP2 on 2 GPUs, HSDP 2 x 2; validated locally in an AMD GPU container) with the replay of Limits: the gathered FP8 weight, its scale, the packs and both gradients equal native's FP8 weight all-gather bit for bit at the replayed sites; on CPU through real FSDP2 with a fake Turbo; not run on more than one node, at the real model size, or compared against native on the whole model. The four settings select the FP4 gather before the switch, the FP8 weight all-gather with the current global amax after it, the K-major dgrad planes and the fused FP8 pack: read on both sides, not compared: the key's two formats are those four settings, with no environment variable |
| `FLUX_FP8_AG_PREQUANT`, `FLUX_A6W4_FP4_ALL_GATHER` and the other gather selectors | none | not mapped: a performance variant of the pack (not a numerics setting); the A6W4 gather before the switch is the key's own |
| `DP_REPLICATE=2` (8 nodes) | `parallelism.dp_replicate: 2` | mapped. HSDP 2 x 2 on 4 GPUs was run with `delayed` scales and the FP8 gather (scale states per rank); the evaluation restore was run on 2 GPUs, not on HSDP; the 2 x 32 mesh was not run, and the replay against the native linear did not cover HSDP. With the FP8 gather the amax is reduced on the shard group of the mesh (the replicas hold the same shards); the CPU tests run HSDP 2 x 2 with it |
| `FSDP2_REDUCE_DTYPE=bf16` | `primus_diffusion_parallel.reduce_dtype: bfloat16` | mapped |
| bf16 compute parameters and gather (fp32 masters) | `primus_diffusion_parallel.bf16_all_gather: true` | mapped. The `performance` policy pins the blocks' bf16 gather off for a run with a quantized linear, so set the key explicitly for a switch run |
| `FSDP2_RESHARD_AFTER_FORWARD=false` | `primus_diffusion_parallel.reshard_after_forward` | mapped, no numerics effect; it has not been run with the switch |
| `LR`, `WARMUP_STEPS`, `LOCAL_BATCH_SIZE`, `GRADIENT_ACCUMULATION_STEPS` | `optimizer.lr`, `lr_scheduler.type: linear_warmup` with `warmup_steps`, `primus_diffusion_data.batch_size`, `training.gradient_accumulation_steps` | mapped. The in-tree warm-up factor `min(1, (step + 1) / warmup_steps)` is the factor of the native `constant_with_warmup` (read in both, not run) |
| `WEIGHT_DECAY=0.1`, `ADAM_BETA2=0.95`, `SEED=10007`, the gradient clip (the native default, 1.0) | `optimizer.weight_decay`, `optimizer.betas`, `training.seed`, `optimizer.max_grad_norm` (default 1.0) | mapped, not switch settings: a run that follows the native recipe sets the first three to the native values, and the clip is the default on both sides (read, not run) |
| `PROMPT_DROPOUT_PROB=0.1` with `EMPTY_ENCODINGS_PATH` | `primus_diffusion_data.prompt_dropout` (default 0) with `primus_diffusion_data.empty_encodings_path` | mapped, not set by default: a run trains without prompt dropout, so a run that is to follow the native recipe sets both keys. Not a switch setting |
| `guard_eval_scales` (the native evaluation wrapper, no environment variable) | `TrainerLoop.eval_scope()` (see "Evaluation") | mapped. The restore after a trainer evaluation pass was checked on 2 GPUs (validation sampling every 2 steps; every training step of that run equals the run without the evaluation bit for bit), not against the native trainer |
| `MLPERF_ENABLE` and the other MLPerf harness settings | `primus_diffusion_mlperf.*` | mapped: the MLPerf precision disclosure accounts for the switch keys; the lowest linear and communication precisions it states are mxfp4 before and after the switch (the A6W4 backward and the gathered gradient planes stay MXFP4). Not run on a GPU with the switch |
| attention, fusion, SDMA, reduce-scatter and compile selectors (`FLUX_ATTN_*`, `FLUX_FUSED_*`, `FLUX_A6W4_GELU_*`, `FLUX_FSDP_RS_*`, `FSDP_ALL_GATHER_BACKEND`, `TORCH_COMPILE_MODE`, ...) | the `perf`, `attention`, `compile` and `parallel` sections; the fused A6W4 MLP keys are on before the switch and off after it | not needed for the switch's numerics; no equality claimed here |

## Tests

Install the pinned dependencies once (`diffusers`, `transformers`, `peft`; `torchao>=0.16` must already be in the
environment, as in the CI image: the prepare hook installs the same way and never installs torchao):

```bash
pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft
```

CPU suite (no GPU needed; the tiny-model tests build small random Wan and Qwen-Image transformers):

```bash
pytest tests/unit_tests/backends/diffusion/diffusers -q
```

Without diffusers installed, the modules marked `# requires-diffusers` are not collected (pytest warns) and everything
else still runs. Add `--require-diffusers` to make that a collection error instead, for a run that must execute them
(for example `pytest tests/unit_tests/backends/diffusion/diffusers --require-diffusers`; the option is registered in
`tests/unit_tests/conftest.py`, so it works for any run under `tests/unit_tests`). A package of `requirements.txt` installed below its pin (for example `torchao` older
than 0.16) counts as unmet: the marked modules are skipped with the same warning. A diffusers that satisfies the pins but
does not import is not hidden: those modules error. The import-compatibility check is
`tests/unit_tests/backends/diffusion/diffusers/test_import_compat.py`: it compares the installed diffusers and
transformers with `requirements.txt` and imports every module under `diffusers/`.

The parity tools (`tools/diffusion_parity`, outside the package and the wheel) compare the diffusers path with the
native backend. Their CLIs need `tools/` on the path: `export PYTHONPATH=<repo>/tools:<repo>:$PYTHONPATH`, then
`python -m diffusion_parity.<tool>`. Their tests: `pytest tools/diffusion_parity/tests -m "not gpu"` (CPU) and
`pytest tools/diffusion_parity/tests -m gpu --require-gpu` (needs a GPU: the full-size Flux forward and the Wan block,
census and trajectory checks). The CPU parity guard `test_parity_guard.py` (about 10 s) sits in the unit directory but is a
`requires-diffusers` module, so an image without the pins skips it. The gfx950 CI step runs the CPU tool tests (`-m "not gpu"`); no CI step runs the `gpu` ones.

GPU tests live in `tests/integration_tests/backends/diffusion/diffusers/`. They carry the `gpu`, `gfx950` and
`multi_gpu(n)` markers from that directory's `conftest.py` and skip when the hardware is missing, unless `--require-gpu` is given
(see CI below), which turns a hardware skip of a `gpu` test into a failure: the skips tagged by `hardware.py` (`require_gpus(n)`, `require_turbo()`, `hardware_skip(...)`, and the collection-time no-GPU / gfx950 / no-diffusers skips). Other skips and xfails are left alone; the precision gate's `GATE_SKIP` probe counts as a hardware skip:

```bash
pytest tests/integration_tests/backends/diffusion/diffusers -q -rs            # everything the node can run
pytest tests/integration_tests/backends/diffusion/diffusers -q -m "gpu and not multi_gpu"   # one GPU
pytest tests/integration_tests/backends/diffusion/diffusers -q -m multi_gpu   # 2, 4 and 8 GPU torchrun cases
```

The multi-GPU tests start `torchrun` themselves; run them on an idle node (set `HIP_VISIBLE_DEVICES` to pick GPUs).

CI: the unit directory is collected by the core unit steps of both torch jobs with no diffusers-specific unit step in `ci.yaml`.
The CI image carries the pins: `.github/workflows/docker/Dockerfile` installs diffusers, torchao and peft at the versions of
`requirements.txt` on top of `BASE_IMAGE` (a temporary block until the base image ships them; see
`docs/04-technical-guides/diffusion-models/diffusers/dependencies.md`), so those steps collect every module. On an image
without the pins, such as the stock `rocm/primus:v26.8` image, the conftest skips every module marked `# requires-diffusers`
(the trainer, engine, loop, model, objective, sampler, export, MLPerf and most resilience and sync-free tests). The gfx950 job
also runs the integration directory in a step of its own (`-m "not weekly"`, all tests in the full tier); a pull request runs it only when the change touches the diffusers path or
code it shares (`RUN_DIFFUSERS` in `ci.yaml`), and the step also runs `tools/diffusion_parity/tests -m "not gpu"`. The step passes
`--require-gpu` (an option defined in the integration conftest, so the directory must be on the command line), so missing GPUs,
Turbo or diffusers fail it instead of skipping, and `-rs`, so the log lists every skip. The 8-GPU and hang cases carry the
`weekly` marker, so only the full tier runs them. Skips that are not hardware skips stay skips: the CLI test on the stock Wan
directory (`test_generate_cli_on_the_stock_wan_directory`, needs the stock Wan2.1-T2V-1.3B-Diffusers checkpoint) and the three
`test_loader_against_a_target_step_time_on_the_real_dataset` cases (need `/data/openvid_1m/...`); `ci.yaml` mounts neither.
To install the pins locally without touching the image's torch: `pip install --no-deps --target <dir> -c
primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft` and `PYTHONPATH=<dir> pytest ...`. Name the
three packages: with `--target`, pip ignores what is installed, so `-r requirements.txt` would also fetch torchao from PyPI,
and `PYTHONPATH` would put that wheel (built for CUDA) ahead of the image's ROCm build.

## Models and data

The example configs and the docs name Hugging Face Hub model ids and datasets. The models and data are not part of
this repository and are not covered by its licence: follow the licence and the terms of use of each model and dataset
you download or train on.

## Third-party code

Files adapted from Apache License 2.0 projects each keep the AMD header and carry an "Adapted from ... (Apache License 2.0)"
notice with the upstream copyright and the licence text, following the per-file Apache notices used elsewhere in the
repository (for example `primus/backends/diffusion/models/wan/configuration_wanvideo.py`). `models/flux/init.py` is
adapted from the BSD 3-Clause TorchTitan and carries the BSD notice and licence text instead. This change does not edit the root `LICENSE`;
the per-file notices are the attribution for these files, and entries for the projects listed below are handled with the
repository's third-party attribution, not here.

| file | adapted from | upstream |
|---|---|---|
| `objectives/timesteps.py` | NeMo AutoModel `components/flow_matching` (timestep sampling, time shift), NVIDIA | https://github.com/NVIDIA-NeMo/Automodel |
| `samplers/flow_match.py` | VeRL-Omni `verl_omni/pipelines/schedulers/flow_match_sde.py` (SDE step and log-probability), Bytedance | https://github.com/verl-project/verl-omni |
| `objectives/timesteps.py` (formulas) | diffusers `training_utils.compute_density_for_timestep_sampling` | https://github.com/huggingface/diffusers |
| `models/flux/convert.py` | diffusers `scripts/convert_flux_to_diffusers.py` (key mapping), The HuggingFace Team | https://github.com/huggingface/diffusers |
| `models/flux/init.py` | TorchTitan `experiments/flux` (`init_weights` rules), Meta Platforms, Inc. and affiliates, BSD 3-Clause License; TorchTitan's own comment on these rules reads "Adapted from DiT weight initialization" | https://github.com/pytorch/torchtitan |
| `models/wan/model.py` (`wan_stage_forward`: prologue and epilogue glue of the pipeline-stage forward) | diffusers `models/transformers/transformer_wan.py` (`WanTransformer3DModel.forward`), The Wan Team and The HuggingFace Team, Apache License 2.0 | https://github.com/huggingface/diffusers |
| `objectives/profiles.py` (the Wan time-shifted timestep weighting lines) | DiffSynth-Studio v1.1.8 `diffsynth/schedulers/flow_match.py`, Zhongjie Duan, Apache License 2.0 | https://github.com/modelscope/DiffSynth-Studio |
| `objectives/dpo.py` | diffusers `train_diffusion_dpo.py` (loss form), The HuggingFace Team | https://github.com/huggingface/diffusers |
| `models/wan/head_tail.py` (`build_forward`, `tail`) | diffusers `models/transformers/transformer_wan.py` (`WanTransformer3DModel.forward`), The Wan Team and The HuggingFace Team, Apache License 2.0 | https://github.com/huggingface/diffusers |
| `models/wan/ffn_down_fused.py` (`fused_block_forward`) | diffusers `models/transformers/transformer_wan.py` (`WanTransformerBlock.forward`, up to the FFN tail), The Wan Team and The HuggingFace Team, Apache License 2.0 | https://github.com/huggingface/diffusers |
| `tests/unit_tests/backends/diffusion/diffusers/samplers/verl_flow_match_sde_oracle.py` | vendored VeRL-Omni file with its original Apache header (test oracle only) | https://github.com/verl-project/verl-omni |
