# Tensor parallelism (diffusers backend)

> **Status: experimental, with one supported configuration** (see "Support levels"). TP shards the attention heads and the
> feed-forward linears of every transformer block (Wan 2.1 / 2.2, Qwen-Image, Flux) to reduce the parameter memory per GPU.
> Most of it is tested on CPU; the GPU coverage is small: tiny random-initialised models, plus one real-size Wan 2.2 A14B
> configuration (see "Evidence"); GPU validation of the other models and sizes is pending. No speedup and no memory saving is
> claimed.

`parallelism.tp_size: N` shards the planned linears across N consecutive ranks. The TP group is the innermost axis of the
parallel mesh `(dp_replicate, dp_shard, ring, ulysses, tp)`, with `cp = ring x ulysses`. The data-parallel size is
`world / (dp_replicate x cp x tp)`; TP peers read the same sample and draw the same noise and timesteps.

## What is sharded

| Model | Sharded | Left replicated |
|---|---|---|
| Wan 2.1 / 2.2 | `attn1` and `attn2` `to_q`, `to_k`, `to_v` (and the I2V `add_k_proj`, `add_v_proj`) column-wise, `to_out.0` row-wise, the QK norms as `TpAcrossHeadsRMSNorm` (weight sharded on dim 0), `attn.heads` = heads / tp; the FFN `net.0.proj` column-wise and `net.2` row-wise | block norms, `scale_shift_table`, patch embedding, condition embedders, `time_proj`, `proj_out` |
| Qwen-Image | diffusers' `_tp_plan` read as data: `to_q/k/v`, `add_q/k/v_proj` column-wise, `to_out.0`, `to_add_out` row-wise, both MLPs; `attn.heads` keeps the full count | modulation, embedders, `proj_out`, per-head QK norm weights |
| Flux | as Qwen-Image for the double blocks; single blocks shard `to_q/k/v` and `proj_mlp`; the packed single-block `proj_out` is `TpPackedRowLinear` (weight kept whole, this rank's columns read in the forward, output all-reduced) | modulation, embedders, the packed `proj_out` weight, model `proj_out` |

Wan's plan leaves out the condition embedders, `time_proj` and `proj_out` on purpose: FSDP2 already shards their parameters,
their compute is small, and sharding them adds collectives (including, for Wan 2.2 TI2V per-token timesteps, a large forward
all-gather). The plan is checked strictly at setup (missing module, a module that is not a plain `nn.Linear`, a dimension that
does not divide by `tp_size`), not at the first forward. Legal `tp_size` divides the head count; head-sharded TP under Ulysses
needs `(heads / tp_size) % ulysses == 0`.

Per block (Wan, tp 2, counted with `CommDebugMode` on a tiny CPU model): 7 forward all-reduces (three row-parallel outputs and
the QK-norm sums of squares) and 11 backward all-reduces. Sharing one input all-reduce between q, k and v of an attention would
remove about four of them in the backward; opt-in sequence parallelism (see "Composition") does it for Wan.

MLPerf mode refuses `parallelism.tp_size > 1`: the warm-up clip is not mesh-aware.

## Replicated parameters, gradient norm and clipping

Parameters that are not sharded (norms, embedders, modulation tables, row-parallel biases) are replicated across the TP group.
FSDP2 reduces over `dp_shard_cp` only, so those copies stay equal only if every TP peer computes the same gradient.
`DiffusersEngine.optimizer_step` therefore averages the gradients of TP-replicated parameters over the TP group before the
gradient norm and the clip (`distributed/tp.py: sync_tp_replicated_grads`, one flat all-reduce per dtype). Parameters whose
per-rank gradient is only a partial sum (the Qwen-Image and Flux per-head QK norm weights, the Flux packed `proj_out` weight) are
summed instead. The gradient norm is mesh-aware (`grad_norm_sq_by_mesh`): each tensor is counted once per mesh it is sharded on.

`primus_diffusion_metrics.tp_replica_check_steps: [1, 100]` compares the replicated copies across the TP group at the listed steps
and logs the largest absolute difference as `tp_replica_diff` (0 means bitwise equal). It is off by default and does nothing
without TP.

## Attention under TP

`tp_size > 1` works with any `primus_diffusion_attention.backend` except `fp8`. `deterministic: true` stays an optional
existing key for debugging reproducibility. A call the Primus-Turbo kernel cannot serve (an attention mask, grouped-query
attention, a dtype other than bf16/fp16, a non-GPU input) runs torch SDPA, as it does without TP; every TP peer computes its own
heads and takes the same branch, because the mask, the dtype and the shapes are the same on all of them. Set
`primus_diffusion_attention.backend: sdpa` to run torch SDPA for every call. A Qwen-Image run with padded text batches takes
the SDPA path for its masked calls.

## Composition

Refused at setup: `sharding: ddp` or `zero1`, quantized linears, the fp8 attention backend, LoRA, validation sampling
(`primus_diffusion_validation.every_n_steps > 0`), `keep_ffn_up_outputs`, and models without the `tp` capability.
`parallelism.tp_sequence_parallel: true` adds its own refusals (below). `primus_diffusion_compile.enable: true` with `sp_size > 1`
(TP x CP x compile) is refused by context parallelism's own rule, as it is without TP.

Supported: `zero2` / `zero3`, including HSDP (`dp_replicate > 1`; the TP parameters then live on `(dp_replicate, dp_shard_cp, tp)`),
`tp_size` 2 and 4, full activation checkpointing, `optimizer.impl: auto`, gradient clipping, distributed checkpoints (a
checkpoint saved at one TP degree resumes at another) and export (`full_tensor()` gather).

Context parallelism composes with TP (`sp_size > 1` and `tp_size > 1`): the CP groups are the `ring` and `ulysses` axes of the same
mesh, so CP ranks are strided by `tp`. Hook order is CP, TP, activation checkpointing, FSDP. FSDP2 shards over the flattened
`dp_shard x cp` group and its divide factor stays the data-parallel size, because TP gradients are not partial sums over TP.

**Compile.** `primus_diffusion_compile.enable: true` works with TP: each transformer block is compiled in place (`fullgraph: true`
by default, so a graph break raises). The hook order is TP, compile prepare, activation checkpointing, FSDP2, compile (torchtitan's
TP, AC, compile, FSDP order; `nn.Module.compile` reads the FSDP hooks at call time). The two collectives Primus writes itself
(outside DTensor) are functional collectives, so they are part of the compiled graph: the sum of squares of the Wan QK norm (`TpAcrossHeadsRMSNorm`) and the
output of the Flux packed single-block `proj_out` (`TpPackedRowLinear`, identity backward). **The performance policy still pins the
compile default off under TP** (`perf.policy.COMPILE_TP_DEFAULT_ON` is `False`): a TP run compiles only with an explicit
`primus_diffusion_compile.enable: true`, and the pin is lifted by one line once the 2-GPU smoke (with an activation-checkpointing case) and a real-size compile on/off
step-time check have passed. Check the recompile count
of a compiled TP run with `TORCH_LOGS=recompiles` (a torch logging variable, not a Primus option): every block class should compile once. With activation checkpointing under TP, step 1 compiles each block class once more (a torch guard on a
thread-local config, `torch.compiler.config.compile_on_one_rank`, fails on the autograd thread that recomputes the block); steady state is unaffected.

**Sequence parallelism (opt-in, Wan T2V and I2V).** `parallelism.tp_sequence_parallel: true` (default `false`; it is not the
context-parallel degree, which is `sp_size`) is torchtitan's TP + SP layout. The residual stream between the blocks is sharded on
the sequence over the TP group, so the norms, the modulation, the gates and the residual adds run on `S / tp` tokens; the input
of each attention and of the FFN is all-gathered (one gather feeds q, k and v, so the backward has one reduce-scatter instead of
three all-reduces) and the row-parallel outputs reduce-scatter. The patch embedding hands each rank its token range, the head
runs replicated after a gather, and the text context stays replicated. `scale_shift_table` and the `norm2` affine see only this
rank's tokens, so their gradients are partial sums and are summed over the TP group (the same rule as the per-head QK norm
weights); results equal the run without it. It saves block-input activation memory and elementwise work; **no speedup is
claimed** (GPU validation pending). Refused: `tp_size` 1 (nothing to shard), context parallelism (`sp_size > 1`), a token count
`tp_size` does not divide (at the first forward; the tiny-model count is 8), Wan 2.2 TI2V per-token timesteps, and every
model other than Wan. Validation sampling is refused with it, as with any TP run. Composes with compile (`fullgraph`, one graph per block class; with activation checkpointing step 1
recompiles each block class once, for the reason given above, and steady state is unaffected), activation checkpointing,
FSDP2 / HSDP and the TP replica check. At setup, a parameter in a block that sees only this rank's tokens and is not in the
plan's summed list raises (a model change that adds one would otherwise train with that gradient scaled by `1 / tp`).

Per-GPU throughput metrics are divided by the TP degree taken from the mesh, and the run disclosure records the TP degree that actually ran.

## Support levels

| Configuration | Level | Evidence |
|---|---|---|
| `tp_size: 2` with `zero3`, full activation checkpointing, Wan 2.2 A14B (high-noise expert), bf16 compute over fp32 master weights, flash attention | supported | the CPU suite and the two-rank GPU diagnostic, and the real-size loss-curve and resume check (see "Evidence") |
| every other combination: `tp_size: 4`, Wan 2.1, Qwen-Image, Flux, the low-noise expert, CP x TP, HSDP x TP, ring x TP | experimental | CPU tests and tiny-model GPU smokes only |

The refusals above still apply to every configuration, the supported one included: `ddp` and `zero1`, quantized linears, the fp8
attention backend, LoRA, `keep_ffn_up_outputs`, and MLPerf mode.

## Evidence

| Check | Status |
|---|---|
| TP 2 and 4 vs one process, fp32, gloo: loss, per-step gradient norm, weights (tiny Wan, Qwen-Image, Flux); bf16 autocast case | tested on CPU |
| DP x TP, HSDP x TP, CP x TP and HSDP x CP x TP against one process; noise identity across CP and TP peers | tested on CPU |
| DCP save at TP 2, resume at TP 1, 2, 4; export | tested on CPU |
| Each sharded-dimension check, the strict plan check, each refusal above, mutants of the replicated-gradient sync | tested on CPU |
| Compiled TP blocks against eager TP blocks, fp32, gloo: loss, gradient norm, per-parameter gradients and weights after three steps (tiny Wan, Qwen-Image, Flux; `aot_eager` and `inductor`, `fullgraph`; Wan and Flux with activation checkpointing; dp 2 x tp 2); one graph per block class and no recompile | tested on CPU |
| Sequence parallelism (opt-in) against one process and against the same TP run without it, fp32, gloo: output, loss, per-step gradient norm, every step-0 gradient, weights (tiny Wan, tp 2 / 4, dp 2 x tp 2, HSDP 2 x tp 2, I2V attention); blocks hold `S / tp` tokens; one all-gather and one reduce-scatter per TP region; compiled (`aot_eager`, `inductor`, `fullgraph`) with one graph, no break, no recompile, and with activation checkpointing under inductor the one step-1 recompile when the backward runs on another thread; the TP replica check; every refusal | tested on CPU |
| Sequence parallelism on GPU (tiny Wan, tp 2, compile on, 20 steps against the run without it), real sizes, memory and step time | GPU validation pending |
| Tiny Wan (4 blocks), 2 ranks, GPU (`tp_gpu_diag.py`): TP 2 against one device, fp32 and bf16 | run on GPU; within the test's tolerance bands |
| 20-step trainer smokes on GPU, tiny random-initialised models, synthetic latents: TP 2 for Wan, Qwen-Image and Flux; Wan with the flash attention backend; CP 2 x TP 2; TP 4; dp_shard 2 x TP 2; HSDP 2 x TP 2 | run on GPU; every run completed with finite losses, TP-sharded parameters on every rank, and the TP-replicated parameters equal across the TP peers at steps 1, 10 and 20 |
| Noise sampling on GPU in the same smokes | the TP peers (and the CP peers) draw identical timesteps and noisy latents (first 5 steps checked) |
| The replicated-gradient sync on GPU | GPU validation pending (the GPU control run without the sync did not differ at this tiny size; the CPU mutant tests above cover it) |
| Flux and Qwen-Image TP against one device, CP x TP and HSDP x TP numerics, the mesh-aware clip, on GPU | GPU validation pending |
| Wan 2.2 A14B high-noise expert, pretrained weights, pre-encoded OpenVid-1M latents, bf16 compute over fp32 master weights, flash, full activation checkpointing, lr 1e-5 constant, global batch 2, 100 steps: `zero3` x TP 2 on 4 GPUs against two same-config `zero3` references on 2 GPUs (equal data-parallel size 2) | run on GPU; passed against bands set before the run. Both trimmed means (a tenth of the steps cut from each end) of the per-step relative loss difference to the mean of the two references, over steps 2-100 and over steps 51-100, are within 0.01. The runs are not deterministic, so the two references differ from each other; their own difference, taken the same way, is the null and is within the same band. The TP-replicated parameters are bitwise equal across the TP peers at steps 1, 50 and 100. At this learning rate the loss is nearly flat, so this checks the loss level and its drift, not convergence |
| The same configuration: the TP 2 run's checkpoint saved at step 60, resumed at TP 1 on 2 GPUs for steps 61-65 | run on GPU; passed. The loss at step 61 is within 2e-3 (relative) of the uninterrupted TP 2 run and the per-step noise level (sigma) is equal; steps 62-65 are only required to be finite |
| Compile under TP on GPU (Inductor): numerics, recompile count, step time against eager TP; the performance-policy default under TP | GPU validation pending (no speedup is claimed) |
| Wan 2.1 1.3B and 14B, the other Wan 2.2 configurations, per-GPU memory against FSDP, step time, ring x TP, masked Qwen-Image text, export, convergence | GPU validation pending |

Compare a TP run with a reference at equal data-parallel size: the data slice, the per-step noise and the global batch depend on
the data-parallel size only, so a TP run on `tp x N` GPUs and a reference on `N` GPUs see the same samples. Configs for the
equivalence pairs are in `examples/diffusion/configs/MI355X/tp_ddp/`.

## Diagnostics

`tests/integration_tests/backends/diffusion/diffusers/distributed/tp_gpu_diag.py` is a two-rank cuda/RCCL diagnostic (run it with
`torchrun --nproc_per_node 2`; it is not a pytest test). `tools/diffusion/grad_probe.py`, run through
`tools/diffusion/train_with_grad_probe.py`, dumps per rank the norm and sha1 of named parameters' gradients and of the input
gradient of named modules (`primus_diffusion_metrics.grad_probe_params`, `grad_probe_input_modules`, `grad_probe_step`) to
`<output_dir>/grad_probe_rank<R>.json`. Both are optional diagnostic helpers for comparing runs; neither is part of the product package.
