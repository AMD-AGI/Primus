# Tensor parallelism (diffusers backend)

> **Status: one supported configuration; everything else is experimental** (see "Support levels"). TP shards the attention heads
> and the feed-forward linears of every transformer block (Wan 2.1 / 2.2, Qwen-Image, Flux) to reduce the parameter memory per
> GPU. The target scope is TP 2 and 4 with FSDP or HSDP on Wan, Flux and Qwen-Image, with compile, sequence parallelism and MX
> linears as opt-ins; a row of that scope moves to supported when its evidence has run and passed. CP x TP, ring x TP and MLPerf
> mode stay experimental. Most of the coverage is on CPU; the GPU coverage is tiny random-initialised models plus one real-size
> Wan 2.2 A14B configuration (see "Evidence"). No speedup and no memory saving is claimed.

`parallelism.tp_size: N` shards the planned linears across N consecutive ranks. The TP group is the innermost axis of the
parallel mesh `(dp_replicate, dp_shard, ring, ulysses, tp)`, with `cp = ring x ulysses`. The data-parallel size is
`world / (dp_replicate x cp x tp)`; TP peers read the same sample and draw the same noise and timesteps.

## Support levels

| Configuration | Level | Evidence |
|---|---|---|
| `tp_size: 2`, FSDP `zero3`, full activation checkpointing, Wan 2.2 A14B (high-noise expert), bf16 compute over fp32 master weights, flash attention | **supported** | E1-E4, E7, E10, E11 |
| `tp_size` 2 and 4, FSDP (`zero2` / `zero3`): Wan 2.1 and every Wan 2.2 configuration not in the row above | experimental, pending step B/C/D | E1-E4, E7, E8, E12 |
| `tp_size` 2 and 4, FSDP: Flux | experimental, pending step B/C/D | E1, E4, E8, E12 |
| `tp_size` 2 and 4, FSDP: Qwen-Image | experimental, pending step B/C/D | E1, E4, E8, E12 |
| `tp_size` 2 and 4 with HSDP (`dp_replicate > 1`): Wan, Flux, Qwen-Image | experimental, pending step B/C/D | E2, E8, E12 |
| Opt-in: compile (`primus_diffusion_compile.enable: true`) under TP | experimental, pending step B/C/D | E5, E12, E15 |
| Opt-in: sequence parallelism (`parallelism.tp_sequence_parallel: true`), Wan T2V and I2V | experimental, pending step B/C/D | E6, E12, E16 |
| Opt-in: MX linears under TP | refused in this version; pending step B/C/D | none |
| CP x TP, ring x TP | experimental (stays so) | E2, E8 |
| MLPerf mode with `tp_size > 1` | refused (stays outside the supported scope) | none |

The steps name the evidence that moves a row to supported. **Step B**: tiny-model GPU tests collected in the test suite
(`tests/integration_tests/backends/diffusion/diffusers/distributed/test_tp_gpu.py`, marked `gpu`), each against the non-TP run.
**Step C**: a real-size fp32 step-1 comparison against the non-TP run, per model. **Step D**: a loss-curve comparison against
the non-TP run; one combined run covers its subsets. A "pending" entry is not a claim. The refusals below apply to every row,
the supported one included.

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
remove about four of them in the backward; opt-in sequence parallelism (see "Opt-ins") does it for Wan.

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

Supported: `zero2` / `zero3`, including HSDP (`dp_replicate > 1`; the TP parameters then live on `(dp_replicate, dp_shard_cp, tp)`),
`tp_size` 2 and 4, full activation checkpointing, `optimizer.impl: auto`, gradient clipping, distributed checkpoints (a
checkpoint saved at one TP degree resumes at another) and export (`full_tensor()` gather). Which of these combinations carries
the supported level is the table above.

Context parallelism composes with TP (`sp_size > 1` and `tp_size > 1`): the CP groups are the `ring` and `ulysses` axes of the same
mesh, so CP ranks are strided by `tp`. Hook order is CP, TP, activation checkpointing, FSDP. FSDP2 shards over the flattened
`dp_shard x cp` group and its divide factor stays the data-parallel size, because TP gradients are not partial sums over TP.

Per-GPU throughput metrics are divided by the TP degree taken from the mesh, and the run disclosure records the TP degree that actually ran.

## Opt-ins

Both are off by default and refuse what they do not support. Both are experimental (see "Support levels").

**Compile.** `primus_diffusion_compile.enable: true` works with TP: each transformer block is compiled in place (`fullgraph: true`
by default, so a graph break raises). The hook order is TP, compile prepare, activation checkpointing, FSDP2, compile (torchtitan's
TP, AC, compile, FSDP order; `nn.Module.compile` reads the FSDP hooks at call time). The two collectives Primus writes itself
(outside DTensor) are functional collectives, so they are part of the compiled graph: the sum of squares of the Wan QK norm
(`TpAcrossHeadsRMSNorm`) and the output of the Flux packed single-block `proj_out` (`TpPackedRowLinear`, identity backward).
**The performance policy still pins the compile default off under TP** (`perf.policy.COMPILE_TP_DEFAULT_ON` is `False`): a TP run
compiles only with an explicit `primus_diffusion_compile.enable: true`, and the pin is lifted by one line once the 2-GPU smoke
(with an activation-checkpointing case) and a real-size compile on/off step-time check have passed. Check the recompile count of
a compiled TP run with `TORCH_LOGS=recompiles` (a torch logging variable, not a Primus option): every block class should compile
once. With activation checkpointing under TP, step 1 compiles each block class once more (a torch guard on a thread-local config,
`torch.compiler.config.compile_on_one_rank`, fails on the autograd thread that recomputes the block); steady state is unaffected.

**Sequence parallelism (Wan T2V and I2V).** `parallelism.tp_sequence_parallel: true` (default `false`; it is not the
context-parallel degree, which is `sp_size`) is torchtitan's TP + SP layout. The residual stream between the blocks is sharded on
the sequence over the TP group, so the norms, the modulation, the gates and the residual adds run on `S / tp` tokens; the input
of each attention and of the FFN is all-gathered (one gather feeds q, k and v, so the backward has one reduce-scatter instead of
three all-reduces) and the row-parallel outputs reduce-scatter. The patch embedding hands each rank its token range, the head
runs replicated after a gather, and the text context stays replicated. `scale_shift_table` and the `norm2` affine see only this
rank's tokens, so their gradients are partial sums and are summed over the TP group (the same rule as the per-head QK norm
weights); results equal the run without it. It saves block-input activation memory and elementwise work; no speedup is claimed.
Composes with compile (`fullgraph`, one graph per block class; with activation checkpointing step 1 recompiles each block class
once, for the reason given in the compile paragraph, and steady state is unaffected), activation checkpointing, FSDP2 / HSDP and
the TP replica check. At setup, a parameter in a block that sees only this rank's tokens and is not in the plan's summed list
raises (a model change that adds one would otherwise train with that gradient scaled by `1 / tp`).

**MX linears** (MXFP8 / MXFP6 / MXFP4) are an opt-in of the target scope but are refused under TP in this version (see
"Refusals"); they are not available yet.

## Refusals

Refused at setup, with an error that names the key, in every row of the support table:

* `primus_diffusion_parallel.sharding: ddp` or `zero1` (DDP does not take DTensor parameters);
* quantized linears (FP8, MX), a low-precision linear backend, and the `fp8` attention backend;
* LoRA, and `keep_ffn_up_outputs`;
* validation sampling (`primus_diffusion_validation.every_n_steps > 0`), with or without sequence parallelism;
* a `tp_size` that does not divide the head count (with Ulysses, `(heads / tp_size) % ulysses != 0`), dropout with p > 0, fused
  QKV projections, a QK norm that is not a plain `nn.RMSNorm`, and a plan that leaves a parameter it should shard;
* a model without the `tp` capability;
* MLPerf mode with `tp_size > 1` (the warm-up clip is not mesh-aware);
* `primus_diffusion_compile.enable: true` with `sp_size > 1` (TP x CP x compile), by context parallelism's own rule, as without TP;
* `parallelism.tp_sequence_parallel: true` with `tp_size` 1 (nothing to shard), with context parallelism (`sp_size > 1`), with a
  token count `tp_size` does not divide (at the first forward), with Wan 2.2 TI2V per-token timesteps, with every model other
  than Wan, and with a block parameter that the sequence-parallel plan does not sum over the TP group.

Refused at run time: an attention call that would fall back from the Primus-Turbo kernel, and a Qwen-Image padded text batch
(see "Attention under TP").

## Evidence

The ids are the ones the support table cites.

| Id | Check | Status |
|---|---|---|
| E1 | TP 2 and 4 vs one process, fp32, gloo: loss, per-step gradient norm, weights (tiny Wan, Qwen-Image, Flux); bf16 autocast case | tested on CPU |
| E2 | DP x TP, HSDP x TP, CP x TP and HSDP x CP x TP against one process; noise identity across CP and TP peers | tested on CPU |
| E3 | DCP save at TP 2, resume at TP 1, 2, 4: the gathered weights and the gathered Adam state are bit-identical; export | tested on CPU |
| E4 | Each sharded-dimension check, the strict plan check, each refusal above, mutants of the replicated-gradient sync | tested on CPU |
| E5 | Compiled TP blocks against eager TP blocks, fp32, gloo: loss, gradient norm, per-parameter gradients and weights after three steps (tiny Wan, Qwen-Image, Flux; `aot_eager` and `inductor`, `fullgraph`; Wan and Flux with activation checkpointing; dp 2 x tp 2); one graph per block class and no recompile | tested on CPU |
| E6 | Sequence parallelism (opt-in) against one process and against the same TP run without it, fp32, gloo: output, loss, per-step gradient norm, every step-0 gradient, weights (tiny Wan, tp 2 / 4, dp 2 x tp 2, HSDP 2 x tp 2, I2V attention); blocks hold `S / tp` tokens; one all-gather and one reduce-scatter per TP region; compiled (`aot_eager`, `inductor`, `fullgraph`) with one graph, no break, no recompile, and with activation checkpointing under inductor the one step-1 recompile when the backward runs on another thread; the TP replica check; every refusal | tested on CPU |
| E7 | Tiny Wan (4 blocks), 2 ranks, GPU (`tp_gpu_diag.py`): TP 2 against one device, fp32 and bf16 | run on GPU; within the test's tolerance bands |
| E8 | Short trainer smokes on GPU, tiny random-initialised models, synthetic latents: TP 2 for Wan, Qwen-Image and Flux; Wan with the flash attention backend; CP 2 x TP 2; TP 4; dp_shard 2 x TP 2; HSDP 2 x TP 2 | run on GPU; every run completed with finite losses, TP-sharded parameters on every rank, and the TP-replicated parameters equal across the TP peers at the checked steps |
| E9 | Noise sampling on GPU in the same smokes | the TP peers (and the CP peers) draw identical timesteps and noisy latents |
| E10 | Wan 2.2 A14B high-noise expert, pretrained weights, pre-encoded latents, bf16 compute over fp32 master weights, flash, full activation checkpointing, constant learning rate, `zero3` x TP 2 on 4 GPUs against two same-config `zero3` references on 2 GPUs (equal data-parallel size) | run on GPU; passed against bands set before the run. The trimmed mean (the extreme tenth of the steps cut from each end) of the per-step relative loss difference to the mean of the two references stayed inside the band over the whole run and over its second half. The runs are not deterministic, so the two references differ from each other; their own difference, taken the same way, is the null and stayed inside the same band. The TP-replicated parameters were bitwise equal across the TP peers at the checked steps. At this learning rate the loss is nearly flat, so this checks the loss level and its drift, not convergence |
| E11 | The same configuration: a checkpoint of the TP 2 run, resumed at TP 1 on 2 GPUs for a few steps | run on GPU; passed. The first resumed step's loss matched the uninterrupted TP 2 run within the band and the per-step noise level (sigma) was equal; the later steps are only required to be finite |
| E12 | Tiny-model GPU tests, collected as `gpu` tests (`test_tp_gpu.py`), each against the non-TP run: Wan, Flux and Qwen-Image at TP 2 and TP 4, HSDP 2 x TP 2, compile (Inductor) under TP 2, sequence parallelism under TP 2, and a DCP checkpoint saved at TP 2 and loaded at TP 1 (and TP 4) with bitwise equal weights and Adam state. Every test also requires a gradient for every parameter, with matching values (the bound of the loss and the gradient norm, 1e-3 in fp32 and 3e-2 in bf16, applies to each parameter's gradient; a parameter whose reference gradient norm is tiny is judged on its absolute error against the whole-model gradient norm, and the test prints which ones) | written, skipped without a GPU; GPU run pending step B |
| E13 | The replicated-gradient sync on GPU | GPU validation pending (the GPU control run without the sync did not differ at this tiny size; the CPU mutant tests above cover it) |
| E14 | Flux and Qwen-Image TP against one device at real size, CP x TP and HSDP x TP numerics, the mesh-aware clip, on GPU | GPU validation pending |
| E15 | Compile under TP on GPU (Inductor): numerics, recompile count, step time against eager TP; the performance-policy default under TP | GPU validation pending (no speedup is claimed) |
| E16 | Sequence parallelism on GPU: numerics against the run without it, real sizes, memory and step time | GPU validation pending |
| E17 | Wan 2.1 1.3B and 14B, the other Wan 2.2 configurations, per-GPU memory against FSDP, step time, ring x TP, masked Qwen-Image text, export, convergence | GPU validation pending |

Compare a TP run with a reference at equal data-parallel size: the data slice, the per-step noise and the global batch depend on
the data-parallel size only, so a TP run on `tp x N` GPUs and a reference on `N` GPUs see the same samples. Configs for the
equivalence pairs are in `examples/diffusion/configs/MI355X/tp_ddp/`.

## Diagnostics

`tests/integration_tests/backends/diffusion/diffusers/distributed/tp_gpu_diag.py` is the worker of the step-B GPU tests
(`test_tp_gpu.py` in the same directory): a cuda/RCCL diagnostic that runs under `torchrun` (`--nproc_per_node 2` or 4;
`--device cpu` runs it on gloo). The tests run with `pytest -m gpu` and skip without a GPU; `--require-gpu` turns a skip for
missing hardware into a failure. `tools/diffusion/grad_probe.py`, run through `tools/diffusion/train_with_grad_probe.py`, dumps
per rank the norm and sha1 of named parameters' gradients and of the input gradient of named modules
(`primus_diffusion_metrics.grad_probe_params`, `grad_probe_input_modules`, `grad_probe_step`) to
`<output_dir>/grad_probe_rank<R>.json`. Both are optional diagnostic helpers for comparing runs; neither is part of the product
package.
