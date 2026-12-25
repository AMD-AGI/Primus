# Tensor parallelism (diffusers backend)

> **Status: two TP 2 configurations are supported and two are verified in fp32; everything else is experimental** (see "Support
> levels"). TP shards the attention heads and the feed-forward linears of every transformer block (Wan 2.1 / 2.2, Qwen-Image,
> Flux) to reduce the parameter memory per GPU. The supported configurations are Wan 2.2 A14B in bf16 (two layouts). Flux at real
> size and Qwen-Image at real size (verified structurally on synthetic input, not on real data) are verified in fp32, on a setup
> no YAML launch reproduces (see "Launching the rows"). The target scope is TP 2 and 4 with FSDP or HSDP on Wan, Flux and
> Qwen-Image, with compile, sequence parallelism and MX linears as opt-ins; a row of that scope moves to supported when its
> evidence has run and passed. CP x TP, ring x TP and MLPerf mode stay experimental. Most of the coverage is on CPU; the GPU
> coverage is tiny random-initialised models plus real-size runs of Wan 2.2 A14B, Flux and Qwen-Image (see "Evidence"). No
> speedup and no memory saving is claimed.

`parallelism.tp_size: N` shards the planned linears across N consecutive ranks. The TP group is the innermost axis of the
parallel mesh `(dp_replicate, dp_shard, ring, ulysses, tp)`, with `cp = ring x ulysses`. The data-parallel size is
`world / (dp_replicate x cp x tp)`; TP peers read the same sample and draw the same noise and timesteps.

## Support levels

| Configuration | Level | Evidence |
|---|---|---|
| `tp_size: 2`, FSDP `zero3`, full activation checkpointing, Wan 2.2 A14B (high-noise expert), bf16 compute over fp32 master weights, flash attention | **supported** | E1-E4, E7, E10-E12 |
| `tp_size: 2`, HSDP `zero3` (`dp_replicate: 2` x `dp_shard` 2, 8 GPUs), compile (`primus_diffusion_compile.enable: true`) and sequence parallelism (`parallelism.tp_sequence_parallel: true`) both on, full activation checkpointing, Wan 2.2 A14B (high-noise expert), bf16 compute over fp32 master weights, flash attention | **supported** | E1-E6, E12, E21 |
| `tp_size: 2` x FSDP2 (`zero3`) with data-parallel size 2 (4 GPUs), Flux (Flux.1-schnell, 12B), real size, fp32, `sdpa` attention, full activation checkpointing | **verified in fp32**: TP 2 x FSDP2 dp 2, real size, on the step-1 gradient evidence and the optimizer path, not on training steps (see "What the supported and fp32-verified rows do not claim") | E1, E4, E8, E12, E18-E20 |
| `tp_size: 2` x FSDP2 (`zero3`) with data-parallel size 2 (4 GPUs), Qwen-Image, real size, fp32, `sdpa` attention, full activation checkpointing, fixed-length text (no attention mask) | **verified in fp32**: TP 2 x FSDP2 dp 2, real size, verified structurally on synthetic input at real size (fp32, step 1 and 4 steps), not on real data | E1, E4, E8, E12, E18 |
| `tp_size` 2 and 4, FSDP (`zero2` / `zero3`): Wan 2.1 and every Wan 2.2 configuration not in the rows above | experimental, no real-size run | E1-E4, E7, E8, E12 |
| `tp_size` 2 and 4, FSDP: Flux, every configuration not in the Flux row above (TP 4, `zero2`, bf16, ...) | experimental, no real-size run | E1, E4, E8, E12 |
| `tp_size` 2 and 4, FSDP: Qwen-Image, every configuration not in the Qwen-Image row above (TP 4, `zero2`, bf16, ...) | experimental, no real-size run | E1, E4, E8, E12 |
| `tp_size` 2 and 4 with HSDP (`dp_replicate > 1`): Wan (except the Wan 2.2 A14B row above), Flux, Qwen-Image | experimental, no real-size run | E2, E8, E12 |
| Opt-in: compile (`primus_diffusion_compile.enable: true`) under TP | experimental, except together with sequence parallelism in the Wan 2.2 A14B HSDP row above | E5, E12, E15, E21 |
| Opt-in: sequence parallelism (`parallelism.tp_sequence_parallel: true`), Wan T2V and I2V | experimental, except together with compile in the Wan 2.2 A14B HSDP row above | E6, E12, E16, E21 |
| Opt-in: MX linears under TP | refused in this version; pending step B/C/D | none |
| CP x TP, ring x TP | experimental (stays so) | E2, E8 |
| MLPerf mode with `tp_size > 1` | refused (stays outside the supported scope) | none |

The steps name the evidence that moves a row to supported. **Step B**: tiny-model GPU tests collected in the test suite
(`tests/integration_tests/backends/diffusion/diffusers/distributed/test_tp_gpu.py`, marked `gpu`), each against the non-TP run;
every test passed. **Step C**: a real-size fp32 comparison against the non-TP run, per model (step-1 gradients, gradient arrival
and replicas; for Flux also the optimizer path); done for Flux and Qwen-Image at TP 2 x `zero3` with data-parallel size 2. **Step
D**: a loss-curve comparison against the non-TP run; done for Wan 2.2 A14B in the two layouts above, and each supported row is the
configuration as run (its subsets, such as compile or sequence parallelism alone, stay experimental). A row that says "no
real-size run" has not had step C or D. The refusals below apply to every row, the supported ones included.

### Launching the rows

Each Wan row is a base config in `examples/diffusion/configs/MI355X/` plus these overrides (YAML keys under `overrides:` of the
module; `parallelism.tp_size` is the only key that turns TP on, and a launch has `tp_size x data-parallel size` GPUs). Every
evidence run of the Wan rows used the `conservative` performance policy, which the base config does not set, so the overrides
include it:

| Row | Base config | Overrides |
|---|---|---|
| Wan 2.2 A14B, `zero3` x TP 2 (4 GPUs) | `wan2.2_t2v_a14b_diffusers-pretrain.yaml` (the model YAML's default stage is `high_noise`) | `parallelism.tp_size: 2`, `primus_diffusion_parallel.sharding: zero3`, `primus_diffusion_perf.policy: conservative` (the base sets `performance`); the base already sets `primus_diffusion_attention.backend: flash` and `primus_diffusion_parallel.activation_checkpointing: true` |
| Wan 2.2 A14B, HSDP x TP 2 with compile and sequence parallelism (8 GPUs) | the same | the row above plus `parallelism.dp_replicate: 2`, `primus_diffusion_compile.enable: true`, `parallelism.tp_sequence_parallel: true` |

The Flux and Qwen-Image rows cannot be launched from YAML in this version. They were run with autocast off (fp32 compute), set by
the evidence run's launcher, which is not part of the tree and has no YAML key; the trainer itself runs bf16 autocast over fp32
master weights, so a launch computes in bf16, a configuration those two rows do not cover. Besides `parallelism.tp_size: 2` and
`primus_diffusion_parallel.sharding: zero3`, the evidence runs set `primus_diffusion_attention.backend: sdpa` (flash attention is
bf16 and fp16 only), `primus_diffusion_parallel.activation_checkpointing: true`, `primus_diffusion_perf.policy: conservative` and
`primus_diffusion_compile.enable: false`, and left `reduce_dtype` at its default. The example config
`flux.1_schnell_t2i_diffusers-pretrain-bench.yaml` is a different setup (flash attention, no activation checkpointing, a bf16
gradient reduce); the Qwen-Image run used fixed-length text. For every row, the data path, the learning rate, the step count and
the seed are the base config's or the evidence run's and are not part of the row.

### What the supported and fp32-verified rows do not claim

* **Flux and Qwen-Image.** Not claimed: that a TP run matches the non-TP run over training steps, or that it is
  convergence-equivalent; bf16, compile, sequence parallelism or MX linears at real size (tiny models only, step B); TP 4 or
  HSDP x TP at real size; a resume across layouts, from a non-TP run into a TP run (the resume tests from TP 2 to TP 1 and TP 4
  run on tiny Wan, not on Flux or Qwen-Image). Flux is verified in fp32 on its step-1 gradients and its optimizer path (E18, E19);
  its real-size 4-step check is recorded as a FAIL with an explanation (E20). Qwen-Image was run on synthetic input only, and
  its 4-step per-parameter comparison is inconclusive (E18).
* **Wan 2.2 A14B.** The loss is nearly flat at the learning rate of the runs, so they check the loss level and its drift, not
  convergence; each layout rests on one TP run against two references (E10, E21).
* **All rows.** No speedup and no memory saving is claimed.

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
checkpoint saved at TP 2 resumes at TP 1, 2 and 4; the other direction, from a non-TP run into a TP run, is not tested) and
export (`full_tensor()` gather). Which of these combinations carries the supported level is the table above.

Context parallelism composes with TP (`sp_size > 1` and `tp_size > 1`): the CP groups are the `ring` and `ulysses` axes of the same
mesh, so CP ranks are strided by `tp`. Hook order is CP, TP, activation checkpointing, FSDP. FSDP2 shards over the flattened
`dp_shard x cp` group and its divide factor stays the data-parallel size, because TP gradients are not partial sums over TP.

Per-GPU throughput metrics are divided by the TP degree taken from the mesh, and the run disclosure records the TP degree that actually ran.

## Opt-ins

Both are off by default and refuse what they do not support. Both are experimental (see "Support levels"), except together in
the Wan 2.2 A14B HSDP row of that table.

**Compile.** `primus_diffusion_compile.enable: true` works with TP: each transformer block is compiled in place (`fullgraph: true`
by default, so a graph break raises). The hook order is TP, compile prepare, activation checkpointing, FSDP2, compile (torchtitan's
TP, AC, compile, FSDP order; `nn.Module.compile` reads the FSDP hooks at call time). The two collectives Primus writes itself
(outside DTensor) are functional collectives, so they are part of the compiled graph: the sum of squares of the Wan QK norm
(`TpAcrossHeadsRMSNorm`) and the output of the Flux packed single-block `proj_out` (`TpPackedRowLinear`, identity backward).
**The performance policy still pins the compile default off under TP** (`perf.policy.COMPILE_TP_DEFAULT_ON` is `False`): a TP run
compiles only with an explicit `primus_diffusion_compile.enable: true`, and the pin is lifted by one line once the recompile count
and a compile on/off step-time check at a real size have passed (the tiny-model GPU compile test, E12, already has). Check the
recompile count of a compiled TP run with `TORCH_LOGS=recompiles` (a torch logging variable, not a Primus option): every block
class should compile once. With activation checkpointing under TP, step 1 compiles each block class once more (a torch guard on a
thread-local config, `torch.compiler.config.compile_on_one_rank`, fails on the autograd thread that recomputes the block); steady
state is unaffected.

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

Not refused, and not covered by a supported row: a Qwen-Image padded text batch (a prompt mask) runs torch SDPA under TP (see
"Attention under TP"); no run has checked that case under TP (E17).

## Evidence

The ids are the ones the support table cites. "Manual run" means a GPU run whose launcher is not in the tree; the in-repo tests run with
`pytest` (the GPU ones with `-m gpu`).

| Id | Kind | Check | Status |
|---|---|---|---|
| E1 | in-repo CPU test | TP 2 and 4 vs one process, fp32, gloo: loss, per-step gradient norm, weights (tiny Wan, Qwen-Image, Flux); bf16 autocast case | tested on CPU |
| E2 | in-repo CPU test | DP x TP, HSDP x TP, CP x TP and HSDP x CP x TP against one process; noise identity across CP and TP peers | tested on CPU |
| E3 | in-repo CPU test | DCP save at TP 2, resume at TP 1, 2, 4: the gathered weights and the gathered Adam state are bit-identical; export | tested on CPU |
| E4 | in-repo CPU test | Each sharded-dimension check, the strict plan check, each refusal above, mutants of the replicated-gradient sync | tested on CPU |
| E5 | in-repo CPU test | Compiled TP blocks against eager TP blocks, fp32, gloo: loss, gradient norm, per-parameter gradients and weights after three steps (tiny Wan, Qwen-Image, Flux; `aot_eager` and `inductor`, `fullgraph`; Wan and Flux with activation checkpointing; dp 2 x tp 2); one graph per block class and no recompile | tested on CPU |
| E6 | in-repo CPU test | Sequence parallelism (opt-in) against one process and against the same TP run without it, fp32, gloo: output, loss, per-step gradient norm, every step-0 gradient, weights (tiny Wan, tp 2 / 4, dp 2 x tp 2, HSDP 2 x tp 2, I2V attention); blocks hold `S / tp` tokens; one all-gather and one reduce-scatter per TP region; compiled (`aot_eager`, `inductor`, `fullgraph`) with one graph, no break, no recompile, and with activation checkpointing under inductor the one step-1 recompile when the backward runs on another thread; the TP replica check; every refusal | tested on CPU |
| E7 | in-repo GPU test (`pytest -m gpu`) | Tiny Wan (4 blocks), 2 ranks, GPU (`tp_gpu_diag.py`): TP 2 against one device, fp32 and bf16 | run on GPU; within the test's tolerance bands |
| E8 | manual run | Short trainer smokes on GPU, tiny random-initialised models, synthetic latents: TP 2 for Wan, Qwen-Image and Flux; Wan with the flash attention backend; CP 2 x TP 2; TP 4; dp_shard 2 x TP 2; HSDP 2 x TP 2 | run on GPU; every run completed with finite losses, TP-sharded parameters on every rank, and the TP-replicated parameters equal across the TP peers at the checked steps |
| E9 | manual run | Noise sampling on GPU in the same smokes | the TP peers (and the CP peers) draw identical timesteps and noisy latents |
| E10 | manual run | Wan 2.2 A14B high-noise expert, pretrained weights, pre-encoded latents, bf16 compute over fp32 master weights, flash, full activation checkpointing, constant learning rate, `zero3` x TP 2 on 4 GPUs against two same-config `zero3` references on 2 GPUs (equal data-parallel size) | run on GPU; passed against bands set before the run. The trimmed mean (the extreme tenth of the steps cut from each end) of the per-step relative loss difference to the mean of the two references stayed inside the band over the whole run and over its second half. The runs are not deterministic, so the two references differ from each other; their own difference, taken the same way, is the null and stayed inside the same band. The TP-replicated parameters were bitwise equal across the TP peers at the checked steps. At this learning rate the loss is nearly flat, so this checks the loss level and its drift, not convergence |
| E11 | manual run | The same configuration: a checkpoint of the TP 2 run, resumed at TP 1 on 2 GPUs for a few steps | run on GPU; passed. The first resumed step's loss matched the uninterrupted TP 2 run within the band and the per-step noise level (sigma) was equal; the later steps are only required to be finite |
| E12 | in-repo GPU test (`pytest -m gpu`) | Tiny-model GPU tests, collected as `gpu` tests (`test_tp_gpu.py`), each against the non-TP run: Wan, Flux and Qwen-Image at TP 2 and TP 4, HSDP 2 x TP 2, compile (Inductor) under TP 2, sequence parallelism under TP 2, and a DCP checkpoint saved at TP 2 and loaded at TP 1 (and TP 4) with bitwise equal weights and Adam state. Every test also requires a gradient for every parameter, with matching values (the bound of the loss and the gradient norm, 1e-3 in fp32 and 3e-2 in bf16, applies to each parameter's gradient; a parameter whose reference gradient norm is tiny is judged on its absolute error against the whole-model gradient norm, and the test prints which ones) | run on GPU (4 GPUs); every test passed |
| E13 | manual run, and in-repo CPU mutant tests | The replicated-gradient sync on GPU | run on GPU at real size inside E10, E18 and E21: with the sync on, the TP-replicated parameters stayed bitwise equal across the TP peers at the checked steps. The GPU control run without the sync did not differ at tiny size; the CPU mutant tests above cover its absence |
| E14 | pending | Flux and Qwen-Image beyond TP 2 x `zero3` with data-parallel size 2 at real size (TP 4, bf16, compile, HSDP x TP), CP x TP and HSDP x TP numerics at real size for every model, the optimizer path at real size for Qwen-Image (E19 covers Flux), on GPU | GPU validation pending |
| E15 | manual run (loss curve); the rest pending | Compile under TP on GPU (Inductor): numerics, recompile count, step time against eager TP; the performance-policy default under TP | a 100-step loss-curve check at real size, together with sequence parallelism on Wan 2.2 A14B: passed (E21; the loss level and its drift, not per-step numerics). Recompile count, step time against eager TP and the policy default: GPU validation pending (no speedup is claimed) |
| E16 | manual run (loss curve); the rest pending | Sequence parallelism on GPU: numerics against the run without it, real sizes, memory and step time | a 100-step loss-curve check at real size against the non-TP run, together with compile on Wan 2.2 A14B: passed (E21; the loss level and its drift, not per-step numerics). Per-step numerics, the comparison with the TP run without it, memory and step time: GPU validation pending |
| E17 | pending | Wan 2.1 1.3B and 14B, the other Wan 2.2 configurations, per-GPU memory against FSDP, step time, ring x TP, masked Qwen-Image text, export, convergence | GPU validation pending |
| E18 | manual run | Real-size fp32 comparison of TP against the non-TP run, Flux (real pre-encoded training data) and Qwen-Image (synthetic input), pretrained weights, 4 steps: TP 2 x `zero3` on 4 GPUs against the non-TP `zero3` run with data-parallel size 2 on 2 GPUs, and against a second non-TP run whose weights carry an ulp-sized perturbation (the null). Step-1 loss and gradient norm; every parameter's gradient (relative L2 error, judged per parameter against a bound that a rule fixed before the run derives from the null's own error, so the check sees an error that is large compared with the model's own fp32 noise and not a smaller one); gradient arrival (every expected parameter has a finite gradient, none left as a partial sum); the TP-replicated parameters at steps 1 and 4; loss and gradient norm of steps 2 to 4 | run on GPU. Flux: step 1 passed in every TP class. Qwen-Image: step 1 passed against its null; its own fp32 noise floor at real size is high (per parameter, the perturbed non-TP run differs from the reference by an amount of the same order as the TP run does), so the check sees only large errors there; steps 2 to 4 loss and gradient norm within their bands. Both: arrival passed, replicas bitwise equal at steps 1 and 4, and the step-4 per-parameter comparison inconclusive (stated in advance: the null run had drifted too far from the reference to see a missing gradient). For Flux, steps 2 to 4 are in E20 |
| E19 | manual run | Flux optimizer path under TP at real size, same setup as E18 with real data, on a fresh noise and timestep draw (a new seed; the same data samples), the update probed read-only at steps 1 to 3: the optimizer settings equal across the runs; the clip coefficient (computed over both mesh groups) equals the one implied by the logged gradient norm; the applied update equals the update recomputed from the AdamW state; the first moment equals the moving average of the probed gradients; for the parameters small enough to be probed exactly (all QK-norm weights and one bias) AdamW replayed in float64 from the run's own gradients reproduces the applied update element by element; for every other class the TP update's distance to the non-TP update tracks the gradient distance as the null's does (within a factor of 1.5) | run on GPU; passed. The TP run's optimizer path (clip over both mesh groups, AdamW state, step counters, learning rate) reproduces AdamW on the TP run's own gradients at steps 1 to 3: the exact classes element by element, bit for bit apart from at most one element per step (as in the non-TP runs), and the other classes within the distance the gradient difference implies. An earlier run of this check, on the draw of E20, compared the applied weight changes, which carry the fp32 rounding of the weights, and flagged several classes; replaying AdamW with that rounding reproduced the flagged values exactly for the exactly probed parameters, and on the rounding-free update no class departed. The check was redefined on the rounding-free update before this run |
| E20 | manual run | Flux real-size 4-step check of the TP run against the non-TP run (setup of E18, real data): loss and gradient norm of steps 2 to 4 within bands set from the null; and the diagnosis of its miss: a repeat (bit-identical), the gradient-norm path, the data and noise pairing of every step and data-parallel group, and the direction of the TP run's step-3 gradient deviation against that of the null run | recorded as FAIL: the step-3 gradient norm of the TP run was outside its band. Not a race, a norm fault or a pairing fault. After the first updates, 4-step trajectories of TP and non-TP runs diverge by amplified rounding: a non-TP run with an ulp-sized weight perturbation diverges along the same line, in the opposite sense and further than the TP run (the two deviations are collinear). The optimizer path shows no fault (E19). The step-2 to 4 comparisons therefore cannot discriminate for Flux at this setting and are evidence neither way. The explanation is an inference from the direction of the deviation, not isolated by a run; the FAIL stays on record. A first 4-step run at ten times the learning rate also failed at step 4; it was not re-judged and the explanation is not carried over to it |
| E21 | manual run | Wan 2.2 A14B high-noise expert, pretrained weights, pre-encoded latents, bf16 compute over fp32 master weights, flash, full activation checkpointing, constant learning rate, 100 steps, global batch 4: HSDP (`dp_replicate` 2 x `dp_shard` 2) x TP 2 with compile and sequence parallelism on, 8 GPUs, against two same-config `zero3` references with data-parallel size 4 on 4 GPUs each (every step sees the same four samples and noise). Statistic as in E10, over the second half of the run, steps 1 and 2 excluded (cold start) | run on GPU; passed: the trimmed mean of the per-step relative loss difference to the mean of the two references stayed within the band set before the run on top of the noise floor, which is the two references' own difference (the null), and the TP-replicated parameters were bitwise equal across the TP peers at steps 1, 50 and 100. As in E10 the loss is nearly flat, so this checks the loss level and its drift, not convergence. No step-time claim is made (the TP run compiles and the two references ran together) |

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
