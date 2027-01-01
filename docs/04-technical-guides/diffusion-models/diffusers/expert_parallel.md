# Expert parallelism on the diffusers path (experimental)

`parallelism.ep_size` (default 1) spreads the experts of a mixture-of-experts diffusion transformer over `ep` ranks of
the data-parallel group. It is opt-in and **experimental**: it is validated by CPU tests (gloo, fp32) and exercised on a GPU only at small scale
(unit-size workers and 20-step smokes on tiny models, below); real model sizes, multi-node runs, performance and convergence are not
validated. The shipped Nucleus configs use the expert-choice router. The code is plain torch plus Primus-Turbo's public `grouped_gemm` for the
optional grouped backend; no kernel lives in Primus. The implementation is `distributed/ep.py` (placement, dispatch,
refusals), `distributed/ep_token_choice.py` (token-choice routing) and `models/nucleus_image/` (the model adapter).

## What it does

* Model: the Nucleus-Image MoE (`nucleus_moe`, diffusers `NucleusMoEImageTransformer2DModel`) declares
  `Capabilities(ep=True, pp=True)`, an `ep_plan()` (its MoE layers). Another model joins the same way.
* Experts: the packed expert weights become DTensors `Shard(0)` on an `ep` mesh axis. FSDP2 shards them again over
  `ep_shard = dp * cp / ep` and divides their gradients by the data-parallel size, so the result is the mean over all
  samples. Every other parameter (router, shared expert, attention, embedders) stays replicated and is sharded as a
  dense parameter.
* Mesh: `ep` re-uses the data-parallel ranks (and the context-parallel ranks when the token-choice router is used) of each
  pipeline stage; an EP group is `ep` consecutive ranks of one stage. `ep` must divide `dp_replicate * dp_shard * sp_size`, the
  ranks of one stage (the whole world without pipeline parallelism).
* Expert-choice routing (default, Nucleus-Image): every expert takes the same number of tokens, so one equal-split
  all-to-all in each direction per MoE layer and a batched matmul over the local experts are enough: no split sizes and no
  host synchronisation.
* Router precision: `primus_diffusion_moe.router_dtype: float32` (default) computes the router logits and scores in fp32 for
  every model with an `ep_plan()`, also at `ep_size: 1`, so an EP1 run and an EP>1 run route the same tokens.
  `router_dtype: model` keeps the stock router (bf16 under autocast). It is refused with `bf16_all_gather`, and the
  performance policy pins that off. The key applies to the expert-choice router only: a token-choice gate always computes
  its logits in fp32 from its own weight, so `router_dtype` changes nothing for it and `bf16_all_gather` is not refused with
  `router: token_choice` (the gate then reads the weight as gathered in bf16, and computes the logits from it in fp32).
* Output dtype (Nucleus-Image, both routers): `primus_diffusion_moe.output_dtype`, `stock` (default) or `compute`. Under GPU (CUDA or ROCm) bf16
  autocast the block's pre-MLP `LayerNorm` runs in fp32 (CPU autocast keeps it in bf16), so the MoE layer is called with fp32 inputs and the
  stock diffusers layer returns fp32, which turns the residual stream of a MoE block (and its gradient) fp32 from the first MoE block on, while
  the dense FFN returns bf16. `stock` keeps that behaviour (the layers are the stock ones; nothing is swapped). `compute` makes the layer return
  the autocast compute dtype (bf16), as the dense FFN does, so the residual stream stays bf16, its gradient is bf16 as well, and a pipeline
  stage sends bf16 activations. It changes the numerics of a GPU bf16-autocast run: the layer's output (still summed over its experts in fp32) is
  rounded to bf16 before the residual add, as a dense block's FFN output is; not a bit-identical change. Without autocast, and on
  CPU, it is the identity (`models/nucleus_image/moe_dtype.py`; with `compute` the stock expert-choice layers are swapped in place by the
  model's `load`, parameters, names and checkpoint keys unchanged). The pipeline x expert pair presets set `compute` (see their headers); the other
  presets keep the default.
* Init and load: under EP each rank builds only its local expert slice (meta device, then real `[E/ep, ...]` tensors). Expert
  init draws one generator per global expert, so a slice equals the same rows of the full-model init at any `ep_size`. A
  local safetensors checkpoint reads only the local expert rows; a hub id or `.bin` file falls back to the full build, which is
  then sliced. The dense parameters are still built in full on every rank before FSDP2 shards them, so size the host memory
  for the full model.

## Options

All options flow from the YAML (no environment variables).

| Key | Default | Meaning |
|---|---|---|
| `parallelism.ep_size` | 1 | expert-parallel degree |
| `primus_diffusion_moe.router` | `expert_choice` | `expert_choice` or the opt-in `token_choice` |
| `primus_diffusion_moe.router_dtype` | `float32` | `float32` or `model` |
| `primus_diffusion_moe.expert_backend` | `bmm` for expert-choice, `loop` for token-choice | `bmm`, `loop` or `grouped_mm` (token-choice only) |
| `primus_diffusion_moe.aux_loss_coeff`, `bias_update_factor` | off (the Nucleus-Image preset sets `bias_update_factor` 1e-3) | token-choice load balancing |
| `primus_diffusion_moe.top_k`, `shared_expert` | the model's preset (Nucleus-Image: `top_k` 8, `shared_expert` true) | token-choice only: experts per token and the shared expert; read by the model's `to_token_choice()` swap, so a model that builds its own token-choice blocks refuses them |
| `primus_diffusion_moe.metrics`, `metrics_interval` | `off` | token-choice load-balance metrics |

Example configs for a reduced Nucleus-Image MoE (random init, synthetic latents, one node, dp 8) at EP 1, 2, 4 and 8 are
`examples/diffusion/configs/MI355X/nucleus_moe_reduced_diffusers-ep{1,2,4,8}_dp8.yaml`.

## Compile

`primus_diffusion_compile.enable: true` is accepted for a model with MoE layers: with expert parallelism, with token-choice routing and
with expert choice at `ep_size: 1`.

**Default.** The performance policy turns compile on by default for a model that declares MoE layers in two cases. The pin follows the model
class, so a Nucleus built without MoE layers is pinned in the same cases as one with them.

* Under pipeline parallelism: the token-choice router, at any `ep_size` and with any expert backend, with `schedule: 1f1b` (one chunk or the
  interleaved 1F1B) or `dualpipev` with `defer_wgrad: true` (see the pipeline-parallel guide), without activation checkpointing (the step-time
  check under pipeline parallelism ran without it, and no run has compile with it and an eagerly run MoE layer). Expert choice under pipeline
  parallelism stays opt-in, and so does activation checkpointing, and an explicit `compile.fullgraph: true`, which is refused for such a model once
  compile is on (such a run used to stay eager).
* Without pipeline parallelism: what a compile on / off step-time check timed, a reduced Nucleus (FSDP2 `zero3` without resharding after
  forward (`reshard_after_forward: false`), bf16 autocast, no activation checkpointing, the foreach AdamW (`optimizer.impl: torch`), bf16 block
  gathers with `router_dtype: model`, the sync loop and the explicit clip) with token choice (`expert_backend: grouped_mm`, `ep_size` 4) and
  with the stock expert choice (the model's own experts, `ep_size` 1). Compile was faster than eager for both routers (by a small margin for
  expert choice) and used less memory, within the loss and gradient-norm bands; the MoE layers ran eagerly behind the graph break.

Without pipeline parallelism the default stays off, and an explicit `enable: true` compiles, for what the options tell apart and the check did
not time:

* another `ep_size` (token choice at 1, 2 or 8, expert choice above 1), and another expert backend (token choice with `loop`, which is its
  default, or an explicit `expert_backend` with expert choice);
* activation checkpointing (`primus_diffusion_parallel.activation_checkpointing`), which has no GPU run with MoE blocks (under pipeline
  parallelism it keeps the default off in the same way);
* an explicit `compile.fullgraph: true`, which is refused for such a model once compile is on (such a run used to stay eager).

The default does not depend on the other differences from the timed runs; they are covered without a step-time check: the model size and
shapes, the gradient accumulation, resharding after forward (`reshard_after_forward`, true by default; the check ran without it), the optimizer
implementation (the policy resolves `auto`, which is `local_shard` under FSDP2; the check ran `torch`), the folded clip
(expert choice at `ep_size` 1 gets it from the policy; the check ran the explicit clip), the sync-free loop (the policy default keeps it off
while compile is on, so the default runs the sync loop the check ran; an explicit `sync_free: true` next to compile has no step-time check), the autocast dtype, the all-gather
dtype and `router_dtype` (the check gathered bf16 blocks with `router_dtype: model`; the default `float32` router pins the bf16 gather off), the
attention backend, and the compile `backend`, `mode` and `dynamic`.

That is a changed default in two ways. Under pipeline parallelism `perf.policy: performance` used to leave token choice uncompiled and now
compiles it with those schedules. Without pipeline parallelism it compiled Nucleus with the expert-choice router at `ep_size: 1` as one
whole-block graph and left token choice and `ep_size > 1` uncompiled; it now compiles the two timed cases with the MoE layer eager. Set
`primus_diffusion_compile.enable: true` to compile the opt-in cases, `false` to turn the default off; `perf.policy: conservative` keeps compile off.

The transformer blocks compile in place as without EP,
but the MoE layer of each block (router, dispatch, experts and combine) runs eagerly behind one deliberate graph break, because its
dispatch reads the expert token counts on the host. A MoE block therefore compiles in two graphs (the part before the layer and the part
after it; the dense block of a Nucleus model is one more entry of the same block class) and the block is compiled with `fullgraph: false`; leave
`primus_diffusion_compile.fullgraph` unset (it then takes `false` for a model with MoE layers) or set it to `false`: an explicit
`fullgraph: true` is refused when the model is built (before FSDP and compile; it follows the built model's MoE layers, so a Nucleus
built without MoE layers keeps `fullgraph: true`). Expert token counts never enter a graph, so a new routing draw does not recompile. Because
`fullgraph: false` falls back to eager silently at the recompile limit, check `TORCH_LOGS=recompiles`: the warm-up entries appear in the
first step and name the block kind (dense or MoE); a `Recompiling` line after the first step is a recompile (under
pipeline parallelism rank 0 also logs the graph counts after steps 1 and 2). Because every block of a MoE model compiles with
`fullgraph: false`, rank 0 also warns once (at the first optimizer step, or after the second schedule step under pipeline parallelism)
when dynamo counted a graph break other than the MoE layer; `TORCH_LOGS=graph_breaks` names its cause.

CPU-tested on the tiny Nucleus (gloo, fp32; token choice and expert choice, `ep_size` 1 and 2, `aot_eager` and
`inductor`, with and without activation checkpointing): loss, clip norm and step-0 gradients within 1e-5 of the eager run, and a flat
graph count over steps with a new routing draw and a different text mask at every micro-batch. Validated locally on an AMD GPU
container on a tiny token-choice Nucleus (expert parallelism 2 without pipeline parallelism, and pipeline parallelism 2 x expert
parallelism 2 with the threaded DualPipeV and the zero-bubble V with `defer_wgrad`, and the interleaved 1F1B) and on a tiny expert-choice
Nucleus (expert parallelism 2 without pipeline parallelism): compile on against off within the smoke bands, a flat graph count after the
first step, the eager MoE layer as the only graph break. A step-time check of compile on against off on a reduced token-choice Nucleus under
pipeline parallelism (`dualpipev` with `defer_wgrad`, and the interleaved 1F1B) found compile faster than eager on both; it is the basis of
the default for token choice under pipeline parallelism. The step-time check of "Default" ran the Turbo flash attention backend without pipeline
parallelism. Pending: expert choice under pipeline parallelism on a GPU, activation checkpointing with MoE blocks on a GPU and real sizes (no
speedup at real sizes is claimed).

**Changes for existing configs.** (1) With compile on, a model with MoE layers now compiles each block with `fullgraph: false` and the
MoE layer eager; before, compile was refused for `ep_size > 1` and for token choice, and expert choice at `ep_size: 1` compiled the
whole block. (2) An explicit `fullgraph: true` is refused for such a model; it was accepted for expert choice at `ep_size: 1`. (3) The
performance policy compiles a model with MoE layers by default only in the cases of "Default", with the MoE layer eager and `fullgraph: false`; it
compiled only Nucleus with expert choice at `ep_size: 1`, as a whole-block graph, and (4) it now compiles token choice under pipeline parallelism
with `1f1b` or `dualpipev` with `defer_wgrad` (without activation checkpointing), where it was off. Why: the whole-block compile of
an expert-choice MoE block failed in Inductor's generated code on CPU (unbacked per-expert sizes); it was not run on a GPU.
(5) Not a compile change: `primus_diffusion_moe.output_dtype: compute` makes the Nucleus MoE layers (either router) return the autocast compute dtype
(bf16) under GPU (CUDA or ROCm) bf16 autocast, instead of the stock layer's fp32, so the residual stream of a MoE block and its gradient stay bf16 and a
pipeline stage sends bf16 activations (see "Output dtype" above). The default is `stock`, the behaviour before this option; it changes no run that
does not set it.

## Refusals (at setup)

Expert-parallel runs are refused with: HSDP (`dp_replicate > 1`), `ddp` / `zero1` sharding, quantization, LoRA,
in-loop validation sampling, selective AC (`keep_*`), `optimizer.impl: fused`, an explicit folded clip, any objective but
`flow_matching`, `drop_last: false`, and a data index with several latent shapes (the equal-split contract: every
expert-parallel rank runs the same local batch shape). Context parallelism is refused with expert-choice routing (it picks the
top tokens over a sample's whole sequence) and allowed with token-choice. Tensor parallelism is refused with a named setup error (the experts would run on every tensor-parallel rank, and no
expert-parallel model has a tensor-parallel plan; see "What EP x TP would take" below). Pipeline parallelism is allowed with
expert-choice and token-choice routing (see "Pipeline parallelism" and "Token-choice for Nucleus-Image"). The MLPerf mode refuses `ep_size > 1`. Var-len packing changes the token count per step and must not be
combined with EP. A local batch shape that changes after the first call is caught on the rank that sees it, but its peers then
wait in the all-to-all: `primus_diffusion_resilience.collective_timeout_s` is the backstop.

## Pipeline parallelism (EP x PP)

`parallelism.pp_size > 1` together with `ep_size > 1` is supported for the Nucleus-Image MoE with the expert-choice router
(experimental: CPU-tested only, no GPU run yet, see the status below).

* The expert mesh is built per pipeline stage and per tensor-parallel coordinate (the flattened `dp x cp` ranks of one stage,
  unflattened into `(ep_shard, ep)`), so every EP group and every `ep_shard` group stays inside one stage. Each stage holds the
  experts of its own MoE layers, split over its own `(ep_shard, ep)`. The experts are drawn from the same values at any
  `pp_size` and `ep_size`. The rest of the model is built on the meta device with a seed per module name under PP, and a build
  without PP draws those layers from one global seed instead, so a no-PP reference starts from the same weights only with
  `primus_diffusion_pp.build: meta` too (the example pair sets it in both configs).
* A stage with no MoE layer (for example stage 0 of a 4-stage cut when the first blocks are dense) holds no experts and has no
  expert FSDP unit; the check that a run has experts applies only without pipeline parallelism.
* `ep_size` must divide the ranks of one stage (`world / pp_size`), not the world. `ep_size` 8 with `pp_size` 2 on 8 ranks is
  refused.
* The Nucleus rotary table needs the image shapes and the text mask on every stage, which the carried activations do not give.
  The model's `PpPlan` therefore sets the generic `stage_kwargs` hook: per-micro-batch, non-carried inputs that every stage
  computes from its own copy of the micro-batch.
* `router: token_choice` with `pp_size > 1` is allowed (see "Token-choice for Nucleus-Image"). Refused with it: `primus_diffusion_moe.metrics: detailed`
  (the per-layer keys are numbered inside a stage; `brief` folds the values over the pipeline group) and
  `primus_diffusion_pp.stage_metadata: dynamic` unless torch provides `PipelineStage.register_forward_context` (torch's own
  metadata inference runs a stage forward with autograd on; the pipeline engine registers a forward context that marks it, so the
  gates do not count it as a training step; without the API use `static`). Everything refused with PP alone (see [pipeline_parallel.md](pipeline_parallel.md)) stays refused.
* Example configs: `examples/diffusion/configs/MI355X/nucleus_moe_reduced_diffusers-pp2_ep2_dp2_m2.yaml` (4 GPUs) and its
  reference `...-ref_ep2_dp2_m2.yaml` (2 GPUs, dp 2, the same two micro-batches per step, no pipeline).

## What EP x TP would take (refused today)

* The expert mesh is already correct for tensor parallelism (an EP group is per tensor-parallel coordinate), so the refusal is
  a product decision, not a mesh limit.
* The model needs a `tp_plan()` and a `tp_head_plan()` for grouped-query attention, the per-block text projection, the dense
  FFN and the shared expert; the router and the packed experts stay replicated over TP.
* As designed the MoE input is replicated across TP after a row-parallel output, so every TP rank would dispatch the same
  tokens and run the same experts: `tp` times the expert compute and expert memory.
* The efficient design splits the tokens over TP before the dispatch (sequence parallel into EP, or an expert-tensor axis). That
  is a new design, not a flag.

## Token-choice routing (opt-in)

`primus_diffusion_moe.router: token_choice` selects a generic token-choice mode for a model that declares
`Capabilities(ep_routers=("token_choice",))` and either builds `TokenChoiceMoE` blocks itself or swaps its layers with a
`to_token_choice()` method (Nucleus-Image does the latter, see "Token-choice for Nucleus-Image" below); a tiny model in the unit
tests that builds its own blocks exercises the mode end to end. Every token picks its top-k experts, so the tokens per expert are
data dependent: a count all-to-all, one `.tolist()` per MoE layer and variable-split all-to-alls. It works at any `ep_size`,
including 1. `top_k` and `shared_expert` are read by `to_token_choice()` only, so they are refused for a model without it.

* `aux_loss_coeff` adds a load-balancing loss; `bias_update_factor` enables an aux-loss-free selection bias, updated after the
  optimizer step from the loads summed over the data-parallel and context-parallel ranks (not on a step the optimizer skipped).
* `expert_backend: grouped_mm` runs the expert GEMMs through Primus-Turbo's `grouped_gemm`; it is refused at setup without Turbo,
  casts activations to the autocast dtype and refuses fp32 with autocast off. With one local expert that receives no row,
  the Primus-Turbo pull request `AMD-AGI/Primus-Turbo#764` (a dense hipBLASLt path that aborts on M = 0) is needed and `grouped_mm` raises a clear error.
  The zero-bubble V and DualPipeV schedules take it only with `primus_diffusion_pp.defer_wgrad: true` (the experts' weight gradient is
  computed in the pipeline's W step; see "Deferred expert weight gradients" in the pipeline-parallel guide).
* Under activation checkpointing the routing of a block is saved in its own checkpoint frame and replayed by the recompute; the
  recompute neither counts loads nor repeats the aux loss. The recompute re-issues the count all-to-all and its `.tolist()`.
* Refused at any `ep_size`: objectives other than `flow_matching`, selective AC. The performance policy pins sync-free
  and the folded clip off, and compile off except under pipeline parallelism with `1f1b` or `dualpipev` with `defer_wgrad` (without activation
  checkpointing), and without pipeline parallelism at `ep_size` 4 with `expert_backend: grouped_mm` (see "Compile"); the metrics callback refuses the sync-free loop.
* Metrics (`moe/...`): `brief` logs the worst-layer imbalance, the coefficient of variation, the dead-expert fraction, the aux
  value and the bias magnitude; `detailed` adds per-layer statistics and the busiest and least busy experts, with a bounded number
  of keys independent of the number of experts. One host read per report step.

## Validation status and what to read carefully

* CPU (gloo, fp32): equivalence of EP2, EP4 and EP8 against one-process gradient accumulation (loss, gradients, routing, noise
  state, final weights), expert FSDP over `ep_shard`, activation checkpointing, resume under another expert placement (EP2 to EP4
  or no EP), token-choice and EP x CP equivalence with mutant tests, and a trainer-level end-to-end run of each example config.
  Run it with `pytest tests/unit_tests/backends/diffusion/diffusers/distributed -q`.
* The worker cases also run on GPU with a `--device cuda` worker argument (fp32, TF32 off), and
  `tools/diffusion_parity/grouped_mm_probe.py` checks Turbo `grouped_gemm` against the loop. The worker cases (EP2, EP4,
  EP8, EP x CP, resume under another placement), the `grouped_gemm` check tool and 20-step trainer smokes on tiny models at EP2,
  EP4 and EP8 passed on a GPU, on an earlier revision of this branch; they were not repeated on this base. On this base a
  20-step trainer smoke of `expert_backend: grouped_mm` on a tiny token-choice model (aux loss and bias update, activation
  checkpointing, zero3 over the dense parts, bf16 autocast over fp32 masters) passed at EP2 on 2 GPUs and at EP4 on 4 GPUs: every loss finite and the
  real Turbo `grouped_gemm` called on every rank. Not run on a GPU: `grouped_mm` inside the workers (they refuse it on a GPU),
  the `ep_band_gate.py` band at trainer
  level, real model sizes, multi-node, step time and convergence.
* EP x PP: CPU (gloo, fp32) equivalence of PP2 x dp2 x EP2 (1F1B and GPipe, with activation checkpointing), PP2 x dp4 x EP2 and EP4,
  and PP4 with a dense-only first stage against one-process gradient accumulation (loss, global norm, every gradient, weights,
  noise state), the Nucleus stage glue against the stock forward bit for bit, checkpoint resume, export, a trainer run, and the
  expert mesh membership of every rank for 13 layouts. **Not yet run: any GPU run of EP x PP**, real model size, step time, memory and convergence.
* In bf16, EP versus EP1 is not bit-identical (all-to-all reduction order, `scatter_add_` atomics, top-k ties). Judge a trainer
  run with `tools/diffusion_parity/ep_band_gate.py`, which compares per-step grad-norm and loss differences against the
  run-to-run band of two identical EP1 runs instead of a fixed first-step tolerance.
* Reading step times: by default EP1 runs the diffusers per-expert loop (a host sync per MoE layer) while EP>1 runs `bmm`, so an
  EP1 versus EP>1 delta is not the pure all-to-all cost; `expert_backend: bmm` set explicitly at `ep_size: 1` runs the same `bmm`
  experts without the all-to-all.
* The safetensors fast path bypasses diffusers' `from_pretrained` key conversions and `_keep_in_fp32_modules` (the strict key and
  shape check turns a mismatch into an error); the `local_experts` context patches `SwiGLUExperts.__init__` class-wide (restored on
  exceptions, not thread-safe).


## Token-choice for Nucleus-Image

`primus_diffusion_moe.router: token_choice` swaps every MoE layer of the Nucleus-Image model to a token-choice layer in place
(`models/nucleus_image/token_choice.py`; same parameter objects and names, plus the fp32 bias buffer `gate.e_score_correction_bias`).
The preset is DeepSeek-V3 style: sigmoid scores, `top_k` 8, the selected scores renormalised and scaled by the layer's `route_scale` (2.5), an
aux-loss-free selection bias (`bias_update_factor` 1e-3) and the shared expert. YAML keys: `top_k`, `shared_expert` (default true),
`aux_loss_coeff` (default 0), `bias_update_factor`; they are refused with the expert-choice router. The router weight keeps its name
(`img_mlp.gate.weight`); with `shared_expert: false` the shared-expert weights are not in the model.

Under pipeline parallelism the gate statistics stay stage-local. The expert counts and the aux values are summed over the stage's
`dp_replicate x dp_shard x cp` group (the bias update and the metrics), the same on every rank of a stage; with `metrics: brief` the folded values are
combined over the pipeline group at report steps. The auxiliary loss reaches the router through `AuxLossAutoScaler`, whose scale is
`DiffusersEngine.aux_loss_scale`: `1 / gradient_accumulation_steps`, and for the pipeline engine `M / gradient_accumulation_steps`, because the
schedule divides every gradient by `M` again (with `M == gradient_accumulation_steps` the scale is 1 and the net weight is `1 / M`, as for the main loss).

Further notes on the token-choice swap:

* **Preset.** The preset forces sigmoid scores (the layer's own `use_sigmoid` is not read). `top_k` is one value for every layer; the per-layer
  `capacity_factors` list of the expert-choice model has no counterpart, so the per-layer FLOPs no longer match the expert-choice model's.
* **Router init.** A random-init model with `router: token_choice` draws each router weight (`[E, 2 * hidden]`) from `N(0, 0.02)` in fp32 with one
  CPU generator per MoE layer, seeded by `expert_seed(seed, layer, "router", 0)` where `layer` is the index in the model's global MoE-layer order. The
  values do not depend on the pipeline split or on `ep_size`. The expert-choice init keeps the stock `nn.Linear` weights.
* **Exports are not loadable as the stock model.** A token-choice export carries the bias buffers
  (`img_mlp.gate.e_score_correction_bias`) and, with `shared_expert: false`, no shared-expert weights. Stock diffusers loads the expert-choice
  architecture: it drops the bias and re-initialises a missing shared expert, with a warning only, and routes with another router. The export
  therefore carries a marker file `primus_nucleus_token_choice.json` (router, `top_k`, shared expert) next to the weights. Primus' `load` reads it,
  swaps the model before loading (with or without an expert slice) and restores the bias; it is refused when `primus_diffusion_moe.router` is not
  `token_choice`, when the YAML `shared_expert` disagrees with the checkpoint, or when the directory has no local safetensors. A YAML `top_k` replaces
  the checkpoint's.
* **Counting.** The gate counts the expert loads and the aux value only for a forward with autograd enabled (a training forward). A no-grad forward
  is not a step forward: this skips the pipeline engine's stage-metadata dry run and, in the non-pipeline engine, no-grad forwards such as an RL old-policy
  pass. Activation checkpointing is non-reentrant (`CheckpointImpl.NO_REENTRANT`, `routed_checkpoint`); a reentrant checkpoint runs its first forward
  without autograd and would count nothing, so the wrappers must stay non-reentrant (a test asserts it).
* **Refused:** `router: token_choice` with LoRA (the swap replaces the router and the experts' class under the adapters).
