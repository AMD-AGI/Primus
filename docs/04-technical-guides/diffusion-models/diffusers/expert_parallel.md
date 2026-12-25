# Expert parallelism on the diffusers path (experimental)

`parallelism.ep_size` (default 1) spreads the experts of a mixture-of-experts diffusion transformer over `ep` ranks of
the data-parallel group. It is opt-in and **experimental**: it is validated by CPU tests (gloo, fp32) and exercised on a GPU only at small scale
(unit-size workers and 20-step smokes on tiny models, below); real model sizes, multi-node runs, performance and convergence are not
validated. The shipped Nucleus configs use the expert-choice router. The code is plain torch plus Primus-Turbo's public `grouped_gemm` for the
optional grouped backend; no kernel lives in Primus. The implementation is `distributed/ep.py` (placement, dispatch,
refusals), `distributed/ep_token_choice.py` (token-choice routing) and `models/nucleus_image/` (the model adapter).

## What it does

* Model: the Nucleus-Image MoE (`nucleus_moe`, diffusers `NucleusMoEImageTransformer2DModel`) declares
  `Capabilities(ep=True)` and an `ep_plan()` (its MoE layers). Another model joins the same way.
* Experts: the packed expert weights become DTensors `Shard(0)` on an `ep` mesh axis. FSDP2 shards them again over
  `ep_shard = dp * cp / ep` and divides their gradients by the data-parallel size, so the result is the mean over all
  samples. Every other parameter (router, shared expert, attention, embedders) stays replicated and is sharded as a
  dense parameter.
* Mesh: `ep` re-uses the data-parallel ranks (and the context-parallel ranks when the token-choice router is used);
  an EP group is `ep` consecutive ranks. `ep` must divide `dp_replicate * dp_shard * sp_size`.
* Expert-choice routing (default, Nucleus-Image): every expert takes the same number of tokens, so one equal-split
  all-to-all in each direction per MoE layer and a batched matmul over the local experts are enough: no split sizes and no
  host synchronisation.
* Router precision: `primus_diffusion_moe.router_dtype: float32` (default) computes the router logits and scores in fp32 for
  every model with an `ep_plan()`, also at `ep_size: 1`, so an EP1 run and an EP>1 run route the same tokens.
  `router_dtype: model` keeps the stock router (bf16 under autocast). It is refused with `bf16_all_gather`, and the
  performance policy pins that off.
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
| `primus_diffusion_moe.aux_loss_coeff`, `bias_update_factor` | off | token-choice load balancing |
| `primus_diffusion_moe.metrics`, `metrics_interval` | `off` | token-choice load-balance metrics |

Example configs for a reduced Nucleus-Image MoE (random init, synthetic latents, one node, dp 8) at EP 1, 2, 4 and 8 are
`examples/diffusion/configs/MI355X/nucleus_moe_reduced_diffusers-ep{1,2,4,8}_dp8.yaml`.

## Refusals (at setup)

Expert-parallel runs are refused with: HSDP (`dp_replicate > 1`), `ddp` / `zero1` sharding, quantization, LoRA, compile,
in-loop validation sampling, selective AC (`keep_*`), `optimizer.impl: fused`, an explicit folded clip, any objective but
`flow_matching`, `drop_last: false`, and a data index with several latent shapes (the equal-split contract: every
expert-parallel rank runs the same local batch shape). Context parallelism is refused with expert-choice routing (it picks the
top tokens over a sample's whole sequence) and allowed with token-choice. Tensor parallelism is refused with a named setup error (the experts would run on every tensor-parallel rank, and no
expert-parallel model has a tensor-parallel plan), and pipeline parallelism is refused for now. The MLPerf mode refuses `ep_size > 1`. Var-len packing changes the token count per step and must not be
combined with EP. A local batch shape that changes after the first call is caught on the rank that sees it, but its peers then
wait in the all-to-all: `primus_diffusion_resilience.collective_timeout_s` is the backstop.

## Token-choice routing (opt-in)

`primus_diffusion_moe.router: token_choice` selects a generic token-choice mode for a model that declares
`Capabilities(ep_routers=("token_choice",))` and builds `TokenChoiceMoE` blocks. No registered model does yet; a tiny model in
the unit tests exercises it end to end. Every token picks its top-k experts, so the tokens per expert are data dependent: a count
all-to-all, one `.tolist()` per MoE layer and variable-split all-to-alls. It works at any `ep_size`, including 1.

* `aux_loss_coeff` adds a load-balancing loss; `bias_update_factor` enables an aux-loss-free selection bias, updated after the
  optimizer step from the loads summed over the data-parallel and context-parallel ranks (not on a step the optimizer skipped).
* `expert_backend: grouped_mm` runs the expert GEMMs through Primus-Turbo's `grouped_gemm`; it is refused at setup without Turbo,
  casts activations to the autocast dtype and refuses fp32 with autocast off. With one local expert that receives no row,
  the Primus-Turbo pull request `AMD-AGI/Primus-Turbo#764` (a dense hipBLASLt path that aborts on M = 0) is needed and `grouped_mm` raises a clear error.
* Under activation checkpointing the routing of a block is saved in its own checkpoint frame and replayed by the recompute; the
  recompute neither counts loads nor repeats the aux loss. The recompute re-issues the count all-to-all and its `.tolist()`.
* Refused at any `ep_size`: objectives other than `flow_matching`, compile, selective AC. The performance policy pins sync-free,
  compile and the folded clip off, and the metrics callback refuses the sync-free loop.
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
* In bf16, EP versus EP1 is not bit-identical (all-to-all reduction order, `scatter_add_` atomics, top-k ties). Judge a trainer
  run with `tools/diffusion_parity/ep_band_gate.py`, which compares per-step grad-norm and loss differences against the
  run-to-run band of two identical EP1 runs instead of a fixed first-step tolerance.
* Reading step times: by default EP1 runs the diffusers per-expert loop (a host sync per MoE layer) while EP>1 runs `bmm`, so an
  EP1 versus EP>1 delta is not the pure all-to-all cost; `expert_backend: bmm` set explicitly at `ep_size: 1` runs the same `bmm`
  experts without the all-to-all.
* The safetensors fast path bypasses diffusers' `from_pretrained` key conversions and `_keep_in_fp32_modules` (the strict key and
  shape check turns a mismatch into an error); the `local_experts` context patches `SwiGLUExperts.__init__` class-wide (restored on
  exceptions, not thread-safe).
