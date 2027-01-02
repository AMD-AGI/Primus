# MXFP6 training for Flux models

## Overview

The MXFP6 local spec runs the Flux linears in MXFP6 (E2M3 values, E8M0 scales per block of 32 along the
contraction axis): forward, dgrad and wgrad. The layers live in
`primus/backends/megatron/core/extensions/primus_turbo_mxfp6_local.py` and call Primus-Turbo's MXFP6 op layer (its
packers and A6W6 GEMM); Primus contains no MXFP6 kernel.

Example recipe: `examples/megatron/configs/MI355X/diffusion/flux_12b_ddp_energon_schnell_resample_local_spec_mxfp6.yaml`.

Convergence with this MXFP6 recipe is not validated yet.

## Prerequisites

- **Hardware:** gfx950 (MI355X). The layers check Turbo's `check_mxfp6_support()` when they are built.
- **Primus-Turbo** with the MXFP6 op layer (`primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl`,
  `primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl`, `check_mxfp6_support`): the
  `PRIMUS_TURBO_COMMIT` of `.github/workflows/ci.yaml`, or newer. A release image that predates it has none of
  these: the module still imports there, and building an MXFP6 layer raises with the import error. The
  `FLYDSL_HYBRID` backend is needed only for `mxfp6_default_backend: flydsl_hybrid` (see below); a Primus-Turbo
  without it raises when a layer is built with that value, and runs everything else.
- **Model settings:** `transformer_impl: local`, `tensor_model_parallel_size: 1`, `sequence_parallel: false`.
  Every GEMM dimension (M, N, K of each linear) must be a multiple of 256: N and K are checked when a layer is
  built, M (the token count) by Turbo at the first forward.

## Keys

The keys in the tables of this section and of the per-direction precision section are `BaseDiffusionConfig` fields
(model overrides). The heal keys in the last table are training arguments, which `BaseDiffusionConfig` never sees.
Defaults are as listed: `false` or `null` (off) for the switches, `default` for `mxfp6_default_backend` and `all` for
`mxfp6_fwd_fp4_joint_mlp_parts`. Setting any switch, or a `mxfp6_default_backend` other than `default`, without
`fp6: mxfp6` makes the config raise at start-up.

| key | default | what it does |
|---|---|---|
| `fp6` | `null` | `mxfp6` selects the MXFP6 local spec provider. Cannot be combined with `fp4` or `fp8` (`sensitive_layer_precision: tw_fp8` still works for the sensitive layers). |
| `mxfp6_fused_wgrad_accum` | `false` | The MXFP6 linears write their weight gradient into `main_grad` themselves: a beta=0 store when the step has a single contribution (one microbatch, first use of the weight, contiguous bf16 `main_grad`, no CUDA graphs), otherwise an add (also for a `main_grad` that is not 16-byte aligned, when the GEMM is not on AITER's layout, and always under `torch.compile` without `use_distributed_optimizer`: a compiled layer cannot read `main_grad`'s address, and only the distributed optimizer's padding keeps every view aligned). With `PRIMUS_TURBO_GRAD_OWNERSHIP=1` the grad-buffer clear skips the overwritten slices. Megatron's `gradient_accumulation_fusion` has the same effect on these linears. Needs Megatron DDP: building an MXFP6 linear with either set raises under Megatron-FSDP (`use_megatron_fsdp`), which would copy the layer's placeholder gradient into `main_grad`. |
| `mxfp6_default_backend` | `default` | Turbo's MXFP6 GEMM backend the linears try first (`Float6QuantConfig.default_backend`): `default` (Turbo's native `FLYDSL` kernel), `flydsl_hybrid` (opt in to the generated-asm GEMMs and the tilescale layout), `flydsl`, `aiter`. A value other than `default` needs `fp6: mxfp6`. `default` leaves Turbo's own default in place (today the native `FLYDSL` kernel); `flydsl` names that kernel explicitly. The backends use the same codes, scales and fp32 sums, so `flydsl_hybrid` returns the bits of the default kernel, and so does `aiter` except for a forward with a bias on an aiter without a bias epilogue (it adds the bias in a second bf16 pass). Process-wide: see below. |
| `mxfp6_fused_mlp` | `false` | Builds MLPs as `MXFP6FusedMLP`: fc1, bias + GELU(tanh), fc2 as one op, with the activation applied in the MXFP6 packer. Raises at build time for an MLP it cannot fuse (another activation, a gated linear unit, ...). |

## GEMM backends, layouts and the opt-in

Primus-Turbo runs the MXFP6 GEMMs on three backends: the native `FLYDSL` kernel (the default: no inline assembly,
AITER's operand layout), `FLYDSL_HYBRID` (FlyDSL kernels whose hot loop is a generated asm block; **opt-in**) and
`AITER`. `mxfp6_default_backend` takes the three names and `default`, which leaves Turbo's own default (the native
kernel) in place. Per GEMM, the native kernel and the hybrid return the same bits. A GEMM the default cannot take runs
on another backend with a warning (an error under `PRIMUS_TURBO_STRICT_DISPATCH=1`).

Each GEMM of a layer (forward, dgrad, wgrad; six in the fused MLP) packs its operands in the layout Primus-Turbo
plans for it (`mxfp6_linear_plan`, the plan `gemm_fp6` makes): Turbo first resolves its dispatcher's backend for the
GEMM and picks the layout from it. With the default that is AITER's blob. The tilescale layout, which only `FLYDSL_HYBRID` reads, is planned
only where that backend is the resolved one and takes the shape. Every packer writes straight into the layout its
GEMM reads (and tags its blobs with it, which every Turbo backend checks), so nothing is repacked. The results do not
depend on the layout (same codes, scales and fp32 sums), except a forward with a bias on AITER, which an aiter
without a bias epilogue adds in a second bf16 pass.

To opt in to the hybrid, set the Primus key (it becomes `Float6QuantConfig.default_backend`, a default that falls back
through Turbo's dispatcher where the hybrid cannot take a GEMM, as `Float8QuantConfig.default_backend` does):

```yaml
mxfp6_default_backend: flydsl_hybrid   # default: "default" (Turbo's native FLYDSL kernel); "flydsl" / "aiter" also accepted
```

Pinning is different: `turbo_gemm_backend: fp6:flydsl_hybrid` (or `PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid`) makes
a GEMM the hybrid cannot take raise instead of falling back, and `fp6:aiter` / `fp6:flydsl` pin the other backends
(AITER's layout). A pin beats `mxfp6_default_backend`.

`mxfp6_default_backend` is **process-wide**, not a property of a layer: every MXFP6 layer build sets it
(`set_default_backend`, from its config), and every MXFP6 GEMM reads it when it runs. Layers built with different
values in one process therefore all use the value of the last build; one config builds all its layers with one value.
The layout policy is the other way round: each layer reads it when it is built. The backend Turbo resolves for each
GEMM, and the layout planned from it, are answered per GEMM shape and setting (cached): a backend pinned later with
`set_gemm_backend` / `PRIMUS_TURBO_GEMM_BACKEND` is seen by the next plan.

## Per-direction precision: MXFP4 backward and forward

These keys run some GEMMs of the MXFP6 linears in MXFP4 (A4W4, every operand rounded to nearest). The forward's
packers write the MXFP4 directions next to the MXFP6 rows from the same read. They need a Primus-Turbo with MXFP4
directions in its MXFP6 packers (`gemm_fp6_impl(layout="fp4")`, `mxfp6_fp4_gemm_supported`); on an older Turbo,
building a layer with one of them set raises. A GEMM whose shape Turbo does not serve in MXFP4 runs MXFP6 and is
reported once per direction and shape by a warning (from an eager forward; not while torch.compile traces).

No shipped recipe sets these keys, or the forward healing keys below. Their numerics are checked only at unit level
(the MXFP4 linear equals a composition of Turbo's packers and GEMMs on the same packs bit for bit; the fused MLP's
MXFP4 GEMMs are checked for their plan and against BF16); training quality with them is not validated.

| key | default | what it does |
|---|---|---|
| `mxfp6_bwd_fp4_dgrad` | `false` | Every MXFP6 linear's dgrad in MXFP4. |
| `mxfp6_bwd_fp4_wgrad` | `false` | Every MXFP6 linear's wgrad in MXFP4 (into `main_grad` under `mxfp6_fused_wgrad_accum` as before). |
| `mxfp6_fwd_fp4_joint_mlp` | `false` | The forward of the Flux joint blocks' MLP linears in MXFP4, for the parts below. The last joint block has no text MLP. |
| `mxfp6_fwd_fp4_joint_mlp_parts` | `all` | `all`, or a comma list of `img_fc1`, `img_fc2`, `txt_fc1`, `txt_fc2`. |
| `mxfp6_fwd_fp4_joint_txt_proj` | `false` | The forward of the joint blocks' text-stream attention out-projection in MXFP4. |

Forward healing moves the MXFP4 forwards back to MXFP6 at a preset iteration. These are training arguments
(`primus/configs/modules/megatron/primus_megatron_module.yaml`), handled by
`primus/backends/megatron/patches/mxfp6_fwd_fp4_heal_patches.py`:

| key | default | what it does |
|---|---|---|
| `mxfp6_fwd_fp4_heal_iter` | `0` | After N (this value) completed steps (the first healed step is the one logged as N+1) the marked forwards run MXFP6. `0` never switches. |
| `mxfp6_fwd_fp4_heal_layers_per_iter` | `0` | Transformer layers switched per step from then on; `0` switches all at once. |
| `mxfp6_fwd_fp4_heal_order` | `deep_to_shallow` | Order of a gradual switch: `deep_to_shallow` or `shallow_to_deep`. |

The healed set is a function of the iteration only, so every rank switches the same layers at the same step and a
resumed run lands in the same state. The first step after a switch recompiles the healed variant of each block.
