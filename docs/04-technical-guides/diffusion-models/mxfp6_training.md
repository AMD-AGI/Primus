# MXFP6 training for Flux models

## Overview

The MXFP6 local spec runs the Flux linears in MXFP6 (E2M3 values, E8M0 scales per block of 32 along the
contraction axis): forward, dgrad and wgrad. The layers live in
`primus/backends/megatron/core/extensions/primus_turbo_mxfp6_local.py` and call Primus-Turbo's MXFP6 op layer (its
packers and A6W6 GEMM); Primus contains no MXFP6 kernel.

Example recipe: `examples/megatron/configs/MI355X/diffusion/flux_12b_ddp_energon_schnell_resample_local_spec_mxfp6.yaml`.

## Prerequisites

- **Hardware:** gfx950 (MI355X). The layers check Turbo's `check_mxfp6_support()` when they are built.
- **Primus-Turbo** with the MXFP6 op layer (`primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl`,
  `primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl`). On an older Turbo the module still imports,
  and building an MXFP6 layer raises with the import error.
- **Model settings:** `transformer_impl: local`, `tensor_model_parallel_size: 1`, `sequence_parallel: false`.
  Every GEMM dimension (M, N, K of each linear) must be a multiple of 256: N and K are checked when a layer is
  built, M (the token count) by Turbo at the first forward.

## Keys

All keys are `BaseDiffusionConfig` fields (model overrides) and default to off. Every key below other than `fp6`
needs `fp6: mxfp6`; the config raises at start-up otherwise.

| key | default | what it does |
|---|---|---|
| `fp6` | `null` | `mxfp6` selects the MXFP6 local spec provider. Cannot be combined with `fp4` or `fp8` (`sensitive_layer_precision: tw_fp8` still works for the sensitive layers). |
| `mxfp6_fused_wgrad_accum` | `false` | The MXFP6 linears write their weight gradient into `main_grad` themselves: a beta=0 store when the step has a single contribution (one microbatch, first use of the weight, contiguous bf16 `main_grad`, no CUDA graphs), otherwise an add. With `PRIMUS_TURBO_GRAD_OWNERSHIP=1` the grad-buffer clear skips the overwritten slices. Megatron's `gradient_accumulation_fusion` has the same effect on these linears. |
| `mxfp6_fused_mlp` | `false` | Builds MLPs as `MXFP6FusedMLP`: fc1, bias + GELU(tanh), fc2 as one op, with the activation applied in the MXFP6 packer. Raises at build time for an MLP it cannot fuse (another activation, a gated linear unit, ...). |

## GEMM backends, layouts and the opt-outs

Primus-Turbo runs the MXFP6 GEMMs on three backends, in this order: `FLYDSL_HYBRID` (the default: FlyDSL kernels whose
hot loop is a generated asm block), the native `FLYDSL` kernel (the fallback for the same GEMM, no inline assembly)
and `AITER`. A GEMM the default cannot take runs on the next backend with a warning.

Each GEMM of a layer (forward, dgrad, wgrad; six in the fused MLP) packs its operands in the layout Primus-Turbo
plans for its shape (`mxfp6_gemm_layout`): the tilescale layout wherever Turbo's `FLYDSL_HYBRID` backend reads it,
AITER's blob otherwise. Every packer writes straight into the layout its GEMM reads, so nothing is repacked. The
results do not depend on the layout (same codes, scales and fp32 sums), except a forward with a bias on AITER, which
an aiter without a bias epilogue adds in a second bf16 pass.

To pack every GEMM in AITER's layout, pin Turbo's MXFP6 backend to `aiter` or to the native `flydsl` kernel (both
read that layout only), either with the existing Primus key or with Turbo's environment variable:

```yaml
turbo_gemm_backend: fp6:aiter          # or fp6:flydsl; or: PRIMUS_TURBO_GEMM_BACKEND=fp6:aiter
```

`fp6:flydsl_hybrid` pins the default backend: the same kernels as with no setting, except that a GEMM it cannot take
raises instead of falling back. A pinned backend also turns off the two-segment GEMM below (it reads the tilescale
layout only) when the pin is `aiter` or `flydsl`.

The layers read the policy once, when they are built.

## Per-direction precision: MXFP4 backward and forward

These keys run some GEMMs of the MXFP6 linears in MXFP4 (A4W4, every operand rounded to nearest). The forward's
packers write the MXFP4 directions next to the MXFP6 rows from the same read. They need a Primus-Turbo with MXFP4
directions in its MXFP6 packers (`gemm_fp6_impl(layout="fp4")`, `mxfp6_fp4_gemm_supported`); on an older Turbo,
building a layer with one of them set raises. A GEMM whose shape Turbo does not serve in MXFP4 runs MXFP6 and is
reported once per direction and shape by a warning (from an eager forward; not while torch.compile traces).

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
| `mxfp6_fwd_fp4_heal_iter` | `0` | From this iteration the marked forwards run MXFP6. `0` never switches. |
| `mxfp6_fwd_fp4_heal_layers_per_iter` | `0` | Transformer layers switched per iteration; `0` switches all at once. |
| `mxfp6_fwd_fp4_heal_order` | `deep_to_shallow` | Order of a gradual switch: `deep_to_shallow` or `shallow_to_deep`. |

The healed set is a function of the iteration only, so every rank switches the same layers at the same step and a
resumed run lands in the same state. The first step after a switch recompiles the healed variant of each block.
