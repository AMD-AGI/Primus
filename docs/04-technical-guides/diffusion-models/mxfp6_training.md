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
| `mxfp6_default_backend` | `default` | Turbo's MXFP6 GEMM backend the linears try first (`Float6QuantConfig.default_backend`): `default` (Turbo's native `FLYDSL` kernel), `flydsl_hybrid` (opt in to the generated-asm GEMMs and the tilescale layout), `flydsl`, `aiter`. Needs `fp6: mxfp6`. Each GEMM returns the same bits on either kernel; the opt-in as a whole is not bit-equal to the default where it also enables a fusion that rounds differently (the Flux fusions' `mxfp6_single_linear2_cat`). |
| `mxfp6_fused_mlp` | `false` | Builds MLPs as `MXFP6FusedMLP`: fc1, bias + GELU(tanh), fc2 as one op, with the activation applied in the MXFP6 packer. Raises at build time for an MLP it cannot fuse (another activation, a gated linear unit, ...). |

## GEMM backends, layouts and the opt-outs

Primus-Turbo runs the MXFP6 GEMMs on three backends: the native `FLYDSL` kernel (the default: no inline assembly,
AITER's operand layout), `FLYDSL_HYBRID` (FlyDSL kernels whose hot loop is a generated asm block; **opt-in**) and
`AITER`. Per GEMM, the native kernel and the hybrid return the same bits (a whole run with the opt-in can still differ: see
the key's row above). A GEMM the default cannot take runs on another
backend with a warning (an error under `PRIMUS_TURBO_STRICT_DISPATCH=1`).

Each GEMM of a layer (forward, dgrad, wgrad; six in the fused MLP) packs its operands in the layout Primus-Turbo
plans for it (`mxfp6_gemm_layout`): Turbo first resolves its dispatcher's backend for the GEMM and picks the layout
from it. With the default that is AITER's blob. The tilescale layout, which only `FLYDSL_HYBRID` reads, is planned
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
(AITER's layout). A pin beats `mxfp6_default_backend`. A pin to `aiter` or `flydsl` also turns off the two-segment
GEMM below (it reads the tilescale layout only).

The layers read `mxfp6_default_backend` and the layout policy when they are built. The backend Turbo resolves for each GEMM, and the layout planned from it, are answered per GEMM shape and setting (cached): a backend pinned later with `set_gemm_backend` / `PRIMUS_TURBO_GEMM_BACKEND` is seen by the next plan, and the default of a built layer does not change.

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

## Attention prologue fusions (Flux)

These keys fuse the Flux attention prologue: the QKV projection, the QK RMSNorm and the interleaved RoPE. They
need Primus-Turbo's `dit_qk_norm_rope` (`primus_turbo.pytorch.ops`); the MXFP6 ones also need its `return_rstd`
option and its MXFP6 packer prologue for the QK-norm + RoPE backward. The `mxfp6_` prefix groups the keys with the
MXFP6 recipe: `mxfp6_fused_qk_rope` also works without `fp6`.

| key | default | needs | what it does |
|---|---|---|---|
| `mxfp6_fused_qk_rope` | `false` | Turbo's `dit_qk_norm_rope`; every QK norm a `torch.nn.RMSNorm` | The QK norm and RoPE as one kernel per direction, per stream. When it cannot apply (no op, or a norm that is not an RMSNorm with a weight), a warning gives the reason and the path stays unfused. A step whose shapes the op does not take (grouped-query attention, packed sequences, norm weights of another dtype than the activations) runs the unfused norm and RoPE. |
| `mxfp6_fused_qkv` | `off` | `fp6` | `auto` / `on`: the QKV projection, norm and RoPE as one MXFP6 autograd Function whose backward packs d(QKV) in the packer's prologue instead of writing it. `auto` falls back with a warning when unusable (non-interleaved RoPE, head_dim other than the prologue's, GQA, odd head count, different q / k norm epsilons, a Turbo without `return_rstd`, ...), `on` raises. |
| `mxfp6_strided_v` | `false` | `mxfp6_fused_qkv` | v reaches attention as a strided view of the QKV output instead of a copy (in a joint block with `mxfp6_joint_qkv`, one view over both streams). |
| `mxfp6_joint_qkv` | `false` | `mxfp6_fused_qkv`, `mxfp6_strided_v` | The joint blocks' two streams project into one buffer and one `dit_qk_norm_rope` call writes the joint q / k and a joint v view, so nothing is concatenated. When the two streams' norm epsilons differ, a warning says so and the streams project separately. |

## Out-projection fusions (Flux)

A Flux single block computes `residual + gate * (mlp(x) + b2 + proj(attn))`, so fc2 and the attention
out-projection receive the same gradient. These keys need `fp6` and Primus-Turbo's DiT fusions (its shared-pack
rule `mxfp6_shared_pack_layout`, the gate prologue `quantize_mxfp6_gate_mul`, the two-segment GEMM
`gemm_tilescale_cat_out_impl` with `mxfp6_cat_supported`). Each needs the key before it in the chain
`mxfp6_fused_mlp` -> `mxfp6_shared_grad_pack` -> `mxfp6_gate_mul_pack` -> `mxfp6_single_linear2_cat`.

| key | default | what it does |
|---|---|---|
| `mxfp6_shared_grad_pack` | `false` | The single block's MLP and out-projection as one Function that packs their shared gradient once. A block whose modules cannot pair (no fused MLP, a biased out-projection, different layouts, a Turbo without the shared-pack rule) raises when it is built; a call whose gradient packs would need two layouts runs the separate Functions with a warning. |
| `mxfp6_shared_grad_pack_bias` | `false` | fc2's bias gradient from that pack's column sums. Not with `mxfp6_gate_mul_pack`. |
| `mxfp6_gate_mul_pack` | `false` | The Function also owns the gate multiply: the packer forms `gate * dy` while packing. Without the gate prologue in Turbo, or without an fc2 bias, the block warns when it is built and runs the ungated shared pack. |
| `mxfp6_gate_mul_pack_bias` | `false` | fc2's bias gradient from the gated pack's column sums. |
| `mxfp6_single_linear2_cat` | `false` | The out-projection and fc2 forward GEMMs as one two-segment tilescale GEMM whose epilogue adds fc2's bias and the gated residual (one rounding of `proj + fc2` instead of two, so not bitwise the two-GEMM path: with `mxfp6_default_backend: flydsl_hybrid`, which enables it, the losses of the Flux smoke are equal to the default run's up to step 7 and differ by about 3e-7 from step 8). It needs `mxfp6_default_backend: flydsl_hybrid` (or a `fp6:flydsl_hybrid` pin): the kernel is Turbo's `FLYDSL_HYBRID` entry of `gemm_fp6_cat_out_impl`, and tilescale operands are planned only where that backend is the resolved one. Where Turbo has no kernel for the shape or a GEMM is not on the tilescale layout (including with the default native backend), a warning says so and the two GEMMs run. |
| `mxfp6_joint_proj` | `false` | A joint block's two out-projections as one Function whose dgrads write one dO. Bitwise the separate Functions. Modules it cannot pair raise at build time; a call with unaligned rows runs the separate Functions with a warning. |

## Small gradients and the LN-modulate backward (Flux)

| key | default | needs | what it does |
|---|---|---|---|
| `mxfp6_fused_small_grads` | `false` | `fp6`, `mxfp6_fused_wgrad_accum` (or `gradient_accumulation_fusion`) | The MXFP6 Functions write the gradients they reduce themselves into `main_grad`: the QK-norm weights' and the QKV bias's (fused QKV path), fc1's bias (fused MLP), fc2's when a single block's Function takes it from its gradient pack. Same rule as their weight gradient (a beta=0 overwrite with one microbatch per step, else an add). |
| `mxfp6_ln_mod_strided` | `false` | Turbo's `fused_ln_modulate` options (`LN_MOD_STRIDED`) | AdaLN's fused LN-modulate reads the scale / shift chunks of the modulation output in place instead of copying them. |
| `mxfp6_fused_ln_mod_bwd` | `false` | Turbo's `fused_ln_modulate` options (`LN_MOD_SINGLE_PASS`) | The LN-modulate backward as one pass over the gradient and x, over 16 sequence slices. |
| `mxfp6_ln_bwd_fused_sum` | `false` | `mxfp6_fused_ln_mod_bwd` | An Inductor post-grad pass folds the sum of the norm output's two incoming gradients (a single block's attention and MLP) into that pass. |

The LN-modulate keys change speed only. On a Primus-Turbo without the `fused_ln_modulate` options they warn and AdaLN
keeps its unfused ops; `mxfp6_ln_bwd_fused_sum` warns and leaves Inductor's `post_grad_custom_post_pass` alone when
another pass is already installed. They do not need `fp6`.

## AdaLN modulation linear on Primus-Turbo (Flux)

The AdaLN modulation linear is bf16 and does not need `fp6`; the keys carry no `mxfp6_` prefix.

| key | default | what it does |
|---|---|---|
| `adaln_gemm_backend` | `hipblaslt` | `turbo` runs the linear's forward (bias in the epilogue), dgrad and wgrad on Primus-Turbo's AdaLN GEMMs (`primus_turbo.pytorch.kernels.gemm.adaln_gemm_impl`, FlyDSL, gfx950) where they serve the shape, decided per pass (M up to 64; the dgrad up to 32); every other pass, shape, a GPU without them or a Turbo without the ops (with a warning) runs on torch. |
| `adaln_wgrad_main_grad` | `false` | The linear's weight gradient into `main_grad` under the MXFP6 linears' rules (a beta=0 overwrite recorded for the grad-buffer ownership patch when it is the step's single contribution, else an add). |

Both need `tensor_model_parallel_size: 1` and no sequence parallelism on the linear; otherwise the linear keeps
Megatron's path (with a warning).
