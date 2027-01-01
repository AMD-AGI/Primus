# Diffusers path: support matrix

What each model of the diffusers path (`model.impl: diffusers`) declares. The capability table below is generated from
the model registry by `docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py`; a test
(`tests/unit_tests/backends/diffusion/diffusers/test_support_matrix.py`) fails when it is stale, so the page
cannot disagree with the code. Requests for a capability a model does not declare fail at config validation with a message,
they are never ignored.

## Capabilities (generated)

<!-- BEGIN GENERATED: capabilities (docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py) -->

Model interface version 1. Rows: `model.name` in a config; the diffusers class is the stock class each Primus class extends.

| `model.name` | Primus class | diffusers class | `cp` | `tp` | `ep` | `ep_routers` | `pp` | `pp_cp` | `fp8` | `mx` | `mx_formats` | `lora` | `varlen` | `reference_objective_profiles` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `flux` | `PrimusFluxTransformer` | `FluxTransformer2DModel` | yes | yes | - | - | - | - | yes | yes | all | yes | - | - |
| `flux2` | `PrimusFlux2Transformer` | `Flux2Transformer2DModel` | yes | - | - | - | - | - | yes | yes | mxfp8 | yes | - | - |
| `mochi` | `PrimusMochiTransformer` | `MochiTransformer3DModel` | - | - | - | - | - | - | - | - | - | yes | - | - |
| `nucleus_moe` | `PrimusNucleusMoEImageTransformer` | `NucleusMoEImageTransformer2DModel` | yes | - | yes | expert_choice, token_choice | yes | yes | - | - | - | - | - | - |
| `qwen_image` | `PrimusQwenImageTransformer` | `QwenImageTransformer2DModel` | yes | yes | - | - | - | - | yes | - | - | yes | yes | - |
| `wan` | `PrimusWanTransformer` | `WanTransformer3DModel` | yes | yes | - | - | yes | - | yes | yes | all | yes | yes | yes |
| `wan2_2_a14b` | `PrimusWan22A14BTransformer` | `WanTransformer3DModel` | yes | yes | - | - | yes | - | yes | yes | all | yes | yes | - |

<!-- END GENERATED: capabilities -->

Column meaning (`primus/backends/diffusion/diffusers/interface.py`, `Capabilities`): `cp` context parallelism (Ulysses /
ring, `parallelism.sp_size`), `tp` tensor parallelism, `ep` expert parallelism (experimental, exercised on a GPU only at small scale; see [expert_parallel.md](expert_parallel.md)), `pp` pipeline parallelism, `pp_cp` pipeline parallelism together with context parallelism (a CP-aware stage entry; see
[pipeline_parallel.md](pipeline_parallel.md)), `fp8` FP8
linears / attention, `mx` MXFP8 / MXFP4 linears, `mx_formats` the MX formats `mx` covers (`all` unless the model lists
them: `mx` with `mx_formats=("mxfp8",)` is MXFP8 only), `lora` PEFT LoRA, `varlen` packed variable-length batches,
`ep_routers` the routers an `ep` model accepts (`primus_diffusion_moe.router`; shown only when `ep` is declared),
`reference_objective_profiles` the `wan_reference` objective profile (Wan 2.1 T2V only). A column that is `-` in every row
is a declared slot nobody fills yet. A `yes` in the `tp` column means the model declares a tensor-parallel plan, not that every use
is supported: TP 2 is supported for Wan 2.2 A14B (loss-curve check) and verified in fp32 for Flux (step-1 gradients and the
optimizer path, not training steps) and Qwen-Image (step-1 gradients on synthetic input, not training steps or real data), in the
configurations listed in [tensor_parallel.md](tensor_parallel.md), "Support levels", and every other TP use is experimental (that
section also has the opt-ins compile and sequence parallelism, and the refusals, which include `mx` linears under TP).
`pp` is experimental: it is validated on CPU and on tiny models on GPU only (see
[pipeline_parallel.md](pipeline_parallel.md)).

## Features every model has (not capability-gated)

Declared in code rather than per model: FSDP2 (`zero3`), `zero2`, `zero1`, `ddp` and `zero1_flat` (flat-bucket data parallel) sharding (`parallel.sharding`),
activation checkpointing, per-block `torch.compile`, Primus-Turbo flash attention (`primus_diffusion_attention.backend`),
resumable checkpoints (DCP) with async save, diffusers-format `final/` and export, MLflow metrics, profiler, the sync-free
loop. Their options and limits are in `primus/backends/diffusion/diffusers/README.md`.

## Evidence levels

The table says what a model *accepts*. How well each feature is *validated* differs, and the terms used here are:

* **validated**: run on MI355X (or the CPU test suite).
* **not validated**: implemented and unit-tested only, not run on the target hardware.

This page does not restate measurements: they live in the PR descriptions and would go stale here. A feature with a `yes` cell and no hardware run is called out in the per-area docs under
`docs/04-technical-guides/diffusion-models/diffusers/`.

## Updating

1. Add or change a model's `capabilities = Capabilities(...)` in its class (one field per line).
2. Run `python docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py` from the repository root and commit the result.
3. `python docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py --check` is what the test runs.
