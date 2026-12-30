# Diffusers path (`model.impl: diffusers`)

Training of diffusion transformers on AMD GPUs by subclassing the model classes of the `diffusers` library
(`FluxTransformer2DModel`, `WanTransformer3DModel`, `QwenImageTransformer2DModel`, ...) and adding what training needs:
FSDP2 and other sharding, context parallelism, Primus-Turbo kernels, FP8 / MX linears, LoRA, checkpointing, metrics. The
native diffusion backend is untouched and remains the default; the package is
`primus/backends/diffusion/diffusers/`.

| Page | What it answers |
|---|---|
| [support_matrix.md](support_matrix.md) | which model declares which capability (generated from the registry) |
| [model_api.md](model_api.md) | adding a model from another package (entry point) and declaring its capabilities |
| [dependencies.md](dependencies.md) | pinned versions, how they are installed, who owns what |
| [logging.md](logging.md) | metric sinks: MLflow, TensorBoard and W&B, the options and what they log |
| [model_breadth.md](model_breadth.md) | FLUX.2 / Klein and Mochi-1 adapters: conventions, limits, what ran |
| [kept-turbo-ops.md](kept-turbo-ops.md) | keeping FFN outputs in selective AC (`keep_ffn_up_outputs`, `keep_qkv_outputs`, `ffn_down_fused`; the latter needs Primus-Turbo >= v0.8.0) and the fused Wan projections (`fused_qkv`) |
| [varlen.md](varlen.md) | packed variable-length text batches: what changes, limits, refusals |
| [context_parallel.md](context_parallel.md) | Ulysses / ring context parallelism: modes, YAML keys, constraints, supported models |
| [tensor_parallel.md](tensor_parallel.md) | tensor parallelism (supported at TP 2 in the configurations it lists for Wan 2.2 A14B, on a loss-curve check; verified in fp32 for Flux and Qwen-Image, on step-1 gradients and not on training steps; everything else experimental): support levels, models, plans, composition, opt-ins (compile, sequence parallelism), refusals, evidence |
| [pipeline_parallel.md](pipeline_parallel.md) | pipeline parallelism (EXPERIMENTAL, GPU validation pending): mesh axis, stages, refusals, evidence |
| [expert_parallel.md](expert_parallel.md) | expert parallelism for MoE models (experimental): options, refusals, validation status |
| `primus/backends/diffusion/diffusers/README.md` | every option section, defaults and limits |
| `examples/diffusion/configs/` | runnable configs per hardware (`MI355X/` recipes, `smoke/` end-to-end smokes) |

## Run something in five minutes

1. Use an image with torchao >= 0.16 and Primus-Turbo; the prepare hook installs the other pins at launch (see
   [dependencies.md](dependencies.md)). The released `rocm/primus` images (v26.8 to v26.11) ship torchao 0.15, so the hook
   stops on each of them. Build the image from `.github/workflows/docker/Dockerfile`: it builds torchao from source for ROCm
   and installs the pinned diffusers, torchao and peft and Primus-Turbo on top of the base image.
2. Pick a config: `examples/diffusion/configs/MI355X/wan2.1_t2v_1.3b_diffusers-pretrain.yaml` (Wan 2.1 1.3B, precomputed
   latents) or `.../flux.1_schnell_t2i_diffusers-synthetic-pretrain.yaml` (FLUX.1-schnell on synthetic data, no dataset).
3. Launch it with the Primus CLI as any other module (`framework: diffusion`, `model.impl: diffusers` comes from the
   preset). `MAX_STEPS`, `OUTPUT_DIR`, `DATASET_PATH` are Primus config interpolations with defaults inside the YAML.
4. Generate from an export: `python -m primus.backends.diffusion.diffusers.generate --config gen.yaml` (a starting point is
   `examples/diffusion/configs/smoke/generate/wan2.1_t2v_1.3b-generate-smoke.yaml`).

## Check your install without a dataset

The end-to-end smokes train a tiny random-init model for 20 steps on a fixed synthetic batch and check that the loss falls
and that a run resumed from step 10 reproduces steps 11-20:

```bash
pytest tests/integration_tests/backends/diffusion/diffusers/e2e -q -rs
```

On a machine without a GPU the same checks run on CPU (`test_smoke_cpu`); on an MI355X the `gpu`-marked variants run.
The configs are in `examples/diffusion/configs/smoke/` (`tiny_wan_diffusers-smoke.yaml`, `tiny_qwen_image_diffusers-smoke.yaml`,
`tiny_flux_diffusers-smoke.yaml`).

## Tests and CI

* CPU suite: `pytest tests/unit_tests/backends/diffusion/diffusers -q`.
* GPU tests: `tests/integration_tests/backends/diffusion/diffusers/` (markers `gpu`, `gfx950`, `multi_gpu(n)`;
  `--require-gpu` turns a hardware skip into a failure).
* CI: the core unit steps collect `tests/unit_tests/backends/diffusion/diffusers` like any other backend. The CI image
  carries the diffusers pins (`.github/workflows/docker/Dockerfile` installs them on top of `BASE_IMAGE`; see
  `dependencies.md`), so every module runs. On an image without the pins, such as the stock `rocm/primus:v26.8` image, every
  module marked `# requires-diffusers` is skipped when the pins are not met (trainer, engine, loop, models, objectives,
  samplers and most resilience and sync-free tests). The gfx950 GPU job also runs
  `tests/integration_tests/backends/diffusion/diffusers/` in a step of its own (`-m "not weekly"`, all tests in the full tier;
  `--require-gpu`); that step needs the pins in the image, and a pull request runs it only when the change touches the
  diffusers path or code it shares (`RUN_DIFFUSERS` in `ci.yaml`). It also runs the CPU tests of the parity tools. The step
  passes `-rs`, so the CI log lists every skip. Skips that are not hardware skips stay skips under `--require-gpu`: tests that
  need a checkpoint or dataset `ci.yaml` does not mount (the CLI test on the stock Wan directory
  `test_generate_cli_on_the_stock_wan_directory` and the three `test_loader_against_a_target_step_time_on_the_real_dataset`
  cases).

## Per-area docs

Per-area pages (`docs/04-technical-guides/diffusion-models/diffusers/<area>.md`) are linked here when they exist. Features are described as validated (run on MI355X or the CPU test suite) or not validated (unit-tested only).
