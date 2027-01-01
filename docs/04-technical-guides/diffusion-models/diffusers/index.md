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
| [kept-turbo-ops.md](kept-turbo-ops.md) | keeping FFN outputs in selective AC (`keep_ffn_up_outputs`, `keep_qkv_outputs`, `ffn_down_fused`; the latter needs Primus-Turbo >= v0.8.0) and the fused Wan projections (`fused_qkv`) |
| [varlen.md](varlen.md) | packed variable-length text batches: what changes, limits, refusals |
| [context_parallel.md](context_parallel.md) | Ulysses / ring context parallelism: modes, YAML keys, constraints, supported models |
| [tensor_parallel.md](tensor_parallel.md) | tensor parallelism (EXPERIMENTAL): models, plans, composition, refusals, evidence |
| [pipeline_parallel.md](pipeline_parallel.md) | pipeline parallelism (EXPERIMENTAL, GPU validation pending): mesh axis, stages, refusals, evidence |
| [expert_parallel.md](expert_parallel.md) | expert parallelism for MoE models (experimental): options, refusals, validation status |
| `primus/backends/diffusion/diffusers/README.md` | every option section, defaults and limits |
| `examples/diffusion/configs/` | runnable configs per hardware (`MI355X/` recipes, `smoke/generate/` a generation example) |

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

## Tests and CI

* CPU suite: `pytest tests/unit_tests/backends/diffusion/diffusers -q`.
* CI: the core unit steps collect `tests/unit_tests/backends/diffusion/diffusers` like any other backend. The CI image
  carries the diffusers pins (`.github/workflows/docker/Dockerfile` installs them on top of `BASE_IMAGE`; see
  `dependencies.md`), so every module runs. On an image without the pins, such as the stock `rocm/primus:v26.8` image, every
  module marked `# requires-diffusers` is skipped when the pins are not met (trainer, engine, loop, models, objectives,
  samplers and most resilience and sync-free tests).

## Per-area docs

Per-area pages (`docs/04-technical-guides/diffusion-models/diffusers/<area>.md`) are linked here when they exist. Features are described as validated (run on MI355X or the CPU test suite) or not validated (unit-tested only).
