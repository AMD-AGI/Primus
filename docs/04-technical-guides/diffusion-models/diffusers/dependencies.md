# Diffusers path: dependencies and ownership

The diffusers path (`model.impl: diffusers`) needs newer `diffusers`, `torchao` (and on v26.8 and v26.9 `peft`) than the
`rocm/primus` image ships. They are pinned in one file. The prepare hook installs diffusers, transformers and peft from it for
this path only, but into the running Python environment, so they replace the image's copies for every later run in the same
container, whatever its backend. The hook never installs torchao: the image must ship it built for ROCm, and the hook stops
with a message when the installed one is older than the pin.

**No `rocm/primus` image from v26.8 to v26.11 passes that check.** All four ship torchao 0.15.0 (a dev build), so a diffusers
run on any of them stops at the hook, before anything is installed. The image that passes is one built from
`.github/workflows/docker/Dockerfile` (the CI image): it builds torchao from source for ROCm and installs the pinned diffusers,
torchao and peft on top of `BASE_IMAGE`.

## Pins

Source of truth: `primus/backends/diffusion/diffusers/requirements.txt`. The table is checked against it by
`tests/unit_tests/backends/diffusion/diffusers/test_dependencies_doc.py`.

| Package | Pin | Why |
|---|---|---|
| diffusers | 0.43.0 | the model classes Primus subclasses (Wan, Flux, Qwen-Image); 0.43.0 also ships the context-parallel plans (`_cp_plan`) for Flux, Qwen-Image, Wan and FLUX.2 |
| transformers | >=5.10,<6 | text encoders for the generation path and the pipeline classes; the lower bound is what the `rocm/primus` v26.8 to v26.11 images ship (5.10.0). The suites mostly ran with 5.18.0; the CPU unit directory (1241 tests) also passed with diffusers 0.43.0 + transformers 5.10.0 + tokenizers 0.22.2 + huggingface_hub 1.33.0 on v26.8 (one run; that transformers release is marked yanked on PyPI, and the GPU paths were not run with it). The `<6` bound is a precaution, not a tested limit |
| torchao | >=0.16.0 | diffusers 0.43.0 needs `torchao.quantization.FqnToConfig` to load a model whenever torchao is installed; on the image's 0.15 dev build, loading a model fails. The hook does not install it: the PyPI wheel's compiled extensions need CUDA libraries (`libcudart.so.13`, `libtorch_cuda.so`) that a ROCm torch does not have |
| peft | >=0.22.0 | LoRA on the diffusers modules; the v26.10 and v26.11 images ship 0.22.0 |

## What the images contain

| Package | rocm/primus:v26.8 | rocm/primus:v26.9 | rocm/primus:v26.10 | rocm/primus:v26.11 | Pin |
|---|---|---|---|---|---|
| torch | 2.14.0+rocm10.1.0 | 2.16.0a0+rocm10.2.0a20261020 | 2.16.0a0+rocm10.3.0a20261111 | 2.15.0+rocm10.3.0rc0 | not touched |
| HIP / ROCm | 7.16.26385 / 10.1.0 | 7.17.26416 / 10.2.0a20261020 | 7.18.26451 / 10.3.0a20261111 | 7.18.26481 / 10.3.0rc0 | not touched |
| triton | 3.8.0 | 3.9.0 | 3.9.0 | 3.9.0 | not touched |
| primus-turbo | 0.5.1.dev7 | 0.6.1.dev4 | 0.6.1.dev27 | 0.8.1.dev5 | not touched |
| amd-aiter / flydsl | 0.1.22.post1 / 0.2.4 | 0.1.27 / 0.3.4.1 | 0.1.29 / 0.3.4.1 | 0.1.31.post1 / 0.5.5 | not touched |
| diffusers | 0.38.0 | 0.38.0 | 0.38.0 | 0.38.0 | replaced by 0.43.0 |
| transformers | 5.10.0 | 5.10.0 | 5.10.0 | 5.10.0 | already satisfies >=5.10,<6 |
| tokenizers | 0.22.2 | 0.22.2 | 0.22.2 | 0.22.2 | follows transformers |
| torchao | 0.15.0 (dev build) | 0.15.0 (dev build) | 0.15.0 (dev build) | 0.15.0 (dev build) | not installed by the hook; the image must already ship >=0.16.0, so a diffusers run on any of these images stops at the hook (see below) |
| peft | 0.21.2 | 0.21.2 | 0.22.0 | 0.22.0 | v26.10 and v26.11 already satisfy >=0.22.0 |
| safetensors | 0.8.0 | 0.8.0 | 0.8.0 | 0.8.0 | not touched |

The v26.8, v26.9 and v26.11 columns come from `pip list` and `torch.version.hip` in the image; nothing else was inspected on v26.9 and v26.11. The v26.10 column comes from `pip list` and a read-only inspection of the image (no GPU run). The CPU unit suite passes on the v26.8 and v26.10 images in a container without a GPU, with the isolated pin install; a test whose feature needs a newer torch than the image skips and names the torch member it needs. The GPU paths were not run on the stock v26.10 image (its torchao 0.15 stops the hook): no model, precision (FP8/MX), parallelism (TP/CP/EP), kept op or convergence result was run there. They ran on MI355X GPUs in an image built on v26.10 with the pins above (models, kept ops; see `model_breadth.md` and `kept-turbo-ops.md`). On every one of these images the hook stops before installing anything (torchao 0.15 is below the pin); on an image with torchao >= 0.16 it changes diffusers
(and peft below 0.22) and leaves torch, triton, torchao and Primus-Turbo alone; v26.10 additionally has no `primus-mllog` (`mlperf_common` and `mlperf_logging` are
present) and its Turbo still lacks the `linear_nt` / gated-residual ops, as v26.8 does.

## How the pins are installed

* Training runs: the diffusion prepare hook (`runner/helpers/hooks/train/pretrain/diffusion/prepare.py`) checks the
  config structure, then for `model.impl: diffusers` runs only (unless `PRIMUS_SKIP_PIP=1`, which skips both steps, but not
  the check in a fresh process below) stops when the installed torchao is older than its pin, and installs diffusers,
  transformers and peft with
  `pip install --no-deps -c requirements.txt`, so torch, triton, torchao and the other packages stay as the image has them.
  Then, in a fresh process, it checks that the installed packages satisfy `requirements.txt`, that diffusers and transformers
  import together, and that every `primus_diffusion_*` section and key in the config is one the backend declares.
  Native runs, including the MLPerf Flux recipe, never reach it; the packages it installs stay in the container afterwards. The diffusion hook `00_install_requirements.sh` (the
  native requirements) runs before it, as for native runs, so a structurally bad config installs nothing in this hook only.
* CI: the CI image carries the pins. `.github/workflows/docker/Dockerfile` installs diffusers, torchao and peft at the versions
  of `requirements.txt` on top of `BASE_IMAGE` (a temporary block, to be deleted once the base image ships them). So
  `tests/unit_tests/backends/diffusion/diffusers` is collected by the core unit steps like every other backend, with no
  diffusers-specific unit step in `ci.yaml`, and runs in full. The gfx950 job also runs the integration directory in a step of
  its own, which needs the pins (`--require-gpu`) and runs on a pull request only when the change touches the diffusers path or
  code it shares (see `.github/workflows/ci.yaml`, `RUN_DIFFUSERS`); the same step runs the CPU tests of the parity tools
  (`tools/diffusion_parity/tests -m "not gpu"`). The step passes `-rs`, so the CI log lists every skip. Skips that are not hardware skips stay skips under
  `--require-gpu`: the tests that need a checkpoint or a dataset `ci.yaml` does not mount (the CLI test on the stock Wan
  directory, `test_generate_cli_on_the_stock_wan_directory`, which needs the stock Wan2.1-T2V-1.3B-Diffusers checkpoint, and the
  three `test_loader_against_a_target_step_time_on_the_real_dataset` cases, which need `/data/openvid_1m/...`). The unit conftest skips each
  module marked `# requires-diffusers` when an installed package does not satisfy `requirements.txt`; that is what happens on an
  image without the pins, such as the stock `rocm/primus:v26.8` image (the trainer, engine, loop, model, objective, sampler,
  export, MLPerf, most resilience and sync-free tests are skipped there).
* Locally: `pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft` into a
  scratch environment (torchao comes with the environment) or
  `pip install --no-deps --target <dir> -c primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft`
  with `PYTHONPATH=<dir> pytest ...`, to keep the image's torch and triton. Name the three packages, never `-r requirements.txt`:
  with `--target`, pip ignores what is installed and would also fetch torchao from PyPI, a wheel built for CUDA that
  `PYTHONPATH` would put ahead of the image's ROCm build.

## Other requirements

* **Primus-Turbo**: needed for `primus_diffusion_attention.backend: flash` (the default; the Flux and Wan 2.1 presets also
  set it) and for the FP8 / MX linears. The model build fails, with a message (after the weights are loaded, not at setup), when `flash` / `fp8` is set explicitly and does not
  import (or finds no GPU); with the key unset it logs a warning and runs torch SDPA. It is imported by three modules, `quantization/turbo.py`, `attention/diffusers_backend.py` and `attention/varlen.py` (`flash_attn_varlen_func`); `distributed/selective_ac.py` refers to a Turbo op by name only. Kernels live in Primus-Turbo, never in Primus.
* **flash_attn**: diffusers' `set_attention_backend("flash")`, which the Turbo flash backend goes through, checks that
  `flash-attn>=2.6.3` (diffusers 0.43.0) is installed. With the key unset a missing `flash_attn` runs torch SDPA
  with a warning; with `backend: flash` / `fp8` set explicitly, model build fails.
* **GPU**: the recipes target MI355X (gfx950); CI has a gfx942 job, which runs the unit suite, and a gfx950 job, which runs the unit suite and the integration step. The CPU unit suite needs no GPU.
* **No environment variables** configure the backend: options come from the YAML sections.

## Changing a pin (checklist)

1. Edit `requirements.txt` (and the table above; the doc test fails otherwise).
2. Run the CPU suite in the image with the new isolated install, and `test_import_compat.py` in particular.
3. Try the new pin against diffusers `main` in a scratch environment for upstream changes that the next bump will meet
   (there is no nightly canary job).
4. Record the reason for the pin in this table, not only in the commit message.
5. Re-run the golden cases in the CI image with `--update-golden` and commit the JSON files with the pin bump: a torch, ROCm,
   Primus-Turbo, diffusers or base-image change can move the exact values the gfx950 step compares.

## Ownership

There is no CODEOWNERS line for `/primus/backends/diffusion/diffusers/`, so only the default `*` owners apply. No
CODEOWNERS change is part of this stack; lines for the paths it adds (the backend package, its tests, docs and smoke
configs) are for the repository owners to propose.
