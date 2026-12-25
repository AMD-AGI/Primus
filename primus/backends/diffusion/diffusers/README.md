# Diffusers path (`model.impl: diffusers`)

A diffusers-based training path next to the native diffusion backend. The native path
(including the MLPerf Flux recipe and its Python environment) is untouched and stays the default.

* Inside this package `import diffusers` is still the external library; only the full path
  `primus.backends.diffusion.diffusers` names this package. Run Python from the repository root.
* Pinned environment: `requirements.txt` (installed by the diffusion prepare hook only for this impl).
* Everything is imported through registries and protocols, so a package never edits another one.

## Options

Options live in declared `primus_diffusion_<area>` YAML sections, never in environment variables. A package declares its
keys with `options.declare(section, *keys)`; an undeclared key is an error (`options.validate`). The public sections
(`training`, `data`, `parallelism`, `optimizer`, `lr_scheduler`, `checkpoint`) and their keys are listed in
`args.py` (`PUBLIC_KEYS`); `args.validate_public_keys` reports an unknown public key with a did-you-mean hint (the trainer
is to call it; the argument builder does not).

## Layout

| Package | What |
|---|---|
| `interface.py`, `registry.py`, `protocols.py` | the model contract, the registry, protocols for objective / sampler / engine / exporter / extension points |
| `options.py`, `args.py` | declared `primus_diffusion_<area>` options and the argument builder |
| `components.py` | discovery of the components that register themselves through a `register` module |
| `attention/` | attention processor base (SDPA default) |
| `compile/` | per-block `torch.compile` as a model-build hook that runs after FSDP, and its options (default off) |
| `data/` | data sources `latents`, `online`, `synthetic_latents` and `preference_pairs`: shape bucketing, data-parallel slices, exact resume |
| `distributed/` | device-mesh state, the DDP / ZeRO-1 wrapper, FSDP2 / HSDP wrapping and activation checkpointing (full, or keeping chosen outputs) |
| `engine/` | the training engine: optimizer and LR schedule, checkpoint save and resume, `save_pretrained` |
| `export/` | weight export with diffusers names and the end-of-training safetensors writer |
| `metrics/` | FLOPs and MFU |
| `objectives/` | the flow-matching objective and the timestep sampler |
| `perf/` | `primus_diffusion_perf.policy` (`conservative` by default, or `performance`): resolves the performance defaults |
| `resilience/` | checkpoint retention and its options |
| `sync_free/` | device-resident step metrics for the sync-free loop |
| `trainer/` | the trainer, the training loop and the data-source registry |
| `models/<name>/` | model classes: Wan 2.1, Wan 2.2 A14B and Qwen-Image |

The quantization and samplers packages are added by the changes that implement them.

## Add a model

A model is a subclass of a stock diffusers class plus the `PrimusDiffusionModel` hooks. You only add
files under `models/<name>/`, a preset, an example config and tests.

1. `primus/backends/diffusion/diffusers/models/<name>/model.py`:

   ```python
   from diffusers import FooTransformer2DModel
   from primus.backends.diffusion.diffusers.interface import Capabilities, PrimusDiffusionModel
   from primus.backends.diffusion.diffusers.registry import register_model

   @register_model(FooTransformer2DModel, name="foo")
   class PrimusFooTransformer(PrimusDiffusionModel, FooTransformer2DModel):
       INTERFACE_VERSION = 1
       capabilities = Capabilities(cp=True, fp8=True, lora=True)   # declare only what you tested

       def predict(self, latents, timestep, conditioning, guidance=None):
           # timestep is a float [batch] in [0, 1] for every model; convert inside if the network wants 0..1000
           return self(hidden_states=latents, timestep=timestep * 1000, ..., return_dict=False)[0]  # never a loss

       def fsdp_wrap_units(self):             # required: usually the transformer blocks
           return list(self.transformer_blocks)
       def conditioning_adapter(self): ...   # raw batch -> (clean latents, conditioning); needed for training
   ```

2. Import it from `models/<name>/__init__.py` (`from . import model  # noqa: F401`). `models.load_all()` discovers every
   subpackage, so no shared file is edited.
3. Attention needs nothing from the model: the stock diffusers attention modules go through diffusers' dispatch, and
   `primus_diffusion_attention.backend` makes the build hook rebind it to Primus-Turbo and call
   `set_attention_backend`. A model with its own attention module calls `attention.base.get_processor(name)` by name
   (`sdpa`, `flash` or `fp8`) rather than a kernel; the option does not change that call.
4. Tests go under `tests/unit_tests/backends/diffusion/diffusers/models/<name>/`; start from `test_fixtures.py`
   and the tiny self-contained models in `fixtures/tiny_models.py`.
5. Verify what you declared: `registry.validate_requests(model, {"cp": 2, "fp8": True, ...})`.
6. Loading: the default `PrimusDiffusionModel.load` reads `model.config.load_from_pretrained_path` (and `subfolder`) with
   `from_pretrained` and refuses a checkpoint whose keys differ from the model's, naming the keys: stock diffusers only
   warns, so a missing key leaves a parameter on the meta device and an extra key is dropped. A model that has to load
   such a checkpoint on purpose (dropped keys, a weight conversion) overrides `load`.

## Tests

Install the pinned dependencies once (`diffusers`, `transformers`, `peft`; `torchao>=0.16` must already be in the
environment, as in the CI image). The install takes no dependencies, so the image's torch and torchao stay as they are
(`pip install -r requirements.txt` would replace torchao):

```bash
pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft
pytest tests/unit_tests/backends/diffusion/diffusers -q
```

CPU only. Without diffusers installed, the modules marked `# requires-diffusers` are not collected (pytest warns). The same applies when an installed distribution does not satisfy `requirements.txt`: only the marked modules are skipped, with one warning
(`conftest.py`). Add `--require-diffusers` to make that a collection error instead, for a run that must execute them
(for example `pytest tests/unit_tests/backends/diffusion/diffusers --require-diffusers`; the option is registered in
`tests/unit_tests/conftest.py`, so it works for any run under `tests/unit_tests`).
