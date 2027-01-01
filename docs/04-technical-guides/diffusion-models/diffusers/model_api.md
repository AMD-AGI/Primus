# Model API: out-of-tree models and capability declarations (diffusers backend)

A model on the diffusers path is a subclass of a stock diffusers class plus the `PrimusDiffusionModel` hooks
(`INTERFACE_VERSION = 1`, see `interface.py`). In-tree models live under `models/<name>/` and are discovered by
`models.load_all()`. A model in another package is discovered through an entry point.

## Entry-point plugins

Group: `primus.diffusion.models` (the same pattern as AutoModel's `nemo_automodel.architectures`). In the plugin's
`pyproject.toml`:

```toml
[project.entry-points."primus.diffusion.models"]
my_model = "my_package.primus_model"          # a module: importing it runs @register_model
# my_model = "my_package:register"            # or a no-argument function that calls register_model
```

`models.load_all()` (called by the trainer and by `generate`) loads the in-tree models first, then every entry point,
sorted by entry-point name. Config selects the model by the registered name (`model.name`), exactly like an in-tree one.
No option and no environment variable is involved: installing the package is the opt-in.

**Security.** Plugin code runs on import: in the launcher's prepare hook (`runner/helpers/hooks/train/pretrain/diffusion/prepare.py`,
which calls `models.load_all()` before any rank starts), and again at setup in every training process (every rank), for
both the trainer and `generate`. There is no allowlist and no off switch, by design: installing the package is the
opt-in (as with AutoModel's `nemo_automodel.architectures` group), and every installed distribution that advertises the
group is imported. Install only plugins you trust.

A runnable example is `tests/unit_tests/backends/diffusion/diffusers/fixtures/example_plugin/`.

### What is checked when a plugin loads

| Check | Refused when |
|---|---|
| interface version | the class does not set `INTERFACE_VERSION` in its own class body (an inherited value is the installed one, so it would prove nothing), or it differs from `interface.INTERFACE_VERSION` |
| base classes | the class does not subclass `PrimusDiffusionModel` and the diffusers class it registers for |
| name clash | the model name or the class is already registered (in-tree models load first) |
| reserved in-tree name | the name is in the static list of in-tree model names (`models.IN_TREE_NAMES`, which includes names such as `wan2_2_a14b` that a package registers besides its own), an in-tree model package name, the name of an in-tree package that failed to import (non-strict mode), or a name an in-tree class registers. A plugin cannot take over an in-tree name, even when the in-tree model is unavailable |
| explicit capabilities | the class does not set `capabilities` in its own class body (inheriting from the base or from an in-tree model does not count). Write `Capabilities()` to declare none |
| capabilities type | `capabilities` is not a `Capabilities` (checked for every model, in-tree too) |
| entry-point target | it names a class, or the import / call registers no model |

A plugin that fails any check leaves no model registration behind (only models are rolled back: components,
attention processors and options it registered before failing stay registered). Models are credited to the entry point whose load
registered them, so a plugin module that imports another plugin's module takes over that plugin's models, and a plugin module
imported by user code before setup registers without these checks and is then reported as failed. By default it is skipped with a warning and recorded in
`registry.FAILED_PLUGINS`; asking for its model name then fails with `plugins that failed to load: {...}` naming the
error. `load_all(strict=True)` (tests, CI) raises instead. A loaded plugin is not loaded twice, and a failed one is not loaded again: a repeated `load_all()` keeps the original
error. `FAILED_PLUGINS` is keyed by `<entry point name>=<value>`.

## Capability declarations

`Capabilities` (frozen dataclass in `interface.py`) lists what a model supports: `cp`, `tp`, `ep`, `pp`, `fp8`,
`mx`, `lora`, `varlen`, `reference_objective_profiles`. Declare only what you tested. `mx` covers every MX format
(`mxfp8`, `mxfp6`, `mxfp4`); a model that was checked for some of them sets `mx_formats` to those names, for example
`mx_formats=("mxfp8",)`, and a recipe that runs a GEMM in another format is refused. `mx_formats` needs `mx=True`.
Config requests are checked at `DiffusersTrainer.setup()` by `registry.validate_requests`, and a refusal lists what
the model does declare:

```
PrimusFooTransformer does not declare support for: fp8, tp (declares: cp, lora)
```

The listing is generated from the dataclass fields, so a field added later appears in it without a change here.
`registry.declared_capabilities(caps)` returns the same list; a model that sets `mx_formats` shows it on `mx`, for
example `mx (mxfp8 only)`. The request keys `validate_requests` understands are `interface.DEGREE_REQUESTS` (parallel degrees) and
`interface.FLAG_REQUESTS` (booleans, including one per MX format: `mxfp8`, `mxfp6`, `mxfp4`). A refused format is
followed by the formats the model declares:

```
PrimusFooTransformer does not declare support for: mxfp4 (mx_formats: mxfp8) (declares: cp, mx (mxfp8 only))
```
