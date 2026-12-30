# transformers_flax_compat

Flax model code vendored from **transformers 4.57.3** (Apache-2.0, upstream
headers kept) so MaxDiffusion runs on transformers 5.x, which deleted every
Flax class. See `__init__.py` for how the modules are exposed.

| File | Upstream path (4.57.3) |
| --- | --- |
| `modeling_flax_utils.py` | `transformers/modeling_flax_utils.py` |
| `modeling_flax_outputs.py` | `transformers/modeling_flax_outputs.py` |
| `modeling_flax_pytorch_utils.py` | `transformers/modeling_flax_pytorch_utils.py` |
| `models/clip/modeling_flax_clip.py` | `transformers/models/clip/modeling_flax_clip.py` |
| `models/t5/modeling_flax_t5.py` | `transformers/models/t5/modeling_flax_t5.py` |

The vendored files are excluded from the formatters (`.pre-commit-config.yaml`)
so they stay diffable against upstream. Local changes, and nothing else:

* Imports: relative `from .utils` / `from .configuration_*` imports point at
  `transformers.*` (configs and tokenizers come from the installed
  transformers 5). `ModelOutput` comes from `_outputs.py`, a subclass of the
  v5 class that treats JAX values as tensors again. Helpers v5 removed
  (`FLAX_WEIGHTS_NAME`, `FLAX_WEIGHTS_INDEX_NAME`, `download_url`,
  `is_remote_url`, `is_safetensors_available`) and the 4.x-kwarg-tolerant `cached_file` /
  `get_checkpoint_shard_files` come from `_hub.py`.
* `FlaxGenerationMixin` comes from `_generation.py`, a stub: the real one
  needs the Flax auto-model mappings v5 removed. `can_generate()` is always
  False and `generate()` raises `NotImplementedError`.
* Not supported any more, with a clear error: `save_pretrained(push_to_hub=True)`
  (needs `PushToHubMixin._create_repo`, gone in v5) and loading from a bare URL.
* `modeling_flax_utils.py`: dropped the "JAX classes are deprecated" warning
  in `FlaxPreTrainedModel.__init__`, and no longer passes `resume_download` /
  `_commit_hash` to `config_class.from_pretrained` (v5 would hand them back as
  unused kwargs to the model constructor).
* `modeling_flax_utils.py`: `from_pretrained` pins config, index and weights to
  one commit with v5's `resolve_revision`; 4.x did it with `_commit_hash`. A
  config from another repo keeps the requested revision.
* `models/t5/modeling_flax_t5.py`: `jnp.clip(..., a_max=...)` ->
  `jnp.clip(..., max=...)` (JAX 0.10 removed `a_min`/`a_max`). This replaces
  the `sed` the jax_maxdiffusion image used to apply to site-packages.
* Upstream bug fixes (marked `# Primus:` in the code):
  * `modeling_flax_pytorch_utils.py`: converting PyTorch weights (`from_pt=True`
    or `format="pt"` safetensors) read `model.params`, which raises for a model
    built with `_do_init=False`; it now uses `params_shape_tree` in that mode.
  * `ignore_mismatched_sizes=True`: the PyTorch conversion raised on the first
    mismatch anyway, and with `_do_init=False` the mismatched weights were
    replaced by shape descriptors. They are now left out and recorded in
    `_missing_keys`, so `init_weights(rng, input_shape, params)` fills them in.
    `_missing_keys` is set on the model, not on its class.
  * `save_pretrained(safe_serialization=True)` left an older
    `flax_model.msgpack` (or its index) in the folder, and `from_pretrained`
    loads that first; it is now removed. The cleanup only takes checkpoint
    files; upstream's prefix match also deleted `model_index.json` and
    `modeling_*.py`.
  * `models/clip/modeling_flax_clip.py`: `FlaxCLIPEncoder` with
    `return_dict=False` dropped the requested hidden states / attentions.
* Dead code removed (code-quality findings, no behaviour change): an unused
  module-level `logger` (and its `logging` import) in the CLIP and T5 files, a
  stray `pass`, and `archive_file` / `is_sharded` assignments made right
  before a `raise` in `modeling_flax_utils.py`.

`_hf_hub.py` is not vendored: it lets MaxDiffusion's own `hf_hub_download` /
`snapshot_download` calls run on the huggingface_hub transformers 5 requires.

Security: the advisories that motivated leaving 4.x do not reach these files.
CVE-2026-4372 needs the optional `kernels` package and CVE-2026-5241 is
LightGlue loaded with `trust_remote_code`; neither is vendored here, and
PyTorch weights are read with `torch.load(weights_only=True)`. Scanners match
on package versions and will not see this copy, so check new transformers
advisories against the files above.

Upstream transformers 4.x will not receive fixes for these files, so there is
nothing to re-sync. Drop this package once MaxDiffusion no longer imports the
Flax transformers classes.
