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
  `transformers.*` (configs, tokenizers and `ModelOutput` come from the
  installed transformers 5). Helpers v5 removed (`FLAX_WEIGHTS_NAME`,
  `FLAX_WEIGHTS_INDEX_NAME`, `download_url`, `is_remote_url`,
  `is_safetensors_available`) and the 4.x-kwarg-tolerant `cached_file` /
  `get_checkpoint_shard_files` come from `_hub.py`.
* `FlaxGenerationMixin` comes from `_generation.py`, a stub: the real one
  needs the Flax auto-model mappings v5 removed. Encoders never generate;
  `generate()` raises `NotImplementedError`.
* `modeling_flax_utils.py`: dropped the "JAX classes are deprecated" warning
  in `FlaxPreTrainedModel.__init__`, and no longer passes `resume_download` /
  `_commit_hash` to `config_class.from_pretrained` (v5 would hand them back as
  unused kwargs to the model constructor).
* `models/t5/modeling_flax_t5.py`: `jnp.clip(..., a_max=...)` ->
  `jnp.clip(..., max=...)` (JAX 0.10 removed `a_min`/`a_max`). This replaces
  the `sed` the jax_maxdiffusion image used to apply to site-packages.
* Upstream bug fixes (marked `# Primus:` in the code):
  * `modeling_flax_pytorch_utils.py`: converting PyTorch weights (`from_pt=True`
    or `format="pt"` safetensors) read `model.params`, which raises for a model
    built with `_do_init=False`; it now uses `params_shape_tree` in that mode.
  * `models/clip/modeling_flax_clip.py`: `FlaxCLIPEncoder` with
    `return_dict=False` dropped the requested hidden states / attentions.
* Dead code removed (code-quality findings, no behaviour change): an unused
  module-level `logger` (and its `logging` import) in the CLIP and T5 files, a
  stray `pass`, and `archive_file` / `is_sharded` assignments made right
  before a `raise` in `modeling_flax_utils.py`.

Upstream transformers 4.x will not receive fixes for these files, so there is
nothing to re-sync. Drop this package once MaxDiffusion no longer imports the
Flax transformers classes.
