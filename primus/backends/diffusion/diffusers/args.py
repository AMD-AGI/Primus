###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Argument builder for ``model.impl: diffusers``.

Takes the module params the Primus runtime merged (model preset + overrides), validates the
structure and returns a namespace the trainer reads directly. Unlike the native builder it
does not translate into legacy ``dataset``/``trainer`` objects.

Result fields:

* ``model``: ``name`` (a registered model name, see ``registry``), ``impl``, ``config`` (free-form
  mapping read by the model's loader: pretrained path, dtype, ...).
* ``stage``: ``pretrain`` | ``sft`` (flow matching) | ``posttrain`` (needs an explicit
  ``primus_diffusion_objective.name``; the trainer checks the combination).
* ``sections``: the public sections (``training``, ``data``, ``parallelism``, ``optimizer``,
  ``lr_scheduler``, ``checkpoint``) as plain dicts. ``finalize()`` checks the structure (mappings, unsupported
  sections, TP/PP/EP keys); the key whitelist ``PUBLIC_KEYS`` (unknown key: did-you-mean) is checked by
  ``DiffusersTrainer.setup()`` after the components declared theirs (``validate_public_keys``).
* ``primus``: the runtime's own ``primus`` section, passed through unchanged.
* ``primus_diffusion``: the ``primus_diffusion_<area>`` sections, also loaded into ``options``.
"""

from __future__ import annotations

import copy
import difflib
import logging
import re
from types import SimpleNamespace
from typing import Any, Mapping

from primus.backends.diffusion.diffusers import IMPL_DIFFUSERS, get_impl, options

#: The keys each public section accepts, i.e. everything the trainer and engine read from it.
PUBLIC_KEYS = {
    "training": {"steps", "gradient_accumulation_steps", "output_dir", "save_steps", "seed"},
    # source: registered data source; path: its dataset (the chosen side for ``preference_pairs``);
    # rejected_path: the rejected side of ``preference_pairs``
    "data": {"source", "path", "rejected_path"},
    # sp_size: the context-parallel degree (the one place it is set); ring_degree: how much of it is ring
    # attention (the rest is Ulysses); dp_replicate: HSDP replicate groups (dp_shard is the remainder);
    # tp_size: the tensor-parallel degree (1 = off; the innermost mesh dimension, see distributed/tp.py);
    # tp_sequence_parallel: opt-in sequence parallelism over the TP group (default false; Wan only, needs tp_size > 1; not
    # the context-parallel degree, which is sp_size)
    # pp_size: the pipeline-parallel degree (1 = off; the outermost mesh dimension, see distributed/pp.py; the pipeline
    # micro-batches are training.gradient_accumulation_steps);
    # ep_size: the expert-parallel degree (1 = off; experimental; a subset of the data-parallel ranks, see
    # distributed/ep.py)
    "parallelism": {
        "dp_replicate",
        "sp_size",
        "ring_degree",
        "tp_size",
        "tp_sequence_parallel",
        "pp_size",
        "ep_size",
    },
    "optimizer": {"lr", "weight_decay", "betas", "eps", "max_grad_norm", "impl"},
    "lr_scheduler": {"type", "warmup_steps"},
    # resume: load the newest complete checkpoint of output_dir at start (default true);
    # final_save: write the end-of-run checkpoint, final/ weights and export (default true; false keeps only the
    # periodic save_steps checkpoints: benchmark runs that must not write hundreds of GB)
    "checkpoint": {"resume", "final_save"},
}
PUBLIC_SECTIONS = list(PUBLIC_KEYS)

#: Top-level sections that are not part of the public surface; the message says where the setting belongs.
_UNSUPPORTED_SECTIONS = {
    "runtime": "not a public section; use a declared primus_diffusion_<area> section",
    "metrics": "not a public section; use a declared primus_diffusion_<area> section",
}

_PARALLELISM_ALIASES = {
    "cp_size": "sp_size",
    "context_parallel_size": "sp_size",
    "ulysses_degree": "sp_size",
    "dp_size": "dp_replicate (the shard degree is the rest of the world)",
    "dp_shard": "nothing: the shard degree is world / (dp_replicate x sp_size x tp_size x pp_size)",
    "pipeline_parallel_size": "pp_size",
    "pipeline_model_parallel_size": "pp_size",
    "pp_degree": "pp_size",
    "num_microbatches": "nothing: the pipeline micro-batches are training.gradient_accumulation_steps",
    "expert_parallel_size": "ep_size",
    "expert_model_parallel_size": "ep_size",
    "ep_degree": "ep_size",
}
_UNSUPPORTED_PARALLELISM = re.compile(
    r"^etp(_size|_degree)?$|^tp_degree$|tensor|^virtual_pipeline",
    re.I,
)


def register_public_section(name: str, keys: "tuple[str, ...]" = ()) -> None:
    """Allow another public top-level section with the given keys. It must run before ``finalize()`` (which rejects
    unknown top-level sections), so call it when the extending package is imported, not from a component that loads in
    trainer ``setup()``; a component that only adds keys to an existing section uses :func:`declare_public_keys`.
    """
    PUBLIC_KEYS.setdefault(name, set()).update(keys)
    if name not in PUBLIC_SECTIONS:
        PUBLIC_SECTIONS.append(name)


def declare_public_keys(section: str, *keys: str) -> None:
    """Allow more keys in an existing public section (a data source reading ``data.<key>`` declares it)."""
    PUBLIC_KEYS[section].update(keys)


def validate_parallelism_structure(sections: Mapping[str, Mapping[str, Any]]) -> None:
    """The key errors that no extension can change: TP/PP/EP and layout keys of other frameworks. Runs in
    ``finalize()``; the open-ended key check (:func:`validate_public_keys`) runs in ``setup()`` once the
    components have declared their keys."""
    errors = _key_errors({"parallelism": sections.get("parallelism") or {}}, structural_only=True)
    if errors:
        raise ValueError("invalid configuration for model.impl: diffusers:\n  " + "\n  ".join(errors))


def _key_errors(sections: Mapping[str, Mapping[str, Any]], structural_only: bool = False) -> list:
    errors = []
    for name, values in sections.items():
        known = PUBLIC_KEYS.get(name)
        if known is None:
            continue
        for key in sorted(values or {}):
            if key in known:
                continue
            if name == "parallelism" and "virtual_pipeline" in key:
                errors.append(
                    f"{name}.{key}: interleaved pipeline schedules are not supported on model.impl: diffusers yet; "
                    "the number of virtual stages per rank is primus_diffusion_pp.virtual_stages (1, or 2 for torch's "
                    "interleaved 1F1B), and the block counts per stage are primus_diffusion_pp.split / "
                    "first_stage_blocks / last_stage_blocks"
                )
            elif name == "parallelism" and _UNSUPPORTED_PARALLELISM.search(key):
                errors.append(
                    f"{name}.{key}: expert-tensor parallelism (ETP), interleaved pipeline schedules and tensor-parallel "
                    f"keys other than tp_size are not supported on model.impl: diffusers; the layout is pp_size (pipeline) "
                    f"x dp_replicate x dp_shard (FSDP2) x sp_size (context parallel) x tp_size (tensor parallel); "
                    f"ep_size (expert parallel, experimental) re-uses the data-parallel ranks"
                )
            elif name == "parallelism" and key in _PARALLELISM_ALIASES:
                errors.append(f"{name}.{key}: not a setting of this path; use {_PARALLELISM_ALIASES[key]}")
            elif not structural_only:
                hint = difflib.get_close_matches(key, sorted(known), n=1)
                errors.append(
                    f"{name}.{key}: unknown"
                    + (f"; did you mean {name}.{hint[0]}?" if hint else "")
                    + f" (accepted: {sorted(known)})"
                )
    return errors


def validate_public_keys(sections: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise ``ValueError`` for a key no component reads. A typo would otherwise be ignored silently.

    The trainer is to call it in ``setup()`` *after* ``components.load_all()``: a component (a data source reading
    ``data.<key>``) declares its keys with :func:`declare_public_keys` at import, which has not happened yet when
    ``finalize()`` runs."""
    errors = _key_errors(sections)
    if errors:
        raise ValueError("invalid configuration for model.impl: diffusers:\n  " + "\n  ".join(errors))


STAGES = ("pretrain", "posttrain", "sft")

#: Top-level keys Primus itself injects (module_base.yaml, runtime); ignored here.
_INFRA_KEYS = frozenset({"trainable", "sink_level", "file_sink_level", "stderr_sink_level", "trainer_class"})
_MODEL_KEYS = frozenset({"name", "impl", "config"})


def _to_dict(obj: Any) -> Any:
    if isinstance(obj, SimpleNamespace):
        return {k: _to_dict(v) for k, v in vars(obj).items()}
    if isinstance(obj, Mapping):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_dict(v) for v in obj)
    return obj


#: The attributes of the converted args the trainer and its callbacks index as plain mappings.
_MAPPING_ATTRS = ("sections", "model", "primus_diffusion", "primus")


def normalize_backend_args(args: Any) -> Any:
    """Turn the mapping attributes of ``args`` back into plain dicts, in place, and return ``args``.

    ``train_runtime`` merges ``module_config.params`` into the converted args with ``merge_namespace``, which
    rewrites every nested mapping of the args (``sections``, ``model``, ``primus_diffusion``, ``primus``) into a
    ``SimpleNamespace``. The trainer indexes them (``args.sections["data"]``, ``.get``, ``.items``), so
    ``DiffusersTrainer.__init__`` calls this. The ``SimpleNamespace`` shell is kept (the runtime and the patch phases
    hold the same object); the ``options`` state was loaded from separate copies in ``finalize`` and is not touched.
    """
    for name in _MAPPING_ATTRS:
        if hasattr(args, name):
            setattr(args, name, _to_dict(getattr(args, name)))
    return args


# Models whose random init (``init``, default ``torchtitan``) needs one seed on every rank: the seed defaults to
# ``training.seed``. Pretrained-only models (Wan, Qwen) have no init and never get one.
_SEEDED_INIT_MODELS = frozenset({"flux"})


class DiffusersArgBuilder:
    """Build the config object consumed by the diffusers-path trainer."""

    def __init__(self) -> None:
        self._params: dict = {}

    def update(self, params: Any) -> None:
        if not isinstance(params, (SimpleNamespace, Mapping)):
            raise TypeError(
                f"DiffusersArgBuilder expects dict or SimpleNamespace, got {type(params).__name__}"
            )
        self._params = _to_dict(copy.deepcopy(params))

    def finalize(self) -> SimpleNamespace:
        params = copy.deepcopy(self._params)
        if get_impl(params) != IMPL_DIFFUSERS:
            raise ValueError("DiffusersArgBuilder requires model.impl: diffusers")

        model = params.get("model")
        if not isinstance(model, dict) or not model.get("name"):
            raise ValueError("model.name is required (a registered diffusers-path model name)")
        extra_model_keys = sorted(set(model) - _MODEL_KEYS)
        if extra_model_keys:
            raise ValueError(
                f"unknown model.* key(s) {extra_model_keys}; model-specific settings go under model.config"
            )
        model_config = model.get("config") or {}
        if not isinstance(model_config, dict):
            raise ValueError(f"model.config must be a mapping, got {model_config!r}")

        training = params.get("training")
        training_seed = training.get("seed") if isinstance(training, dict) else None
        if (
            model["name"] in _SEEDED_INIT_MODELS
            and not model_config.get("load_from_pretrained_path")
            and model_config.get("init", "torchtitan") == "torchtitan"
            and model_config.get("seed") is None
            and training_seed is not None
        ):
            # An explicit model.config.seed wins. Without training.seed the model's own error stays the guard.
            model_config = {**model_config, "seed": training_seed}
            try:
                from primus.core.utils.module_utils import log_rank_0

                log_rank_0(
                    f"[Primus:Diffusion] model.config.seed not set: using training.seed={training_seed}"
                )
            except Exception:  # logging must never fail config building
                logging.getLogger(__name__).debug("seed notice not logged", exc_info=True)

        stage = params.get("stage") or "pretrain"
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")

        removed = [f"{k} ({why})" for k, why in _UNSUPPORTED_SECTIONS.items() if k in params]
        if removed:
            raise ValueError(
                f"unsupported top-level section(s) for model.impl: diffusers: {'; '.join(removed)}"
            )

        sections = {}
        for name in PUBLIC_SECTIONS:
            value = params.get(name)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{name} must be a mapping, got {value!r}")
            sections[name] = value or {}

        legacy = [k for k in ("dataset", "trainer") if k in params]
        if legacy:
            raise ValueError(
                f"{legacy} are native-backend sections and not accepted with model.impl: diffusers; "
                f"use {list(PUBLIC_SECTIONS)}"
            )

        unknown = sorted(
            k
            for k in params
            if k not in PUBLIC_SECTIONS
            and k not in _INFRA_KEYS
            and k not in ("model", "stage", "primus")
            and not k.startswith(options.SECTION_PREFIX)
        )
        if unknown:
            raise ValueError(
                f"unknown top-level config key(s) for model.impl: diffusers: {unknown}. "
                f"Expected {list(PUBLIC_SECTIONS)} or {options.SECTION_PREFIX}<area> sections."
            )

        validate_parallelism_structure(sections)

        primus_sections = options.extract_sections(params)
        options.load(primus_sections)

        return SimpleNamespace(
            model={"name": model["name"], "impl": IMPL_DIFFUSERS, "config": model_config},
            stage=stage,
            sections=sections,
            primus_diffusion=primus_sections,
            primus=params.get("primus") or {},
        )
