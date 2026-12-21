###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``model_type: mistral_large4``) argument patches: the model_type check, the
per-layer lists from the checkpoint or the preset, the post-training checkpoint check, the
``moe_layer_freq`` derivation, the DeepEP / Turbo attention (CP > 1) / Turbo grouped-GEMM fallbacks,
TE attention and RMSNorm in deterministic mode, the FP8 dense linears on Primus-Turbo's GEMM, and the
TE GEMM workspace.

The MoE layout is "the first ``first_k_dense_replace`` layers dense, the rest MoE". Megatron
takes it as a per-layer ``moe_layer_freq`` list whose length must equal ``num_layers``, so a
fixed list in the preset breaks every depth-reduced run (``--num_layers 4``). This patch
derives the list from ``first_k_dense_replace`` and the run's ``num_layers``; the model's
layer specs and the converter call the same function (``moe_layer_freq_list``).

Every patch here is gated on ``model_type``: all but ``model_type_check`` run only for
mistral_large4 (``_is_mistral_large4`` at build_args, ``is_mistral_large4_args`` later);
``model_type_check`` runs for any other model_type whose config comes from this model's preset
(its three per-layer lists and the base preset's ``fused_lerope`` key), and refuses it.
"""

import ast
import os
from types import SimpleNamespace

from primus.backends.megatron.checkpoint.native_convert_common import (
    TRACKER_FILENAME,
    read_hf_config,
)
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    DEFAULT_FIRST_K_DENSE_REPLACE,
    LAYER_LISTS,
    MODEL_TYPE,
    experts_on_turbo_grouped_gemm,
    first_k_dense_count,
    hf_layer_lists,
    holds_megatron_checkpoint,
    is_mistral_large4_args,
    is_unset,
    moe_layer_freq_list,
    precision_format_set,
    text_config,
    turbo_enabled,
)
from primus.backends.megatron.patches.te_patches.hipblaslt_workspace_patches import (
    ENV_VAR,
    enlarge_te_gemm_workspace,
    requested_workspace_mib,
    te_gemm_module,
)
from primus.core.config.preset_loader import PresetLoader
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.flag_utils import config_flag
from primus.core.utils.module_utils import log_kv_rank_0, warning_rank_0


def _param(ctx: PatchContext, name):
    """``name`` from the Megatron args or, at build_args, the module params."""
    args = ctx.extra.get("backend_args", None)
    params = getattr(ctx.extra.get("module_config", None), "params", None)
    v = getattr(args, name, None)
    # the one unset rule (is_unset: None or blank text): a blank arg does not shadow the param
    return getattr(params, name, None) if is_unset(v) else v


def _flag(args, key: str) -> bool:
    """A boolean arg parsed strictly (``config_flag``): a yaml value substituted from the environment
    can stay a string ('off', 'no', '0' are off; a typo raises), unlike plain truthiness."""
    return config_flag(args, key, False)


def _is_mistral_large4(ctx: PatchContext) -> bool:
    """``model_type`` is a Primus key: at build_args it is in the module params, not yet in the
    Megatron args (``_param`` reads both); the later phases use ``is_mistral_large4_args`` on
    ``get_args(ctx)``, the same params."""
    return is_mistral_large4_args(SimpleNamespace(model_type=_param(ctx, "model_type")))


# build_args order: the checkpoint's lists and first_k_dense_replace are read first, then
# moe_layer_freq is derived from the resulting first_k_dense_replace
# (test_layer_lists_order_and_hf_defaults)
PRIORITY_MODEL_TYPE_CHECK = 30  # before anything reads this model's settings
PRIORITY_NEEDS_CHECKPOINT = (
    35  # before the layer-list / moe_layer_freq patches: nothing is read or set for a refused run
)
PRIORITY_LAYER_LISTS = 40
PRIORITY_MOE_LAYER_FREQ = 45
# the per-layer settings a preset gives: the layer lists and the dense-layer count
PRESET_LAYER_KEYS = LAYER_LISTS + ("first_k_dense_replace",)

# patch ids, and the log-line tag of each patch
_LAYER_LISTS_PATCH_ID = "megatron.mistral_large4.layer_lists_from_checkpoint"
_LAYER_LISTS_TAG = f"[Patch:{_LAYER_LISTS_PATCH_ID}]"
_MOE_FREQ_PATCH_ID = "megatron.mistral_large4.moe_layer_freq"
_MOE_FREQ_TAG = f"[Patch:{_MOE_FREQ_PATCH_ID}]"
_DEEPEP_PATCH_ID = "megatron.mistral_large4.deepep_single_rank"
_DEEPEP_TAG = f"[Patch:{_DEEPEP_PATCH_ID}]"


def _given_layer_lists(ctx: PatchContext) -> set:
    """The names in ``LAYER_LISTS`` the config gives a value: not None or blank text, the
    layout helpers' one unset rule (``is_unset``); an empty list is a value (with 0 entries, which
    the layout helpers then refuse)."""
    return {k for k in LAYER_LISTS if not is_unset(_param(ctx, k))}


# a key only this model's base preset (mistral_large4_base.yaml) sets: the marker that the config
# comes from that preset, whatever model_type an override gives
_PRESET_MARKER = "fused_lerope"


def _has_mistral_large4_layout(ctx: PatchContext) -> bool:
    """The config comes from this model's preset: it carries all of this model's per-layer lists
    (``LAYER_LISTS``: no_rope_layers, indexer_types, kv_source_layers) and the key only
    mistral_large4_base.yaml sets (``_PRESET_MARKER``). The list names alone are generic (other
    families, e.g. DSA indexers or NoPE layouts, can use the same names), so they are not enough."""
    return len(_given_layer_lists(ctx)) == len(LAYER_LISTS) and not is_unset(_param(ctx, _PRESET_MARKER))


@register_patch(
    "megatron.mistral_large4.model_type_check",
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_MODEL_TYPE_CHECK,
    description="Mistral Large 4: refuse its per-layer layout under another model_type (it would build GPT)",
    condition=lambda ctx: not _is_mistral_large4(ctx) and _has_mistral_large4_layout(ctx),
)
def patch_mistral_large4_model_type_check(ctx: PatchContext):
    """A run whose config has this model's per-layer lists (from mistral_Large_4_1T_A52B.yaml) but
    whose ``model_type`` is not ``mistral_large4`` (a typo, the Hugging Face name
    ``mistral_large4_text``, an override) would get the plain GPT provider: no MLA, indexer or
    KV sharing, and a failure only at checkpoint load. Refused here, from what the config holds,
    whatever the wrong value is."""
    given = _given_layer_lists(ctx)
    raise ValueError(
        f"model_type {_param(ctx, 'model_type')!r} with Mistral Large 4's per-layer lists ({', '.join(sorted(given))}): "
        f"this model is built with model_type '{MODEL_TYPE}' (the preset mistral_Large_4_1T_A52B.yaml sets it); "
        "another model_type would build a plain GPT model"
    )


def _has_local_config(path) -> bool:
    """Whether ``path`` is a local checkpoint directory with a ``config.json`` (``~`` expanded)."""
    return bool(path) and os.path.isfile(os.path.join(os.path.expanduser(str(path)), "config.json"))


def _hf_path(ctx: PatchContext):
    """``hf_path`` from the Megatron args or, at build_args, the module params (a Primus key)."""
    return _param(ctx, "hf_path")


@register_patch(
    _LAYER_LISTS_PATCH_ID,
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_LAYER_LISTS,  # before moe_layer_freq: first_k_dense_replace may come from the checkpoint
    description="Mistral Large 4: per-layer lists (NoPE / indexer sharing / KV sharing) from the checkpoint's "
    "config.json when post-training from it (stage sft or posttrain, local hf_path)",
    condition=lambda ctx: _is_mistral_large4(ctx) and _is_posttrain(ctx) and _has_local_config(_hf_path(ctx)),
)
def patch_mistral_large4_layer_lists_from_checkpoint(ctx: PatchContext):
    """A checkpoint's layers decide the per-layer layout, not the preset's: a depth-reduced cut of
    the release keeps chosen layers (e.g. 0..15 with layer 15 a KV consumer of 11), so its lists
    are not the release's first entries. In a post-training run (``stage`` in ``POSTTRAIN_STAGES``:
    the run starts from the checkpoint the posttrain hook converts from ``hf_path``), the lists and
    ``first_k_dense_replace`` are taken from its ``config.json``; ``num_layers`` may be smaller
    (the checkpoint's first layers), not larger. Pretraining keeps the preset's layout even with a
    local ``hf_path`` (e.g. for the tokenizer): it does not load that checkpoint; another stage
    keeps it too, with a warning (``warn_unknown_stage``)."""
    args = ctx.extra["backend_args"]
    params = getattr(ctx.extra.get("module_config", None), "params", None)
    path = os.path.expanduser(str(_hf_path(ctx)))  # as _has_local_config reads it
    t = text_config(read_hf_config(path))
    n = int(args.num_layers)
    if t.get("num_hidden_layers") is None:
        raise ValueError(
            f"Mistral Large 4: {path}/config.json has no num_hidden_layers (the converter needs it)"
        )
    hf_n = int(t["num_hidden_layers"])
    if n > hf_n:
        raise ValueError(
            f"Mistral Large 4: num_layers {n} exceeds the checkpoint's num_hidden_layers {hf_n} ({path})"
        )
    if n < hf_n:
        # a depth-reduced run of the checkpoint (its first n layers, as the converter maps them);
        # the lists are cut to n by the model config. Said loudly: the head trains on layer-n states
        warning_rank_0(
            f"{_LAYER_LISTS_TAG} depth-reduced fine-tuning: "
            f"num_layers {n} of the checkpoint's {hf_n}; the final norm and head see layer-{n} states, so "
            f"the loss is the cut's, not the full model's (set num_layers {hf_n} for the full model)"
        )
    # omitted lists: the HF default (no NoPE layers, no sharing), not the preset's release lists;
    # the converter uses the same function, so both sides build the same layout
    values, defaulted = hf_layer_lists(dict(t, num_hidden_layers=hf_n))
    for k in defaulted:
        warning_rank_0(
            f"{_LAYER_LISTS_TAG} {path}/config.json has no {k}; " f"using the HF default {values[k][:n]}"
        )
    if t.get("first_k_dense_replace") is not None:
        values["first_k_dense_replace"] = first_k_dense_count(t["first_k_dense_replace"])
    else:
        # the converter uses the model's default for it (DEFAULT_FIRST_K_DENSE_REPLACE): so does
        # training, rather than the preset's or the user's value
        values["first_k_dense_replace"] = DEFAULT_FIRST_K_DENSE_REPLACE
        warning_rank_0(
            f"{_LAYER_LISTS_TAG} {path}/config.json has no "
            f"first_k_dense_replace; using the default {DEFAULT_FIRST_K_DENSE_REPLACE}, as the converter does"
        )
    preset = _preset_values(params) or {}
    for k, v in values.items():
        given = _param(ctx, k)
        given_v, ckpt_v, preset_v = (_comparable(x, k, n) for x in (given, v, preset.get(k)))
        if given_v is not None and given_v != ckpt_v:
            if preset_v is not None and given_v == preset_v:
                # equal to the preset's: taken as the preset's (a user value equal to it cannot be
                # told apart here), so replaced, with a warning naming both values
                warning_rank_0(
                    f"{_LAYER_LISTS_TAG} {k}: {given_v} (the preset's "
                    f"value) replaced by the checkpoint's {ckpt_v} ({path}/config.json); a layout is the "
                    "checkpoint's own, set hf_path to a checkpoint with that layout to train it"
                )
            else:
                # set by the user (experiment override or CLI), not the preset's list; or the
                # model is not a Primus preset, so a user value cannot be told from a default:
                # refused either way (no silent replacement)
                raise ValueError(
                    f"Mistral Large 4: {k}={given_v} disagrees with the checkpoint's {ckpt_v} ({path}/config.json); "
                    "the layout of a checkpoint is its own: drop the override, or set hf_path to a checkpoint "
                    "with that layout"
                )
        for target in (args, params):
            if target is not None:
                setattr(target, k, v)
        log_kv_rank_0(f"{_LAYER_LISTS_TAG} -{k}", f"{v}")


def _comparable(value, name, n):
    """``value`` as a list cut to ``n`` layers (or an int for first_k_dense_replace); None if unset
    (None or blank text, ``is_unset``)."""
    if is_unset(value):
        return None
    if name == "first_k_dense_replace":
        # the model's one parser: "2" / 2.0 taken, 2.7 / "x" / bool refused (ValueError naming the key)
        return first_k_dense_count(value)
    try:
        lst = value if isinstance(value, (list, tuple)) else ast.literal_eval(str(value))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as e:
        raise ValueError(f"Mistral Large 4: {name} {value!r} is not a list literal") from e
    if not isinstance(lst, (list, tuple)):
        raise ValueError(f"Mistral Large 4: {name} {value!r} is not a list literal")
    return list(lst)[:n]


def _preset_values(params):
    """The model preset's own values of the per-layer keys (to tell a user override from them);
    None when ``model`` is not a Megatron model preset: unset, a name with no preset file, or a
    name that leaves primus/configs/models/megatron (another category through ``..``). The
    caller then refuses any value that disagrees with the checkpoint. A path outside
    primus/configs raises ValueError (``PresetLoader.preset_path``), as the launcher's
    ``PresetLoader.load`` of the same ``model`` does; other load errors (bad YAML, a missing
    ``extends`` target) are raised too."""
    model = getattr(params, "model", None)
    if not model:
        return None
    # two checks, two outcomes: a path outside primus/configs raises (as the launcher's load of the
    # same model does); one inside primus/configs but outside its Megatron model presets is "not a
    # preset" (None)
    PresetLoader.preset_path(str(model), framework="megatron")
    try:
        path = PresetLoader.preset_path(str(model), framework="megatron", in_category=True)
    except ValueError:
        # another category through '..', or no file name: not a Megatron model preset
        return None
    # "not a Primus preset" is decided by the file's existence, not by the load's error message:
    # a missing ``extends`` target of an existing preset then raises from the load below
    if not os.path.isfile(path):
        return None
    # the loader's own read of the checked (resolved) file
    preset = PresetLoader.load(str(model), framework="megatron", in_category=True)
    return {k: preset.get(k) for k in PRESET_LAYER_KEYS}


@register_patch(
    "megatron.mistral_large4.warn_preset_layer_lists",
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_LAYER_LISTS,
    description="Mistral Large 4: no local checkpoint config.json (hf_path unset or not local); say that the "
    "preset's per-layer lists are used",
    condition=lambda ctx: _is_mistral_large4(ctx)
    and _is_posttrain(ctx)
    and not _has_local_config(_hf_path(ctx)),
)
def patch_mistral_large4_warn_preset_layer_lists(ctx: PatchContext):
    """A post-training run whose ``hf_path`` is unset (e.g. started from an already converted
    ``pretrained_checkpoint``), a Hub id or a directory without ``config.json``: the per-layer
    lists cannot be read from the checkpoint here, so the preset's are used. Logged as a warning,
    because a depth-reduced cut keeps chosen layers whose lists differ from the release's first
    entries; the posttrain hook passes the local snapshot when it converts."""
    warning_rank_0(
        "[Patch:megatron.mistral_large4.warn_preset_layer_lists] hf_path "
        f"{_hf_path(ctx)!r} is not a local directory with a config.json; using the preset's {' / '.join(PRESET_LAYER_KEYS)}. "
        "Set hf_path to the local checkpoint directory to "
        "take them from the checkpoint."
    )


# the post-training stages Primus's post-trainer configs set (megatron sft_trainer.yaml: sft; the
# other backends' post_trainer.yaml: posttrain); any other stage (pretrain, mlperf_pretrain, ...)
# is not post-training
POSTTRAIN_STAGES = ("sft", "posttrain")
# the stages known to be pretraining: the preset's layout, no warning
PRETRAIN_STAGES = ("pretrain", "mlperf_pretrain")


def _unknown_stage(ctx: PatchContext) -> bool:
    """``stage`` is set but neither a known post-training nor a pretraining stage."""
    stage = _param(ctx, "stage")
    if is_unset(stage):
        return False
    text = str(stage).strip().lower()
    return text not in POSTTRAIN_STAGES and text not in PRETRAIN_STAGES


@register_patch(
    "megatron.mistral_large4.warn_unknown_stage",
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_LAYER_LISTS,
    description="Mistral Large 4: an unknown stage keeps the preset's per-layer lists; say so",
    condition=lambda ctx: _is_mistral_large4(ctx) and _unknown_stage(ctx),
)
def patch_mistral_large4_warn_unknown_stage(ctx: PatchContext):
    """Only the post-training stages (``POSTTRAIN_STAGES``) read the per-layer lists from the
    checkpoint's ``config.json``; a stage this model does not know keeps the preset's, with this
    warning, so a depth-reduced or modified checkpoint is not trained with another layout unseen."""
    warning_rank_0(
        f"[Patch:megatron.mistral_large4.warn_unknown_stage] stage {_param(ctx, 'stage')!r} is neither a "
        f"post-training stage {POSTTRAIN_STAGES} nor pretraining {PRETRAIN_STAGES}: the preset's "
        f"{' / '.join(PRESET_LAYER_KEYS)} are used, not the checkpoint's (hf_path {_hf_path(ctx)!r})"
    )


def _is_posttrain(ctx: PatchContext) -> bool:
    """A post-training run: ``stage`` is one of ``POSTTRAIN_STAGES`` (``sft_trainer.yaml``'s ``sft``,
    or ``posttrain``). No ``stage``, ``pretrain``, ``mlperf_pretrain`` or any other value is not."""
    stage = _param(ctx, "stage")
    return str(stage).strip().lower() in POSTTRAIN_STAGES


def _posttrain_without_weights(ctx: PatchContext) -> bool:
    """A post-training run (``_is_posttrain``: ``stage`` in ``POSTTRAIN_STAGES``, i.e. ``sft`` or
    ``posttrain``) of this model whose
    arguments name no checkpoint to start from (a ``pretrained_checkpoint`` or ``load`` directory
    that holds a Megatron checkpoint: ``holds_megatron_checkpoint``). ``finetune`` is no signal:
    ``pre_trainer.yaml`` defaults it to true.

    ``hf_path`` is deliberately not part of the condition: build_args runs after the posttrain
    hook (``runner/helpers/hooks/train/posttrain/megatron/01_convert_checkpoints.py``), whose
    successful conversion of ``hf_path`` reaches the arguments as ``pretrained_checkpoint``
    (its ``extra.pretrained_checkpoint=...`` line). So in post-training, no
    ``pretrained_checkpoint`` / ``load`` means no conversion reached this run, whatever
    ``hf_path`` holds; the message says why for each kind of ``hf_path``
    (``_no_checkpoint_reason``)."""
    return _is_posttrain(ctx) and not (
        holds_megatron_checkpoint(_param(ctx, "pretrained_checkpoint"))
        or holds_megatron_checkpoint(_param(ctx, "load"))
    )


def _no_checkpoint_reason(hf_path) -> str:
    """What to do, given the run's ``hf_path``, when no converted checkpoint reached it."""
    if not hf_path:
        return (
            "no hf_path is set. Pass --hf_path <local snapshot of mistralai/Mistral-Large-4-1T-A52B> (a "
            "directory with its config.json, e.g. from `hf download`) and run `primus-cli ... train "
            "posttrain`: its posttrain hook converts it with the native converter"
        )
    if not _has_local_config(hf_path):
        return (
            f"hf_path {str(hf_path)!r} is not a local directory with a config.json (a Hub id, or a "
            "directory without the release's config.json): the posttrain hook cannot detect this model's "
            "native family there and does not convert it. Set hf_path to a local snapshot of "
            "mistralai/Mistral-Large-4-1T-A52B (e.g. from `hf download`)"
        )
    return (
        f"hf_path {str(hf_path)!r} is a local checkpoint, but no conversion of it reached this run: the "
        "posttrain hook converts it only when the run goes through `primus-cli ... train posttrain` (the "
        "hook passes the result as pretrained_checkpoint). Run it that way"
    )


@register_patch(
    "megatron.mistral_large4.posttrain_needs_checkpoint",
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_NEEDS_CHECKPOINT,
    description="Mistral Large 4: refuse fine-tuning with no checkpoint to start from",
    condition=lambda ctx: _is_mistral_large4(ctx) and _posttrain_without_weights(ctx),
)
def patch_mistral_large4_posttrain_needs_checkpoint(ctx: PatchContext):
    """Fine-tuning starts from the converted release: the posttrain hook, which runs before the
    trainer builds its arguments, converts a *local* ``hf_path`` (a directory with the release's
    ``config.json``) and passes the result as ``pretrained_checkpoint``. With no ``hf_path`` the
    hook falls back to ``tokenizer_model`` (a Hub id); with a Hub id or a directory without
    ``config.json`` it cannot detect this model's native family and takes the Megatron-Bridge
    path, which does not support it; and a trainer started without the hook converts nothing. In
    each case a run would start from random weights: refused here, at argument time, with the
    reason for its ``hf_path`` and what to set (or set ``pretrained_checkpoint`` to an already
    converted checkpoint)."""
    raise ValueError(
        "Mistral Large 4 fine-tuning has no checkpoint to start from (no pretrained_checkpoint or load "
        f"directory with {TRACKER_FILENAME}: point it at the directory that holds that file, not at "
        f"release/ or iter_N/; pretrained_checkpoint={_param(ctx, 'pretrained_checkpoint')!r}, "
        f"load={_param(ctx, 'load')!r}): "
        f"{_no_checkpoint_reason(_hf_path(ctx))}. Or set pretrained_checkpoint to an already converted checkpoint."
    )


@register_patch(
    _MOE_FREQ_PATCH_ID,
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_MOE_LAYER_FREQ,  # after layer_lists_from_checkpoint (first_k_dense_replace)
    description="Mistral Large 4: moe_layer_freq = [0]*first_k_dense_replace + [1]*(num_layers - first_k_dense_replace)",
    condition=_is_mistral_large4,
)
def patch_mistral_large4_moe_layer_freq(ctx: PatchContext):
    args = ctx.extra["backend_args"]
    k = _param(ctx, "first_k_dense_replace")  # None: the config's default
    experts = getattr(args, "num_experts", None)
    derived = moe_layer_freq_list(k, int(args.num_layers), experts)
    given = _as_freq_list(getattr(args, "moe_layer_freq", None))
    if given is not None and given != derived:
        raise ValueError(
            f"Mistral Large 4: moe_layer_freq {given} disagrees with first_k_dense_replace="
            f"{first_k_dense_count(k)} "
            f"({derived}); the dense / MoE layout is set by first_k_dense_replace only"
        )
    if experts and 1 not in derived:
        # moe_layer_freq_list caps first_k_dense_replace at num_layers: every layer is dense, the
        # MoE settings build nothing (a depth-reduced run shorter than the dense prefix); the one
        # warning for it
        warning_rank_0(
            f"{_MOE_FREQ_TAG} first_k_dense_replace="
            f"{first_k_dense_count(k)} >= num_layers={int(args.num_layers)}: every layer is dense, "
            f"no MoE layer is built although num_experts={experts}"
        )
    # args and the module params, as the layer-lists patch writes both: a later reader of the
    # params (or a re-merge into args) sees the same layout
    params = getattr(ctx.extra.get("module_config", None), "params", None)
    for target in (args, params):
        if target is not None:
            target.moe_layer_freq = derived
    log_kv_rank_0(f"{_MOE_FREQ_TAG} -moe_layer_freq", f"{args.moe_layer_freq}")


def _as_freq_list(value):
    """A user's moe_layer_freq as a per-layer list, or None for 1 (the integer or the string).

    1 is Megatron's default and the presets' value ("not set"; the layout comes from
    first_k_dense_replace), so it is not compared. A list of 0 / 1 integers, or a string that
    Megatron's ``moe_freq_type`` reads (a list literal, ``([0]*k+[1]*m)``, ``[1]*4``,
    ``([0]*1+[1]*3)*2``) is returned as a list; anything else raises ValueError."""
    if value is None:
        return None
    if isinstance(value, str):
        # Megatron's own parser of the expression form (as minimax_m3 uses it); imported here, the
        # patch modules load before Megatron is on sys.path
        from megatron.training.arguments import moe_freq_type

        text = value.strip()
        try:
            # Megatron's pattern check allows no whitespace; "[0, 1, 1]" is a common YAML spelling
            value = moe_freq_type("".join(text.split()))
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as e:
            raise ValueError(
                f"Mistral Large 4: moe_layer_freq {text!r} is not 1, a list of 0 / 1, or a Megatron "
                "list expression such as ([0]*1+[1]*3)"
            ) from e
    if isinstance(value, int) and not isinstance(value, bool):
        if value == 1:
            return None  # Megatron's default (every layer MoE): not set by the user for this model
        raise ValueError(
            f"Mistral Large 4: moe_layer_freq={value} is not supported; the dense / MoE layout is "
            "first_k_dense_replace (leave moe_layer_freq at 1, or give the per-layer list)"
        )
    if isinstance(value, (list, tuple)) and all(
        isinstance(v, int) and not isinstance(v, bool) and v in (0, 1) for v in value
    ):
        return list(value)
    raise ValueError(f"Mistral Large 4: moe_layer_freq {value!r} is not a list of 0 / 1")


def _expert_tp(args) -> int:
    """The expert tensor-parallel size: ``expert_tensor_parallel_size``, which defaults to TP."""
    tp = int(getattr(args, "tensor_model_parallel_size", 1) or 1)
    return int(getattr(args, "expert_tensor_parallel_size", None) or tp)


def _deepep_unusable(ctx: PatchContext) -> bool:
    """Primus-Turbo DeepEP checks ``expert-TP x EP > 1`` (its dispatcher's TP group is the
    expert tensor-parallel group, ``expert_tensor_parallel_size``, which defaults to TP)."""
    args = get_args(ctx)
    # gated on args.model_type (is_mistral_large4_args)
    if not is_mistral_large4_args(args) or not _flag(args, "use_turbo_deepep"):
        return False
    ep = int(getattr(args, "expert_model_parallel_size", 1) or 1)
    return _expert_tp(args) * ep == 1


@register_patch(
    _DEEPEP_PATCH_ID,
    backend="megatron",
    phase="setup",  # before the before_train phase selects megatron.turbo.moe_dispatcher
    description="Mistral Large 4: Primus-Turbo DeepEP needs expert-TP x EP > 1; use Megatron's alltoall otherwise",
    condition=_deepep_unusable,
)
def patch_mistral_large4_deepep_single_rank(ctx: PatchContext):
    """The experiment enables Primus-Turbo DeepEP for its expert-parallel layouts; a one-rank
    expert layout (expert-TP x EP == 1, e.g. TP2 with ETP1 and EP1) cannot use it. Only a
    ``flex`` dispatcher (which needs DeepEP) becomes Megatron's ``alltoall``, which places tokens
    the same way; any other dispatcher is left as it is. In such a run (``use_turbo_deepep`` on,
    the patch's condition) ``moe_enable_deepep`` is turned off whatever the dispatcher (as Muse
    Spark's ``patch_muse_spark_deepep_group_size`` does). A run without ``use_turbo_deepep`` is
    not touched: Megatron's own DeepEP checks apply to it. Each change is logged."""
    args = get_args(ctx)
    args.use_turbo_deepep = False
    log_kv_rank_0(f"{_DEEPEP_TAG} -use_turbo_deepep", "False (expert-TP x EP == 1)")
    if getattr(args, "moe_token_dispatcher_type", None) == "flex":
        log_kv_rank_0(
            f"{_DEEPEP_TAG} -moe_token_dispatcher_type",
            "alltoall (was 'flex', which needs DeepEP)",
        )
        args.moe_token_dispatcher_type = "alltoall"
    if _flag(args, "moe_enable_deepep"):
        # DeepEP needs more than one expert rank, whatever the dispatcher
        log_kv_rank_0(f"{_DEEPEP_TAG} -moe_enable_deepep", "False")
        args.moe_enable_deepep = False


def _turbo_attention_with_cp(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    # gated on args.model_type (is_mistral_large4_args)
    return (
        is_mistral_large4_args(args)
        and _flag(args, "use_turbo_attention")
        and int(getattr(args, "context_parallel_size", 1) or 1) > 1
    )


@register_patch(
    "megatron.mistral_large4.turbo_attention_cp",
    backend="megatron",
    phase="setup",  # before the spec provider reads use_turbo_attention
    description="Mistral Large 4: TE core attention instead of Primus-Turbo attention with context parallelism",
    condition=_turbo_attention_with_cp,
)
def patch_mistral_large4_turbo_attention_cp(ctx: PatchContext):
    """``PrimusTurboAttention`` runs context parallelism as Ulysses (all-to-all) with a one-rank
    ring group; Megatron's MLA splits the sequence for a p2p ring, so the two disagree and the
    CP > 1 losses diverge from the CP1 run. TE's core attention runs the p2p ring. CP1 keeps the
    Turbo kernel."""
    args = get_args(ctx)
    args.use_turbo_attention = False
    log_kv_rank_0(
        "[Patch:megatron.mistral_large4.turbo_attention_cp] -use_turbo_attention",
        f"False (context_parallel_size {args.context_parallel_size} > 1: TE core attention)",
    )


def _turbo_kernels_in_deterministic_mode(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    # gated on args.model_type (is_mistral_large4_args)
    return (
        is_mistral_large4_args(args)
        and _flag(args, "deterministic_mode")
        and (_flag(args, "use_turbo_attention") or _flag(args, "use_turbo_rms_norm"))
    )


@register_patch(
    "megatron.mistral_large4.turbo_deterministic",
    backend="megatron",
    phase="setup",  # before the spec provider reads use_turbo_attention and megatron.turbo.rms_norm runs
    description="Mistral Large 4: TE attention and RMSNorm instead of Primus-Turbo's in deterministic mode",
    condition=_turbo_kernels_in_deterministic_mode,
)
def patch_mistral_large4_turbo_deterministic(ctx: PatchContext):
    """In ``deterministic_mode``, Primus-Turbo attention and Turbo RMSNorm (in the MoE layers, with
    TP > 1 and sequence parallelism) still give run-to-run loss differences on this model, so both
    are switched to Transformer Engine (deterministic under ``NVTE_ALLOW_NONDETERMINISTIC_ALGO=0``).
    Turbo grouped GEMM and DeepEP stay on; outside deterministic mode nothing changes."""
    args = get_args(ctx)
    for key in ("use_turbo_attention", "use_turbo_rms_norm"):
        if _flag(args, key):
            setattr(args, key, False)
            log_kv_rank_0(
                f"[Patch:megatron.mistral_large4.turbo_deterministic] -{key}",
                "False (deterministic_mode: Transformer Engine's kernel, deterministic with "
                "NVTE_ALLOW_NONDETERMINISTIC_ALGO=0, which Megatron's deterministic_mode requires)",
            )


def _turbo_grouped_gemm_unusable(ctx: PatchContext) -> bool:
    """Layouts Primus-Turbo's grouped linear does not support yet (three cases).

    ``PrimusTurboGroupedLinear`` keeps all local experts in one ``weights`` parameter and
    registers per-expert ``weight{i}`` views lazily (at the first forward), and asserts
    expert-TP 1:

    * Megatron-FSDP (``use_megatron_fsdp``): its post-forward release walks
      ``module.parameters()`` and finds the views in no FSDP bucket (KeyError);
    * expert tensor parallelism > 1: the assertion;
    * the non-distributed optimizer's sharded checkpoint (any ``ckpt_format`` but the legacy
      ``torch``, e.g. ``torch_dist`` / ``fsdp_dtensor``, saved or loaded without
      ``use_distributed_optimizer``): the optimizer holds ``weights``, the
      model's sharded state dict names the views (KeyError in ``sharded_state_dict``).

    In those layouts the experts run through Megatron's ``SequentialMLP`` (one TE linear per
    expert): the same math and the same checkpoint keys (``experts.linear_fc*.weight`` with the
    expert axis), not TE's own grouped GEMM (see te_gemm_workspace below, which enlarges the TE
    GEMM workspace through the code of the base patch megatron.te.hipblaslt_gemm_workspace
    (te_patches/hipblaslt_workspace_patches.py) for both and warns for TE's grouped GEMM, untested
    on ROCm for this model).
    """
    args = get_args(ctx)
    # gated on args.model_type: _turbo_grouped_gemm_unusable_reason checks is_mistral_large4_args first
    return _turbo_grouped_gemm_unusable_reason(args) is not None


def _turbo_grouped_gemm_unusable_reason(args):
    """The one reason (text) Primus-Turbo's grouped linear cannot run this Mistral Large 4 run's
    experts, None when it can (or the run is another model's, or does not use it)."""
    if not is_mistral_large4_args(args) or not _flag(args, "use_turbo_grouped_gemm"):
        return None
    if not turbo_enabled(args):
        # Primus-Turbo is off or not installed: the layer specs never build its grouped linear,
        # so there is nothing to fall back from (moe_grouped_gemm is the user's choice)
        return None
    if _flag(args, "use_megatron_fsdp"):
        return "Megatron-FSDP (use_megatron_fsdp)"
    etp = _expert_tp(args)
    if etp > 1:
        return f"expert tensor parallelism {etp} > 1"  # PrimusTurboGroupedLinear asserts 1
    # only when a sharded checkpoint is saved or loaded (a run that does neither keeps Turbo). Every
    # format other than the legacy ``torch`` one goes through sharded_state_dict (torch_dist,
    # fsdp_dtensor, and Megatron's other dist-checkpoint backends); unset is Megatron's default,
    # torch_dist
    ckpt_format = getattr(args, "ckpt_format", None) or "torch_dist"
    # a save directory is written whatever it holds; a load / pretrained_checkpoint only counts when
    # it holds a Megatron checkpoint (the "resume if it exists" setup names an empty directory)
    uses_ckpt = bool(
        getattr(args, "save", None)
        or holds_megatron_checkpoint(getattr(args, "load", None))
        or holds_megatron_checkpoint(getattr(args, "pretrained_checkpoint", None))
    )
    if ckpt_format != "torch" and uses_ckpt and not _flag(args, "use_distributed_optimizer"):
        return (
            f"sharded checkpoint (ckpt_format {ckpt_format}) saved or loaded without "
            "use_distributed_optimizer"
        )
    return None


_TURBO_FALLBACK_PATCH_ID = "megatron.mistral_large4.turbo_grouped_gemm_fallback"


@register_patch(
    _TURBO_FALLBACK_PATCH_ID,
    backend="megatron",
    phase="setup",  # before the model specs read use_turbo_grouped_gemm
    description="Mistral Large 4: SequentialMLP experts where Primus-Turbo's grouped linear is unsupported "
    "(Megatron-FSDP; expert-TP > 1; sharded checkpoint without the distributed optimizer)",
    condition=_turbo_grouped_gemm_unusable,
)
def patch_mistral_large4_turbo_grouped_gemm_fallback(ctx: PatchContext):
    args = get_args(ctx)
    reason = _turbo_grouped_gemm_unusable_reason(args)
    args.use_turbo_grouped_gemm = False
    args.moe_grouped_gemm = False
    warning_rank_0(
        f"[Patch:{_TURBO_FALLBACK_PATCH_ID}] use_turbo_grouped_gemm and "
        f"moe_grouped_gemm set to False: {reason} is not supported by Primus-Turbo's grouped linear; "
        "the routed experts run as SequentialMLP (one TE linear per expert, slower)"
    )
    log_kv_rank_0(
        f"[Patch:{_TURBO_FALLBACK_PATCH_ID}] -use_turbo_grouped_gemm/-moe_grouped_gemm",
        "False/False",
    )


_TURBO_FP8_GEMM_PATCH_ID = "megatron.mistral_large4.fp8_blockwise_te_check"


def _blockwise_fp8_dense_linears_on_te(ctx: PatchContext) -> bool:
    """A Mistral Large 4 run whose dense linears (attention projections, dense and shared-expert
    MLPs) would run blockwise FP8 on Transformer Engine: ``fp8`` set with ``fp8_recipe:
    blockwise``, every linear in FP8 (not ``fp8_experts_only``), and the dense linears not on
    Primus-Turbo's GEMM (``use_turbo_gemm`` off, or Primus-Turbo not enabled / installed)."""
    args = get_args(ctx)
    return (
        is_mistral_large4_args(args)
        and precision_format_set(getattr(args, "fp8", None))
        and str(getattr(args, "fp8_recipe", "") or "").strip().lower() == "blockwise"
        and not _flag(args, "fp8_experts_only")
        and not (turbo_enabled(args) and _flag(args, "use_turbo_gemm"))
    )


@register_patch(
    _TURBO_FP8_GEMM_PATCH_ID,
    backend="megatron",
    phase="setup",  # before the layer specs read use_turbo_gemm
    description="Mistral Large 4: warn when blockwise FP8 dense linears run on Transformer Engine",
    condition=_blockwise_fp8_dense_linears_on_te,
)
def patch_mistral_large4_fp8_blockwise_te_check(ctx: PatchContext):
    """``use_turbo_gemm`` is the user's switch and is never changed here. Transformer Engine's
    blockwise FP8 GEMM does not run on the MI355X image this port is tested on
    ("kittens_blockwise_fp8_gemm: not implemented for this GPU arch"), so a blockwise run with the
    dense linears on TE gets a warning that names the fix: ``use_turbo_gemm: true`` (Primus-Turbo's
    FP8 GEMM, which needs TP 1; the one-node ``*-sft-reduced.yaml`` examples set it), or
    ``fp8_recipe: tensorwise``, or ``fp8_experts_only: true``. A TE built with that kernel runs as
    configured."""
    args = get_args(ctx)
    tp = int(getattr(args, "tensor_model_parallel_size", 1) or 1)
    fix = (
        "set use_turbo_gemm: true (Primus-Turbo's FP8 GEMM)"
        if tp == 1
        else "Primus-Turbo's dense linears need TP 1, so use fp8_recipe: tensorwise or fp8_experts_only: true"
    )
    warning_rank_0(
        f"[Patch:{_TURBO_FP8_GEMM_PATCH_ID}] fp8_recipe blockwise with the dense linears on Transformer Engine "
        f"(use_turbo_gemm {getattr(args, 'use_turbo_gemm', None)!r}, enable_primus_turbo "
        f"{getattr(args, 'enable_primus_turbo', None)!r}, TP {tp}): TE's blockwise FP8 GEMM has no kernel on "
        f"gfx950 (MI355X); {fix}"
    )


def _experts_on_te_gemms(ctx: PatchContext) -> bool:
    """A Mistral Large 4 run (args.model_type) with routed experts (``num_experts`` > 0) that are
    not on Primus-Turbo's grouped GEMM (``experts_on_turbo_grouped_gemm``, the layer specs'
    rule). A run without routed experts, or whose ``moe_layer_freq`` list builds no MoE layer (a
    dense-only depth cut), has no expert GEMMs to protect."""
    args = get_args(ctx)
    if not is_mistral_large4_args(args) or not getattr(args, "num_experts", None):
        return False
    freq = getattr(args, "moe_layer_freq", None)
    if isinstance(freq, (list, tuple)) and not any(freq):
        return False  # a dense-only cut (num_layers <= first_k_dense_replace): no MoE layer is built
    # In before_train the setup-phase turbo_grouped_gemm_fallback has already switched the flags;
    # its own condition is checked too, so the answer does not depend on the phase it is asked in
    return not experts_on_turbo_grouped_gemm(args) or _turbo_grouped_gemm_unusable_reason(args) is not None


# TE GEMM workspace (MiB) this model asks for when its experts run on TE GEMMs; applied through
# the base module's enlarge_te_gemm_workspace (te_patches/hipblaslt_workspace_patches.py), the
# code behind megatron.te.hipblaslt_gemm_workspace
TE_GEMM_WORKSPACE_MIB = 512
_TE_WS_PATCH_ID = "megatron.mistral_large4.te_gemm_workspace"


@register_patch(
    _TE_WS_PATCH_ID,
    backend="megatron",
    phase="before_train",  # the phase of the base patch megatron.te.hipblaslt_gemm_workspace
    description=f"Mistral Large 4: enlarge TE's GEMM workspace to {TE_GEMM_WORKSPACE_MIB} MiB when the experts run "
    f"on TE GEMMs (not on Primus-Turbo's grouped GEMM), unless {ENV_VAR} is set (then the base patch "
    "megatron.te.hipblaslt_gemm_workspace applies it)",
    condition=_experts_on_te_gemms,
)
def patch_mistral_large4_te_gemm_workspace(ctx: PatchContext):
    """Runs for every Mistral Large 4 run whose experts are not on Primus-Turbo's grouped GEMM
    (``PrimusGroupedMLP`` is built only with Primus-Turbo enabled and installed and both
    ``use_turbo_grouped_gemm`` and ``moe_grouped_gemm``; if any of them is off, including after
    the setup-phase turbo_grouped_gemm_fallback, the experts run on TE GEMMs).

    * ``moe_grouped_gemm`` off (``SequentialMLP``, the fallback's path): the per-expert TE GEMMs
      (6144 -> 12288 / 6144, a few hundred tokens) make hipBLASLt pick split-K algorithms whose
      workspace exceeds TE's default (hipBLASLt error 6); ``TE_GEMM_WORKSPACE_MIB`` avoids it.
    * ``moe_grouped_gemm`` on without Primus-Turbo (TE's own grouped GEMM): failed on ROCm with
      TE's default workspace and is not tested with the larger one; a warning says so.

    The size is applied in process through ``enlarge_te_gemm_workspace``, the code of the base
    patch ``megatron.te.hipblaslt_gemm_workspace``; the environment is not written. Memory: TE
    allocates one workspace plus one per cuBLAS stream (``get_multi_stream_cublas_workspace``), so
    ``TE_GEMM_WORKSPACE_MIB x (1 + streams)`` per GPU (more with userbuffers). This path is the
    fallback for layouts Primus-Turbo's grouped linear does not support; the Turbo path allocates
    none of it.

    * ``PRIMUS_TE_GEMM_WORKSPACE_MIB`` unset (or invalid: the base patch warns and ignores it):
      this patch asks for ``TE_GEMM_WORKSPACE_MIB``.
    * ``PRIMUS_TE_GEMM_WORKSPACE_MIB`` set to a valid value: this patch asks for nothing; the base
      patch ``megatron.te.hipblaslt_gemm_workspace`` (same phase) asks for that value instead of
      ``TE_GEMM_WORKSPACE_MIB``, a smaller one included. For a value below
      ``TE_GEMM_WORKSPACE_MIB`` this patch warns that these GEMMs can then fail with hipBLASLt
      error 6; for a larger one it is silent.

    Every request goes through the base patch's grow-only rule: a value at or below the current
    workspace changes nothing."""
    if _flag(get_args(ctx), "moe_grouped_gemm"):  # here: without Primus-Turbo
        warning_rank_0(
            f"[Patch:{_TE_WS_PATCH_ID}] TE grouped GEMM experts "
            "(moe_grouped_gemm without Primus-Turbo's grouped GEMM) are not tested for Mistral Large 4 on ROCm "
            "(hipBLASLt error 6 with TE's default workspace); use_turbo_grouped_gemm, or moe_grouped_gemm "
            "false (SequentialMLP), are the tested paths"
        )
    # warn=False: the base patch's condition already warns about an invalid value
    requested = requested_workspace_mib(warn=False)
    if requested is not None:
        # the base patch megatron.te.hipblaslt_gemm_workspace (same phase) asks for this same value
        # and reports a missing TE; asking again here would only repeat its log lines
        if requested < TE_GEMM_WORKSPACE_MIB:
            warning_rank_0(
                f"[Patch:{_TE_WS_PATCH_ID}] {ENV_VAR}={requested} is below the {TE_GEMM_WORKSPACE_MIB} MiB "
                f"this model uses by default for its TE expert GEMMs; the {TE_GEMM_WORKSPACE_MIB} MiB default is not applied and "
                f"the base patch handles the request: it only enlarges, so the workspace becomes {requested} "
                "MiB only if that is above TE's current one, and stays TE's default otherwise; "
                "these GEMMs can fail with 'HIPBLASLT Error: 6' on gfx950"
            )
        return
    source = f"{_TE_WS_PATCH_ID} (experts on TE GEMMs)"
    te_gemm = te_gemm_module(source)
    if te_gemm is not None:
        enlarge_te_gemm_workspace(te_gemm, TE_GEMM_WORKSPACE_MIB, source, _TE_WS_PATCH_ID)
