###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 (``model_type: mistral_large4``) argument patches: the model_type check, the
per-layer lists from the checkpoint or the preset, the post-training checkpoint check, the
``moe_layer_freq`` derivation, the DeepEP / Turbo attention (CP > 1) / Turbo grouped-GEMM fallbacks,
TE attention and RMSNorm in deterministic mode, a warning when blockwise FP8 dense linears would run
on Transformer Engine, and the TE GEMM workspace.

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
import functools
import json
import os
import re
from types import SimpleNamespace

import torch
import torch.distributed as dist

from primus.backends.megatron.checkpoint.native_convert_common import TRACKER_FILENAME
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    CHECKPOINT_CONFIG_NAME,
    DEFAULT_FIRST_K_DENSE_REPLACE,
    LAYER_LISTS,
    MODEL_TYPE,
    checkpoint_iteration_dir,
    cut_layout_config,
    experts_on_turbo_grouped_gemm,
    first_k_dense_count,
    hf_layer_lists,
    holds_megatron_checkpoint,
    is_mistral_large4_args,
    is_mistral_large4_run,
    is_unset,
    live_megatron_args,
    moe_layer_freq_list,
    normalize_precision_format,
    num_hidden_layers,
    precision_format_set,
    text_config,
    turbo_enabled,
    whole_number,
    write_layout_config,
)
from primus.backends.megatron.patches.te_patches.hipblaslt_workspace_patches import (
    ENV_VAR,
    enlarge_te_gemm_workspace,
    parse_workspace_mib,
    te_gemm_module,
)
from primus.core.config.preset_loader import PresetLoader
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.flag_utils import config_flag
from primus.core.utils.module_utils import log_kv_rank_0, log_rank_0, warning_rank_0


def _param(ctx: PatchContext, name):
    """``name`` from the Megatron args or, at build_args, the module params."""
    args = ctx.extra.get("backend_args", None)
    params = getattr(ctx.extra.get("module_config", None), "params", None)
    v = getattr(args, name, None)
    # the one unset rule (is_unset: None or blank text): a blank arg does not shadow the param
    return getattr(params, name, None) if is_unset(v) else v


def _num_layers(args) -> int:
    """``num_layers`` as a whole number > 0, with the model's error when it is unset or not one."""
    value = getattr(args, "num_layers", None)
    # the layout module's whole-number rule (also used by moe_layer_freq_list for num_layers)
    n = None if is_unset(value) else whole_number(value)
    if n is None or n <= 0:
        raise ValueError(f"Mistral Large 4: num_layers must be a whole number > 0, not {value!r}")
    return n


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
# the first build_args steps that only normalise or reset this run's own state (precision format,
# the recorded save layout): with the model-type check, before any other patch reads them
PRIORITY_FIRST_READ = PRIORITY_MODEL_TYPE_CHECK
PRIORITY_NEEDS_CHECKPOINT = (
    35  # before the layer-list / moe_layer_freq patches: nothing is read or set for a refused run
)
PRIORITY_LAYER_LISTS = 40
PRIORITY_MOE_LAYER_FREQ = 45
# setup-phase arg rewrites (DeepEP / Turbo attention / Turbo RMSNorm / grouped GEMM fallbacks):
# they run before the other setup patches (default priority 50), and the setup phase runs before
# the before_train phase, where the Turbo patches read these flags, and before trainer.train(),
# where Megatron's parse_and_validate_args validates the rewritten args
# (test_setup_rewrites_run_first)
PRIORITY_SETUP_ARG_REWRITES = 20
# the per-layer settings a preset gives: the layer lists and the dense-layer count
PRESET_LAYER_KEYS = LAYER_LISTS + ("first_k_dense_replace",)

# patch ids, and the log-line tag of each patch
_LAYER_LISTS_PATCH_ID = "megatron.mistral_large4.layer_lists_from_checkpoint"
_LAYER_LISTS_TAG = f"[Patch:{_LAYER_LISTS_PATCH_ID}]"
_WARN_PRESET_LISTS_PATCH_ID = "megatron.mistral_large4.warn_preset_layer_lists"
_WARN_UNKNOWN_STAGE_PATCH_ID = "megatron.mistral_large4.warn_unknown_stage"
_TURBO_ATTENTION_CP_PATCH_ID = "megatron.mistral_large4.turbo_attention_cp"
_TURBO_DETERMINISTIC_PATCH_ID = "megatron.mistral_large4.turbo_deterministic"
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


def _expanded(path):
    """``path`` with ``~`` expanded, or None when it is unset."""
    return None if is_unset(path) else os.path.expanduser(str(path))


def _loaded_checkpoint(ctx: PatchContext):
    """The checkpoint directory the run loads: ``load`` when it holds a Megatron checkpoint
    (Megatron resumes from it first), else ``pretrained_checkpoint`` when it holds one; None when
    nothing is loaded."""
    for key in ("load", "pretrained_checkpoint"):
        ckpt = _param(ctx, key)
        if holds_megatron_checkpoint(ckpt):
            return os.path.expanduser(str(ckpt))
    return None


# the layout config file the layer-lists patch used and the run's depth (build_args); read by the
# save-time patch below, which writes the copy beside `save` only after a checkpoint is saved
_RUN_LAYOUT = {"cfg_file": None, "num_layers": None, "cfg": None}


def reset_run_layout() -> None:
    """Forget the recorded layout (``_RUN_LAYOUT``): nothing is written beside a save until the
    layer-lists patch records this run's layout again."""
    _RUN_LAYOUT["cfg_file"] = None
    _RUN_LAYOUT["num_layers"] = None
    _RUN_LAYOUT["cfg"] = None


_SAVE_LAYOUT_PATCH_ID = "megatron.mistral_large4.save_layout_config"


def _write_layout_beside_save(save_dir: str) -> None:
    """Rank 0 only: the layout config this run used (``_RUN_LAYOUT``), cut to the trained depth
    (``cut_layout_config``: ``num_hidden_layers`` = num_layers, lists cut), written beside
    ``save_dir`` (``write_layout_config``, atomic). Called once the save is tracked: after Megatron's
    ``save_checkpoint`` returns for a synchronous save, or as the last finalize function of an
    async save's request (after the tracker is written). It writes only when ``save_dir`` holds a
    tracked checkpoint (a skipped save leaves it to the next save), so a run that fails before its
    first save leaves ``save`` as it was, and the copy describes the depth and layout of the
    weights saved with it. Rank 0 only, as Megatron writes the tracker file itself: a save
    directory that is not shared by every node holds no tracker on the other nodes either."""
    cfg_file, n, cfg = _RUN_LAYOUT["cfg_file"], _RUN_LAYOUT["num_layers"], _RUN_LAYOUT.get("cfg")
    if cfg_file is None or is_unset(save_dir):
        return
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return
    save_dir = os.path.expanduser(str(save_dir))
    if not holds_megatron_checkpoint(save_dir):
        # nothing tracked there yet (a skipped save): the next save writes the copy; until then
        # nothing is written beside an untracked directory
        return
    if cfg is None:
        # recorded without its snapshot (only tests set the file alone): read it now
        with open(cfg_file) as f:
            cfg = cut_layout_config(json.load(f), n)
    # the copy inside the iteration just saved: a later save with another layout replaces the
    # directory-level copy, while an older iteration (a rollback, ckpt_step) keeps its own
    it_dir = checkpoint_iteration_dir(save_dir)
    if it_dir is not None:
        write_layout_config(cfg, it_dir)
    dst = os.path.join(save_dir, CHECKPOINT_CONFIG_NAME)
    if os.path.abspath(dst) != os.path.abspath(cfg_file) and os.path.isfile(dst):
        with open(dst) as f:
            try:
                same = json.load(f) == cfg
            except ValueError:
                same = False
        if same:
            return
        warning_rank_0(
            f"[Patch:{_SAVE_LAYOUT_PATCH_ID}] {dst} described another layout than this run's "
            f"({cfg_file}, {n} layers); replaced with this run's, which the checkpoint just saved holds"
        )
    write_layout_config(cfg, save_dir)
    log_rank_0(
        f"[Patch:{_SAVE_LAYOUT_PATCH_ID}] layout config ({n} layers, from {cfg_file}) written to {dst}"
    )


def _write_layout_after_save(save_dir) -> None:
    """``_write_layout_beside_save`` after a save that succeeded: a failure to write the copy (a
    full or read-only save directory) is logged, never raised, so rank 0 does not stop after the
    weights are saved while the other ranks wait in the next collective."""
    try:
        _write_layout_beside_save(save_dir)
    except Exception as exc:  # noqa: BLE001 - the weights are saved; only the copy is missing
        warning_rank_0(
            f"[Patch:{_SAVE_LAYOUT_PATCH_ID}] the layout copy beside {save_dir} was not written "
            f"({type(exc).__name__}: {exc}); a run resuming from this save falls back to hf_path or "
            "the preset's layout"
        )


def _wants_save_layout_config(ctx: PatchContext) -> bool:
    """This model's run (``model_type``) whose layout came from a checkpoint config (``_RUN_LAYOUT``,
    set by the build_args layer-lists patch) and that saves (``save`` set)."""
    args = get_args(ctx)
    return (
        is_mistral_large4_run(args)
        and _RUN_LAYOUT["cfg_file"] is not None
        and not is_unset(getattr(args, "save", None))
    )


# the params of the run that last applied the save-layout patch: the wrapper is installed once per
# process and reads them at each save, so a later run's saves go beside its own save directory
_SAVE_RUN = {"params": None}


def _saving_run_is_mistral_large4() -> bool:
    """Whether the run saving now is this model's: Megatron's live global args carry the builder's
    ``RUN_MARK`` (or still name its ``model_type``); a later run of another model in the same
    process does not. Without global args (unit tests, tools) the recorded params decide."""
    live = live_megatron_args()
    return live is None or is_mistral_large4_run(live)


def _async_save_on(params) -> bool:
    """Whether this save is asynchronous: Megatron's live ``args.async_save`` (its argument check
    may have turned the setting off, e.g. without the persistent checkpoint worker), else the
    module config's ``async_save``. Read with ``_flag`` (``config_flag``): an env-substituted
    ``'false'`` / ``'0'`` is off, not a truthy string."""
    live = live_megatron_args()
    return _flag(live if live is not None else params, "async_save")


@register_patch(
    _SAVE_LAYOUT_PATCH_ID,
    backend="megatron",
    phase="before_train",
    description="Mistral Large 4: after each checkpoint save, write the run's per-layer layout (cut to "
    "num_layers) beside `save` from rank 0, so a run resuming from it reads the saved weights' layout",
    condition=_wants_save_layout_config,
)
def patch_mistral_large4_save_layout_config(ctx: PatchContext):
    """Wraps ``megatron.training.training.save_checkpoint`` (the name the training loop calls; any
    earlier wrapper, e.g. the last-iteration skip, is kept inside) so that the layout copy is
    written beside ``args.save`` once the save is tracked:

    * a synchronous save writes the tracker before ``save_checkpoint`` returns: the copy is written
      right after it;
    * an async save (``async_save``) writes the tracker in a finalize function of its request, run
      later by ``maybe_finalize_async_save``: while the wrapped save runs, Megatron's
      ``schedule_async_save`` (as ``megatron.training.checkpointing`` calls it) adds the copy's
      writer as the last finalize function of each request it schedules, so the copy is written
      after that save's tracker, and also for the last (or only) async save of a run, which the
      blocking finalize at the end of training completes.

    Only a post-training run whose layout came from a checkpoint config (``_RUN_LAYOUT``, set by
    the layer-lists patch) writes one."""
    import megatron.training.checkpointing as checkpointing_module
    import megatron.training.training as training_module

    # the run applying the patch now: a wrapper installed by an earlier run in this process reads it
    _SAVE_RUN["params"] = get_args(ctx)
    original = training_module.save_checkpoint
    if getattr(original, "_primus_mistral_large4_layout", False):
        return

    @functools.wraps(original)
    def save_checkpoint(*a, **kw):
        params = _SAVE_RUN["params"]
        if (
            not _saving_run_is_mistral_large4()
            or not is_mistral_large4_run(params)
            or _RUN_LAYOUT["cfg_file"] is None
        ):
            # a later run of another model (or one without a checkpoint layout) in this process
            return original(*a, **kw)
        # the save directory of this save, read now (bound into the async finalize function)
        write_layout_copy = functools.partial(_write_layout_after_save, getattr(params, "save", None))
        if not _async_save_on(params):
            out = original(*a, **kw)
            write_layout_copy()
            return out
        schedule = checkpointing_module.schedule_async_save

        @functools.wraps(schedule)
        def schedule_with_copy(request, *sa, **skw):
            # after the request's own finalize functions (the tracker's on rank 0)
            if request is not None and hasattr(request, "add_finalize_fn"):
                request.add_finalize_fn(write_layout_copy)
            return schedule(request, *sa, **skw)

        checkpointing_module.schedule_async_save = schedule_with_copy
        try:
            return original(*a, **kw)
        finally:
            checkpointing_module.schedule_async_save = schedule

    save_checkpoint._primus_mistral_large4_layout = True
    training_module.save_checkpoint = save_checkpoint


def _layout_config_file(ctx: PatchContext):
    """The ``config.json`` the run's per-layer layout is read from. The checkpoint the run loads
    (``_loaded_checkpoint``: ``load`` when it holds one, else ``pretrained_checkpoint``) decides:
    its converter copy (``CHECKPOINT_CONFIG_NAME``); the other key is never read in its place.
    Only when the loaded checkpoint has no copy, or nothing is loaded, is the local ``hf_path``'s
    ``config.json`` read (``hf_path`` may name the full release, e.g. for the tokenizer, while a
    depth-cut conversion is loaded). None when none of them exists. When a loaded checkpoint has
    no copy, ``hf_path``'s config is accepted by the layer-lists patch only when its depth equals
    ``num_layers``; otherwise it refuses (``_loaded_checkpoint_without_copy``)."""
    ckpt = _loaded_checkpoint(ctx)
    if ckpt is not None:
        # the iteration Megatron loads (ckpt_step, else the tracker's) first: its own copy describes
        # those weights, also after a later save with another layout replaced the directory's copy
        step = _param(ctx, "ckpt_step") if ckpt == _expanded(_param(ctx, "load")) else None
        it_dir = checkpoint_iteration_dir(ckpt, None if is_unset(step) else int(step))
        for d in ([it_dir] if it_dir else []) + [ckpt]:
            f = os.path.join(d, CHECKPOINT_CONFIG_NAME)
            if os.path.isfile(f):
                return f
    hf = _hf_path(ctx)
    if _has_local_config(hf):
        return os.path.join(os.path.expanduser(str(hf)), "config.json")
    return None


def _loaded_checkpoint_without_copy(ctx: PatchContext):
    """The checkpoint the run loads (``_loaded_checkpoint``) when it has no converter copy of the
    release's ``config.json`` beside it (a conversion older than the copy, or a training save made
    before saves carried it); None when nothing is loaded or the loaded checkpoint has its copy."""
    ckpt = _loaded_checkpoint(ctx)
    if ckpt is None or os.path.isfile(os.path.join(ckpt, CHECKPOINT_CONFIG_NAME)):
        return None
    step = _param(ctx, "ckpt_step") if ckpt == _expanded(_param(ctx, "load")) else None
    it_dir = checkpoint_iteration_dir(ckpt, None if is_unset(step) else int(step))
    if it_dir is not None and os.path.isfile(os.path.join(it_dir, CHECKPOINT_CONFIG_NAME)):
        return None
    return ckpt


_PRECISION_FORMAT_PATCH_ID = "megatron.mistral_large4.precision_format"


@register_patch(
    _PRECISION_FORMAT_PATCH_ID,
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_FIRST_READ,  # before any patch reads fp8 / fp4
    description="Mistral Large 4: fp8 / fp4 read one way by the model's patches and Megatron: "
    "false-like text becomes None, an unknown format name is refused",
    condition=_is_mistral_large4,
)
def patch_mistral_large4_precision_format(ctx: PatchContext):
    """``fp8`` / ``fp4`` from an env-substituted override may be text such as ``false``, ``none`` or
    ``null``: this model's patches read it as not set (``precision_format_set``), while Megatron's
    ``if args.fp8:`` would take the non-empty text as a format. Such a value is set to None in the
    Megatron args and the module params, so both read the run as BF16; a format name is written back
    stripped and lower-cased (``' E4M3'`` -> ``'e4m3'``), as Megatron compares it. A text that is no known
    format (e.g. ``e4m3x``) or a true-like value is refused here, before the model is built."""
    args = ctx.extra.get("backend_args", None)
    params = getattr(ctx.extra.get("module_config", None), "params", None)
    for key in ("fp8", "fp4"):
        value = _param(ctx, key)
        normalized = normalize_precision_format(value, key)  # raises for an unknown or true-like value
        # each holder's own value is compared (not only the merged one): a blank arg beside an unset
        # or set param is written too, so Megatron's args and the module params agree
        changed = [
            t for t in (args, params) if t is not None and hasattr(t, key) and getattr(t, key) != normalized
        ]
        if not changed:
            continue
        for target in changed:
            setattr(target, key, normalized)
        what = "is not a format: set to None (off)" if normalized is None else f"set to {normalized!r}"
        log_rank_0(f"[Patch:{_PRECISION_FORMAT_PATCH_ID}] {key}={value!r} {what}")


_RESET_RUN_LAYOUT_PATCH_ID = "megatron.mistral_large4.reset_run_layout"


@register_patch(
    _RESET_RUN_LAYOUT_PATCH_ID,
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_FIRST_READ,  # before the layer-lists patch records this run's layout
    description="Mistral Large 4: forget the layout and save settings an earlier run in this process "
    "recorded for its saves",
    condition=_is_mistral_large4,
)
def patch_mistral_large4_reset_run_layout(ctx: PatchContext):
    """``_RUN_LAYOUT`` and ``_SAVE_RUN`` belong to one run: every run of this model starts with them
    unset; the layer-lists and save-layout patches set them again when its layout comes from a
    checkpoint config. A later run of another model in the same process is not reset here (patches
    are gated on this model); the save wrapper, installed once per process, checks at each save
    whether the run saving now (Megatron's live args) carries this model's ``RUN_MARK``
    (``is_mistral_large4_run``) and passes any other model's save through untouched."""
    reset_run_layout()
    _SAVE_RUN["params"] = None


@register_patch(
    _LAYER_LISTS_PATCH_ID,
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_LAYER_LISTS,  # before moe_layer_freq: first_k_dense_replace may come from the checkpoint
    description="Mistral Large 4: per-layer lists (NoPE / indexer sharing / KV sharing) from the checkpoint's "
    "config.json when post-training (stage sft or posttrain): the converter's copy beside the loaded "
    "checkpoint (load, else pretrained_checkpoint), else the local hf_path's config.json",
    condition=lambda ctx: _is_mistral_large4(ctx)
    and _is_posttrain(ctx)
    and _layout_config_file(ctx) is not None,
)
def patch_mistral_large4_layer_lists_from_checkpoint(ctx: PatchContext):
    """A checkpoint's layers decide the per-layer layout, not the preset's: a depth-reduced cut of
    the release keeps chosen layers (e.g. 0..15 with layer 15 a KV consumer of 11), so its lists
    are not the release's first entries. In a post-training run (``stage`` in ``POSTTRAIN_STAGES``:
    the run starts from the checkpoint the posttrain hook converts from ``hf_path``, or from an
    already converted ``pretrained_checkpoint`` / ``load``), the lists and ``first_k_dense_replace``
    are taken from the converter's copy of the release's ``config.json`` (``CHECKPOINT_CONFIG_NAME``)
    beside the checkpoint the run loads (``_layout_config_file``), else from the local ``hf_path``'s
    ``config.json``; ``num_layers`` may be smaller
    (the checkpoint's first layers), not larger. Pretraining keeps the preset's layout even with a
    local ``hf_path`` (e.g. for the tokenizer): it does not load that checkpoint; another stage
    keeps it too, with a warning (``warn_unknown_stage``)."""
    args = ctx.extra["backend_args"]
    params = getattr(ctx.extra.get("module_config", None), "params", None)
    # the converter's copy beside the loaded checkpoint, else the local hf_path's config.json
    cfg_file = _layout_config_file(ctx)
    with open(cfg_file) as f:
        raw = json.load(f)  # read once: the layout applied below and the save-time snapshot
    t = text_config(raw)
    n = _num_layers(args)
    try:
        hf_n = num_hidden_layers(t)
    except ValueError as e:
        raise ValueError(f"Mistral Large 4: {cfg_file}: {e}") from e
    if n > hf_n:
        raise ValueError(
            f"Mistral Large 4: num_layers {n} exceeds the checkpoint's num_hidden_layers {hf_n} ({cfg_file})"
        )
    stale = _loaded_checkpoint_without_copy(ctx)
    if stale is not None and n != hf_n:
        # the loaded checkpoint has no layout copy and hf_path is deeper than the run: hf_path's lists
        # cut to n would be the release's first entries, which a depth-cut conversion need not be
        raise ValueError(
            f"Mistral Large 4: the loaded checkpoint {stale} has no {CHECKPOINT_CONFIG_NAME} (converted before "
            f"the converter wrote it), and hf_path's {cfg_file} has num_hidden_layers {hf_n}, not num_layers {n}: "
            "its per-layer lists may not be the loaded checkpoint's. Copy the config.json of the checkpoint's "
            f"source (the cut's snapshot) to {os.path.join(stale, CHECKPOINT_CONFIG_NAME)}, or set hf_path to it"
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
        warning_rank_0(f"{_LAYER_LISTS_TAG} {cfg_file} has no {k}; " f"using the HF default {values[k][:n]}")
    if t.get("first_k_dense_replace") is not None:
        values["first_k_dense_replace"] = first_k_dense_count(t["first_k_dense_replace"])
    else:
        # the converter uses the model's default for it (DEFAULT_FIRST_K_DENSE_REPLACE): so does
        # training, rather than the preset's or the user's value
        values["first_k_dense_replace"] = DEFAULT_FIRST_K_DENSE_REPLACE
        warning_rank_0(
            f"{_LAYER_LISTS_TAG} {cfg_file} has no "
            f"first_k_dense_replace; using the default {DEFAULT_FIRST_K_DENSE_REPLACE}, as the converter does"
        )
    preset = None  # read only when a value disagrees with the checkpoint
    for k, v in values.items():
        given = _param(ctx, k)
        given_v, ckpt_v = (_comparable(x, k, n) for x in (given, v))
        if given_v is not None and given_v != ckpt_v:
            if preset is None:
                preset = _preset_values(params) or {}
            preset_v = _comparable(preset.get(k), k, n)
            if preset_v is not None and given_v == preset_v:
                # equal to the preset's: taken as the preset's (a user value equal to it cannot be
                # told apart here), so replaced, with a warning naming both values
                warning_rank_0(
                    f"{_LAYER_LISTS_TAG} {k}: {given_v} (the preset's "
                    f"value) replaced by the checkpoint's {ckpt_v} ({cfg_file}); a layout is the "
                    "checkpoint's own, set hf_path to a checkpoint with that layout to train it"
                )
            else:
                # set by the user (experiment override or CLI), not the preset's list; or the
                # model is not a Primus preset, so a user value cannot be told from a default:
                # refused either way (no silent replacement)
                raise ValueError(
                    f"Mistral Large 4: {k}={given_v} disagrees with the checkpoint's {ckpt_v} ({cfg_file}); "
                    "the layout of a checkpoint is its own: drop the override, or set hf_path to a checkpoint "
                    "with that layout"
                )
        # the run's depth: a list is written cut to num_layers (the checkpoint's first n layers),
        # so every reader of args / params sees lists of the run's length
        if isinstance(v, (list, tuple)):
            v = list(v)[:n]
        for target in (args, params):
            if target is not None:
                setattr(target, k, v)
        log_kv_rank_0(f"{_LAYER_LISTS_TAG} -{k}", f"{v}")
    # the layout of this run, for the save-time copy beside `save` (patch save_layout_config)
    _RUN_LAYOUT["cfg_file"], _RUN_LAYOUT["num_layers"] = cfg_file, n
    # a snapshot of the contents read and applied above, cut to the run's depth: a save hours later
    # does not depend on the file still being there and unchanged
    _RUN_LAYOUT["cfg"] = cut_layout_config(raw, n)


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


def _load_preset(params):
    """The run's model preset (``model``), loaded exactly as the launcher loads it: the same
    ``PresetLoader.load`` call, so the same file and the same ``extends``. None when ``model`` is
    unset or names no preset file. A path outside primus/configs raises ValueError, as the
    launcher's load does; other load errors (bad YAML, a missing ``extends`` target of an existing
    preset) are raised too."""
    model = getattr(params, "model", None)
    if is_unset(model):
        return None
    if not isinstance(model, (str, os.PathLike)):
        raise TypeError(f"Mistral Large 4: model must be a preset name or path, not {model!r}")
    # "no preset" is decided by the file's existence (as the launcher's os.path.exists), not by the
    # load's error message: a missing ``extends`` target of an existing preset then raises below
    if not os.path.exists(PresetLoader.preset_path(model, framework="megatron")):
        return None
    return PresetLoader.load(model, framework="megatron")


def _preset_values(params):
    """The model preset's own values of the per-layer keys (to tell a user override from them);
    None when ``model`` names no preset (``_load_preset``); the caller then refuses any value that
    disagrees with the checkpoint."""
    preset = _load_preset(params)
    if preset is None:
        return None
    return {k: preset.get(k) for k in PRESET_LAYER_KEYS}


def _preset_num_layers(params):
    """``num_layers`` of the run's model preset (the length of its per-layer lists); None when
    ``model`` names no preset file or the preset leaves ``num_layers`` unset. A set value that is
    not a whole number is refused (it would otherwise skip the depth check that uses it)."""
    preset = _load_preset(params)
    if preset is None:
        return None
    model = getattr(params, "model", None)
    value = preset.get("num_layers")
    if is_unset(value):
        return None
    n = whole_number(value)
    if n is None or n <= 0:
        raise ValueError(
            f"Mistral Large 4: the preset {model!r} has num_layers {value!r}, not a whole number > 0"
        )
    return n


@register_patch(
    _WARN_PRESET_LISTS_PATCH_ID,
    backend="megatron",
    phase="build_args",
    priority=PRIORITY_LAYER_LISTS,
    description="Mistral Large 4: no local checkpoint config.json (hf_path unset or not local); say that the "
    "preset's per-layer lists are used",
    condition=lambda ctx: _is_mistral_large4(ctx) and _is_posttrain(ctx) and _layout_config_file(ctx) is None,
)
def patch_mistral_large4_warn_preset_layer_lists(ctx: PatchContext):
    """A post-training run whose ``hf_path`` is unset, a Hub id or a directory without
    ``config.json``, and whose converted checkpoint has no copy of the release's ``config.json``
    (one converted before the converter wrote it): the per-layer lists cannot be read from the
    checkpoint here, so the preset's are used, with a warning. When a checkpoint is loaded and the
    run is shallower than the preset's lists (a depth-reduced cut, whose layers need not be the
    release's first ones), the preset's lists are refused instead: they could silently mismatch the
    weights."""
    stale = _loaded_checkpoint_without_copy(ctx)
    if stale is not None:
        args = ctx.extra["backend_args"]
        params = getattr(ctx.extra.get("module_config", None), "params", None)
        preset_n = _preset_num_layers(params)
        n = _num_layers(args)
        if preset_n is not None and n < preset_n:
            raise ValueError(
                f"Mistral Large 4: the loaded checkpoint {stale} has no {CHECKPOINT_CONFIG_NAME} and hf_path "
                f"{_hf_path(ctx)!r} is not a local directory with a config.json; num_layers {n} is fewer than the "
                f"preset's {preset_n} layers, so the preset's per-layer lists may not be this checkpoint's. "
                f"Copy the config.json of the checkpoint's source to {os.path.join(stale, CHECKPOINT_CONFIG_NAME)}, "
                "or set hf_path to that local directory"
            )
    warning_rank_0(
        f"[Patch:{_WARN_PRESET_LISTS_PATCH_ID}] hf_path "
        f"{_hf_path(ctx)!r} is not a local directory with a config.json and the converted checkpoint has no "
        f"{CHECKPOINT_CONFIG_NAME}; using the preset's {' / '.join(PRESET_LAYER_KEYS)}. "
        "Set hf_path to the local checkpoint directory to take them from the checkpoint."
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
    _WARN_UNKNOWN_STAGE_PATCH_ID,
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
        f"[Patch:{_WARN_UNKNOWN_STAGE_PATCH_ID}] stage {_param(ctx, 'stage')!r} is neither a "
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
    return _is_posttrain(ctx) and _loaded_checkpoint(ctx) is None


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
    n = _num_layers(args)  # parsed and checked once
    derived = moe_layer_freq_list(k, n, experts)
    k_dense = first_k_dense_count(k)
    if is_unset(k):
        # an unset (or env-substituted blank) first_k_dense_replace takes the release's value: say so
        log_kv_rank_0(
            f"{_MOE_FREQ_TAG} -first_k_dense_replace",
            f"unset: the release's {DEFAULT_FIRST_K_DENSE_REPLACE}",
        )
    given = _as_freq_list(_param(ctx, "moe_layer_freq"))
    if given is not None and given != derived:
        raise ValueError(
            f"Mistral Large 4: moe_layer_freq {given} disagrees with first_k_dense_replace="
            f"{k_dense} "
            f"({derived}); the dense / MoE layout is set by first_k_dense_replace only"
        )
    # the experts as a count, as moe_layer_freq_list parsed them (it refused a malformed value above):
    # unset, 0 and an env-substituted "0" all mean no routed experts
    n_experts = 0 if is_unset(experts) else whole_number(experts)
    if not n_experts and n > k_dense:
        # no experts builds every layer dense: a different model from the MoE release; said loudly
        warning_rank_0(
            f"{_MOE_FREQ_TAG} num_experts is {'unset' if is_unset(experts) else 0} ({experts!r}): every "
            "layer is built dense, no MoE layer (the release has 128 routed experts; set num_experts)"
        )
    if n_experts and 1 not in derived:
        # moe_layer_freq_list caps first_k_dense_replace at num_layers: every layer is dense, the
        # MoE settings build nothing (a depth-reduced run shorter than the dense prefix); the one
        # warning for it
        warning_rank_0(
            f"{_MOE_FREQ_TAG} first_k_dense_replace="
            f"{k_dense} >= num_layers={n}: every layer is dense, "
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
    ``([0]*1+[1]*3)*2``) is returned as a list; anything else raises ValueError. An unset value
    (None or blank text, ``is_unset``: an env-substituted value left empty) is None too."""
    if is_unset(value):
        return None
    if isinstance(value, str):
        # Megatron's own parser of the expression form (as minimax_m3 uses it); imported here, the
        # patch modules load before Megatron is on sys.path
        from megatron.training.arguments import moe_freq_type

        text = value.strip()
        if re.search(r"[0-9]\s+[0-9]", text):
            # whitespace between two digits ("1 0") is a missing separator, not a number "10"
            raise ValueError(
                f"Mistral Large 4: moe_layer_freq {text!r} is not 1, a list of 0 / 1, or a Megatron "
                "list expression such as ([0]*1+[1]*3) (whitespace between digits)"
            )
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
    # Primus-Turbo off (the master switch): use_turbo_deepep is not read, Megatron's own DeepEP
    # (flex dispatcher, moe_enable_deepep) is not touched
    if not is_mistral_large4_args(args) or not turbo_enabled(args) or not _flag(args, "use_turbo_deepep"):
        return False
    ep = int(getattr(args, "expert_model_parallel_size", 1) or 1)
    return _expert_tp(args) * ep == 1


@register_patch(
    _DEEPEP_PATCH_ID,
    backend="megatron",
    phase="setup",
    priority=PRIORITY_SETUP_ARG_REWRITES,  # before the before_train phase selects megatron.turbo.moe_dispatcher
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
        and turbo_enabled(args)  # Primus-Turbo off: no Turbo attention to switch
        and _flag(args, "use_turbo_attention")
        and int(getattr(args, "context_parallel_size", 1) or 1) > 1
    )


@register_patch(
    _TURBO_ATTENTION_CP_PATCH_ID,
    backend="megatron",
    phase="setup",
    priority=PRIORITY_SETUP_ARG_REWRITES,  # before the spec provider reads use_turbo_attention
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
        f"[Patch:{_TURBO_ATTENTION_CP_PATCH_ID}] -use_turbo_attention",
        f"False (context_parallel_size {args.context_parallel_size} > 1: TE core attention)",
    )


def _turbo_kernels_in_deterministic_mode(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    # gated on args.model_type (is_mistral_large4_args)
    return (
        is_mistral_large4_args(args)
        and turbo_enabled(args)  # Primus-Turbo off: no Turbo kernels to switch
        and _flag(args, "deterministic_mode")
        and (_flag(args, "use_turbo_attention") or _flag(args, "use_turbo_rms_norm"))
    )


@register_patch(
    _TURBO_DETERMINISTIC_PATCH_ID,
    backend="megatron",
    phase="setup",
    priority=PRIORITY_SETUP_ARG_REWRITES,  # before the spec provider reads use_turbo_attention and megatron.turbo.rms_norm runs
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
                f"[Patch:{_TURBO_DETERMINISTIC_PATCH_ID}] -{key}",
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


# the malformed save_interval values _saves_checkpoint has warned about in this process
_SAVE_INTERVAL_WARNED = set()


def _saves_checkpoint(args) -> bool:
    """Whether the run can write a checkpoint: ``save`` set, and either a positive ``save_interval``
    or the final save (not ``disable_last_saving``). A malformed ``save_interval`` counts as saving,
    with a warning (Megatron's parser refuses it later with its own error). A malformed boolean
    (``disable_last_saving``) raises ValueError naming the key, as every flag of these patch
    conditions does (``config_flag``): a typo must not silently pick a path."""
    if is_unset(getattr(args, "save", None)):
        return False
    interval = getattr(args, "save_interval", None)
    if is_unset(interval):
        periodic = False
    else:
        k = whole_number(interval)
        if k is None:
            # this runs inside patch conditions, which return bools: a malformed value is not raised
            # here (Megatron's argument parser types save_interval as an int and refuses it), it is
            # read as "may save", the safe side for the checks that use it
            # several conditions read it: one warning per value (keyed by repr: a list or dict
            # value is not hashable, and this must not raise)
            if repr(interval) not in _SAVE_INTERVAL_WARNED:
                _SAVE_INTERVAL_WARNED.add(repr(interval))
                warning_rank_0(
                    f"Mistral Large 4: save_interval {interval!r} is not a whole number; taken as saving checkpoints"
                )
            return True
        periodic = k > 0
    return periodic or not _flag(args, "disable_last_saving")


def _turbo_grouped_gemm_unusable_reason(args):
    """The one reason (text) Primus-Turbo's grouped linear cannot run this Mistral Large 4 run's
    experts, None when it can (or the run is another model's, or does not use it)."""
    if (
        not is_mistral_large4_args(args)
        or not _flag(args, "use_turbo_grouped_gemm")
        or not _flag(args, "moe_grouped_gemm")
    ):
        # the grouped linear is built only with both flags on: nothing to fall back from otherwise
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
    raw_format = getattr(args, "ckpt_format", None)
    # normalised as the other env-substituted values here (stage, fp8_recipe): ' Torch' is torch
    ckpt_format = "torch_dist" if is_unset(raw_format) else str(raw_format).strip().lower()
    # a save directory is written whatever it holds; a load / pretrained_checkpoint only counts when
    # it holds a Megatron checkpoint (the "resume if it exists" setup names an empty directory)
    uses_ckpt = bool(
        _saves_checkpoint(args)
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
    phase="setup",
    priority=PRIORITY_SETUP_ARG_REWRITES,  # before the model specs read use_turbo_grouped_gemm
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


_FP8_BLOCKWISE_TE_CHECK_PATCH_ID = "megatron.mistral_large4.fp8_blockwise_te_check"


def _blockwise_fp8_dense_linears_on_te(ctx: PatchContext) -> bool:
    """A Mistral Large 4 run whose dense linears (attention projections, dense and shared-expert
    MLPs) would run blockwise FP8 on Transformer Engine: ``fp8`` set with ``fp8_recipe:
    blockwise``, every linear in FP8 (not ``fp8_experts_only``), and the dense linears not on
    Primus-Turbo's blockwise FP8 GEMM (``use_turbo_gemm`` off, Primus-Turbo not enabled /
    installed, or TP > 1, where that GEMM does not apply)."""
    args = get_args(ctx)
    return (
        is_mistral_large4_args(args)
        and precision_format_set(getattr(args, "fp8", None), "fp8")
        and str(getattr(args, "fp8_recipe", "") or "").strip().lower() == "blockwise"
        and not _flag(args, "fp8_experts_only")
        and not (
            turbo_enabled(args)
            and _flag(args, "use_turbo_gemm")
            and int(getattr(args, "tensor_model_parallel_size", 1) or 1) == 1
        )
    )


@register_patch(
    _FP8_BLOCKWISE_TE_CHECK_PATCH_ID,
    backend="megatron",
    phase="setup",
    priority=PRIORITY_SETUP_ARG_REWRITES,  # before the layer specs read use_turbo_gemm
    description="Mistral Large 4: warn when blockwise FP8 dense linears run on Transformer Engine",
    condition=_blockwise_fp8_dense_linears_on_te,
)
def patch_mistral_large4_fp8_blockwise_te_check(ctx: PatchContext):
    """``use_turbo_gemm`` is the user's switch and is never changed here. Transformer Engine
    builds for gfx950 (MI355X) may lack a blockwise FP8 GEMM (TE then reports
    "kittens_blockwise_fp8_gemm: not implemented for this GPU arch"), so a blockwise run with the
    dense linears on TE gets a warning that names the fix: ``use_turbo_gemm: true`` (Primus-Turbo's
    FP8 GEMM, which needs TP 1; the one-node ``*-sft-reduced.yaml`` examples set it), or
    ``fp8_recipe: tensorwise``, or ``fp8_experts_only: true``. A TE built with that kernel runs as
    configured."""
    args = get_args(ctx)
    tp = int(getattr(args, "tensor_model_parallel_size", 1) or 1)
    if tp != 1:
        fix = (
            "Primus-Turbo's dense linears need TP 1, so use fp8_recipe: tensorwise or fp8_experts_only: true"
        )
    elif not turbo_enabled(args):
        fix = (
            "enable Primus-Turbo (enable_primus_turbo: true, primus_turbo installed) with use_turbo_gemm: true, "
            "or use fp8_recipe: tensorwise or fp8_experts_only: true"
        )
    else:
        fix = "set use_turbo_gemm: true (Primus-Turbo's FP8 GEMM)"
    warning_rank_0(
        f"[Patch:{_FP8_BLOCKWISE_TE_CHECK_PATCH_ID}] fp8_recipe blockwise with the dense linears on Transformer Engine "
        f"(use_turbo_gemm {getattr(args, 'use_turbo_gemm', None)!r}, enable_primus_turbo "
        f"{getattr(args, 'enable_primus_turbo', None)!r}, TP {tp}): TE's blockwise FP8 GEMM may have no kernel for this GPU "
        f"(none on gfx950 / MI355X in the tested image; a later failure reads 'kittens_blockwise_fp8_gemm: "
        f"not implemented for this GPU arch'); {fix}"
    )


def _on_rocm() -> bool:
    """A ROCm build of PyTorch (hipBLASLt behind TE's GEMMs)."""
    return getattr(torch.version, "hip", None) is not None


def _experts_on_te_gemms(ctx: PatchContext) -> bool:
    """A Mistral Large 4 run (args.model_type) on ROCm with routed experts (``num_experts`` > 0) that are
    not on Primus-Turbo's grouped GEMM (``experts_on_turbo_grouped_gemm``, the layer specs'
    rule). A run without routed experts, or whose ``moe_layer_freq`` list builds no MoE layer (a
    dense-only depth cut), has no expert GEMMs to protect."""
    args = get_args(ctx)
    if not is_mistral_large4_args(args) or not _on_rocm():
        # the workspace floor is for hipBLASLt's split-K error 6; CUDA runs are not touched (as
        # GLM-5.3's workspace patch)
        return False
    experts = getattr(args, "num_experts", None)
    # parsed as a count, as the layout helpers do (an env-substituted "0" is no experts, not a
    # truthy string); a malformed value is left to the model config's error and counted as experts
    if is_unset(experts) or whole_number(experts) == 0:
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
    description=f"Mistral Large 4: enlarge TE's GEMM workspace to at least {TE_GEMM_WORKSPACE_MIB} MiB (or a "
    f"larger {ENV_VAR}) when the experts run on TE GEMMs (not on Primus-Turbo's grouped GEMM)",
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

    * This patch applies the size itself, whether or not the base patch
      ``megatron.te.hipblaslt_gemm_workspace`` runs: ``PRIMUS_TE_GEMM_WORKSPACE_MIB`` when the user
      sets it, else ``TE_GEMM_WORKSPACE_MIB`` (the model's default). A user value is honoured as
      given; one below ``TE_GEMM_WORKSPACE_MIB`` is warned about, since these GEMMs failed with
      hipBLASLt error 6 below it (measured on gfx950).

    Every request goes through the base patch's grow-only rule: a value at or below the current
    workspace changes nothing."""
    if _flag(
        get_args(ctx), "moe_grouped_gemm"
    ):  # here: experts not on Primus-Turbo's grouped GEMM (TE grouped GEMM)
        warning_rank_0(
            f"[Patch:{_TE_WS_PATCH_ID}] TE grouped GEMM experts "
            "(moe_grouped_gemm without Primus-Turbo's grouped GEMM) are not tested for Mistral Large 4 on ROCm "
            "(hipBLASLt error 6 with TE's default workspace); use_turbo_grouped_gemm, or moe_grouped_gemm "
            "false (SequentialMLP), are the tested paths"
        )
    # this patch reads the variable itself, as it also runs when the base patch is left out of
    # PRIMUS_PATCHES: a value <= 0 turns this resize off too; a malformed one is warned about
    state, requested = parse_workspace_mib(ENV_VAR)
    if state == "off":
        log_rank_0(
            f"[Patch:{_TE_WS_PATCH_ID}] {ENV_VAR}={os.environ.get(ENV_VAR, '').strip()!r}: TE's GEMM workspace "
            "is not resized"
        )
        return
    # the user's value when set, else the model's default; resizes only grow
    mib = TE_GEMM_WORKSPACE_MIB if requested is None else requested
    if requested is not None and requested < TE_GEMM_WORKSPACE_MIB:
        warning_rank_0(
            f"[Patch:{_TE_WS_PATCH_ID}] {ENV_VAR}={requested} is below the {TE_GEMM_WORKSPACE_MIB} MiB "
            "this model's TE expert GEMMs needed (hipBLASLt error 6 below it, measured on gfx950); "
            f"{requested} MiB is applied as asked"
        )
    source = f"{_TE_WS_PATCH_ID} (experts on TE GEMMs)"
    te_gemm = te_gemm_module(source)
    if te_gemm is not None:
        enlarge_te_gemm_workspace(te_gemm, mib, source, _TE_WS_PATCH_ID)
