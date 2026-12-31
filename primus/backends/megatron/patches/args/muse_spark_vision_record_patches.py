###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark: the vision tower's sizes from the converted checkpoint.

The native converter, run with the vision tower (``convert(vision=True)``, which the posttrain
hook runs when the fine-tune sets ``muse_spark_vision: true``), builds the tower from the
checkpoint's own ``vision_config`` and writes those sizes next to the checkpoint
(``<checkpoint>/muse_spark_vision.json``, ``vision_fields.write_vision_record``). The
training build has no HF config, so this patch reads that record from the checkpoint
Megatron loads, and only from it (Megatron's order: ``load`` when it holds a checkpoint, a
resume; else ``pretrained_checkpoint``, a fine-tune's start). A record in a directory that
is not loaded is ignored. The tower is then built with the checkpoint's sizes.

* Megatron's order is mirrored: ``load`` when it holds a checkpoint (its tracker file),
  else ``pretrained_checkpoint`` when it holds one. A ``pretrained_checkpoint`` without a
  tracker is refused here (Megatron's own load would stop with FileNotFoundError later).
  ``finetune``, ``no_load_*`` and ``ckpt_step`` do not change which directory is read
  (they change only what is restored from it).
* The loaded checkpoint without a record (also a resume whose ``load`` has none; the record of
  ``pretrained_checkpoint`` is then not read, Megatron does not load it), and no explicit
  ``muse_spark_vision_fields``: refused up front, naming that directory and the remedy
  (``muse_spark_vision_fields``, or the converted directory's record), instead of building the
  released sizes and failing later inside the checkpoint load.
* The recorded placeholder ids (image / video / audio, the converter's from the HF config) set
  the run's ``muse_spark_*_token_id``, so training merges image features where the
  checkpoint expects them.
* No checkpoint at all: refused. The frozen tower is never trained, so a run without
  converted vision weights would only carry random ones (and save them as ``vision.*``).
  The exception is ``mock_data: true`` (a benchmark on synthetic data): the tower is built
  from ``muse_spark_vision_fields``, else the released sizes, with its random init (a warning
  says so).
* An explicit ``muse_spark_vision_fields`` (a dict, or its JSON text; any set value, also
  ``{}``, is checked by ``check_vision_fields``: a ValueError naming the key) must build the
  same tower as the loaded checkpoint's record, both cut to ``muse_spark_vision_num_layers``;
  then the record is used. A mismatch raises ValueError naming the keys that differ. Against
  a checkpoint without a record it describes that checkpoint, is kept (with a warning), and is
  what the patch records in ``save``.

The record is the converter's (one file, written beside the converted checkpoint before its
tracker). Megatron's own saves do not carry it, so when the loaded checkpoint has a record the
patch copies that record (or the explicit fields that described a checkpoint without one) into
``save`` (:func:`carry_record_to_save`): a later resume from the run's own saves (``load`` =
``save``) then builds the same tower. Only local rank 0 of each node writes it (atomic; the
nodes write the same record). A ``save`` with another tower's record is refused when it holds
checkpoints and rewritten when it holds none (a run that stopped before its first save); a
``save`` that holds checkpoints without a record is refused (the record would relabel them).
"""

import os

from primus.backends.megatron.checkpoint.native_convert_common import TRACKER_FILENAME
from primus.backends.megatron.core.models.muse_spark.model_types import (
    bool_flag,
    fail_fast,
    is_muse_spark_model_type,
    merged_args_of,
)
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    VISION_RECORD,
    check_vision_fields,
    cut_vision_fields,
    parse_vision_num_layers,
    read_record_placeholder_ids,
    read_vision_record,
    same_vision_sizes,
)
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    vision_differences as field_differences,
)
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    vision_fields_set,
    write_vision_record,
)
from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_PATCH = "megatron.args.muse_spark_vision_record"
_TAG = "[Patch:megatron.args.muse_spark_vision_record]"


def _has_checkpoint(directory) -> bool:
    """Whether ``directory`` holds a Megatron checkpoint (its tracker file), as Megatron's
    ``checkpoint_exists`` decides before it falls back to ``pretrained_checkpoint``."""
    return bool(directory) and os.path.isfile(os.path.join(str(directory), TRACKER_FILENAME))


def loaded_checkpoint_dir(args):
    """The directory Megatron loads (``checkpointing.load_checkpoint``): ``load`` when it
    holds a checkpoint (a resume), else ``pretrained_checkpoint`` when it holds one (a
    fine-tune's start), else None (nothing is loaded). A ``pretrained_checkpoint`` that is
    set but holds no checkpoint raises ValueError, as Megatron's load would (later, with
    FileNotFoundError)."""
    load = getattr(args, "load", None)
    if _has_checkpoint(load):
        return load
    pretrained = getattr(args, "pretrained_checkpoint", None) or None
    if pretrained and not _has_checkpoint(pretrained):
        raise ValueError(
            f"{_TAG} pretrained_checkpoint={pretrained!r} holds no Megatron checkpoint (no "
            f"{TRACKER_FILENAME}), and load={load!r} holds none either: nothing to load"
        )
    return pretrained


def vision_differences(a: dict, b: dict) -> str:
    """The tower keys whose values differ between two field dicts, as ``key: a vs b``
    (``vision_fields.vision_differences``, the rule ``same_vision_sizes`` applies)."""
    return ", ".join(f"{k}: {x!r} vs {y!r}" for k, x, y in field_differences(a, b))


def _same_dir(a, b) -> bool:
    """Whether paths ``a`` and ``b`` name the same directory (symlinks and aliases resolved)."""
    try:
        return os.path.samefile(str(a), str(b))
    except OSError:  # one of them does not exist (yet)
        return os.path.realpath(str(a)) == os.path.realpath(str(b))


def _local_rank() -> int:
    """This process's rank on its node (``LOCAL_RANK``, 0 when unset)."""
    return int(os.environ.get("LOCAL_RANK", "0") or 0)


def explicit_vision_fields(args):
    """``muse_spark_vision_fields`` as set by the user, or None when unset (None or a blank
    string). Any other value, also a falsy one such as ``{}``, is returned to be checked."""
    value = getattr(args, "muse_spark_vision_fields", None)
    return value if vision_fields_set(value) else None


@register_patch(
    _PATCH,
    backend="megatron",
    phase="build_args",
    condition=is_muse_spark_model_type,
    description="Muse Spark: build the vision tower with the sizes recorded in the converted checkpoint",
)
@fail_fast(_PATCH)
def patch_muse_spark_vision_record(ctx: PatchContext):
    # muse_spark_vision* are Primus-only keys: during build_args they are in
    # module_config.params, not in backend_args (merged only after this phase)
    args = merged_args_of(ctx)
    if not bool_flag(getattr(args, "muse_spark_vision", None), "muse_spark_vision", False):
        return
    loaded = loaded_checkpoint_dir(args)
    if loaded is None and bool_flag(getattr(args, "mock_data", None), "mock_data", False):
        # a benchmark on synthetic data: no weights to load, the tower keeps its random init
        # (the explicit fields, else the released sizes, as the config resolves them)
        warning_rank_0(
            f"{_TAG} mock_data: this run loads no checkpoint, the vision tower runs with RANDOM "
            "weights (a benchmark on synthetic data; never a fine-tune)"
        )
        return
    if loaded is None:
        raise ValueError(
            f"{_TAG} muse_spark_vision builds the frozen vision tower, but this run loads no checkpoint "
            "(load / pretrained_checkpoint): its weights would stay random and be saved as vision.*. "
            "Start from a checkpoint converted with the tower, or set muse_spark_vision: false"
        )
    # only the record of the checkpoint Megatron loads (never pretrained_checkpoint's on a resume)
    record = read_vision_record(loaded)
    explicit = explicit_vision_fields(args)
    if explicit is not None:
        fields = check_vision_fields(explicit, "muse_spark_vision_fields")
        if record is not None:
            # compared as built: both cut to muse_spark_vision_num_layers (the converter
            # records the sizes it built, a cut tower's included)
            cut = getattr(args, "muse_spark_vision_num_layers", None)
            built, recorded = cut_vision_fields(fields, cut), cut_vision_fields(record, cut)
            if not same_vision_sizes(recorded, built):
                raise ValueError(
                    f"{_TAG} muse_spark_vision_fields (after muse_spark_vision_num_layers) differ from "
                    f"{loaded}/{VISION_RECORD}, the checkpoint this run loads "
                    f"(override vs record: {vision_differences(built, recorded)}): drop the override"
                )
            # checked: the record is used, as without the override
            fields, where = record, loaded
        else:
            where = "muse_spark_vision_fields"
            # the explicit fields are how a checkpoint without a record (converted elsewhere)
            # is described: kept, but they cannot be checked here
            warning_rank_0(
                f"{_TAG} {loaded} has no {VISION_RECORD}: muse_spark_vision_fields describe it and "
                "cannot be checked; a mismatch shows as a shape error when the checkpoint loads"
            )
    elif record is not None:
        fields, where = record, loaded
    else:
        # refused up front: the released sizes would only fail later, inside the checkpoint
        # load, with a shape or missing-key error far from the cause
        raise ValueError(
            f"{_TAG} {loaded}, the checkpoint this run loads, has no {VISION_RECORD}: the vision "
            "tower's sizes are not known. Set muse_spark_vision_fields to the tower it holds, or "
            f"copy the converted directory's {VISION_RECORD} next to the checkpoint (Megatron's own "
            "saves do not carry it)"
        )
    args.muse_spark_vision_fields = fields
    cut = getattr(args, "muse_spark_vision_num_layers", None)
    built = cut_vision_fields(fields, parse_vision_num_layers(cut))["num_layers"]
    log_rank_0(
        f"{_TAG} vision tower sizes from {where}: {fields['num_layers']} layers"
        + (
            ""
            if built == fields["num_layers"]
            else f" (built: the first {built}, muse_spark_vision_num_layers)"
        )
        + f", hidden {fields['hidden_size']}"
    )
    ids = read_record_placeholder_ids(loaded) if record is not None else None
    for name, value in (ids or {}).items():
        if getattr(args, name, None) != value:
            # the checkpoint's ids decide where image features merge: they win, said loudly
            warning_rank_0(
                f"{_TAG} {name}={getattr(args, name, None)!r} is replaced by {value} from "
                f"{loaded}/{VISION_RECORD} (the checkpoint's placeholder id)"
            )
        setattr(args, name, value)
    # the record, or the explicit fields that describe a checkpoint without one, into save, as
    # this run builds the tower (cut to muse_spark_vision_num_layers): a resume from save then
    # builds the same depth
    carry_record_to_save(args, loaded, cut_vision_fields(fields, parse_vision_num_layers(cut)), ids)


def carry_record_to_save(args, loaded, record, placeholder_ids=None):
    """Write the tower this run builds (the loaded checkpoint's record, or the explicit
    ``muse_spark_vision_fields`` that describe a checkpoint without one) and its placeholder ids
    into ``save``, so a resume from the run's own saves (which Megatron writes without it)
    builds the same tower. Every rank checks ``save``; only local rank 0 of each node writes
    (atomic, ``write_vision_record``). A ``save`` with the same record is left as it is; one
    with another tower's record is refused when it holds checkpoints (they are that tower's) and
    rewritten when it holds none; a ``save`` that holds checkpoints without a record is refused:
    the record would relabel checkpoints it was not read from."""
    save = getattr(args, "save", None)
    if not save or _same_dir(save, loaded):
        return
    existing = read_vision_record(save) if os.path.isdir(str(save)) else None
    if existing is not None and not same_vision_sizes(existing, record) and not _has_checkpoint(save):
        existing = None  # a record without checkpoints (a run that stopped before saving): rewritten
    if existing is not None:
        if not same_vision_sizes(existing, record):
            raise ValueError(
                f"{_TAG} {save}/{VISION_RECORD} records another vision tower than {loaded}, the "
                f"checkpoint this run loads (save vs loaded: {vision_differences(existing, record)}): "
                "use another save directory"
            )
        # the same tower: its placeholder ids must match too (they decide where image features
        # merge); a record without ids, or a save without checkpoints, gets this run's
        saved_ids = read_record_placeholder_ids(save)
        if not placeholder_ids or saved_ids == dict(placeholder_ids):
            return
        if saved_ids is None and _has_checkpoint(save):
            # never rewritten over checkpoints: they were saved under that record
            warning_rank_0(
                f"{_TAG} {save}/{VISION_RECORD} has no placeholder ids and save holds checkpoints: "
                f"left as it is (a resume from it uses the run's muse_spark_*_token_id)"
            )
            return
        if _has_checkpoint(save):
            raise ValueError(
                f"{_TAG} {save}/{VISION_RECORD} records other placeholder ids than {loaded}, the "
                f"checkpoint this run loads (save {saved_ids} vs loaded {dict(placeholder_ids)}): "
                "use another save directory"
            )
    if existing is None and _has_checkpoint(save):
        raise ValueError(
            f"{_TAG} save={save!r} already holds checkpoints without {VISION_RECORD}: the tower "
            f"of {loaded} cannot be recorded there (it would relabel those checkpoints), and a resume "
            "from it would not know the tower's sizes. Use another save directory"
        )
    if _local_rank() != 0:
        return
    try:
        os.makedirs(str(save), exist_ok=True)
        write_vision_record(save, record, placeholder_ids)
    except OSError as e:
        warning_rank_0(
            f"{_TAG} could not copy {VISION_RECORD} from {loaded} into save={save!r} ({e}): a resume "
            "from this run's saves then needs muse_spark_vision_fields, or the record copied by hand"
        )
