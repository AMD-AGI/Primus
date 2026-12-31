###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``from_pretrained`` that refuses a checkpoint whose keys do not match the model."""

from __future__ import annotations

from primus.core.utils.module_utils import log_rank_0

#: how many key names an error message lists per kind before it says "and N more"
_SHOWN = 8


def _names(keys) -> str:
    keys = sorted(keys)
    shown = ", ".join(repr(k) for k in keys[:_SHOWN])
    return shown + (f", and {len(keys) - _SHOWN} more" if len(keys) > _SHOWN else "")


def load_pretrained_strict(
    model_cls, path, *, subfolder=None, tolerate_missing=None, tolerate_unexpected=None, **kwargs
):
    """``model_cls.from_pretrained(path, subfolder=subfolder, **kwargs)`` that raises ``ValueError`` when the
    checkpoint and the model do not have the same keys.

    ``tolerate_missing`` / ``tolerate_unexpected``: a predicate on a key name. A missing or unexpected key it accepts is
    not an error, because the caller restores that part of the model another way (a token-choice Nucleus-Image export:
    its router bias and, without a shared expert, the shared-expert keys). Every other key still has to match.

    Stock diffusers only warns. A key the checkpoint lacks leaves that parameter on the meta device (the run then
    fails at the first device move with "Cannot copy out of meta tensor"), and a key the model does not have is
    dropped, so the run trains on weights other than the ones that were asked for. Both are refused here, with the
    key names, before any step. A shape mismatch is refused by diffusers itself, unless a caller passes
    ``ignore_mismatched_sizes=True``: diffusers then keeps the model's initial value for that key and lists it in
    ``mismatched_keys``, which is refused here as well.

    A sharded checkpoint is checked against its index, not its shards: diffusers takes the key lists from the index
    and skips a tensor that its shard does not hold, so the parameter stays on the meta device and the lists show
    nothing. The model is therefore also checked for tensors left on the meta device, and one is refused by name.

    Logs the tensor count and the (zero) missing/unexpected counts on rank 0 when the load is clean.
    """
    model, info = model_cls.from_pretrained(path, subfolder=subfolder, output_loading_info=True, **kwargs)
    missing = set(info.get("missing_keys") or ())
    unexpected = set(info.get("unexpected_keys") or ())
    tolerated_missing = {k for k in missing if tolerate_missing is not None and tolerate_missing(k)}
    tolerated_unexpected = {
        k for k in unexpected if tolerate_unexpected is not None and tolerate_unexpected(k)
    }
    missing, unexpected = missing - tolerated_missing, unexpected - tolerated_unexpected
    mismatched = {entry[0]: entry[1:] for entry in info.get("mismatched_keys") or ()}
    where = f"{path}" + (f" (subfolder {subfolder!r})" if subfolder else "")
    if missing or unexpected or mismatched:
        parts = []
        if mismatched:
            parts.append(
                f"{len(mismatched)} key(s) whose shape differs (a caller passed ignore_mismatched_sizes, which "
                f"keeps the model's initial value for them): {_names(mismatched)}"
            )
        if missing:
            parts.append(f"{len(missing)} key(s) the model has and the checkpoint lacks: {_names(missing)}")
        if unexpected:
            parts.append(
                f"{len(unexpected)} key(s) the checkpoint has and the model lacks: {_names(unexpected)}"
            )
        raise ValueError(
            f"the checkpoint at {where} does not match {model_cls.__name__}: " + "; ".join(parts) + ". "
            "The model would run with uninitialised or dropped weights. Check the checkpoint path "
            "(load_from_pretrained_path; model_path for the generate CLI) and subfolder (a transformer "
            "checkpoint of this model, saved by diffusers or by Primus)."
        )
    on_meta = [
        name
        for name, tensor in model.state_dict().items()
        if tensor.is_meta and name not in tolerated_missing
    ]
    if on_meta:
        raise ValueError(
            f"the checkpoint at {where} does not match {model_cls.__name__}: {len(on_meta)} tensor(s) left on the "
            "meta device after loading, which no checkpoint file supplied (a sharded checkpoint whose index lists "
            f"a tensor that its shard lacks): {_names(on_meta)}. The model would run with uninitialised weights. "
            "Check that every shard file named in the index is complete."
        )
    left_over = (
        f" ({len(tolerated_missing)} missing and {len(tolerated_unexpected)} unexpected key(s) the caller restores)"
        if tolerated_missing or tolerated_unexpected
        else ""
    )
    log_rank_0(
        f"[diffusers] loaded {len(model.state_dict())} tensors into {model_cls.__name__} from {where}: "
        f"0 missing, 0 unexpected{left_over}"
    )
    return model
