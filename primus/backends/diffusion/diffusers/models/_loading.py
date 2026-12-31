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


def load_pretrained_strict(model_cls, path, *, subfolder=None, **kwargs):
    """``model_cls.from_pretrained(path, subfolder=subfolder, **kwargs)`` that raises ``ValueError`` when the
    checkpoint and the model do not have the same keys.

    Stock diffusers only warns. A key the checkpoint lacks leaves that parameter on the meta device (the run then
    fails at the first device move with "Cannot copy out of meta tensor"), and a key the model does not have is
    dropped, so the run trains on weights other than the ones that were asked for. Both are refused here, with the
    key names, before any step. A shape mismatch is refused by diffusers itself.

    Logs the tensor count and the (zero) missing/unexpected counts on rank 0 when the load is clean.
    """
    model, info = model_cls.from_pretrained(path, subfolder=subfolder, output_loading_info=True, **kwargs)
    missing = set(info.get("missing_keys") or ())
    unexpected = set(info.get("unexpected_keys") or ())
    where = f"{path}" + (f" (subfolder {subfolder!r})" if subfolder else "")
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"{len(missing)} key(s) the model has and the checkpoint lacks: {_names(missing)}")
        if unexpected:
            parts.append(
                f"{len(unexpected)} key(s) the checkpoint has and the model lacks: {_names(unexpected)}"
            )
        raise ValueError(
            f"the checkpoint at {where} does not match {model_cls.__name__}: " + "; ".join(parts) + ". "
            "Training would start from uninitialised or dropped weights. Check load_from_pretrained_path and "
            "subfolder (a transformer checkpoint of this model, saved by diffusers or by Primus)."
        )
    log_rank_0(
        f"[diffusers] loaded {len(model.state_dict())} tensors into {model_cls.__name__} from {where}: "
        "0 missing, 0 unexpected"
    )
    return model
