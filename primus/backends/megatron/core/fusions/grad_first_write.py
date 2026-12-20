###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus-side writers of ``main_grad`` under Primus-Turbo's gradient-buffer ownership contract.

``patches/turbo/grad_buffer_ownership_patches.py`` (``PRIMUS_TURBO_GRAD_OWNERSHIP=1``) leaves a ``main_grad`` slice
uncleared when its producer replaced it on the first write of the previous step
(``primus_turbo.pytorch.core.grad_ownership``), and fails before the reduction if a slice it left was not replaced.

* A writer that can replace a slice (the grouped hook accumulate, ``grouped_grad_accum.py``) asks :func:`due` before
  its write and calls :func:`record` once it has stored: the slice then stays uncleared in the next step.
* A writer that only adds (Megatron's ``add_`` in the DDP hook, the row-wise embedding gradient) calls
  :func:`clear_if_left` first: a slice whose writer changed between two steps is cleared there instead of being
  added onto the previous step's values, and is no first-write slice any more.
* Every addition that no producer records is reported with :func:`note_added`: by the DDP hook for the ones it
  does not make itself (it runs once per micro-batch for every parameter, also behind a fused writer), by the
  row-wise embedding gradient, and by the grouped hook accumulate for a first pass of its own that only adds.
  Such a slice is no longer due in this step, so a later pass adds to it instead of replacing what is already
  there, and it is not cleared any more either.

Everything here is a no-op (never due, nothing left) until :func:`enable` succeeds, and without the consumer patch:
Primus-Turbo then never reports a first write as due.
"""

from __future__ import annotations

import torch

__all__ = ["clear_if_left", "due", "enable", "enabled", "note_added", "note_left", "record", "start_step"]

_ownership = None  # primus_turbo.pytorch.core.grad_ownership once enabled
# the slices the consumer left uncleared in the current step: (data_ptr, numel, dtype), as the producers log them
_left = set()
# the slices that got an addition in the current step from a writer that does not record it
_added = set()


def enable() -> bool:
    """Turn the Primus-side writers on; False (and off) without a Primus-Turbo whose ownership log has first-write
    producers."""
    global _ownership
    try:
        from primus_turbo.pytorch.core import grad_ownership
    except Exception:  # noqa: BLE001 - no Primus-Turbo, or one that does not import here
        return False
    if not all(hasattr(grad_ownership, name) for name in ("first_write_due", "first_write_slices")):
        return False
    _ownership = grad_ownership
    return True


def enabled() -> bool:
    return _ownership is not None


def start_step() -> None:
    """The consumer starts a step: nothing is left uncleared or added to yet."""
    _left.clear()
    _added.clear()


def note_left(keys) -> None:
    """The consumer left these slices uncleared in the current step."""
    _left.update(keys)


def _key(main_grad: torch.Tensor):
    return (main_grad.data_ptr(), main_grad.numel(), main_grad.dtype)


def note_added(main_grad: torch.Tensor) -> None:
    """``main_grad`` got (or is about to get) an addition that no producer records: not due any more."""
    if _ownership is not None:
        _added.add(_key(main_grad))


def due(main_grad: torch.Tensor) -> bool:
    """Whether the next write of ``main_grad`` is the step's first one under a running consumer: a writer that
    replaces the slice may then store without reading it, and calls :func:`record`."""
    return _ownership is not None and _ownership.first_write_due(main_grad) and _key(main_grad) not in _added


def record(main_grad: torch.Tensor) -> None:
    """``main_grad`` was replaced by the step's first write; the later ones accumulate."""
    _ownership.record_overwrite(main_grad, first_write=True)


def clear_if_left(main_grad: torch.Tensor) -> None:
    """Before a write that only adds: clear ``main_grad`` when the consumer left it uncleared and nothing has
    replaced it or been added to it in this step (clearing after an unrecorded addition would drop it: the
    slice stays unrecorded, and the consumer's check stops the step). Recorded as a plain overwrite, not a first
    write: in a step of several micro-batches the consumer clears the slice itself again (with one per step it
    stays left, and is cleared here)."""
    if _ownership is None or not _left:
        return
    key = _key(main_grad)
    if key in _left and key not in _added and _ownership.first_write_due(main_grad):
        main_grad.zero_()
        _ownership.record_overwrite(main_grad)
