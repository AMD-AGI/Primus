###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Skip the all-to-all dispatcher's D2H event wait when nothing was copied to the host
====================================================================================

``MoEAlltoAllTokenDispatcher`` copies routing metadata to the host on a side stream at ``cuda_dtoh_point`` and
waits for those copies (``d2h_event.synchronize()``) at ``cuda_sync_point``. With EP = TP = 1, dropless routing, the
fused permute and PrimusTurbo's grouped GEMM consuming ``tokens_per_expert`` on the device
(``megatron.moe_alltoall_dtoh_turbo_grouped_gemm``), the D2H point copies nothing, yet the wait still blocks the
host once per MoE layer until the GPU has run everything launched before it. The host then cannot queue work ahead
of the GPU, and the launch time of the kernels after each wait becomes GPU idle time.

This patch wraps the installed ``_maybe_dtoh_and_synchronize``. At the D2H point it compares the dispatcher's
attributes before and after the call: the D2H point copied nothing when every attribute is the object it was (the
event it records aside), no tensor among them was written in place, and ``tokens_per_expert`` comes back as the
object that went in. The next sync point skips ``d2h_event.synchronize()`` only then, and only once: a D2H point
that copied and has not been waited for, or a sync point without a D2H point before it, keeps the wait. So does any
copy -- EP or TP > 1, token dropping, router padding, an unfused permute, ``tokens_per_expert`` on the host. No
tensor or kernel changes.

The comparison sees what the D2H point leaves on the dispatcher, which is how Megatron's method and the one Primus
installs for PrimusTurbo's grouped GEMM copy; ``test_moe_skip_idle_dtoh_sync.py`` runs both for every copy they
make. A copy that leaves no such trace (into a container that is mutated in place, a numpy buffer, a module
global) is not seen.

Opt-in (default off):

    moe_skip_idle_dtoh_sync: true
"""

from __future__ import annotations

import torch

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.moe_alltoall_skip_idle_dtoh_sync"
_MISSING = object()
_EVENT = "d2h_event"  # the D2H point records a new one in every dispatch
# Set at a D2H point (did it, or an earlier one not yet waited for, copy?) and consumed by the next sync point.
_COPIES = "_primus_dtoh_host_copies"


def _enabled(ctx: PatchContext) -> bool:
    return bool(getattr(get_args(ctx), "moe_skip_idle_dtoh_sync", False))


def _version(x):
    """The in-place version counter of a tensor, None for anything else. A tensor without one (inference
    mode) gets a value that equals nothing, so it counts as written."""
    if not isinstance(x, torch.Tensor):
        return None
    try:
        return x._version
    except RuntimeError:
        return object()


def snapshot(dispatcher) -> dict:
    """Every attribute of the dispatcher with its in-place version, for ``copied_to_host``."""
    return {name: (value, _version(value)) for name, value in vars(dispatcher).items()}


def copied_to_host(before: dict, after: dict) -> bool:
    """Whether the D2H point may have copied to the host: ``before`` is the ``snapshot`` taken before it, ``after``
    the dispatcher's ``vars`` after it. Any attribute that is new, is another object than before or is a tensor
    written in place counts; only the event the D2H point records may change."""
    for name, new in after.items():
        if name == _EVENT:
            continue
        old, version = before.get(name, (_MISSING, None))
        if new is not old or _version(new) != version:
            return True
    return False


def wrap_maybe_dtoh_and_synchronize(original):
    """``_maybe_dtoh_and_synchronize`` that skips the event wait of a dispatch whose D2H point copied nothing
    to the host."""
    if getattr(original, "_primus_skip_idle_dtoh_sync", False):
        return original

    def _maybe_dtoh_and_synchronize(self, point, tokens_per_expert=None):
        if self.drop_and_pad:  # Megatron does neither copies nor a wait here
            return original(self, point, tokens_per_expert)
        state = vars(self)
        if point == self.cuda_dtoh_point:
            before = snapshot(self)
            out = original(self, point, tokens_per_expert)
            copied = copied_to_host(before, state) or out is not tokens_per_expert
            # The copies of an earlier D2H point that no sync point has waited for still need the wait.
            state[_COPIES] = copied or state.get(_COPIES, False)
            if point == self.cuda_sync_point:  # the original has waited already
                del state[_COPIES]
            return out
        # One verdict serves one sync point: without a D2H point since the last one, wait.
        if point == self.cuda_sync_point and state.pop(_COPIES, True) is False:
            if not _maybe_dtoh_and_synchronize.skipped:
                log_rank_0(
                    f"[Patch:{_PATCH_KEY}] first skipped D2H event wait at {point}: nothing was copied "
                    f"to the host at {self.cuda_dtoh_point}"
                )
            _maybe_dtoh_and_synchronize.skipped += 1
            return tokens_per_expert
        return original(self, point, tokens_per_expert)

    _maybe_dtoh_and_synchronize._primus_skip_idle_dtoh_sync = True
    _maybe_dtoh_and_synchronize.skipped = 0
    _maybe_dtoh_and_synchronize.__wrapped__ = original
    _maybe_dtoh_and_synchronize.__doc__ = original.__doc__
    return _maybe_dtoh_and_synchronize


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description=(
        "Skip MoEAlltoAllTokenDispatcher's D2H event wait when its D2H point copied nothing to the host "
        "(moe_skip_idle_dtoh_sync)"
    ),
    # after megatron.moe_alltoall_dtoh_turbo_grouped_gemm (default priority 50), whose method it wraps
    priority=60,
    condition=_enabled,
)
def patch_moe_skip_idle_dtoh_sync(ctx: PatchContext) -> None:
    from megatron.core.transformer.moe import token_dispatcher

    cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    cls._maybe_dtoh_and_synchronize = wrap_maybe_dtoh_and_synchronize(cls._maybe_dtoh_and_synchronize)
    log_rank_0(
        f"[Patch:{_PATCH_KEY}]   Wrapped MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize: "
        "the D2H event wait is skipped when nothing was copied to the host"
    )
