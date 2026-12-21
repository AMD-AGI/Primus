###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``fprop_switch_step`` schedule: MXFP4 forwards run in ``fprop_after_switch`` from a given step on.

A step callback (no kernel, no new op): at ``on_step_begin(step)`` with ``step >= fprop_switch_step`` it sets
``fprop_override`` on every module the swap labelled ``mxfp4``; the Turbo linears (``turbo.Float4Linear``) read it
in ``forward``. The first ``fprop_switch_step`` steps (indices ``0 .. N-1``) run MXFP4, as native's "after step N".

The schedule is a pure function of the step, so it survives resume without a stored cursor: ``on_train_begin`` runs
after the checkpoint was restored (``trainer.step`` is the restored one) and applies the state that step calls for,
also when a rollback moves the step back. The checkpoint's ``precision`` provider records ``fprop_switched`` for the
log; a disagreement with the step-derived state is warned about, and the step wins.

Under ``torch.compile`` the attribute flip is a guard change, i.e. one recompile of the blocks at the switch (native
precompiles the FP8 forward; ``switch_precompile`` is not offered here). Not exercised on a GPU yet.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from primus.backends.diffusion.diffusers.protocols import BaseStepCallback
from primus.backends.diffusion.diffusers.quantization import precision as prec
from primus.backends.diffusion.diffusers.quantization.swap import MARK

_LOG = logging.getLogger(__name__)

#: the swap label of the linears whose forward can be switched
SWITCHABLE_LABEL = "mxfp4"


def _log(msg: str) -> None:
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(msg)
    except Exception:  # noqa: BLE001 - logging must never break a run
        _LOG.info(msg)


class FpropSwitchSchedule(BaseStepCallback):
    """Switches the forward of the MXFP4 linears at ``primus_diffusion_precision.fprop_switch_step``."""

    priority = 50  #: with resilience, before the metrics callback (100); no callback runs below 50

    def __init__(self) -> None:
        self.switch_step = 0
        self.after = "fp8"
        self.switched = False
        self.last_step: Optional[int] = None  #: the step the schedule was last applied for
        self.saved_switched: Optional[bool] = (
            None  #: from the checkpoint's provider state, checked at train begin
        )
        self._modules: List[Any] = []

    # -- loop events ---------------------------------------------------------------------------------
    def on_train_begin(self, trainer: Any) -> None:
        p = prec.Precision.from_options()
        self._clear()  # a run that ended in an error never reached on_train_end
        self.last_step = None
        self.switch_step, self.after = p.fprop_switch_step, p.fprop_after_switch
        if self.switch_step > 0:
            self._modules = self._switchable(trainer.engine.module)
            if not self._modules:
                raise RuntimeError(
                    f"primus_diffusion_precision.fprop_switch_step={self.switch_step} but no linear runs MXFP4 "
                    "(nothing was swapped to mxfp4; check quant_filters(), the alignment and groups)"
                )
            lacking = [n for n, m in self._modules if not hasattr(m, "fprop_override")]
            if lacking:
                raise RuntimeError(
                    f"{len(lacking)} MXFP4 linears (e.g. {lacking[0]}) cannot switch their forward: their class "
                    "has no `fprop_override`"
                )
        step = int(trainer.step)
        self._apply(step)
        # the checkpoint of step ``step`` was saved after step ``step - 1`` ended, so it recorded ``wanted(step)``
        if self.saved_switched is not None and self.saved_switched != self.wanted(step):
            _LOG.warning(
                "[precision] the checkpoint was saved with fprop switched=%s, but step %d with "
                "fprop_switch_step=%d calls for switched=%s; following the step",
                self.saved_switched,
                step,
                self.switch_step,
                self.wanted(step),
            )
        self.saved_switched = None

    def on_step_begin(self, trainer: Any, step: int) -> None:
        self._apply(int(step))

    def on_train_end(self, trainer: Any) -> None:
        self._clear()

    def on_train_abort(self, trainer: Any) -> None:
        self._clear()

    # -- internals -----------------------------------------------------------------------------------
    @staticmethod
    def _switchable(module: Any) -> List[Any]:
        return [(n, m) for n, m in module.named_modules() if getattr(m, MARK, None) == SWITCHABLE_LABEL]

    def wanted(self, step: int) -> bool:
        return self.switch_step > 0 and step >= self.switch_step

    @property
    def switched_next(self) -> bool:
        """Whether the step after the last applied one runs switched: what a checkpoint saved now continues with."""
        return self.last_step is not None and self.wanted(self.last_step + 1)

    def _apply(self, step: int) -> None:
        self.last_step = step
        want = self.wanted(step)
        if self.switch_step == 0 or (want == self.switched and not (want and self._stale())):
            return
        for _, m in self._modules:
            m.fprop_override = self.after if want else None
        if want != self.switched:
            _log(
                f"[precision] step {step}: MXFP4 forward -> {self.after}"
                if want
                else f"[precision] step {step}: MXFP4 forward restored (the step is before the switch)"
            )
        self.switched = want

    def _stale(self) -> bool:
        return any(m.fprop_override != self.after for _, m in self._modules)

    def _clear(self) -> None:
        for _, m in self._modules:
            m.fprop_override = None
        self.switched = False
        self._modules = []
