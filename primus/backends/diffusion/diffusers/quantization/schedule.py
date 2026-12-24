###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``fprop_switch_step`` schedule: MXFP4 and A6W4 forwards run in ``fprop_after_switch`` from a given step on.

A step callback (no kernel, no new op): at ``on_step_begin(step)`` with ``step >= fprop_switch_step`` it sets
``fprop_override`` on every module that can switch: the ones the swap labelled ``mxfp4`` (``turbo.Float4Linear``) and the A6W4
linears (``turbo.Float6Linear`` converted with ``mxfp6_fprop_weight: mxfp4`` and the switch on, which carry an ``fp8_config``);
the linears read it in ``forward``. The first ``fprop_switch_step`` steps (indices ``0 .. N-1``) run the original forward,
as native's "after step N".

The A6W4 linears switch to Turbo's tensorwise FP8 forward with the A6W4 MXFP4 backward. With delayed scales
(``fprop_switch_scaling: delayed``) each of them owns a Turbo ``DelayedScalingStateOnUse``, made here at ``on_train_begin`` (the
model is built, sharded and on its device by then) on the device of its weight, and reset after every weight load (the
checkpoint provider calls :meth:`reset_states`: a resume, a loss-spike rollback), because the state holds the scale of the old
weights. The state is not saved: a resumed run bootstraps its scales from its first FP8 call, as native does.

The schedule is a pure function of the step, so it survives resume without a stored cursor: ``on_train_begin`` runs
after the checkpoint was restored (``trainer.step`` is the restored one) and applies the state that step calls for,
also when a rollback moves the step back. The checkpoint's ``precision`` provider records ``fprop_switched`` for the
log; a disagreement with the step-derived state is warned about, and the step wins.

Evaluation after the switch runs the FP8 forward with the delayed scales updating, as native does, and takes the updates back
when the pass ends: :meth:`eval_scope` snapshots every state before an evaluation pass (validation sampling, the MLPerf
evaluation) and restores it after, so no scale derived from evaluation activations reaches a training step. The scope is one
pass, not one batch: the forwards of a pass see each other's updates, as in native, and only the end of the pass puts the
scales back. ``eval_precision: bf16`` runs the quantized linears in bf16 in evaluation instead, which touches no scale.

With ``mxfp6_prequant_gather: true`` the weights of the A6W4 linears are gathered pre-quantized, and the switch changes the payloads: A6W4 before step ``N``,
FP8 rows plus the MXFP4 dgrad planes after, scaled by the weight's current global amax (the native FP8 weight all-gather,
``distributed/mx6_prequant_switch.py``). At the flip, on a resume at or after ``N`` and on a rollback to a step before it the schedule sets the format,
makes FSDP2 build the new layout (Turbo's ``reset_fsdp2_gather_layout``) and measures the amax; from ``N`` on it measures it again at the start of every
step (after the previous optimizer step, before the forward) and at the start of an evaluation pass, so that a gather always sees the amax of the weights
it gathers. At train begin, when nothing changes, it calls the reset once as a capability check.

The Flux fused MLP keys (``FUSED_MLP_KEYS``: Turbo's A6W4 ``mlp_fp6``, ``mlp_proj_fp6`` and ``linear_act_fp6``) are on for the steps before
the switch and off from it on: the fused blocks read ``fprop_override`` on every call (``turbo.forward_switched``) and then run the stock
expression over their linears, which run the FP8 forward, so the MLP is unfused in FP8 after the switch. The schedule logs the two
states, with the keys that are on, at train begin and at the flip.

Under ``torch.compile`` the attribute flip is a guard change, i.e. one more compiled entry per block class at the switch (two training entries
with delayed scales: Turbo passes the ``ready`` flags of ``DelayedScalingStateOnUse`` to ``gemm_fp8`` as Python bools, so the first forward after a
reset and every later one are two graphs). An MLPerf run builds them in its warm-up: :meth:`precompile_scope` puts the model in the forward of the
switched steps (the FP8 forward, the FP8 payloads of the weight gather, the weights' amax) for one more warm-up pass (``evaluation.warmup(precompile=...)``,
at least two training steps), so the graphs and the kernels of the switched steps are built before step 0, and puts everything back, with the
delayed scales reset, when the pass ends. Without that warm-up the entries are built at the switch step. The ``performance`` policy keeps the compile default off for a switch run
(``perf.policy.quant_modes_from_options`` counts the switch as ``fp8``); an explicit ``compile.enable: true`` is honoured.
The snapshot and restore are in place, so an evaluation pass adds no recompile of its own.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Iterator, List, Optional

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback
from primus.backends.diffusion.diffusers.quantization import precision as prec
from primus.backends.diffusion.diffusers.quantization.swap import MARK

_LOG = logging.getLogger(__name__)

_ABSENT = object()  #: "the linear holds no ``fprop_override`` instance attribute" (``precompile_scope``)


def _set_override(module: Any, value: Optional[str]) -> None:
    """Set ``module.fprop_override`` to ``value``, or with ``None`` drop the instance attribute (the class attribute is ``None``).
    Before the switch step a linear holds no instance attribute, and Dynamo guards the graphs of the steps before the switch on that
    absence: writing ``None`` would create it and fail those guards (a recompile of every block class after a rollback or a run's
    end), as ``precompile_scope`` avoids on exit."""
    if value is None:
        module.__dict__.pop("fprop_override", None)
    else:
        module.fprop_override = value


#: the swap label of the linears whose forward can be switched
SWITCHABLE_LABEL = "mxfp4"
#: the swap label of the A6W4 linears (``Float6Linear``); one switches when the swap gave it an ``fp8_config``
A6W4_LABEL = "mxfp6"
#: the Flux keys that run Turbo's fused A6W4 MLP ops: active before the switch step, off from it on (``turbo.forward_switched``). The keys that ride on them
#: (``fused_gated_residual``, ``fused_bias_colsum``) act through the fused MLP's outputs and stop with them
FUSED_MLP_KEYS = tuple(
    f"primus_diffusion_flux.{k}"
    for k in ("fused_mlp", "fused_single_mlp", "fused_single_act_pack", "fused_linear1")
)


def _log(msg: str) -> None:
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(msg)
    except Exception:  # noqa: BLE001 - logging must never break a run
        _LOG.info(msg)


def _sp_size(trainer: Any) -> int:
    """``parallelism.sp_size`` of the run (1 without a trainer or when the key is unset)."""
    sections = getattr(getattr(trainer, "backend_args", None), "sections", None) or {}
    return int((sections.get("parallelism") or {}).get("sp_size", 1) or 1)


class FpropSwitchSchedule(BaseStepCallback):
    """Switches the forward of the MXFP4 and A6W4 linears at ``primus_diffusion_precision.fprop_switch_step``."""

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
        self._a6w4 = False  #: the A6W4 -> FP8 switch is on (``Precision.a6w4_fp8_switch``)
        self._fused_on: List[str] = (
            []
        )  #: the ``FUSED_MLP_KEYS`` that are on, by their key name, while an A6W4 switch is on
        self._gather: Optional[Any] = (
            None  #: ``FP8GatherSwitch`` when the weights are gathered pre-quantized (``mxfp6_prequant_gather``)
        )

    # -- loop events ---------------------------------------------------------------------------------
    def on_setup(self, trainer: Any) -> None:
        """Refuse at setup what the A6W4 -> FP8 switch is not validated with: only FSDP2 (``zero3`` / ``zero2``, HSDP through
        ``dp_replicate``; the delayed scale states are per rank, and the replicated layouts have not run them), context
        parallelism (``parallelism.sp_size > 1``: each rank's delayed activation scale would come from its own sequence shard), a
        ``fp8_format`` other than the default when no other linear runs fp8 (the switched forward is always E4M3, so the key would
        be ignored), and, with delayed scales, activation checkpointing (the recompute advances every state again) and the DPO
        objective (its reference forward advances every state a second time).
        """
        p = prec.Precision.from_options()
        if not p.a6w4_fp8_switch:
            return
        from primus.backends.diffusion.diffusers.distributed.ddp import (
            FSDP_SHARDINGS,
            sharding_from_options,
        )

        sharding = sharding_from_options()
        if sharding not in FSDP_SHARDINGS:
            raise ValueError(
                f"primus_diffusion_precision.fprop_switch_step with the A6W4 forward runs with primus_diffusion_parallel.sharding "
                f"{' or '.join(FSDP_SHARDINGS)} (FSDP2, HSDP through parallelism.dp_replicate), got {sharding}"
            )
        sp_size = _sp_size(trainer)
        if sp_size > 1:
            raise ValueError(
                f"primus_diffusion_precision.fprop_switch_step with the A6W4 forward is refused with context parallelism "
                f"(parallelism.sp_size {sp_size} > 1): each rank's delayed activation scale would come from its own sequence shard, "
                "and no run has checked that; use sp_size: 1"
            )
        if p.fp8_format != prec.Precision.fp8_format and "fp8" not in p.modes_in_use():
            raise ValueError(
                f"primus_diffusion_precision.fp8_format: {p.fp8_format} would be ignored: the switched A6W4 forward always runs E4M3 "
                f"with tensorwise scales and no other linear runs fp8; leave fp8_format at {prec.Precision.fp8_format} or turn the "
                "switch off"
            )
        if p.fprop_switch_scaling == "delayed" and options.flag(
            "primus_diffusion_parallel.activation_checkpointing", False
        ):
            raise ValueError(
                "primus_diffusion_precision.fprop_switch_step with fprop_switch_scaling: delayed needs "
                "primus_diffusion_parallel.activation_checkpointing: false: the backward would re-run the FP8 forward, and a delayed "
                "scale state advances on every call (the recompute would cast with the scale the forward just wrote and write another), "
                "which is not the native recipe; use fprop_switch_scaling: dynamic or turn the checkpointing off"
            )
        if (
            p.fprop_switch_scaling == "delayed"
            and options.string("primus_diffusion_objective.name", "") == "dpo"
        ):
            raise ValueError(
                "primus_diffusion_precision.fprop_switch_step with fprop_switch_scaling: delayed is refused with "
                "primus_diffusion_objective.name: dpo: the reference forward (adapter off) runs the FP8 forward a second time per step "
                "through the same delayed scale states, so every state advances twice (the next policy forward would cast with the scale "
                "the reference forward wrote), which is not the native recipe; use fprop_switch_scaling: dynamic"
            )

    def on_train_begin(self, trainer: Any) -> None:
        p = prec.Precision.from_options()
        self._clear()  # a run that ended in an error never reached on_train_end
        self.last_step = None
        self.switch_step, self.after = p.fprop_switch_step, p.fprop_after_switch
        self._a6w4 = p.a6w4_fp8_switch
        self._fused_on = (
            [k.rsplit(".", 1)[1] for k in FUSED_MLP_KEYS if options.flag(k, False)] if self._a6w4 else []
        )
        if self.switch_step > 0:
            self._modules = self._switchable(trainer.engine.module)
            if not self._modules:
                raise RuntimeError(
                    f"primus_diffusion_precision.fprop_switch_step={self.switch_step} but no linear runs MXFP4 "
                    "or the A6W4 forward (nothing was swapped to mxfp4 or with an fp8_config; check quant_filters(), "
                    "the alignment and groups)"
                )
            lacking = [n for n, m in self._modules if not hasattr(m, "fprop_override")]
            if lacking:
                raise RuntimeError(
                    f"{len(lacking)} MXFP4 / A6W4 linears (e.g. {lacking[0]}) cannot switch their forward: their class "
                    "has no `fprop_override`"
                )
            if p.a6w4_fp8_switch and p.fprop_switch_scaling == "delayed":
                self._make_states()
            if p.a6w4_fp8_switch and p.mxfp6_prequant_gather:
                self._gather = self._make_gather(trainer)
        step = int(trainer.step)
        self._apply(step)
        self._apply_gather(step, train_begin=True)
        if not self.switched:  # the flip of a run that starts switched is logged by ``_apply``
            self._note_fused(step, False)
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
        self._apply_gather(int(step))

    def on_train_end(self, trainer: Any) -> None:
        self._clear()

    def on_train_abort(self, trainer: Any) -> None:
        self._clear()

    @contextlib.contextmanager
    def eval_scope(self, trainer: Any) -> Iterator[None]:
        """One evaluation pass (``TrainerLoop.eval_scope``): every delayed scale state is snapshotted on entry and restored on exit, also
        when the pass raises. Inside the pass the forwards run as in training, so each updates the scales and the next one casts with the
        result (native's evaluation does the same); the restore is what keeps those updates out of the next training step. Nothing to do,
        and no Turbo imported, when no linear holds a state (dynamic scaling, the switch off, no model). With the FP8 weight gather the pass also
        measures the weights' amax again on entry (the last optimizer step moved them), whether or not a state exists.
        """
        if self._gather is not None:
            self._gather.refresh_amax()  # the weights moved with the last optimizer step: a gather of this pass scales by their amax
        states = [m.fp8_state for m in self._fp8_modules() if getattr(m, "fp8_state", None) is not None]
        if not states:
            yield
            return
        from primus.backends.diffusion.diffusers.quantization.turbo import (
            preserve_fp8_states,
        )

        with preserve_fp8_states(states):
            yield

    @contextlib.contextmanager
    def precompile_scope(self, trainer: Any) -> Iterator[bool]:
        """One warm-up pass in the forward of the steps from the switch on (``evaluation.warmup(precompile=...)``, with at least two training steps
        for the two FP8 training graphs of delayed scales): every switchable linear runs the FP8 forward and, with ``mxfp6_prequant_gather``, the weights gather FP8 payloads (the amax is measured, FSDP2 builds the new gather layout), so
        the graphs and kernels of the switched steps are built before step 0 and the switch step does not stall on them. Yields ``True`` inside it, and ``False``
        (nothing changed) when no A6W4 switch is on or the model is already switched. On exit the forward (a linear that held no ``fprop_override`` instance attribute holds none again), the payloads and the gather layout are back to
        the steps before the switch, and every delayed scale state is reset: the warm-up's scales never reach a training step (the switch makes its own).
        A collective on every rank with the FP8 gather (the amax), so every rank enters and leaves it at the same point.
        """
        if not self._a6w4 or self.switched or not self._modules:
            yield False
            return
        before = []  # (module, the instance attribute it held, or _ABSENT)
        try:
            for _, m in self._modules:
                before.append((m, m.__dict__.get("fprop_override", _ABSENT)))
                m.fprop_override = self.after
            if self._gather is not None:
                self._gather.set_fp8(True)
            yield True
        finally:
            # Back to what each linear held on entry. Before the switch step a linear has no instance attribute (``_apply`` writes none, the
            # class attribute is ``None``), and Dynamo guards the graphs of the steps before the switch on that absence: writing ``None`` here
            # would create it and fail those guards, so every block class would recompile at step 0.
            for m, held in before:
                if held is _ABSENT:
                    m.__dict__.pop("fprop_override", None)
                else:
                    m.fprop_override = held
            try:
                if self._gather is not None:
                    self._gather.set_fp8(False)
            finally:
                self.reset_states()

    # -- internals -----------------------------------------------------------------------------------
    @staticmethod
    def _switchable(module: Any) -> List[Any]:
        """``(name, module)`` of the linears that can switch: the MXFP4 ones, and the A6W4 ones (an ``fp8_config``)."""
        return [
            (n, m)
            for n, m in module.named_modules()
            if (label := getattr(m, MARK, None)) == SWITCHABLE_LABEL
            or (label == A6W4_LABEL and getattr(m, "fp8_config", None) is not None)
        ]

    def _fp8_modules(self) -> List[Any]:
        return [m for _, m in self._modules if getattr(m, "fp8_config", None) is not None]

    def _make_states(self) -> None:
        """One delayed-scale state per A6W4 linear, on the device of its weight (see the module docstring)."""
        from primus.backends.diffusion.diffusers.quantization.turbo import new_fp8_state

        for m in self._fp8_modules():
            m.fp8_state = new_fp8_state(m)

    def _make_gather(self, trainer: Any) -> Any:
        """The switch of the weights' gather format over the A6W4 linears whose weight is a pre-quantized shard (``mxfp6_prequant_gather``)."""
        from primus.backends.diffusion.diffusers.distributed.mx6_prequant_switch import (
            FP8GatherSwitch,
        )

        gather = FP8GatherSwitch.for_model(trainer.engine.module, [m for m in self._fp8_modules()])
        if gather is None:
            raise RuntimeError(
                "primus_diffusion_precision.mxfp6_prequant_gather with fprop_switch_step: no A6W4 linear holds a pre-quantized FSDP2 shard "
                "(the gather was not applied to this model, or its weights are not sharded by FSDP2)"
            )
        return gather

    def _apply_gather(self, step: int, train_begin: bool = False) -> None:
        """The gather format of the weights for ``step``: FP8 payloads from the switch step on, A6W4 before it. A change (the flip, a resume at or
        after the switch step, a rollback before it) sets the format, resets FSDP2's gather state and measures the amax; a step that stays in FP8 measures
        the amax of the weights the last optimizer step left; at train begin with no change the reset runs once as a capability check.
        """
        gather = self._gather
        if gather is None:
            return
        want = self.wanted(step)
        if want != gather.fp8:
            gather.set_fp8(want)
            _log(
                f"[precision] step {step}: the weights' FSDP2 gather carries FP8 payloads"
                if want
                else f"[precision] step {step}: the weights' FSDP2 gather carries the A6W4 payloads again (the step is before the switch)"
            )
        elif want:
            gather.refresh_amax()
        elif train_begin:
            gather.check_reset()

    def reset_states(self) -> None:
        """Back to "no scale yet" for every delayed state (the tensors stay the same tensors): call after weights were loaded into the
        live model, because each state holds the scale of the weight it last cast. The next FP8 call measures first.
        """
        for m in self._fp8_modules():
            state = getattr(m, "fp8_state", None)
            if state is not None:
                state.reset()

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
            _set_override(m, self.after if want else None)
        if want != self.switched:
            _log(
                f"[precision] step {step}: MXFP4 forward -> {self.after}"
                if want
                else f"[precision] step {step}: MXFP4 forward restored (the step is before the switch)"
            )
            self._note_fused(step, want)
        self.switched = want

    def _note_fused(self, step: int, switched: bool) -> None:
        """Log which of the fused MLP keys are active: before the switch they run Turbo's fused A6W4 ops, from it on the MLP is unfused in FP8."""
        if not self._fused_on:
            return
        keys = ", ".join(self._fused_on)
        _log(
            f"[precision] step {step}: fused MLP keys inactive ({keys}): the MLP runs unfused, in FP8"
            if switched
            else f"[precision] step {step}: fused MLP keys active ({keys}): they turn off at step {self.switch_step}, where the MLP runs unfused, in FP8"
        )

    def _stale(self) -> bool:
        return any(getattr(m, "fprop_override", None) != self.after for _, m in self._modules)

    def _clear(self) -> None:
        gather, self._gather = self._gather, None
        if gather is not None:
            gather.restore()
        for _, m in self._modules:
            _set_override(m, None)
            if getattr(m, "fp8_state", None) is not None:
                m.fp8_state = None
        self.switched = False
        self._a6w4 = False
        self._fused_on = []
        self._modules = []
