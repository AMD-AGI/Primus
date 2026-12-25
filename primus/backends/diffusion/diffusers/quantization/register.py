###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the quantization hook with the trainer (imported by ``components.load_all``).

Importing this module needs no GPU and no Primus-Turbo; Turbo is imported when the hook applies.
"""

import logging

from primus.backends.diffusion.diffusers.protocols import (
    extension_points,
    register_model_build_hook,
    register_state_provider,
    register_step_callback,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: F401  (declares the options)
    precision,
)
from primus.backends.diffusion.diffusers.quantization.hook import QuantizationBuildHook
from primus.backends.diffusion.diffusers.quantization.schedule import (
    FpropSwitchSchedule,
)

_hook = QuantizationBuildHook()
if not any(h.name == _hook.name for h in extension_points.model_build_hooks):
    register_model_build_hook(_hook)


_LOG = logging.getLogger(__name__)


_schedule = next((c for c in extension_points.step_callbacks if isinstance(c, FpropSwitchSchedule)), None)
if _schedule is None:
    _schedule = register_step_callback(FpropSwitchSchedule())


class PrecisionStateProvider:
    """Records the precision mode in the checkpoint's trainer state and warns when a resume changes it.

    The weights are the same whatever the mode (the swap keeps the ``state_dict``), so a resume under another
    precision loads; the warning says the continuation is not the run that was saved. The record holds every option
    that changes what a linear computes (the mode and format, the backward precision and rounding, the MXFP4 layout
    and the sensitive band); only the keys a checkpoint has are compared, so older checkpoints still load quietly.
    """

    name = "precision"

    def state_dict(self):
        p = precision.Precision.from_options()
        state = {"linear": p.linear, "fp8_granularity": p.fp8_granularity, "fp8_format": p.fp8_format,
                 "mxfp4_backward": p.mxfp4_backward, "mxfp4_gradient_sr": p.mxfp4_gradient_sr,
                 "mxfp4_preshuffle": p.mxfp4_preshuffle, "mxfp4_sensitive_layers": p.band,
                 "mxfp4_sensitive_start": p.band_start, "mxfp4_sensitive_end": p.band_end,
                 "mxfp4_sensitive_precision": p.band_precision,
                 "mxfp6_backward": p.mxfp6_backward, "mxfp6_backend": p.mxfp6_backend,
                 "groups": dict(p.groups), "fprop_switch_step": p.fprop_switch_step,
                 "fprop_after_switch": p.fprop_after_switch, "eval_precision": p.eval_precision,
                 "autocast_dtype": p.autocast_dtype,
                 "fprop_switched": _schedule.switched_next}  # fmt: skip
        if p.mxfp6_fprop_weight != precision.Precision.mxfp6_fprop_weight:
            # recorded only off its default, so the state of a default (A6W6) run is the one it always was
            state["mxfp6_fprop_weight"] = p.mxfp6_fprop_weight
        if p.fprop_switch_scaling != precision.Precision.fprop_switch_scaling:
            state["fprop_switch_scaling"] = p.fprop_switch_scaling
        return state

    def load_state_dict(self, state):
        state = dict(state)
        # the schedule follows the step and only warns when this flag disagrees (see schedule.py)
        _schedule.saved_switched = state.pop("fprop_switched", None)
        state.setdefault("autocast_dtype", "bf16")  # a record from before the key existed ran bf16 autocast
        # a checkpoint saved before these keys existed ran the defaults
        state.setdefault("mxfp6_backward", precision.Precision.mxfp6_backward)
        state.setdefault("mxfp6_backend", precision.Precision.mxfp6_backend)
        # a checkpoint saved before mxfp6_fprop_weight existed (or by an A6W6 run) ran the MXFP6 forward weight
        state.setdefault("mxfp6_fprop_weight", precision.Precision.mxfp6_fprop_weight)
        # one saved before fprop_switch_scaling existed (or with the delayed default) switched with delayed scales
        state.setdefault("fprop_switch_scaling", precision.Precision.fprop_switch_scaling)
        # the weights of the live model were just replaced (a resume, a rollback): a delayed FP8 scale of an A6W4 linear is the old weight's
        _schedule.reset_states()
        now = self.state_dict()
        now.setdefault("mxfp6_fprop_weight", precision.Precision.mxfp6_fprop_weight)
        now.setdefault("fprop_switch_scaling", precision.Precision.fprop_switch_scaling)
        now.pop("fprop_switched")
        # the backend moves no bits (Turbo asserts native == hybrid bitwise), so a change is not a numerics change
        state.pop("mxfp6_backend", None)
        now.pop("mxfp6_backend")
        diff = {k: (v, now.get(k)) for k, v in state.items() if now.get(k) != v}
        if diff:
            _LOG.warning(
                "[precision] resuming under a different precision than the checkpoint was saved with "
                "(saved, now): %s",
                diff,
            )


if "precision" not in extension_points.state_providers:
    register_state_provider(PrecisionStateProvider())
