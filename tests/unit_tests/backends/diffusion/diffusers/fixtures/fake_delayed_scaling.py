###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A stand-in for the delayed-scaling surface of Primus-Turbo that the A6W4 -> FP8 forward switch uses, for CPU tests.

``DelayedScaling`` (the recipe: ``step()``, ``reset()``, its states), ``make_forward_state`` (one state of a forward GEMM, per
operand a scale, a recorded maximum and a ready flag), ``preserve_delayed_scaling`` (a block's changes taken back; it refuses a
recipe whose layout changed since its last ``step()``, as Turbo's does), and ``cast`` (what ``gemm_fp8`` does to a registered
state: cast each operand with its stored scale, or with its own maximum while it has none, and record the maximum). Nothing
here computes a quantized GEMM, and the readiness is immediate (Turbo readies an operand one ``step()`` later): the tests that
need the real timing run on the real classes.

Scale convention, as Turbo's: ``scale`` is the multiplier of the cast, ``scale = 448 / max(amax, 1e-12)`` (``step()`` sets it),
and the dequantisation factor would be ``1 / scale``. The scale a cast used, in ``casts``, is in the same convention.
"""

import contextlib

import torch

FP8_MAX = 448.0
AMAX_EPS = 1e-12  # Turbo's AMAX_SCALE_EPS
FORWARD_OPERANDS = ("input", "weight")

casts = []  # (id of the state, operand, scale the cast used), in call order
preserve_calls = []  # the number of states each preserve_delayed_scaling block held


class ForwardDelayedScalingState:
    made = []

    def __init__(self, config, device, recipe, operands):
        self.config, self.recipe = config, recipe
        self.device = torch.device("cpu" if device is None else device)
        self.operands = tuple(operands)
        self.scale = torch.ones(2, device=self.device)
        self.amax = torch.zeros(2, device=self.device)
        self.ready = [False, False]
        self.resets = 0
        ForwardDelayedScalingState.made.append(self)

    def reset(self):
        self.resets += 1
        self.amax.zero_()
        self.ready = [False, False]
        self.recipe._repack = True


class DelayedScaling:
    instances = []

    def __init__(self, amax_reduction_group=None, refresh_interval=1):
        self.amax_reduction_group, self.refresh_interval = amax_reduction_group, refresh_interval
        self.states = []
        self.steps = 0
        self.resets = 0
        self._repack = False
        DelayedScaling.instances.append(self)

    def step(self):
        self._repack = False
        self.steps += 1
        for s in self.states:
            for i, name in enumerate(FORWARD_OPERANDS):
                if name in s.operands and s.amax[i] > 0:
                    s.scale[i] = FP8_MAX / s.amax[i].clamp_min(AMAX_EPS)
                    s.amax[i] = 0.0
                    s.ready[i] = True

    def reset(self):
        self.resets += 1
        for s in self.states:
            s.reset()


def make_forward_state(recipe, config, device=None, operands=FORWARD_OPERANDS):
    if not isinstance(recipe, DelayedScaling):
        raise TypeError(f"make_forward_state takes a DelayedScaling recipe, got {type(recipe).__name__}")
    if config.strategy.name != "DELAYED":
        raise ValueError(f"make_forward_state needs a ScalingStrategy.DELAYED config, got {config.strategy}")
    state = ForwardDelayedScalingState(config, device, recipe, operands)
    recipe.states.append(state)
    recipe._repack = True
    return state


@contextlib.contextmanager
def preserve_delayed_scaling(recipe):
    """Run the block, then put every scale, maximum and ready flag and the step count back, also on an exception."""
    if recipe._repack:
        raise RuntimeError(
            "DelayedScaling has states that are not packed yet: call recipe.step() before preserving it"
        )
    preserve_calls.append(len(recipe.states))
    saved = [(s.scale.clone(), s.amax.clone(), list(s.ready)) for s in recipe.states]
    steps = recipe.steps
    try:
        yield
    finally:
        if recipe._repack:
            raise RuntimeError("the recipe's states changed since the snapshot: it cannot be restored")
        for s, (scale, amax, ready) in zip(recipe.states, saved):
            s.scale.copy_(scale)
            s.amax.copy_(amax)
            s.ready = ready
        recipe.steps = steps


def cast(state, a, b):
    """What ``gemm_fp8`` does to the state of a registered recipe: each operand casts with its stored scale (its own maximum while it
    has none) and its maximum is recorded."""
    for i, (name, t) in enumerate(zip(FORWARD_OPERANDS, (a, b))):
        if name not in state.operands:
            continue
        amax = t.detach().abs().max().float()
        measured = FP8_MAX / amax.clamp_min(AMAX_EPS)  # the scale of a cast that measures its own maximum
        casts.append((id(state), name, (state.scale[i] if state.ready[i] else measured).item()))
        state.amax[i] = torch.maximum(state.amax[i], amax)


def reset_log():
    casts.clear()
    preserve_calls.clear()
    ForwardDelayedScalingState.made.clear()
    DelayedScaling.instances.clear()
