###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``FpropSwitchSchedule.precompile_scope`` puts ``fprop_override`` back to the state each linear held on entry.

Before the switch step the linears hold no instance attribute (``fprop_override`` is a class attribute, ``None``; the schedule writes
none until the flip), and Dynamo guards the compiled graphs of those steps on that absence. A restore that writes ``None`` creates the
instance attribute, fails every such guard and recompiles each block class at the first step (and uses up the recompile budget the
FP8 graphs were counted against). The tests check the attribute dict itself, and the compile count of a compiled toy linear across the scope.
No diffusers, no Turbo: the schedule is set up by hand over toy linears.
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers.quantization.schedule import (  # noqa: E402
    FpropSwitchSchedule,
)


class Linear(nn.Linear):
    """The surface of ``turbo.Float6Linear`` the scope touches: the class attribute and a forward that reads it."""

    fprop_override = None

    def forward(self, x):
        y = super().forward(x)
        return y * 2 if self.fprop_override == "fp8" else y


def scheduled(*linears):
    """A schedule at train begin of a run with an A6W4 switch at step 3, over ``linears`` (no gather, no delayed state)."""
    sched = FpropSwitchSchedule()
    sched.switch_step, sched.after, sched._a6w4 = 3, "fp8", True
    sched._modules = [(f"l{i}", m) for i, m in enumerate(linears)]
    return sched


def test_the_scope_leaves_no_instance_attribute_on_a_linear_that_held_none():
    a, b = Linear(4, 4), Linear(4, 4)
    assert "fprop_override" not in vars(a) and "fprop_override" not in vars(b)
    sched = scheduled(a, b)
    with sched.precompile_scope(None) as active:
        assert active is True
        assert vars(a)["fprop_override"] == "fp8" and vars(b)["fprop_override"] == "fp8"
    assert "fprop_override" not in vars(a) and "fprop_override" not in vars(b)
    assert a.fprop_override is None and b.fprop_override is None  # the class attribute shows through again


def test_the_scope_restores_the_instance_value_a_linear_held():
    held_none, held_bf16, held_none_class = Linear(4, 4), Linear(4, 4), Linear(4, 4)
    held_none.fprop_override = None  # e.g. a rollback wrote it
    held_bf16.fprop_override = "bf16"
    sched = scheduled(held_none, held_bf16, held_none_class)
    with sched.precompile_scope(None):
        assert [vars(m)["fprop_override"] for m in (held_none, held_bf16, held_none_class)] == ["fp8"] * 3
    assert "fprop_override" in vars(held_none) and vars(held_none)["fprop_override"] is None
    assert vars(held_bf16)["fprop_override"] == "bf16"
    assert "fprop_override" not in vars(held_none_class)


def test_the_scope_restores_the_state_when_the_pass_raises():
    a, b = Linear(4, 4), Linear(4, 4)
    b.fprop_override = "bf16"
    sched = scheduled(a, b)
    with pytest.raises(ValueError, match="in the pass"):
        with sched.precompile_scope(None):
            raise ValueError("in the pass")
    assert "fprop_override" not in vars(a) and vars(b)["fprop_override"] == "bf16"


def test_the_inactive_scope_touches_nothing():
    a = Linear(4, 4)
    sched = scheduled(a)
    sched.switched = True  # a run that is already switched
    with sched.precompile_scope(None) as active:
        assert active is False and "fprop_override" not in vars(a)
    assert "fprop_override" not in vars(a)


def test_a_compiled_linear_does_not_recompile_after_the_scope():
    """The graph of the steps before the switch is guarded on the absence of the instance attribute: the scope's warm-up pass adds the FP8
    graph (one compile), and the next pre-switch call hits the graph it had before (no compile)."""
    torch._dynamo.reset()
    graphs = []

    def counting_backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    lin = Linear(4, 4)
    compiled = torch.compile(lin, backend=counting_backend)
    x = torch.ones(2, 4)
    try:
        out = compiled(x)  # a step before the switch: the first graph, guarded on the attribute being absent
        assert len(graphs) == 1
        sched = scheduled(lin)
        with sched.precompile_scope(None):
            compiled(x)  # the warm-up pass in the FP8 forward: its own graph
        assert len(graphs) == 2
        assert torch.equal(compiled(x), out)  # the first graph again, no new compile
        assert (
            len(graphs) == 2
        ), "the scope's restore failed the guard of the pre-switch graph (a recompile in the timed steps)"
    finally:
        torch._dynamo.reset()
