###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-block ``torch.compile`` of the tiny Nucleus (MoE blocks) on gloo CPU (fp32), no pipeline parallelism: token-choice and expert-choice
routing at ``ep_size`` 1 and 2, ``aot_eager`` and ``inductor``, compiled against the eager run (see ``moe_compile_worker.py``). The MoE
layers run eagerly behind one deliberate graph break and the block compiles with ``fullgraph: false``: the loss, the clip norm and every gradient of step 0 within 1e-5 of the eager run's (not bitwise: the AOT joint
graph orders gradient sums differently, inductor fuses), the token-choice loads equal, the aux values and bias within 1e-5; the graph
count stays flat over three steps with a new routing draw (and, in the mask cases, a different text mask) at every micro-batch, the only
graph break is the disabled MoE layer and the layer really runs eagerly at every call. The refusals, the options and the policy pin are in
``test_moe_compile_unit.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    moe_compile_worker as w,
)


def _spawn(case):
    result = w.spawn_case(case)
    assert result is not None and result["found"] == [], result
    assert (
        result["graphs"] == [w.GRAPHS] * w.STEPS
    ), result  # the hard gate: flat, so no recompile (fullgraph false would hide one)
    return result


@pytest.mark.parametrize("case", ["tc_ep1_aot", "tc_ep1_inductor", "tc_ep2_aot", "tc_ep2_inductor"])
def test_token_choice_blocks_compile_with_the_moe_layer_eager(case):
    """The dispatch's host reads stay out of the graphs: 3 graphs (the dense block, and the MoE block before and after its layer), flat over
    the steps while the routing changes, one graph break (the disabled layer), the layer entered at every micro-batch.
    """
    result = _spawn(case)
    assert result["entries"] == [2 * w.MOE_BLOCKS] * w.STEPS, result
    assert (
        len(result["graph_breaks"][0]) == 1 and "torch.compiler.disable" in result["graph_breaks"][0][0]
    ), result


@pytest.mark.parametrize("case", ["tc_ep1_mask_aot", "tc_ep2_mask_inductor"])
def test_a_text_mask_that_changes_every_micro_batch_adds_no_graph(case):
    """The mask's values differ at every micro-batch (its presence and shape do not): the graph count is the same as without it."""
    _spawn(case)


@pytest.mark.parametrize("case", ["ec_ep1_aot", "ec_ep1_inductor", "ec_ep2_aot", "ec_ep2_inductor"])
def test_expert_choice_blocks_compile_with_the_moe_layer_eager(case):
    """Expert choice has the same host read in its expert loop; a whole-block inductor build of it at ``ep_size`` 1 crashes in the generated
    code (unbacked symbols from the per-expert split), so its layer runs eagerly too."""
    result = _spawn(case)
    assert result["entries"] == [2 * w.MOE_BLOCKS] * w.STEPS, result


@pytest.mark.parametrize("case", ["tc_ep1_ac_thread_aot", "tc_ep2_ac_thread_aot"])
def test_activation_checkpointing_with_the_backward_on_another_thread_does_not_recompile(case):
    """Every backward and the checkpoint recompute of each block runs on a fresh thread, as the autograd device thread does on a GPU: the graph
    count stays flat (budget 0) and the layer is entered twice per micro-batch and block (the forward and its recompute).
    """
    result = _spawn(case)
    assert result["entries"] == [4 * w.MOE_BLOCKS] * w.STEPS, result
