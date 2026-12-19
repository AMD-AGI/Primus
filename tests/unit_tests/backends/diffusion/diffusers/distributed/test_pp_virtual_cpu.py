###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Two chunks per pipeline rank (``primus_diffusion_pp.virtual_stages: 2``, torch's interleaved 1F1B) on CPU: gloo runs of the
tiny Wan and the tiny token-choice Nucleus (EP 2) with FSDP2 zero3 shard 2, pp 2 (4 processes) and pp 4 (8 processes), M 8 and the
smallest M each takes, activation checkpointing on and off, and zero2. Each case runs the one-chunk engine and the two-chunk engine on the
same seeded model and data in the same processes and compares them (see ``vpp_worker.py``): the step-0 loss and every gradient
shard bitwise, the clip norm, the later-step losses and the parameters after three AdamW steps within 1e-6 (the two runs regroup
each rank's squared-norm sum), the token-choice loads and bias bitwise, and the executed action list of every rank equal to the
list torch lowered (and its compute / FSDP actions equal to a derivation from the bare schedule functions). Without a clip every
loss and parameter is bitwise equal. With per-block compile in both engines (``aot_eager`` and ``inductor``, ``fullgraph: true``; tiny Wan,
pp 2 and 4) the same comparison holds between the two compiled runs, and each run holds one graph per block class (both chunks of a rank
share one), flat over the steps, with no graph break and none from the metadata dry run; activation checkpointing with every backward on
a fresh thread does not recompile."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    vpp_worker,
)

SPAWN_TIMEOUT_S = (
    vpp_worker.SPAWN_TIMEOUT_S
)  # joined with a deadline: a deadlocked pipeline fails, it does not hang


def _spawn(case):
    return vpp_worker.spawn_case(case, timeout_s=SPAWN_TIMEOUT_S)


@pytest.mark.parametrize(
    "case",
    ["wan_pp2", "wan_pp2_ac", "wan_pp2_m2", "wan_pp2_zero2", "wan_pp4", "wan_pp4_ac", "wan_pp4_m4"],
)
def test_wan_two_chunks_equal_one_chunk(case):
    """Loss and every stage-parameter gradient shard bitwise, clip norm and parameters within 1e-6, executed actions = lowered list."""
    result = _spawn(case)
    assert result is not None and result["found"] == [], result
    assert (
        result["grad_bitwise_all"]
        and result["actions_equal_lowered_list"]
        and result["actions_equal_bare_list"]
    )


@pytest.mark.parametrize(
    "case",
    ["nuc_tc_pp2", "nuc_tc_pp2_ac", "nuc_tc_pp2_m2", "nuc_tc_pp2_zero2", "nuc_tc_pp4", "nuc_tc_pp4_ac"],
)
def test_token_choice_nucleus_two_chunks_equal_one_chunk(case):
    """Token-choice router, EP 2: the expert loads and the load-balance bias are bitwise the one-chunk run's, with the gradients."""
    result = _spawn(case)
    assert result is not None and result["found"] == [], result
    assert result["grad_bitwise_all"] and result["loads_gates"] > 0


@pytest.mark.parametrize("case", ["wan_pp4_noclip", "nuc_tc_pp4_noclip"])
def test_without_a_clip_every_loss_and_parameter_is_bitwise_equal(case):
    result = _spawn(case)
    assert result is not None and result["found"] == [], result
    assert all(result["loss_bitwise"]) and result["params_bitwise"], result


def test_expert_choice_nucleus_two_chunks_equal_one_chunk():
    result = _spawn("nuc_ec_pp2")
    assert result is not None and result["found"] == [], result


def test_the_smallest_micro_batch_count_torch_takes_matches_the_single_process_run():
    """M = 1 is below pp_size: the one-chunk 1F1B refuses it, the interleaved schedule takes it (compared with gradient accumulation)."""
    result = _spawn("wan_pp2_m1")
    assert result is not None and result["found"] == [], result


@pytest.mark.parametrize("case", ["wan_pp2_compile_aot", "wan_pp2_compile_inductor", "wan_pp4_compile_aot"])
def test_compiled_two_chunks_equal_the_compiled_one_chunk_run(case):
    """Compile in both engines: loss and every gradient shard of step 0 bitwise, clip norm and parameters within 1e-6, executed actions =
    lowered list; one graph per block class in each run (the two chunks share one cache), flat, no break, the dry run compiles nothing.
    """
    result = _spawn(case)
    assert result is not None and result["found"] == [], result
    assert (
        result["grad_bitwise_all"]
        and result["actions_equal_lowered_list"]
        and result["actions_equal_bare_list"]
    )
    assert result["graphs"] == [1, 1, 1], result


def test_compiled_two_chunks_without_a_clip_are_bitwise_equal_in_every_loss_and_parameter():
    result = _spawn("wan_pp2_compile_noclip")
    assert result is not None and result["found"] == [], result
    assert all(result["loss_bitwise"]) and result["params_bitwise"], result


@pytest.mark.parametrize("case", ["wan_pp2_ac_thread_compile_aot", "wan_pp2_ac_thread_compile_inductor"])
def test_compiled_two_chunks_with_ac_do_not_recompile_when_the_backward_runs_on_another_thread(case):
    """Every backward (and the checkpoint recompute of each block inside it) runs on a fresh thread, as the autograd device thread does on
    a GPU: the graph count stays one per block class (budget 0) in both runs, and the two runs still agree."""
    result = _spawn(case)
    assert result is not None and result["found"] == [], result
    assert result["graphs"] == [1, 1, 1], result
