###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The zero-bubble V and DualPipeV schedules (``primus_diffusion_pp.schedule: zbv`` / ``dualpipev``) on CPU: gloo runs of the tiny
Wan (pp 2 and pp 4) and the tiny Nucleus with token-choice and expert-choice expert parallelism (EP 2), FSDP2 zero3 shard 2. Each
case runs the one-chunk 1F1B engine, ``zbv``, DualPipeV with torch's sequential ``OVERLAP_F_B`` and DualPipeV with the threaded
callback (whose expert-parallel all-to-alls are asynchronous, waited for at the next hook point) and with the deferred completion of
every asynchronous collective, on the same seeded model and data in the same processes (see ``dpv_worker.py`` for the pass rule): the executed actions equal
torch's lowered list, the step-0 loss, micro-batch losses and every gradient shard bitwise equal to the one-chunk run's, the clip norm
and parameters within 1e-6 after three AdamW steps, the threaded run bitwise equal to the sequential one on every step, and, in the
forced-interleave cases, 20 seeded delay patterns at random hook points of either thread (and five more runs with the deferred
completion) with the expert-parallel collective logs of the peers equal."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    dpv_worker,
)

SPAWN_TIMEOUT_S = (
    dpv_worker.SPAWN_TIMEOUT_S
)  # joined with a deadline: a deadlocked pipeline fails, it does not hang


def _spawn(case):
    result = dpv_worker.spawn_case(case, timeout_s=SPAWN_TIMEOUT_S)
    assert result is not None and result["found"] == [], result
    # every parameter of every chunk of every rank has a gradient in every variant, but the ones no forward reaches
    assert all(n.endswith("attn.norm_added_q.weight") for n in result.get("unused_parameters", [])), result
    for variant, ranks in result["grad_coverage"].items():
        for chunks in ranks:
            assert chunks and all(with_grad + unused == total for _, with_grad, total, unused in chunks), (
                variant,
                chunks,
            )
    return result


@pytest.mark.parametrize("case", ["wan_pp2_m4", "wan_pp2_m8", "wan_pp4_m8"])
def test_wan_v_schedules_equal_the_one_chunk_run(case):
    result = _spawn(case)
    assert (
        result["thr_vs_seq"]["grad_bitwise"] == [True] * 3 and result["thr_vs_seq"]["params_bitwise"]
    ), result
    assert result["seq_vs_v1"]["grad_bitwise"][0] and result["seq_vs_v1"]["loss_bitwise"][0], result
    assert (
        result["thrz_vs_seq"]["grad_bitwise"] == [True] * 3 and result["thrz_vs_seq"]["params_bitwise"]
    ), result


@pytest.mark.parametrize("case", ["wan_pp2_noclip", "nuc_tc_pp2_noclip"])
def test_without_a_clip_every_loss_gradient_and_parameter_is_bitwise_equal(case):
    """Nothing regroups a sum: steps 1 and 2 are bitwise too, loads, bias and aux values included (token choice with a MoE block on
    every stage is the second case)."""
    result = _spawn(case)
    for pair in ("zbv_vs_v1", "seq_vs_v1", "thr_vs_v1"):
        r = result[pair]
        assert all(r["loss_bitwise"]) and r["params_bitwise"] and r["grad_bitwise"] == [True] * 3, (pair, r)
        assert all(r.get("aux_bitwise", [True])), (pair, r)
    assert result["coordinated"] or case == "wan_pp2_noclip"


def test_the_zero_bubble_v_takes_fewer_micro_batches_than_two_per_stage():
    """``zbv`` takes every ``M >= 1`` (DualPipeV needs ``2 x pp_size``): M = 2 on pp 2, against the one-chunk engine."""
    result = _spawn("wan_pp2_zbv_m2")
    assert result["zbv_vs_v1"]["grad_bitwise"][0] and result["zbv_vs_v1"]["loss_bitwise"][0], result
    assert set(result["actions_per_step"]) == {"zbv"}


def test_the_deferred_expert_weight_gradients_equal_the_immediate_ones():
    """``expert_backend: grouped_mm`` (a stand-in of Turbo's ``grouped_gemm`` with its ``wgrad_sink`` contract) and
    ``defer_wgrad: true`` on the V schedules, M = 4, against the one-chunk 1F1B without deferral: every expert gradient shard of step 0
    is bitwise equal (and non-zero), the threaded run equals the sequential one on every step, and every stage's store pushed and ran its
    tasks and was empty at every REDUCE_GRAD and at the end of every schedule (``found`` is empty only then).
    """
    result = _spawn("nuc_tc_pp2_defer")
    for pair in ("zbv_vs_v1", "seq_vs_v1", "thr_vs_v1"):
        r = result[pair]
        assert r["grad_bitwise"][0] and r["loss_bitwise"][0] and r["grad_nonzero_fraction"] > 0.5, (pair, r)
    for pair in ("thr_vs_seq", "thrz_vs_seq"):
        r = result[pair]
        assert r["grad_bitwise"] == [True] * 3 and r["params_bitwise"], (pair, r)
    assert set(result["wgrad"]) == {"zbv", "seq", "thr", "thrz"}
    for mode, ranks in result["wgrad"].items():
        pushed_and_ran = all(
            stores and all(s[1] > 0 and s[1] == s[2] + s[3] and s[3] == 0 for s in stores) for stores in ranks
        )
        assert pushed_and_ran, (mode, ranks)


@pytest.mark.parametrize("case", ["wan_pp2_reshard_units", "wan_pp2_reshard_root"])
def test_the_gradient_comparison_catches_the_resharded_chunks_the_engine_refuses(case):
    """With the engine's refusal switched off, ``reshard_after_forward: true`` (``units``) or ``reshard_root_after_forward: true``
    (``root``) leaves the stage's parameters sharded when torch's I / W split reads them. Sequential DualPipeV still gives every
    parameter a ``.grad`` (the presence check passes) but a wrong one: the comparison against the one-chunk run is what fails. ``zbv``
    loses gradients as well."""
    result = dpv_worker.spawn_case(case, timeout_s=SPAWN_TIMEOUT_S)
    assert result is not None and result["found"] == [], result
    seq, zbv = result["refused"]["seq"], result["refused"]["zbv"]
    assert "grad" in seq["compare"] and seq["presence"] == [] and seq["grad_names_only_in_one"] == 0, result
    assert "grad" in zbv["compare"] and zbv["presence"], result
    if case.endswith("root"):  # only the chunk root's own parameters, not the units' (the blocks')
        assert seq["rel_wrong"] and not any(n.startswith("blocks.") for n in seq["rel_wrong"]), result
        assert seq["rel_blocks_max"] == 0.0, result
    else:
        assert any(n.startswith("blocks.") for n in seq["rel_wrong"]), result


@pytest.mark.parametrize("case", ["nuc_tc_pp2_m4", "nuc_tc_pp2_m8", "nuc_ec_pp2_m4", "nuc_ec_pp2_m8"])
def test_nucleus_v_schedules_equal_the_one_chunk_run(case):
    """A MoE block on every stage: the overlapped pairs are coordinated at every layer; loads, bias and aux values included (the
    token-choice router has them, the expert-choice router has no aux statistics)."""
    result = _spawn(case)
    assert result["coordinated"], "the vacuity check: some overlapped action was coordinated"
    # the asynchronous all-to-alls: the default paths issue nothing asynchronous, the threaded step issues asynchronous collectives on every rank
    assert not any(result["async_collectives"]["seq"] + result["async_collectives"]["zbv"]), result
    assert all(
        n > 0 for n in result["async_collectives"]["thr"] + result["async_collectives"]["thrz"]
    ), result
    assert (
        result["thrz_vs_seq"]["grad_bitwise"] == [True] * 3 and result["thrz_vs_seq"]["params_bitwise"]
    ), result
    assert result["thr_vs_seq"]["grad_bitwise"] == [True] * 3 and all(
        result["thr_vs_seq"].get("aux_bitwise", [True])
    ), result
    assert ("aux_bitwise" in result["thr_vs_seq"]) == (
        "_tc_" in case
    ), "the token-choice cases report their aux values"


@pytest.mark.parametrize("case", ["nuc_tc_pp2_dense", "nuc_ec_pp2_dense"])
def test_a_dense_only_stage_is_not_coordinated_and_changes_nothing(case):
    """Stage 0 is the dense block alone: the overlapped pairs it takes part in have nothing to coordinate."""
    result = _spawn(case)
    assert result["thr_vs_seq"]["grad_bitwise"] == [True] * 3, result


@pytest.mark.parametrize("case", ["nuc_tc_pp2_force", "nuc_ec_pp2_force"])
def test_a_forced_interleave_of_the_two_threads_keeps_the_collectives_in_order(case):
    """Seeded delays at random hook points of either thread, 20 patterns, bf16 autocast: the peers' collective logs are equal, the
    values are the sequential run's bit for bit and nothing hangs."""
    result = _spawn(case)
    assert result["patterns"] == dpv_worker.PATTERNS and result["coordinated"]
    assert result["deferred_completion_runs"] == dpv_worker.LAZY_PATTERNS + 1, result
    assert all(n > 0 for n in result["async_collectives_per_rank"]), result


# ---------------------------------------------------------------- per-block compile with the V schedules


def _compiled(result):
    """What every compile case shows besides ``found`` being empty: the graph counts are flat per rank and variant, the threaded
    variants' first step is sequential (no ``OVERLAP_F_B`` callback in schedule step 0, calls in every later step), the sequential
    variants have none."""
    for mode, ranks in result["compile"].items():
        for graphs in ranks["graphs"]:
            assert len(set(graphs)) == 1 and graphs[0] > 0, (mode, graphs)
    for mode, ranks in result["callback_steps"].items():
        for steps in ranks:
            if mode in ("thr", "thrz"):
                assert steps and 0 not in steps and set(steps) == {1, 2}, (mode, steps)
            else:
                assert steps == [], (mode, steps)
    assert (
        result["thr_vs_seq"]["grad_bitwise"] == [True] * 3 and result["thr_vs_seq"]["params_bitwise"]
    ), result
    assert (
        result["thr_vs_seq"]["loss_bitwise"] == [True] * 3
        and result["thr_vs_seq"]["norm_bitwise"] == [True] * 3
    )


@pytest.mark.parametrize(
    "case", ["wan_pp2_m4_compile_aot", "wan_pp2_m4_compile_inductor", "wan_pp4_m8_compile_aot"]
)
def test_compiled_wan_v_schedules_equal_the_compiled_one_chunk_run(case):
    """Per-block compile in every variant (fullgraph: true, one graph per rank, no graph break, none from the metadata dry run): the
    step-0 loss and every gradient shard of sequential and threaded DualPipeV equal the compiled one-chunk 1F1B's bit for bit, the
    threaded run equals the sequential one on every step, and the first step of the threaded run is sequential.
    """
    result = _spawn(case)
    assert set(result["compile"]) == {"v1", "seq", "thr"}, result["compile"].keys()
    for pair in ("seq_vs_v1", "thr_vs_v1"):
        r = result[pair]
        assert r["grad_bitwise"][0] and r["loss_bitwise"][0] and r["micro_bitwise"][0], (pair, r)
    _compiled(result)


def test_each_compiled_backward_graph_runs_once_per_micro_batch():
    """A test-only backend (``aot_eager`` with a counting backward compiler): with the V schedules' deferred-weight-gradient stage every
    compiled backward graph runs blocks x M times per step in every variant, torch's input / weight split would run it twice (the
    findings compare the counts of every rank, step and variant, the one-chunk reference included)."""
    result = _spawn("wan_pp2_m4_compile_count")
    counts = [bw for ranks in result["compile"].values() for bw in ranks["bw"]]
    assert counts and all(bw == [8] * 3 for bw in counts), counts  # 2 blocks per rank x M = 4
    _compiled(result)


@pytest.mark.parametrize(
    "case", ["nuc_tc_pp2_m4_compile_aot", "nuc_ec_pp2_m4_compile_aot", "nuc_tc_pp2_m4_compile_inductor"]
)
def test_compiled_nucleus_v_schedules_equal_the_compiled_one_chunk_run(case):
    """Token-choice and expert-choice MoE blocks with the MoE layer run eagerly (two graphs per MoE block, one graph break, flat): the
    overlapped pairs are coordinated from step 2 on, loads, bias and aux values included."""
    result = _spawn(case)
    assert result["coordinated"], "the vacuity check: some overlapped action was coordinated (steps 2 and 3)"
    for pair in ("seq_vs_v1", "thr_vs_v1"):
        r = result[pair]
        assert r["grad_bitwise"][0] and r["loss_bitwise"][0], (pair, r)
    assert not any(result["async_collectives"]["seq"]), result
    assert all(n > 0 for n in result["async_collectives"]["thr"]), result
    _compiled(result)


def test_the_deferred_expert_weight_gradients_run_once_under_compile():
    """``zbv``, sequential and threaded DualPipeV with ``defer_wgrad: true`` and compiled blocks: every task pushed was run, the store
    checks passed at every REDUCE_GRAD, every compiled backward graph runs once per micro-batch (the counting backend), the expert
    gradients of step 0 are the one-chunk run's bit for bit."""
    result = _spawn("nuc_tc_pp2_defer_compile_aot")
    assert set(result["wgrad"]) == {"zbv", "seq", "thr"}, result["wgrad"].keys()
    for mode, ranks in result["wgrad"].items():
        assert all(
            stores and all(s[1] > 0 and s[1] == s[2] and s[3] == 0 for s in stores) for stores in ranks
        ), (
            mode,
            ranks,
        )
    for pair in ("zbv_vs_v1", "seq_vs_v1", "thr_vs_v1"):
        r = result[pair]
        assert r["grad_bitwise"][0] and r["loss_bitwise"][0] and r["grad_nonzero_fraction"] > 0.5, (pair, r)
    assert set(result["compile"]) == {"v1", "zbv", "seq", "thr"}
    _compiled(result)


def test_a_forced_interleave_of_the_two_threads_with_compile_keeps_the_collectives_in_order():
    """Five seeded delay patterns (and two with the deferred completion) at random hook points of either thread, compiled blocks, bf16
    autocast: the peers' collective logs are equal, the values are the sequential run's bit for bit, the graph counts stay flat and
    nothing hangs."""
    result = _spawn("nuc_tc_pp2_force_compile")
    assert result["patterns"] == 5 and result["coordinated"], result
    assert result["deferred_completion_runs"] == 3, result
    assert all(n > 0 for n in result["async_collectives_per_rank"]), result


def test_a_chunk_without_a_gradient_is_a_failure_and_a_parameter_no_forward_reaches_is_not():
    """The CPU worker's check of the gradients' arrival: a missing ``.grad`` fails whatever the reference run did (the two runs
    would agree on a name set that lacks it), a parameter that a plain forward and backward does not reach is not a failure.
    """
    from tests.unit_tests.backends.diffusion.diffusers.distributed import dpv_worker

    unused = {"blocks.0.attn.norm_added_q.weight"}
    # (stage, with a grad, parameters, non-zero shards, non-empty shards, names without a grad)
    ok = {
        "coverage": [[(3, 29, 30, 29, 29, ["blocks.0.attn.norm_added_q.weight"])], [(3, 29, 30, 29, 29, [])]]
    }
    assert dpv_worker._coverage_findings("zbv", [{"coverage": ok["coverage"][:1]}], unused) == []
    # the last stage chunk ends the step with a gradient on none of its parameters
    none = [{"coverage": [[(3, 0, 30, 0, 0, [f"blocks.{i}.w" for i in range(30)])]]}]
    found = dpv_worker._coverage_findings("zbv", none, unused)
    assert found and found[0][0] == "grad_missing" and "0/30" in found[0][1], found
    # one parameter short, and it is not the unused one
    one = [{"coverage": [[(0, 29, 30, 29, 29, ["blocks.1.w"])]]}]
    assert dpv_worker._coverage_findings("zbv", one, unused)[0][0] == "grad_missing"
    # a gradient of zeros at step 0 is a failure too
    zeros = [{"coverage": [[(0, 30, 30, 10, 30, [])]]}]
    assert dpv_worker._coverage_findings("zbv", zeros, unused)[0][0] == "grad_zero"
