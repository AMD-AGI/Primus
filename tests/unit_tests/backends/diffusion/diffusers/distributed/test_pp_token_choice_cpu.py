###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice MoE under pipeline parallelism on CPU (gloo, fp32, the tiny Nucleus-Image MoE; see ``pp_token_choice_worker.py``): the
aux-loss gradient, the per-layer expert counts, the aux-loss-free bias after the update and the folded ``moe/*`` metrics of PP2 x
dp_replicate 2 (also with activation checkpointing), PP2 x EP2 and PP4 (a dense-only first stage) equal the one-process run; mutants (the
double scale of the aux loss, the missing data-parallel reduce, a reduce over the wrong group) must be detected."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from torch.distributed.pipelining import PipelineStage  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    pp_token_choice_worker as worker,
)

#: dynamic stage metadata with token choice is refused at setup without this torch API (see ``validate_pp``)
needs_forward_context = pytest.mark.skipif(
    not hasattr(PipelineStage, "register_forward_context"),
    reason="this torch has no PipelineStage.register_forward_context",
)


@pytest.mark.parametrize("case", ["pp2_hsdp", "pp2_hsdp_ac", "pp2_dp2_ep2", "pp4"])
def test_token_choice_under_pp_equals_the_single_process_run(case):
    """Loss, norm, every gradient (the router weight's carries the aux-loss gradient), counts, bias and metrics."""
    detected = worker.spawn_case(case)
    assert all(not kinds for kinds in detected.values()), detected


@needs_forward_context
def test_dynamic_stage_metadata_leaves_the_gate_statistics_equal_to_the_single_process_run():
    """``stage_metadata: dynamic`` runs a forward per stage with autograd on before the first action; the gates must not count it
    (counts, bias and aux metrics equal the one-process run, as with static metadata)."""
    detected = worker.spawn_case("pp2_dynamic")
    assert all(not kinds for kinds in detected.values()), detected


@needs_forward_context
def test_a_gate_that_counts_the_dynamic_metadata_probe_is_detected():
    detected = worker.spawn_case("mutant_pp2_dynamic_counted")
    assert "loads" in set().union(*detected.values()), detected


def test_the_double_scaled_aux_loss_is_detected_in_the_router_gradient():
    """The pre-fix scale ``1 / grad_accum`` on top of the schedule's division by M changes the router weight's gradient."""
    detected = worker.spawn_case("mutant_double_scale")
    assert "gate_grad" in set().union(*detected.values()), detected


def test_counts_that_are_not_reduced_over_the_data_parallel_group_are_detected():
    detected = worker.spawn_case("mutant_no_dp_reduce")
    kinds = set().union(*detected.values())
    assert {"loads", "bias"} <= kinds, detected


def test_the_counts_are_reduced_over_dp_replicate_and_cp_of_the_stage_and_over_nothing_else():
    """pp 2 x cp 2 x dp_replicate 2: the bias update uses the counts summed over the 4 ranks of the stage."""
    detected = worker.spawn_case("mesh")
    assert all(not kinds for kinds in detected.values()), detected


@pytest.mark.parametrize("case", ["mesh_mutant_cp_only", "mesh_mutant_dp_only", "mesh_mutant_world"])
def test_a_reduce_over_the_wrong_group_changes_the_bias(case):
    """cp only (missing DP), dp only (missing CP) and the world (crossing stages) each give another bias on some rank."""
    detected = worker.spawn_case(case)
    assert "bias" in set().union(*detected.values()), detected


def test_trainer_runs_pp2_x_ep2_with_token_choice_end_to_end():
    """setup accepts token_choice with pp_size 2; three steps; the engine's aux scale; the folded moe/* metrics on every rank."""
    detected = worker.spawn_case("trainer")
    assert all(not kinds for kinds in detected.values()), detected


def test_checkpoint_saved_under_pp2_x_ep2_with_token_choice_resumes_to_the_uninterrupted_run_with_the_stage_local_bias():
    detected = worker.spawn_case("ckpt")
    assert all(not kinds for kinds in detected.values()), detected


def test_pp4_export_with_a_dense_only_rank0_writes_the_marker_with_the_effective_settings_and_an_fp32_bias():
    """The marker comes from the settings stored at the swap, not from the layers rank 0 holds (stage 0 is a dense block)."""
    detected = worker.spawn_case("pp4_export")
    assert all(not kinds for kinds in detected.values()), detected


def test_a_marker_that_depends_on_the_layers_of_the_rank_is_detected_by_the_pp4_export():
    detected = worker.spawn_case("mutant_pp4_export_fallback")
    assert "export" in set().union(*detected.values()), detected
