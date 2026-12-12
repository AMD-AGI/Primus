###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pipeline x expert parallelism on CPU: 4- and 8-process gloo runs of the tiny Nucleus-Image MoE through ``PipelineEngine``
(FSDP2 per stage, the expert mesh carved per stage) against one-process gradient accumulation with replicated experts: loss,
global gradient norm with the clip active, every gradient (expert gradients gathered over the stage's expert mesh), noise-generator
state, final weights and export; a stage with no MoE layer; checkpoint resume; the trainer end to end (see ``ppep_worker.py``; the
same worker runs on nccl as the GPU smoke cases, not run yet)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ppep_worker,
)


def _spawn(case, root=None):
    return ppep_worker.spawn_case(case, ppep_worker.case_world(case), root, device="cpu")


@pytest.mark.parametrize("case", ["pp2_dp2_ep2", "pp2_dp2_ep2_gpipe"], ids=["1f1b", "gpipe"])
def test_pp2_x_dp2_x_ep2_equals_the_single_process_run(case):
    """Two stages of two ranks; each stage's expert mesh is its own two ranks (ep_shard 1); M 2; both schedules."""
    _spawn(case)


def test_pp2_x_dp2_x_ep2_with_activation_checkpointing():
    """The recompute re-runs the stage's all-to-alls on every expert-parallel peer in the same order."""
    _spawn("pp2_dp2_ep2_ac")


def test_pp2_x_dp4_x_ep2_reduces_the_expert_gradient_over_ep_shard_and_divides_by_dp():
    """ep_shard 2 on each stage: the divide factor is the stage's dp (4), not ep_shard (2); the gloo force-sum path."""
    _spawn("pp2_dp4_ep2")


def test_pp2_x_dp4_x_ep4_equals_the_single_process_run():
    _spawn("pp2_dp4_ep4")


def test_pp4_with_a_dense_only_first_stage_equals_the_single_process_run():
    """Block 0 is dense: stage 0 holds no experts and no expert FSDP unit, the other three stages each hold one MoE layer."""
    _spawn("pp4_dp2_ep2")


def test_export_gathers_every_stage_with_full_experts_and_loads_with_stock_from_pretrained():
    _spawn("export")


def test_checkpoint_saved_under_pp2_x_ep2_resumes_to_the_uninterrupted_run():
    _spawn("ckpt")


def test_trainer_runs_pp2_x_ep2_end_to_end():
    """setup / init / train / final export through DiffusersTrainer: mesh from parallelism.pp_size and ep_size, policy pins,
    expert DTensors per stage, finite losses, stock from_pretrained of the export."""
    _spawn("trainer")


def test_trainer_refuses_a_multi_shape_data_index_under_pp_x_ep_at_init():
    _spawn("trainer_shapes")
