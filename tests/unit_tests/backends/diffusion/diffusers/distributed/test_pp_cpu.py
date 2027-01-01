###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pipeline parallelism on CPU: 2- and 4-process gloo runs of the tiny 4-block Wan through ``PipelineEngine``
(FSDP2 per stage) against one-process gradient accumulation: loss, global gradient norm with the clip active, every
gradient, noise-generator state and final weights; the FSDP2 state and the collectives per step (one all-gather and one
reduce-scatter per FSDP group, not times M); checkpoint resume under the same layout (another layout is refused), export,
replay, buffering, bf16, non-finite handling, the mixed-shape refusal and the trainer end to end (see ``pp_worker.py``;
the same worker runs on nccl as the GPU smoke)."""

import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    pp_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

SPAWN_TIMEOUT_S = (
    pp_worker.SPAWN_TIMEOUT_S
)  # joined with a deadline: a deadlocked pipeline fails, it does not hang


def _spawn(case, world, root=None):
    return pp_worker.spawn_case(case, world, root, device="cpu")


@pytest.mark.parametrize(
    "case",
    ["pp2_gpipe", "pp2_1f1b", "pp2_1f1b_m4"],
    ids=["gpipe_m2", "1f1b_m2", "1f1b_m4"],
)
def test_pp2_loss_norm_gradients_and_weights_equal_the_single_process_run(case):
    """Gradients, global clip norm, loss on every rank, buffering contract, closure calls and generator state."""
    _spawn(case, 2)


def test_pp4_one_block_per_stage_equals_the_single_process_run():
    """four stages, a middle stage's pass-through gradients reach the embedders of stage 0."""
    _spawn("pp4", 4)


def test_pp4_uneven_block_split_plan_and_equivalence():
    """6 blocks over 4 stages as 2/1/1/2: each stage holds its slice, loss, norm, every gradient and the weights equal the single-process run."""
    _spawn("pp4_uneven", 4)


def test_pp3_first_and_last_stage_of_two_blocks_equals_the_single_process_run():
    """8 blocks over 3 stages with first_stage_blocks = last_stage_blocks = 2 (2/4/2, balance: cost): step-0 per-micro-batch
    losses bitwise the one-process run's, every gradient within 1e-6, norm, weights and generator state as in the other cases.
    """
    _spawn("pp3_first_last2", 3)


def test_pp2_x_dp2_fsdp_stage_roots_equal_the_single_process_run_with_the_policy_defaults():
    """reshard_after_forward false from the perf policy, not hand-set."""
    _spawn("pp2_dp2", 4)


def test_pp2_x_dp2_issues_one_all_gather_and_one_reduce_scatter_per_group_also_with_m4():
    """The counts do not scale with M (M = 4 here, M = 2 above) and the FSDP groups stay gathered."""
    _spawn("pp2_dp2_m4", 4)


def test_mixed_latent_shapes_make_every_rank_raise_together():
    """Mismatched shapes: one data-parallel index gets another shape: all four ranks raise, none waits for the others."""
    _spawn("shapes", 4)


def test_a_stage_module_that_is_not_an_fsdp_root_is_refused_when_the_schedule_is_built():
    """A stage module that is not an FSDP root is refused."""
    _spawn("fsdp_guard", 2)


def test_resume_under_another_pipeline_layout_or_without_a_layout_record_is_refused():
    """A checkpoint written under another stage layout is refused on resume."""
    _spawn("ckpt_layout", 4)


def test_pp2_x_dp2_with_force_sum_reduction_and_the_local_shard_optimizer():
    """The the gloo-safe reduce mode with GPipe and optimizer.impl auto (local_shard)."""
    _spawn("pp2_dp2_forcesum", 4)


def test_pp2_x_hsdp_equals_the_single_process_run():
    """dp_replicate 2 (the 2-D FSDP mesh per stage)."""
    _spawn("pp2_hsdp", 4)


def test_activation_checkpointing_under_pp_counts_skip_last_blocks_over_all_blocks():
    """plain AC with the last block skipped: the grads still equal the single-process run, and the unwrapped block
    is the model's last one (on the last stage), not each stage's."""
    _spawn("pp2_ac", 2)


@pytest.mark.parametrize("case,world", [("pp2_dynamic", 2), ("pp2_dp2_dynamic", 4)])
def test_dynamic_stage_metadata_fallback_gives_the_same_result_with_one_extra_loss_call(case, world):
    """Dynamic metadata: torch infers the metadata at step 1 (M + 1 closure calls there); the index closure keeps the result."""
    _spawn(case, world)


def test_mesh_groups_of_a_pp2_x_dp2_world():
    _spawn("mesh", 4)


def test_noise_replay_on_the_last_stage_is_bitwise_the_predrawn_noise_also_after_a_reseed():
    """Noise and sigma replay on the last stage."""
    _spawn("replay", 2)


def test_micro_batch_buffering_contract_and_a_dropped_half_accumulation():
    """M - 1 zero returns, optimizer_zero_grad drops a half accumulation, one latent shape per run."""
    _spawn("buffer", 2)


def test_data_ending_mid_accumulation_drops_the_buffer_and_ends_the_run():
    """Data ending in the middle of an accumulation."""
    _spawn("exhaust", 2)


def test_cpu_autocast_bf16_smoke_with_dry_run_stage_metadata():
    """CPU autocast bf16."""
    _spawn("bf16", 2)


def test_a_non_finite_gradient_on_one_stage_is_skipped_or_raised_by_every_stage():
    """A non-finite gradient on one stage."""
    _spawn("nonfinite", 2)


def test_export_yields_every_stage_on_rank_zero_and_loads_with_stock_diffusers():
    """get_per_tensor_param / write_export / save_pretrained under PP2 x DP2."""
    _spawn("export", 4)


def test_checkpoint_resumes_exactly_under_pp2_x_dp2():
    """Checkpoint save and resume. A PP to PP1 reload is not supported (the optimizer state is keyed by parameter name under PP)."""
    with tempfile.TemporaryDirectory() as d:
        _spawn("ckpt", 4, d)


def test_each_pipeline_stage_resumes_its_own_process_wide_random_stream():
    """Stages that draw different amounts each save and load their own state; a stage's file missing from such a
    checkpoint is refused, and a checkpoint from before, with stage 0's file only, still loads with a warning on the
    later stages."""
    with tempfile.TemporaryDirectory() as d:
        _spawn("ckpt_rng", 4, d)


def test_trainer_runs_pp2_end_to_end_with_final_export():
    with tempfile.TemporaryDirectory() as d:
        tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=pp_worker.LAYERS)).save_pretrained(d + "/model")
        _spawn("trainer", 2, d)


def test_trainer_refuses_a_multi_shape_data_index_under_pp_at_init():
    """Mismatched shapes: the shape table of the data index is checked at setup, on every rank, before any step."""
    with tempfile.TemporaryDirectory() as d:
        tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=pp_worker.LAYERS)).save_pretrained(d + "/model")
        _spawn("trainer_shapes", 2, d)
