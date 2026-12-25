###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Expert parallelism (EP v1) on CPU: 2- and 4-process gloo runs of a tiny Nucleus-Image MoE (3 MoE blocks, 8 experts) through
the real engine hooks (experts as DTensors over ``ep``, FSDP2 over ``ep_shard``, dense parameters FSDP2 over the data-parallel
group) against one-process gradient accumulation with replicated experts: loss, global gradient norm with the clip active,
every gradient, routing, noise-generator state, final weights and export; the equal-split contract; the checkpoint resumed
under another expert placement (see ``ep_worker.py``; the same worker runs on nccl as the EP smoke)."""

import tempfile

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)


def _spawn(case, root=None):
    return ep_worker.spawn_case(case, ep_worker.case_world(case), root, device="cpu")


def test_ep2_equals_the_replicated_expert_run():
    """dp 2, ep_shard 1 (size-1 FSDP group on the experts), M 2 (gradient accumulation), routing and the clip."""
    _spawn("ep2")


def test_ep4_equals_the_replicated_expert_run():
    """dp 4, one expert per two..: ep 4 owns 2 of 8 experts per rank."""
    _spawn("ep4")


def test_ep2_x_ep_shard2_divides_the_expert_gradient_by_the_data_parallel_size():
    """the divide factor is dp (4), not ep_shard (2); gloo runs the sum-reduce mode; the local_shard optimizer."""
    _spawn("ep2_shard2")


def test_ep2_x_ep_shard2_with_the_foreach_optimizer():
    """The conservative policy's default optimizer.impl (torch) on DTensors of two meshes."""
    _spawn("ep2_shard2_torch")


def test_activation_checkpointing_under_ep():
    """the recompute re-runs the same two all-to-alls on every rank."""
    _spawn("ep2_ac")


def test_zero2_under_ep():
    _spawn("ep2_zero2")


def test_model_router_dtype_under_ep():
    """router_dtype: model keeps the stock Linear (the fp32 gate is not applied)."""
    _spawn("ep2_model_router")


def test_all_to_all_plus_bmm_equals_the_for_loop_experts():
    """forward, input gradient and expert weight gradient."""
    _spawn("dispatch")


def test_experts_are_initialised_identically_and_placed_contiguously():
    """"""
    _spawn("init")


@pytest.mark.parametrize("case", ["local_init_ep2", "local_init_ep4"])
def test_local_expert_init_equals_the_sliced_full_init(case):
    """per-rank constructed experts are the E/ep share and equal the same rows of the full-model init (fp32 exact)."""
    _spawn(case)


def test_local_checkpoint_load_reads_only_the_local_expert_rows():
    """a safetensors checkpoint read per rank; the gathered tensors equal the full (non-EP) load."""
    _spawn("local_ckpt")


def test_a_mixed_local_batch_makes_every_rank_raise_together():
    _spawn("shape")


def test_expert_mesh_axes_are_slices_of_one_mesh():
    _spawn("mesh")


def test_trainer_runs_ep2_end_to_end():
    """setup / init / train through DiffusersTrainer: mesh from parallelism.ep_size, policy pins, expert DTensors, fp32 router."""
    _spawn("trainer")


def test_trainer_refuses_a_multi_shape_data_index_under_ep_at_init():
    _spawn("trainer_shapes")


def test_checkpoint_saved_under_ep2_resumes_under_ep4_and_without_ep():
    """expert DTensors resharded by name."""
    with tempfile.TemporaryDirectory() as d:
        _spawn("ckpt_a", d)
        _spawn("ckpt_b", d)
        _spawn("ckpt_c", d)


def test_bf16_autocast_routes_the_same_tokens_at_ep1_and_ep2():
    """the router is fp32 whatever ep_size, so the first MoE layer picks the same tokens under bf16 autocast."""
    _spawn("bf16_routing")


def test_a_failing_rank_fails_the_case_at_once_instead_of_hanging_its_peers():
    """The harness aborts the group: rank 1 raises, rank 0 waits in a barrier, the case ends in seconds, not at the timeout."""
    import time

    t0 = time.monotonic()
    with pytest.raises(Exception) as info:
        ep_worker.spawn_case("failfast", 2, None, device="cpu", timeout_s=240)
    assert not isinstance(info.value, TimeoutError), info.value
    assert time.monotonic() - t0 < 120


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
def test_each_example_yaml_runs_two_real_trainer_steps(ep_size):
    """The example YAML options (layout, policy, router, metrics) through setup / init / train of DiffusersTrainer, tiny model, gloo
    on ep_size processes.
    """
    _spawn(f"yaml_ep{ep_size}")


def test_the_ep2_yaml_equals_the_same_run_without_ep_and_the_loss_falls():
    _spawn("yaml_ep_vs_ref")


def test_ep8_equals_the_replicated_expert_run():
    """The example EP8 layout: dp 8, ep_shard 1, one expert per EP rank."""
    _spawn("ep8")


def test_ep4_x_ep_shard2_equals_the_replicated_expert_run_on_8_ranks():
    """The example EP4 x ep_shard 2 layout: the divide factor is dp (8), not ep_shard (2)."""
    _spawn("ep4_shard2")


def test_main_shares_one_directory_so_the_resume_cases_load_a_real_checkpoint():
    """The resume cases read the checkpoint the case before them wrote, so they share one directory: a case in a directory
    of its own finds no complete checkpoint. In order, in one directory, they pass; ckpt_b alone (no checkpoint written
    before it) fails, so the pass is a real load.
    """
    assert ep_worker.main(["--device", "cpu", "--cases", "resume", "--timeout-s", "300"]) == 0
    assert ep_worker.main(["--device", "cpu", "--cases", "ckpt_b", "--timeout-s", "300"]) == 1
