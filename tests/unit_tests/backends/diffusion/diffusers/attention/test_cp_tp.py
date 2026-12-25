###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Context parallelism x tensor parallelism on CPU (gloo, fp32, tiny Qwen-Image; see ``test_cp_tp_worker.py``).

The CP groups are axes of the one main mesh ``(dp_replicate, dp_shard, ring, ulysses, tp)`` (TP innermost), so the CP ranks
are strided by ``tp`` and diffusers' ``ContextParallelConfig`` is given that mesh. The equivalence cases compare loss,
step-0 gradients and weights with the single-process run."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.attention import (  # noqa: E402
    test_cp_tp_worker as worker,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(case, dp=1, cp=2, ring=1, tp=2, rep=1, model="qwen"):
    world = dp * cp * tp
    mp.spawn(
        worker.run,
        args=(world, _free_port(), case, dict(dp=dp, cp=cp, ring=ring, tp=tp, rep=rep, model=model)),
        nprocs=world,
        join=True,
    )


@pytest.mark.parametrize(
    "kw",
    [
        dict(cp=2, tp=2),  # ulysses 2 x tp 2: CP groups {0,2} {1,3}
        dict(cp=2, ring=2, tp=2),  # ring 2 x tp 2
        dict(dp=2, cp=2, tp=2),  # dp 2 x ulysses 2 x tp 2 (8 ranks)
        dict(cp=4, ring=2, tp=2),  # ring 2 x ulysses 2 x tp 2 (8 ranks): both CP axes and TP
    ],
    ids=["u2_tp2", "r2_tp2", "dp2_u2_tp2", "r2u2_tp2"],
)
def test_the_cp_groups_are_axes_of_the_main_mesh_strided_by_tp(kw):
    _spawn("mesh", **kw)


def test_cp2_x_tp2_loss_gradients_and_weights_equal_the_single_process_run():
    """dp 1 x cp 2 x tp 2 (4 ranks): the CP split/gather hooks (260) compose with the head-sharded TP plan (270) and FSDP2."""
    _spawn("equiv", dp=1, cp=2, tp=2)


@pytest.mark.parametrize("model", ["wan", "wan_pt"], ids=["wan", "wan_per_token_timestep"])
def test_wan_cp2_x_tp2_loss_gradients_and_weights_equal_the_single_process_run(model):
    """The CP x TP pairing on the tiny real ``PrimusWanTransformer``: Wan's CP plan (split at ``blocks.0`` and the ``rope``
    outputs, gather at ``proj_out``, the root ``timestep`` split for per-token timesteps) with the head-sharded TP plan and FSDP2.
    ``wan_per_token_timestep`` feeds a ``[1, seq]`` timestep (TI2V layout), so dropping the plan's ``timestep`` split fails.
    """
    _spawn("equiv", dp=1, cp=2, tp=2, model=model)


def test_dp2_x_cp2_without_tp_still_matches_the_single_process_run():
    """Regression: dp 2 x cp 2 x tp 1 through the engine on the new 5-axis mesh."""
    _spawn("equiv", dp=2, cp=2, tp=1)


@pytest.mark.parametrize(
    "kw",
    [
        dict(dp=2, cp=2, tp=2),  # dp_shard 2 x cp 2 x tp 2: the divide factor really divides (dp_size 2)
        dict(dp=2, cp=2, tp=1, rep=2),  # HSDP: dp_replicate 2 x dp_shard 1 x cp 2 (4 ranks)
        dict(dp=2, cp=2, tp=2, rep=2),  # HSDP x CP x TP: dp_replicate 2 x cp 2 x tp 2 (8 ranks)
        dict(dp=4, cp=2, tp=1, rep=2),  # HSDP with dp_shard 2: dp_replicate 2 x dp_shard 2 x cp 2 (8 ranks)
    ],
    ids=["dp2_cp2_tp2", "hsdp2_cp2", "hsdp2_cp2_tp2", "hsdp2x2_cp2"],
)
def test_dp_greater_than_one_loss_gradients_and_weights_equal_the_single_process_run(kw):
    """dp > 1 together with CP (and TP, and HSDP): the FSDP gradient divide factor (``dp_size``) is not 1 here, and the
    mixed-mesh grad norm (clipping is active, ``max_grad_norm=0.05``) groups non-TP parameters on ``dp_shard_cp`` and TP
    parameters on the FSDP x TP mesh. gloo with ``set_force_sum_reduction_for_comms(True)`` is NOT the RCCL PREMUL_SUM
    path: it checks the factor arithmetic and the mesh wiring, and the HSDP divide factor on RCCL is not covered here.
    """
    _spawn("equiv", **kw)


def test_cp_peers_and_tp_peers_draw_identical_data_and_noise_and_dp_ranks_differ():
    _spawn("hash", dp=2, cp=2, tp=2)


def test_enable_context_parallel_without_the_main_mesh_refuses_a_world_larger_than_the_cp_group():
    """4 ranks, cp 2, no ``set_parallel_mesh``: a private mesh would put the wrong ranks in a CP group, so it raises."""
    _spawn("refuse_nomesh", dp=1, cp=2, tp=2)


def test_enable_context_parallel_refuses_degrees_that_differ_from_the_mesh_layout():
    _spawn("refuse_mismatch", dp=1, cp=2, tp=1)
