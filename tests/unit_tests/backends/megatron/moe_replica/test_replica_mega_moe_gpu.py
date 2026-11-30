###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MegaMoE layer with replicas on 2 and 4 gfx1250 GPUs (EP 2 / 4), through the real Primus-Turbo MegaMoE kernels,
against the same layer without replicas.

The router sends positive inputs to rank 0's experts. Within one step the outputs, the input gradients and the
experts' weight gradients after the step's backward must match the layer without replicas: with the transfers
synchronous or overlapped, recomputed, in pipeline order (F0 F1 B0 F2 B1 B2), with a plan per micro-batch, and
with the fused wgrad accumulation into bf16 main_grad. When a later micro-batch's hot experts are on the other rank
(``stale``) the step's plan no longer balances it and the layer runs it without replicas (the guard must fire, and
must not in the other per-step cases). Every expert call takes the
weights as two segments over ``L + B`` experts, with replicas or not (the kernels' symmetric buffer is keyed on the
expert count), and the slots hold no gradient after the step.
"""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD, E, TOPK, HIDDEN, FFN, TOKENS = 2, 8, 2, 256, 256, 512  # WORLD: the fewest GPUs a case runs on
TOL = 1e-2  # max |a - b| / max |b|: BF16 GEMMs over different row splits


def _skip_reason():
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        return f"needs {WORLD} GPUs"
    if "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName:
        return "the MegaMoE weight segments run on gfx1250"
    from primus.backends.megatron.core.extensions.mega_moe import (
        _turbo_stages_take_weight_segments,
    )

    if not _turbo_stages_take_weight_segments():
        return "needs a Primus-Turbo whose staged MegaMoE ops take weight segments"
    return None


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))

GLOBAL_ARGS = dict(
    turbo_mega_moe_precision="bf16",
    turbo_mega_moe_wgrad_accum_fusion=None,
    disable_primus_topk_router=False,
    sequence_parallel=False,
    context_parallel_size=1,
    micro_batch_size=1,
    moe_router_force_load_balancing=False,
    moe_use_legacy_grouped_gemm=True,
    use_turbo_grouped_gemm=False,
    enable_primus_turbo=True,
    moe_use_fused_router_with_aux_score=False,
    router_logit_softcapping=None,
    overlap_grad_reduce=False,
    overlap_param_gather=False,
    moe_replica_placement="per_step",
    moe_replica_slots=2,
    moe_replica_min_rows=1,
    moe_replica_min_gain=0.0,
    moe_replica_cost=0,
    moe_replica_block=1,
    moe_replica_replan_above=0.0,
    moe_replica_async_comm=False,
    moe_replica_log_interval=0,
    accumulate_allreduce_grads_in_fp32=True,
    params_dtype=torch.bfloat16,
)

# name -> (replica arguments, the sign added to each micro-batch's inputs, recompute, pipeline order, fused wgrad)
CASES = {
    "replicas": ({}, (1.0, 1.0), False, False, False),
    "replicas_async": ({"moe_replica_async_comm": True}, (1.0, 1.0), False, False, False),
    # the second micro-batch's hot experts are rank 1's: the step's plan (made for rank 0's) no longer balances it
    "stale": ({"moe_replica_min_gain": 0.1}, (1.0, -1.0), False, False, False),
    "recompute": ({}, (1.0, 1.0), True, False, False),
    "pipelined": ({}, (1.0, 1.0, 1.0), False, True, False),
    "per_microbatch": ({"moe_replica_placement": "per_microbatch"}, (1.0, -1.0), False, False, False),
    "no_replicas": ({"moe_replica_min_gain": 1e9}, (1.0, 1.0), False, False, False),
    "fused": (
        {"turbo_mega_moe_wgrad_accum_fusion": True, "accumulate_allreduce_grads_in_fp32": False},
        (1.0, 1.0),
        False,
        False,
        True,
    ),
}


def _mega_layer(planner, world, **args):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer import TransformerConfig
    from megatron.training.global_vars import set_args

    from primus.backends.megatron.core.extensions.mega_moe import (
        PrimusTurboMegaMoELayer,
    )

    set_args(SimpleNamespace(**{**GLOBAL_ARGS, **args}, moe_replica_planner=planner))
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        expert_model_parallel_size=world,
        num_moe_experts=E,
        moe_ffn_hidden_size=FFN,
        moe_router_topk=TOPK,
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=0.0,
        moe_grouped_gemm=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        use_cpu_initialization=True,
        gradient_accumulation_fusion=False,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    mlp = get_gpt_layer_local_spec(num_experts=E, moe_grouped_gemm=False).submodules.mlp
    submodules = mlp.keywords["submodules"] if isinstance(mlp, functools.partial) else mlp.submodules
    pg = ProcessGroupCollection.use_mpu_process_groups()
    return PrimusTurboMegaMoELayer(config, submodules, layer_number=1, pg_collection=pg).cuda()


def _skew_router(*layers):
    # rank 0's experts (0 and 1 hottest) for positive inputs, rank 1's (6 and 7) for negative ones
    for layer in layers:
        with torch.no_grad():
            w = layer.router.weight
            w.zero_()
            w[0], w[1], w[6], w[7] = 0.05, 0.04, -0.05, -0.04


def _worker(rank: int, init_file: str, case: str, world: int):
    import logging

    from megatron.core import parallel_state as ps
    from torch.utils.checkpoint import checkpoint

    from primus.backends.megatron.core.extensions import mega_moe
    from primus.backends.megatron.core.transformer.moe.replica import scheduler as sch
    from primus.core.utils import logger as primus_logger

    if primus_logger._logger is None:
        primus_logger._logger = logging.getLogger("replica_mega_moe_test")
    replica_args, signs, recompute, pipelined, fused = CASES[case]
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        ps.initialize_model_parallel(expert_model_parallel_size=world)
        torch.manual_seed(0)
        ref = _mega_layer(None, world, **replica_args)
        rep = _mega_layer("ultraep", world, **replica_args)
        rep.load_state_dict(ref.state_dict())
        sch._num_microbatches = lambda: len(signs)
        _skew_router(ref, rep)
        gen = torch.Generator().manual_seed(1 + rank)
        inputs = [
            (torch.randn(TOKENS, 1, HIDDEN, generator=gen) + sign).cuda().to(torch.bfloat16) for sign in signs
        ]
        grads = [torch.randn(TOKENS, 1, HIDDEN, generator=gen).cuda().to(torch.bfloat16) for _ in inputs]
        weights = lambda layer: (layer.experts.fc1_weight.weight, layer.experts.fc2_weight.weight)

        def step(layer):
            for w in weights(layer):
                if fused:
                    # what Megatron's DDP sets up: a persistent bf16 main_grad
                    w.main_grad = torch.zeros_like(w)
                    w.grad_added_to_main_grad = False
                else:
                    # a restore can return slot gradients before the owners' first backward creates their grad
                    w.grad = torch.zeros_like(w)
            xs = [x.clone().requires_grad_() for x in inputs]
            outs = []
            for i, x in enumerate(xs):
                out, _ = checkpoint(layer, x, use_reentrant=True) if recompute else layer(x)
                outs.append(out)
                if not pipelined:
                    out.backward(grads[i])
                elif i > 0:
                    outs[i - 1].backward(grads[i - 1])
            if pipelined:
                outs[-1].backward(grads[-1])
            wgrads = [w.main_grad if fused else w.grad for w in weights(layer)]
            return [out.detach() for out in outs], [x.grad for x in xs], wgrads

        want = step(ref)
        calls = []
        stage1 = mega_moe.fused_mega_moe_stage1

        def spy(x, topk_idx, topk_weights, w1, *args, **kwargs):
            calls.append(None if isinstance(w1, torch.Tensor) else sum(s.shape[0] for s in w1))
            return stage1(x, topk_idx, topk_weights, w1, *args, **kwargs)

        sched = rep.replica
        # whether the guard sent a later micro-batch back to the owners
        fell_back = []
        guard = sched._unless_no_gain

        def guard_spy(topk, phys, alloc, counts):
            out = guard(topk, phys, alloc, counts)
            fell_back.append(bool(torch.equal(out, sched._owner_ids(topk).view_as(out))))
            return out

        sched._unless_no_gain = guard_spy
        mega_moe.fused_mega_moe_stage1 = spy
        try:
            got = step(rep)
        finally:
            mega_moe.fused_mega_moe_stage1 = stage1
        assert sched.new_step and sched.mb_in_step == 0, "the step did not end in the last backward"
        L, B = E // world, GLOBAL_ARGS["moe_replica_slots"]
        assert calls == [L + B] * (len(signs) * (2 if recompute else 1)), calls
        if case == "no_replicas":
            assert sched.plan.num_replicas() == 0, sched.plan.num_replicas()
        else:
            assert sched.plan.num_replicas() > 0, "the skewed routing must build replicas"
        if case == "stale":
            assert fell_back and all(fell_back), fell_back
        elif replica_args.get("moe_replica_placement", "per_step") == "per_step" and case != "no_replicas":
            assert fell_back and not any(fell_back), fell_back
        if fused:
            # the kernel took the fused path (a fallback would leave main_grad untouched and the slot hook adding)
            assert all(w.grad_added_to_main_grad for w in weights(rep)), "the wgrad did not go into main_grad"

        def rel(a, b):
            return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)).item()

        for name, a, b in zip(("output", "input grad", "weight grad"), got, want):
            for i, (x, y) in enumerate(zip(a, b)):
                assert rel(x, y) <= TOL, (name, i, rel(x, y))
        for slots in rep.experts._replica_slots:
            assert not bool(slots.main_grad.any()), "slot gradients left after the step"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("case", list(CASES))
def test_mega_moe_layer_with_replicas_matches_without(tmp_path, case, world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(str(tmp_path / "pg_init"), case, world), nprocs=world, join=True)
