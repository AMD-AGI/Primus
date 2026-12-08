###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark's MoE layer with replicas on 2 GPUs (EP 2), through the real Primus-Turbo DeepEP dispatcher and grouped
linears, against the same layer without replicas.

The layer dispatches its tokens at the latent width (``moe_latent_size``, not the hidden size) after its own
``preprocess``, and its experts apply ``post_expert_norm``, one weight shared by every expert, to the replica rows
too. One step of two micro-batches whose hot experts sit on different EP ranks, planned once per step or once per
micro-batch, and with the layer recomputed: the outputs, the input gradients and the gradient of every parameter of
the layer must match the layer without replicas. The experts' gradients are compared on each rank; the other
parameters' gradients summed over the EP ranks, as their data-parallel reduction does: ``post_expert_norm`` runs on
the rank that computes a row, so with replicas part of its gradient moves to the replicas' ranks.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.unit_tests.backends.megatron.moe_replica.test_replica_moe_layer_gpu import (
    FFN,
    GLOBAL_ARGS,
    HIDDEN,
    TOKENS,
    TOL,
    TOPK,
    WORLD,
    E,
    _skew_router,
    _skip_reason,
)

pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))

LATENT = HIDDEN // 2

# name -> (replica arguments on top of GLOBAL_ARGS, recompute the layer)
CASES = {
    "per_step": ({"moe_replica_placement": "per_step"}, False),
    "per_microbatch": ({}, False),
    "per_step_recompute": ({"moe_replica_placement": "per_step"}, True),
}


def _muse_moe_layer(planner, **args):
    from megatron.core.transformer.moe import moe_layer
    from megatron.core.transformer.spec_utils import build_module
    from megatron.training.global_vars import set_args

    from primus.backends.megatron.core.extensions import (
        transformer_engine_spec_provider as spec_provider,
    )
    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboDeepEPTokenDispatcher,
    )
    from primus.backends.megatron.core.models.muse_spark.muse_spark_layer_specs import (
        get_muse_spark_moe_spec,
    )
    from primus.backends.megatron.core.models.muse_spark.muse_spark_transformer_config import (
        MuseSparkTransformerConfig,
    )

    set_args(SimpleNamespace(**{**GLOBAL_ARGS, **args}, moe_replica_planner=planner))
    moe_layer.MoEFlexTokenDispatcher = PrimusTurboDeepEPTokenDispatcher
    provider = spec_provider.PrimusTurboSpecProvider()
    provider.cfg = SimpleNamespace(
        **{
            **vars(spec_provider._build_default_primus_args()),
            "enable_primus_turbo": True,
            "use_turbo_grouped_gemm": True,
        }
    )
    spec = get_muse_spark_moe_spec(provider, grouped_gemm=True)
    config = MuseSparkTransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        ffn_hidden_size=FFN,
        num_attention_heads=4,
        num_moe_experts=E,
        moe_ffn_hidden_size=FFN,
        moe_latent_size=LATENT,
        moe_router_topk=TOPK,
        moe_router_dtype="fp32",
        moe_router_score_function="sigmoid",
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="flex",
        moe_enable_deepep=True,
        moe_aux_loss_coeff=0.0,
        expert_model_parallel_size=WORLD,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=False,
    )
    return build_module(spec, config=config).cuda()


def _worker(rank: int, init_file: str, case: str):
    from megatron.core import parallel_state as ps
    from torch.utils.checkpoint import checkpoint

    from primus.backends.megatron.core.transformer.moe.replica import scheduler as sch

    replica_args, recompute = CASES[case]
    signs = (1.0, -1.0)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        ps.initialize_model_parallel(expert_model_parallel_size=WORLD)
        torch.manual_seed(0)
        ref = _muse_moe_layer(None)
        rep = _muse_moe_layer("ultraep", **replica_args)
        rep.load_state_dict(ref.state_dict())
        sch.attach(rep)  # what the megatron.moe.replica_attach patch does once the layer is built
        sch._num_microbatches = lambda: len(signs)
        _skew_router(ref, rep)
        assert rep.token_dispatcher.config.hidden_size == LATENT
        gen = torch.Generator().manual_seed(1 + rank)
        inputs = [
            (torch.randn(TOKENS, 1, HIDDEN, generator=gen) + sign).cuda().to(torch.bfloat16) for sign in signs
        ]
        grads = [torch.randn(TOKENS, 1, HIDDEN, generator=gen).cuda().to(torch.bfloat16) for _ in inputs]

        def step(layer):
            # under Megatron's DDP the owners have a main_grad from the start (see test_replica_moe_layer_gpu.py)
            for linear in (layer.experts.linear_fc1, layer.experts.linear_fc2):
                linear.weights.grad = torch.zeros_like(linear.weights)
            xs = [x.clone().requires_grad_() for x in inputs]
            outs = []
            for x, g in zip(xs, grads):
                out, _ = checkpoint(layer, x, use_reentrant=True) if recompute else layer(x)
                out.backward(g)
                outs.append(out.detach())
            params = {name: p.grad for name, p in layer.named_parameters() if p.requires_grad}
            return outs, [x.grad for x in xs], params

        want = step(ref)
        got = step(rep)
        sched = rep.token_dispatcher.replica
        per_step = replica_args.get("moe_replica_placement") == "per_step"
        assert sched.num_plans == (1 if per_step else len(signs)), sched.num_plans
        assert sched.plan.num_replicas() > 0, "the skewed routing must build replicas"
        assert sched.new_step and sched.mb_in_step == 0, "the step did not end in the last backward"

        def rel(a, b):
            return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)).item()

        for name, a, b in zip(("output", "input grad"), got[:2], want[:2]):
            for i, (x, y) in enumerate(zip(a, b)):
                assert rel(x, y) <= TOL, (name, i, rel(x, y))
        assert got[2].keys() == want[2].keys(), (sorted(got[2]), sorted(want[2]))
        norm = "post_expert_norm.weight"
        assert norm in want[2], sorted(want[2])
        moved = torch.tensor(rel(got[2][norm], want[2][norm]), device="cuda")
        dist.all_reduce(moved, op=dist.ReduceOp.MAX)
        assert (
            moved.item() > TOL
        ), "the replica rows must move part of the post_expert_norm gradient to other ranks"
        for name, y in want[2].items():
            x = got[2][name]
            assert x is not None and y is not None, name
            if not name.startswith("experts."):
                x, y = x.clone(), y.clone()
                dist.all_reduce(x, group=ps.get_expert_model_parallel_group())
                dist.all_reduce(y, group=ps.get_expert_model_parallel_group())
            assert rel(x, y) <= TOL, (name, rel(x, y))
        for linear in (rep.experts.linear_fc1, rep.experts.linear_fc2):
            assert not bool(linear._replica_slots.main_grad.any()), "slot gradients left after the step"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("case", list(CASES))
def test_muse_spark_moe_layer_with_replicas_matches_without(tmp_path, case):
    mp.spawn(_worker, args=(str(tmp_path / "pg_init"), case), nprocs=WORLD, join=True)
