###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Combined-1F1B pre-dispatch callable with the fused residual RMSNorm and the router join.

One MoE layer on one GPU: Megatron's pre-dispatch callable (today's path) against the one
that ``fused_residual_rmsnorm.install()`` substitutes, on the same weights, inputs and
incoming gradients. Forward outputs (dispatch tokens, probabilities, the residual kept
for the post-MLP add) and every gradient (layer input, both norm weights, router weight,
attention weights) agree within bf16 rounding of the fused add (relative L2 <= 1e-2).
"""

import os
import socket
from types import SimpleNamespace

import pytest
import torch

# The join-contract test below is pure CPU; the others need a GPU and Primus-Turbo.
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")

RTOL_L2 = 1e-2


class Node:
    """What Megatron's pre-dispatch callable uses of its TransformerLayerNode."""

    def __init__(self):
        self.layer_state = SimpleNamespace(residual=None, shared_expert_output=None, mlp_norm_manager=None)
        self.chunk_state = SimpleNamespace(
            attention_mask=None,
            rotary_pos_emb=None,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            packed_seq_params=None,
            sequence_len_offset=None,
        )
        self.before_detached = []

    def detach(self, t):
        d = t.detach()
        d.requires_grad = t.requires_grad
        self.before_detached.append(t)
        return d


def _teardown_single_rank():
    """Leave no model-parallel state or process group for the tests after this module."""
    import torch.distributed as dist
    from megatron.core import parallel_state

    if parallel_state.model_parallel_is_initialized():
        parallel_state.destroy_model_parallel()
    if dist.is_initialized():
        dist.destroy_process_group()


def init_single_rank():
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0)
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(1, 1, expert_model_parallel_size=1)
    model_parallel_cuda_manual_seed(1234)


def build_layer(hidden=512, heads=8, experts=128, topk=4, expert_ffn=128, seed=0):
    """A GPT-OSS-like MoE layer (local spec) with Turbo RMSNorms in both norm slots."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import TransformerLayer

    from primus.backends.megatron.core.extensions.primus_turbo import PrimusTurboRMSNorm

    torch.manual_seed(seed)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=max(1, heads // 8),
        kv_channels=64,
        ffn_hidden_size=expert_ffn,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        masked_softmax_fusion=False,
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        bf16=True,
        params_dtype=torch.bfloat16,
        num_moe_experts=experts,
        moe_ffn_hidden_size=expert_ffn,
        moe_router_topk=topk,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_token_dispatcher_type="alltoall",
        moe_enable_routing_replay=True,
    )
    spec = get_gpt_layer_local_submodules(num_experts=experts, normalization="RMSNorm")
    layer = TransformerLayer(config, spec).cuda()
    for name in ("input_layernorm", "pre_mlp_layernorm"):
        norm = PrimusTurboRMSNorm(hidden, eps=1e-6, params_dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            norm.weight.copy_(1 + 0.1 * torch.randn(hidden, device="cuda"))
        setattr(layer, name, norm)
    with torch.no_grad():
        layer.mlp.router.weight.normal_(0, 0.02)
    return layer.train()


def install_patches():
    """The target regime's patches: BF16 router backward, the join, PRIMUS_FUSED_RESIDUAL_NORM=1."""
    from megatron.core.transformer.moe import moe_utils

    from primus.backends.megatron.core.extensions import (
        fused_residual_rmsnorm,
        router_grad_merge,
    )
    from primus.backends.megatron.patches.moe_patches import (
        router_bwd_bf16_patches as rb,
    )

    fn = moe_utils.RouterGatingLinearFunction
    if not getattr(fn, "_primus_router_bwd_bf16_patched", False):
        original_backward = fn.backward

        def backward(ctx, grad_output):
            if not rb._uses_bf16_router_backward(ctx, moe_utils.te_general_gemm):
                return original_backward(ctx, grad_output)
            return rb._router_backward_bf16(ctx, grad_output, te_general_gemm=moe_utils.te_general_gemm)

        fn.backward = staticmethod(backward)
        fn._primus_router_bwd_bf16_patched = True
    assert router_grad_merge.install(rb._uses_bf16_router_backward)
    assert fused_residual_rmsnorm.install()


def pre_dispatch_pair(layer):
    """(today's pre-dispatch callable, the fused one) for ``layer``."""
    from megatron.core.models.common.fine_grained_callables import build_layer_callables

    fused = build_layer_callables(layer)[0][0]
    return fused.megatron_pre_dispatch, fused


def run_unit(layer, callable_, x, grads=None, route=None):
    """Forward and backward of one pre-dispatch call; returns outputs and gradients.

    ``grads`` are the incoming gradients of (tokens, probs, residual); random when None.
    ``route``: top-k indices to replay; the call's own top-k is returned as ``out["topk"]``.
    A bf16-level change of the router input flips near-tied top-k choices, which reorders
    the dispatched tokens, so the comparison replays today's routing on the fused path."""
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    replay = layer.mlp.router.router_replay
    replay.clear_indices()
    if route is None:
        replay.set_router_replay_action(RouterReplayAction.RECORD)
    else:
        replay.set_target_indices(route)
        replay.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
    node = Node()
    layer.zero_grad(set_to_none=True)
    xi = x.detach().requires_grad_()
    tokens, probs = callable_(node, xi)
    topk = replay.get_recorded_indices() if route is None else route
    replay.clear_router_replay_action()
    residual = node.before_detached[0]
    if grads is None:
        g = torch.Generator(device="cuda").manual_seed(7)
        grads = [
            torch.randn(t.shape, device="cuda", dtype=t.dtype, generator=g) for t in (tokens, probs, residual)
        ]
    torch.autograd.backward([tokens, probs, residual], grads)
    out = dict(tokens=tokens.detach(), probs=probs.detach(), residual=residual.detach(), dx=xi.grad)
    for name, p in layer.named_parameters():
        if p.grad is not None:
            out["d." + name] = p.grad.detach().clone()
    return out, topk


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@pytest.fixture(scope="module")
def patched():
    pytest.importorskip("primus_turbo")
    """Install the patches for this module only; restore Megatron and Primus state afterwards."""
    from megatron.core.models.common import fine_grained_callables as common_callables
    from megatron.core.models.gpt import fine_grained_callables as gpt_callables
    from megatron.core.transformer.moe import moe_layer, moe_utils
    from megatron.core.transformer.transformer_layer import TransformerLayer

    from primus.backends.megatron.core.extensions import (
        fused_residual_rmsnorm,
        router_grad_merge,
    )
    from primus.backends.megatron.core.extensions.primus_turbo import PrimusTurboRMSNorm

    patched_attrs = [
        (moe_layer.MoELayer, ("forward", "_primus_router_grad_merge")),
        (moe_utils.RouterGatingLinearFunction, ("forward", "backward", "_primus_router_bwd_bf16_patched")),
        (PrimusTurboRMSNorm, ("forward", "_fused_residual_patched")),
        (TransformerLayer, ("forward", "_fused_residual_patched")),
        (gpt_callables, ("build_transformer_layer_callables",)),
        (common_callables, ("build_transformer_layer_callables",)),
        (fused_residual_rmsnorm, ("_INSTALLED",)),
    ]
    missing = object()
    saved = {
        (owner, name): vars(owner).get(name, missing) for owner, names in patched_attrs for name in names
    }
    saved_state = {
        name: dict(getattr(router_grad_merge, name)) for name in ("_ORIGINALS", "_STATE", "_STATS")
    }
    saved_env = os.environ.get("PRIMUS_FUSED_RESIDUAL_NORM")
    os.environ["PRIMUS_FUSED_RESIDUAL_NORM"] = "1"
    try:
        init_single_rank()
        install_patches()
        yield
    finally:
        _teardown_single_rank()
        for (owner, name), value in saved.items():
            if value is missing:
                if name in vars(owner):
                    delattr(owner, name)
            else:
                setattr(owner, name, value)
        for name, value in saved_state.items():
            getattr(router_grad_merge, name).clear()
            getattr(router_grad_merge, name).update(value)
        if saved_env is None:
            os.environ.pop("PRIMUS_FUSED_RESIDUAL_NORM")
        else:
            os.environ["PRIMUS_FUSED_RESIDUAL_NORM"] = saved_env


@requires_gpu
def test_fused_pre_dispatch_matches_today(patched):
    from primus.backends.megatron.core.extensions import router_grad_merge

    layer = build_layer()
    today, fused = pre_dispatch_pair(layer)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(256, 2, layer.config.hidden_size, device="cuda", dtype=torch.bfloat16, generator=g)

    ref, route = run_unit(layer, today, x)
    before = dict(router_grad_merge.stats())
    got, _ = run_unit(layer, fused, x, route=route)
    after = router_grad_merge.stats()

    assert ref.keys() == got.keys(), (sorted(ref), sorted(got))
    assert "d.mlp.router.weight" in got and "d.pre_mlp_layernorm.weight" in got
    for name, t in got.items():
        assert torch.isfinite(t.float()).all(), name
    errs = {k: rel_l2(got[k], ref[k]) for k in ref}
    assert all(v <= RTOL_L2 for v in errs.values()), errs
    # the fused callable ran the join (no reference fallback, not disabled)
    assert after["fused"] == before["fused"] + 1, (before, after)
    assert not after["disabled"]


@requires_gpu
def test_layers_outside_the_guards_keep_megatron_callable(patched):
    from primus.backends.megatron.core.extensions import fused_residual_rmsnorm

    layer = build_layer()
    assert fused_residual_rmsnorm._c1f1b_can_fuse(layer)
    layer.cuda_graphs = [object()]  # Transformer Engine graph replay
    assert not fused_residual_rmsnorm._c1f1b_can_fuse(layer)
    layer.cuda_graphs = []
    layer.recompute_pre_mlp_layernorm = True
    assert not fused_residual_rmsnorm._c1f1b_can_fuse(layer)


def test_join_allows_attention_only_local_graphs():
    pytest.importorskip("megatron.core.transformer.enums")
    from megatron.core.transformer.enums import CudaGraphModule

    from primus.backends.megatron.core.extensions.router_grad_merge import (
        _graphs_allow_join,
    )

    attn_local = SimpleNamespace(cuda_graph_impl="local", cuda_graph_modules=[CudaGraphModule.attn])
    assert _graphs_allow_join(attn_local, attn_graph_ok=True)
    assert not _graphs_allow_join(attn_local, attn_graph_ok=False)
    router_local = SimpleNamespace(
        cuda_graph_impl="local", cuda_graph_modules=[CudaGraphModule.attn, CudaGraphModule.moe_router]
    )
    assert not _graphs_allow_join(router_local, attn_graph_ok=True)
    attn_te = SimpleNamespace(cuda_graph_impl="transformer_engine", cuda_graph_modules=[CudaGraphModule.attn])
    assert not _graphs_allow_join(attn_te, attn_graph_ok=True)
    assert _graphs_allow_join(SimpleNamespace(cuda_graph_impl="none", cuda_graph_modules=[]), False)
    # a config without cuda_graph_modules (an older Megatron) is refused, not an AttributeError
    assert not _graphs_allow_join(SimpleNamespace(cuda_graph_impl="local"), attn_graph_ok=True)
