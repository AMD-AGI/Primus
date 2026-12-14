###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""bfsmall: residual adds folded into the neighbouring RMSNorms (``PRIMUS_BFS_RESNORM=1``).

Megatron's layer computes ``h = bda(y, r)`` (an Inductor add kernel) and then ``n = norm(h)``; the backward adds
the norm's input gradient and the residual gradient of ``h`` in a separate bf16 add. Here the bias-dropout-add of
a layer hands ``(y, r)`` to the norm that consumes its result (``pre_mlp_layernorm`` of the same layer for the
attention add, ``input_layernorm`` of the next layer for the MLP add), which runs ``bfs_resnorm`` and returns
``(n, h)`` -- the tuple form Megatron's TransformerLayer already accepts (``(output, residual)``). The MoE input
norm also returns a second view of ``n`` for the router (``PRIMUS_BFS_RESNORM_ROUTER=1``, default on with
RESNORM), so the router and expert input gradients are added inside the norm backward instead of by autograd.

Bit-identical by construction (see ``bfs_resnorm``). Falls back to the original add per call whenever a
precondition fails (bias, dropout > 0, dtype / shape mismatch, no grad). The last layer's MLP add (into the
final norm) is left alone.
"""

import os

import torch

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0

_STATS = dict(fused=0, fallback=0, router_alias=0)


def _router_alias_enabled() -> bool:
    return os.getenv("PRIMUS_BFS_RESNORM_ROUTER", "1") == "1"


def _wrap_bda(orig_bda, target_norm):
    def bda(training, fused):
        fn = orig_bda(training, fused)

        def run(x_with_bias, residual, prob):
            x, bias = x_with_bias
            if (
                training
                and bias is None
                and float(prob) == 0.0
                and torch.is_grad_enabled()
                and getattr(target_norm, "_bfs_pending", None) is None
                and isinstance(x, torch.Tensor)
                and isinstance(residual, torch.Tensor)
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and x.shape == residual.shape
            ):
                target_norm._bfs_pending = residual
                _STATS["fused"] += 1
                return x
            _STATS["fallback"] += 1
            from primus.backends.megatron.core.fusions.bfs_resnorm import materialize

            return fn((materialize(x), bias), residual, prob)

        return run

    return bda


def _norm_forward_factory(orig_forward):
    from primus.backends.megatron.core.fusions import bfs_resnorm as _bfs

    bfs_resnorm = _bfs.bfs_resnorm

    def forward(self, x):
        r = getattr(self, "_bfs_pending", None)
        if r is None:
            return orig_forward(self, _bfs.materialize(x))
        self._bfs_pending = None
        weight = self.weight
        if getattr(self, "zero_centered_gamma", False):
            weight = weight + 1
        ent = _bfs.take_sum(x)
        if ent is not None:
            # PRIMUS_BFS_UNPERM_NORM: x is the previous layer's deferred MoE combine; sum its expert rows here
            yp, (G, K) = ent[0], ent[1]
            _STATS["unperm"] = _STATS.get("unperm", 0) + 1
            n, h = bfs_resnorm(yp, r, weight, self.eps, sum_in=True, G=G, K=K)
            return n, h
        gk = getattr(self, "_bfs_perm", None)
        if gk is not None and getattr(self, "_bfs_router_alias", False) and (x.numel() // x.shape[-1]) % gk[0] == 0:
            # PRIMUS_BFS_PERM_NORM: also write the permuted expert input (picked up by this layer's permute)
            n, n_router, n_perm, h = bfs_resnorm(x, r, weight, self.eps, alias=True, perm_out=True, G=gk[0], K=gk[1])
            n._bfs_router_in = n_router
            _bfs.PENDING_PERM[n.data_ptr()] = (n_perm, n.numel(), n.shape[-1], gk[0], gk[1])
            _STATS["perm"] = _STATS.get("perm", 0) + 1
            return n, h
        if getattr(self, "_bfs_router_alias", False):
            n, n_router, h = bfs_resnorm(x, r, weight, self.eps, alias=True)
            n._bfs_router_in = n_router
            _STATS["router_alias"] += 1
        else:
            n, h = bfs_resnorm(x, r, weight, self.eps)
        return n, h

    return forward


def _even_gk(layer):
    """(G, K) of the static forced-even routing of ``layer``'s MoE, or None when the static permutation
    fusions (PRIMUS_BFS_PERM_NORM / _UNPERM_NORM) cannot apply."""
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.training import get_args

    mlp = getattr(layer, "mlp", None)
    if not isinstance(mlp, MoELayer):
        return None
    cfg = layer.config
    if not getattr(cfg, "moe_router_force_load_balancing", False):
        return None
    if getattr(get_args(), "moe_router_force_load_balancing_type", "uniform") != "even":
        return None
    if os.getenv("PRIMUS_BFS_STATIC_ROUTE", "0") != "1" or os.getenv("PRIMUS_BFS_EVEN_PROBS", "0") != "1":
        return None
    E, K = cfg.num_moe_experts, cfg.moe_router_topk
    disp = getattr(mlp, "token_dispatcher", None)
    if (
        E % K
        or disp is None
        or type(disp).__name__ != "MoEAlltoAllTokenDispatcher"
        or getattr(disp, "ep_size", 1) != 1
        or getattr(disp, "tp_size", 1) != 1
        or getattr(disp, "drop_and_pad", False)
        or getattr(disp, "shared_experts", None) is not None
        or getattr(cfg, "moe_router_padding_for_quantization", False)
    ):
        return None
    return (E // K, K)


def _wire_block(block):
    from primus.backends.megatron.core.extensions.primus_turbo import PrimusTurboRMSNorm

    layers = list(getattr(block, "layers", []))
    n_wired = 0
    for i, layer in enumerate(layers):
        if getattr(layer, "hidden_dropout", 0.0) != 0.0:
            continue
        if getattr(layer, "recompute_input_layernorm", False) or getattr(layer, "recompute_pre_mlp_layernorm", False):
            continue
        pre_mlp = getattr(layer, "pre_mlp_layernorm", None)
        if isinstance(pre_mlp, PrimusTurboRMSNorm):
            layer.self_attn_bda = _wrap_bda(layer.self_attn_bda, pre_mlp)
            from megatron.core.transformer.moe.moe_layer import MoELayer

            if _router_alias_enabled() and isinstance(getattr(layer, "mlp", None), MoELayer):
                pre_mlp._bfs_router_alias = True
                if os.getenv("PRIMUS_BFS_PERM_NORM", "0") == "1" and _even_gk(layer) is not None:
                    pre_mlp._bfs_perm = _even_gk(layer)
            n_wired += 1
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        if nxt is not None and not getattr(nxt, "recompute_input_layernorm", False):
            in_ln = getattr(nxt, "input_layernorm", None)
            if isinstance(in_ln, PrimusTurboRMSNorm):
                layer.mlp_bda = _wrap_bda(layer.mlp_bda, in_ln)
                if os.getenv("PRIMUS_BFS_UNPERM_NORM", "0") == "1" and _even_gk(layer) is not None:
                    layer.mlp.token_dispatcher._bfs_defer_combine = _even_gk(layer)
                n_wired += 1
    return n_wired


@register_patch(
    "megatron.bfsmall.resnorm",
    backend="megatron",
    phase="before_train",
    description="bfsmall: residual adds folded into the neighbouring RMSNorms (bit-identical)",
    condition=lambda ctx: os.getenv("PRIMUS_BFS_RESNORM", "0") == "1",
    priority=70,
)
def patch_bfs_resnorm(ctx: PatchContext):
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.transformer_block import TransformerBlock

    from primus.backends.megatron.core.extensions.primus_turbo import PrimusTurboRMSNorm

    if not getattr(PrimusTurboRMSNorm, "_bfs_resnorm_patched", False):
        PrimusTurboRMSNorm.forward = _norm_forward_factory(PrimusTurboRMSNorm.forward)
        PrimusTurboRMSNorm._bfs_resnorm_patched = True

    if not getattr(MoELayer, "_bfs_route_patched", False):
        orig_route = MoELayer.route

        def route(self, hidden_states, *args, **kwargs):
            alt = getattr(hidden_states, "_bfs_router_in", None)
            if alt is not None:
                del hidden_states._bfs_router_in
                hidden_states = alt
            return orig_route(self, hidden_states, *args, **kwargs)

        MoELayer.route = route
        MoELayer._bfs_route_patched = True

    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    if not getattr(MoEAlltoAllTokenDispatcher, "_bfs_combine_patched", False):
        orig_cp = MoEAlltoAllTokenDispatcher.combine_postprocess

        def combine_postprocess(self, tokens):
            gk = getattr(self, "_bfs_defer_combine", None)
            shp = getattr(self, "hidden_shape_before_permute", None)
            if (
                gk is not None
                and torch.is_grad_enabled()
                and getattr(getattr(self, "routing_map", None), "_bfs_static", False)
                and tokens.dtype == torch.bfloat16
                and tokens.dim() == 2
                and shp is not None
                and len(shp) == 2
                and tokens.shape[0] == shp[0] * gk[1]
                and shp[0] % gk[0] == 0
            ):
                # PRIMUS_BFS_UNPERM_NORM: leave the combine to the next layer's input norm (or materialize())
                from primus.backends.megatron.core.fusions import bfs_resnorm as _bfs

                tokens = tokens if tokens.is_contiguous() else tokens.contiguous()
                ph = torch.empty(self.hidden_shape, dtype=tokens.dtype, device=tokens.device)
                _bfs.PENDING_SUM[ph.data_ptr()] = (
                    tokens, gk, None, (lambda s=self, t=tokens: orig_cp(s, t)), tuple(ph.shape)
                )
                return ph
            return orig_cp(self, tokens)

        MoEAlltoAllTokenDispatcher.combine_postprocess = combine_postprocess
        MoEAlltoAllTokenDispatcher._bfs_combine_patched = True

    if not getattr(TransformerBlock, "_bfs_resnorm_init_patched", False):
        orig_init = TransformerBlock.__init__

        def init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            n = _wire_block(self)
            log_rank_0(f"[Patch:megatron.bfsmall.resnorm] wired {n} residual-add -> RMSNorm sites")

        TransformerBlock.__init__ = init
        TransformerBlock._bfs_resnorm_init_patched = True
    log_rank_0("[Patch:megatron.bfsmall.resnorm] installed (PRIMUS_BFS_RESNORM=1)")
