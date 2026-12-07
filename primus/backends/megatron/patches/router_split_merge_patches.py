###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Router dgrad + MoE-input gradient join (``PRIMUS_ROUTER_SPLIT_MERGE=1``, osslast; needs PRIMUS_ROUTER_SPLIT_BF16=1
and PRIMUS_ROUTER_TRITON=1, Turbo mega-MoE layer).

The MoE input feeds the fp32 router and the experts, so autograd adds the router dX ([T, H] bf16 from the 3-term split
Triton dgrad) to the expert dX: one extra [T, H] read-read-write pass per layer. Here an identity autograd node sits on
the MoE input; the router backward stashes its fp32 ``dlogits`` instead of returning dX, and the node computes
``bf16(bf16(dlogits @ W) + expert_dx)`` in the dgrad kernel -- the same two roundings as the unfused graph, so the
result is bit-identical. Autograd runs the node only after every consumer of its output (router included) has run.
"""

import contextvars
import os

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0

_LOGGED = []
_REC = contextvars.ContextVar("osslast_router_split_merge", default=None)


def _enabled() -> bool:
    return (
        os.getenv("PRIMUS_ROUTER_SPLIT_MERGE", "0") == "1"
        and os.getenv("PRIMUS_ROUTER_SPLIT_BF16", "0") == "1"
        and os.getenv("PRIMUS_ROUTER_TRITON", "0") == "1"
    )


@register_patch(
    "megatron.osslast.router_split_merge",
    backend="megatron",
    phase="before_train",
    description="Router split-BF16 dgrad fused with the MoE input gradient accumulation",
    condition=lambda ctx: _enabled(),
    priority=70,  # after megatron.moe.router_split_bf16 (50): wraps its backward
)
def patch_router_split_merge(ctx: PatchContext):
    import torch
    import triton
    import triton.language as tl
    from megatron.core.transformer.moe import moe_utils

    from primus.backends.megatron.core.extensions.mega_moe import (
        PrimusTurboMegaMoELayer,
    )
    from primus.backends.megatron.core.fusions.router_gemm_triton import (
        _split3,
        router_wgrad,
    )

    Fn = moe_utils.RouterGatingLinearFunction
    if getattr(Fn, "_osslast_split_merge", False):
        return

    @triton.jit
    def _dgrad_add_kernel(
        g_ptr, w_ptr, e_ptr, dx_ptr, T, E, H,
        BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_e = tl.arange(0, BLOCK_E)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mt = offs_t < T
        me = offs_e < E
        mh = offs_h < H
        g = tl.load(g_ptr + offs_t[:, None] * E + offs_e[None, :], mask=mt[:, None] & me[None, :], other=0.0)
        w = tl.load(w_ptr + offs_e[:, None] * H + offs_h[None, :], mask=me[:, None] & mh[None, :], other=0.0)
        hi, mid, lo = _split3(g)
        acc = tl.dot(hi, w)
        acc = tl.dot(mid, w, acc)
        acc = tl.dot(lo, w, acc)
        off = offs_t[:, None].to(tl.int64) * H + offs_h[None, :]
        m2 = mt[:, None] & mh[None, :]
        ex = tl.load(e_ptr + off, mask=m2, other=0.0).to(tl.float32)
        tot = acc.to(tl.bfloat16).to(tl.float32) + ex
        tl.store(dx_ptr + off, tot.to(tl.bfloat16), mask=m2)

    def dgrad_add(g, w, expert):
        T, E = g.shape
        H = w.shape[1]
        out = torch.empty_like(expert)
        BLOCK_E = max(16, triton.next_power_of_2(E))
        grid = (triton.cdiv(T, 256), triton.cdiv(H, 128))
        _dgrad_add_kernel[grid](g, w, expert, out, T, E, H, BLOCK_E=BLOCK_E, BLOCK_T=256, BLOCK_H=128, num_warps=8)
        return out

    class _Rec:
        __slots__ = ("ptr", "numel", "claimed", "g", "w", "shape")

        def __init__(self, x):
            self.ptr, self.numel, self.shape = x.data_ptr(), x.numel(), x.shape
            self.claimed, self.g, self.w = False, None, None

    class _Join(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, rec):
            ctx.rec = rec
            ctx.set_materialize_grads(False)
            return x.view_as(x)

        @staticmethod
        def backward(ctx, expert):
            rec = ctx.rec
            g, w = rec.g, rec.w
            rec.g = rec.w = None
            if g is None:
                return expert, None
            H = w.shape[1]
            if expert is None:
                from primus.backends.megatron.core.fusions.router_gemm_triton import router_dgrad

                return router_dgrad(g, w).view(rec.shape), None
            if not _LOGGED:
                _LOGGED.append(1)
                log_rank_0("[Patch:megatron.osslast.router_split_merge] first fused router dgrad + expert grad join")
            e2 = expert.reshape(-1, H)
            if not e2.is_contiguous():
                e2 = e2.contiguous()
            return dgrad_add(g, w, e2).view(rec.shape), None

    orig_fwd = Fn.forward
    orig_bwd = Fn.backward

    def forward(ctx, inp, weight, bias, router_dtype):
        rec = _REC.get()
        ctx._osslast_rec = None
        if (
            rec is not None
            and not rec.claimed
            and bias is None
            and inp.requires_grad
            and inp.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and router_dtype == torch.float32
            and inp.is_contiguous()
            and weight.is_contiguous()
            and inp.data_ptr() == rec.ptr
            and inp.numel() == rec.numel
        ):
            rec.claimed = True
            ctx._osslast_rec = rec
        return orig_fwd(ctx, inp, weight, bias, router_dtype)

    def backward(ctx, grad_output):
        rec = getattr(ctx, "_osslast_rec", None)
        ctx._osslast_rec = None
        if rec is None or grad_output.dtype != torch.float32 or torch.is_grad_enabled():
            return orig_bwd(ctx, grad_output)
        inp, weight, _bias = ctx.saved_tensors
        x = inp.reshape(-1, inp.shape[-1])
        g = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        grad_weight = router_wgrad(g, x).to(ctx.weight_dtype)
        rec.g, rec.w = g, weight
        return None, grad_weight, None, None

    Fn.forward = staticmethod(forward)
    Fn.backward = staticmethod(backward)
    Fn._osslast_split_merge = True

    orig_moe_fwd = PrimusTurboMegaMoELayer.forward

    def moe_forward(self, hidden_states, *args, **kwargs):
        if not (
            self.training
            and torch.is_grad_enabled()
            and hidden_states.requires_grad
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and getattr(self, "shared_experts", None) is None
        ):
            return orig_moe_fwd(self, hidden_states, *args, **kwargs)
        rec = _Rec(hidden_states)
        joined = _Join.apply(hidden_states, rec)
        token = _REC.set(rec)
        try:
            return orig_moe_fwd(self, joined, *args, **kwargs)
        finally:
            _REC.reset(token)

    PrimusTurboMegaMoELayer.forward = moe_forward
    log_rank_0("[Patch:megatron.osslast.router_split_merge] router dgrad fused with the MoE input grad join")
