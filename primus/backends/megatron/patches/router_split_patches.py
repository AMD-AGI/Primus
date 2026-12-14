###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""fp32 router GEMM backward on BF16 GEMMs (``PRIMUS_ROUTER_SPLIT_BF16=1``).

Megatron's ``RouterGatingLinearFunction`` (``moe_router_dtype: fp32``) runs its dgrad / wgrad as fp32 GEMMs, which
on gfx1250 hit a slow fp32 kernel (wgrad [E, T] x [T, H]: ~1 ms per layer for GPT-OSS 20B at 32768 tokens). The
input and the weight are BF16 tensors (exact in BF16), so only the fp32 ``grad_output`` needs more than BF16: it is
split into three BF16 terms hi + mid + lo (24 mantissa bits, i.e. fp32 up to the last bit), and both backward GEMMs
run as one BF16 GEMM each with fp32 accumulation on the [T, 3E] concatenation:
  dgrad = [hi | mid | lo] @ [W; W; W]      (bf16 out, one rounding as before)
  wgrad = sum_j ([hi | mid | lo]^T @ x)[j]  (fp32, summed over the three E-row blocks)
Other dtypes / biases keep Megatron's path.
"""

import os

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0


_BFS_SKIP = []


def _bfs_skip_logits() -> bool:
    """PRIMUS_BFS_ROUTER_NOFWD=1 and the router logits are certain to be overwritten by RandomSTE before use."""
    if not _BFS_SKIP:
        ok = False
        if os.getenv("PRIMUS_BFS_ROUTER_NOFWD", "0") == "1":
            from megatron.training import get_args

            a = get_args()
            ok = (
                bool(getattr(a, "moe_router_force_load_balancing", False))
                and getattr(a, "moe_router_force_biased", None) is None
                and not getattr(a, "moe_input_jitter_eps", None)
            )
            log_rank_0(f"[Patch:megatron.moe.router_split_bf16] bfsmall: skip dead router logits GEMM = {ok}")
        _BFS_SKIP.append(ok)
    return _BFS_SKIP[0]


@register_patch(
    "megatron.moe.router_split_bf16",
    backend="megatron",
    phase="before_train",
    description="fp32 router GEMM backward as BF16 GEMMs on a 3-term split of grad_output",
    condition=lambda ctx: os.getenv("PRIMUS_ROUTER_SPLIT_BF16", "0") == "1",
)
def patch_router_split_bf16(ctx: PatchContext):
    import torch
    from megatron.core.transformer.moe import moe_utils

    Fn = moe_utils.RouterGatingLinearFunction
    orig_backward = Fn.backward
    gemm = moe_utils.te_general_gemm
    use_triton = os.getenv("PRIMUS_ROUTER_TRITON", "0") == "1"
    if use_triton:
        from primus.backends.megatron.core.fusions.router_gemm_triton import (
            router_dgrad,
            router_wgrad,
        )

    @staticmethod
    def backward(ctx, grad_output):
        inp, weight, bias = ctx.saved_tensors
        if not (
            gemm is not None
            and bias is None
            and ctx.router_dtype == torch.float32
            and inp.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and grad_output.dtype == torch.float32
        ):
            return orig_backward(ctx, grad_output)
        inp_shape = inp.shape
        x = inp.reshape(-1, inp_shape[-1])
        g = grad_output.reshape(-1, grad_output.shape[-1])
        E = g.shape[1]
        if use_triton and x.is_contiguous() and weight.is_contiguous():
            # PRIMUS_ROUTER_TRITON=1 (ossother): same 3-term split inside two Triton kernels; the wgrad is
            # split-K over T (hipBLASLt ran it on ~23 output tiles, ~0.9 ms/layer -> ~35 us).
            g = g.contiguous()
            grad_input = router_dgrad(g, weight)
            grad_weight = router_wgrad(g, x).to(ctx.weight_dtype)
            return grad_input.to(ctx.input_dtype).view(*inp_shape), grad_weight, None, None
        hi = g.to(torch.bfloat16)
        r = g - hi.float()
        mid = r.to(torch.bfloat16)
        lo = (r - mid.float()).to(torch.bfloat16)
        gc = torch.cat((hi, mid, lo), dim=1)  # [T, 3E]
        w3 = weight.repeat(3, 1)  # [3E, H]
        grad_input = gemm(w3, gc, torch.bfloat16, layout="NN", grad=True)[0]
        gw = gemm(x, gc, torch.float32, layout="NT", grad=True)[0]  # [3E, H]
        grad_weight = gw.view(3, E, -1).sum(0).to(ctx.weight_dtype)
        return grad_input.to(ctx.input_dtype).view(*inp_shape), grad_weight, None, None

    Fn.backward = backward
    if os.getenv("PRIMUS_ROUTER_FWD_TRITON", "0") == "1":
        # fp32 router logits on a Triton kernel (hipBLASLt ran the skinny [T, H] x [H, E] GEMM at ~160 us/layer)
        from primus.backends.megatron.core.fusions.router_gemm_triton import router_fwd

        orig_forward = Fn.forward

        @staticmethod
        def forward(ctx, inp, weight, bias, router_dtype):
            E = weight.shape[0]
            if not (
                bias is None
                and router_dtype == torch.float32
                and inp.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16
                and weight.is_contiguous()
                and 16 <= E <= 128
                and E & (E - 1) == 0
            ):
                return orig_forward(ctx, inp, weight, bias, router_dtype)
            ctx.save_for_backward(inp, weight, bias)
            ctx.router_dtype = router_dtype
            ctx.input_dtype = inp.dtype
            ctx.weight_dtype = weight.dtype
            shape = inp.shape
            if _bfs_skip_logits():
                # PRIMUS_BFS_ROUTER_NOFWD=1 (bfsmall): with moe_router_force_load_balancing the router replaces
                # these logits by random values (RandomSTE) without reading them, and its backward only needs the
                # saved input and weight: the forward GEMM result is dead, so it is not computed.
                return torch.empty((*shape[:-1], E), dtype=torch.float32, device=inp.device)
            out = router_fwd(inp.reshape(-1, shape[-1]).contiguous(), weight)
            return out.view(*shape[:-1], -1)

        Fn.forward = forward
    log_rank_0(
        "[Patch:megatron.moe.router_split_bf16] RouterGatingLinearFunction.backward -> 3-term BF16 GEMMs"
        + (" (Triton split-K wgrad + dgrad)" if use_triton else "")
    )
