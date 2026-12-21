###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The call-site arguments of Primus-Turbo's fused MXFP6 ops that every recipe shares: whether a linear's weight gradient goes into
its ``main_grad`` (``sharding: zero1_flat`` with ``flat_fused_wgrad``), the weight as the op takes it, and the ``main_grad``
keyword arguments of ``gemm_fp6``, ``mlp_fp6``, ``mlp_proj_fp6`` and ``linear_act_fp6``.

The helpers are generic over the recipe. A call site (``fused_single_mlp``, ``fused_mlp``, ``fused_linear1``, the linear forward)
asks for the arguments of its linears and gets none when no linear is fused: the A6W6 recipe on ``zero1_flat`` with
``flat_fused_wgrad`` gets the ``main_grad`` arguments, and a recipe that has no weight gradient into ``main_grad`` (A6W4) wires no
``FUSED_WGRAD_FLAG``, so it gets none and its call sites stay as they are. The call sites and ``quantization/turbo.py`` import the
names from here. Import-light: no torch and no Primus-Turbo.

The flag is a seam: this module and its call sites read ``FUSED_WGRAD_FLAG``, and nothing in this branch sets it, so every
call site takes the no-``main_grad`` branch here. The setter is ``flat_fused_wgrad`` (``sharding: zero1_flat``), a separate change
that depends on this one; until it lands, the ``main_grad`` arguments are not exercised by a run, only by the unit tests that set the
flag on a fake linear.
"""

#: Set (True) on every linear whose weight carries ``main_grad``, a view of the flat gradient buffer of ``sharding: zero1_flat``
#: (``primus_diffusion_parallel.flat_fused_wgrad``, which is not in this branch). Static: read by the forward at trace time, so
#: each call site compiles once, and absent (False) in every other run.
FUSED_WGRAD_FLAG = "_primus_flat_fused_wgrad"


def fused_wgrad(*linears) -> bool:
    """Whether the weight gradients of ``linears`` go into their ``main_grad`` (``flat_fused_wgrad``)."""
    for linear in linears:
        if not getattr(linear, FUSED_WGRAD_FLAG, False):
            return False
    return True


def weight_in(linear, dtype):
    """``linear.weight`` in ``dtype``: ``weight.to(dtype)``, except that a fused weight (``flat_fused_wgrad``) that already has the
    dtype is passed as the Parameter itself. In eager ``.to`` of a same-dtype tensor is that tensor, but the compiler traces it as a new
    tensor without the Parameter's ``main_grad`` and ``grad_added_to_main_grad``, which Turbo's ops read from the weight they are given.

    A pre-quantized weight (``mxfp6_prequant_gather`` with the A6W4 forward: ``linear.prequantized_weights`` names its class, and with the
    A6W4 -> FP8 switch the FP8 one the gather hands over from the switch step on) is passed as the object it is, with no cast and no bf16
    copy: it holds the packs of the gathered weight, which Turbo's ``gemm_fp6``, ``gemm_fp8``, ``mlp_fp6``, ``mlp_proj_fp6`` and
    ``linear_act_fp6`` read in place (a cast to another dtype is not defined on it).
    """
    weight = linear.weight
    prequantized = getattr(linear, "prequantized_weights", ())
    if prequantized and isinstance(weight, prequantized):
        return weight
    if weight.dtype == dtype and getattr(linear, FUSED_WGRAD_FLAG, False):
        return weight
    return weight.to(dtype)


def gemm_wgrad_kwargs(linear) -> dict:
    """The keyword arguments of Turbo's ``gemm_fp6`` for ``linear``: none, or the weight gradient stored into
    ``linear.weight.main_grad`` (``wgrad_overwrite=True``: one micro-batch per step, the buffer is not cleared).
    """
    if fused_wgrad(linear):
        return {"fuse_bgrad_accum_pattern": "megatron", "wgrad_overwrite": True}
    return {}


def mlp_wgrad_kwargs(fc1, fc2) -> dict:
    """The keyword arguments of Turbo's ``mlp_fp6`` (``w1``, ``b1``, ``w2``) for the feed-forward's two linears: the weights
    stored into their ``main_grad``, the bias gradient returned as usual (``bgrad_into_main_grad=False``)."""
    if fused_wgrad(fc1, fc2):
        return {
            "fuse_bgrad_accum_pattern": "megatron",
            "wgrad_overwrite": (True, False, True),
            "bgrad_into_main_grad": False,
        }
    return {}


def mlp_proj_wgrad_kwargs(proj_mlp, attn_half, mlp_half) -> dict:
    """The keyword arguments of Turbo's ``mlp_proj_fp6`` (``w1``, ``b1``, ``w_o``, ``w_2``) for a single block's ``proj_mlp``,
    ``proj_out_attn`` and ``proj_out_mlp``: the three weights stored into their ``main_grad``, the bias gradient returned.
    """
    if fused_wgrad(proj_mlp, attn_half, mlp_half):
        return {
            "fuse_bgrad_accum_pattern": "megatron",
            "wgrad_overwrite": (True, False, True, True),
            "bgrad_into_main_grad": False,
        }
    return {}


def linear_act_wgrad_kwargs(linear1) -> dict:
    """The keyword arguments of Turbo's ``linear_act_fp6`` (ONE ``[N, K]`` weight, then the activation's bias when there is one) for a
    single block's first linear: the weight stored into its ``main_grad`` (``wgrad_overwrite=True``), the bias gradient returned.
    ``wgrad_overwrite`` has one flag for the weight, then one per bias tensor.
    """
    if fused_wgrad(linear1):
        return {
            "fuse_bgrad_accum_pattern": "megatron",
            "wgrad_overwrite": (True,) + ((False,) if linear1.bias is not None else ()),
            "bgrad_into_main_grad": False,
        }
    return {}


def mlp_proj_pending_wgrad_kwargs(proj_out) -> dict:
    """The keyword arguments of Turbo's ``mlp_proj_fp6(pending, None, None, o, w_o, None)`` for a single block's whole ``proj_out``: its
    weight stored into its ``main_grad`` (``wgrad_overwrite`` is ``(w1, b1, w_o, w_2)``: only ``w_o`` is a tensor here).
    """
    if fused_wgrad(proj_out):
        return {
            "fuse_bgrad_accum_pattern": "megatron",
            "wgrad_overwrite": (False, False, True, False),
            "bgrad_into_main_grad": False,
        }
    return {}
