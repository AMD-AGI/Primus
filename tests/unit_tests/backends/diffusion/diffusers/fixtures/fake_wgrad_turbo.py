###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A fake Primus-Turbo with the ``main_grad`` API of the ops ``primus_diffusion_parallel.flat_fused_wgrad`` calls.

The schemas are Turbo's (``test_the_fake_ops_have_the_signature_of_the_turbo_tree`` compares them with the Turbo tree when one is
mounted at ``/turbo``): ``gemm_fp6(..., fuse_bgrad_accum_pattern, wgrad_overwrite)``, ``mlp_fp6(..., fuse_bgrad_accum_pattern,
wgrad_overwrite=(w1, b1, w2), bgrad_into_main_grad)``, ``mlp_proj_fp6(..., wgrad_overwrite=(w1, b1, w_o, w_2), ...)``,
``linear_main_grad(x, weight, bias, fuse_bgrad_accum_pattern, wgrad_overwrite)``, the custom op that writes one weight
gradient into one ``main_grad`` (``mutates_args=("main_grad",)``, a ``register_fake``) and ``core.grad_ownership``.

The numerics are plain: every product is ``torch.mm`` of the same operands whether the gradient is returned or written into
``main_grad``, so a run with the key on equals the run with it off bit for bit when the wiring is right. A weight that
reaches an op without ``main_grad`` / ``grad_added_to_main_grad`` fails the way Turbo's claim does. ``SKIP_PTRS``: the store
into a ``main_grad`` at one of these addresses does not happen (and is not reported), the mutation of the tests.
"""

import sys
import types
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# ------------------------------------------------------------------------------ core.grad_ownership (Turbo's algorithm)
_written: set = set()
_skipped: set = set()
_previous: frozenset = frozenset()


def record_overwrite(main_grad):
    _written.add((main_grad.data_ptr(), main_grad.numel(), main_grad.dtype))


def note_skipped(slices):
    _skipped.update(slices)


def validate_overwritten(slices):
    relevant = _skipped.intersection(slices)
    unwritten = relevant - _written
    if unwritten:
        raise RuntimeError(
            f"{len(unwritten)} gradient-buffer slice(s) were left unzeroed on the prediction that a beta=0 wgrad would "
            "overwrite them, but no overwrite arrived: the reduced gradient for those slices is stale."
        )


def begin_step():
    global _written, _skipped, _previous
    _previous = frozenset(_written)
    _written = set()
    _skipped = set()
    return _previous


def was_enabled():
    return bool(_written or _previous)


def written() -> frozenset:
    return frozenset(_written)


#: addresses of the ``main_grad`` buffers whose store is skipped (a mutation of the tests)
SKIP_PTRS: set = set()
#: number of stores / adds the op made (``[overwrite, add]``)
STORES = [0, 0]
#: set while the op's own body runs, so a spy can tell its writes from a framework copy
IN_OP = [False]


# ----------------------------------------------------------------------------------------------- the op
@torch.library.custom_op("primus_fake_wgrad::wgrad_into_", mutates_args=("main_grad",))
def wgrad_into_(grad: torch.Tensor, x: torch.Tensor, main_grad: torch.Tensor, overwrite: bool) -> None:
    """``main_grad = grad.T @ x`` (a store, reported to ``grad_ownership``) or ``main_grad += grad.T @ x``."""
    if main_grad.data_ptr() in SKIP_PTRS:
        return
    IN_OP[0] = True
    try:
        product = torch.mm(grad.t(), x)
        if overwrite:
            main_grad.copy_(product)
            STORES[0] += 1
            record_overwrite(main_grad)
        else:
            main_grad.add_(product)
            STORES[1] += 1
    finally:
        IN_OP[0] = False


@wgrad_into_.register_fake
def _wgrad_into_fake(grad, x, main_grad, overwrite):
    return None


def _placeholder(param):
    """What autograd gets for a weight whose gradient went to ``main_grad`` (never read)."""
    return torch.empty_like(param)


def _claim(param, name, overwrite: Optional[bool]):
    """Turbo's ``_claim_main_grad``: ``param`` must carry ``main_grad`` of its shape / device (and a bf16 contiguous one for a
    store) and ``grad_added_to_main_grad``; nothing is written unless the flag is False."""
    marked = getattr(param, "grad_added_to_main_grad", None)
    assert marked is not None, f"{name}.grad_added_to_main_grad must be set up before the call."
    assert hasattr(param, "main_grad"), f"{name}.main_grad must be set up before the call."
    main_grad = param.main_grad
    assert isinstance(main_grad, torch.Tensor) and main_grad.shape == param.shape
    if main_grad.device != param.device:
        raise ValueError(f"{name}.main_grad must be on {name}'s device")
    if overwrite and (main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous()):
        raise ValueError(f"{name}: a store needs a bf16 contiguous main_grad")
    if not marked:
        param.grad_added_to_main_grad = True


def _wgrad(grad, x, param, to_main_grad: bool, overwrite: Optional[bool]):
    """The weight's gradient: written into ``param.main_grad`` (the placeholder is returned) or returned."""
    if to_main_grad:
        wgrad_into_(grad, x, param.main_grad, bool(overwrite))
        return _placeholder(param)
    return torch.mm(grad.t(), x)


# --------------------------------------------------------------------------------------------------- gemm_fp6
class _GemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, to_main_grad, overwrite):
        ctx.save_for_backward(a, b)  # the weight itself, as Turbo does: main_grad is read in backward
        ctx.to_main_grad, ctx.overwrite = to_main_grad, overwrite
        return torch.mm(a, b.t())

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        grad = grad_out.contiguous()
        grad_a = torch.mm(grad, b)
        grad_b = _wgrad(grad, a, b, ctx.to_main_grad, ctx.overwrite)
        return grad_a, grad_b, None, None


def gemm_fp6(
    a,
    b,
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype=None,
    config=None,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[bool] = None,
):
    assert not trans_a and trans_b, "the fake serves the nn.Linear layout only"
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError(
            f"fuse_bgrad_accum_pattern must be None or 'megatron', got {fuse_bgrad_accum_pattern!r}."
        )
    if wgrad_overwrite is not None:
        if not isinstance(wgrad_overwrite, bool):
            raise ValueError("gemm_fp6: wgrad_overwrite must be None or a bool")
        if fuse_bgrad_accum_pattern is None:
            raise ValueError("gemm_fp6: wgrad_overwrite needs fuse_bgrad_accum_pattern='megatron'.")
    to_main_grad = fuse_bgrad_accum_pattern is not None and wgrad_overwrite is not None
    if to_main_grad:
        if torch.is_grad_enabled() and b.requires_grad:
            _claim(b, "b", wgrad_overwrite)
        else:
            to_main_grad, wgrad_overwrite = False, None
    return _GemmFn.apply(a, b, to_main_grad, wgrad_overwrite)


# --------------------------------------------------------------------------------------------------- mlp_fp6
def _check_flags(who, flags, n, pattern, bgrad_into_main_grad):
    if flags is None:
        return None
    if pattern is None:
        raise ValueError(f"{who}: wgrad_overwrite needs fuse_bgrad_accum_pattern='megatron'.")
    flags = tuple(flags) if isinstance(flags, (tuple, list)) else None
    if flags is None or len(flags) != n or not all(isinstance(f, bool) for f in flags):
        raise ValueError(f"{who}: wgrad_overwrite must be a tuple of {n} bools")
    if flags[1] and not bgrad_into_main_grad:
        raise ValueError(f"{who}: wgrad_overwrite[1] (b1) is True but bgrad_into_main_grad=False")
    return flags


class _MlpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, flags):
        h = torch.mm(x, w1.t())
        if b1 is not None:
            h = h + b1
        act = F.gelu(h, approximate="tanh")
        ctx.save_for_backward(x, w1, b1, w2, h, act)
        ctx.flags = flags
        return torch.mm(act, w2.t())

    @staticmethod
    def backward(ctx, grad_out):
        x, w1, b1, w2, h, act = ctx.saved_tensors
        g = grad_out.contiguous()
        flags = ctx.flags  # None, or (w1, w2) as (to_main_grad, overwrite) pairs
        d_act = torch.mm(g, w2)
        d_h = torch.ops.aten.gelu_backward(d_act, h, approximate="tanh")
        grad_x = torch.mm(d_h, w1)
        f1, f2 = flags if flags is not None else ((False, None), (False, None))
        grad_w2 = _wgrad(g, act, w2, *f2)
        grad_w1 = _wgrad(d_h, x, w1, *f1)
        grad_b1 = d_h.sum(0) if b1 is not None and ctx.needs_input_grad[2] else None
        return grad_x, grad_w1, grad_b1, grad_w2, None


def mlp_fp6(
    x,
    w1,
    b1,
    w2,
    b2=None,
    config=None,
    *,
    triton_colsum: bool = False,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[Tuple[bool, bool, bool]] = None,
    bgrad_into_main_grad: bool = True,
):
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError("fuse_bgrad_accum_pattern must be None or 'megatron'")
    if not isinstance(bgrad_into_main_grad, bool):
        raise ValueError("mlp_fp6: bgrad_into_main_grad must be a bool")
    if not bgrad_into_main_grad and fuse_bgrad_accum_pattern is None:
        raise ValueError("mlp_fp6: bgrad_into_main_grad=False needs fuse_bgrad_accum_pattern='megatron'.")
    flags = _check_flags("mlp_fp6", wgrad_overwrite, 3, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
    pairs = None
    if fuse_bgrad_accum_pattern is not None and flags is not None and torch.is_grad_enabled():
        for name, param, flag in (("w1", w1, flags[0]), ("w2", w2, flags[2])):
            if param.requires_grad:
                _claim(param, name, flag)
        pairs = ((True, flags[0]), (True, flags[2]))
    out = _MlpFn.apply(x, w1, b1, w2, pairs)
    return out if b2 is None else out + b2


# ----------------------------------------------------------------------------------------------- mlp_proj_fp6
class _ProjFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, o, w_o, w_2, flags):
        h = torch.mm(x, w1.t())
        if b1 is not None:
            h = h + b1
        act = F.gelu(h, approximate="tanh")
        ctx.save_for_backward(x, w1, b1, o, w_o, w_2, h, act)
        ctx.flags = flags
        return torch.mm(o, w_o.t()) + torch.mm(act, w_2.t())

    @staticmethod
    def backward(ctx, grad_out):
        x, w1, b1, o, w_o, w_2, h, act = ctx.saved_tensors
        g = grad_out.contiguous()
        grad_o = torch.mm(g, w_o)
        d_act = torch.mm(g, w_2)
        d_h = torch.ops.aten.gelu_backward(d_act, h, approximate="tanh")
        grad_x = torch.mm(d_h, w1)
        none = (False, None)
        f1, f_o, f_2 = ctx.flags if ctx.flags is not None else (none, none, none)
        grad_w_2 = _wgrad(g, act, w_2, *f_2)
        grad_w_o = _wgrad(g, o, w_o, *f_o)
        grad_w1 = _wgrad(d_h, x, w1, *f1)
        grad_b1 = d_h.sum(0) if b1 is not None and ctx.needs_input_grad[2] else None
        return grad_x, grad_w1, grad_b1, grad_o, grad_w_o, grad_w_2, None


def mlp_proj_fp6(
    x,
    w1,
    b1,
    o,
    w_o,
    w_2,
    b_out=None,
    config=None,
    *,
    merged_act_pack: bool = False,
    triton_colsum: bool = False,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[Tuple[bool, bool, bool, bool]] = None,
    bgrad_into_main_grad: bool = True,
):
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError("fuse_bgrad_accum_pattern must be None or 'megatron'")
    if not bgrad_into_main_grad and fuse_bgrad_accum_pattern is None:
        raise ValueError(
            "mlp_proj_fp6: bgrad_into_main_grad=False needs fuse_bgrad_accum_pattern='megatron'."
        )
    flags = _check_flags("mlp_proj_fp6", wgrad_overwrite, 4, fuse_bgrad_accum_pattern, bgrad_into_main_grad)
    triples = None
    if fuse_bgrad_accum_pattern is not None and flags is not None and torch.is_grad_enabled():
        for name, param, flag in (("w1", w1, flags[0]), ("w_o", w_o, flags[2]), ("w_2", w_2, flags[3])):
            if param.requires_grad:
                _claim(param, name, flag)
        triples = ((True, flags[0]), (True, flags[2]), (True, flags[3]))
    out = _ProjFn.apply(x, w1, b1, o, w_o, w_2, triples)
    return out if b_out is None else out + b_out


# ------------------------------------------------------------------------------------------ linear_main_grad
class _LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, to_main_grad, overwrite):
        ctx.save_for_backward(x, weight)
        ctx.to_main_grad, ctx.overwrite = to_main_grad and weight.requires_grad, overwrite
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad = grad_out.reshape(-1, weight.shape[0])
        grad_x = torch.mm(grad, weight).reshape(x.shape) if ctx.needs_input_grad[0] else None
        grad_bias = grad.sum(0) if ctx.needs_input_grad[2] else None
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = _wgrad(
                grad, x.reshape(-1, weight.shape[1]), weight, ctx.to_main_grad, ctx.overwrite
            )
        return grad_x, grad_weight, grad_bias, None, None


def linear_main_grad(
    x,
    weight,
    bias=None,
    fuse_bgrad_accum_pattern: Optional[str] = None,
    wgrad_overwrite: Optional[bool] = None,
):
    if fuse_bgrad_accum_pattern not in (None, "megatron"):
        raise ValueError("fuse_bgrad_accum_pattern must be None or 'megatron'")
    if wgrad_overwrite is not None and fuse_bgrad_accum_pattern is None:
        raise ValueError("linear_main_grad: wgrad_overwrite needs fuse_bgrad_accum_pattern='megatron'.")
    for name, t in (("x", x), ("weight", weight), ("bias", bias)):
        if t is not None and t.dtype != x.dtype:
            raise TypeError(
                f"linear_main_grad operands must share one dtype, got x={x.dtype} and {name}={t.dtype}."
            )
    to_main_grad = fuse_bgrad_accum_pattern is not None
    if to_main_grad:
        if torch.is_grad_enabled() and weight.requires_grad:
            _claim(weight, "weight", wgrad_overwrite)
        else:
            to_main_grad, wgrad_overwrite = False, None
    return _LinearFn.apply(x, weight, bias, to_main_grad, wgrad_overwrite)


# -------------------------------------------------------------------------------------------------- install
def reset():
    _written.clear()
    _skipped.clear()
    SKIP_PTRS.clear()
    STORES[:] = [0, 0]
    IN_OP[0] = False


def install(monkeypatch, *, wgrad_api: bool = True):
    """The fake Primus-Turbo of ``test_mxfp6_precision.install_fake_turbo`` (the ``Float6QuantConfig`` and enums the
    quantization hook probes) with the ``main_grad`` ops and ``core.grad_ownership`` on top. ``wgrad_api=False``: the ops of
    an old Turbo (no ``wgrad_overwrite``) and no ``grad_ownership``. The per-call CUDA / BF16 guards of the fused MLP forwards
    are lifted so the fake ops run on CPU."""
    from primus.backends.diffusion.diffusers.models.flux import (
        fused_mlp,
        fused_single_mlp,
    )
    from tests.unit_tests.backends.diffusion.diffusers.quantization import (
        test_mxfp6_precision as mx,
    )

    mx.install_fake_turbo(monkeypatch)
    reset()
    ops = sys.modules["primus_turbo.pytorch.ops"]
    if wgrad_api:
        ops.gemm_fp6, ops.mlp_fp6, ops.mlp_proj_fp6, ops.linear_main_grad = (
            gemm_fp6,
            mlp_fp6,
            mlp_proj_fp6,
            linear_main_grad,
        )
        own = types.ModuleType("primus_turbo.pytorch.core.grad_ownership")
        for fn in (record_overwrite, note_skipped, validate_overwritten, begin_step, was_enabled):
            setattr(own, fn.__name__, fn)
        monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.grad_ownership", own)
        monkeypatch.setattr(sys.modules["primus_turbo.pytorch.core"], "grad_ownership", own, raising=False)
    else:

        def old_gemm(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None):
            return torch.mm(a, b.t())

        def old_mlp(x, w1, b1, w2, b2=None, config=None, *, triton_colsum=False):
            raise AssertionError("not called")

        ops.gemm_fp6, ops.mlp_fp6 = old_gemm, old_mlp
        # a real ``core.grad_ownership`` that an earlier test left in ``sys.modules`` (GPU visible) must not show behind the
        # fake ``core`` package: an old Turbo has no such module
        monkeypatch.delitem(sys.modules, "primus_turbo.pytorch.core.grad_ownership", raising=False)
    monkeypatch.setattr(fused_single_mlp, "taken", lambda hidden_states, dtype: True)
    monkeypatch.setattr(fused_mlp, "taken", lambda hidden_states, dtype: True)
    return sys.modules[__name__]
