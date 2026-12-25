###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Defer the fused FP8 grouped MLP's weight-gradient GEMMs to the combined-1F1B ``mlp.backward_dw``.

``turbo_fused_grouped_gemm_delay_wgrad``. Primus-Turbo's ``grouped_mlp_fp8`` (TENSORWISE) runs, in
its backward, ``grad_w2`` (variable-K GEMM), the fc2 dgrad with dGLU and ``grad_probs``, the fc1
dgrad (``grad_x``) and ``grad_w1`` (variable-K GEMM). On the combined-1F1B path DeepEP's
dispatch-backward on the communication stream waits for ``grad_x``, so the two wgrad GEMMs sit in
front of it.

Here the op's backward is Turbo's own backward function, run with its two
``_grouped_gemm_fp8_variable_k_impl_wrapper`` calls recorded instead of executed (when they
accumulate into ``main_grad``, the case that can be moved). ``backward_dw`` then runs the recorded
calls, unchanged and in the same order (fc2, then fc1), on the same stream, and fires the experts'
DDP grad-ready hooks that were held back during the backward, in the order they arrived. Nothing
between the two touches the expert ``main_grad``, so every value is bitwise today's.

The deferral is armed only inside the combined-1F1B ``mlp`` node's backward
(``deferred_expert_wgrad_patches``); any other backward of the experts runs today's path.
"""

import importlib
import types
from typing import List, Optional, Tuple

import torch

_CALLS: List[Optional[list]] = [None]  # where the running deferred backward records its wgrad calls


def _turbo():
    # By module path: ``primus_turbo.pytorch.ops.grouped_mlp_fp8`` is also the op's name in its package.
    return importlib.import_module("primus_turbo.pytorch.ops.grouped_mlp_fp8")


def _record_wgrad(*args, **kwargs):
    """Stands in for Turbo's ``_grouped_gemm_fp8_variable_k_impl_wrapper`` inside the deferred backward."""
    turbo = _turbo()
    if _CALLS[0] is None or not kwargs.get("inplace_add_to_out", False):
        # Outside a deferred backward, or a wgrad that autograd must receive as a tensor: run it now.
        return turbo._grouped_gemm_fp8_variable_k_impl_wrapper(*args, **kwargs)
    _CALLS[0].append((args, kwargs))
    out = kwargs["out"]
    # What the wrapper returns after accumulating into ``out``.
    return turbo._get_dummy_wgrad(out.shape, kwargs["out_dtype"])


def _deferred_backward():
    """Turbo's ``FP8GroupedMLPTensorFunc.backward``, its wgrad wrapper resolved to ``_record_wgrad``.

    Built at each call from the module's current globals, so a name Turbo or a patch rebinds later is
    seen here as on Turbo's own path; only the wgrad wrapper differs."""
    turbo = _turbo()
    backward = turbo.FP8GroupedMLPTensorFunc.backward
    if "_grouped_gemm_fp8_variable_k_impl_wrapper" not in backward.__code__.co_names:
        raise RuntimeError(
            "this Primus-Turbo's FP8GroupedMLPTensorFunc.backward does not call "
            "_grouped_gemm_fp8_variable_k_impl_wrapper; turbo_fused_grouped_gemm_delay_wgrad cannot defer its wgrad"
        )
    scope = dict(backward.__globals__)
    scope["_grouped_gemm_fp8_variable_k_impl_wrapper"] = _record_wgrad
    fn = types.FunctionType(
        backward.__code__, scope, backward.__name__, backward.__defaults__, backward.__closure__
    )
    fn.__kwdefaults__ = backward.__kwdefaults__
    fn.__qualname__ = backward.__qualname__
    return fn


class ExpertWgradDeferral:
    """One experts module's deferred wgrad: the recorded GEMM calls and the held DDP hooks."""

    def __init__(self):
        self.armed = False
        self.calls: list = []
        self.hooks: list = []

    @property
    def pending(self) -> bool:
        return bool(self.calls)

    def hold_hook(self, hook, args) -> bool:
        """Hold a DDP grad-ready hook of an expert weight while its wgrad is pending."""
        if not self.pending:
            return False
        self.hooks.append((hook, args))
        return True

    def run(self) -> None:
        """Issue the recorded wgrad GEMMs, then the held hooks, both in their original order."""
        if not self.calls:
            return
        wrapper = _turbo()._grouped_gemm_fp8_variable_k_impl_wrapper
        calls, hooks = self.calls, self.hooks
        self.calls, self.hooks = [], []
        stream = torch.cuda.current_stream()
        try:
            for args, kwargs in calls:
                # Some operands (an FP8 grad_out handed over by the dispatcher) come from the
                # communication stream; they are released after this stream reads them.
                for t in args:
                    if isinstance(t, torch.Tensor):
                        t.record_stream(stream)
                wrapper(*args, **kwargs)
        finally:
            # Fire the held hooks even if a GEMM raised, so no gradient bucket waits forever; the
            # exception still propagates.
            for hook, args in hooks:
                hook(*args)


def _function_class():
    turbo = _turbo()

    class DeferredWgradFP8GroupedMLPTensorFunc(turbo.FP8GroupedMLPTensorFunc):
        @staticmethod
        def forward(ctx, deferral, *args):
            ctx.deferral = deferral
            return turbo.FP8GroupedMLPTensorFunc.forward(ctx, *args)

        @staticmethod
        def backward(ctx, grad_out):
            deferral = ctx.deferral
            if not deferral.armed:
                return (None,) + tuple(turbo.FP8GroupedMLPTensorFunc.backward(ctx, grad_out))
            if deferral.pending:
                raise RuntimeError(
                    "turbo_fused_grouped_gemm_delay_wgrad: the experts' previous wgrad was never run "
                    "(no mlp.backward_dw after its backward)"
                )
            _CALLS[0] = deferral.calls
            try:
                grads = _deferred_backward()(ctx, grad_out)
            except BaseException:
                # A partly recorded wgrad (fc2 without fc1) must not be run later
                deferral.calls.clear()
                deferral.hooks.clear()
                raise
            finally:
                _CALLS[0] = None
            return (None,) + tuple(grads)

    return DeferredWgradFP8GroupedMLPTensorFunc


_FUNC = None


def grouped_mlp_fp8_deferred_wgrad(
    deferral: ExpertWgradDeferral,
    x: torch.Tensor,
    w1,
    w2,
    group_lens: torch.Tensor,
    probs: torch.Tensor,
    trans_w1: bool = False,
    trans_w2: bool = False,
    config=None,
    fuse_wgrad_accum_pattern: Optional[str] = None,
    activation: Optional[str] = None,
    clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    """``grouped_mlp_fp8`` (TENSORWISE) whose wgrad GEMMs ``deferral`` can hold back.

    The argument handling is ``grouped_mlp_fp8``'s for the TENSORWISE branch.
    """
    global _FUNC
    turbo = _turbo()
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensorPair
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
        group_offs_from_lens,
    )

    assert config.granularity == ScalingGranularity.TENSORWISE
    assert config.default_backend is None
    assert probs is not None
    clamp_limit = turbo._check_activation(activation, clamp_limit)
    group_offs = group_offs_from_lens(group_lens)

    def unpair(t) -> Tuple:
        return (t.data, t.data_t) if isinstance(t, QuantizedTensorPair) else (t, None)

    x_data, x_data_t = unpair(x)
    w1_data, w1_data_t = unpair(w1)
    w2_data, w2_data_t = unpair(w2)
    assert w1_data.dtype == w2_data.dtype, "w1 and w2 must have the same dtype"
    out_dtype = torch.promote_types(x_data.dtype, w1_data.dtype)
    if _FUNC is None:
        _FUNC = _function_class()
    return _FUNC.apply(
        deferral,
        x_data,
        probs,
        w1_data,
        w2_data,
        x_data_t,
        w1_data_t,
        w2_data_t,
        group_lens,
        group_offs,
        trans_w1,
        trans_w2,
        activation,
        clamp_limit,
        out_dtype,
        config,
        None,
        fuse_wgrad_accum_pattern,
    )
