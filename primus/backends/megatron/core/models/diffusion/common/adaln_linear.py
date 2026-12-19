###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The AdaLN modulation linear on Primus-Turbo's AdaLN GEMMs, with its weight gradient into ``main_grad``.

``AdaLN.adaLN_modulation`` ends in a ``ColumnParallelLinear`` ``y[B, N] = silu(c)[B, K] @ W[N, K]^T + b`` that
runs, per block and step, three tiny-M GEMMs (M = the micro-batch, e.g. 32; K = 3072; N = 6 x 3072 in the Flux
joint blocks, 3 x 3072 in the single blocks). Two opt-in keys (no ``mxfp6_`` prefix: the linear is bf16 and does
not need ``fp6``) build that linear as ``AdaLNModulationLinear``, whose forward runs ``AdaLNLinearFunction``:

* ``adaln_gemm_backend: turbo`` -- the forward (with the bias in the epilogue: one rounding), dgrad
  and wgrad run on Primus-Turbo's AdaLN GEMMs (``primus_turbo::adaln_gemm_*``, FlyDSL, gfx950) wherever
  they serve the shape, decided per pass (``adaln_gemm_supported(m, n, k, pass_)``; bf16 with a bias).
  Their envelope (Primus-Turbo's ``adaln_gemm_kernel.ENVELOPE``) covers the modulation tables of Flux,
  SD3 and Wan up to M 64; the dgrad stops at M 32, so at M 64 only the forward and wgrad run there. Every
  other pass, shape, dtype, a GPU without them or a Primus-Turbo without the ops (with a warning) runs on
  torch (hipBLASLt), as ``hipblaslt`` (the default) does.
* ``adaln_wgrad_main_grad`` -- the weight gradient goes into ``weight.main_grad`` by the rules of the
  MXFP6 linears (``primus_turbo_mxfp6_local._select_wgrad_mode``): stored there with beta=0 and recorded in
  ``primus_turbo.pytorch.core.grad_ownership`` (so the ownership patch may skip clearing it) when it is the
  step's single contribution -- one microbatch, first use of the weight, contiguous bf16 ``main_grad``, no
  CUDA graphs -- and on a Turbo GEMM; added into ``main_grad`` otherwise. Off, it goes back to autograd. The store
  needs no alignment rule under ``torch.compile``: ``adaln_gemm_wgrad_out`` is an opaque op that reads ``out``'s address
  when it runs and writes through a temporary where it is not 16-byte aligned (the MXFP6 linears' compiled layers
  cannot read the address, so they add where Megatron's grad buffer is not padded).

The bias gradient (``grad.sum(0)``, as Megatron's linear computes it) always goes back to autograd. Values:
torch's GEMMs and Turbo's differ only in the forward's bias (Megatron adds it to the bf16 GEMM output, a
second rounding; the Turbo forward adds it in fp32) and in the GEMMs' own summation orders.

``AdaLNModulationLinear`` is a ``ColumnParallelLinear`` subclass with the same parameters (so the same
state-dict and sharded-state-dict keys), and AdaLN calls it as a module, so a forward pre-hook on it runs before
the GEMM reads the weight. Megatron's DDP registers one on every module; with ``use_distributed_optimizer`` and
``overlap_param_gather`` it waits for or starts that module's parameter all-gather.

Requires tensor_model_parallel_size=1 and no sequence parallelism on the linear (checked by
``adaln_linear_plan`` when the layer is built; otherwise AdaLN builds Megatron's own linear). ``adaln_wgrad_main_grad``
also needs Megatron DDP: it sets ``grad_added_to_main_grad`` in the forward, the contract of DDP's hook, and
Megatron-FSDP resets that flag when it unshards the weight and then copies the placeholder gradient the layer returns
into ``main_grad``. The plan refuses the key under ``use_megatron_fsdp``, as the MXFP6 linears refuse their fusion.
"""

import warnings
from typing import NamedTuple

import torch
from megatron.core.tensor_parallel.layers import ColumnParallelLinear

from primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local import (
    WGRAD_ACCUMULATE,
    WGRAD_OVERWRITE,
    WGRAD_RETURN,
    _megatron_args,
    _select_wgrad_mode,
    _uses_cuda_graphs,
)

ADALN_GEMM_BACKENDS = ("hipblaslt", "turbo")

try:  # a Primus-Turbo with the AdaLN ops (registers torch.ops.primus_turbo.adaln_gemm_*)
    from primus_turbo.pytorch.kernels.gemm.adaln_gemm_impl import (
        adaln_gemm_available,
        adaln_gemm_supported,
    )
except ImportError:
    adaln_gemm_available = adaln_gemm_supported = None


def _turbo_serves(use_turbo: bool, x: torch.Tensor, weight: torch.Tensor, bias, pass_: str) -> bool:
    """Whether this call's ``pass_`` ("fwd" / "dgrad" / "wgrad") GEMM runs on Turbo: shape and dtype arithmetic
    only (traces)."""
    return (
        use_turbo
        and bias is not None
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and bias.dtype == torch.bfloat16
        and adaln_gemm_supported(x.shape[0], weight.shape[0], weight.shape[1], pass_)
    )


class AdaLNLinearFunction(torch.autograd.Function):
    """``y = x @ W^T + b`` (x 2-D) with each GEMM on Turbo (``use_turbo`` and its pass served) and the weight
    gradient routed by ``wgrad_mode`` (``WGRAD_*`` of the MXFP6 linears). Torch's ops otherwise, as Megatron's
    linear at TP=1 (``x @ W^T``, ``+ b``; ``g @ W``; ``g^T @ x``; ``g.sum(0)``)."""

    @staticmethod
    def forward(ctx, x, weight, bias, use_turbo, wgrad_mode):
        turbo = _turbo_serves(use_turbo, x, weight, bias, "fwd")
        ctx.turbo_dgrad = _turbo_serves(use_turbo, x, weight, bias, "dgrad")
        ctx.turbo_wgrad = _turbo_serves(use_turbo, x, weight, bias, "wgrad")
        ctx.wgrad_mode = wgrad_mode
        ctx.has_bias = bias is not None
        ctx.save_for_backward(x, weight)
        if turbo:
            return torch.ops.primus_turbo.adaln_gemm_fwd(x, weight, bias)
        out = torch.matmul(x, weight.t())
        if bias is not None:
            out = out + bias
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        go = grad_output.contiguous()
        grad_input = None
        if ctx.needs_input_grad[0]:
            if ctx.turbo_dgrad:
                grad_input = torch.ops.primus_turbo.adaln_gemm_dgrad(go, weight)
            else:
                grad_input = go.matmul(weight)
        turbo = ctx.turbo_wgrad
        mode = ctx.wgrad_mode
        if mode == WGRAD_RETURN:
            grad_weight = torch.ops.primus_turbo.adaln_gemm_wgrad(go, x) if turbo else go.t().matmul(x)
        else:
            main_grad = weight.main_grad
            if mode == WGRAD_OVERWRITE and turbo:
                # beta=0 store into main_grad; Turbo records the slice as overwritten
                torch.ops.primus_turbo.adaln_gemm_wgrad_out(go, x, main_grad, True)
            else:
                main_grad.add_(torch.ops.primus_turbo.adaln_gemm_wgrad(go, x) if turbo else go.t().matmul(x))
            # a placeholder Megatron's DDP hook drops unread (grad_added_to_main_grad is set)
            grad_weight = torch.empty_like(weight)
        grad_bias = go.sum(dim=0) if ctx.has_bias else None
        return grad_input, grad_weight, grad_bias, None, None


def _refuse_megatron_fsdp() -> None:
    """Raise when ``adaln_wgrad_main_grad`` is set under Megatron-FSDP (``use_megatron_fsdp`` / ``use_custom_fsdp``).

    Outside a Megatron training run there are no arguments to read, and nothing is refused."""
    args = _megatron_args()
    if args is None:
        return
    if getattr(args, "use_megatron_fsdp", False) or getattr(args, "use_custom_fsdp", False):
        raise ValueError(
            "adaln_wgrad_main_grad writes the AdaLN modulation weight gradient into main_grad, which needs Megatron "
            "DDP; Megatron-FSDP (use_megatron_fsdp) resets the weight's grad_added_to_main_grad flag and then copies "
            "the placeholder gradient the layer returns into main_grad. Set adaln_wgrad_main_grad: false to train "
            "with Megatron-FSDP."
        )


class AdaLNPlan(NamedTuple):
    """What the AdaLN modulation linear does, from the config keys (``adaln_linear_plan``)."""

    use_function: bool  # build AdaLNModulationLinear (AdaLNLinearFunction); False: Megatron's linear
    use_turbo: bool  # the GEMMs on Primus-Turbo's AdaLN ops where they serve the call
    fuse_wgrad: bool  # the weight gradient into main_grad
    overwrite_allowed: bool  # the beta=0 store is allowed (no CUDA graphs)


def adaln_linear_plan(config) -> AdaLNPlan:
    """The ``AdaLNPlan`` of an AdaLN modulation linear (built with ``skip_bias_add=False``), from the config
    keys; read when the layer is built. ``use_function`` is False when neither key is set or the linear is
    tensor- / sequence-parallel (Megatron's linear then)."""
    backend = getattr(config, "adaln_gemm_backend", "hipblaslt")
    if backend not in ADALN_GEMM_BACKENDS:
        raise ValueError(f"adaln_gemm_backend must be one of {list(ADALN_GEMM_BACKENDS)}, got {backend!r}.")
    fuse_wgrad = bool(getattr(config, "adaln_wgrad_main_grad", False))
    use_turbo = backend == "turbo"
    if not (use_turbo or fuse_wgrad):
        return AdaLNPlan(False, False, False, False)
    if fuse_wgrad:
        _refuse_megatron_fsdp()
    if getattr(config, "tensor_model_parallel_size", 1) != 1 or getattr(config, "sequence_parallel", False):
        warnings.warn(
            "adaln_*: the AdaLN modulation linear is tensor- or sequence-parallel; Megatron's path."
        )
        return AdaLNPlan(False, False, False, False)
    if use_turbo:
        if adaln_gemm_supported is None:
            warnings.warn(
                "adaln_gemm_backend 'turbo': this Primus-Turbo has no AdaLN GEMM ops "
                "(primus_turbo.pytorch.kernels.gemm.adaln_gemm_impl); the AdaLN GEMMs run on torch."
            )
            use_turbo = False
        elif not adaln_gemm_available():
            warnings.warn(
                "adaln_gemm_backend 'turbo': no FlyDSL or not gfx950; the AdaLN GEMMs run on torch."
            )
            use_turbo = False
    return AdaLNPlan(True, use_turbo, fuse_wgrad, not _uses_cuda_graphs(config))


def adaln_linear_forward(x, linear, use_turbo: bool, fuse_wgrad: bool, overwrite_allowed: bool):
    """The modulation linear's output (bias included) for ``x[..., K]`` through ``AdaLNLinearFunction``."""
    weight = linear.weight
    mode = _select_wgrad_mode(fuse_wgrad, overwrite_allowed, weight)
    x2 = x.reshape(-1, x.shape[-1])
    out = AdaLNLinearFunction.apply(x2, weight, linear.bias, use_turbo, mode)
    return out.reshape(*x.shape[:-1], out.shape[-1])


class AdaLNModulationLinear(ColumnParallelLinear):
    """AdaLN's modulation ``ColumnParallelLinear`` with the forward of ``AdaLNLinearFunction``.

    Built by AdaLN in place of the plain linear when ``adaln_linear_plan`` says so (``use_function``), with
    the same arguments, parameters and state-dict keys. It is called as a module, so forward pre-hooks (Megatron
    DDP's parameter all-gather wait under ``overlap_param_gather``) run before the weight is read. A call with
    a weight passed in (not the modulation linear's own use) takes Megatron's forward.
    """

    def __init__(self, *args, use_turbo: bool, fuse_wgrad: bool, overwrite_allowed: bool, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_turbo = use_turbo
        self.fuse_wgrad = fuse_wgrad
        self.overwrite_allowed = overwrite_allowed

    def forward(self, input_, *args, **kwargs):
        if args or kwargs or self.skip_bias_add:
            return super().forward(input_, *args, **kwargs)
        out = adaln_linear_forward(input_, self, self.use_turbo, self.fuse_wgrad, self.overwrite_allowed)
        return out, None  # the bias is in ``out``: Megatron's (output, output_bias) with skip_bias_add=False


__all__ = [
    "ADALN_GEMM_BACKENDS",
    "AdaLNLinearFunction",
    "AdaLNModulationLinear",
    "AdaLNPlan",
    "WGRAD_ACCUMULATE",
    "WGRAD_OVERWRITE",
    "WGRAD_RETURN",
    "adaln_linear_forward",
    "adaln_linear_plan",
]
