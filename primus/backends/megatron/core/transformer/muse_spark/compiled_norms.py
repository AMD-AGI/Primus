###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` regions for the Muse Spark norms (``muse_spark_compile_norms``).

The fused-kernel path (``muse_spark_fused_*``) runs each RMSNorm as one Triton kernel but
leaves the ops around it eager: the residual-gate coefficients and ``alpha * res + beta *
branch``, the sigmoid output gate. Each function below is the eager formula of one whole
region; compiled, Inductor emits one reduction + pointwise kernel per region forward and one
per backward. The math and the roundings are those of the
eager modules in ``norms.py`` / ``attention.py`` (fp32 math, rounded once where they round).
The centered norms take their gain ``centered_gain(w)`` as an fp32 input computed eagerly by
the caller: ``1 + w`` is rounded in the weight's dtype as HF does, and inside a region
Inductor would keep that bf16 sum in fp32.

``gated_residual_norm_math`` also folds the next sublayer's centered norm into the gated
residual (``MuseSparkGatedResidual.gated`` hands the norm output to the next norm, see
``link_next_norm`` in ``norms.py``); ``swiglu_math`` is the expert activation.

Training only: a module in eval mode (evaluation, generation) takes its non-compiled path.
Generation calls every region with a new sequence length at each token and without autograd,
each a new graph of the same code object, and ``fullgraph=True`` stops at the recompile limit.
"""

import torch
import torch.nn.functional as F

__all__ = [
    "compiled",
    "weightless_rms_math",
    "centered_norm_math",
    "input_scaled_norm_math",
    "gated_residual_math",
    "gated_residual_norm_math",
    "o_norm_gate_math",
    "swiglu_math",
    "centered_norm_bwd_accum_math",
    "gated_residual_bwd_accum_math",
]


def _rms32(x32: torch.Tensor, eps: float) -> torch.Tensor:
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)


def weightless_rms_math(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_norm(x.float()).type_as(x)`` (``norms._rms``)."""
    return _rms32(x.float(), eps).to(x.dtype)


def centered_norm_math(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    """``round(norm(x.float()) * gain)``, ``gain = centered_gain(w)`` (``centered_rms_norm_reference``)."""
    return (_rms32(x.float(), eps) * gain).to(x.dtype)


def input_scaled_norm_math(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    """``norm(round(x * gain))``, ``gain = centered_gain(w)`` (``MuseSparkInputScaledRMSNorm`` eager path)."""
    u = (x.float() * gain).to(x.dtype)
    return weightless_rms_math(u, eps)


def gated_residual_math(
    branch: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    post_gain,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """``MuseSparkGatedResidual.gated``: post-norm of the branch (weightless when
    ``post_gain`` is None, input-scaled with that gain otherwise), then ``alpha * res + beta * branch``."""
    if post_gain is None:
        post = weightless_rms_math(branch, eps)
    else:
        post = input_scaled_norm_math(branch, post_gain, eps)
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return (alpha * residual + beta * post).to(residual.dtype)


def gated_residual_norm_math(
    branch: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    post_gain,
    temperature: float,
    eps: float,
    norm_gain: torch.Tensor,
    norm_eps: float,
) -> tuple:
    """The gated residual and the next sublayer's centered norm in one graph: returns the
    new residual ``h`` and ``centered_norm(h)``."""
    h = gated_residual_math(branch, residual, gate, post_gain, temperature, eps)
    return h, centered_norm_math(h, norm_gain, norm_eps)


def swiglu_math(x: torch.Tensor) -> torch.Tensor:
    """``silu(a) * b`` on the halves of ``x`` in its dtype, rounding after the silu and the
    product as the eager glu in ``PrimusGroupedMLP.bias_act_func`` does."""
    a, b = torch.chunk(x, 2, dim=-1)
    return F.silu(a) * b


def o_norm_gate_math(x: torch.Tensor, gate: torch.Tensor, head_dim: int, eps: float) -> torch.Tensor:
    """Per-head weightless ``o_norm`` then Megatron's ``x * sigmoid(gate.float())``."""
    shape = x.shape
    y = weightless_rms_math(x.view(*shape[:-1], -1, head_dim), eps).view(shape)
    return (y * torch.sigmoid(gate.contiguous().view(shape).float())).to(x.dtype)


def _rms_bwd32(n32: torch.Tensor, r: torch.Tensor, gn32: torch.Tensor) -> torch.Tensor:
    """Input gradient of ``n = x * r`` (``r = rsqrt(mean(x**2) + eps)``) for the output gradient ``gn32``."""
    return r * (gn32 - n32 * (gn32 * n32).mean(-1, keepdim=True))


def _row_sum(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1, t.shape[-1]).sum(0)


def _add_into(main: torch.Tensor, grad32: torch.Tensor, param_dtype: torch.dtype) -> None:
    # round to the parameter's dtype first: the param.grad that Megatron's hook would add
    main.add_(grad32.to(param_dtype).to(main.dtype))


def centered_norm_bwd_accum_math(
    x: torch.Tensor,
    gain: torch.Tensor,
    g: torch.Tensor,
    eps: float,
    main: torch.Tensor,
    param_dtype: torch.dtype,
) -> torch.Tensor:
    """Backward of ``centered_norm_math`` (``gain = centered_gain(w)``): returns dx and adds dw
    (rounded to ``param_dtype``, the weight's) into ``main`` (the weight's ``main_grad``) in place
    (``muse_spark_norm_wgrad_accum``)."""
    x32 = x.float()
    r = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    n32 = x32 * r
    g32 = g.float()
    _add_into(main, _row_sum(g32 * n32), param_dtype)
    return _rms_bwd32(n32, r, g32 * gain).to(x.dtype)


def gated_residual_bwd_accum_math(
    branch: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    post_gain,
    g: torch.Tensor,
    temperature: float,
    eps: float,
    gate_main: torch.Tensor,
    post_main,
    post_dtype=None,
) -> tuple:
    """Backward of ``gated_residual_math`` (``post_gain = centered_gain(post weight)``, None for a
    weightless post norm): returns (d branch, d residual) and adds the gate's and the post-norm
    weight's gradients (rounded to ``post_dtype``, the post-norm weight's) into their ``main_grad``
    in place (``muse_spark_norm_wgrad_accum``)."""
    b32 = branch.float()
    if post_gain is None:
        u32 = b32
    else:
        pw1 = post_gain
        u32 = (b32 * pw1).to(branch.dtype).float()
    r = torch.rsqrt(u32.pow(2).mean(-1, keepdim=True) + eps)
    n32 = u32 * r
    post32 = n32.to(branch.dtype).float()
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    sm = torch.sigmoid(-w)
    q = sm * (1.0 + beta)
    alpha = torch.sqrt(torch.clamp(q, min=1e-3))
    g32 = g.float()
    d_residual = (alpha * g32).to(residual.dtype)
    # the gate: through alpha = sqrt(clamp(sigmoid(-w) * (1 + beta), 1e-3)) and beta = sigmoid(w)
    d_alpha = _row_sum(g32 * residual.float())
    d_beta = _row_sum(g32 * post32)
    d_q = torch.where(q >= 1e-3, d_alpha * 0.5 / alpha, torch.zeros_like(alpha))
    d_w = (d_beta + d_q * sm) * beta * (1.0 - beta) - d_q * (1.0 + beta) * sm * (1.0 - sm)
    _add_into(gate_main, d_w / temperature, gate.dtype)
    # the branch: through the post norm (rounded output, so its gradient is rounded too)
    d_post32 = (beta * g32).to(branch.dtype).float()
    d_u32 = _rms_bwd32(n32, r, d_post32)
    if post_gain is None:
        return d_u32.to(branch.dtype), d_residual
    d_u32 = d_u32.to(branch.dtype).float()
    _add_into(post_main, _row_sum(d_u32 * b32), post_dtype)
    return (d_u32 * pw1).to(branch.dtype), d_residual


_COMPILED = {}

# Dynamo's limit of graphs per region (its default: 8; with fullgraph a hard failure). A region has
# one graph per variant of its arguments (a weightless post norm passes None; the first layer's
# residual can have the strides of a transposed [b, s, h] tensor), and each variant compiles
# again, with dynamic shapes, once a shape changes, and once more per size range Inductor's
# reduction heuristics tell apart (e.g. fewer / more than 640 tokens at hidden 8192). Measured
# with variable-length image-QA batches: up to 11 graphs for one region, the same at any depth.
RECOMPILE_LIMIT = 32


def compiled(fn):
    """``fn`` compiled once per process (no graph breaks). Inductor may keep
    an intermediate bf16 value in fp32 inside a fused kernel, so results can differ from
    the eager modules by one bf16 rounding step (``emulate_precision_casts`` would round
    there too, at ~1-2 % of the step on the 4-layer proxy).

    Shapes are static until one changes: under expert parallelism the expert SwiGLU sees a
    different row count every step, and ``dynamic=False`` would recompile for each until
    ``fullgraph=True`` hits the recompile limit. Dynamo's limit is raised to
    ``RECOMPILE_LIMIT`` (never lowered) so the variants of a region fit at changing shapes.

    Inductor's coordinate-descent tuning picks each reduction's block sizes and warps: on gfx1250 the gated residual
    regions and the backward regions run 15-45 % faster than with its default heuristics, for a few seconds more
    compile time per region and shape."""
    c = _COMPILED.get(fn)
    if c is None:
        import torch._dynamo

        if torch._dynamo.config.recompile_limit < RECOMPILE_LIMIT:
            torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
        c = _COMPILED[fn] = torch.compile(
            fn, dynamic=None, fullgraph=True, options={"coordinate_descent_tuning": True}
        )
    return c
