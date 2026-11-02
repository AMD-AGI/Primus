###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Compile-friendly MXFP6 (E2M3) linear layers for the Megatron local spec.

Built on Primus-Turbo's MXFP6 op layer: the dual packer (``quantize_mxfp6_dual``, one read
of a tensor gives its MXFP6 blobs along both axes), the fused packer with a bias + GELU
prologue (``quantize_mxfp6_fused_dual``) and the A6W6 GEMM on packed operands
(``gemm_fp6_impl`` / ``gemm_fp6_out_impl``). Primus never calls aiter here; Turbo owns
that boundary, including whether the bias is folded into the GEMM's store epilogue or
added by a separate pass (the A6W6 GEMM in today's aiter release has no bias epilogue).

**Operand layouts, planned by Turbo from the backend it resolves.** Each of a layer's GEMMs (forward, dgrad,
wgrad; six in the fused MLP) packs its operands in the layout Primus-Turbo's plan gives it (``mxfp6_gemm_layout``):
Turbo resolves its MXFP6 GEMM backend for the GEMM first (``GEMMFP6KernelDispatcher.resolve``: a pinned backend,
autotune, ``default_backend``, its built-in default, the warned fallback) and plans the layout from it. By default
that backend is the native ``FLYDSL`` kernel and every GEMM is in AITER's blob (``"aiter"``). The tilescale layout
(``"ts_a"`` / ``"ts_b"`` for a tilescale GEMM's A / B operand), which only the ``FLYDSL_HYBRID`` backend (FlyDSL
kernels whose hot loop is a generated asm block) reads, is planned only where that backend is the resolved one and
takes the GEMM. The plan is made in the forward, so every packer writes each direction straight into the layout its
GEMM reads (``mxfp6_pack_role``); nothing is repacked. The hybrid is **opt-in**:

- the YAML key ``mxfp6_default_backend: flydsl_hybrid`` (the Flux MXFP6 recipe's choice) sets
  ``Float6QuantConfig.default_backend``: a default, handed to every Turbo MXFP6 GEMM and to the layout plan
  (``_DEFAULT_BACKEND``); where the hybrid cannot take a GEMM Turbo's dispatcher falls back to the native kernel
  (a warning, a FALLBACK row in the dispatch report, an error under ``PRIMUS_TURBO_STRICT_DISPATCH=1``);
- ``turbo_gemm_backend: fp6:flydsl_hybrid`` (or ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid``) pins it: a pin raises
  where the hybrid cannot take a GEMM; ``fp6:aiter`` / ``fp6:flydsl`` pin the other backends (AITER's layout);
- Turbo's autotune may pick it (it races the hybrid against the native kernel on AITER's layout).

Same codes and scales in either layout and the same fp32 sums, so results do not depend on it -- except a
forward with a bias on AITER, which an aiter without the bias epilogue adds in a second bf16 pass
where FlyDSL's epilogue rounds once.

Compared with the MXFP4 sibling (``primus_turbo_mxfp4_local``) there is no configuration
surface to thread through: the 32-point Hadamard rotation is part of the packer, scales
are per 1x32 block along the contraction axis, and the GEMM layout is planned per shape,
so the Functions take only the tensors and three primitives.

What the layers add over calling ``primus_turbo.pytorch.ops.gemm_fp6``:

- **Bias through the GEMM, bias gradient from the packer.** The bias goes into
  ``gemm_fp6_impl`` and its gradient comes from the column sums the fused packer
  computes while packing ``grad_output``, so there is no separate reduction pass.
- **No column packs in a no-grad forward.** Only the backward reads them.
- **Weight gradient straight into ``main_grad``** (``mxfp6_fused_wgrad_accum``, or
  Megatron's ``gradient_accumulation_fusion``). Per weight and per step the forward picks
  one of three modes (``_select_wgrad_mode``):

  * ``WGRAD_OVERWRITE``: the A6W6 GEMM stores into ``main_grad`` with beta=0 and Turbo
    records the slice in ``primus_turbo.pytorch.core.grad_ownership``, so the
    ownership patch (``grad_buffer_ownership_patches``, ``PRIMUS_TURBO_GRAD_OWNERSHIP=1``)
    may skip zeroing it at the next step. Only when the write is the step's single
    contribution to that ``main_grad``: one microbatch per step, first use of the weight
    in the step, a contiguous bf16 ``main_grad``, no CUDA graphs.
  * ``WGRAD_ACCUMULATE``: the gradient is added into ``main_grad`` (``add_``) and nothing
    is recorded, so the ownership patch clears the slice as usual. This is the fallback
    for several microbatches per step, an fp32 ``main_grad`` or CUDA graphs.
  * ``WGRAD_RETURN``: the gradient goes back to autograd (no fusion requested, or no
    ``main_grad``, e.g. outside Megatron DDP).

  Producers that add into ``main_grad`` (TransformerEngine's or Megatron's accumulate
  fusion, ``WGRAD_ACCUMULATE``) never record ownership, so their slices are always
  cleared; the ownership patch also discards every record when a step has more than one
  microbatch.

**Small gradients into ``main_grad``** (``mxfp6_fused_small_grads``, with the weight-gradient fusion). The
gradients a Function reduces itself -- fc1's bias (fused MLP, from the GELU-backward pack's column
sums) and, in the Flux fusions (``diffusion/flux/mxfp6_fusions``), the QK-norm weights' and the QKV bias's
(fused QKV path, from the packer's partials and column sums) and a single block's fc1 and fc2 biases
(shared-pack / gated Functions, fc2's when taken from the gradient pack's column sums:
``mxfp6_shared_grad_pack_bias`` / ``mxfp6_gate_mul_pack_bias``) -- go into the parameter's ``main_grad``
under the same three modes as its weight (``_small_grad_mode``), so
autograd never materialises them as ``.grad`` and the DDP hook adds nothing. ``WGRAD_OVERWRITE`` copies
(``copy_``) and marks the parameter ``main_grad_overwritten``, which the grad-buffer ownership patch turns
into an ownership record when the parameter's DDP hook runs (the store itself is inside the compiled
backward, where nothing can be recorded); ``WGRAD_ACCUMULATE`` adds the gradient rounded to the parameter's
dtype, exactly what the hook would have added.

**Per-direction precision** (opt-in). ``mxfp6_bwd_fp4_dgrad`` / ``mxfp6_bwd_fp4_wgrad`` run a
linear's dgrad / wgrad in MXFP4 (A4W4): the packers that write the MXFP6 forward operands write
the backward's directions as MXFP4 (``"fp4_a"`` / ``"fp4_b"``: tilescale MXFP4 with the 32-point
Hadamard along the contraction axis) from the same read, the gradient is packed MXFP4 both ways,
and the GEMM runs on Turbo's ``gemm_fp6_impl(layout="fp4")``. A linear can also run its forward in
MXFP4: the Flux joint blocks mark the linears that ``mxfp6_fwd_fp4_joint_mlp`` (``_parts``) and
``mxfp6_fwd_fp4_joint_txt_proj`` name (``diffusion/flux/mxfp6_fusions.mark_joint_fp4_forwards``),
until ``mxfp6_fwd_fp4_heal_iter`` switches them back to MXFP6 (``mxfp6_fwd_fp4_heal_patches``).
A linear carries its forward choice on the module (``_mxfp6_fwd_fp4``, ``_mxfp6_fwd_fp4_healed``),
read in the forward, so a compiled block guards it; the backward's formats are fixed by the
forward that packed for it. These are the keys and numerics of the MXFP6 / MXFP4 Flux recipe
(MXFP6 forward, MXFP4 dgrad and wgrad rounded to nearest, the joint blocks' text stream forward in
MXFP4 until a heal step): MXFP4 GEMMs bit for bit as its A4W4 ones on the same packs.

Shape contract: M, N and K of every linear must be multiples of 256 (each is an output
dimension of one of the three GEMMs). N and K are checked when the layer is built, M by
Turbo at the first forward.

``MXFP6FusedMLP`` (``mxfp6_fused_mlp``) owns fc1 -> bias + GELU(tanh) -> fc2 as one
autograd Function, so the packer applies the activation as a prologue in both directions
and the activation never reaches HBM.

Requires tensor_model_parallel_size=1 and sequence_parallel=False, as the MXFP4 layers do.
"""

import functools
import warnings

import torch
import torch.nn.functional as F
from megatron.core import num_microbatches_calculator
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.mlp import MLP
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import ScalingGranularity

try:  # Primus-Turbo's MXFP6 op layer
    from primus_turbo.pytorch.core.low_precision import Float6QuantConfig
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
        gemm_fp6_impl,
        gemm_fp6_out_impl,
        mxfp6_gemm_layout,
        mxfp6_pack_role,
    )
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        MXFP6Prologue,
        check_mxfp6_support,
        quantize_mxfp6_dual,
        quantize_mxfp6_fused_dual,
        quantize_mxfp6_row,
    )

    _TURBO_MXFP6_ERROR = None
except ImportError as exc:  # an older Primus-Turbo: the module imports, building a layer raises
    _TURBO_MXFP6_ERROR = f"{type(exc).__name__}: {exc}"
    Float6QuantConfig = gemm_fp6_impl = gemm_fp6_out_impl = None
    mxfp6_gemm_layout = mxfp6_pack_role = None
    MXFP6Prologue = check_mxfp6_support = None
    quantize_mxfp6_dual = quantize_mxfp6_fused_dual = quantize_mxfp6_row = None

try:  # a Primus-Turbo with MXFP4 directions in the MXFP6 packers (per-direction precision)
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_fp4_gemm_supported
except ImportError:  # an older one: the mxfp6_*fp4* keys are rejected when a layer is built
    mxfp6_fp4_gemm_supported = None

_GRAN_VALUE = ScalingGranularity.MX_BLOCKWISE.value

# The backend Turbo's MXFP6 GEMMs try first: ``Float6QuantConfig.default_backend``, set from the ``mxfp6_default_backend``
# YAML key when a layer is built (``_init_mxfp6_linear``). None leaves Turbo's own default (the native FLYDSL kernel).
# A default, not a pin: where the backend cannot take a GEMM Turbo's dispatcher falls back (a warning, a FALLBACK row
# in the dispatch report, an error under PRIMUS_TURBO_STRICT_DISPATCH) -- unlike ``turbo_gemm_backend: fp6:...``.
_DEFAULT_BACKEND = None
# ``mxfp6_default_backend`` values: Turbo's MXFP6 backends by name; "default" is Turbo's own default (off).
MXFP6_DEFAULT_BACKEND_NAMES = ("default", "flydsl", "aiter", "flydsl_hybrid")


def parse_default_backend(name):
    """The ``BackendType`` an ``mxfp6_default_backend`` value names, or None for ``"default"`` (and None)."""
    if name is None or name == "default":
        return None
    if name not in MXFP6_DEFAULT_BACKEND_NAMES:
        raise ValueError(f"mxfp6_default_backend must be one of {MXFP6_DEFAULT_BACKEND_NAMES}, got {name!r}")
    try:
        return BackendType[name.upper()]
    except KeyError:
        try:
            import primus_turbo

            version = getattr(primus_turbo, "__version__", "unknown")
        except ImportError:
            version = "not installed"
        raise ValueError(
            f"mxfp6_default_backend: {name!r} names BackendType.{name.upper()}, which the installed Primus-Turbo "
            f"(version {version}) does not have; use a Primus-Turbo with the FLYDSL_HYBRID MXFP6 backend or set "
            "mxfp6_default_backend to 'default'"
        ) from None


def set_default_backend(backend) -> None:
    """Set the backend (a ``BackendType`` or None) every MXFP6 call below hands Turbo as ``default_backend``."""
    global _DEFAULT_BACKEND
    _DEFAULT_BACKEND = backend


def _backend_value():
    """``default_backend`` as the ``BackendType`` value Turbo's GEMM ops take (None: Turbo's default)."""
    return None if _DEFAULT_BACKEND is None else _DEFAULT_BACKEND.value


# Every M, N and K of an MXFP6 linear must be a multiple of this.
MXFP6_ALIGNMENT = 256

# Where a weight gradient goes; see the module docstring. Plain ints so they trace.
WGRAD_RETURN = 0
WGRAD_ACCUMULATE = 1
WGRAD_OVERWRITE = 2

# GEMM layouts (``gemm_fp6_impl(layout=...)``): AITER's A6W6 blob, Turbo's tilescale kernels, or
# MXFP4 (A4W4) on MXFP4 directions of the same packers.
AITER = "aiter"
TILESCALE = "tilescale"
FP4 = "fp4"

# A linear's per-GEMM precision, as bits of one int (plain, so it traces): which of its GEMMs run
# MXFP4. A fused MLP carries fc1's in bits 0-2 and fc2's in bits 3-5 (``_mlp_precision``).
FWD_FP4 = 1
DGRAD_FP4 = 2
WGRAD_FP4 = 4


# ---------------------------------------------------------------------------
# Weight-gradient mode: decided in the forward, carried out in the backward
# ---------------------------------------------------------------------------


def _one_microbatch_per_step() -> bool:
    """Whether the current step has exactly one microbatch.

    False when Megatron's calculator is not set up (a layer used outside a Megatron
    training loop): a beta=0 store is then not provably the only contribution.
    """
    calculator = num_microbatches_calculator._GLOBAL_NUM_MICROBATCHES_CALCULATOR
    return calculator is not None and calculator.get() == 1


def _uses_cuda_graphs(config) -> bool:
    """Whether Megatron's CUDA graphs are configured.

    Megatron then keeps ``grad_added_to_main_grad`` set across steps (a captured graph
    cannot reset it), so "first use in this step" is not observable, and Turbo does not
    record ownership under capture anyway.
    """
    if getattr(config, "enable_cuda_graph", False) or getattr(config, "external_cuda_graph", False):
        return True
    impl = getattr(config, "cuda_graph_impl", None)
    impl = getattr(impl, "value", impl)
    return impl is not None and str(impl).lower() not in ("", "none", "false")


def _select_wgrad_mode(fuse_wgrad: bool, overwrite_allowed: bool, weight: torch.Tensor) -> int:
    """Where this forward's weight gradient goes, and claim ``main_grad`` if it is written here.

    Called from the forward because the backward cannot touch the parameter object's
    attributes under torch.compile (dynamo refuses the mutation and breaks the graph
    around every linear). Setting ``grad_added_to_main_grad`` before the store is safe:
    Megatron's DDP hook that reads it runs after the backward has stored, and
    ``zero_grad_buffer`` clears it at the start of every step.
    """
    if not fuse_wgrad or not torch.is_grad_enabled():
        return WGRAD_RETURN
    main_grad = getattr(weight, "main_grad", None)
    if main_grad is None:
        return WGRAD_RETURN

    already_claimed = bool(getattr(weight, "grad_added_to_main_grad", False))
    weight.grad_added_to_main_grad = True
    if not overwrite_allowed or not _one_microbatch_per_step():
        return WGRAD_ACCUMULATE
    if already_claimed:
        # One microbatch, yet the weight already contributed this step: it is used twice
        # (shared weight). The earlier use was already given the beta=0 store, which would
        # run last in the backward and erase this use's gradient.
        raise RuntimeError(
            "An MXFP6 linear weight was used twice in one training step with "
            "mxfp6_fused_wgrad_accum / gradient_accumulation_fusion. Its beta=0 weight-gradient "
            "store would overwrite the other use's gradient; turn the fusion off for this model."
        )
    if main_grad.dtype != torch.bfloat16 or not main_grad.is_contiguous():
        return WGRAD_ACCUMULATE
    return WGRAD_OVERWRITE


def _wgrad(mode, weight, g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype, layout=AITER):
    """Weight gradient ``[N, K] = grad^T @ input`` from the packs contracting M, in ``layout``.

    Returns what autograd gets for the weight: the gradient itself for ``WGRAD_RETURN``,
    otherwise a placeholder that Megatron's DDP hook drops unread (it is only there
    because the hook asserts a gradient when ``overlap_grad_reduce`` is on).
    """
    if mode == WGRAD_RETURN:
        return gemm_fp6_impl(
            g_col,
            g_col_s,
            a_col,
            a_col_s,
            n,
            k,
            m,
            out_dtype,
            _GRAN_VALUE,
            layout=layout,
            default_backend=_backend_value(),
        )
    main_grad = weight.main_grad
    if mode == WGRAD_OVERWRITE:
        # beta=0 store; Turbo records the slice as overwritten (record_ownership).
        gemm_fp6_out_impl(
            g_col,
            g_col_s,
            a_col,
            a_col_s,
            main_grad,
            n,
            k,
            m,
            _GRAN_VALUE,
            None,
            True,
            layout=layout,
            default_backend=_backend_value(),
        )
    else:
        main_grad.add_(
            gemm_fp6_impl(
                g_col,
                g_col_s,
                a_col,
                a_col_s,
                n,
                k,
                m,
                out_dtype,
                _GRAN_VALUE,
                layout=layout,
                default_backend=_backend_value(),
            )
        )
    return torch.empty_like(weight)


def _small_grad_mode(module, param) -> int:
    """Where a small reduction gradient of ``param`` goes (``mxfp6_fused_small_grads``), claiming its
    ``main_grad`` as ``_select_wgrad_mode`` does for a weight. ``module``: the MXFP6 linear whose settings
    apply (its ``_mxfp6_fused_small_grads``, ``_mxfp6_fuse_wgrad``, ``_mxfp6_overwrite_allowed``).

    ``WGRAD_OVERWRITE`` also sets ``param.main_grad_overwritten``: the backward stores the whole gradient
    with ``copy_`` inside the compiled region, so the ownership record is left to the parameter's DDP hook
    (``grad_buffer_ownership_patches``), which runs after that store; ``zero_grad_buffer`` clears the flag.
    """
    if param is None or not module._mxfp6_fused_small_grads or not param.requires_grad:
        return WGRAD_RETURN
    mode = _select_wgrad_mode(module._mxfp6_fuse_wgrad, module._mxfp6_overwrite_allowed, param)
    if mode == WGRAD_OVERWRITE:
        param.main_grad_overwritten = True
    return mode


def _small_grad(mode, param, partial, dims, out_dtype):
    """A reduction gradient ``partial.sum(dims)`` (bias column sums, norm-weight partials) in ``mode``.

    Returns what autograd gets: the gradient (``WGRAD_RETURN``, in ``out_dtype``), else a placeholder the
    DDP hook drops unread. ``WGRAD_OVERWRITE``: copied into ``main_grad`` (the MXFP6 / MXFP4 Flux
    recipe's ``fused_small_grads`` write, bit for bit). ``WGRAD_ACCUMULATE``: rounded to the parameter's
    dtype and added, as the hook would have added ``.grad``.
    """
    if mode == WGRAD_RETURN:
        return partial.sum(dims).to(out_dtype)
    main_grad = param.main_grad
    if mode == WGRAD_OVERWRITE:
        main_grad.copy_(partial.sum(dims).to(main_grad.dtype))
    else:
        main_grad.add_(partial.sum(dims).to(param.dtype))
    return torch.empty_like(param)


# ---------------------------------------------------------------------------
# GEMM layouts, packing and the forward GEMM
# ---------------------------------------------------------------------------


def _publish_turbo_gemm_backend() -> None:
    """Publish the ``turbo_gemm_backend`` YAML key to Turbo before the layout policy reads it.

    The TE-spec PrimusTurbo linears publish it when they are built; a local-spec MXFP6 recipe
    may build none of them, so ``turbo_gemm_backend: fp6:aiter`` would otherwise not reach Turbo.
    """
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except (AssertionError, ImportError):  # outside a Megatron training run: the env var only
        return
    if getattr(args, "turbo_gemm_backend", "default") != "default":
        from primus.backends.megatron.core.extensions.primus_turbo import (
            _apply_turbo_gemm_backend_env,
        )

        _apply_turbo_gemm_backend_env()


def _operand_layout() -> str:
    """The layers' operand-layout policy: Turbo's ``Float6QuantConfig().operand_layout`` (``"auto"``). Turbo resolves
    its MXFP6 GEMM backend for each GEMM and plans the layout from it (``_gemm_layout``): AITER's blob unless the
    FLYDSL_HYBRID backend is the resolved one.

    Read when a layer is built, as the MXFP4 layers read theirs, so the traced forward only
    sees a string.
    """
    return Float6QuantConfig(default_backend=_DEFAULT_BACKEND).operand_layout


def _gemm_layout(
    operand_layout: str,
    m: int,
    n: int,
    k: int,
    bias: bool = False,
    fp4: bool = False,
    direction: str = "GEMM",
) -> str:
    """Layout of the GEMM ``out[m, n] = A[m, k] @ B[n, k]^T``: MXFP4 when asked for (``fp4``) and
    served, else Turbo's plan for MXFP6 (``mxfp6_gemm_layout``): it resolves the dispatcher's backend for the GEMM
    (``_DEFAULT_BACKEND`` as the default) and picks the layout from it, once per shape and setting (answered from
    Turbo's cache; under torch.compile the resolution is a constant of the traced graph, no graph break).
    """
    if fp4:
        if mxfp6_fp4_gemm_supported(m, n, k):
            return FP4
        _warn_fp4_unserved(direction, m, n, k)
    return mxfp6_gemm_layout(
        m, n, k, bias=bias, operand_layout=operand_layout, default_backend=_DEFAULT_BACKEND
    )


_FP4_UNSERVED = set()  # (direction, m, n, k) already reported


def _warn_fp4_unserved(direction: str, m: int, n: int, k: int) -> None:
    """Warn once per (direction, shape) that a GEMM asked for in MXFP4 runs MXFP6: Turbo does not serve the shape.

    Not while torch.compile traces (a warning there would break the graph); an eager forward of the same
    shapes reports it.
    """
    if torch.compiler.is_compiling() or (direction, m, n, k) in _FP4_UNSERVED:
        return
    _FP4_UNSERVED.add((direction, m, n, k))
    warnings.warn(
        f"MXFP6 linear: the {direction} GEMM out[{m}, {n}] (K={k}) was asked for in MXFP4, but Primus-Turbo "
        "does not serve that shape in MXFP4; it runs MXFP6.",
        stacklevel=3,
    )


_role = mxfp6_pack_role  # the pack layout of a GEMM's A (True) or B (False) operand in its layout


def _linear_layouts(operand_layout: str, m: int, n: int, k: int, bias: bool, precision: int = 0):
    """``(forward, dgrad, wgrad)`` layouts of ``Y[M, N] = X[M, K] @ W[N, K]^T (+ b)``.

    forward ``[M, N] = X_row @ W_row^T`` (with the bias), dgrad ``[M, K] = G_row @ W_col^T``,
    wgrad ``[N, K] = G_col @ X_col^T``. ``precision``: the ``*_FP4`` bits of the GEMMs that run
    MXFP4.
    """
    return (
        _gemm_layout(operand_layout, m, n, k, bias, bool(precision & FWD_FP4), "forward"),
        _gemm_layout(operand_layout, m, k, n, False, bool(precision & DGRAD_FP4), "dgrad"),
        _gemm_layout(operand_layout, n, k, m, False, bool(precision & WGRAD_FP4), "wgrad"),
    )


def _mlp_layouts(operand_layout: str, m: int, k: int, f: int, h: int, precision: int = 0):
    """``(fc1, fc2)`` layouts of the fused MLP ``[M, K] -> [M, F] -> [M, H]``, each as
    ``_linear_layouts``; neither forward GEMM carries a bias (fc1's is in the GELU prologue,
    fc2's goes back to the caller). ``precision``: fc1's bits, then fc2's shifted by 3."""
    return (
        _linear_layouts(operand_layout, m, f, k, False, precision & 7),
        _linear_layouts(operand_layout, m, h, f, False, (precision >> 3) & 7),
    )


def _pack(x: torch.Tensor, grad_enabled: bool, row_layout: str = AITER, col_layout: str = AITER):
    """``(row, row_scale, col, col_scale)``; the column pair only when a backward will read it.

    Each direction in the pack layout of the GEMM that reads it (``_role``).
    """
    if grad_enabled:
        return quantize_mxfp6_dual(x, row_layout, col_layout)
    row, row_s = quantize_mxfp6_row(x, row_layout)
    return row, row_s, None, None


def _pack_grad(grad_2d: torch.Tensor, want_col_sum: bool, row_layout: str = AITER, col_layout: str = AITER):
    """Dual pack of a gradient, plus its column sums (a bias gradient) when asked.

    The fused packer with the identity prologue writes the same packs as the dual packer.
    """
    if not want_col_sum:
        return (*quantize_mxfp6_dual(grad_2d, row_layout, col_layout), None)
    row, row_s, col, col_s, col_sum = quantize_mxfp6_fused_dual(
        grad_2d, None, None, MXFP6Prologue.IDENTITY, True, row_layout, col_layout
    )
    return row, row_s, col, col_s, col_sum.sum(0)


def _forward_gemm(a_row, a_row_s, b_row, b_row_s, m, n, k, out_dtype, bias, layout=AITER):
    """``out[M, N] = A[M, K] @ B[N, K]^T (+ bias)`` on the row packs: every forward GEMM here.

    ``layout``: ``TILESCALE`` when the row packs are tilescale (A as ``"ts_a"``, B as
    ``"ts_b"``), ``AITER`` for blobs (Turbo's plan, ``_gemm_layout``).
    """
    return gemm_fp6_impl(
        a_row,
        a_row_s,
        b_row,
        b_row_s,
        m,
        n,
        k,
        out_dtype,
        _GRAN_VALUE,
        bias,
        layout=layout,
        default_backend=_backend_value(),
    )


def _gemm_bias(bias, out_dtype):
    """The bias as the GEMM takes it: same dtype as the output."""
    return bias if bias is None or bias.dtype == out_dtype else bias.to(out_dtype)


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------


def _linear_fwd(x_2d, weight, bias, grad_enabled, layouts, out_dtype, run_gemm=True):
    """The forward of ``Y = X @ W^T (+ b)`` on a 2-D input: packs both operands in the layouts the plan
    ``layouts`` (``_linear_layouts``) reads them in and runs the forward GEMM.

    Returns ``(out, cols)`` with ``cols = (a_col, a_col_s, b_col, b_col_s)`` (None in a no-grad forward), or with
    ``run_gemm=False`` the forward GEMM's operands ``(a_row, a_row_s, b_row, b_row_s)`` in place of ``out`` (a
    caller that runs that GEMM fused with another; ``bias`` is then not applied)."""
    m, k = x_2d.shape
    n = weight.shape[0]
    fwd, dgrad, wgrad = layouts
    a_row, a_row_s, a_col, a_col_s = _pack(x_2d, grad_enabled, _role(fwd, True), _role(wgrad, False))
    b_row, b_row_s, b_col, b_col_s = _pack(weight, grad_enabled, _role(fwd, False), _role(dgrad, False))
    cols = (a_col, a_col_s, b_col, b_col_s)
    if not run_gemm:
        return (a_row, a_row_s, b_row, b_row_s), cols
    return (
        _forward_gemm(a_row, a_row_s, b_row, b_row_s, m, n, k, out_dtype, _gemm_bias(bias, out_dtype), fwd),
        cols,
    )


def _linear_bwd(g_packs, cols, mode, weight, mnk, layouts, out_dtype, grad_input_out=None):
    """dgrad and wgrad of ``Y = X @ W^T`` from the gradient's packs ``g_packs = (g_row, g_row_s, g_col,
    g_col_s)`` (in the roles of ``layouts``' dgrad / wgrad) and the forward's saved ``cols``.

    Returns ``(grad_input_2d, grad_weight)``; with ``grad_input_out`` (a contiguous ``[M, K]`` block) the dgrad
    GEMM stores into it (beta = 0) and that block is returned."""
    g_row, g_row_s, g_col, g_col_s = g_packs
    a_col, a_col_s, b_col, b_col_s = cols
    m, n, k = mnk
    _, dgrad, wgrad = layouts
    # dgrad [M, K] = grad[M, N] @ W[N, K]: grad contracting N (row), W contracting N (col).
    if grad_input_out is None:
        grad_input = gemm_fp6_impl(
            g_row, g_row_s, b_col, b_col_s, m, k, n, out_dtype, _GRAN_VALUE,
            layout=dgrad, default_backend=_backend_value(),
        )  # fmt: skip
    else:
        gemm_fp6_out_impl(
            g_row, g_row_s, b_col, b_col_s, grad_input_out, m, k, n, _GRAN_VALUE, None, False,
            layout=dgrad, default_backend=_backend_value(),
        )  # fmt: skip
        grad_input = grad_input_out
    # wgrad [N, K] = grad^T @ X: both contracting M (col).
    grad_weight = _wgrad(mode, weight, g_col, g_col_s, a_col, a_col_s, n, k, m, out_dtype, wgrad)
    return grad_input, grad_weight


class MXFP6LinearFunction(torch.autograd.Function):
    """``Y = X @ W^T (+ b)`` with MXFP6 forward, dgrad and wgrad.

    The column-direction blobs leave the forward as extra outputs so that
    ``setup_context`` can save them; all non-tensor state is primitive so torch.compile
    traces without graph breaks.

    Args (forward): input ``[..., K]``, weight ``[N, K]``, bias ``[N]`` or None,
    ``wgrad_mode`` (``WGRAD_*``), ``grad_enabled`` (sampled by the caller: inside
    ``forward`` grad mode is always off), ``operand_layout`` (``_operand_layout``: the policy
    Turbo's plan follows per GEMM), ``precision`` (``*_FP4`` bits: the GEMMs that run
    MXFP4, ``_precision``).
    """

    @staticmethod
    def forward(input, weight, bias, wgrad_mode, grad_enabled, operand_layout, precision=0):
        out_dtype = input.dtype
        input_2d = input.reshape(-1, input.shape[-1])
        m, k = input_2d.shape
        n = weight.shape[0]
        layouts = _linear_layouts(operand_layout, m, n, k, bias is not None, precision)
        output, cols = _linear_fwd(input_2d, weight, bias, grad_enabled, layouts, out_dtype)
        output = output.reshape(*input.shape[:-1], n)
        return (output,) + cols

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, wgrad_mode, grad_enabled, operand_layout, *rest = inputs
        precision = rest[0] if rest else 0
        ctx.n_inputs = len(inputs)  # ``precision`` may be left to its default
        if not grad_enabled:
            return
        _, a_col, a_col_s, b_col, b_col_s = output
        ctx.mark_non_differentiable(a_col, a_col_s, b_col, b_col_s)
        ctx.wgrad_mode = wgrad_mode
        ctx.out_dtype = input.dtype
        ctx.orig_shape = input.shape
        ctx.bias_dtype = None if bias is None else bias.dtype
        # The blobs carry no shape.
        ctx.mnk = (input.numel() // input.shape[-1], weight.shape[0], input.shape[-1])
        # The backward's GEMM layouts, as the forward packed the saved columns for them.
        ctx.layouts = _linear_layouts(operand_layout, *ctx.mnk, bias is not None, precision)
        # The weight rides along only when the backward writes its main_grad.
        extra = (weight,) if wgrad_mode != WGRAD_RETURN else ()
        ctx.save_for_backward(a_col, a_col_s, b_col, b_col_s, *extra)

    @staticmethod
    def backward(ctx, grad_output, *_):
        a_col, a_col_s, b_col, b_col_s, *extra = ctx.saved_tensors
        m, n, k = ctx.mnk
        out_dtype = ctx.out_dtype
        want_bias_grad = ctx.needs_input_grad[2]

        grad_2d = grad_output.reshape(-1, n)
        if grad_2d.dtype != out_dtype:
            grad_2d = grad_2d.to(out_dtype)
        grad_2d = grad_2d.contiguous()
        _, dgrad, wgrad = ctx.layouts
        *g_packs, bias_sum = _pack_grad(grad_2d, want_bias_grad, _role(dgrad, True), _role(wgrad, True))
        weight = extra[0] if extra else None
        grad_input, grad_weight = _linear_bwd(
            g_packs, (a_col, a_col_s, b_col, b_col_s), ctx.wgrad_mode, weight, ctx.mnk, ctx.layouts, out_dtype
        )
        grad_input = grad_input.reshape(ctx.orig_shape)
        grad_bias = bias_sum.to(ctx.bias_dtype) if want_bias_grad else None
        return (grad_input, grad_weight, grad_bias) + (None,) * (ctx.n_inputs - 3)


def _check_alignment(name: str, **dims) -> None:
    bad = {key: value for key, value in dims.items() if value % MXFP6_ALIGNMENT}
    if bad:
        raise ValueError(
            f"{name}: MXFP6 needs every GEMM dimension to be a multiple of {MXFP6_ALIGNMENT} "
            f"(each is an output dimension of the forward, dgrad or wgrad GEMM), got "
            + ", ".join(f"{key}={value}" for key, value in bad.items())
        )


def _init_mxfp6_linear(module) -> None:
    """Shared ``__init__`` tail of both MXFP6 parallel linears."""
    name = type(module).__name__
    config = module.config
    if config.tensor_model_parallel_size != 1:
        raise ValueError(
            f"{name} requires tensor_model_parallel_size=1. Got {config.tensor_model_parallel_size}."
        )
    if module.sequence_parallel:
        raise ValueError(f"{name} requires sequence_parallel=False.")
    if getattr(config, "delay_wgrad_compute", False):
        raise ValueError(f"{name} does not support delay_wgrad_compute.")
    out_features, in_features = module.weight.shape
    _check_alignment(name, in_features=in_features, out_features=out_features)

    if _TURBO_MXFP6_ERROR is not None:
        raise RuntimeError(f"{name} needs a Primus-Turbo with the MXFP6 op layer ({_TURBO_MXFP6_ERROR})")
    supported, reason = check_mxfp6_support()
    if not supported:
        raise RuntimeError(f"MXFP6 not supported on this device: {reason}")

    # Megatron's own flag means the same thing for every linear: the producer writes
    # main_grad itself. mxfp6_fused_wgrad_accum asks for it on the MXFP6 linears only.
    module._mxfp6_fuse_wgrad = bool(module.gradient_accumulation_fusion) or bool(
        getattr(config, "mxfp6_fused_wgrad_accum", False)
    )
    module._mxfp6_overwrite_allowed = not _uses_cuda_graphs(config)
    # mxfp6_fused_small_grads: only with the weight-gradient fusion (BaseDiffusionConfig checks the keys).
    module._mxfp6_fused_small_grads = module._mxfp6_fuse_wgrad and bool(
        getattr(config, "mxfp6_fused_small_grads", False)
    )
    _publish_turbo_gemm_backend()
    set_default_backend(parse_default_backend(getattr(config, "mxfp6_default_backend", "default")))
    module._mxfp6_operand_layout = _operand_layout()
    module._mxfp6_bwd_precision = _backward_precision(config, name)
    # The forward in MXFP4 (mark_joint_fp4_forwards sets it on the linears the mxfp6_fwd_fp4_* keys
    # name) until the heal switch (mxfp6_fwd_fp4_heal_patches) sets _mxfp6_fwd_fp4_healed.
    module._mxfp6_fwd_fp4 = False
    module._mxfp6_fwd_fp4_healed = False


def _backward_precision(config, name: str = "MXFP6 linear") -> int:
    """The ``DGRAD_FP4`` / ``WGRAD_FP4`` bits of ``mxfp6_bwd_fp4_dgrad`` / ``mxfp6_bwd_fp4_wgrad``."""
    bits = (DGRAD_FP4 if getattr(config, "mxfp6_bwd_fp4_dgrad", False) else 0) | (
        WGRAD_FP4 if getattr(config, "mxfp6_bwd_fp4_wgrad", False) else 0
    )
    if bits:
        _require_fp4_turbo(name)
    return bits


def _require_fp4_turbo(name: str) -> None:
    if mxfp6_fp4_gemm_supported is None:
        raise RuntimeError(
            f"{name}: an mxfp6_*fp4* key is set, but this Primus-Turbo has no MXFP4 directions in its MXFP6 "
            "packers (gemm_fp6_impl(layout='fp4'))."
        )


def _precision(module) -> int:
    """The ``*_FP4`` bits of a linear's GEMMs for this forward. Read in the forward, so a compiled
    block guards the module's flags and recompiles when the heal switch flips them."""
    fwd = module._mxfp6_fwd_fp4 and not module._mxfp6_fwd_fp4_healed
    return module._mxfp6_bwd_precision | (FWD_FP4 if fwd else 0)


def _mxfp6_linear_forward(module, input, weight, bias):
    mode = _select_wgrad_mode(module._mxfp6_fuse_wgrad, module._mxfp6_overwrite_allowed, weight)
    return MXFP6LinearFunction.apply(
        input, weight, bias, mode, torch.is_grad_enabled(), module._mxfp6_operand_layout, _precision(module)
    )[0]


class MXFP6ColumnParallelLinear(ColumnParallelLinear):
    """ColumnParallelLinear in MXFP6. torch.compile friendly.

    Requires tensor_model_parallel_size=1 and sequence_parallel=False, and both feature
    dimensions a multiple of 256.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_mxfp6_linear(self)

    def _forward_impl(self, input, weight, *args, **kwargs):
        return _mxfp6_linear_forward(self, input, weight, kwargs.get("bias", None))


class MXFP6RowParallelLinear(RowParallelLinear):
    """RowParallelLinear in MXFP6. torch.compile friendly.

    Requires tensor_model_parallel_size=1 and sequence_parallel=False, and both feature
    dimensions a multiple of 256.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _init_mxfp6_linear(self)

    def _forward_impl(self, input, weight, *args, **kwargs):
        return _mxfp6_linear_forward(self, input, weight, kwargs.get("bias", None))


# ---------------------------------------------------------------------------
# MLP with the bias + GELU folded into the packer
# ---------------------------------------------------------------------------


def _mlp_fwd(x, w1, b1, w2, grad_enabled, layouts, out_dtype, run_fc2=True):
    """fc1 GEMM -> bias + GELU(tanh) in the packer -> fc2 GEMM on a 2-D input ``x``, each GEMM in the plan
    ``layouts`` (``_mlp_layouts``). Returns ``(out, y1, blobs)``: ``y1`` the fc1 output (the activation's saved
    input), ``blobs`` the backward's column packs ``(x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col,
    w2_col_s)`` (activation / input ones None in a no-grad forward). With ``run_fc2=False`` fc2's operands
    ``(a_row, a_row_s, w2_row, w2_row_s)`` come back in place of ``out``."""
    m, k = x.shape
    f = w1.shape[0]
    h = w2.shape[0]
    fc1, fc2 = layouts
    x_row, x_row_s, x_col, x_col_s = _pack(x, grad_enabled, _role(fc1[0], True), _role(fc1[2], False))
    w1_row, w1_row_s, w1_col, w1_col_s = _pack(w1, grad_enabled, _role(fc1[0], False), _role(fc1[1], False))
    y1 = _forward_gemm(x_row, x_row_s, w1_row, w1_row_s, m, f, k, out_dtype, None, fc1[0])

    # The fused packer has no row-only mode, so a no-grad forward still packs both ways.
    a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
        y1,
        None,
        _gemm_bias(b1, out_dtype),
        MXFP6Prologue.BIAS_GELU,
        False,
        _role(fc2[0], True),
        _role(fc2[2], False),
    )
    if not grad_enabled:
        a_col = a_col_s = None
    w2_row, w2_row_s, w2_col, w2_col_s = _pack(w2, grad_enabled, _role(fc2[0], False), _role(fc2[1], False))
    blobs = (x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s)
    if not run_fc2:
        return (a_row, a_row_s, w2_row, w2_row_s), y1, blobs
    output = _forward_gemm(a_row, a_row_s, w2_row, w2_row_s, m, h, f, out_dtype, None, fc2[0])
    return output, y1, blobs


def _mlp_bwd(g2_packs, y1, blobs, b1, w1, w2, modes, mkfh, layouts, out_dtype, want_b1_grad):
    """The fused MLP's backward from fc2's gradient packs ``g2_packs = (g2_row, g2_row_s, g2_col, g2_col_s)``
    (in the roles of fc2's dgrad / wgrad). Returns ``(grad_x_2d, grad_w1, b1_col_sum or None, grad_w2)``."""
    x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s = blobs
    g2_row, g2_row_s, g2_col, g2_col_s = g2_packs
    w1_mode, w2_mode = modes
    m, k, f, h = mkfh
    (_, fc1_dgrad, fc1_wgrad), (_, fc2_dgrad, fc2_wgrad) = layouts

    # fc2 dgrad [M, F] and wgrad [H, F].
    grad_a = gemm_fp6_impl(
        g2_row, g2_row_s, w2_col, w2_col_s, m, f, h, out_dtype, _GRAN_VALUE,
        layout=fc2_dgrad, default_backend=_backend_value(),
    )  # fmt: skip
    grad_w2 = _wgrad(w2_mode, w2, g2_col, g2_col_s, a_col, a_col_s, h, f, m, out_dtype, fc2_wgrad)

    # grad_y1 = gelu'(y1 + b1) * grad_a, packed without being assembled.
    g1_row, g1_row_s, g1_col, g1_col_s, b1_sum = quantize_mxfp6_fused_dual(
        y1,
        grad_a,
        _gemm_bias(b1, out_dtype),
        MXFP6Prologue.BIAS_GELU_BACKWARD,
        want_b1_grad,
        _role(fc1_dgrad, True),
        _role(fc1_wgrad, True),
    )

    # fc1 dgrad [M, K] and wgrad [F, K].
    grad_x = gemm_fp6_impl(
        g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, out_dtype, _GRAN_VALUE,
        layout=fc1_dgrad, default_backend=_backend_value(),
    )  # fmt: skip
    grad_w1 = _wgrad(w1_mode, w1, g1_col, g1_col_s, x_col, x_col_s, f, k, m, out_dtype, fc1_wgrad)
    return grad_x, grad_w1, (b1_sum if want_b1_grad else None), grad_w2


class MXFP6MLPFunction(torch.autograd.Function):
    """fc1 GEMM -> bias + GELU(tanh) -> fc2 GEMM as one op; the activation never reaches HBM.

    Forward: ``y1 = x @ w1^T`` (no bias), then the fused packer packs
    ``gelu_tanh(y1 + b1)`` in both directions straight from ``y1``. Backward: the fused
    packer packs ``gelu_tanh'(y1 + b1) * grad_a`` the same way and returns its column
    sums, which are fc1's bias gradient. ``y1`` is saved, which is what the unfused MLP
    saves for the activation's backward too. fc2's bias is not applied here: Megatron's
    MLP returns it to the caller (``skip_bias_add``).

    ``operand_layout``: as for ``MXFP6LinearFunction``, per GEMM (``_mlp_layouts``); the fused
    packer writes the activation and fc1's gradient in the layouts their GEMMs read.
    ``precision``: the ``*_FP4`` bits of fc1, and of fc2 shifted by 3 (``_mlp_precision``).
    ``b1_mode``: where fc1's bias gradient goes (``_small_grad_mode``, ``mxfp6_fused_small_grads``).
    """

    @staticmethod
    def forward(
        hidden_states, w1, b1, w2, w1_mode, w2_mode, grad_enabled, operand_layout, precision=0, b1_mode=0
    ):
        out_dtype = hidden_states.dtype
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        m, k = x.shape
        f = w1.shape[0]
        h = w2.shape[0]
        layouts = _mlp_layouts(operand_layout, m, k, f, h, precision)
        output, y1, blobs = _mlp_fwd(x, w1, b1, w2, grad_enabled, layouts, out_dtype)
        output = output.reshape(*hidden_states.shape[:-1], h)
        return (output, y1) + blobs

    @staticmethod
    def setup_context(ctx, inputs, output):
        hidden_states, w1, b1, w2, w1_mode, w2_mode, grad_enabled, operand_layout, *rest = inputs
        precision = rest[0] if rest else 0
        ctx.b1_mode = rest[1] if len(rest) > 1 else WGRAD_RETURN
        ctx.n_inputs = len(inputs)  # ``precision`` / ``b1_mode`` may be left to their defaults
        if not grad_enabled:
            return
        _, y1, *blobs = output
        ctx.mark_non_differentiable(y1, *blobs)
        ctx.modes = (w1_mode, w2_mode)
        ctx.out_dtype = hidden_states.dtype
        ctx.orig_shape = hidden_states.shape
        ctx.b1_dtype = None if b1 is None else b1.dtype
        ctx.mkfh = (
            hidden_states.numel() // hidden_states.shape[-1],
            hidden_states.shape[-1],
            w1.shape[0],
            w2.shape[0],
        )
        ctx.layouts = _mlp_layouts(operand_layout, *ctx.mkfh, precision)
        weights = tuple(w for w, mode in ((w1, w1_mode), (w2, w2_mode)) if mode != WGRAD_RETURN)
        # b1 is needed to recompute the pre-activation for the GELU derivative.
        ctx.has_b1 = b1 is not None
        ctx.save_for_backward(y1, *blobs, *((b1,) if b1 is not None else ()), *weights)

    @staticmethod
    def backward(ctx, grad_output, *_):
        y1, *rest = ctx.saved_tensors
        blobs, rest = tuple(rest[:8]), rest[8:]
        b1 = rest.pop(0) if ctx.has_b1 else None
        w1_mode, w2_mode = ctx.modes
        w1 = rest.pop(0) if w1_mode != WGRAD_RETURN else None
        w2 = rest.pop(0) if w2_mode != WGRAD_RETURN else None
        h = ctx.mkfh[3]
        out_dtype = ctx.out_dtype
        (_, fc2_dgrad, fc2_wgrad) = ctx.layouts[1]

        g2 = grad_output.reshape(-1, h)
        if g2.dtype != out_dtype:
            g2 = g2.to(out_dtype)
        g2_packs = quantize_mxfp6_dual(g2.contiguous(), _role(fc2_dgrad, True), _role(fc2_wgrad, True))
        want_b1_grad = ctx.needs_input_grad[2]
        grad_x, grad_w1, b1_sum, grad_w2 = _mlp_bwd(
            g2_packs, y1, blobs, b1, w1, w2, ctx.modes, ctx.mkfh, ctx.layouts, out_dtype, want_b1_grad
        )
        grad_x = grad_x.reshape(ctx.orig_shape)
        grad_b1 = _small_grad(ctx.b1_mode, b1, b1_sum, 0, ctx.b1_dtype) if want_b1_grad else None
        return (grad_x, grad_w1, grad_b1, grad_w2) + (None,) * (ctx.n_inputs - 4)


def _is_tanh_gelu(fn) -> bool:
    """Whether ``fn`` is exactly ``F.gelu(approximate="tanh")``, the prologue's function.

    Not any GELU: Flux's default ``openai_gelu_no_jit`` computes the same function in a
    different order and disagrees with the prologue well above its rounding.
    """
    return (
        isinstance(fn, functools.partial) and fn.func is F.gelu and fn.keywords.get("approximate") == "tanh"
    )


def fused_mlp_unusable_reason(mlp) -> str:
    """Why ``MXFP6FusedMLP`` cannot fuse this MLP, or ``""`` if it can.

    Each branch is a path of ``MLP.forward`` that the fused Function does not reproduce.
    """
    config = mlp.config
    if config.gated_linear_unit:
        return "gated_linear_unit splits the fc1 output, which the prologue does not do"
    if getattr(config, "bias_activation_fusion", False):
        return "bias_activation_fusion routes the activation through Megatron's own fused kernel"
    if getattr(config, "use_te_activation_func", False):
        return "use_te_activation_func replaces the activation with a TE module"
    if not _is_tanh_gelu(mlp.activation_func):
        name = getattr(mlp.activation_func, "__name__", type(mlp.activation_func).__name__)
        return f"the prologue implements F.gelu(approximate='tanh') only, but the activation is {name!r}"
    for name in ("linear_fc1", "linear_fc2"):
        linear = getattr(mlp, name)
        if not isinstance(linear, (MXFP6ColumnParallelLinear, MXFP6RowParallelLinear)):
            return f"{name} is {type(linear).__name__}, not an MXFP6 linear"
        if not linear.skip_bias_add:
            return f"{name} adds its own bias"
    return ""


class MXFP6FusedMLP(MLP):
    """Megatron ``MLP`` whose bias + GELU(tanh) runs inside the MXFP6 packer, both directions.

    Same submodules, parameters, state dict and ``(output, output_bias)`` return as
    ``MLP``; only ``forward`` differs. Selected by ``mxfp6_fused_mlp``, which is an
    explicit request, so a configuration it cannot fuse raises at build time instead of
    quietly running the unfused MLP. Calls with ``per_token_scale`` (MoE experts) use
    ``MLP.forward``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        reason = fused_mlp_unusable_reason(self)
        if reason:
            raise ValueError(f"mxfp6_fused_mlp is set but this MLP cannot be fused: {reason}")

    def forward(self, hidden_states, per_token_scale=None, **kwargs):
        if per_token_scale is not None:
            return super().forward(hidden_states, per_token_scale=per_token_scale, **kwargs)
        fc1, fc2 = self.linear_fc1, self.linear_fc2
        w1_mode = _select_wgrad_mode(fc1._mxfp6_fuse_wgrad, fc1._mxfp6_overwrite_allowed, fc1.weight)
        w2_mode = _select_wgrad_mode(fc2._mxfp6_fuse_wgrad, fc2._mxfp6_overwrite_allowed, fc2.weight)
        output = MXFP6MLPFunction.apply(
            hidden_states,
            fc1.weight,
            fc1.bias,
            fc2.weight,
            w1_mode,
            w2_mode,
            torch.is_grad_enabled(),
            fc1._mxfp6_operand_layout,
            _mlp_precision(fc1, fc2),
            _small_grad_mode(fc1, fc1.bias),
        )[0]
        return output, fc2.bias


def _mlp_precision(fc1, fc2) -> int:
    """``MXFP6MLPFunction``'s ``precision``: fc1's ``_precision`` bits, fc2's above them."""
    return _precision(fc1) | (_precision(fc2) << 3)
