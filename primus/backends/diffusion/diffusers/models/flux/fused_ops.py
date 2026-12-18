###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux blocks that call Primus-Turbo's fused FLUX ops (``primus_diffusion_flux.fused_gelu`` / ``fused_adaln`` /
``fused_adaln_dual`` / ``fused_ln_modulate_bwd``).

The ops live in Primus-Turbo (``primus_turbo.pytorch.ops``); this module only wires them, with no kernel and no custom
autograd of its own. The block forwards (``fused_forwards.py``, the wiring of the AutoModel backend's FLUX patches, copied so that this
backend does not import that package) are bound to the
block *instances* of the model (``module.forward = MethodType(...)``) instead of patched onto the diffusers classes, so
a run that does not ask for them, and every other model in the process, keeps diffusers' code.

=========================  ===================================  ====================================================
key                        Turbo op                             replaces
=========================  ===================================  ====================================================
``fused_gelu``             ``linear_gelu``                      MLP up-projection + tanh GELU (both block types) and,
                                                                in a single-stream block, the concat for ``proj_out``
``fused_adaln``            ``adaln_modulate``                   single-stream cat + LayerNorm + modulation (gfx950)
``fused_adaln_dual``       ``gated_residual_adaln``             dual-stream gated residual + second adaLN (gfx950)
``fused_ln_modulate_bwd``  ``adaln_modulate_bsh_rows_alias``,   LayerNorm + modulation of every block norm (below), with
                           ``adaln_modulate_bsh_rows_split``    a row-chunked one-pass backward (the stock block's forward
                                                                arithmetic, y in BF16); the single block of
                                                                ``fused_single_mlp`` takes the split op
=========================  ===================================  ====================================================

``fused_adaln`` re-implements the single-stream forward of ``fused_gelu``, so it needs ``fused_gelu``.

``fused_qk_norm_rope`` (Turbo ``dit_qk_norm_rope``: the q/k RMSNorms, the bias add and RoPE of every attention) is wired
through the attention processor, not a block forward (``fused_qk_norm_rope.py``); it needs ``fused_qkv`` and is
independent of the three keys above.

``fused_ln_modulate_bwd`` (``ops/adaln_bsh.py``; any GPU the Triton kernels run on, BF16 ``[B, S, H]`` with ``H <= 8192``)
is a separate key on purpose: it is another op (``adaln_modulate`` of ``fused_adaln`` is a gfx950 FlyDSL kernel with
its own forward and a BF16 modulation), another arithmetic (``1 + scale`` formed in the dtype of ``scale`` as diffusers
forms it, the result rounded once to BF16) and another scope (it has no ``linear_gelu`` and no linear in it, so it
composes with a quantized linear). It replaces the LayerNorm + modulation and its backward only; every linear stays a
module call. What each key replaces:

=========================  ==========================  ===============================  ===========================
LayerNorm site             stock                       ``fused_ln_modulate_bwd``        with ``fused_adaln_dual``
=========================  ==========================  ===============================  ===========================
dual ``norm1``             Inductor                    ``adaln_modulate_bsh``           the same (not replaced by dual)
dual ``norm1_context``     Inductor                    ``adaln_modulate_bsh``           the same
dual ``norm2`` + gate      Inductor                    ``adaln_modulate_bsh``           ``gated_residual_adaln`` (the dual
                                                                                        op takes it, forward and backward)
dual ``norm2_context``     Inductor                    ``adaln_modulate_bsh``           ``gated_residual_adaln``
single ``norm``            Inductor (cat + LN)         ``adaln_modulate_bsh``           the same
=========================  ==========================  ===============================  ===========================

(``adaln_modulate_bsh`` = ``adaln_modulate_bsh_rows_alias`` in every site: it also returns its input, for the residual
path.) So the two keys never replace the same norm: ``fused_adaln_dual`` keeps the second norm of each dual block (and the
gated residual in front of it), ``fused_ln_modulate_bwd`` takes the first norm of each dual block and the single block's
norm, and takes the second ones too when ``fused_adaln_dual`` is off. ``fused_ln_modulate_bwd`` and ``fused_adaln`` /
``fused_gelu`` are refused together: ``fused_gelu`` and ``fused_adaln`` bind the single block's whole forward
(``linear_gelu``), this key binds its own.

Where the options differ from the AutoModel patches: a request that cannot be honoured **raises** at model build
(missing Turbo op, not gfx950 for the adaLN ops, diffusers forward not the pinned one, a block that is quantized, LoRA'd
or tensor-parallel) instead of declining with a warning. What is decided per call stays a fallback to diffusers' forward,
as in AutoModel, for what the op cannot serve: a non-CUDA activation, a block with a hook or another norm (the
``fused_ln_modulate_bwd`` forwards log the reason of such a call once, in an eager run). A shape limit of the adaLN ops (tile
multiples of the sequence lengths and the hidden size) raises on the first CUDA call with such a shape, naming the key
(``fused_forwards.TILES``); the token counts are not known before that call.

The ops are not autocast-aware, they take BF16 operands only, so every forward hands its operands over through
``fused_forwards.op_operands``, per call. Under BF16 autocast, the trainer's default over FP32 master weights, a floating operand that is not BF16 (an FP32 parameter, the FP32
output of autocast's LayerNorm) is cast with a differentiable ``.to(torch.bfloat16)``, as autocast does for a linear: the
gradient reaches the FP32 master. BF16 parameters (``bf16_all_gather``, ``zero1_flat``, or ``param_dtype: bfloat16``) are
used as they are. Without autocast every operand must be BF16, and under autocast in another dtype the call stops: both
raise, naming the key and the operand, and never fall back to diffusers' forward silently. The first forward of an eager
run logs how many fused calls ran (``call_counts``), and a compiled run shows them in a profiler trace.

The build hook runs at order 160: after projection fusion (150), before quantization (200), the LoRA slot (250), context
parallelism, activation checkpointing, compile preparation and FSDP.
"""

from __future__ import annotations

import functools
import inspect
import logging
import types
from typing import Any, Callable, Dict

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_forwards as fwd
from primus.backends.diffusion.diffusers.models.flux import fused_qk_norm_rope as qk

_LOG = logging.getLogger(__name__)

SECTION, GELU_KEY, ADALN_KEY, ADALN_DUAL_KEY = fwd.SECTION, fwd.GELU_KEY, fwd.ADALN_KEY, fwd.ADALN_DUAL_KEY
LN_MODULATE_BWD_KEY = f"{SECTION}.fused_ln_modulate_bwd"
options.declare(
    SECTION, "fused_gelu", "fused_adaln", "fused_adaln_dual", "fused_ln_modulate_bwd"
)  # all false

_KEY_NAMES = (
    (GELU_KEY, "gelu"),
    (ADALN_KEY, "adaln"),
    (ADALN_DUAL_KEY, "adaln_dual"),
)
FUSED_OPS_HOOK_ORDER = 160
#: ``fused_single_mlp`` (``fused_single_mlp.py``) binds its own single-block forward; read by name (it imports this module)
SINGLE_MLP_KEY = f"{SECTION}.fused_single_mlp"
_FLAG = "_primus_flux_fused_ops"  # on every block / FeedForward that was bound
CLONE_FLAG = "_primus_clone_outputs"  # set by ``PrimusFluxTransformer.prepare_for_compile`` on single blocks
FUSED_MLP_KEY = f"{SECTION}.fused_mlp"
GATED_RESIDUAL_KEY, BIAS_COLSUM_KEY = (
    f"{SECTION}.{k}" for k in ("fused_gated_residual", "fused_bias_colsum")
)
options.declare(SECTION, "fused_gated_residual", "fused_bias_colsum")  # both false
#: the double blocks' attention out-projection biases move into ``gated_residual_adaln`` (``fused_forwards.dual_block_forward``)
ATTN_OUT_BIAS_KEY = qk.OUT_PROJ[1]
options.declare(SECTION, "fused_attn_out_bias")  # false


def requested() -> Dict[str, bool]:
    return {
        "gelu": options.flag(GELU_KEY, False),
        "adaln": options.flag(ADALN_KEY, False),
        "adaln_dual": options.flag(ADALN_DUAL_KEY, False),
    }


def ln_modulate_bwd_option() -> bool:
    """``fused_ln_modulate_bwd``; read apart from :func:`requested` (the three block keys), as ``fused_qk_norm_rope`` is."""
    return options.flag(LN_MODULATE_BWD_KEY, False)


def any_requested() -> bool:
    """Whether any key of this hook is on: the block keys, ``fused_ln_modulate_bwd``, ``fused_qk_norm_rope`` or
    ``fused_attn_out_bias`` (which the hook refuses without the two keys it needs, rather than ignoring it).
    """
    return (
        any(requested().values())
        or ln_modulate_bwd_option()
        or qk.option()
        or options.flag(ATTN_OUT_BIAS_KEY, False)
    )


def _adaln_needs_gelu() -> ValueError:
    return ValueError(
        f"{ADALN_KEY} re-implements the single-stream forward of {GELU_KEY}: turn {GELU_KEY} on too"
    )


def check_keys_at_setup() -> None:
    """The dependencies between these keys, checked from the options alone (no model, no Turbo), so a mistake fails at
    setup and not after the transformer is built. :func:`enable` keeps the same checks for direct callers."""
    req = requested()
    if req["adaln"] and not req["gelu"]:
        raise _adaln_needs_gelu()


def log(message: str) -> None:
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


# --- Turbo lookup ----------------------------------------------------------------------------


def turbo_ops(key: str, *names: str, gfx950_only: bool = False):
    """``primus_turbo.pytorch.ops`` with every one of ``names``; ``ValueError`` (naming ``key``) when Primus-Turbo is
    not importable, lacks an op, or (``gfx950_only``) the GPU is not gfx950, where the adaLN ops are not faster than the
    unfused path."""
    try:
        import primus_turbo.pytorch.ops as ops
    except ImportError as exc:
        raise ValueError(f"{key}: Primus-Turbo is not importable ({exc})") from exc
    missing = [n for n in names if not hasattr(ops, n)]
    if missing:
        raise ValueError(
            f"{key}: this Primus-Turbo has no {', '.join(missing)}; it needs a version with the FLUX ops"
        )
    if gfx950_only:
        try:
            from primus_turbo.pytorch.core.utils import is_gfx950
        except ImportError as exc:
            raise ValueError(f"{key}: Primus-Turbo's is_gfx950 is not importable ({exc})") from exc
        if not is_gfx950():
            raise ValueError(
                f"{key}: the op gains over the unfused path only on gfx950; turn the key off on this GPU"
            )
    return ops


def check_glue_keys() -> None:
    """Raise ``ValueError`` for a combination of ``fused_gated_residual`` / ``fused_bias_colsum`` that cannot be honoured,
    so neither key is ever silently ignored: ``fused_gated_residual`` folds the gated residual of the double-block
    feed-forwards (bound by ``fused_mlp``, called by ``fused_adaln_dual``'s forward) and of the single blocks (bound by
    ``fused_single_mlp``), so all three keys must be on; ``fused_bias_colsum`` changes the backward of the MLP ops of
    ``fused_mlp`` / ``fused_single_mlp``, one of which must be on."""
    if options.flag(GATED_RESIDUAL_KEY, False):
        off = [k for k in (ADALN_DUAL_KEY, FUSED_MLP_KEY, SINGLE_MLP_KEY) if not options.flag(k, False)]
        if off:
            raise ValueError(
                f"{GATED_RESIDUAL_KEY} folds the gated residual of the blocks that {ADALN_DUAL_KEY}, {FUSED_MLP_KEY} and "
                f"{SINGLE_MLP_KEY} bind: also turn on {', '.join(off)}, or turn {GATED_RESIDUAL_KEY} off"
            )
    if options.flag(BIAS_COLSUM_KEY, False) and not any(
        options.flag(k, False) for k in (FUSED_MLP_KEY, SINGLE_MLP_KEY)
    ):
        raise ValueError(
            f"{BIAS_COLSUM_KEY} changes the backward of the MLP ops of {FUSED_MLP_KEY} / {SINGLE_MLP_KEY}: turn one on, "
            f"or turn {BIAS_COLSUM_KEY} off"
        )


def check_attn_out_bias(model: nn.Module, dual: bool, qk_norm_rope: bool) -> bool:
    """Whether ``fused_attn_out_bias`` is on; ``ValueError`` for a model or combination that cannot honour it. The key moves the
    out-projection biases of the double blocks' attention into ``gated_residual_adaln``, so it needs ``fused_adaln_dual`` (the
    op) and ``fused_qk_norm_rope`` (the Primus processor that returns the outputs without the bias), a Turbo whose op takes the
    biases, and in every double block plain ``nn.Linear`` out-projections with a bias, no dropout and no hooks (the quantization
    hook converts them later: ``forward_without_bias`` of ``Float6Linear`` is taken at run time)."""
    if not options.flag(ATTN_OUT_BIAS_KEY, False):
        return False
    off = [k for k, on in ((ADALN_DUAL_KEY, dual), (qk.KEY, qk_norm_rope)) if not on]
    if off:
        raise ValueError(
            f"{ATTN_OUT_BIAS_KEY} moves the attention out-projection biases into the gated_residual_adaln of "
            f"{ADALN_DUAL_KEY}, with the attention processor of {qk.KEY}: also turn on {', '.join(off)}, or turn "
            f"{ATTN_OUT_BIAS_KEY} off"
        )
    ops = turbo_ops(ATTN_OUT_BIAS_KEY, "gated_residual_adaln", gfx950_only=True)
    if "bias_img" not in inspect.signature(ops.gated_residual_adaln).parameters:
        raise ValueError(
            f"{ATTN_OUT_BIAS_KEY}: this Primus-Turbo's gated_residual_adaln has no bias_img argument; it needs a version with it"
        )
    for i, block in enumerate(model.transformer_blocks):
        attn = block.attn
        for where, linear in (
            (f"transformer_blocks[{i}].attn.to_out.0", attn.to_out[0]),
            (f"transformer_blocks[{i}].attn.to_add_out", attn.to_add_out),
        ):
            _check_linear(where, linear)
            if not fwd.has_no_hooks(linear):
                raise ValueError(
                    f"{ATTN_OUT_BIAS_KEY}: {where} has a forward hook, which the fused op would skip"
                )
        if not (type(attn.to_out[1]) is nn.Dropout and attn.to_out[1].p == 0.0):
            raise ValueError(
                f"{ATTN_OUT_BIAS_KEY}: transformer_blocks[{i}].attn.to_out.1 is not a Dropout with p=0 (the dropout would "
                "act on the output without its bias)"
            )
    return True


def require_colsum(op: Callable, name: str) -> None:
    """``ValueError`` (naming ``BIAS_COLSUM_KEY``) unless the Turbo MLP op ``op`` takes ``triton_colsum``."""
    if "triton_colsum" not in inspect.signature(op).parameters:
        raise ValueError(
            f"{BIAS_COLSUM_KEY}: this Primus-Turbo's {name} has no triton_colsum argument; it needs a version with it"
        )


# --- pinned diffusers forwards ---------------------------------------------------------------


def _check_pinned(gelu: bool, adaln: bool, dual: bool, ln_modulate: bool = False) -> None:
    """The forwards below re-implement diffusers' (0.38.0 to 0.43.0); refuse any other source. Only the functions a
    requested key re-implements are checked: ``fused_gelu`` the single block, ``FeedForward`` and ``GELU`` forwards,
    ``fused_adaln`` also the single block's adaLN, ``fused_adaln_dual`` the double block, and ``fused_ln_modulate_bwd``
    both block forwards and both adaLN forwards (``AdaLayerNormZero.forward`` only it re-implements)."""
    from diffusers.models.activations import GELU
    from diffusers.models.attention import FeedForward
    from diffusers.models.normalization import AdaLayerNormZeroSingle
    from diffusers.models.transformers.transformer_flux import (
        FluxSingleTransformerBlock,
        FluxTransformerBlock,
    )

    wanted = {}
    if gelu or ln_modulate:
        wanted["FluxSingleTransformerBlock.forward"] = (
            FluxSingleTransformerBlock.forward,
            fwd.SINGLE_FORWARD_DIGEST,
        )
    if gelu:
        wanted["FeedForward.forward"] = (FeedForward.forward, fwd.FEED_FORWARD_DIGEST)
        wanted["GELU.forward"] = (GELU.forward, fwd.GELU_FORWARD_DIGEST)
    if adaln or ln_modulate:
        wanted["AdaLayerNormZeroSingle.forward"] = (
            AdaLayerNormZeroSingle.forward,
            fwd.ADA_NORM_FORWARD_DIGEST,
        )
    if dual or ln_modulate:
        wanted["FluxTransformerBlock.forward"] = (FluxTransformerBlock.forward, fwd.DUAL_FORWARD_DIGEST)
    if ln_modulate:
        from diffusers.models.normalization import AdaLayerNormZero

        wanted["AdaLayerNormZero.forward"] = (AdaLayerNormZero.forward, fwd.ADA_NORM_ZERO_FORWARD_DIGEST)
    bad = [name for name, (fn, digest) in wanted.items() if fwd.digest(fn) != digest]
    if bad:
        pinned = "0.38.0's to 0.43.0's"
        if ln_modulate:
            pinned += f" (AdaLayerNormZero.forward, which {LN_MODULATE_BWD_KEY} re-implements: 0.43.0's only)"
        raise ValueError(
            f"{SECTION} fused ops re-implement diffusers {pinned} forwards; {', '.join(bad)} differ "
            "(another diffusers version, or another patch wrapped them)"
        )


# --- build-time checks -----------------------------------------------------------------------


def _is_dtensor(t: Any) -> bool:
    return hasattr(t, "full_tensor") or type(t).__name__ == "DTensor"


def _check_linear(where: str, mod: nn.Module) -> None:
    if type(mod) is not nn.Linear or mod.bias is None:
        raise ValueError(
            f"{SECTION}: {where} is {type(mod).__name__}"
            f"{' without a bias' if type(mod) is nn.Linear else ''}, not a plain nn.Linear with a bias (a quantized / "
            "LoRA-wrapped linear is not fused; the fused ops need the stock module)"
        )
    if _is_dtensor(mod.weight):
        raise ValueError(
            f"{SECTION}: {where} is a DTensor (tensor parallelism); the fused ops are not supported with it"
        )
    if not mod.weight.requires_grad:
        raise ValueError(
            f"{SECTION}: {where} is frozen (LoRA / partial fine-tune): the fused ops compute the weight gradient "
            "regardless; turn the fused ops off for this run"
        )


def check_model(
    model: nn.Module,
    gelu: bool,
    adaln: bool,
    dual: bool,
    ln_modulate: bool = False,
) -> None:
    for i, block in enumerate(model.transformer_blocks):
        if "forward" in vars(block) and not getattr(block, _FLAG, False):
            raise ValueError(
                f"{SECTION}: transformer_blocks[{i}] already has an instance forward (a diffusers hook, for example "
                "context parallelism); replacing it would drop that hook"
            )
        if gelu:
            for stream in ("ff", "ff_context"):
                ff = getattr(block, stream)
                if "forward" in vars(ff) and not getattr(ff, _FLAG, False):
                    raise ValueError(
                        f"{SECTION}: transformer_blocks[{i}].{stream} already has an instance forward"
                    )
                net = ff.net
                if len(net) != 3 or type(net[0]).__name__ != "GELU" or net[0].approximate != "tanh":
                    raise ValueError(
                        f"{SECTION}: transformer_blocks[{i}].{stream} is not Linear -> tanh GELU -> Dropout -> Linear"
                    )
                _check_linear(f"transformer_blocks[{i}].{stream}.net.0.proj", net[0].proj)
        if dual or ln_modulate:
            for name in ("norm2", "norm2_context"):
                n = getattr(block, name)
                if type(n) is not nn.LayerNorm or n.weight is not None:
                    raise ValueError(
                        f"{SECTION}: transformer_blocks[{i}].{name} is not an affine-free nn.LayerNorm"
                    )
        if ln_modulate:
            for name in ("norm1", "norm1_context"):
                if not fwd.is_adaln_zero(getattr(block, name)):
                    raise ValueError(
                        f"{LN_MODULATE_BWD_KEY}: transformer_blocks[{i}].{name} is not a stock AdaLayerNormZero over an "
                        "affine-free nn.LayerNorm (no timestep embedder, no hooks)"
                    )
    for i, block in enumerate(model.single_transformer_blocks):
        inner = getattr(block, "_checkpoint_wrapped_module", block)
        if "forward" in vars(inner) and not getattr(inner, _FLAG, False):
            raise ValueError(f"{SECTION}: single_transformer_blocks[{i}] already has an instance forward")
        if gelu:
            act = inner.act_mlp
            if not (isinstance(act, nn.GELU) and act.approximate == "tanh"):
                raise ValueError(f"{SECTION}: single_transformer_blocks[{i}].act_mlp is not a tanh GELU")
            _check_linear(f"single_transformer_blocks[{i}].proj_mlp", inner.proj_mlp)
        if adaln and type(inner.norm.norm) is not nn.LayerNorm:
            raise ValueError(f"{SECTION}: single_transformer_blocks[{i}].norm.norm is not an nn.LayerNorm")
        if ln_modulate and not fwd.is_adaln_zero_single(inner.norm):
            raise ValueError(
                f"{LN_MODULATE_BWD_KEY}: single_transformer_blocks[{i}].norm is not a stock AdaLayerNormZeroSingle over an "
                "affine-free nn.LayerNorm (no hooks)"
            )


# --- forwards --------------------------------------------------------------------------------


def fresh_pair(block: nn.Module, encoder_hidden_states: torch.Tensor, hidden_states: torch.Tensor):
    """The two outputs of a single block, cloned when ``prepare_for_compile`` asked for it (the compiled graph then returns
    fresh tensors, as ``_ContiguousOutputSingleBlock`` does for a stock block)."""
    if getattr(block, CLONE_FLAG, False):
        return (
            encoder_hidden_states.clone(memory_format=torch.contiguous_format),
            hidden_states.clone(memory_format=torch.contiguous_format),
        )
    return encoder_hidden_states, hidden_states


def _with_fresh_outputs(inner: Callable) -> Callable:
    """``inner`` for a single block, cloning its two outputs when ``prepare_for_compile`` asked for it (:func:`fresh_pair`)."""

    @functools.wraps(inner)
    def forward(self, *args, **kwargs):
        out = inner(self, *args, **kwargs)
        if isinstance(
            out, torch.Tensor
        ):  # the joint stream (``joint_single_stream``): one fresh tensor, no pair
            return out
        encoder_hidden_states, hidden_states = out
        return fresh_pair(self, encoder_hidden_states, hidden_states)

    return forward


def _bind(module: nn.Module, fn: Callable) -> None:
    # bound: a deepcopy rebinds to the copy's own parameters (the function is stateless)
    module.forward = types.MethodType(fn, module)
    setattr(module, _FLAG, True)


def enable(
    model: nn.Module,
    gelu: bool,
    adaln: bool,
    dual: bool,
    qk_norm_rope: bool = False,
    ln_modulate_bwd: bool = False,
) -> Dict[str, int]:
    """Bind the requested fused forwards to the blocks of ``model`` (and, for ``qk_norm_rope``, the fused attention
    processors); returns ``{what: count}``. Raises ``ValueError`` for what cannot be honoured (see the module
    docstring); never half-applies (everything is checked first).
    """
    if adaln and not gelu:
        raise _adaln_needs_gelu()
    modulate = ln_modulate_bwd
    if modulate and (gelu or adaln):
        raise ValueError(
            f"{LN_MODULATE_BWD_KEY} is not supported together with {GELU_KEY} or {ADALN_KEY}: those keys bind the "
            f"single block's whole forward (linear_gelu), {LN_MODULATE_BWD_KEY} binds its own, and no test covers the "
            "two together"
        )
    pre_bias = check_attn_out_bias(model, dual, qk_norm_rope)  # before anything is bound
    if not (gelu or adaln or dual or modulate or qk_norm_rope):
        return {}
    # the block forwards; qk_norm_rope replaces attention processors only
    blocks = gelu or adaln or dual or modulate
    fwd.reset_counts()
    qk_ops = None
    if qk_norm_rope:
        qk_ops = turbo_ops(qk.KEY, "dit_qk_norm_rope")
        qk.check_pinned()
        qk.check_model(model)
        qk.table_dtype_name()  # a malformed table dtype fails here, before anything is bound
    if blocks:
        _check_pinned(gelu, adaln, dual, modulate)
        check_model(model, gelu, adaln, dual, modulate)
    gelu_ops = turbo_ops(GELU_KEY, "linear_gelu") if gelu else None
    adaln_ops = turbo_ops(ADALN_KEY, "adaln_modulate", "linear_gelu", gfx950_only=True) if adaln else None
    dual_ops = turbo_ops(ADALN_DUAL_KEY, "gated_residual_adaln", gfx950_only=True) if dual else None
    modulate_ops = (
        fwd.LnModulateBwdOps(
            turbo_ops(LN_MODULATE_BWD_KEY, "adaln_modulate_bsh_rows_alias", "adaln_modulate_bsh_rows_split")
        )
        if ln_modulate_bwd
        else None
    )

    from diffusers.models.attention import FeedForward
    from diffusers.models.transformers.transformer_flux import (
        FluxSingleTransformerBlock,
        FluxTransformerBlock,
    )

    counts = {"feed_forward": 0, "single_block": 0, "dual_block": 0}
    if gelu:
        # ``fusable`` is looked up through the module at call time (as single_block_fusable does)
        ff_forward = fwd.feed_forward_forward(gelu_ops, FeedForward.forward)
        for block in model.transformer_blocks:
            for stream in (block.ff, block.ff_context):
                _bind(stream, ff_forward)
                counts["feed_forward"] += 1
        single = fwd.single_block_forward(gelu_ops, FluxSingleTransformerBlock.forward)
        if adaln:
            single = fwd.adaln_single_forward(adaln_ops, single)
        single = _with_fresh_outputs(single)
        for block in model.single_transformer_blocks:
            inner = getattr(block, "_checkpoint_wrapped_module", block)
            _bind(inner, single)
            counts["single_block"] += 1
    if modulate and not options.flag(SINGLE_MLP_KEY, False):
        # the single block keeps diffusers' forward with only its norm replaced (no linear_gelu: a quantized linear composes).
        # With ``fused_single_mlp`` on, that key's forward (order 215) is the single block's only one and takes the modulate
        # norm itself (``fused_single_mlp.single_block_forward(mod_ops=...)``): two bound forwards cannot both stay.
        single = _with_fresh_outputs(
            fwd.modulate_single_block_forward(modulate_ops, FluxSingleTransformerBlock.forward)
        )
        for block in model.single_transformer_blocks:
            _bind(getattr(block, "_checkpoint_wrapped_module", block), single)
            counts["single_block"] += 1
    if dual or modulate:
        # with both keys, gated_residual_adaln keeps norm2 / norm2_context and the modulate op takes norm1 / norm1_context
        if dual:
            dual_forward = fwd.dual_block_forward(
                dual_ops, FluxTransformerBlock.forward, mod_ops=modulate_ops, pre_bias=pre_bias
            )
        else:
            dual_forward = fwd.modulate_dual_block_forward(modulate_ops, FluxTransformerBlock.forward)
        for block in model.transformer_blocks:
            _bind(block, dual_forward)
            counts["dual_block"] += 1
    # the line of the block forwards is absent when only qk_norm_rope is asked for
    if blocks:
        log(
            "fused Flux ops: "
            + ", ".join(f"{n} {k}" for k, n in counts.items() if n)
            + f" (gelu={gelu}, adaln={adaln}, adaln_dual={dual}"
            f"{', ln_modulate_bwd=True' if ln_modulate_bwd else ''}"
            f"{', attn_out_bias=True' if pre_bias else ''})"
        )
    result = {k: v for k, v in counts.items() if v}
    if qk_norm_rope:
        table_dtype = qk.table_dtype_name()
        replaced = qk.enable(model, qk_ops.dit_qk_norm_rope, table_dtype)
        qk.log_enabled(replaced, table_dtype)
        result["attention"] = sum(replaced.values())
    return result


def report_calls() -> None:
    """Rank-0 line after the first forward: how many fused op calls an eager forward made. A compiled block is traced,
    not run eagerly, so it shows 0 here; count the Turbo kernels in a profiler trace instead."""
    counts = fwd.call_counts()
    log(
        f"fused Flux ops, calls in the first forward (eager only; compiled blocks are not counted): {counts or 'none'}"
    )


def report_after_first_forward(model: nn.Module, report: Callable[[], None]) -> None:
    """Call ``report`` once, after the first forward of ``model`` (a forward hook on the root, so the logger runs in an
    eager frame and never inside a compiled block, where a logger call is an error under ``fullgraph``). The hook stays but
    does nothing after the first call; a deep copy of the model shares that state, so it never reports again.
    """
    done = []

    def hook(module, args, output):
        if not done:
            done.append(True)
            report()

    model.register_forward_hook(hook)


def lora_active(config: Any) -> bool:
    return (options.integer("primus_diffusion_lora.rank", 0) or 0) > 0 or int(
        getattr(getattr(config, "lora", None), "rank", 0) or 0
    ) > 0


class FusedOpsBuildHook:
    name = "flux_fused_ops"
    order = FUSED_OPS_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return any_requested()

    def apply(self, model: Any, config: Any) -> Any:
        req = requested()
        keys = [key for key, name in _KEY_NAMES if req[name]]
        if ln_modulate_bwd_option():
            keys.append(LN_MODULATE_BWD_KEY)
        if qk.option():
            keys.append(qk.KEY)
        if lora_active(config):
            raise ValueError(f"{', '.join(keys)} is not supported with LoRA (primus_diffusion_lora.rank > 0)")
        from primus.backends.diffusion.diffusers.quantization import precision as prec

        # ``linear: mxfp6`` composes with the keys whose ops have no linear inside (``fused_adaln_dual``,
        # ``fused_ln_modulate_bwd``, ``fused_qk_norm_rope``): they take the BF16 outputs of the MXFP6
        # projections and hand a BF16 tensor to the next one, and the q/k op adds the bias itself after
        # ``Float6Linear.forward_without_bias``. ``fused_gelu`` and ``fused_adaln`` need Turbo's ``linear_gelu`` on a stock
        # BF16 ``nn.Linear``; a quantized linear is a subclass, so they would silently fall back per call: refused with any
        # quantized precision. So is every quantized mode other than ``mxfp6``, a ``groups`` entry in another mode included
        # (``modes_in_use``). ``groups`` that use only ``mxfp6`` / ``bf16`` pass this hook: the ops allowed here have no
        # linear inside. ``fused_qkv`` refuses ``groups`` itself (``PrimusFluxTransformer.fuse_qkv_for_training``).
        wants_linear_op = req["gelu"] or req["adaln"]
        if prec.Precision.from_options().enabled:
            mode = prec.Precision.from_options().modes_in_use()
            if wants_linear_op or mode != ("mxfp6",):
                raise ValueError(
                    f"{', '.join(keys)} is not supported with a quantized precision (primus_diffusion_precision) other "
                    "than linear: mxfp6, and with linear: mxfp6 only the keys without a linear inside "
                    "(fused_adaln_dual, fused_ln_modulate_bwd, fused_qk_norm_rope) are allowed: "
                    "fused_gelu and fused_adaln take stock BF16 nn.Linear modules"
                )
        use = getattr(model, "use_fused_ops", None)
        if use is None:
            raise ValueError(f"{', '.join(keys)}: {type(model).__name__} has no use_fused_ops()")
        use(**requested(), qk_norm_rope=qk.option(), ln_modulate_bwd=ln_modulate_bwd_option())
        return model


def is_bound(block: nn.Module) -> bool:
    return bool(getattr(getattr(block, "_checkpoint_wrapped_module", block), _FLAG, False))
