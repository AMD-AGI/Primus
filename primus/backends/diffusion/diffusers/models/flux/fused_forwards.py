###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux block forwards that call Primus-Turbo's fused FLUX ops, for ``fused_ops.py``.

Each function re-implements a diffusers 0.38.0 to 0.43.0 forward with the op in the middle, so ``fused_ops`` checks
first that the installed diffusers code is the pinned one (:func:`digest`, a hash of the syntax tree without docstrings
and annotations). The wiring is the one of the AutoModel backend's FLUX patches
(``primus/backends/automodel/models/flux/``), copied here so that this backend does not import that package (importing
it registers the AutoModel adapter). The ops come from ``primus_turbo.pytorch.ops`` only. Turbo's shape predicates
(``adaln_modulate_shape_error``, ``gated_residual_adaln_shape_error``) live in Turbo's private ``kernels`` package and are
not imported; they are used when Turbo exports them from ``primus_turbo.pytorch.ops`` (a follow-up). Without them the
tile limits of the two adaLN ops are checked here (:data:`TILES`): a CUDA call whose sequence lengths or hidden size
the op cannot tile raises, naming the key and the numbers, instead of failing inside the op.

The ops are not autocast-aware: every Turbo op takes BF16 operands only. :func:`op_operands` is the one place where a
forward hands its operands over. Under BF16 autocast (the trainer's default over FP32 master weights) it casts the
floating operands that are not BF16 (an FP32 parameter, the FP32 output of autocast's LayerNorm) with a differentiable
``.to(torch.bfloat16)``, the cast autocast makes for a linear, so a gradient reaches the FP32 master. BF16 parameters
(``bf16_all_gather`` and ``zero1_flat`` gather them in BF16 under autocast; ``param_dtype: bfloat16`` runs without
autocast) go through as they are. Without autocast every operand must already be BF16, and a call with any other
operand raises instead of silently running diffusers' forward. Any autocast dtype but BF16 raises.

The second family (``primus_diffusion_flux.fused_ln_modulate_bwd``) calls Turbo's ``adaln_modulate_bsh_rows_alias`` and
``adaln_modulate_bsh_rows_split`` (``ops/adaln_bsh.py``): LayerNorm + adaLN modulation of one ``[B, S, H]`` tensor whose
backward is a row-chunked Triton pass over the gradient and ``x`` (``dx``, ``dscale`` and ``dshift`` together, the residual
gradient added in registers). Unlike ``adaln_modulate`` / ``gated_residual_adaln`` it has no ``linear_gelu`` and no linear
inside: the block forwards below are diffusers' forwards with only the norms replaced, and every linear is still called as a
module, so a quantized linear (``Float6Linear``) composes. The forwards below take the op as ``mod_ops``, a
:class:`LnModulateBwdOps`.
"""

from __future__ import annotations

import ast
import collections
import functools
import hashlib
import inspect
import textwrap
from typing import Callable, Optional

import torch
from torch import nn

SECTION = "primus_diffusion_flux"
GELU_KEY, ADALN_KEY, ADALN_DUAL_KEY = (
    f"{SECTION}.{k}" for k in ("fused_gelu", "fused_adaln", "fused_adaln_dual")
)

#: digests of diffusers' (0.38.0 to 0.43.0) functions the forwards below re-implement
SINGLE_FORWARD_DIGEST = "4147609a93fdc84e8f399b8e33808981d0240d61a9fd2daff0a42d88fa5cb3a9"
FEED_FORWARD_DIGEST = "b8fcf08644813857eaa56f64664442582d7b8cd8296275efdb102301e5eb9f93"
GELU_FORWARD_DIGEST = "07f1ace97bbeb237f9347ced72bf8913564e21854df1464e77693b16898a1b38"
ADA_NORM_FORWARD_DIGEST = "673055fd6685db65053d1dee96b78f098fc3d3d4b8e37a089f0c83100f4a7b5e"
DUAL_FORWARD_DIGEST = "80d2db652a7562eb359529e84c6e8d58b561b0df5328dcabf95225f92954e4b3"
#: ``AdaLayerNormZero.forward``, re-implemented by the ``fused_ln_modulate_bwd`` dual block (diffusers 0.43.0; the 0.38.0 digest
#: was not checked: a version that differs raises at model build)
ADA_NORM_ZERO_FORWARD_DIGEST = "b837ff45a4bffb34ede4d362efb51aa9d250de4a7e06eca64c3287790d772857"
#: ``FluxTransformer2DModel.forward`` without the ``apply_lora_scale`` wrapper but with its decorator line (the source the
#: ``joint_single_stream`` loop swap relies on: a ``for`` over ``single_transformer_blocks`` that calls each block with
#: keywords and unpacks ``(encoder_hidden_states, hidden_states)``); the same in diffusers 0.39.0 and 0.43.0, the versions
#: that were read; any other raises at model build
MODEL_FORWARD_DIGEST = "ab3d85333e54eb3f72930185b99467ab2239ebf8a056bb8eb7a6300fdeb3b50f"


# --- pinned source -----------------------------------------------------------------------------


def _canonical(node) -> str:
    """The syntax tree as text, leaving out empty fields: ``ast.dump`` and ``ast.unparse`` differ between
    Python versions (newer ones add fields such as ``type_params``, or parenthesize tuples otherwise)."""
    if isinstance(node, ast.AST):
        fields = (
            f"{name}={_canonical(value)}" for name, value in ast.iter_fields(node) if value not in (None, [])
        )
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return f"[{', '.join(_canonical(value) for value in node)}]"
    return repr(node)


def digest(fn) -> Optional[str]:
    """sha256 of ``fn``'s code without its docstring and annotations; None for a wrapped function or
    one whose source cannot be read."""
    if getattr(fn, "__wrapped__", None) is not None:
        return None
    try:
        function = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    except (OSError, TypeError, SyntaxError):
        return None
    function.returns = None
    arguments = function.args
    for argument in (
        *arguments.posonlyargs,
        *arguments.args,
        *arguments.kwonlyargs,
        arguments.vararg,
        arguments.kwarg,
    ):
        if argument is not None:
            argument.annotation = None
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        function.body = body[1:]
    return hashlib.sha256(_canonical(function).encode()).hexdigest()


# --- eager call counts -------------------------------------------------------------------------

#: how many times each fused op was called by an eager (not compiled) forward since :func:`reset_counts`; a compiled block
#: is traced once and not counted, so a per-call fallback there shows only in a profiler trace
_COUNTS: "collections.Counter[str]" = collections.Counter()


def _count(name: str) -> None:
    if not torch.compiler.is_compiling():
        _COUNTS[name] += 1


def call_counts() -> dict:
    return dict(_COUNTS)


#: ``(site, reason)`` pairs of the ``fused_ln_modulate_bwd`` forwards that :func:`_declined` already reported; cleared with the counts
_DECLINED: set = set()


def reset_counts() -> None:
    _COUNTS.clear()
    _DECLINED.clear()


def _declined(site: str, reason: str) -> None:
    """Say once per ``(site, reason)``, on rank 0, that a ``fused_ln_modulate_bwd`` forward did not take a call, and why (the call is
    served by the forward without the op; the values are the same up to the op's arithmetic). Eager calls only: a compiled block
    decides while it is traced and a logger call is not traceable under ``fullgraph=True``, so a compiled run shows what ran in a
    profiler trace, not here."""
    if torch.compiler.is_compiling() or (site, reason) in _DECLINED:
        return
    _DECLINED.add((site, reason))
    try:
        from primus.core.utils.module_utils import warning_rank_0

        warning_rank_0(
            f"[Primus:Diffusion] fused_ln_modulate_bwd, {site}: a call does not use the op ({reason}); "
            "reported once, later calls are silent"
        )
    except Exception:  # logging must never fail a step
        pass


# --- plain-module checks -----------------------------------------------------------------------


def has_no_hooks(m) -> bool:
    return not m._forward_hooks and not m._forward_pre_hooks


def is_plain_linear(m) -> bool:
    """A stock ``torch.nn.Linear`` with a bias, no hooks and no instance ``forward``, which ``F.linear`` computes
    exactly."""
    return type(m) is nn.Linear and m.bias is not None and has_no_hooks(m) and "forward" not in vars(m)


def is_plain_layer_norm(m) -> bool:
    """A stock ``torch.nn.LayerNorm`` over the last dimension, without affine parameters or hooks."""
    return (
        type(m) is nn.LayerNorm
        and m.weight is None
        and m.bias is None
        and len(m.normalized_shape) == 1
        and has_no_hooks(m)
    )


def _is_cuda(x: torch.Tensor) -> bool:
    return x.is_cuda


def _bf16_cuda(x: torch.Tensor) -> bool:
    return _is_cuda(x) and x.dtype == torch.bfloat16


def _on_cuda(x: torch.Tensor) -> bool:
    """Whether ``x`` is on the device the Turbo ops run on; a call on another device keeps diffusers' forward. The dtype
    is not part of the answer (:func:`op_operands` casts or raises): a BF16 CUDA tensor is on CUDA by definition, so the
    second term never changes the result.
    """
    return _is_cuda(x) or _bf16_cuda(x)


def _autocast_is_bf16(x: torch.Tensor, key: str) -> bool:
    """Whether BF16 autocast is active on ``x``'s device; raises for autocast in another dtype. The ops compute in BF16,
    so under FP16 autocast the fused path would not be the numerics of the unfused model, and the call stops instead.
    """
    device_type = x.device.type
    if not torch.is_autocast_enabled(device_type):
        return False
    dtype = torch.get_autocast_dtype(device_type)
    if dtype != torch.bfloat16:
        raise ValueError(
            f"{key} is on, but autocast runs in {dtype}: the fused Turbo ops take BF16 operands. Run under BF16 autocast "
            "(the trainer's default over FP32 master weights), or turn the key off"
        )
    return True


def _bf16_operands(key: str, ref: torch.Tensor, operands: dict, cast: bool) -> tuple:
    autocast_bf16 = _autocast_is_bf16(ref, key)
    out = []
    for name, t in operands.items():
        if _bf16_cuda(t):
            out.append(t)
        elif cast and autocast_bf16 and t.is_floating_point():
            out.append(t.to(torch.bfloat16))
        else:
            reason = (
                "a residual stream, which autocast does not cast"
                if autocast_bf16 and not cast
                else "BF16 autocast is not active on this call"
            )
            raise ValueError(
                f"{key} is on, but its operand {name} is {t.dtype} ({reason}): the fused Turbo ops take BF16 operands "
                "and are not autocast-aware. Use BF16 parameters (primus_diffusion_parallel.bf16_all_gather) with "
                "BF16 activations, run the forward under BF16 autocast (the trainer's default over FP32 master weights), "
                "or turn the key off"
            )
    return tuple(out)


def op_operands(key: str, ref: torch.Tensor, **operands: torch.Tensor) -> tuple:
    """``operands`` (keyword order) as a Turbo op takes them: BF16. Parameters, and the activations that the unfused
    forward hands to a linear (which autocast casts).

    * Every operand BF16 (BF16 parameters from ``bf16_all_gather`` / ``zero1_flat`` / ``param_dtype: bfloat16``, BF16
      activations): handed back as they are, with no cast and nothing in the traced graph.
    * BF16 autocast active on ``ref``'s device: a floating operand of another dtype is cast with a differentiable
      ``.to(torch.bfloat16)`` (an FP32 master weight, the FP32 output of autocast's LayerNorm), as autocast casts the
      operands of a linear; the gradient of a cast parameter reaches the FP32 master.
    * Otherwise (no autocast and an operand that is not BF16, or autocast in another dtype): ``ValueError`` naming the key
      and the operand. Never a silent fallback to diffusers' forward: the key would claim a fusion that did not run.

    The checks read tensor metadata and the autocast state only, so they trace under ``torch.compile(fullgraph=True)``
    without a graph break (dynamo guards on the autocast state).
    """
    return _bf16_operands(key, ref, operands, cast=True)


def stream_operands(key: str, ref: torch.Tensor, **streams: torch.Tensor) -> tuple:
    """:func:`op_operands` for the residual streams of a block, which are never cast: autocast leaves the stream's dtype
    alone (the embedders are linears, so under autocast it is BF16), and a cast would change what the residual adds are
    computed in. A stream that is not BF16 raises under autocast too."""
    return _bf16_operands(key, ref, streams, cast=False)


def fusable(x: torch.Tensor, linear: nn.Linear, act_is_tanh_gelu: bool) -> bool:
    """Whether ``linear_gelu`` serves ``act(linear(x))`` on this call: a plain ``nn.Linear`` with a bias and a tanh GELU, on
    a CUDA activation. The dtypes are not part of the answer: :func:`op_operands` casts or raises."""
    return act_is_tanh_gelu and is_plain_linear(linear) and _on_cuda(x)


def single_block_fusable(block, hidden_states: torch.Tensor) -> bool:
    act = block.act_mlp
    return fusable(hidden_states, block.proj_mlp, isinstance(act, nn.GELU) and act.approximate == "tanh")


def single_block_mlp_out(block, ops, norm_hidden_states, attn_output, gate) -> torch.Tensor:
    """diffusers' ``gate * proj_out(cat([attn_output, act_mlp(proj_mlp(norm_hidden_states))]))``, the MLP and the cat as
    one ``linear_gelu``."""
    batch, seq, dim = norm_hidden_states.shape
    x, weight, bias, prefix = op_operands(
        GELU_KEY,
        norm_hidden_states,
        x=norm_hidden_states,
        weight=block.proj_mlp.weight,
        bias=block.proj_mlp.bias,
        prefix=attn_output,
    )
    _count("linear_gelu")
    concat = ops.linear_gelu(x.reshape(batch * seq, dim), weight, bias, prefix.reshape(batch * seq, -1))
    return gate.unsqueeze(1) * block.proj_out(concat.view(batch, seq, -1))


def _shape_error(ops, name: str, *args) -> Optional[str]:
    """Turbo's own shape predicate, when Turbo exports it from its public ops (``<op>_shape_error`` returns None when the
    op takes the shapes, else the reason); without it every shape goes to the op, after :func:`require_tiles`.
    """
    predicate = getattr(ops, name, None)
    return None if predicate is None else predicate(*args)


def _shape_ok(ops, name: str, *args) -> bool:
    return _shape_error(ops, name, *args) is None


# --- LayerNorm + modulation of one [B, S, H] tensor (``fused_ln_modulate_bwd``) ---------------------------------------


def _bsh_ok(x: torch.Tensor) -> bool:
    """Whether ``adaln_modulate_bsh_rows_alias`` takes this stream: a contiguous BF16 CUDA ``[B, S, H]`` tensor. The hidden size
    limit (H <= 8192) is left to the op, which raises."""
    return _bf16_cuda(x) and x.dim() == 3 and x.is_contiguous()


def is_adaln_zero(norm) -> bool:
    """A stock ``AdaLayerNormZero`` (6 chunks) without a timestep embedder or hooks, over an affine-free LayerNorm."""
    from diffusers.models.normalization import AdaLayerNormZero

    return (
        type(norm) is AdaLayerNormZero
        and norm.emb is None
        and has_no_hooks(norm)
        and is_plain_layer_norm(norm.norm)
    )


def is_adaln_zero_single(norm) -> bool:
    """A stock ``AdaLayerNormZeroSingle`` (3 chunks) without hooks, over an affine-free LayerNorm."""
    from diffusers.models.normalization import AdaLayerNormZeroSingle

    return type(norm) is AdaLayerNormZeroSingle and has_no_hooks(norm) and is_plain_layer_norm(norm.norm)


class LnModulateBwdOps:
    """``mod_ops`` of ``primus_diffusion_flux.fused_ln_modulate_bwd``: carries Turbo's ``adaln_modulate_bsh_rows_alias`` and
    ``adaln_modulate_bsh_rows_split`` (``ops`` is the ``primus_turbo.pytorch.ops`` module, or a fake of it in tests).
    """

    __slots__ = ("alias", "split")

    def __init__(self, ops):
        self.alias = ops.adaln_modulate_bsh_rows_alias
        self.split = ops.adaln_modulate_bsh_rows_split


def ln_modulate(
    ops: "LnModulateBwdOps", x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
):
    """``(LayerNorm(x) * (1 + scale[:, None]) + shift[:, None], x)`` as Turbo's ``adaln_modulate_bsh_rows_alias``: ``scale`` and
    ``shift`` are the ``[B, H]`` BF16 chunks of the adaLN linear's output, handed over as FP32 (the op's contract). ``1 + scale``
    is formed in the dtype of ``scale`` as diffusers forms it (``AdaLayerNormZero``: ``norm(x) * (1 + scale[:, None])``), then
    widened, so the forward is the stock block's arithmetic except that the result is rounded to BF16 (the dtype of ``x``) before
    the next linear; the backward's reduction order differs too. The second result is ``x`` itself, for the residual path: its
    gradient is added to ``dx`` inside the op's backward kernel."""
    _count("adaln_modulate_bsh_rows_alias")
    return ops.alias(x, (1 + scale).float(), shift.float(), eps)


def ln_modulate_split(
    ops: "LnModulateBwdOps",
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    res_rows: Optional[int] = None,
):
    """:func:`ln_modulate` for a modulated stream with two consumers (the single block's attention and MLP projections):
    ``(y_a, y_b, x)`` with ``y_b`` an alias of ``y_a``. The consumers take one each, and the op's backward sums their two
    gradients in registers instead of the compiled graph summing them in a pass of its own. With ``res_rows=T`` the last
    result is two: ``(y_a, y_b, x[:, :T], x[:, T:])``, for a stream that is two concatenated streams (the single block's text
    and image tokens) whose residual paths are separate: their gradients reach the op as they are."""
    _count("adaln_modulate_bsh_rows_split")
    if res_rows:
        _count("adaln_modulate_bsh_rows_split_res_rows")
        return ops.split(x, (1 + scale).float(), shift.float(), eps, res_rows=res_rows)
    return ops.split(x, (1 + scale).float(), shift.float(), eps)


def _ada_zero_chunks(norm, temb: torch.Tensor):
    """The modulation linear of diffusers' ``AdaLayerNormZero.forward(x, emb=temb)``: ``(shift_msa, scale_msa, gate_msa,
    shift_mlp, scale_mlp, gate_mlp)``, each ``[B, H]``."""
    return norm.linear(norm.silu(temb)).chunk(6, dim=1)


def _norm_zero(ops, norm, x: torch.Tensor, temb: torch.Tensor):
    """diffusers' ``AdaLayerNormZero.forward(x, emb=temb)`` with its LayerNorm and modulation as :func:`ln_modulate`;
    returns ``(modulated, x_alias, gate_msa, shift_mlp, scale_mlp, gate_mlp)``."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _ada_zero_chunks(norm, temb)
    y, residual = ln_modulate(ops, x, scale_msa, shift_msa, norm.norm.eps)
    return y, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp


#: The tile limits of the adaLN ops' FlyDSL kernels (they hold on every arch): ``op -> (key, multiple of the sequence
#: lengths, multiple of the hidden size)``. ``adaln_modulate``: 128 rows per backward block, 64 lanes x 8 values
#: per vector; ``gated_residual_adaln``: 32 rows per workgroup, three waves of 64 lanes x 8 values.
TILES = {
    "adaln_modulate": (ADALN_KEY, 128, 512),
    "gated_residual_adaln": (ADALN_DUAL_KEY, 32, 1536),
}


def check_tiles(op: str, hidden: int, *tokens: int) -> None:
    """``ValueError`` naming the key when ``op`` cannot tile a sequence length in ``tokens`` or the hidden size."""
    key, token_tile, hidden_tile = TILES[op]
    if hidden % hidden_tile or any(t % token_tile for t in tokens):
        raise ValueError(
            f"{key}: the {op} op takes sequence lengths that are multiples of {token_tile} and a hidden size that is "
            f"a multiple of {hidden_tile}, got {', '.join(str(t) for t in tokens)} tokens and hidden size {hidden}: "
            f"turn {key} off, or change the token counts / the model's hidden size"
        )


def require_tiles(op: str, *streams: torch.Tensor) -> None:
    """:func:`check_tiles` for ``[B, S, C]`` streams on CUDA, the only place the ops run (a CPU call is a test with a fake
    op and tiny shapes). Integer arithmetic on static shapes: it traces under ``torch.compile`` without a guard.
    """
    if streams[0].is_cuda:
        check_tiles(op, streams[0].shape[-1], *(s.shape[1] for s in streams))


# --- forwards ----------------------------------------------------------------------------------


def feed_forward_forward(ops, orig: Callable) -> Callable:
    """diffusers' ``FeedForward.forward`` with the up-projection and GELU as ``linear_gelu``; ``orig`` serves the calls
    the op does not take."""
    from diffusers.models.activations import GELU

    @functools.wraps(orig)
    def forward(self, hidden_states, *args, **kwargs):
        net = self.net
        act = net[0] if len(net) == 3 else None
        if (
            args
            or kwargs
            or type(act) is not GELU
            or not isinstance(net[1], nn.Dropout)
            or (self.training and net[1].p > 0)
            or not isinstance(net[2], nn.Linear)
            or not fusable(
                hidden_states, act.proj, act.approximate == "tanh"
            )  # module global: tests may swap it
        ):
            return orig(self, hidden_states, *args, **kwargs)
        lead = hidden_states.shape[:-1]
        x, weight, bias = op_operands(
            GELU_KEY, hidden_states, x=hidden_states, weight=act.proj.weight, bias=act.proj.bias
        )
        _count("linear_gelu")
        mlp = ops.linear_gelu(x.reshape(-1, x.shape[-1]), weight, bias)
        return net[2](mlp.view(*lead, mlp.shape[-1]))

    return forward


def single_block_forward(ops, orig: Callable) -> Callable:
    """diffusers' ``FluxSingleTransformerBlock.forward`` with ``act_mlp(proj_mlp(x))`` and the concat as one
    ``linear_gelu``; ``orig`` serves the calls the op does not take."""

    @functools.wraps(orig)
    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        if not single_block_fusable(self, hidden_states):
            return orig(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        text_seq_len = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        residual = hidden_states
        norm_hidden_states, gate = self.norm(hidden_states, emb=temb)
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **(joint_attention_kwargs or {}),
        )
        hidden_states = residual + single_block_mlp_out(self, ops, norm_hidden_states, attn_output, gate)
        return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]

    return forward


def adaln_single_forward(ops, orig: Callable) -> Callable:
    """``single_block_forward`` with cat + LayerNorm + modulation as ``adaln_modulate``; ``orig`` (that forward) serves
    the calls the op does not take."""
    from diffusers.models.normalization import AdaLayerNormZeroSingle

    @functools.wraps(orig)
    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        norm = self.norm
        if (
            type(norm) is not AdaLayerNormZeroSingle
            or not has_no_hooks(norm)
            or not is_plain_layer_norm(norm.norm)
            or not single_block_fusable(self, hidden_states)
        ):
            return orig(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        emb = norm.linear(norm.silu(temb))
        shift, scale, gate = emb.chunk(3, dim=1)
        txt, img = stream_operands(ADALN_KEY, hidden_states, txt=encoder_hidden_states, img=hidden_states)
        op_scale, op_shift = op_operands(ADALN_KEY, hidden_states, scale=scale, shift=shift)
        if not _shape_ok(ops, "adaln_modulate_shape_error", txt, img, op_scale, op_shift):
            return orig(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        require_tiles("adaln_modulate", txt, img)
        text_seq_len = encoder_hidden_states.shape[1]
        _count("adaln_modulate")
        r_txt, r_img, norm_hidden_states = ops.adaln_modulate(txt, img, op_scale, op_shift, norm.norm.eps)
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **(joint_attention_kwargs or {}),
        )
        gated = single_block_mlp_out(self, ops, norm_hidden_states, attn_output, gate)
        # diffusers' residual + gated, split into the text and image tokens, on the two residual halves
        return r_txt + gated[:, :text_seq_len], r_img + gated[:, text_seq_len:]

    return forward


def _dual_decline(
    block, hidden_states, encoder_hidden_states, joint_attention_kwargs, processor_type
) -> Optional[str]:
    """Why ``gated_residual_adaln`` does not take this call of a dual block (None: it does)."""
    if joint_attention_kwargs:
        return "joint_attention_kwargs were passed"
    if not _on_cuda(hidden_states) or not _on_cuda(encoder_hidden_states):
        return "a stream is not a CUDA tensor"
    if not isinstance(block.attn.processor, processor_type):
        return "the attention processor is not diffusers' FluxAttnProcessor"
    if not (is_plain_layer_norm(block.norm2) and is_plain_layer_norm(block.norm2_context)):
        return "norm2 / norm2_context is not a plain affine-free LayerNorm"
    if block.norm2.eps != block.norm2_context.eps:
        return "norm2 and norm2_context differ in eps"
    return None


def _modulate_streams_decline(
    block, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor
) -> Optional[str]:
    """Why ``adaln_modulate_bsh_rows_alias`` does not take the first norms of this dual-block call (None: it does): both streams
    BF16 CUDA contiguous ``[B, S, H]``, both first norms stock."""
    if not _bf16_cuda(hidden_states) or not _bf16_cuda(encoder_hidden_states):
        return "a stream is not a BF16 CUDA tensor"
    if not (_bsh_ok(hidden_states) and _bsh_ok(encoder_hidden_states)):
        return "a stream is not a contiguous [B, S, H] tensor"
    if not (is_adaln_zero(block.norm1) and is_adaln_zero(block.norm1_context)):
        return "norm1 / norm1_context is not a stock AdaLayerNormZero over an affine-free LayerNorm"
    return None


def dual_block_forward(ops, orig: Callable, mod_ops=None, pre_bias: bool = False) -> Callable:
    """diffusers' ``FluxTransformerBlock.forward`` with each stream's gated residual + second LayerNorm and
    modulation as ``gated_residual_adaln``; ``orig`` serves the calls the op does not take. With ``mod_ops`` (Turbo's
    ``adaln_modulate_bsh_rows_alias``, ``primus_diffusion_flux.fused_ln_modulate_bwd``) the first LayerNorm + modulation of each
    stream (``norm1``, ``norm1_context``) is that op too; ``gated_residual_adaln`` keeps the second one, so the two keys
    replace disjoint norms.

    With ``mod_ops`` each key's op is declined on its own: a call that ``gated_residual_adaln`` does not take (for example
    ``joint_attention_kwargs``, or a shape its predicate refuses) is served by :func:`modulate_dual_block_forward`, which takes
    all four norms, and a call whose first norms the LayerNorm op does not take keeps ``gated_residual_adaln``. Both
    predicates are decided before any op runs, so a decline costs no op call (the adaLN linears are called again by the
    forward that takes over).

    With ``pre_bias`` (``primus_diffusion_flux.fused_attn_out_bias``) the attention runs with ``pre_bias=True``
    (:class:`fused_qk_norm_rope.QKNormRopeAttnProcessor`): its two out-projections return their outputs without the bias
    and ``gated_residual_adaln`` adds it (``bias_img`` / ``bias_txt``, the projections' biases in the stream dtype), which
    saves the two bias adds and the two bias-gradient column sums per block. A call whose attention processor does not take
    ``pre_bias`` is declined (the stock forward adds the biases, as the processor does without the argument).
    """
    from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

    fallback = orig if mod_ops is None else modulate_dual_block_forward(mod_ops, orig)
    dual_alone = None if mod_ops is None else dual_block_forward(ops, orig, pre_bias=pre_bias)

    @functools.wraps(orig)
    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        reason = _dual_decline(
            self, hidden_states, encoder_hidden_states, joint_attention_kwargs, FluxAttnProcessor
        )
        if reason is None and pre_bias and not getattr(self.attn.processor, "PRE_BIAS", False):
            reason = "the attention processor does not take pre_bias (fused_attn_out_bias needs fused_qk_norm_rope's)"
        if reason is not None:
            if mod_ops is not None:
                _declined("dual block, gated_residual_adaln", reason)
            return fallback(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        if mod_ops is not None:
            reason = _modulate_streams_decline(self, hidden_states, encoder_hidden_states)
            if reason is not None:
                _declined("dual block, ln_modulate", reason)
                return dual_alone(
                    self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
                )
            # the chunks first, the op calls after the predicate: the alias of each stream stands in for it below, so its
            # gradient joins the LayerNorm's in one kernel
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _ada_zero_chunks(
                self.norm1, temb
            )
            c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = _ada_zero_chunks(
                self.norm1_context, temb
            )
        else:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(hidden_states, emb=temb)
            norm_encoder_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(
                encoder_hidden_states, emb=temb
            )
        # the op's operands: BF16; the streams are checked and never cast, the rest is cast under BF16 autocast
        x_i, x_t = stream_operands(
            ADALN_DUAL_KEY, hidden_states, x_img=hidden_states, x_txt=encoder_hidden_states
        )
        g_i, s_i, h_i, g_t, s_t, h_t = op_operands(
            ADALN_DUAL_KEY,
            hidden_states,
            gate_img=gate_msa,
            scale_img=scale_mlp,
            shift_img=shift_mlp,
            gate_txt=c_gate_msa,
            scale_txt=c_scale_mlp,
            shift_txt=c_shift_mlp,
        )
        # the attention outputs have their streams' shape and dtype, so the streams stand in for them before it runs
        out_biases = ()  # the out-projections' biases for the op, in the stream dtype (a differentiable cast of fp32 masters)
        if pre_bias:
            out_biases = tuple(
                m.bias.to(hidden_states.dtype) for m in (self.attn.to_out[0], self.attn.to_add_out)
            )
        error = _shape_error(
            ops,
            "gated_residual_adaln_shape_error",
            x_i,
            x_i,
            g_i,
            s_i,
            h_i,
            x_t,
            x_t,
            g_t,
            s_t,
            h_t,
            *out_biases,
        )
        if error is not None:
            if mod_ops is not None:
                _declined("dual block, gated_residual_adaln", f"gated_residual_adaln_shape_error: {error}")
            return fallback(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        require_tiles("gated_residual_adaln", x_i, x_t)
        if mod_ops is not None:
            norm_hidden_states, hidden_states = ln_modulate(
                mod_ops, hidden_states, scale_msa, shift_msa, self.norm1.norm.eps
            )
            norm_encoder_hidden_states, encoder_hidden_states = ln_modulate(
                mod_ops, encoder_hidden_states, c_scale_msa, c_shift_msa, self.norm1_context.norm.eps
            )
            # the aliases of the streams checked above, never cast
            x_i, x_t = hidden_states, encoder_hidden_states
        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **({"pre_bias": True} if pre_bias else {}),
        )
        a_i, a_t = op_operands(
            ADALN_DUAL_KEY, hidden_states, attn_img=attn_output, attn_txt=context_attn_output
        )
        _count("gated_residual_adaln")
        x1, norm_hidden_states, c_x1, norm_encoder_hidden_states = ops.gated_residual_adaln(
            x_i, a_i, g_i, s_i, h_i, x_t, a_t, g_t, s_t, h_t, self.norm2.eps, *out_biases
        )
        hidden_states = gated_ff(self.ff, norm_hidden_states, x1, gate_mlp)
        encoder_hidden_states = gated_ff(self.ff_context, norm_encoder_hidden_states, c_x1, c_gate_mlp)
        return encoder_hidden_states, hidden_states

    return forward


def gated_ff(ff, x, resid, gate):
    """``resid + gate.unsqueeze(1) * ff(x)``; with ``fused_gated_residual`` the feed-forward ``ff`` carries a
    ``gated_residual_forward`` (``fused_mlp.py``), which does fc2's bias and the gated residual in one op, and the sum is its.
    """
    folded = getattr(ff, "gated_residual_forward", None)
    if folded is None:
        return resid + gate.unsqueeze(1) * ff(x)
    return folded(x, resid, gate)


def modulate_dual_block_forward(ops, orig: Callable) -> Callable:
    """diffusers' ``FluxTransformerBlock.forward`` with all four LayerNorm + modulations (``norm1``, ``norm1_context``,
    ``norm2``, ``norm2_context``) as ``adaln_modulate_bsh_rows_alias``; ``orig`` serves the calls the op does not take.

    The gated residual in front of ``norm2`` stays plain torch (the compiler fuses it into the forward); the residual path of
    ``norm2`` (``hidden_states + gate_mlp * ff(...)``) reads the op's alias of its input, so the gradient of the residual is
    added to the LayerNorm's ``dx`` inside the op. With ``fused_adaln_dual`` on, :func:`dual_block_forward` is bound instead
    (it takes ``mod_ops``) and ``gated_residual_adaln`` replaces the ``norm2`` pair. ``ln_gated_residual_bsh`` is not used:
    its LayerNorm is affine and unmodulated (Wan's norm2), while Flux's ``norm2`` is affine-free and followed by the per-batch
    modulation, which would then need a second op."""
    from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

    @functools.wraps(orig)
    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        if joint_attention_kwargs:
            reason = "joint_attention_kwargs were passed"
        elif not isinstance(self.attn.processor, FluxAttnProcessor):
            reason = "the attention processor is not diffusers' FluxAttnProcessor"
        elif not (is_plain_layer_norm(self.norm2) and is_plain_layer_norm(self.norm2_context)):
            reason = "norm2 / norm2_context is not a plain affine-free LayerNorm"
        else:
            reason = _modulate_streams_decline(self, hidden_states, encoder_hidden_states)
        if reason is not None:
            _declined("dual block, ln_modulate", reason)
            return orig(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        norm_hidden_states, hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = _norm_zero(
            ops, self.norm1, hidden_states, temb
        )
        (
            norm_encoder_hidden_states,
            encoder_hidden_states,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
        ) = _norm_zero(ops, self.norm1_context, encoder_hidden_states, temb)
        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
        )
        hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output
        norm_hidden_states, hidden_states_residual = ln_modulate(
            ops, hidden_states, scale_mlp, shift_mlp, self.norm2.eps
        )
        hidden_states = hidden_states_residual + gate_mlp.unsqueeze(1) * self.ff(norm_hidden_states)
        encoder_hidden_states = encoder_hidden_states + c_gate_msa.unsqueeze(1) * context_attn_output
        norm_encoder_hidden_states, encoder_residual = ln_modulate(
            ops, encoder_hidden_states, c_scale_mlp, c_shift_mlp, self.norm2_context.eps
        )
        encoder_hidden_states = encoder_residual + c_gate_mlp.unsqueeze(1) * self.ff_context(
            norm_encoder_hidden_states
        )
        return encoder_hidden_states, hidden_states

    return forward


def modulate_single_block_forward(ops, orig: Callable) -> Callable:
    """diffusers' ``FluxSingleTransformerBlock.forward`` with its LayerNorm + modulation (``norm``) as
    ``adaln_modulate_bsh_rows_alias``; ``orig`` serves the calls the op does not take.

    Everything else is diffusers' code: ``proj_mlp``, ``act_mlp``, the attention and ``proj_out`` are called as modules, so a
    quantized linear (``Float6Linear``) is used as it is and the MLP is not fused (no ``linear_gelu``). The residual is the
    op's alias of the concatenated stream."""

    @functools.wraps(orig)
    def forward(
        self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, joint_attention_kwargs=None
    ):
        if not is_adaln_zero_single(self.norm):
            reason = "norm is not a stock AdaLayerNormZeroSingle over an affine-free LayerNorm"
        elif not (_bf16_cuda(hidden_states) and _bf16_cuda(encoder_hidden_states)):
            reason = "a stream is not a BF16 CUDA tensor"
        else:
            reason = None
        if reason is not None:
            _declined("single block, ln_modulate", reason)
            return orig(
                self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs
            )
        text_seq_len = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)  # contiguous [B, S, H]
        norm = self.norm
        emb = norm.linear(norm.silu(temb))
        shift_msa, scale_msa, gate = emb.chunk(3, dim=1)
        norm_hidden_states, residual = ln_modulate(ops, hidden_states, scale_msa, shift_msa, norm.norm.eps)
        mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **(joint_attention_kwargs or {}),
        )
        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
        hidden_states = gate.unsqueeze(1) * self.proj_out(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]

    return forward
