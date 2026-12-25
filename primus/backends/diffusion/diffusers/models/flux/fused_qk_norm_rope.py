###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Fused Flux q/k RMSNorm + RoPE (``primus_diffusion_flux.fused_qk_norm_rope``).

Every Flux attention (the 19 double and the 38 single blocks) normalizes q and k per head with a learned RMSNorm and
rotates them with RoPE before attention. With this key each attention's processor is replaced by
:class:`QKNormRopeAttnProcessor`, which calls Primus-Turbo's ``dit_qk_norm_rope`` on the output of the fused q/k/v
projection (``primus_diffusion_flux.fused_qkv``): one kernel per direction reads the ``[B, S, 3 * H * D]`` projection
output in place (q heads | k heads | v heads, which is what diffusers' fused path chunks), adds the projection bias,
normalizes and rotates q and k, copies v, and writes q / k / v as ``[B, S_txt + S_img, H, D]`` (text tokens first).
Its backward writes ``d(qkv)`` directly and returns the norm-weight and bias gradients. The op lives in Primus-Turbo;
this module only wires it, with no kernel and no custom autograd of its own.

What the op replaces: the chunk, the two RMSNorms, the (double block) concatenation of the two streams, the two RoPE
applications and the bias add that follows an MXFP6 projection (``Float6Linear`` adds its bias outside the GEMM). The
arithmetic is the unfused path's up to rounding: the norm and RoPE run in fp32 from the tables ``FluxPosEmbed`` builds
(each pair's angle twice, interleaved pairs ``(2i, 2i + 1)``; the op reads the first copy of each angle) and the result is
rounded once per output (``round_normed=False``, Megatron's convention, and what an fp32 ``rms_norm`` under autocast
computes); the stock bf16 path also rounds the bias add and the normalized value. Where the bias is added differs by
projection: ``Float6Linear`` adds it outside the GEMM in both paths, a bf16 ``nn.Linear`` adds it in the GEMM epilogue
(one rounding with the output) while the op adds it after the GEMM's own rounding. So the result is within rounding of
the stock path, not bit-identical, and the reduction order of the norm differs from Inductor's too.

Requirements, all refused at model build with a message (never a silent fallback): ``fused_qkv`` on (the op reads the
fused layout; an unfused attention would need a concatenation), Primus-Turbo with ``dit_qk_norm_rope``, the stock
``FluxAttnProcessor`` and the pinned diffusers source, every QK norm a ``torch.nn.RMSNorm`` with a weight and the same
eps (``None`` is the native behaviour: fp32 machine epsilon, which is what aten and Inductor use for bf16 / fp16 / fp32
inputs), a head dimension the op takes (a power of two in [16, 256]), no LoRA, no context / tensor / pipeline
parallelism. Per call: a norm weight or bias whose dtype is not the activation dtype is cast to it under autocast in that
dtype (fp32 master weights, the default precision: the cast is differentiable, the gradient returns to the master) and
refused without autocast (run with bf16 parameters or the FSDP2
mixed-precision policy); a projection that is neither a plain ``nn.Linear`` nor the MXFP6 ``Float6Linear`` is refused, and
shapes the op does not take raise.

With fp32 masters the cast rounds the q/k RMSNorm weights to bf16 at every call. That is by design (the op takes bf16
operands), and it differs from the unfused path, which normalizes against the fp32 master weight. The key has not been
validated for convergence: no convergence run with it has been made.

``primus_diffusion_flux.fused_qk_norm_rope_tables`` picks the dtype of the cos / sin tables handed to the op:
``float32`` (default: diffusers' own tables, exact) or ``bfloat16`` (Megatron's convention; the only case in which
Turbo's FlyDSL backward (gfx950, bf16, head_dim 128, 16 to 64 heads, token counts a multiple of its row tile) applies,
otherwise its Triton backward runs). The cast happens once per attention call.

Composition with ``linear: mxfp6`` (where the build hooks let a quantized precision through; the default refusal stays
for every other combination): the projection stays an MXFP6 GEMM (``Float6Linear.forward_without_bias``); only the bias
add that follows it moves into the op, so nothing quantizes between the GEMM output and attention. The hook runs at order
160 (before quantization, which then converts the fused ``to_qkv`` / ``to_added_qkv``).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_flux import FluxAttnProcessor
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_forwards as fwd
from primus.backends.diffusion.diffusers.models.flux import fused_qkv

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_flux"
KEY = f"{SECTION}.fused_qk_norm_rope"
TABLES_KEY = f"{SECTION}.fused_qk_norm_rope_tables"
#: ``(what, key)`` of the out-projections' bias-free outputs (``pre_bias``), for :func:`project_without_bias`'s message
OUT_PROJ = ("attention out-projection", f"{SECTION}.fused_attn_out_bias")
options.declare(SECTION, "fused_qk_norm_rope", "fused_qk_norm_rope_tables")  # false / float32

#: the cos / sin table dtypes ``fused_qk_norm_rope_tables`` takes
TABLE_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
DEFAULT_TABLES = "float32"

#: digest of diffusers' ``FluxAttnProcessor.__call__`` as of 0.43.0 (0.37.0.dev0 differs), which the processor below
#: re-implements around the op
PROCESSOR_DIGEST = "1c33ddb50ed923af258ee15e59a5340a6d07d32c8eb1778a13b49490c635977e"

#: the op's head dimension range (``check_operands``): a power of two in [16, 256]
HEAD_DIMS = tuple(2**i for i in range(4, 9))

_FLAG = "_primus_flux_qk_norm_rope"  # on every attention whose processor was replaced


def option() -> bool:
    return options.flag(KEY, False)


def table_dtype_name() -> str:
    name = options.string(TABLES_KEY, DEFAULT_TABLES).lower()
    if name not in TABLE_DTYPES:
        raise ValueError(f"{TABLES_KEY} must be one of {sorted(TABLE_DTYPES)}, got {name!r}")
    return name


def eps_of(norm: nn.RMSNorm) -> float:
    """The epsilon ``norm`` computes with. ``None`` is the machine epsilon of fp32, which aten (eager) and Inductor's
    decomposition both use for bf16 / fp16 / fp32 inputs."""
    return torch.finfo(torch.float32).eps if norm.eps is None else float(norm.eps)


# --- the projection without its bias -----------------------------------------------------------


def project_without_bias(
    linear: nn.Module, x: torch.Tensor, what: str = "q/k/v projection", key: str = KEY
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(linear(x) without its bias, the bias)``, for an op that adds the bias itself. A plain ``nn.Linear`` is
    ``F.linear(x, weight)``; the MXFP6 ``Float6Linear`` exposes ``forward_without_bias`` (its GEMM, bias outside, is the
    same either way). Anything else is refused: a quantized or wrapped linear computes its own way. ``what`` and ``key``
    name the linear and the YAML key in the message."""
    if type(linear) is nn.Linear:
        return F.linear(x, linear.weight), linear.bias
    matmul = getattr(type(linear), "forward_without_bias", None)
    if matmul is None:
        raise ValueError(
            f"{key}: the {what} is {type(linear).__name__}; the fused op takes the output of a plain "
            "nn.Linear or the MXFP6 Float6Linear (a bias it adds itself)"
        )
    return matmul(linear, x), linear.bias


# --- the processor -----------------------------------------------------------------------------


class QKNormRopeAttnProcessor(FluxAttnProcessor):
    """diffusers' ``FluxAttnProcessor`` with the fused q/k/v projection output going through ``dit_qk_norm_rope``.

    A subclass, so ``isinstance(attn.processor, FluxAttnProcessor)`` checks hold and the attention backend
    (``_attention_backend``, set per instance by ``set_attention_backend``) works unchanged. ``op`` is Turbo's
    ``dit_qk_norm_rope`` (a function, so a deepcopy of the model shares it)."""

    #: the processor takes ``pre_bias`` (``primus_diffusion_flux.fused_attn_out_bias``); the double block's forward checks it
    #: before it asks for the outputs without the out-projections' biases, because diffusers' attention drops a keyword
    #: argument that a processor does not take (with a warning), which would add no bias at all
    PRE_BIAS = True

    def __init__(self, op, table_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.op = op
        self.table_dtype = table_dtype

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb=None,
        pre_bias: bool = False,
        qkv_out: Optional[torch.Tensor] = None,
        qkv_bias: Optional[torch.Tensor] = None,
    ):
        """``pre_bias`` (two-stream attention only): return the two out-projections' outputs without their biases, for a
        caller that adds them itself (``gated_residual_adaln`` with ``bias_img`` / ``bias_txt``).

        ``qkv_out`` (single-stream attention only; ``primus_diffusion_flux.fused_linear1``): the q/k/v projection's output,
        ``[B, S, 3H]``, that the caller already computed (as the first ``3H`` columns of a wider GEMM, so a view with a row stride
        of more than ``3H``); ``hidden_states`` is not projected again and ``attn.to_qkv`` is not read (under that key the attention
        has none: the projection is the first rows of the block's ``linear1``). ``qkv_bias`` is its bias, ``[3H]``, added by the op
        as for the projection computed here (``None``: ``qkv_out`` already has its bias, or there is none)."""
        if pre_bias and encoder_hidden_states is None:
            raise ValueError(f"{KEY}: pre_bias is for the two-stream attention (the double blocks)")
        if qkv_out is not None and encoder_hidden_states is not None:
            raise ValueError(f"{KEY}: qkv_out is for the single-stream attention (the single blocks)")
        if qkv_bias is not None and qkv_out is None:
            raise ValueError(
                f"{KEY}: qkv_bias goes with qkv_out (the bias of a projection the caller computed)"
            )
        if self._parallel_config is not None:
            raise ValueError(f"{KEY} is not supported with context parallelism")
        if image_rotary_emb is None:
            raise ValueError(f"{KEY}: the op needs the RoPE tables (image_rotary_emb), got None")
        two_streams = encoder_hidden_states is not None
        if two_streams != (attn.added_kv_proj_dim is not None):
            raise ValueError(
                f"{KEY}: an attention with a text stream needs encoder_hidden_states, and one without must not get it"
            )
        cos, sin = image_rotary_emb
        cos, sin = cos.to(self.table_dtype), sin.to(self.table_dtype)
        if qkv_out is None:
            qkv, bias = project_without_bias(attn.to_qkv, hidden_states)
        else:
            qkv, bias = qkv_out, qkv_bias
        w_q, w_k, bias = _op_dtypes(qkv, bias, attn.norm_q, attn.norm_k, "")
        fwd._count("dit_qk_norm_rope")
        if two_streams:
            txt_qkv, txt_bias = project_without_bias(attn.to_added_qkv, encoder_hidden_states)
            w_txt_q, w_txt_k, txt_bias = _op_dtypes(
                txt_qkv, txt_bias, attn.norm_added_q, attn.norm_added_k, "text "
            )
            query, key, value = self.op(
                qkv,
                w_q,
                w_k,
                cos,
                sin,
                eps_of(attn.norm_q),
                layout="bshd",
                rope="interleaved",
                round_normed=False,
                v_out="copy",
                txt_qkv=txt_qkv,
                w_txt_q=w_txt_q,
                w_txt_k=w_txt_k,
                bias=bias,
                txt_bias=txt_bias,
            )
        else:
            query, key, value = self.op(
                qkv,
                w_q,
                w_k,
                cos,
                sin,
                eps_of(attn.norm_q),
                layout="bshd",
                rope="interleaved",
                round_normed=False,
                v_out="copy",
                bias=bias,
            )

        # from here on diffusers' own code: q / k / v are [B, S_txt + S, H, D], text first
        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]],
                dim=1,
            )
            if pre_bias:
                hidden_states = project_without_bias(attn.to_out[0], hidden_states.contiguous(), *OUT_PROJ)[0]
                hidden_states = attn.to_out[1](hidden_states)
                encoder_hidden_states = project_without_bias(
                    attn.to_add_out, encoder_hidden_states.contiguous(), *OUT_PROJ
                )[0]
            else:
                hidden_states = attn.to_out[0](hidden_states.contiguous())
                hidden_states = attn.to_out[1](hidden_states)
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states.contiguous())

            return hidden_states, encoder_hidden_states
        else:
            return hidden_states


def _op_dtypes(qkv: torch.Tensor, bias: Optional[torch.Tensor], norm_q, norm_k, where: str):
    """``(w_q, w_k, bias)`` as the op takes them: in the activation dtype. Under autocast (fp32 master weights, the default
    precision mode) an fp32 weight or bias is cast to the autocast dtype here, the cast the autocast linears make of their
    weights (it is differentiable: the gradient returns to the fp32 master); the unfused norm would run fp32 with the fp32
    weight, so the weight is rounded to bf16 where the stock path does not round it (a 2^-9 relative per-channel gain
    error, not a token-dependent one). Without autocast a mismatch is refused, not cast: the unfused path would promote an
    fp32 weight instead (a different rounding)."""
    cast = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == qkv.dtype
    out = []
    for name, t in (("q norm weight", norm_q.weight), ("k norm weight", norm_k.weight), ("bias", bias)):
        if t is not None and t.dtype != qkv.dtype:
            if not (cast and t.is_floating_point()):
                raise ValueError(
                    f"{KEY}: the {where}{name} is {t.dtype} but the projection output is {qkv.dtype}; the fused op needs "
                    "them equal (run with bf16 parameters or the FSDP2 mixed-precision policy, or bf16 autocast over "
                    "fp32 master weights)"
                )
            t = t.to(qkv.dtype)
        out.append(t)
    return tuple(out)


# --- build-time checks and enabling ------------------------------------------------------------


def _attentions(model: nn.Module):
    """``(where, attention)`` of every block, double blocks first (``fused_qkv.attentions``)."""
    return fused_qkv.attentions(model)


def pinned_digest() -> Optional[str]:
    return fwd.digest(FluxAttnProcessor.__call__)


def check_pinned() -> None:
    """The processor re-implements diffusers' ``FluxAttnProcessor.__call__`` around the op; refuse another source."""
    if pinned_digest() != PROCESSOR_DIGEST:
        raise ValueError(
            f"{KEY} re-implements diffusers 0.43.0's FluxAttnProcessor.__call__, which differs here (another diffusers "
            "version, or another patch wrapped it)"
        )


def check_model(model: nn.Module) -> None:
    """Refuse, before anything is changed, what the fused op cannot do for this model."""
    attns = _attentions(model)
    if not attns:
        raise ValueError(f"{KEY}: the model has no blocks")
    eps_seen = set()
    for where, attn in attns:
        if not fused_qkv.is_fused(attn):
            raise ValueError(
                f"{KEY} needs {fused_qkv.KEY}: the op reads the fused q/k/v projection output in place, and {where} is "
                "unfused (turn fused_qkv on)"
            )
        if type(attn.processor) is not FluxAttnProcessor:
            raise ValueError(
                f"{KEY}: {where} has the attention processor {type(attn.processor).__name__}, not diffusers' "
                "FluxAttnProcessor (already replaced, or another processor)"
            )
        if attn.head_dim not in HEAD_DIMS:
            raise ValueError(
                f"{KEY}: {where} has head_dim {attn.head_dim}; the op takes a power of two in [16, 256]"
            )
        two = attn.added_kv_proj_dim is not None
        norms = [("norm_q", attn.norm_q), ("norm_k", attn.norm_k)]
        if two:
            norms += [("norm_added_q", attn.norm_added_q), ("norm_added_k", attn.norm_added_k)]
        for name, norm in norms:
            if (
                type(norm) is not nn.RMSNorm
                or norm.weight is None
                or tuple(norm.normalized_shape) != (attn.head_dim,)
            ):
                raise ValueError(
                    f"{KEY}: {where}.{name} is not a torch.nn.RMSNorm over head_dim with a weight (the op applies "
                    "a learned per-head RMSNorm)"
                )
            if not fwd.has_no_hooks(norm):
                raise ValueError(f"{KEY}: {where}.{name} has a forward hook, which the fused op would skip")
            eps_seen.add(eps_of(norm))
        projections = [("to_qkv", attn.to_qkv)] + ([("to_added_qkv", attn.to_added_qkv)] if two else [])
        for name, linear in projections:
            if type(linear) is not nn.Linear:
                raise ValueError(
                    f"{KEY}: {where}.{name} is {type(linear).__name__}, not a plain nn.Linear (the quantization hook "
                    "converts it later, which the processor handles; one that is already quantized or LoRA-wrapped "
                    "is not supported)"
                )
            if not fwd.has_no_hooks(linear):
                raise ValueError(f"{KEY}: {where}.{name} has a forward hook, which the fused op would skip")
        if two and (attn.to_qkv.bias is None) != (attn.to_added_qkv.bias is None):
            raise ValueError(f"{KEY}: {where}: the image and text projections differ in having a bias")
    if len(eps_seen) != 1:
        raise ValueError(
            f"{KEY}: the QK norms have different eps values {sorted(eps_seen)}; the op carries one (set "
            "model.config.qk_norm_eps)"
        )


def enable(model: nn.Module, op, table_dtype: str) -> Dict[str, int]:
    """Replace the attention processors of ``model`` by :class:`QKNormRopeAttnProcessor`; returns
    ``{"double": n, "single": m}``. The attention backend and parallel config of the old processors are carried over.
    Everything is checked first; nothing is half-applied."""
    check_pinned()
    check_model(model)
    dtype = TABLE_DTYPES[table_dtype]
    counts = {"double": 0, "single": 0}
    for _, attn in _attentions(model):
        old = attn.processor
        new = QKNormRopeAttnProcessor(op, dtype)
        new._attention_backend = old._attention_backend
        new._parallel_config = old._parallel_config
        attn.set_processor(new)
        setattr(attn, _FLAG, True)
        counts["double" if attn.added_kv_proj_dim is not None else "single"] += 1
    return {k: v for k, v in counts.items() if v}


def is_enabled(attn: nn.Module) -> bool:
    return bool(getattr(attn, _FLAG, False))


def log(message: str) -> None:
    """Rank-0 log line (never fails the run)."""
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.debug("rank-0 log line not written", exc_info=True)


def log_enabled(counts: Dict[str, int], table_dtype: str) -> None:
    total = sum(counts.values())
    log(
        f"fused qk_norm_rope: {total} attentions ({counts.get('double', 0)} double, {counts.get('single', 0)} single), "
        f"cos/sin tables {table_dtype}"
    )
