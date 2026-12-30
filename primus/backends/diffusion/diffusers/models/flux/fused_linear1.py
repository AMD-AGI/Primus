###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Flux single block's first linear as ONE parameter and one GEMM (``primus_diffusion_flux.fused_linear1``).

A single block runs two linears on the same modulated stream ``x``: the attention's ``to_qkv`` (``[3Ko, H]``, after ``fused_qkv``)
and the MLP's ``proj_mlp`` (``[F, H]``). With the key on they are ONE ``Float6Linear``, ``linear1`` (``weight [3Ko + F, H]``, rows
q, k, v, then the MLP; ``bias [3Ko + F]``), built at model build like ``fused_qkv`` builds ``to_qkv`` and with the layout of the native
(TorchTitan) Flux single block's ``linear1``: it takes ``proj_mlp``'s slot in the block, and ``attn.to_qkv`` and ``proj_mlp`` are
deleted, so no sharding layer ever sees two weights that have to stay adjacent (FSDP2 gathers one tensor per parameter, ``ddp`` holds
one, and a flat-buffer sharding such as ``zero1_flat`` places one range). The forward is one Primus-Turbo ``linear_act_fp6`` over ``linear1.weight``: one pack of ``x``,
one GEMM at ``N = 3Ko + F``, one gradient pack and one dgrad over the whole width. Its result is ``(head, pending)``: ``head`` is the
first ``3Ko`` columns (the q/k/v projection, which goes to the fused q/k norm and RoPE of ``fused_qk_norm_rope`` in place, as a column
view; that op adds the q/k/v bias, ``linear1.bias[:3Ko]``), ``pending`` is the last ``F`` columns with the tanh GELU not applied, and
the MLP bias ``linear1.bias[3Ko:]`` rides with it (the op's bias argument), which ``mlp_proj_fp6`` takes as its ``x`` and applies
inside its input pack, over ``[attention output | activation]``, so the activation is never written. ``mlp_proj_fp6`` then contracts
the whole ``proj_out`` weight ``[H, Ko + F]`` in one GEMM: under this key a single block's ``proj_out`` is not split (``split_proj_out``
is not applied to it). A call the op does not take (a non-CUDA or non-BF16 activation, fewer tokens than ``min_tokens``, ``eval()``
mode with ``eval_precision: bf16``) is one ``linear1`` call (the ``Float6Linear``, with its bias) split into the q/k/v columns and the
MLP columns, then the stock GELU and ``proj_out``.

The recipe is the precision config's, as for the other fused MLP keys (``fused_mlp``, ``fused_single_mlp``): this module only wires
Turbo's ops, with no kernel and no autograd of its own. ``linear_act_fp6`` takes the one weight in every form a ``Float6Linear`` holds
it (a bf16 or fp32 master cast to bf16, the pre-quantized weight the ``mxfp6_prequant_gather`` of FSDP2 builds, or the one
``zero1_flat`` builds over its planes). The call passes the ``main_grad`` arguments of ``quantization/wgrad_args.py`` once a weight
carries ``FUSED_WGRAD_FLAG``, which ``flat_fused_wgrad`` (``distributed/flat_wgrad.py``, ``sharding: zero1_flat``) sets on ``linear1``
and ``proj_out``; without that key nothing sets it and the call passes none. A recipe with no weight gradient into ``main_grad``
(the A6W4 recipe) passes none either. The A6W4 forward runs it as Turbo's A6W4 branch of
``linear_act_fp6`` (the bias in the GEMM epilogue, padded from the MLP's ``[F]`` to ``[N]`` by Turbo), on FSDP2 with
``mxfp6_prequant_gather`` (``linear1`` is one more ``Float6Linear`` of the wrap unit: its ``[3Ko + F, H]`` weight is one A6W4 shard weight).

Requires (each a ``ValueError`` naming the missing key, at setup and again at build): ``fused_single_mlp`` (the key replaces the call
that key's forward makes), ``fused_qkv`` and ``fused_qk_norm_rope`` (the attention reads the projection output in place) and
``primus_diffusion_precision.linear: mxfp6``. Refused as for the other fused keys: LoRA and tensor / pipeline / context parallelism. The
other single-block keys compose: ``fused_gated_residual``, ``fused_bias_colsum`` (passed to the producer),
``joint_single_stream`` and ``fused_ln_modulate_bwd`` (whose two-alias split of the modulated stream is not used here: one consumer
of ``x`` is left, handed over as one alias). ``fused_single_act_pack`` is accepted (the A6W6 recipe sets both keys) but has no
effect on the output or the op calls here under A6W6: Turbo's ``mlp_proj_fp6`` ignores ``merged_act_pack`` on the unsplit path,
whose joined pack of ``[o | activation]`` is already one launch at the token counts the merged kernel takes, so they are the same
with and without the key (its build checks still apply). With the A6W4 forward the key has the op pack ``[o | activation]`` in one
launch (off: one launch per leg), as it does without ``fused_linear1``.

Checkpoints: the parameters are renamed (``single_transformer_blocks.N.linear1.{weight,bias}`` replaces the q/k/v projections' and
``proj_mlp``'s), so weight exports and diffusers checkpoints (``save_pretrained``) write the stock names back from :func:`split_table`
(``PrimusFluxTransformer.export_splits``: the rows of ``linear1`` are ``attn.to_q``, ``to_k``, ``to_v`` and ``proj_mlp``), and a DCP
resume checkpoint keeps ``linear1`` and must be resumed with the same setting (``check_resume_state``). Init: ``linear1`` is built from
the weights the model already holds, which the Flux init draws on the fused shapes in native's order (``init.py``), so a ``linear1``
of this key holds the values native's ``linear1`` would.

Numerics: the forward rows and the weight-gradient rows are the two separate GEMMs' (one GEMM over the fused weight computes the same
per-row dot products); the whole-width input gradient and the whole ``proj_out`` contraction are single accumulations where the
unfused block sums two bf16-rounded GEMM outputs, so the precision gate applies before any default flip. The q/k/v bias is added by
the fused q/k norm and RoPE op, as without the key (within rounding of a bias in the GEMM epilogue); the MLP bias is applied by the
pack of the activation.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.models.flux import fused_qk_norm_rope as qk
from primus.backends.diffusion.diffusers.models.flux import fused_qkv, split_proj_out
from primus.backends.diffusion.diffusers.models.flux.fused_ops import (
    SINGLE_MLP_KEY,
    lora_active,
)
from primus.backends.diffusion.diffusers.quantization.precision import MXFP6_ALIGN
from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

SECTION = "primus_diffusion_flux"
KEY = f"{SECTION}.fused_linear1"
options.declare(
    SECTION, "fused_linear1"
)  # to_qkv + proj_mlp of every single block as one parameter and one GEMM (false)

LINEAR_KEY = "primus_diffusion_precision.linear"
BACKEND_KEY = "primus_diffusion_precision.mxfp6_backend"
FPROP_WEIGHT_KEY = "primus_diffusion_precision.mxfp6_fprop_weight"

#: the module that holds the fused first linear (native's name), in ``proj_mlp``'s slot of the block
LINEAR1 = "linear1"
#: set on every single block the key bound (``fused_single_mlp.enable``): ``(qkv_rows, act_rows)``, the widths of ``linear1``'s q/k/v rows
#: and MLP rows. Read from the instance only (an activation-checkpoint wrapper forwards unknown attributes to the block it wraps).
BLOCK_FLAG = "_primus_flux_fused_linear1"
#: set on the model when the blocks are bound (the resume check and the runtime record read it)
MODEL_FLAG = "_primus_fused_linear1"

#: ``(key, what the key needs it for)``; the message names the first one that is off
REQUIRED_KEYS: Tuple[Tuple[str, str], ...] = (
    (SINGLE_MLP_KEY, "this key replaces the projections inside the single-block forward that key binds"),
    (fused_qkv.KEY, "the attention reads the fused q/k/v projection output in place"),
    (qk.KEY, "the fused q/k norm and RoPE op is what reads the projection output (and adds the qkv bias)"),
)


def option() -> bool:
    return options.flag(KEY, False)


def sizes_of(block: nn.Module) -> Optional[Tuple[int, int]]:
    """``(qkv_rows, act_rows)`` of a bound single block (or its checkpoint wrapper), else ``None``."""
    return vars(getattr(block, "_checkpoint_wrapped_module", block)).get(BLOCK_FLAG)


def is_bound(block: nn.Module) -> bool:
    """Whether ``block`` (a single block, or its checkpoint wrapper) was bound for the key."""
    return bool(sizes_of(block))


# --- setup-time refusals (options only) ---------------------------------------------------------------------------------


def check_options() -> None:
    """Raise ``ValueError`` for a key combination the option values alone rule out (setup, before the model is built, and again by
    the build hook). A key that is off is never checked. LoRA and the parallelism axes are refused by their own setup checks (the
    trainer's lists, :func:`check_model_state`); no sharding is refused here (``linear1`` is one parameter). The A6W6 recipe needs
    ``mxfp6_backend: flydsl_hybrid`` (as ``fused_single_act_pack`` does); the A6W4 forward (``mxfp6_fprop_weight: mxfp4``) has no
    hybrid backend (``primus_diffusion_precision`` refuses it there), so that refusal is for A6W6 only. Under DDP and FSDP2 the
    one-weight layout is covered by CPU tests with a fake Turbo (2 ranks, gloo); no GPU run of this key is in this change.
    """
    if not option():
        return
    for key, why in REQUIRED_KEYS:
        if not options.flag(key, False):
            raise ValueError(f"{KEY} needs {key} ({why}): also turn on {key}, or turn {KEY} off")
    linear = str(options.get(LINEAR_KEY, "bf16") or "bf16").strip().lower()
    if linear != "mxfp6":
        raise ValueError(
            f"{KEY} needs {LINEAR_KEY}: mxfp6 (got {linear}): it is the MXFP6 first linear of the single block (Turbo's "
            f"linear_act_fp6); set {LINEAR_KEY}: mxfp6 or turn {KEY} off"
        )
    a6w4 = str(options.get(FPROP_WEIGHT_KEY, "mxfp6") or "mxfp6").strip().lower() == "mxfp4"
    backend = str(options.get(BACKEND_KEY, "default") or "default").strip().lower()
    if not a6w4 and backend != "flydsl_hybrid":
        raise ValueError(
            f"{KEY} needs {BACKEND_KEY}: flydsl_hybrid (got {backend}): the one-GEMM first linear and the pending activation "
            "that mlp_proj_fp6 takes from it are written for that backend's tilescale layout, as fused_single_act_pack's merged "
            f"kernel is; set {BACKEND_KEY}: flydsl_hybrid or turn {KEY} off (the A6W4 forward, {FPROP_WEIGHT_KEY}: mxfp4, "
            "has no hybrid backend and does not need it)"
        )


# --- build-time checks --------------------------------------------------------------------------------------------------


def check_model_state(model: nn.Module, config: Any) -> None:
    """The refusals of the build hook that no single block shows: LoRA."""
    if lora_active(config):
        raise ValueError(f"{KEY} is not supported with LoRA (primus_diffusion_lora.rank > 0)")


def check_block(where: str, block: nn.Module) -> None:
    """Raise ``ValueError`` unless the single block ``block`` (named ``where``, already checked by ``fused_single_mlp.check_block``)
    has the first linear this key fuses: a fused ``to_qkv`` (``[3 Ko, H]``) read by the Primus q/k norm and RoPE processor, as an MXFP6
    ``Float6Linear`` of ``proj_mlp``'s config, and a whole ``proj_out`` of ``[Ko + F]`` features."""
    attn = block.attn
    if not fused_qkv.is_fused(attn):
        raise ValueError(f"{KEY}: {where}.attn is not fused (needs {fused_qkv.KEY})")
    if not qk.is_enabled(attn) or not isinstance(attn.processor, qk.QKNormRopeAttnProcessor):
        raise ValueError(
            f"{KEY}: {where}.attn does not run the fused q/k norm and RoPE processor (needs {qk.KEY})"
        )
    qkv, proj_mlp, proj_out = attn.to_qkv, block.proj_mlp, block.proj_out
    if type(qkv) is not Float6Linear:
        raise ValueError(
            f"{KEY}: {where}.attn.to_qkv is {type(qkv).__name__}, not an MXFP6 linear: it needs "
            f"{LINEAR_KEY}: mxfp6 on the attention projections too (a group of primus_diffusion_precision.groups in another "
            f"mode is refused)"
        )
    if qkv.config != proj_mlp.config:
        raise ValueError(
            f"{KEY}: {where}'s to_qkv and proj_mlp have different MXFP6 configs; the fused first linear has one config"
        )
    if not qkv.weight.requires_grad:
        raise ValueError(f"{KEY}: {where}.attn.to_qkv is frozen (LoRA / partial fine-tune)")
    if qkv.in_features != proj_mlp.in_features:
        raise ValueError(
            f"{KEY}: {where}'s to_qkv takes {qkv.in_features} features and proj_mlp {proj_mlp.in_features}: one linear "
            "needs one input width"
        )
    if (qkv.bias is None) != (proj_mlp.bias is None):
        raise ValueError(
            f"{KEY}: {where}'s to_qkv and proj_mlp differ in having a bias: the fused linear has a bias or none"
        )
    if (
        qkv.weight.dtype != proj_mlp.weight.dtype
        or qkv.weight.device != proj_mlp.weight.device
        or qkv.weight.requires_grad != proj_mlp.weight.requires_grad
    ):
        raise ValueError(
            f"{KEY}: {where}'s to_qkv and proj_mlp differ in dtype, device or requires_grad: they become one parameter"
        )
    ko = proj_out.in_features - proj_mlp.out_features
    if qkv.out_features != 3 * ko:
        raise ValueError(
            f"{KEY}: {where}.attn.to_qkv makes {qkv.out_features} features but proj_out takes {ko} from the attention: "
            "the projection must be 3 x the attention width"
        )
    for what, width in (
        ("to_qkv", qkv.out_features),
        ("proj_mlp", proj_mlp.out_features),
        ("proj_out", proj_out.in_features),
    ):
        if width % MXFP6_ALIGN:
            raise ValueError(
                f"{KEY}: {where}'s {what} has {width} features; the fused GEMM needs a multiple of {MXFP6_ALIGN}"
            )


# --- the build ----------------------------------------------------------------------------------------------------------


@torch.no_grad()
def fuse_block(block: nn.Module) -> Tuple[int, int]:
    """Replace ``block.proj_mlp`` and ``block.attn.to_qkv`` by ``block.linear1``; returns ``(qkv_rows, act_rows)``. The caller has
    checked the block (:func:`check_block`); this never half-builds (the new linear is built before the block is touched). The new
    ``Float6Linear`` is a copy of ``proj_mlp``'s class and settings holding ``cat([to_qkv.weight, proj_mlp.weight])`` (and the biases),
    in ``proj_mlp``'s slot of the block (the parameter order is "same place, one tensor fewer"); the weights round-trip bitwise.
    """
    attn = block.attn
    qkv, proj_mlp = attn.to_qkv, block.proj_mlp
    weight = torch.cat([qkv.weight.detach(), proj_mlp.weight.detach()], 0)
    bias = None if proj_mlp.bias is None else torch.cat([qkv.bias.detach(), proj_mlp.bias.detach()], 0)
    linear1 = split_proj_out.linear_like(proj_mlp, weight, bias)
    rebuilt: "OrderedDict[str, nn.Module]" = OrderedDict()
    for name, mod in block._modules.items():
        if name == "proj_mlp":
            rebuilt[LINEAR1] = linear1
        else:
            rebuilt[name] = mod
    sizes = (qkv.out_features, proj_mlp.out_features)
    block._modules = rebuilt
    attn._modules = OrderedDict((name, mod) for name, mod in attn._modules.items() if name != "to_qkv")
    setattr(block, BLOCK_FLAG, sizes)
    return sizes


def split_table(model: nn.Module) -> Dict[str, List[Tuple[str, int, int]]]:
    """``{live name: [(stock name, row offset, rows), ...]}`` for the ``linear1`` of every bound single block of ``model`` (names
    without wrapper prefixes, ``.weight`` and ``.bias``): its rows are the stock ``attn.to_q``, ``attn.to_k`` and ``attn.to_v``, then
    ``proj_mlp``. The format of ``fused_qkv.split_table`` (the model's ``export_splits`` merges the two). Empty when nothing is bound.
    """
    from primus.backends.diffusion.diffusers.export.names import clean_name

    table: Dict[str, List[Tuple[str, int, int]]] = {}
    for module_name, block in model.named_modules():
        sizes = vars(block).get(BLOCK_FLAG)
        if not sizes:
            continue
        # clean the whole path: the block itself may be the wrapped module (``....<i>._checkpoint_wrapped_module``)
        base = clean_name(f"{module_name}.")[:-1]
        qkv_rows, act_rows = sizes
        rows = qkv_rows // 3
        for kind in ("weight", "bias"):
            if getattr(block._modules[LINEAR1], kind, None) is None:
                continue
            pieces = [
                (f"{base}.attn.{part}.{kind}", i * rows, rows)
                for i, part in enumerate(fused_qkv.IMAGE_STREAM[1])
            ]
            pieces.append((f"{base}.proj_mlp.{kind}", qkv_rows, act_rows))
            table[f"{base}.{LINEAR1}.{kind}"] = pieces
    return table


# --- the call's arguments -----------------------------------------------------------------------------------------------


def qkv_bias(linear1: nn.Module, qkv_rows: int) -> Optional[torch.Tensor]:
    """The q/k/v bias, the first ``qkv_rows`` of ``linear1.bias``: added by the fused q/k norm and RoPE op (None without a bias)."""
    return None if linear1.bias is None else linear1.bias[:qkv_rows]


def act_bias(linear1: nn.Module, qkv_rows: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """The MLP bias, the rest of ``linear1.bias`` in ``dtype``: ``linear_act_fp6``'s bias argument (the activation's ``[F]`` one; the
    head's columns take no bias there, in either recipe)."""
    return None if linear1.bias is None else linear1.bias[qkv_rows:].to(dtype)
