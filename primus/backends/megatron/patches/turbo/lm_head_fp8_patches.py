###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""PRIMUS_LM_HEAD_FP8=1 (default off): the GPT output layer (lm_head, Megatron ``ColumnParallelLinear``) runs its
fwd / dgrad / wgrad as FP8 GEMMs on the dsv4up Gluon kernel (gfx1250), with the same recipe as the dense layers
(``--fp8_recipe tensorwise`` or ``mxfp8``; PRIMUS_TURBO_TW_DELAYED applies to the activation / output-grad scales).

Megatron builds the lm_head as a plain ``ColumnParallelLinear`` outside the FP8 autocast, so it stays BF16 under
every FP8 recipe (~39 ms/step for GPT-OSS 20B at 32768 tokens: vocab 201216 x hidden 2880). hidden 2880 is not a
multiple of 512, so the GEMMs run zero-padded to K = 3072 inside the quant kernels (Turbo ``gemm_fp8_pad``), with the
split epilogue writing the dgrad and the wgrad (into ``main_grad``, first-write beta 0 under PRIMUS_WGRAD_BETA0)
directly at their true width.

The BF16 path's PRIMUS_LM_HEAD_WGRAD_TORCH shim (apex ``wgrad_gemm_accum_fp16`` -> tuned torch GEMM) is bypassed for
this layer: the FP8 wgrad does not go through ``LinearWithGradAccumulationAndAsyncCommunication``.

Falls back to the BF16 path (per call) for: TP > 1, sequence parallel, deferred embedding wgrad, bias, no FP8 recipe
or a recipe other than tensorwise / mxfp8, no grad (eval), or shapes the padded dsv4up path cannot take.
"""

from __future__ import annotations

import os

import torch

from primus.core.utils.module_utils import log_rank_0

_ENABLED = os.environ.get("PRIMUS_LM_HEAD_FP8", "0").strip().lower() in ("1", "true")
# PRIMUS_LM_HEAD_FP8_RECIPE: "auto" (default) = the dense recipe (tensorwise / mxfp8); "tw" = tensorwise current
# scaling for the lm_head under any FP8 recipe (e.g. inside the MXFP8 recipe, where the 1x32 E8M0 lm_head drifts
# the loss more than tensorwise does).
_RECIPE = os.environ.get("PRIMUS_LM_HEAD_FP8_RECIPE", "auto").strip().lower()
_state = {"logged": False, "fallback_logged": set()}


def _fallback(reason: str) -> None:
    if reason not in _state["fallback_logged"]:
        _state["fallback_logged"].add(reason)
        log_rank_0(f"[Patch:lm_head_fp8] lm_head stays BF16: {reason}")


def _quant_config(layer):
    qc = getattr(layer, "_primus_lm_head_qc", None)
    if qc is None:
        from primus.backends.megatron.core.fp8_utils import get_fp8_quant_config
        from primus_turbo.pytorch.core.low_precision import ScalingGranularity

        from primus.backends.megatron.core.extensions import primus_turbo as pt

        if pt._fp4_mx_mode():  # TE-free Turbo MXFP4 recipe on gfx1250: the lm_head runs FP8 (tw / mxfp8)
            if _RECIPE == "tw":
                cfg, why = pt.PrimusTurboQuantConfig(granularity=ScalingGranularity.TENSORWISE), ""
            else:
                cfg, why = pt._mx_quant_config(), ""
        elif _RECIPE == "tw" and (pt._fp8_mx_mode() or getattr(layer.config, "fp8", None)):
            cfg, why = pt.PrimusTurboQuantConfig(granularity=ScalingGranularity.TENSORWISE), ""
        elif pt._fp8_mx_mode():  # TE-free Turbo MXFP8 recipe on gfx1250 (args.fp8 cleared, PRIMUS_TURBO_FP8_MX=1)
            cfg, why = pt._mx_quant_config(), ""
        elif getattr(layer.config, "fp8", None):
            cfg, why = get_fp8_quant_config(layer.config)
        else:
            cfg, why = None, "config.fp8 is off"
        if cfg is None or not cfg.is_fp8():
            qc = False
            _fallback(f"no Turbo FP8 quant config ({why})")
        elif cfg.data().granularity not in (ScalingGranularity.TENSORWISE, ScalingGranularity.MX_BLOCKWISE):
            qc = False
            _fallback(f"recipe {cfg.data().granularity} (only tensorwise / mxfp8)")
        else:
            qc = cfg.data()
        layer._primus_lm_head_qc = qc
    return qc or None


def _fp8_forward(layer, input_, weight):
    if weight is None:
        weight = layer.weight
    cfg = layer.config
    if (
        weight is None
        or layer.bias is not None
        or layer.sequence_parallel
        or layer.explicit_expert_comm
        or cfg.defer_embedding_wgrad_compute
        or (layer.tp_group is not None and layer.tp_group.size() > 1)
        or input_.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        _fallback("unsupported layer setup (TP/SP/bias/defer/dtype)")
        return None
    qc = _quant_config(layer)
    if qc is None:
        return None
    from primus_turbo.pytorch.ops.gemm_fp8_pad import lm_head_fp8

    fuse = (
        "megatron"
        if layer.gradient_accumulation_fusion
        and hasattr(weight, "main_grad")
        and hasattr(weight, "grad_added_to_main_grad")
        else None
    )
    s = input_.shape
    x = input_.reshape(-1, s[-1])
    if not x.is_contiguous():
        x = x.contiguous()
    out = lm_head_fp8(x, weight, torch.bfloat16, qc, fuse)
    if out is None:
        _fallback(f"shape {tuple(x.shape)} x {tuple(weight.shape)} not on padded dsv4up")
        return None
    if not _state["logged"]:
        _state["logged"] = True
        log_rank_0(
            f"[Patch:lm_head_fp8] lm_head {tuple(weight.shape)} fwd/dgrad/wgrad on padded dsv4up FP8 "
            f"({qc.granularity.name}), wgrad {'-> main_grad' if fuse else 'returned'}"
        )
    return out.view(*s[:-1], out.shape[-1])


def install() -> bool:
    from megatron.core.models.gpt import gpt_model as gm
    from megatron.core.tensor_parallel import layers as mlayers

    cls = mlayers.ColumnParallelLinear
    if getattr(cls.forward, "_primus_lm_head_fp8", False):
        return False
    orig_fwd = cls.forward

    def forward(self, input_, weight=None, runtime_gather_output=None):
        if getattr(self, "_primus_lm_head_fp8", False) and torch.is_grad_enabled():
            out = _fp8_forward(self, input_, weight)
            if out is not None:
                return out, None
        return orig_fwd(self, input_, weight=weight, runtime_gather_output=runtime_gather_output)

    forward._primus_lm_head_fp8 = True
    cls.forward = forward

    orig_init = gm.GPTModel.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        ol = getattr(self, "output_layer", None)
        if ol is not None and isinstance(ol, cls):
            ol._primus_lm_head_fp8 = True
            log_rank_0(f"[Patch:lm_head_fp8] tagged {type(self).__name__}.output_layer ({type(ol).__name__})")
        elif ol is not None:
            log_rank_0(f"[Patch:lm_head_fp8] output_layer is {type(ol).__name__}, not ColumnParallelLinear: BF16")

    gm.GPTModel.__init__ = init
    log_rank_0("[Patch:lm_head_fp8] GPTModel.output_layer -> padded dsv4up FP8 (PRIMUS_LM_HEAD_FP8=1)")
    return True


try:
    from primus.core.patches import PatchContext, register_patch

    @register_patch(
        "megatron.core.tensor_parallel.lm_head_fp8",
        backend="megatron",
        phase="before_train",
        description="GPT lm_head fwd/dgrad/wgrad as padded dsv4up FP8 GEMMs (tensorwise / mxfp8 recipes).",
        condition=lambda ctx: _ENABLED,
        priority=73,
    )
    def patch_lm_head_fp8(ctx: PatchContext) -> None:
        del ctx
        install()

except ImportError:
    pass
