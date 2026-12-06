###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dense SwiGLU MLP on block FP8 with the activation quant fused (gfx1250, PRIMUS_TURBO_FP8_BLOCK=1).

``MLP.forward`` keeps ``linear_fc1`` (norm + dsv4up block-FP8 GEMM) and replaces SwiGLU + ``linear_fc2`` with
Primus-Turbo ``swiglu_fc2_fp8blk``: the SwiGLU forward writes the FP8 copies of the activation directly, and its
backward writes the FP8 copies of the fc1 output gradient that the fc1 backward consumes (no bf16 activation,
no bf16 dL1, no concat, no separate quant kernels). PRIMUS_DENSE_SWIGLU_FP8BLK=0 turns it off.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.mlp.dense_swiglu_fp8blk"
_logged = {"on": False}


def _enabled() -> bool:
    return (
        os.environ.get("PRIMUS_DENSE_SWIGLU_FP8BLK", "1") != "0"
        and os.environ.get("PRIMUS_TURBO_FP8_BLOCK", "0").strip().lower() in ("1", "true")
    )


def _eligible(mlp) -> bool:
    cfg = mlp.config
    return (
        getattr(cfg, "gated_linear_unit", False)
        and mlp.activation_func == F.silu
        and not getattr(cfg, "add_bias_linear", False)
        and not getattr(cfg, "use_te_activation_func", False)
        and getattr(cfg, "activation_func_clamp_value", None) is None
        and not getattr(cfg, "glu_linear_offset", 0.0)
    )


def _run_pre_hooks(module, args):
    for hook in module._forward_pre_hooks.values():
        res = hook(module, args)
        if res is not None:
            args = res if isinstance(res, tuple) else (res,)


def _install() -> None:
    from megatron.core.transformer.mlp import MLP

    if is_patched(MLP, _PATCH_KEY):
        return
    orig_forward = MLP.forward

    def _forward(self, hidden_states, per_token_scale=None, **kwargs):
        # kwargs: padding_mask (MoE routing only), unused by a dense MLP
        if per_token_scale is not None or set(kwargs) - {"padding_mask"} or not _eligible(self):
            return orig_forward(self, hidden_states, per_token_scale, **kwargs)
        from primus_turbo.pytorch.ops import dense_swiglu_fp8blk as ds

        from primus.backends.megatron.core.extensions.primus_turbo import (
            _block_fp8_precision,
            _fuse_wgrad_accum_pattern,
        )

        fc2 = self.linear_fc2
        w2 = fc2._parameters["weight"]
        fc1_out, fc1_bias = self.linear_fc1(hidden_states)
        l1 = fc1_out.reshape(-1, fc1_out.shape[-1])
        if fc1_bias is not None or not ds.usable(l1, w2):
            # the unfused tail of MLP.forward
            from megatron.core.fusions.fused_bias_swiglu import bias_swiglu_impl

            act = bias_swiglu_impl(fc1_out, fc1_bias, self.config.activation_func_fp8_input_store, False)
            return fc2(act)
        _run_pre_hooks(fc2, (fc1_out,))
        with _block_fp8_precision():
            fuse = _fuse_wgrad_accum_pattern(fc2.config, w2)
        out = ds.swiglu_fc2_fp8blk(l1, w2, fuse)
        if not _logged["on"]:
            _logged["on"] = True
            log_rank_0(f"[Patch:{_PATCH_KEY}] fused SwiGLU+FP8 quant MLP tail on: l1 {tuple(l1.shape)}, w2 {tuple(w2.shape)}")
        return out.view(*fc1_out.shape[:-1], out.shape[-1]), None

    MLP.forward = _forward
    mark_patched(MLP, _PATCH_KEY)
    log_rank_0(f"[Patch:{_PATCH_KEY}] MLP.forward: SwiGLU + linear_fc2 -> primus_turbo swiglu_fc2_fp8blk")


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Dense SwiGLU MLP tail on dsv4up block FP8 with the activation / dL1 quant fused into SwiGLU.",
    priority=61,
    condition=lambda ctx: _enabled() and bool(getattr(get_args(ctx), "use_turbo_gemm", False)),
)
def patch_dense_swiglu_fp8blk(ctx: PatchContext) -> None:
    del ctx
    _install()
