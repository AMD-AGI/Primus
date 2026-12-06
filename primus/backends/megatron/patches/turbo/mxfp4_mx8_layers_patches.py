###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""PRIMUS_MXFP4_MX8_LAYERS="0,31" (or "0+31"; default unset): under the TE-free Turbo MXFP4 recipe on gfx1250
(PRIMUS_TURBO_FP4_MX=1), the dense linears of the listed decoder layers (0-based; negative = from the end) run the
MXFP8 recipe instead of MXFP4. The weights are tagged ``_primus_mx8``; ``_dense_precision_context`` then enters the
MXFP8 state for them, and the fused dense MLP (PRIMUS_TURBO_FUSED_DENSE_MLP) falls back to the per-linear path.
"""

from __future__ import annotations

import os

from primus.core.utils.module_utils import log_rank_0

_LAYERS = os.environ.get("PRIMUS_MXFP4_MX8_LAYERS", "").strip()


def _tag(model) -> int:
    layers = getattr(getattr(model, "decoder", None), "layers", None)
    if layers is None:
        return 0
    n = len(layers)
    idx = {int(i) % n for i in _LAYERS.replace("+", ",").split(",") if i.strip()}
    tagged = 0
    for i in sorted(idx):
        for name, p in layers[i].named_parameters():
            if name.endswith("weight") and p.dim() == 2:
                p._primus_mx8 = True
                tagged += 1
    log_rank_0(f"[Patch:mxfp4_mx8_layers] decoder layers {sorted(idx)} -> MXFP8 ({tagged} weights)")
    return tagged


def install() -> None:
    from megatron.core.models.gpt import gpt_model as gm

    orig_init = gm.GPTModel.__init__
    if getattr(orig_init, "_primus_mx8_layers", False):
        return

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _tag(self)

    init._primus_mx8_layers = True
    gm.GPTModel.__init__ = init


try:
    from primus.core.patches import PatchContext, register_patch

    @register_patch(
        "megatron.mxfp4.mx8_layers",
        backend="megatron",
        phase="before_train",
        description="MXFP4 recipe: listed decoder layers' dense linears on MXFP8 (PRIMUS_MXFP4_MX8_LAYERS).",
        condition=lambda ctx: bool(_LAYERS),
        priority=74,
    )
    def patch_mxfp4_mx8_layers(ctx: PatchContext) -> None:
        del ctx
        install()

except ImportError:
    pass
