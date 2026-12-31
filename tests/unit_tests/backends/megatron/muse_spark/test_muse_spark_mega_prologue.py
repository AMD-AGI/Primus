###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Muse Spark Mega MoE launches the MXFP8 stage1's dispatch prologue ahead only with a Primus-Turbo whose
MXFP8 stage1 takes one."""

import sys
import types

import pytest

from primus.backends.megatron.core.transformer.muse_spark import moe


@pytest.mark.parametrize("takes", [True, False])
def test_mxfp8_stage1_prologue_detected_from_the_signature(monkeypatch, takes):
    mod = types.ModuleType("primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8")
    if takes:

        def stage1(
            x,
            topk_idx,
            topk_weights,
            w1,
            group,
            fuse_wgrad_accum_pattern=None,
            *,
            activation=None,
            prologue=None,
        ):
            pass

    else:

        def stage1(x, topk_idx, topk_weights, w1, group, fuse_wgrad_accum_pattern=None, *, activation=None):
            pass

    mod.fused_mega_moe_fp8_stage1 = stage1
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    moe._mega_fp8_stage1_takes_prologue.cache_clear()
    try:
        assert moe._mega_fp8_stage1_takes_prologue() is takes
    finally:
        moe._mega_fp8_stage1_takes_prologue.cache_clear()
