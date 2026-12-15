###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch

from primus.backends.megatron.patches.turbo import gg_fp8_gfx942_config_patches as patch

E4M3 = torch.float8_e4m3fnuz
E5M2 = torch.float8_e5m2fnuz


@pytest.mark.parametrize(
    ("N", "K", "a_dtype", "b_dtype", "trans_b", "stride_bk", "expected"),
    [
        (5760, 2944, E4M3, E4M3, True, 1, (256, 256, 64)),
        (2880, 2944, E4M3, E4M3, True, 1, (256, 128, 128)),
        # dgrad (NN): B's K stride is not 1
        (2944, 5760, E4M3, E4M3, False, 2944, None),
        (2880, 2944, E4M3, E4M3, False, 2944, None),
        # hybrid operands, other shapes
        (5760, 2944, E5M2, E4M3, True, 1, None),
        (4096, 4096, E4M3, E4M3, True, 1, None),
    ],
)
def test_forward_tile(N, K, a_dtype, b_dtype, trans_b, stride_bk, expected):
    assert patch.forward_tile(N, K, a_dtype, b_dtype, trans_b, stride_bk) == expected


def test_wrap_fwd_config():
    base = (256, 256, 128, 4, ".ca", ".ca", 2, 32, 304)
    calls = []

    def get_config(*args):
        calls.append(args)
        return base

    wrapped = patch.wrap_fwd_config(get_config)
    common = (torch.bfloat16, E4M3, E4M3, True, 4, 304, 131072, 1, 1)
    assert wrapped(32768, 5760, 2944, *common) == (256, 256, 64, 4, ".ca", ".ca", 2, 32, 304)
    assert wrapped(32768, 2880, 2944, *common) == (256, 128, 128, 4, ".ca", ".ca", 2, 32, 304)
    assert wrapped(32768, 4096, 4096, *common) == base
    assert getattr(wrapped, patch._WRAPPED_ATTR)
    assert len(calls) == 3
