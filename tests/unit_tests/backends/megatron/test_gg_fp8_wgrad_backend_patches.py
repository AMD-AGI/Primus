###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus.backends.megatron.patches.turbo import gg_fp8_wgrad_backend_patches as patch

TW = 1


@pytest.mark.parametrize(
    ("trans_a", "trans_b", "trans_c", "granularity", "accum", "expected"),
    [
        (True, False, True, TW, False, True),
        (True, False, True, TW, True, False),  # beta=1 keeps Turbo's backend
        (True, False, True, 2, False, False),  # other granularity
        (True, False, False, TW, False, False),
        (False, False, True, TW, False, False),
    ],
)
def test_takes_call(trans_a, trans_b, trans_c, granularity, accum, expected):
    assert patch.takes_call(trans_a, trans_b, trans_c, granularity, accum, TW) == expected


class _T:
    def __init__(self, *shape):
        self.shape = shape


def test_wrap_variable_k_routes():
    calls = []

    def turbo(*args, **kwargs):
        calls.append(("turbo", args, kwargs))
        return "turbo"

    def wgrad(go, a, go_s, a_s, lens, offs, rows, cols, out_dtype):
        calls.append(("hipblaslt", go, a, go_s, a_s, rows, cols))
        return "hipblaslt"

    wrapped = patch.wrap_variable_k(turbo, wgrad, TW)
    a, go = _T(100, 2944), _T(100, 5760)
    common = dict(
        trans_a=True,
        trans_b=False,
        trans_c=True,
        out_dtype="bf16",
        granularity=TW,
        num_cu=None,
        default_backend=0,
    )
    assert wrapped(a, go, "sa", "sg", "lens", "offs", **common, n_real=2880) == "hipblaslt"
    assert calls[-1] == ("hipblaslt", go, a, "sg", "sa", 5760, 2880)
    assert wrapped(a, go, "sa", "sg", "lens", "offs", **common, inplace_add_to_out=True, out="mg") == "turbo"
    assert calls[-1][2]["out"] == "mg" and calls[-1][2]["inplace_add_to_out"]
    assert getattr(wrapped, patch._WRAPPED_ATTR)
