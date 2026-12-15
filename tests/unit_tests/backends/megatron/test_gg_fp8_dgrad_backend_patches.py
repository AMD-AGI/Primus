###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch

from primus.backends.megatron.core.extensions import turbo_fp8_dgrad_hipblaslt as hb
from primus.backends.megatron.patches.turbo import gg_fp8_dgrad_backend_patches as patch

TW = 1
fp8 = torch.float8_e4m3fn


def _t(*shape, dtype=fp8):
    return torch.empty(*shape, dtype=dtype)


@pytest.mark.parametrize(
    ("a", "trans_b", "granularity", "n_out", "extra", "expected"),
    [
        (_t(10, 5760), False, TW, 2880, {}, True),  # fc1 dgrad
        (_t(10, 2944), False, TW, 2880, {}, False),  # fc2 dgrad: kept on Triton
        (_t(10, 5760), True, TW, 2880, {}, False),  # forward
        (_t(10, 5760), False, 2, 2880, {}, False),  # other granularity
        (_t(10, 5760, dtype=torch.bfloat16), False, TW, 2880, {}, False),
        (_t(10, 5760), False, TW, 2880, {"group_offs_out": object()}, False),
    ],
)
def test_takes_call(a, trans_b, granularity, n_out, extra, expected):
    b = _t(4, 5760, 2944)
    assert patch.takes_call(a, b, False, trans_b, granularity, TW, n_out, extra) == expected


def test_wrap_impl_routes():
    calls = []

    def turbo(*args, **kwargs):
        calls.append("turbo")
        return "turbo"

    def dgrad(a, b, sa, sb, lens, n_out, out_dtype):
        calls.append(("hipblaslt", n_out))
        return "hipblaslt"

    wrapped = patch.wrap_impl(turbo, dgrad, TW)
    b = _t(4, 5760, 2944)
    args = ("sa", "sb", "lens", "offs")
    assert (
        wrapped(_t(10, 5760), b, *args, False, False, torch.bfloat16, TW, None, 0, n_real=2880) == "hipblaslt"
    )
    assert calls[-1] == ("hipblaslt", 2880)
    assert (
        wrapped(_t(10, 2944), _t(4, 5760, 2944), *args, False, True, torch.bfloat16, TW, None, 0) == "turbo"
    )
    assert getattr(wrapped, patch._WRAPPED_ATTR)


def test_transposed_weight_cache():
    hb._WT_CACHE.clear()
    w = torch.randn(2, 6, 5)
    wt = hb.transposed_weight(w, 4)
    assert wt.shape == (2, 4, 6) and wt.is_contiguous()
    assert torch.equal(wt, w[:, :, :4].transpose(1, 2))
    assert hb.transposed_weight(w, 4) is wt
    w.add_(1)  # an optimizer step bumps the version
    wt2 = hb.transposed_weight(w, 4)
    assert wt2 is not wt and torch.equal(wt2, w[:, :, :4].transpose(1, 2))
    del w
    assert not hb._WT_CACHE
