###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250-only gate of the FP32-weight router kernels (``router_gemm.*_fp32_weight``), on the CPU: the
architecture and the shapes ``supported_fp32_weight`` takes, and the kernels' own refusal elsewhere."""

import pytest
import torch

pytest.importorskip("triton")

from primus.backends.megatron.core.extensions._triton import router_gemm  # noqa: E402


class _Fake:
    """What ``supported_fp32_weight`` reads of a tensor, with no GPU behind it."""

    def __init__(self, shape, dtype, cuda=True, contiguous=True):
        self.shape, self.dtype, self.is_cuda, self._contiguous = tuple(shape), dtype, cuda, contiguous

    def is_contiguous(self):
        return self._contiguous

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


def _x(tokens=64, hidden=2048, **kw):
    return _Fake((tokens, hidden), torch.bfloat16, **kw)


def _w(experts=64, hidden=2048, dtype=torch.float32, **kw):
    return _Fake((experts, hidden), dtype, **kw)


@pytest.fixture
def gfx1250(monkeypatch):
    monkeypatch.setattr(router_gemm, "is_gfx1250", lambda: True)


@pytest.fixture
def other_gpu(monkeypatch):
    monkeypatch.setattr(router_gemm, "is_gfx1250", lambda: False)


def test_taken_on_gfx1250(gfx1250):
    for experts in (16, 64, 256):
        assert router_gemm.supported_fp32_weight(_x(), _w(experts), None)
    assert router_gemm.supported_fp32_weight(_x(hidden=4096), _w(hidden=4096), None)


def test_refused_off_gfx1250(other_gpu):
    for experts in (16, 64, 256):
        assert not router_gemm.supported_fp32_weight(_x(), _w(experts), None)


@pytest.mark.parametrize(
    "x, w, bias",
    [
        (_x(), _w(dtype=torch.bfloat16), None),  # the BF16 kernels' case
        (_Fake((64, 2048), torch.float32), _w(), None),
        (_x(), _w(), object()),
        (_x(cuda=False), _w(), None),
        (_x(), _w(cuda=False), None),
        (_x(), _w(contiguous=False), None),
        (_x(hidden=2048), _w(hidden=4096), None),
        (_x(hidden=2000), _w(hidden=2000), None),  # hidden % 256
        (_x(), _w(experts=48), None),  # not a power of two
        (_x(), _w(experts=8), None),
        (_x(), _w(experts=512), None),
        (_x(tokens=2**20), _w(), None),  # 2**31 elements
    ],
)
def test_shapes_refused_on_gfx1250(gfx1250, x, w, bias):
    assert not router_gemm.supported_fp32_weight(x, w, bias)


def test_kernels_refuse_to_launch_off_gfx1250(other_gpu):
    with pytest.raises(AssertionError, match="gfx1250 only"):
        router_gemm.forward_fp32_weight(_x(), _Fake((3, 64, 2048), torch.bfloat16))
    with pytest.raises(AssertionError, match="gfx1250 only"):
        router_gemm.backward_fp32_weight(
            _Fake((64, 64), torch.float32), _x(), _Fake((3, 64, 2048), torch.bfloat16)
        )
