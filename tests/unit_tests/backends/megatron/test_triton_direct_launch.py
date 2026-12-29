###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``direct_launch``: the compiled kernel Triton picks for a call, launched without Triton's binder; a new
specialization (alignment, an int of 1 or a multiple of 16, a constexpr) goes through Triton first, and calls it
cannot key keep Triton's path."""

import pytest
import torch

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

from primus.backends.megatron.core.extensions._triton.direct_launch import (  # noqa: E402
    direct_launch,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@direct_launch
@triton.jit
def _axpy_kernel(X, Y, OUT, n, a, BLOCK: tl.constexpr, SQUARE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + offs, mask=m).to(tl.float32)
    if SQUARE:
        x = x * x
    tl.store(OUT + offs, (a * x + tl.load(Y + offs, mask=m).to(tl.float32)).to(OUT.dtype.element_ty), mask=m)


def _launch(kernel, x, y, n, a=0.5, square=False):
    out = torch.empty_like(y)
    kernel[(triton.cdiv(n, 256),)](x, y, out, n, a, BLOCK=256, SQUARE=square)
    return out


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_same_as_triton(dtype):
    base = torch.randn(4098, device="cuda").to(dtype)
    y = torch.randn(4097, device="cuda").to(dtype)
    _axpy_kernel._cache.clear()
    for n in (1, 16, 4096, 4097, 17, 1, 4096):
        for off in (0, 1):  # a 2- / 4-byte offset: no 16-byte alignment, another specialization
            x = base[off : off + n]
            for square in (False, True):
                want = _launch(_axpy_kernel.fn, x, y[:n], n, 0.25, square)
                for _ in range(2):  # the first call of a specialization fills the cache
                    assert torch.equal(_launch(_axpy_kernel, x, y[:n], n, 0.25, square), want)
    kernels = {id(entry[0]) for entry in _axpy_kernel._cache.values() if entry}
    assert len(kernels) > 4


@direct_launch
@triton.jit
def _copy_kernel(X, OUT, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(OUT + offs, tl.load(X + offs, mask=offs < n), mask=offs < n)


@needs_gpu
def test_unkeyed_calls_take_triton_path():
    x, y = torch.randn(64, device="cuda"), torch.randn(64, device="cuda")
    _axpy_kernel._cache.clear()
    out = torch.empty_like(y)
    # a constexpr by position, a callable grid
    _axpy_kernel[(1,)](x, y, out, 64, 0.5, 256, False)
    assert torch.equal(out, _launch(_axpy_kernel.fn, x, y, 64))
    out.zero_()
    _axpy_kernel[lambda meta: (1,)](x, y, out, 64, 0.5, BLOCK=256, SQUARE=False)
    assert torch.equal(out, _launch(_axpy_kernel.fn, x, y, 64))
    assert not _axpy_kernel._cache
    # a runtime argument by keyword: every later call of the kernel takes Triton's path
    for _ in range(2):
        out.zero_()
        _copy_kernel[(1,)](x, out, n=64, BLOCK=64)
        assert torch.equal(out, x)
    assert _copy_kernel._n_runtime == -1
