###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP32-weight router GEMMs (``router_gemm.*_fp32_weight``, Muse Spark's ``muse_spark_router_bf16x3_gemm``):
the FP32 weight and dlogits as three BF16 pieces on the BF16 matrix cores, against FP64 and the FP32 GEMM.
gfx1250 only; elsewhere the router keeps the FP32 GEMM."""

from types import SimpleNamespace

import pytest
import torch

from primus.core.utils.gpu_arch import is_gfx1250

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

needs_gfx1250 = pytest.mark.skipif(not is_gfx1250(), reason="the FP32-weight kernels serve gfx1250 only")


def _rel(a, b):
    return float((a.double() - b).abs().max() / b.abs().max())


def _inputs(tokens, hidden, experts, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, hidden, device="cuda", generator=gen).bfloat16()
    w = torch.randn(experts, hidden, device="cuda", generator=gen) * hidden**-0.5
    g = torch.randn(tokens, experts, device="cuda", generator=gen) * 1e-4
    return x, w, g


def test_split3_is_exact():
    from primus.backends.megatron.core.extensions._triton import router_gemm

    w = torch.randn(64, 8192, device="cuda") * torch.exp2(
        torch.randint(-20, 20, (64, 8192), device="cuda").float()
    )
    p = router_gemm.split3(w)
    assert p.dtype == torch.bfloat16 and p.shape == (3, 64, 8192)
    assert torch.equal(p[0].float() + p[1].float() + p[2].float(), w)


@needs_gfx1250
@pytest.mark.parametrize("tokens, hidden, experts", [(4096, 8192, 64), (1000, 2048, 16), (777, 4096, 256)])
def test_fp32_weight_kernels_against_fp64(tokens, hidden, experts):
    from primus.backends.megatron.core.extensions._triton import router_gemm

    x, w, g = _inputs(tokens, hidden, experts)
    assert router_gemm.supported_fp32_weight(x, w, None)
    p = router_gemm.split3(w)
    out = router_gemm.forward_fp32_weight(x, p)
    ref = x.double() @ w.double().t()
    # as accurate as the FP32 GEMM (a BF16 weight would be ~1e-3)
    assert _rel(out, ref) <= 4 * max(_rel(x.float() @ w.t(), ref), 1e-7)
    dx, dw = router_gemm.backward_fp32_weight(g, x, p)
    dx_ref, dw_ref = g.double() @ w.double(), g.double().t() @ x.double()
    assert dx.dtype == torch.bfloat16 and dw.dtype == torch.float32
    assert (
        _rel(dx, dx_ref) <= 1.2 * _rel(dx_ref.bfloat16(), dx_ref) + 1e-6
    )  # the BF16 output rounding dominates
    assert _rel(dw, dw_ref) <= 4 * max(_rel(g.t() @ x.float(), dw_ref), 1e-7)


@needs_gfx1250
@pytest.mark.parametrize("tokens", [4096, 777])
def test_tiled_forward_is_bitwise_one_tile_of_all_experts(monkeypatch, tokens):
    # the expert-tiled forward (256 experts) sums every logit's k-steps in the order of one tile of all experts
    from primus.backends.megatron.core.extensions._triton import router_gemm

    x, w, _ = _inputs(tokens, 8192, 256, seed=2)
    p = router_gemm.split3(w)
    assert router_gemm._fwd_w3_tile(8192, 256)[1] < 256
    tiled = router_gemm.forward_fp32_weight(x, p)
    monkeypatch.setattr(router_gemm, "_FWD_W3_TILES", {})
    assert router_gemm._fwd_w3_tile(8192, 256)[:2] == (router_gemm._FWD_BLOCK_M, 256)
    one_tile = router_gemm.forward_fp32_weight(x, p)
    assert torch.equal(tiled.view(torch.int32), one_tile.view(torch.int32))


@needs_gfx1250
@pytest.mark.parametrize("tokens", [4096, 777])
def test_tiled_backward_is_bitwise_the_default(monkeypatch, tokens):
    # dX's loop over the experts and the dW partials' tile (256 experts) change no sum: dX sums each term over all
    # experts in order, and dW's row block and splits fix its sums
    from primus.backends.megatron.core.extensions._triton import router_gemm

    x, w, g = _inputs(tokens, 8192, 256, seed=3)
    p = router_gemm.split3(w)
    dev = torch.cuda.current_device()
    assert router_gemm._dx_w2_tile(256, dev)[2] < 256
    assert router_gemm._dw_g3_tile(256)[:2] != (256, router_gemm._dw_config(256)[1])
    dx, dw = router_gemm.backward_fp32_weight(g, x, p)
    main = torch.full_like(w, 0.5)
    router_gemm.backward_fp32_weight(g, x, p, main_grad=main)
    monkeypatch.setattr(router_gemm, "_DX_W2_TILES", {})
    monkeypatch.setattr(router_gemm, "_DW_G3_TILES", {})
    assert router_gemm._dx_w2_tile(256, dev)[2] == 256
    assert router_gemm._dw_g3_tile(256)[:2] == (256, router_gemm._dw_config(256)[1])
    dx0, dw0 = router_gemm.backward_fp32_weight(g, x, p)
    main0 = torch.full_like(w, 0.5)
    router_gemm.backward_fp32_weight(g, x, p, main_grad=main0)
    assert torch.equal(dx.view(torch.int16), dx0.view(torch.int16))
    assert torch.equal(dw.view(torch.int32), dw0.view(torch.int32))
    assert torch.equal(main.view(torch.int32), main0.view(torch.int32))


@needs_gfx1250
def test_fp32_weight_kernels_are_deterministic_and_accumulate():
    from primus.backends.megatron.core.extensions._triton import router_gemm

    x, w, g = _inputs(4096, 8192, 64, seed=1)
    p = router_gemm.split3(w)
    assert torch.equal(router_gemm.forward_fp32_weight(x, p), router_gemm.forward_fp32_weight(x, p))
    dx, dw = router_gemm.backward_fp32_weight(g, x, p)
    dx2, dw2 = router_gemm.backward_fp32_weight(g, x, p)
    assert torch.equal(dx, dx2) and torch.equal(dw, dw2)
    main = torch.full_like(w, 0.5)
    dx3, none = router_gemm.backward_fp32_weight(g, x, p, main_grad=main)
    assert none is None and torch.equal(dx3, dx)
    assert torch.equal(main, dw + 0.5)


@needs_gfx1250
def test_supported_fp32_weight():
    from primus.backends.megatron.core.extensions._triton import router_gemm

    x, w, _ = _inputs(64, 2048, 64)
    assert router_gemm.supported_fp32_weight(x, w, None)
    assert not router_gemm.supported_fp32_weight(x, w.bfloat16(), None)  # the BF16 kernels' case
    assert not router_gemm.supported_fp32_weight(x.float(), w, None)
    assert not router_gemm.supported_fp32_weight(x, w, torch.zeros(64, device="cuda"))
    assert not router_gemm.supported_fp32_weight(x[:, :2000], w[:, :2000].contiguous(), None)  # hidden % 256
    assert not router_gemm.supported_fp32_weight(x, w[:48].contiguous(), None)  # not a power of two


def _router(flag, experts=64, hidden=2048):
    from primus.backends.megatron.core.transformer.muse_spark.moe import (
        MuseSparkTopKRouter,
    )

    r = MuseSparkTopKRouter.__new__(MuseSparkTopKRouter)
    torch.nn.Module.__init__(r)
    r.config = SimpleNamespace(moe_router_dtype="fp32", muse_spark_router_bf16x3_gemm=flag)
    r.output_multiplier = 0.25
    r.weight = torch.nn.Parameter(torch.randn(experts, hidden, device="cuda") * hidden**-0.5)
    r.bias = None
    return r


@needs_gfx1250
def test_muse_router_gating_on_the_bf16x3_kernels():
    # Against FP64, not the FP32 GEMM: an earlier test in the worker may leave TF32 (XF32 on gfx942) on.
    fast = _router(True)
    x = torch.randn(2, 512, 2048, device="cuda").bfloat16()
    xa, xb = x.double().requires_grad_(), x.clone().requires_grad_()
    w64 = fast.weight.detach().double().requires_grad_()
    want, got = torch.nn.functional.linear(xa, w64) * 0.25, fast.gating(xb)
    assert got.shape == want.shape and got.dtype == torch.float32
    assert _rel(got, want.detach()) <= 1e-5
    g = torch.randn_like(got) * 1e-3
    want.backward(g.double())
    got.backward(g)
    assert _rel(xb.grad, xa.grad) <= 1e-2  # bf16 dX: an ulp here and there
    assert _rel(fast.weight.grad, w64.grad) <= 1e-5


@needs_gfx1250
def test_muse_router_adds_dw_into_main_grad():
    r = _router(True)
    r.weight.main_grad = torch.zeros_like(r.weight)
    r.weight.grad_added_to_main_grad = False
    x = torch.randn(512, 2048, device="cuda").bfloat16().requires_grad_()
    r.gating(x).sum().backward()
    assert r.weight.grad_added_to_main_grad is True and torch.count_nonzero(r.weight.main_grad) > 0


@needs_gfx1250
def test_muse_router_keeps_the_fp32_gemm_for_shapes_the_kernels_do_not_take():
    r = _router(True, experts=48)
    x = torch.randn(64, 2048, device="cuda").bfloat16()
    want = torch.nn.functional.linear(x.float(), r.weight) * 0.25
    assert torch.equal(r.gating(x), want)


@pytest.mark.skipif(is_gfx1250(), reason="checks the other GPUs")
def test_muse_router_keeps_the_fp32_gemm_off_gfx1250():
    from primus.backends.megatron.core.extensions._triton import router_gemm

    r = _router(True)
    x = torch.randn(64, 2048, device="cuda").bfloat16()
    assert not router_gemm.supported_fp32_weight(x, r.weight, None)
    want = torch.nn.functional.linear(x.float(), r.weight) * 0.25
    assert torch.equal(r.gating(x), want)
