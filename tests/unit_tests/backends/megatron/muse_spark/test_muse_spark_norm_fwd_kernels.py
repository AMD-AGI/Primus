###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Primus's Triton forwards of the Muse Spark norm regions (``norm_fwd_kernels.py``) against the eager formulas of
``compiled_norms.py`` and an fp64 reference with the same roundings: the error must not exceed the eager formula's
(in bf16 ulps of the reference; of the terms' magnitude for the gated residual sum, which cancels), and repeated calls
must be bitwise identical. The kernels run on any GPU with Triton; Primus uses them on gfx1250 only.
"""

import pytest
import torch

from primus.backends.megatron.core.transformer.muse_spark import compiled_norms as cn

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _kernels():
    pytest.importorskip("triton")
    from primus.backends.megatron.core.transformer.muse_spark import norm_fwd_kernels

    return norm_fwd_kernels


def _r16(t):
    return t.to(torch.bfloat16).double()


def _ulps(out, ref, mag=None):
    mag = ref.abs() if mag is None else mag
    ulp = torch.exp2(torch.floor(torch.log2(mag.clamp_min(1e-30))) - 7)
    e = (out.double() - ref).abs() / ulp
    return float(e.max()), float(e.mean())


def _not_worse(got, eager, ref, mag=None):
    g_max, g_mean = _ulps(got, ref, mag)
    e_max, e_mean = _ulps(eager, ref, mag)
    assert g_mean <= e_mean * 1.02 + 1e-3, (g_mean, e_mean)
    assert g_max <= e_max + 0.1, (g_max, e_max)


@needs_gpu
@pytest.mark.parametrize("shape", [(4, 300, 1024), (256, 8192), (100, 4096), (1, 2048)])
def test_centered_norm_fwd(shape):
    k = _kernels()
    gen = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn(*shape, device="cuda", generator=gen) * 2).bfloat16()
    w = (torch.randn(shape[-1], device="cuda", generator=gen) * 0.1).bfloat16()
    gain = (1.0 + w).float()
    got, got_gain = k.centered_norm_fwd(x, w, 1e-5)
    assert got.shape == x.shape and got.dtype == x.dtype
    assert torch.equal(got_gain, gain)
    assert torch.equal(got, k.centered_norm_fwd(x, w, 1e-5)[0])
    x64 = x.double()
    ref = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + 1e-5) * gain.double()
    _not_worse(got, cn.centered_norm_math(x, gain, 1e-5), ref)


@needs_gpu
@pytest.mark.parametrize("rows, h", [(600, 1024), (256, 8192), (3, 8192), (1, 4096)])
@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("gate_init", [-0.9, 3.0])  # 3.0: the alpha clamp at 1e-3 is active in most columns
def test_gated_residual_fwd(rows, h, with_post, gate_init):
    k = _kernels()
    gen = torch.Generator(device="cuda").manual_seed(2)
    branch = (torch.randn(rows, h, device="cuda", generator=gen) * 3).bfloat16()
    residual = (torch.randn(rows, h, device="cuda", generator=gen) * 10).bfloat16()
    gate = gate_init + 0.3 * torch.randn(h, device="cuda", generator=gen)  # fp32, as the module keeps it
    pw = (torch.randn(h, device="cuda", generator=gen) * 0.1).bfloat16() if with_post else None
    pg = (1.0 + pw).float() if with_post else None
    got, got_pg = k.gated_residual_fwd(branch, residual, gate, pw, 0.3, 1e-8)
    assert got.shape == residual.shape and got.dtype == residual.dtype
    assert (got_pg is None) if pg is None else torch.equal(got_pg, pg)
    assert torch.equal(got, k.gated_residual_fwd(branch, residual, gate, pw, 0.3, 1e-8)[0])
    u = branch.double() if pg is None else _r16(branch.double() * pg.double())
    post = _r16(u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + 1e-8))
    wt = gate.double() / 0.3
    beta = torch.sigmoid(wt)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-wt) * (1.0 + beta), min=1e-3))
    a, b = alpha * residual.double(), beta * post
    _not_worse(got, cn.gated_residual_math(branch, residual, gate, pg, 0.3, 1e-8), a + b, a.abs() + b.abs())


@needs_gpu
@pytest.mark.parametrize("tokens, heads, head_dim", [(512, 128, 64), (300, 16, 128), (64, 8, 64)])
def test_o_norm_gate_forward_and_backward(tokens, heads, head_dim):
    k = _kernels()
    gen = torch.Generator(device="cuda").manual_seed(3)
    x = (torch.randn(tokens, 1, heads * head_dim, device="cuda", generator=gen) * 2).bfloat16()
    gate = (torch.randn(tokens, 1, heads, head_dim, device="cuda", generator=gen) * 2).bfloat16()
    go = torch.randn(tokens, 1, heads * head_dim, device="cuda", generator=gen).bfloat16()

    def run(fn):
        xx, gg = x.clone().requires_grad_(), gate.clone().requires_grad_()
        out = fn(xx, gg, head_dim, 1e-5)
        out.backward(go)
        return out.detach(), xx.grad, gg.grad

    got = run(k.o_norm_gate)
    assert all(torch.equal(a, b) for a, b in zip(got, run(k.o_norm_gate)))
    eager = run(cn.o_norm_gate_math)
    assert got[2].shape == gate.shape
    # fp64 reference with the eager roundings (the head norm output and the two bf16 gradients rounded)
    xs = x.double().view(tokens, 1, heads, head_dim)
    r = torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + 1e-5)
    n = xs * r
    y = _r16(n)
    s = torch.sigmoid(gate.double())
    g = go.double().view(xs.shape)
    dy = _r16(g * s)
    m = (dy * n).mean(-1, keepdim=True)
    dx = r * (dy - n * m)
    dg = g * y * (1 - s) * s
    _not_worse(got[0], eager[0], (y * s).view(x.shape))
    _not_worse(got[1], eager[1], dx.view(x.shape), (r * (dy.abs() + (n * m).abs())).view(x.shape))
    _not_worse(got[2], eager[2], dg)


@needs_gpu
@pytest.mark.parametrize("groups, per_group, head_dim", [(8, 8, 128), (4, 2, 64)])
def test_o_norm_gate_reads_the_gate_slice_of_a_packed_qkv(groups, per_group, head_dim):
    """The gate as the fused QKV split returns it (a [S, B, groups, per_group * head_dim] view of the packed QKV):
    read in place, bitwise the results and gradients of a contiguous gate."""
    k = _kernels()
    gen = torch.Generator(device="cuda").manual_seed(4)
    tokens, w = 96, per_group * head_dim
    x = (torch.randn(tokens, 1, groups * w, device="cuda", generator=gen) * 2).bfloat16()
    packed = (
        torch.randn(tokens, 1, groups, 2 * w + 2 * head_dim, device="cuda", generator=gen) * 2
    ).bfloat16()
    go = torch.randn(tokens, 1, groups * w, device="cuda", generator=gen).bfloat16()

    def run(view):
        xx, pp = x.clone().requires_grad_(), packed.clone().requires_grad_()
        gate = pp[..., w : 2 * w]
        if not view:
            gate = gate.reshape(tokens, 1, -1, head_dim)
        out = k.o_norm_gate(xx, gate, head_dim, 1e-5)
        out.backward(go)
        return out.detach(), xx.grad, pp.grad

    for a, b in zip(run(False), run(True)):
        assert torch.equal(a, b)


@needs_gpu
def test_takes(monkeypatch):
    k = _kernels()
    monkeypatch.setattr(k, "_enabled", lambda: True)
    x = torch.empty(16, 8192, device="cuda", dtype=torch.bfloat16)
    assert k.takes(x)
    assert not k.takes(x.float())
    assert not k.takes(torch.empty(16, 3000, device="cuda", dtype=torch.bfloat16))  # not a power of two
    assert not k.takes(
        torch.empty(16, 32768, device="cuda", dtype=torch.bfloat16)
    )  # wider than a row in registers
    g = torch.empty(16, 128, 64, device="cuda", dtype=torch.bfloat16)
    assert k.takes_o_norm_gate(x, g, 64)
    assert not k.takes_o_norm_gate(x, g, 48)
    assert not k.takes_o_norm_gate(x, g.float(), 64)
    monkeypatch.setattr(k, "_enabled", lambda: False)
    assert not k.takes(x) and not k.takes_o_norm_gate(x, g, 64)


def _mx(k):
    """Primus-Turbo's gfx1250 MXFP8 quantizer with the fused o_norm gate, or skip."""
    from primus.core.utils.gpu_arch import is_gfx1250

    q = k._mx_quantizer()
    if q is None or not is_gfx1250():
        pytest.skip("needs gfx1250 and a Primus-Turbo with the fused o_norm gate")
    return q


@needs_gpu
@pytest.mark.parametrize(
    "tokens, groups, per_group, packed", [(2048, 16, 8, True), (168, 4, 8, True), (256, 8, 4, False)]
)
def test_o_norm_gate_mx_writes_the_bytes_of_the_separate_quantization(tokens, groups, per_group, packed):
    """``o_norm_gate_mx``'s copies are ``quant_mxfp8`` of ``o_norm_gate``'s output: the same bytes, shapes, strides
    and allocations (the GEMM reads past an operand's end into its allocation), with the gate read from a packed QKV
    or contiguous; its gradients are ``o_norm_gate``'s."""
    k = _kernels()
    q = _mx(k)
    gen = torch.Generator(device="cuda").manual_seed(5)
    w = per_group * 64
    x = (torch.randn(tokens, 2, groups * w, device="cuda", generator=gen) * 2).bfloat16()
    qkv = (torch.randn(tokens, 2, groups, 2 * w + 128, device="cuda", generator=gen) * 3).bfloat16()
    qkv[..., w : w + 7] = -95.0
    x[:3] = 0
    go = torch.randn(tokens, 2, groups * w, device="cuda", generator=gen).bfloat16()

    def gate_of(pp):
        g = pp[..., w : 2 * w]
        return g if packed else g.reshape(tokens, 2, -1, 64)

    assert k.takes_o_norm_gate_mx(x, gate_of(qkv), 64)

    def run(fn):
        xx, pp = x.clone().requires_grad_(), qkv.clone().requires_grad_()
        out = fn(xx, gate_of(pp), 64, 1e-5)
        y = out[0] if isinstance(out, tuple) else out
        y.backward(go)
        return out, xx.grad, pp.grad

    (y, copies), dx, dg = run(k.o_norm_gate_mx)
    y_ref, dx_ref, dg_ref = run(k.o_norm_gate)
    assert y.shape == y_ref.shape and y.dtype == y_ref.dtype
    want = q.quant_mxfp8(y_ref.detach().view(-1, groups * w), layout=q.SHUF_ROW | q.SHUF_COL)
    for name, a, b in zip(("q_row", "s_row", "q_col", "s_col"), copies, want):
        assert (a.shape, a.stride(), a.dtype) == (b.shape, b.stride(), b.dtype), name
        assert a.untyped_storage().nbytes() == b.untyped_storage().nbytes(), name
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name
    assert torch.equal(dx, dx_ref) and torch.equal(dg, dg_ref)


@needs_gpu
def test_takes_o_norm_gate_mx(monkeypatch):
    k = _kernels()
    x = torch.empty(64, 2, 8192, device="cuda", dtype=torch.bfloat16)
    qkv = torch.empty(64, 2, 16, 1152, device="cuda", dtype=torch.bfloat16)
    gate = qkv[..., 512:1024]
    if k._mx_quantizer() is None:
        assert not k.takes_o_norm_gate_mx(x, gate, 64)
        return
    assert k.takes_o_norm_gate_mx(x, gate, 64)
    assert not k.takes_o_norm_gate_mx(x, gate, 128)  # 64-element heads only
    odd = torch.empty(64, 2, 3 * 64 * 16, device="cuda", dtype=torch.bfloat16)
    odd_gate = torch.empty(64, 2, 16, 400, device="cuda", dtype=torch.bfloat16)[
        ..., :192
    ]  # 3 heads per group
    assert not k.takes_o_norm_gate_mx(odd, odd_gate, 64)
    monkeypatch.setattr(k, "_mx_quantizer", lambda: None)
    assert not k.takes_o_norm_gate_mx(x, gate, 64)
