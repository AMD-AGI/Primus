###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_delayed_scaling`` (``core/extensions/turbo_fp8_delayed.py``): with the scales forced
to today's current-scaling scales the output and both gradients are bit-identical to Turbo's
``gemm_fp8``; the recorded amaxes equal the tensors' abs-max; the update gives Turbo's scale; a
captured forward+backward reads the updated scales and records new amaxes."""

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

import primus_turbo.pytorch as turbo  # noqa: E402  isort:skip
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402  isort:skip
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)

from primus.backends.megatron.core.extensions import turbo_fp8_delayed as D  # noqa: E402  isort:skip

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


class _QC:
    def __init__(self, fmt):
        self._c = Float8QuantConfig(format=fmt, granularity=ScalingGranularity.TENSORWISE)

    def data(self):
        return self._c


class _Mod:
    pass


@pytest.fixture(autouse=True)
def _fresh_registry():
    D._REGISTRY = D._Registry()
    yield
    D._REGISTRY = D._Registry()


def _scale(t, dtype):
    # Turbo's tensorwise scale, fp8_max / amax as one float32 division. (A Python float over a tensor,
    # ``fp8_max / amax``, is ``amax.reciprocal() * fp8_max`` in PyTorch: two roundings, which can differ in the
    # last bit.)
    amax = t.detach().abs().amax().float().clamp(min=1e-12)
    return torch.full_like(amax, torch.finfo(dtype).max) / amax


def _bits(t):
    return t.view(torch.int16)


def _run(mod, x, w, qc, first=True):
    x = x.detach().requires_grad_()
    w = w.detach().requires_grad_()
    out = D.delayed_fp8_linear(mod, x, w, qc, None, first)
    return x, w, out


@pytest.mark.parametrize("fmt", [Format.HYBRID, Format.E4M3])
@pytest.mark.parametrize("m,k,n", [(512, 2880, 5120), (512, 4096, 2880), (300, 256, 384)])
def test_bitwise_at_current_scale(fmt, m, k, n):
    torch.manual_seed(0)
    bwd = E5M2 if fmt == Format.HYBRID else E4M3
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 3
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * 1e-3
    qc = _QC(fmt)

    xr, wr = x.clone().requires_grad_(), w.clone().requires_grad_()
    ref = turbo.ops.gemm_fp8(xr, wr, trans_a=False, trans_b=True, out_dtype=None, config=qc.data())
    ref.backward(dy)

    mod = _Mod()
    # first step: current scaling, bitwise by construction
    x0, w0, out0 = _run(mod, x, w, qc)
    out0.backward(dy)
    assert torch.equal(_bits(out0), _bits(ref))
    assert torch.equal(_bits(x0.grad), _bits(xr.grad)) and torch.equal(_bits(w0.grad), _bits(wr.grad))

    D.update_scales()
    st = mod._fp8_delayed_scales
    assert not any(st.current)
    # delayed: the scales from the update are today's current-scaling scales of the same tensors
    assert torch.equal(st.scales, torch.stack([_scale(x, E4M3), _scale(w, E4M3), _scale(dy, bwd)]))
    x1, w1, out1 = _run(mod, x, w, qc)
    out1.backward(dy)
    assert torch.equal(_bits(out1), _bits(ref))
    assert torch.equal(_bits(x1.grad), _bits(xr.grad))
    assert torch.equal(_bits(w1.grad), _bits(wr.grad))
    # the amaxes the casts recorded
    assert torch.equal(st.amaxes.amax(-1), torch.stack([t.abs().amax().float() for t in (x, w, dy)]))


def test_fp8_data_bitwise_given_scale():
    torch.manual_seed(1)
    from primus_turbo.pytorch.ops.quantization import quantize_fp8

    for shape in [(16384, 2880), (16384, 4096), (1000, 384)]:
        x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 5
        q0, si0 = quantize_fp8(x, E4M3, ScalingGranularity.TENSORWISE)
        amax = torch.zeros(1, device="cuda")
        q1, si1 = quantize_fp8(
            x, E4M3, ScalingGranularity.TENSORWISE, scale=_scale(x, E4M3).reshape(1), amax_out=amax
        )
        assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8))
        assert torch.equal(si0.reshape(1), si1.reshape(1))
        assert amax.item() == x.abs().amax().float().item()


def test_history_and_bad_amax_keep_scale():
    D.set_history_len(2)
    mod, qc = _Mod(), _QC(Format.HYBRID)
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    for amp in (4.0, 1.0):
        x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
        x[0, 0] = amp
        x = x.clamp(-amp, amp)
        _, _, out = _run(mod, x, w, qc)
        out.backward(torch.ones_like(out))
        D.update_scales()
    st = mod._fp8_delayed_scales
    assert st.scales[0].item() == 448.0 / 4.0  # the max over the history of 2 (4, then 1)
    D.update_scales()  # nothing recorded (amax 0) displaces the 4: the history holds (0, 1)
    assert st.scales[0].item() == 448.0 / 1.0
    kept = st.scales.clone()
    D.update_scales()  # (0, 0): a zero amax keeps the scales
    assert torch.equal(st.scales, kept)
    st.amaxes[0, 0] = float("nan")
    D.update_scales()  # a NaN amax keeps the scale
    assert torch.equal(st.scales, kept)


def test_a_track_with_no_amax_yet_stays_on_current_scaling():
    """A site whose first step had no backward: its X and W switch to the held scales at the update, its dY
    keeps current scaling (bitwise today's dgrad) until an update has seen a dY amax."""
    torch.manual_seed(3)
    mod, qc = _Mod(), _QC(Format.HYBRID)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    dy = torch.randn(256, 384, device="cuda", dtype=torch.bfloat16) * 1e-3
    with torch.no_grad():
        D.delayed_fp8_linear(mod, x, w, qc, None, True)  # forward only
    D.update_scales()
    st = mod._fp8_delayed_scales
    assert st.current == [False, False, True]
    xr, wr = x.clone().requires_grad_(), w.clone().requires_grad_()
    ref = turbo.ops.gemm_fp8(xr, wr, trans_a=False, trans_b=True, out_dtype=None, config=qc.data())
    ref.backward(dy)
    x1, w1, out1 = _run(mod, x, w, qc)
    out1.backward(dy)
    # X and W at the held scales (today's of the same tensors), dY at current scaling: all bitwise today's
    assert torch.equal(_bits(out1), _bits(ref)) and torch.equal(_bits(x1.grad), _bits(xr.grad))
    D.update_scales()
    assert st.current == [False, False, False]
    assert torch.equal(st.scales[2], _scale(dy, E5M2))


def test_a_site_without_a_weight_track_needs_no_host_read_after_its_first_update(monkeypatch):
    """The routed permute's site casts X and G only: once both were seen, no track waits for an amax, so the
    update reads nothing back to the host (a W track that never records would cost a sync every step)."""
    st = D.DelayedScales(torch.device("cuda"), (448.0, 448.0, 57344.0), tracks=(D.X, D.G))
    D.registry().register(st)
    st.record(D.X, torch.tensor([3.0], device="cuda"))
    st.record(D.G, torch.tensor([0.5], device="cuda"))
    D.update_scales()
    assert st.current == [False, False, False]
    reads = []
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: reads.append(1) or [])
    D.update_scales()
    assert not reads


def test_a_new_site_keeps_the_others_history():
    D.set_history_len(2)
    qc = _QC(Format.HYBRID)
    a, b = _Mod(), _Mod()
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    for amp, mods in ((100.0, (a,)), (1.0, (a, b))):  # b registers after a's first update
        x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16).clamp(-amp, amp)
        x[0, 0] = amp
        for m in mods:
            _, _, out = _run(m, x, w, qc)
            out.backward(torch.ones_like(out))
        D.update_scales()
    # a's history holds (100, 1): its scale stays at the spike's
    assert a._fp8_delayed_scales.scales[0].item() == pytest.approx(448.0 / 100.0)
    assert b._fp8_delayed_scales.scales[0].item() == pytest.approx(448.0 / 1.0)


def test_a_site_goes_with_its_module():
    import gc

    qc = _QC(Format.HYBRID)
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    keep, gone = _Mod(), _Mod()
    for m in (keep, gone):
        _, _, out = _run(m, torch.randn(32, 128, device="cuda", dtype=torch.bfloat16), w, qc)
        out.backward(torch.ones_like(out))
    D.update_scales()
    assert len(D.registry().states) == 2
    del gone, out, m
    gc.collect()
    D.update_scales()
    assert D.registry().states == [keep._fp8_delayed_scales]
    assert D.registry().history.shape[1] == 1


def test_graph_capture():
    torch.manual_seed(2)
    mod, qc = _Mod(), _QC(Format.HYBRID)
    m, k, n = 1024, 512, 768
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_static = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy_static = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    # Everything before the capture runs on the stream the capture uses: autograd keeps the stream a
    # leaf's gradient was last accumulated on, and a capture refuses a stale default-stream one.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        # step 1 eager (current scaling), then the update fixes the scale buffers
        out = D.delayed_fp8_linear(mod, x_static, w, qc, None, True)
        out.backward(dy_static)
        D.update_scales()
        st = mod._fp8_delayed_scales
        addr = (st.scales.data_ptr(), st.amaxes.data_ptr())
        # the step's weight cast (outside the graph), then the warm-up of forward + backward
        D.delayed_fp8_linear(mod, x_static, w, qc, None, True)
        for _ in range(2):
            w.grad = None
            o = D.delayed_fp8_linear(mod, x_static, w, qc, None, False)
            o.backward(dy_static)
    torch.cuda.current_stream().wait_stream(s)
    del out, o
    g = torch.cuda.CUDAGraph()
    w.grad = None
    x_static.grad = None
    with torch.cuda.graph(g, stream=s):
        o_static = D.delayed_fp8_linear(mod, x_static, w, qc, None, False)
        o_static.backward(dy_static)
    D.update_scales()
    for amp in (2.0, 0.5):
        new_x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * amp
        with torch.no_grad():
            x_static.copy_(new_x)
        scales = st.scales.clone()
        g.replay()
        torch.cuda.synchronize()
        assert (st.scales.data_ptr(), st.amaxes.data_ptr()) == addr
        assert st.amaxes[0].amax().item() == new_x.abs().amax().float().item()
        assert st.amaxes[2].amax().item() == dy_static.abs().amax().float().item()
        # the replay used the scales current at replay time: eager with the same scales agrees
        ref = D.delayed_fp8_linear(mod, new_x, w, qc, None, False)
        assert torch.equal(ref.view(torch.int16), o_static.view(torch.int16))
        assert torch.equal(st.scales, scales)
        D.update_scales()
        assert st.scales[0].item() == pytest.approx(448.0 / new_x.abs().amax().float().item(), rel=1e-6)


def test_no_amax_kernels_after_first_step():
    from torch.profiler import ProfilerActivity, profile

    mod, qc = _Mod(), _QC(Format.HYBRID)
    x = torch.randn(4096, 2880, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(5120, 2880, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = D.delayed_fp8_linear(mod, x, w, qc, None, True)
    out.backward(torch.ones_like(out))
    D.update_scales()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        out = D.delayed_fp8_linear(mod, x, w, qc, None, False)  # weight cached: x cast, GEMM
        out.backward(torch.ones_like(out))
        torch.cuda.synchronize()
    names = [e.name for e in p.events() if e.device_type.name == "CUDA"]
    amax_kernels = ("tensorwise_amax_partial", "tensorwise_amax_scale", "amax_only", "routed_amax")
    assert names and not [n for n in names if any(k in n for k in amax_kernels)], names
