###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
GPU tests for TraceableFloat8Linear (``primus_turbo.fp8_linear_impl: traceable``).

It must compute what Turbo's Float8Linear computes (same quantization, so the
forward is bit-identical and the gradients differ only by GEMM accumulation
order), for both dgrad layouts, and compile without a graph break, which is the
reason it exists. With delayed scaling it must keep two graphs per block, survive
activation checkpointing, and share input scales inside a compiled block. Routed
through the kept FP8 ops (``primus_wan.ac_keep_ffn_up`` / ``ac_keep_qkv``) it must
compute what the unrouted linear does. Skipped without a GPU or primus_turbo.
"""

import contextlib
import importlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("primus_turbo")

if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a GPU", allow_module_level=True)

from primus_turbo.pytorch.core.low_precision import (  # noqa: E402
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.modules import Float8Linear  # noqa: E402

from primus.backends.automodel.quantization._fp8_linear_traceable import (  # noqa: E402
    TraceableFloat8Linear,
    fp8_dtypes,
)

M, K, N = 512, 1024, 768


def _rel(a, ref):
    return ((a.double() - ref.double()).norm() / ref.double().norm()).item()


def _run(mod, x, g):
    x = x.detach().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    y = mod(x)
    y.backward(g)
    return y.detach(), x.grad, mod.weight.grad, mod.bias.grad


def _pair(dgrad_nt):
    torch.manual_seed(0)
    cfg = Float8QuantConfig(format=Format.HYBRID, granularity=ScalingGranularity.TENSORWISE)
    turbo = Float8Linear(K, N, bias=True, config=cfg, device="cuda", dtype=torch.bfloat16)
    trace = TraceableFloat8Linear(
        K, N, fp8_format=Format.HYBRID, dgrad_nt=dgrad_nt, device="cuda", dtype=torch.bfloat16
    )
    with torch.no_grad():
        trace.weight.copy_(turbo.weight)
        trace.bias.copy_(turbo.bias)
    return turbo, trace


@pytest.mark.parametrize("dgrad_nt", [False, True])
def test_matches_float8linear(dgrad_nt):
    turbo, trace = _pair(dgrad_nt)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    ref, got = _run(turbo, x, g), _run(trace, x, g)
    assert torch.equal(got[0], ref[0])
    for a, b in zip(got[1:], ref[1:]):
        assert _rel(a, b) < 1e-3


def test_three_dimensional_input_keeps_its_shape():
    _, trace = _pair(False)
    x = torch.randn(2, M // 2, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = trace(x)
    y.sum().backward()
    assert y.shape == (2, M // 2, N)
    assert x.grad.shape == x.shape


def test_compiles_without_a_graph_break():
    _, trace = _pair(True)
    block = torch.nn.Sequential(trace, torch.nn.GELU(approximate="tanh"))
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    eager = block(x)
    compiled = torch.compile(block, fullgraph=True)(x)
    assert compiled.shape == eager.shape
    assert _rel(compiled, eager) < 2e-2


def test_hybrid_uses_e4m3_forward_and_e5m2_gradients():
    from primus_turbo.pytorch.core.low_precision import float8_e4m3, float8_e5m2

    assert fp8_dtypes(Format.HYBRID) == (float8_e4m3, float8_e5m2)
    assert fp8_dtypes(Format.E4M3) == (float8_e4m3, float8_e4m3)


# --------------------------------------------------------------------------- #
# Delayed scaling, the Inductor cast and the GEMM backend on this linear      #
# --------------------------------------------------------------------------- #
from primus.backends.automodel.quantization import _fp8_delayed_scaling  # noqa: E402


@pytest.fixture
def refresh_state(monkeypatch):
    """Set the schedule's refresh flag, which the linear reads once per forward."""
    state = {"step": 0, "refresh": True}
    monkeypatch.setattr(_fp8_delayed_scaling, "DELAYED_SCALE_STATE", state)

    def _set(refresh):
        state["refresh"] = refresh

    return _set


def _delayed_pair(dgrad_nt=True, inductor_cast=False, delayed_gradient_scale=True):
    """(dynamic, delayed) linears with the same weights; the delayed one stores the gradient scale too."""
    torch.manual_seed(0)
    kwargs = dict(fp8_format=Format.HYBRID, dgrad_nt=dgrad_nt, device="cuda", dtype=torch.bfloat16)
    dynamic = TraceableFloat8Linear(K, N, **kwargs)
    delayed = TraceableFloat8Linear(
        K,
        N,
        delayed_scaling=True,
        inductor_cast=inductor_cast,
        delayed_gradient_scale=delayed_gradient_scale,
        **kwargs,
    )
    with torch.no_grad():
        delayed.weight.copy_(dynamic.weight)
        delayed.bias.copy_(dynamic.bias)
    return dynamic, delayed


def _scales(mod):
    return [getattr(mod, name).item() for name in ("_fp8_scale_x", "_fp8_scale_w", "_fp8_scale_g")]


@pytest.mark.parametrize("dgrad_nt", [False, True])
def test_a_refresh_forward_is_the_dynamic_forward_and_stores_the_scales(refresh_state, dgrad_nt):
    dynamic, delayed = _delayed_pair(dgrad_nt)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    refresh_state(True)
    assert _scales(delayed) == [1.0, 1.0, 1.0]
    ref, got = _run(dynamic, x, g), _run(delayed, x, g)
    for a, b in zip(got, ref):
        assert torch.equal(a, b)
    scales = _scales(delayed)
    assert all(s != 1.0 and s > 0 for s in scales)
    # scale = dtype max / amax, with the operand and gradient dtypes Turbo selected (E4M3 / E5M2, or their fnuz forms).
    fwd_max, bwd_max = torch.finfo(delayed._fwd_dtype).max, torch.finfo(delayed._bwd_dtype).max
    assert scales[0] == pytest.approx(fwd_max / x.abs().max().item(), rel=1e-3)
    assert scales[2] == pytest.approx(bwd_max / g.abs().max().item(), rel=1e-3)


@pytest.mark.parametrize("inductor_cast", [False, True])
def test_a_scaled_forward_reuses_the_stored_scales(refresh_state, inductor_cast):
    dynamic, delayed = _delayed_pair(inductor_cast=inductor_cast)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    refresh_state(True)
    _run(delayed, x, g)
    stored = _scales(delayed)
    refresh_state(False)
    # Half the amplitude: a dynamic forward would rescale, a scaled one must not.
    ref, got = _run(dynamic, x * 0.5, g * 0.5), _run(delayed, x * 0.5, g * 0.5)
    assert _scales(delayed) == stored
    for a, b in zip(got, ref):
        assert _rel(a, b) < 2e-2


def test_the_inductor_cast_gives_the_bytes_of_the_extension_cast(refresh_state):
    _, ext = _delayed_pair(inductor_cast=False)
    _, ind = _delayed_pair(inductor_cast=True)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    refresh_state(True)
    _run(ext, x, g), _run(ind, x, g)
    assert _scales(ext) == _scales(ind)
    refresh_state(False)
    x2, g2 = x * 0.7, g * 1.3  # the gradient now exceeds its stored amax: both casts must saturate alike
    for a, b in zip(_run(ind, x2, g2), _run(ext, x2, g2)):
        assert torch.equal(a, b)


def test_an_eval_forward_leaves_the_scales_alone(refresh_state):
    dynamic, delayed = _delayed_pair()
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    refresh_state(True)
    delayed.eval()
    assert torch.equal(delayed(x), dynamic(x))
    assert _scales(delayed) == [1.0, 1.0, 1.0]


def test_a_non_owner_does_not_write_the_input_scale(refresh_state):
    _, delayed = _delayed_pair()
    delayed._fp8_scale_x_owner = False
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    refresh_state(True)
    _run(delayed, x, g)
    scales = _scales(delayed)
    assert scales[0] == 1.0 and scales[1] != 1.0 and scales[2] != 1.0


@pytest.mark.parametrize("inductor_cast", [False, True])
def test_a_compiled_delayed_linear_matches_eager_on_both_kinds_of_forward(refresh_state, inductor_cast):
    _, eager = _delayed_pair(inductor_cast=inductor_cast)
    _, comp = _delayed_pair(inductor_cast=inductor_cast)
    eager_block = torch.nn.Sequential(torch.nn.LayerNorm(K, device="cuda", dtype=torch.bfloat16), eager)
    comp_block = torch.nn.Sequential(torch.nn.LayerNorm(K, device="cuda", dtype=torch.bfloat16), comp)
    compiled = torch.compile(comp_block, fullgraph=True)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2

    def run(block, linear, x, g):
        x = x.detach().requires_grad_(True)
        linear.zero_grad(set_to_none=True)
        y = block(x)
        y.backward(g)
        return y.detach(), x.grad, linear.weight.grad

    for refresh in (True, False, False):
        refresh_state(refresh)
        ref, got = run(eager_block, eager, x, g), run(compiled, comp, x, g)
        for a, b in zip(got, ref):
            assert _rel(a, b) < 2e-2
        # A compiled refresh must write the scales an eager one writes (also from the backward).
        assert _scales(comp) == pytest.approx(_scales(eager), rel=1e-6)
        x, g = x * 0.9, g * 0.9


def test_the_gemm_backend_setting_reaches_the_linear():
    from primus_turbo.pytorch.core.backend import BackendType

    default = TraceableFloat8Linear(K, N, fp8_format=Format.HYBRID, device="cuda", dtype=torch.bfloat16)
    flydsl = TraceableFloat8Linear(
        K,
        N,
        fp8_format=Format.HYBRID,
        gemm_backend=BackendType.FLYDSL.value,
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert default._backend == BackendType.HIPBLASLT.value
    assert flydsl._backend == BackendType.FLYDSL.value


def test_a_dynamic_gradient_scale_does_not_clip_a_grown_gradient(refresh_state):
    """The stored gradient scale clips a gradient 50 times larger than at the refresh; a dynamic one does
    not."""
    kwargs = dict(
        fp8_format=Format.HYBRID, dgrad_nt=True, delayed_scaling=True, device="cuda", dtype=torch.bfloat16
    )
    torch.manual_seed(0)
    dynamic, _ = _delayed_pair()
    stored = TraceableFloat8Linear(K, N, delayed_gradient_scale=True, **kwargs)
    dyn_g = TraceableFloat8Linear(K, N, **kwargs)  # the default: a dynamic gradient scale
    for mod in (stored, dyn_g):
        with torch.no_grad():
            mod.weight.copy_(dynamic.weight)
            mod.bias.copy_(dynamic.bias)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    refresh_state(True)
    _run(stored, x, g), _run(dyn_g, x, g)
    assert _scales(stored) == _scales(dyn_g)
    refresh_state(False)
    ref, clipped, kept = _run(dynamic, x, g * 50), _run(stored, x, g * 50), _run(dyn_g, x, g * 50)
    assert _scales(dyn_g)[2] == _scales(stored)[2]  # not written outside a refresh
    for i in (1, 2):  # input and weight gradients
        assert _rel(kept[i], ref[i]) < 2e-2
        assert _rel(clipped[i], ref[i]) > 0.5


# --------------------------------------------------------------------------- #
# Non-contiguous inputs, recompiles, activation checkpointing, shared scales  #
# --------------------------------------------------------------------------- #
def _column_slice(seed=1):
    """An (M, K) view of an (M, 2K) tensor: non-contiguous rows."""
    torch.manual_seed(seed)
    x = torch.randn(M, 2 * K, device="cuda", dtype=torch.bfloat16)[:, :K]
    assert not x.is_contiguous()
    return x


def test_a_non_contiguous_input_on_the_dynamic_path():
    _, trace = _pair(True)
    x = _column_slice()
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    for a, b in zip(_run(trace, x, g), _run(trace, x.contiguous(), g)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("inductor_cast", [False, True])
def test_a_non_contiguous_input_on_the_scaled_path(refresh_state, inductor_cast):
    _, delayed = _delayed_pair(inductor_cast=inductor_cast)
    x = _column_slice()
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    refresh_state(True)
    _run(delayed, _column_slice(seed=2).contiguous(), g)
    refresh_state(False)
    for a, b in zip(_run(delayed, x, g), _run(delayed, x.contiguous(), g)):
        assert torch.equal(a, b)
    # And the refresh path, which quantizes dynamically.
    refresh_state(True)
    for a, b in zip(_run(delayed, x, g), _run(delayed, x.contiguous(), g)):
        assert torch.equal(a, b)


@pytest.fixture
def schedule(monkeypatch):
    """A fresh process-wide schedule: warm-up 2, then every third forward refreshes."""
    state = {"step": 0, "refresh": True}
    monkeypatch.setattr(_fp8_delayed_scaling, "DELAYED_SCALE_STATE", state)
    monkeypatch.setattr(_fp8_delayed_scaling, "_SCHEDULE", {"warmup": 2, "interval": 3})
    return state


@pytest.mark.parametrize("inductor_cast", [False, True])
def test_a_compiled_delayed_linear_keeps_at_most_two_graphs(schedule, inductor_cast):
    """Warm-up, scaled and refresh forwards: one graph for refreshes and one for scaled forwards."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    _, delayed = _delayed_pair(inductor_cast=inductor_cast)
    compiled = torch.compile(delayed)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    refreshes = []
    for _ in range(8):
        _fp8_delayed_scaling.advance_step()
        refreshes.append(schedule["refresh"])
        _run(compiled, x, g)
    assert True in refreshes and False in refreshes
    assert counters["stats"]["unique_graphs"] <= 2
    torch._dynamo.reset()


@pytest.mark.parametrize("refresh", [True, False])
def test_activation_checkpointing_matches_the_unchecked_run(refresh_state, refresh):
    """The checkpointed forward runs twice (once recomputed in the backward); gradients and the stored scales
    must match a run without checkpointing, and the backward must still store the gradient scale."""
    from torch.utils.checkpoint import checkpoint

    _, plain = _delayed_pair()
    _, ckpt = _delayed_pair()
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    if not refresh:  # measure the scales first, then compare a scaled step
        refresh_state(True)
        _run(plain, x, g), _run(ckpt, x, g)
        x, g = x * 0.8, g * 0.8
    refresh_state(refresh)
    ref = _run(plain, x, g)
    xc = x.detach().requires_grad_(True)
    ckpt.zero_grad(set_to_none=True)
    y = checkpoint(ckpt, xc, use_reentrant=False)
    y.backward(g)
    for a, b in zip((y.detach(), xc.grad, ckpt.weight.grad, ckpt.bias.grad), ref):
        assert torch.equal(a, b)
    assert _scales(ckpt) == _scales(plain)
    assert _scales(ckpt)[2] != 1.0


class _QKV(torch.nn.Module):
    """Three linears reading one normalised input, as in attention."""

    def __init__(self):
        super().__init__()
        kwargs = dict(
            fp8_format=Format.HYBRID,
            dgrad_nt=True,
            delayed_scaling=True,
            inductor_cast=True,
            device="cuda",
            dtype=torch.bfloat16,
        )
        self.norm = torch.nn.LayerNorm(K, device="cuda", dtype=torch.bfloat16)
        self.q, self.k, self.v = (TraceableFloat8Linear(K, N, **kwargs) for _ in range(3))

    def forward(self, x):
        h = self.norm(x)
        return self.q(h) + self.k(h) * self.v(h)


class _Root(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return self.block(x)


def test_shared_input_scales_through_a_compiled_block(schedule):
    """The step counter's discovery forward aliases k's and v's input scale to q's; the compiled block then
    refreshes the shared buffer through q and matches an eager block with separate buffers."""
    torch.manual_seed(0)
    eager = _QKV()
    torch.manual_seed(0)
    shared = _QKV()
    shared.compile(fullgraph=True)
    root = _Root(shared)
    _fp8_delayed_scaling.install_step_counter(root, discover_shared_input_scales=True)
    root.train()
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2

    def run(fn, block, x):
        x = x.detach().requires_grad_(True)
        block.zero_grad(set_to_none=True)
        y = fn(x)
        y.backward(g)
        return y.detach(), x.grad, block.q.weight.grad, block.k.weight.grad

    for step in range(5):
        got = run(root, shared, x)
        # The eager reference follows the same schedule, which the step counter advanced.
        ref = run(eager, eager, x)
        if step == 0:
            assert shared.k._fp8_scale_x is shared.q._fp8_scale_x
            assert shared.v._fp8_scale_x is shared.q._fp8_scale_x
            assert not shared.k._fp8_scale_x_owner and not shared.v._fp8_scale_x_owner
            assert shared.q._fp8_scale_x.item() != 1.0
        # The scales below must match exactly; the values only to FP8 rounding: Inductor fuses the compiled block's
        # casts into their producers, so a few elements near a rounding boundary land on the other FP8 value (E5M2
        # gradients have two mantissa bits), which moves the weight gradients by a few percent.
        for a, b in zip(got, ref):
            assert _rel(a, b) < 5e-2
        assert shared.q._fp8_scale_x.item() == pytest.approx(eager.q._fp8_scale_x.item(), rel=1e-6)
        assert eager.k._fp8_scale_x.item() == pytest.approx(eager.q._fp8_scale_x.item(), rel=1e-6)
        x = x * 1.1


# --------------------------------------------------------------------------- #
# Kept through full activation checkpointing (primus_wan.ac_keep_ffn_up)      #
# --------------------------------------------------------------------------- #
def test_a_routed_fp8_linear_computes_the_same_bytes():
    from primus.backends.automodel.models.wan import kept_linear

    _, plain = _pair(True)
    _, routed = _pair(True)
    assert kept_linear.route(routed)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    for a, b in zip(_run(routed, x, g), _run(plain, x, g)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("delayed_gradient_scale", [False, True])
@pytest.mark.parametrize("inductor_cast", [False, True])
def test_a_routed_delayed_linear_computes_what_the_unrouted_one_does(
    refresh_state, inductor_cast, delayed_gradient_scale
):
    from primus.backends.automodel.models.wan import kept_linear

    kwargs = dict(inductor_cast=inductor_cast, delayed_gradient_scale=delayed_gradient_scale)
    _, plain = _delayed_pair(**kwargs)
    _, routed = _delayed_pair(**kwargs)
    assert kept_linear.route(routed)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2
    for refresh in (True, False, False, True):
        refresh_state(refresh)
        for a, b in zip(_run(routed, x, g), _run(plain, x, g)):
            assert torch.equal(a, b)
        assert _scales(routed) == _scales(plain)
        x, g = x * 0.8, g * 1.2
    routed.eval(), plain.eval()
    assert torch.equal(routed(x), plain(x))


def test_a_routed_non_owner_does_not_write_the_input_scale(refresh_state):
    """A routed delayed linear's refresh forward runs the unrouted linear: it stores the scales, and not the input
    scale of a linear that does not own it."""
    from primus.backends.automodel.models.wan import kept_linear

    _, plain = _delayed_pair()
    _, routed = _delayed_pair()
    assert kept_linear.route(routed)
    plain._fp8_scale_x_owner = routed._fp8_scale_x_owner = False
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    refresh_state(True)
    for a, b in zip(_run(routed, x, g), _run(plain, x, g)):
        assert torch.equal(a, b)
    assert _scales(routed) == _scales(plain)
    assert _scales(routed)[0] == 1.0 and _scales(routed)[1] != 1.0


def test_a_compiled_routed_delayed_linear_matches_eager(refresh_state):
    from primus.backends.automodel.models.wan import kept_linear

    _, eager = _delayed_pair(inductor_cast=True)
    _, comp = _delayed_pair(inductor_cast=True)
    assert kept_linear.route(eager) and kept_linear.route(comp)
    eager_block = torch.nn.Sequential(torch.nn.LayerNorm(K, device="cuda", dtype=torch.bfloat16), eager)
    comp_block = torch.nn.Sequential(torch.nn.LayerNorm(K, device="cuda", dtype=torch.bfloat16), comp)
    compiled = torch.compile(comp_block, fullgraph=True)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2

    def run(block, linear, x, g):
        x = x.detach().requires_grad_(True)
        linear.zero_grad(set_to_none=True)
        y = block(x)
        y.backward(g)
        return y.detach(), x.grad, linear.weight.grad

    for refresh in (True, False, False):
        refresh_state(refresh)
        for a, b in zip(run(compiled, comp, x, g), run(eager_block, eager, x, g)):
            assert _rel(a, b) < 2e-2
        assert _scales(comp) == pytest.approx(_scales(eager), rel=1e-6)
        x, g = x * 0.9, g * 0.9


@contextlib.contextmanager
def _counting_fp8_gemms():
    """Count the FP8 GEMMs the kept ops run; they import ``gemm_fp8_impl`` from its module on every call."""
    module = importlib.import_module("primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl")
    calls = {"n": 0}
    original = module.gemm_fp8_impl

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    module.gemm_fp8_impl = counted
    try:
        yield calls
    finally:
        module.gemm_fp8_impl = original


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("frozen", ["input", "weight"])
def test_a_routed_linear_skips_the_gradient_autograd_does_not_need(refresh_state, delayed, frozen):
    from primus.backends.automodel.models.wan import kept_linear

    if delayed:
        _, plain = _delayed_pair()
        _, routed = _delayed_pair()
    else:
        _, plain = _pair(True)
        _, routed = _pair(True)
    assert kept_linear.route(routed)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 1e-2

    def run(mod):
        mod.zero_grad(set_to_none=True)
        mod.weight.requires_grad_(frozen != "weight")
        xi = x.detach().requires_grad_(frozen != "input")
        mod(xi).backward(g)
        return xi.grad, mod.weight.grad, mod.bias.grad

    for refresh in (True, False) if delayed else (True,):
        refresh_state(refresh)
        ref = run(plain)
        with _counting_fp8_gemms() as calls:
            got = run(routed)
        # The forward GEMM and the one gradient GEMM autograd needs; a delayed linear's refresh forward runs the
        # unrouted linear, which runs both gradient GEMMs.
        assert calls["n"] == (3 if delayed and refresh else 2)
        for a, b in zip(got, ref):
            assert (a is None and b is None) or torch.equal(a, b)
        assert (got[0] is None) == (frozen == "input") and (got[1] is None) == (frozen == "weight")


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("delayed", [False, True])
def test_the_keep_policy_runs_a_routed_fp8_linear_once(monkeypatch, refresh_state, delayed, compiled):
    """Under the keep policy the recompute reuses the kept output: no second forward GEMM, and the gradients
    and (with delayed scaling, on refresh and scaled steps alike) the stored scales match an unrouted model
    without checkpointing. Compiled, the checkpointed blocks call both FP8 ops through the dispatcher with no
    graph break, and the policy still keeps their outputs. The FP8 ops are declared safe from Inductor's reuse
    (``kept_linear.REUSE_SAFE_OPS``), so the blocks compile with Inductor's settings; compiled, the reference is
    the same routed blocks compiled without checkpointing (compiled FP8 blocks round differently from eager ones),
    and they match it bit for bit."""
    from torch._dynamo.utils import counters

    helpers = pytest.importorskip("nemo_automodel.components.distributed.activation_checkpointing")
    from primus.backends.automodel.distributed import activation_checkpointing as ac
    from primus.backends.automodel.models.wan import kept_linear

    calls = {"n": 0}
    original = kept_linear._fp8_gemm

    def counted(*args):
        calls["n"] += 1
        return original(*args)

    monkeypatch.setattr(kept_linear, "_fp8_gemm", counted)

    class Proj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = TraceableFloat8Linear(
                K,
                N,
                fp8_format=Format.HYBRID,
                dgrad_nt=True,
                delayed_scaling=delayed,
                delayed_gradient_scale=delayed,
                device="cuda",
                dtype=torch.bfloat16,
            )

        def forward(self, x):
            return torch.nn.functional.gelu(self.proj(x), approximate="tanh")

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn1 = torch.nn.Module()
            self.ffn = torch.nn.Module()
            self.ffn.net = torch.nn.ModuleList(
                [Proj(), torch.nn.Linear(N, K, device="cuda", dtype=torch.bfloat16)]
            )

        def forward(self, x):
            return x + self.ffn.net[1](self.ffn.net[0](x))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    torch.manual_seed(0)
    reference, keep = Model(), Model()
    keep.load_state_dict(reference.state_dict())
    if compiled:  # what the checkpointing must match; routed against unrouted is tested above and in eager
        assert kept_linear.install(reference, ffn_up=True, qkv=False, log_prefix="[test]") == 2
    assert kept_linear.install(keep, ffn_up=True, qkv=False, log_prefix="[test]") == 2
    routed = kept_linear.routed_ops(keep)
    assert routed == ("primus_automodel::kept_fp8_linear.default",) + (
        ("primus_automodel::kept_fp8_linear_delayed.default",) if delayed else ()
    )
    ac.apply_keeping_self_attention(
        helpers,
        keep,
        ("blocks",),
        log_prefix="[test]",
        extra_ops=routed,
        reuse_safe_ops=kept_linear.REUSE_SAFE_OPS,
    )
    assert not any(
        "compile" in vars(block._checkpoint_wrapped_module) for block in keep.blocks
    ), "compiles keep-safe"
    torch._dynamo.reset()
    counters.clear()
    if compiled:
        for ref_block, keep_block in zip(reference.blocks, keep.blocks):
            ref_block.compile()
            keep_block._checkpoint_wrapped_module.compile()

    def run(model):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        model.zero_grad(set_to_none=True)
        model(x).float().square().sum().backward()
        return [x.grad] + [p.grad for p in model.parameters()]

    def scales(model):
        return [s for block in model.blocks for s in _scales(block.ffn.net[0].proj)]

    for step, refresh in enumerate((True, False, False, True) if delayed else (True,)):
        refresh_state(refresh)
        torch.manual_seed(step + 1)
        grads_ref = run(reference)
        calls["n"] = 0
        torch.manual_seed(step + 1)
        grads_keep = run(keep)
        # Two blocks, one routed linear each: once in the forward, not again in the recompute. A delayed linear's
        # refresh forward runs the unrouted linear (not kept), which this does not count.
        assert calls["n"] == (0 if delayed and refresh else 2)
        for a, b in zip(grads_keep, grads_ref):
            assert torch.equal(a, b)
        if delayed:
            assert scales(keep) == scales(reference)
    if compiled:
        assert counters["stats"]["unique_graphs"] >= 1
        assert not counters["graph_break"]
    torch._dynamo.reset()
