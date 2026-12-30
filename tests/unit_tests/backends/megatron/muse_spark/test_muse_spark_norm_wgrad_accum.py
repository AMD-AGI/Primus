###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""``muse_spark_norm_wgrad_accum``: the norm weights' and residual gates' gradients added into ``main_grad`` by
the backward kernels (``norm_wgrad_accum.py``, ``post_expert_norm.py``, ``compiled_norms.py``).

CPU: the written-out backward math of the compiled regions against autograd of their forward math, the
``main_grad`` eligibility rules and the switch. GPU: the Triton ``post_expert_norm`` backward and the compiled
regions with the switch on against the same calls with it off (input gradients, the weight gradient as it would
land in ``main_grad``, determinism, the fallback without a ``main_grad``); on gfx1250 their forward is Primus's Triton
forward (``norm_fwd_kernels.py``), checked against the eager formula.
"""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.core.transformer.muse_spark import compiled_norms as cn
from primus.backends.megatron.core.transformer.muse_spark import norm_wgrad_accum as nwa
from primus.backends.megatron.core.transformer.muse_spark.centered_norm import (
    centered_gain,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _close(got, want, rtol):
    got, want = got.double(), want.double()
    err = float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))
    assert err <= rtol, err


# ---- CPU: the backward math against autograd ----


@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_centered_norm_backward_math_matches_autograd(dtype, tol):
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(2, 37, 96, generator=gen).to(dtype).requires_grad_()
    w = (torch.randn(96, generator=gen) * 0.1).to(dtype).requires_grad_()
    g = torch.randn(2, 37, 96, generator=gen).to(dtype)
    gain = (w + 1.0).float()  # centered_gain: 1 + w in the weight's dtype, as HF
    dx_ref, dw_ref = torch.autograd.grad(cn.centered_norm_math(x, gain, 1e-5), (x, w), g)
    main = torch.full((96,), 0.25)
    dx = cn.centered_norm_bwd_accum_math(x.detach(), gain.detach(), g, 1e-5, main, w.dtype)
    assert dx.dtype == dtype
    _close(dx, dx_ref, tol)
    _close(main - 0.25, dw_ref.float(), tol)


@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("with_post_weight", [False, True])
@pytest.mark.parametrize("gate_init", [-0.9, 3.0])  # 3.0: the alpha clamp at 1e-3 is active in most columns
def test_gated_residual_backward_math_matches_autograd(dtype, tol, with_post_weight, gate_init):
    gen = torch.Generator().manual_seed(2)
    t, h, temperature = 41, 96, 0.3
    branch = torch.randn(t, h, generator=gen).to(dtype).requires_grad_()
    residual = torch.randn(t, h, generator=gen).to(dtype).requires_grad_()
    gate = (gate_init + 0.3 * torch.randn(h, generator=gen)).requires_grad_()  # fp32, as the module keeps it
    post_weight = (
        (torch.randn(h, generator=gen) * 0.1).to(dtype).requires_grad_() if with_post_weight else None
    )
    g = torch.randn(t, h, generator=gen).to(dtype)
    post_gain = (post_weight + 1.0).float() if with_post_weight else None  # centered_gain
    out = cn.gated_residual_math(branch, residual, gate, post_gain, temperature, 1e-6)
    inputs = (branch, residual, gate) + ((post_weight,) if with_post_weight else ())
    want = torch.autograd.grad(out, inputs, g)
    gate_main = torch.zeros(h)
    post_main = torch.zeros(h) if with_post_weight else None
    d_branch, d_residual = cn.gated_residual_bwd_accum_math(
        branch.detach(),
        residual.detach(),
        gate.detach(),
        post_gain.detach() if with_post_weight else None,
        g,
        temperature,
        1e-6,
        gate_main,
        post_main,
        post_weight.dtype if with_post_weight else None,
    )
    _close(d_branch, want[0], tol)
    _close(d_residual, want[1], tol)
    _close(gate_main, want[2], tol)
    if with_post_weight:
        _close(post_main, want[3].float(), tol)


# ---- CPU: eligibility and the switch ----


def test_a_compiled_region_has_room_for_its_variants_at_changing_shapes(monkeypatch):
    """A region compiles once per variant of its argument types and again, dynamic, once a shape
    changes (variable-length batches): five variants at changing lengths are ten graphs, above
    Dynamo's default limit of 8, which ``fullgraph=True`` turns into a hard failure."""
    import torch._dynamo

    real = torch.compile
    monkeypatch.setattr(cn.torch, "compile", lambda fn, **kw: real(fn, backend="eager", **kw))  # no codegen
    monkeypatch.setattr(cn, "_COMPILED", {})
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)

    def region(x, a=None, b=None, c=None):
        for extra in (a, b, c):
            if extra is not None:
                x = x * extra
        return x + 1.0

    t = torch.full((4,), 2.0)
    variants = [(), (t,), (None, t), (t, t), (None, None, t)]
    for seq in (6, 9, 12):
        for extra in variants:
            out = cn.compiled(region)(torch.ones(seq, 4), *extra)
            assert out.shape == (seq, 4) and out[0, 0] == 1.0 + 2.0 ** sum(e is not None for e in extra)
    assert torch._dynamo.config.recompile_limit == cn.RECOMPILE_LIMIT


def _param(shape=(8,), device="cpu", dtype=torch.bfloat16, main_dtype=torch.float32, main_shape=None):
    p = torch.nn.Parameter(torch.zeros(shape, device=device, dtype=dtype))
    p.main_grad = torch.zeros(main_shape or shape, device=device, dtype=main_dtype)
    p.grad_added_to_main_grad = False
    return p


def test_accum_target_needs_a_usable_main_grad():
    assert nwa.accum_target(None) is None
    assert nwa.accum_target(_param()) is None  # CPU
    if torch.cuda.is_available():
        p = _param(device="cuda")
        assert nwa.accum_target(p) is p.main_grad
        assert nwa.accum_target(_param(device="cuda", main_dtype=torch.float16)) is None
        assert nwa.accum_target(_param(device="cuda", main_shape=(9,))) is None
        q = _param(device="cuda")
        del q.grad_added_to_main_grad
        assert nwa.accum_target(q) is None
        r = _param(device="cuda")
        r.requires_grad_(False)
        assert nwa.accum_target(r) is None
    plain = torch.nn.Parameter(torch.zeros(8))
    assert nwa.accum_target(plain) is None


def test_hand_over_marks_the_gradient_as_in_main_grad():
    p = _param()
    g = nwa.hand_over(p)
    assert p.grad_added_to_main_grad is True and g.shape == p.shape and g.dtype == p.dtype


def _gated_cfg(**kw):
    return SimpleNamespace(
        hidden_size=8,
        post_norm_eps=1e-8,
        residual_gate_temperature=0.3,
        residual_gate_init_value=-0.9,
        sequence_parallel=False,
        **kw,
    )


@pytest.mark.parametrize("text, on", [(None, False), ("false", False), ("true", True), (True, True)])
def test_the_switch_is_parsed_strictly(text, on):
    from primus.backends.megatron.core.transformer.muse_spark import norms

    cfg = SimpleNamespace(hidden_size=8, muse_spark_norm_wgrad_accum=text)
    assert norms.MuseSparkCenteredRMSNorm(cfg, 8).wgrad_accum is on
    assert norms.MuseSparkInputScaledRMSNorm(cfg, 8).wgrad_accum is on
    assert norms.MuseSparkGatedResidual(_gated_cfg(muse_spark_norm_wgrad_accum=text), "mlp").wgrad_accum is on


def test_a_switch_typo_raises():
    from primus.backends.megatron.core.transformer.muse_spark import norms

    with pytest.raises(ValueError, match="muse_spark_norm_wgrad_accum"):
        norms.MuseSparkCenteredRMSNorm(SimpleNamespace(hidden_size=8, muse_spark_norm_wgrad_accum="ture"), 8)


def test_the_entry_points_decline_without_a_usable_main_grad():
    x = torch.randn(4, 8)
    w = torch.nn.Parameter(torch.zeros(8))
    assert nwa.centered_norm_accum(x, w, 1e-5) is None
    assert nwa.gated_residual_accum(x, x, w, None, 0.3, 1e-6) is None


# ---- GPU: the Triton post_expert_norm backward ----


@needs_gpu
@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.parametrize("h", [512, 4096])
def test_post_expert_norm_adds_dw_into_main_grad(with_probs, h):
    from primus.backends.megatron.core.transformer.muse_spark.post_expert_norm import (
        post_expert_norm_probs,
    )

    gen = torch.Generator(device="cuda").manual_seed(3)
    t = 1000
    y = torch.randn(t, h, device="cuda", generator=gen).bfloat16().requires_grad_()
    probs = torch.rand(t, device="cuda", generator=gen).requires_grad_() if with_probs else None
    g = torch.randn(t, h, device="cuda", generator=gen).bfloat16()
    w = _param((h,), device="cuda")
    w.data.copy_(torch.randn(h, device="cuda", generator=gen) * 0.1)
    start = torch.randn(h, device="cuda", generator=gen)
    inputs = (y, w) + ((probs,) if with_probs else ())

    want = torch.autograd.grad(post_expert_norm_probs(y, w, probs, 1e-6), inputs, g)

    runs = []
    for _ in range(2):
        w.main_grad.copy_(start)
        w.grad_added_to_main_grad = False
        got = torch.autograd.grad(post_expert_norm_probs(y, w, probs, 1e-6, accum_main_grad=True), inputs, g)
        assert w.grad_added_to_main_grad is True
        assert torch.equal(got[0], want[0])  # dy: the same kernel
        if with_probs:
            assert torch.equal(got[2], want[2])
        runs.append(w.main_grad.clone())
    assert torch.equal(runs[0], runs[1])  # deterministic
    # dw summed in another order than torch.sum, rounded to bf16: within a bf16 step of the reference
    _close(runs[0] - start, want[1].float(), 1e-2)


@needs_gpu
def test_post_expert_norm_without_main_grad_keeps_the_plain_gradient():
    from primus.backends.megatron.core.transformer.muse_spark.post_expert_norm import (
        post_expert_norm_probs,
    )

    gen = torch.Generator(device="cuda").manual_seed(5)
    y = torch.randn(64, 256, device="cuda", generator=gen).bfloat16().requires_grad_()
    w = torch.nn.Parameter((torch.randn(256, device="cuda", generator=gen) * 0.1).bfloat16())
    g = torch.randn(64, 256, device="cuda", generator=gen).bfloat16()
    want = torch.autograd.grad(post_expert_norm_probs(y, w, None, 1e-6), (y, w), g)
    got = torch.autograd.grad(post_expert_norm_probs(y, w, None, 1e-6, accum_main_grad=True), (y, w), g)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


# ---- GPU: the compiled regions ----


def _assert_forward(out, compiled_out, eager_out, x):
    """The accumulating Function's forward: the compiled region's own output, or, where Primus's Triton forward takes
    ``x`` (gfx1250), the eager formula's output up to the fp32 reduction order (one bf16 ulp on a few elements).
    """
    if nwa._fwd_kernels(x) is None:
        assert torch.equal(out, compiled_out)  # the same compiled forward
        return
    diff = (out.detach().double() - eager_out.double()).abs()
    ulp = torch.finfo(torch.bfloat16).eps * eager_out.double().abs().clamp_min(1e-30)
    assert float((diff > ulp).double().mean()) < 1e-3
    assert float(diff.max()) <= float(2 * torch.finfo(torch.bfloat16).eps * eager_out.double().abs().max())


@needs_gpu
def test_centered_norm_accum_against_the_compiled_region():
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(3, 300, 1024, device="cuda", generator=gen).bfloat16().requires_grad_()
    g = torch.randn(3, 300, 1024, device="cuda", generator=gen).bfloat16()
    w = _param((1024,), device="cuda")
    w.data.copy_(torch.randn(1024, device="cuda", generator=gen) * 0.1)
    out_ref = cn.compiled(cn.centered_norm_math)(x, centered_gain(w), 1e-5)
    dx_ref, dw_ref = torch.autograd.grad(out_ref, (x, w), g)
    with torch.no_grad():  # the forward as the autograd.Function runs it: no grad
        out_fwd = cn.compiled(cn.centered_norm_math)(x, centered_gain(w), 1e-5)
        out_eager = cn.centered_norm_math(x, centered_gain(w), 1e-5)
    runs = []
    for _ in range(2):
        w.main_grad.zero_()
        w.grad_added_to_main_grad = False
        out = nwa.centered_norm_accum(x, w, 1e-5)
        _assert_forward(out, out_fwd, out_eager, x)
        out.backward(g)
        assert w.grad_added_to_main_grad is True
        runs.append((x.grad.clone(), w.main_grad.clone()))
        x.grad = None
        w.grad = None
    assert all(torch.equal(a, b) for a, b in zip(runs[0], runs[1]))
    _close(runs[0][0], dx_ref, 1e-2)
    _close(runs[0][1], dw_ref.float(), 1e-2)


@needs_gpu
@pytest.mark.parametrize("with_post_weight", [False, True])
def test_gated_residual_accum_against_the_compiled_region(with_post_weight):
    gen = torch.Generator(device="cuda").manual_seed(11)
    t, h, temperature = 600, 1024, 0.3
    branch = torch.randn(t, h, device="cuda", generator=gen).bfloat16().requires_grad_()
    residual = torch.randn(t, h, device="cuda", generator=gen).bfloat16().requires_grad_()
    g = torch.randn(t, h, device="cuda", generator=gen).bfloat16()
    gate = _param((h,), device="cuda", dtype=torch.float32)
    gate.data.copy_(-0.9 + 0.3 * torch.randn(h, device="cuda", generator=gen))
    post = None
    if with_post_weight:
        post = _param((h,), device="cuda")
        post.data.copy_(torch.randn(h, device="cuda", generator=gen) * 0.1)
    params = (gate,) + ((post,) if with_post_weight else ())
    post_gain = None if post is None else centered_gain(post)
    out_ref = cn.compiled(cn.gated_residual_math)(branch, residual, gate, post_gain, temperature, 1e-6)
    want = torch.autograd.grad(out_ref, (branch, residual) + params, g)
    with torch.no_grad():  # the forward as the autograd.Function runs it: no grad, the gain an fp32 input
        out_fwd = cn.compiled(cn.gated_residual_math)(
            branch, residual, gate, None if post is None else centered_gain(post), temperature, 1e-6
        )
        out_eager = cn.gated_residual_math(
            branch, residual, gate, None if post is None else centered_gain(post), temperature, 1e-6
        )
    runs = []
    for _ in range(2):
        for p in params:
            p.main_grad.zero_()
            p.grad_added_to_main_grad = False
        out = nwa.gated_residual_accum(branch, residual, gate, post, temperature, 1e-6)
        _assert_forward(out, out_fwd, out_eager, branch)
        d_branch, d_residual = torch.autograd.grad(out, (branch, residual), g)
        assert all(p.grad_added_to_main_grad is True for p in params)
        runs.append([d_branch, d_residual] + [p.main_grad.clone() for p in params])
    assert all(torch.equal(a, b) for a, b in zip(runs[0], runs[1]))
    for got, ref in zip(runs[0], want):
        _close(got, ref.float() if got.dtype == torch.float32 else ref, 1e-2)


@needs_gpu
def test_the_centered_norm_module_takes_the_accumulating_path():
    from primus.backends.megatron.core.transformer.muse_spark import norms

    cfg = SimpleNamespace(hidden_size=256, muse_spark_compile_norms=True, muse_spark_norm_wgrad_accum=True)
    norm = norms.MuseSparkCenteredRMSNorm(cfg, 256).cuda()
    x = torch.randn(32, 256, device="cuda").bfloat16().requires_grad_()
    norm.weight.main_grad = torch.zeros(256, device="cuda")
    norm.weight.grad_added_to_main_grad = False
    norm(x).sum().backward()
    assert norm.weight.grad_added_to_main_grad is True and torch.count_nonzero(norm.weight.main_grad) > 0
    # without main_grad: the plain compiled region, gradient in .grad
    plain = norms.MuseSparkCenteredRMSNorm(cfg, 256).cuda()
    plain(x).sum().backward()
    assert plain.weight.grad is not None and not hasattr(plain.weight, "grad_added_to_main_grad")
