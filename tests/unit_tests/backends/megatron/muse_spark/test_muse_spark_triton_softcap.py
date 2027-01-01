###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPU tests: the Triton logit soft-cap (alone and inside the deferred cross entropy) against the eager ops,
its one-time bitwise checks, and how MuseSparkModel picks a path."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.core")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from megatron.core.models.common.language_module import language_module  # noqa: E402
from megatron.core.models.gpt.gpt_model import GPTModel  # noqa: E402

from primus.backends.megatron.core.fusions import bitwise_check  # noqa: E402
from primus.backends.megatron.core.models.muse_spark import (  # noqa: E402
    muse_spark_model as msm,
)
from primus.backends.megatron.core.models.muse_spark import (  # noqa: E402
    softcap_kernels as sk,
)
from primus.backends.megatron.patches.te_patches import (  # noqa: E402
    cross_entropy_deferred_patches as dce,
)

CAP, MULT = 20.0, 0.17677669529663687
DEV = torch.device("cuda")


@pytest.fixture(autouse=True)
def _fresh_checks(monkeypatch):
    monkeypatch.setattr(bitwise_check, "_results", {})


def _logits(rows, vocab, seed=0):
    torch.manual_seed(seed)
    return (torch.randn(rows, vocab, device=DEV) * 300).bfloat16()


def _softcap_grad_formula(x, g):
    """The eager soft-cap's gradient, each autograd step rounded to bf16 (aten.tanh_backward rounds 1 - t^2 where
    the installed torch does)."""
    r = lambda t: t.bfloat16().float()  # noqa: E731
    t3 = r(torch.tanh(r(r(x.float() * MULT) / CAP)))
    dt = 1 - t3 * t3
    g2 = r(r(g.float() * CAP) * (r(dt) if sk.tanh_backward_rounds(x.device) else dt))
    return r(r(g2 / CAP) * MULT).bfloat16()


def _deferred_ce(round_once):
    """The patched te_parallel_cross_entropy, with the deferred cross entropy standing in for TE."""
    return dce.make_deferred_cross_entropy(
        lambda x, y, tp, cg: dce.DeferredCrossEntropy.apply(x, y, round_once), round_once
    )


@pytest.mark.parametrize("vocab", [4096, 5000])
def test_fused_softcap_is_bitwise_the_eager_ops(vocab):
    x = _logits(64, vocab)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    za, zb = sk.fused_softcap(a, MULT, CAP), msm.softcap_logits(b, MULT, CAP)
    assert torch.equal(za, zb)
    g = torch.randn_like(za.float()).bfloat16()
    za.backward(g)
    assert torch.equal(a.grad, _softcap_grad_formula(x, g))
    if x.numel() % sk.CHECK_BLOCK == 0:
        # eager autograd only where its tanh_backward is right (see sk.CHECK_BLOCK)
        zb.backward(g)
        assert torch.equal(a.grad, b.grad)


def test_tz_table_holds_the_kernels_t3_and_z():
    v = torch.arange(65536, dtype=torch.int32, device=DEV).to(torch.int16).view(torch.bfloat16)
    tz = sk.softcap_tz_table(MULT, CAP, DEV)
    assert tz.dtype == torch.int32 and tz.shape == (65536,) and sk.softcap_tz_table(MULT, CAP, DEV) is tz
    t3 = (tz >> 16).to(torch.int16).view(torch.bfloat16)
    z = (tz & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    ok = ~v.isnan()
    # every pattern: z is the forward kernel's, and z = round(t3 * cap)
    assert torch.equal(z[ok].view(torch.int16), sk.fused_softcap(v, MULT, CAP)[ok].view(torch.int16))
    assert torch.equal(z[ok].view(torch.int16), (t3[ok].float() * CAP).bfloat16().view(torch.int16))


@pytest.mark.parametrize("round_once", [False, True])
@pytest.mark.parametrize("vocab", [5000, 50257])
def test_softcap_cross_entropy_is_bitwise_softcap_then_deferred_ce(vocab, round_once):
    S, B = 48, 2
    x = _logits(S * B, vocab).view(S, B, vocab)
    target = torch.randint(0, vocab, (S, B), device=DEV)
    target[::7] = -100
    upstream = torch.rand(S, B, device=DEV)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    la = sk.softcap_cross_entropy(
        a * 1, target, MULT, CAP, round_once
    )  # the backward writes dx over its input
    lb = dce.DeferredCrossEntropy.apply(sk.fused_softcap(b, MULT, CAP), target, round_once)
    assert torch.equal(la, lb)
    (la * upstream).sum().backward()
    (lb * upstream).sum().backward()
    assert torch.equal(a.grad, b.grad)


def _te_ce():
    """Megatron's te_parallel_cross_entropy as the patches leave it where the installed TE builds the gradient in
    backward: TE (with overwrite_input where it has it), tagged by the deferred cross-entropy patch."""
    te_ce = pytest.importorskip("transformer_engine.pytorch.cross_entropy")
    if not dce.te_defers_gradient():
        pytest.skip("the installed TE does not build the cross-entropy gradient in backward")
    from primus.backends.megatron.patches.te_patches.cross_entropy_overwrite_patches import (
        make_overwrite_input_cross_entropy,
        supports_overwrite_input,
    )

    def te(logits, labels, tp_group, is_cg_capturable=False):
        return te_ce.parallel_cross_entropy(logits, labels, 0.0, False, tp_group, -100, is_cg_capturable)

    if supports_overwrite_input(te_ce.parallel_cross_entropy):
        te = make_overwrite_input_cross_entropy(te, te_ce.parallel_cross_entropy)
    return dce.tag_te_deferred(te)


def _bits(t):
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


@pytest.mark.parametrize("vocab", [5000, 202048])
def test_softcap_cross_entropy_is_bitwise_softcap_then_te(vocab, require_bitwise):
    ce = _te_ce()
    S, B = 24, 2
    x = _logits(S * B, vocab).view(S, B, vocab)
    target = torch.randint(0, vocab, (S, B), device=DEV)
    target[::7] = -100
    # negative ones too: TE's gradient of an ignored row is +0 whatever the upstream
    upstream = torch.randn(S, B, device=DEV)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    la = sk.softcap_cross_entropy(a * 1, target, MULT, CAP, True, zero_ignored=True)
    lb = ce(sk.fused_softcap(b, MULT, CAP), target, None)
    (la * upstream).sum().backward()
    (lb * upstream).sum().backward()
    assert not _bits(a.grad[::7]).any(), "ignored rows: +0"
    require_bitwise(
        torch.equal(_bits(la), _bits(lb)) and torch.equal(_bits(a.grad), _bits(b.grad)),
        "soft-cap + TE cross entropy",
    )
    require_bitwise(
        sk.softcap_cross_entropy_matches(x, target, MULT, CAP, True, ce, None, zero_ignored=True),
        "muse_spark_softcap_cross_entropy",
    )


def _gluon():
    try:
        from primus.backends.megatron.core.models.muse_spark import softcap_gluon
    except ImportError:
        pytest.skip("the installed Triton has no Gluon")
    if not softcap_gluon.is_gfx1250():
        pytest.skip("the Gluon soft-cap kernels serve gfx1250")
    return softcap_gluon


def test_gluon_tables_hold_for_the_muse_spark_cap():
    sg = _gluon()
    tz = sk.softcap_tz_table(MULT, CAP, DEV)
    half = sg._t3_half(tz)
    assert half is not None and half.shape == (32768,)
    assert torch.equal(half.view(torch.int16), ((tz[:32768] >> 16).to(torch.int16)))
    assert sg._rcap_ok(CAP, DEV)
    assert sg.usable(torch.empty(1, 202048, dtype=torch.bfloat16, device=DEV), CAP, tz)
    assert not sg.usable(torch.empty(1, 5000, dtype=torch.bfloat16, device=DEV), CAP, tz)
    assert not sg.usable(torch.empty(1, 50257, dtype=torch.bfloat16, device=DEV), CAP, tz)
    assert not sg.usable(torch.empty(1, 202048, dtype=torch.bfloat16, device=DEV), 2 * sg.MAX_CAP, tz)


@pytest.mark.parametrize("scale", [2.0, 300.0])
@pytest.mark.parametrize("round_once, zero_ignored", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("vocab", [65536, 202112])
def test_gluon_kernels_are_bitwise_the_triton_kernels(monkeypatch, vocab, round_once, zero_ignored, scale):
    _gluon()
    rows = 300
    torch.manual_seed(1)
    x = (torch.randn(rows, vocab, device=DEV) * scale).bfloat16()
    target = torch.randint(0, vocab, (rows,), device=DEV)
    target[::7] = -100
    upstream = torch.randn(rows, device=DEV)

    def run():
        a = x.clone().requires_grad_()
        loss = sk.softcap_cross_entropy(a * 1, target, MULT, CAP, round_once, zero_ignored)
        (loss * upstream).sum().backward()
        return loss, a.grad

    monkeypatch.setattr(sk, "_lds_kernels", lambda *a: None)
    assert sk._gluon_kernels(x, CAP, sk.softcap_tz_table(MULT, CAP, DEV)) is not None
    loss, grad = run()
    monkeypatch.setattr(sk, "_gluon_kernels", lambda *a: None)
    loss0, grad0 = run()
    assert torch.equal(_bits(loss), _bits(loss0)) and torch.equal(_bits(grad), _bits(grad0))


def _flydsl():
    turbo = sk._turbo()
    if turbo is None:
        pytest.skip("the installed Primus-Turbo has no soft-capped cross entropy kernels")
    if not turbo[0](torch.empty(1, 202048, dtype=torch.bfloat16, device=DEV), CAP):
        pytest.skip("Primus-Turbo's soft-capped cross entropy kernels serve gfx1250")


def test_flydsl_gate_for_the_muse_spark_cap():
    _flydsl()
    tz = sk.softcap_tz_table(MULT, CAP, DEV)
    half = sk._t3_half(tz)
    assert half is not None and half.shape == (32768,)
    assert torch.equal(half.view(torch.int16), ((tz[:32768] >> 16).to(torch.int16)))
    assert sk._lds_kernels(torch.empty(1, 202048, dtype=torch.bfloat16, device=DEV), MULT, CAP) is not None
    assert sk._lds_kernels(torch.empty(1, 5000, dtype=torch.bfloat16, device=DEV), MULT, CAP) is None
    assert sk._lds_kernels(torch.empty(1, 50257, dtype=torch.bfloat16, device=DEV), MULT, CAP) is None
    assert sk._lds_kernels(torch.empty(1, 202048, dtype=torch.bfloat16, device=DEV), MULT, 64.0) is None


def _run_softcap_ce(x, target, upstream, round_once, zero_ignored, compiled=False):
    def step(a):
        return sk.softcap_cross_entropy(a * 1, target, MULT, CAP, round_once, zero_ignored) * upstream

    a = x.clone().requires_grad_()
    if compiled:
        torch._dynamo.reset()
        step = torch.compile(step, fullgraph=True)
    loss = step(a)
    loss.sum().backward()
    return loss.detach(), a.grad


@pytest.mark.parametrize("scale", [2.0, 300.0])
@pytest.mark.parametrize("round_once, zero_ignored", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("vocab", [65536, 202112])
def test_flydsl_kernels_are_bitwise_the_triton_kernels(monkeypatch, vocab, round_once, zero_ignored, scale):
    _flydsl()
    rows = 300
    torch.manual_seed(1)
    x = (torch.randn(rows, vocab, device=DEV) * scale).bfloat16()
    target = torch.randint(0, vocab, (rows,), device=DEV)
    target[::7] = -100
    upstream = torch.randn(rows, device=DEV)
    assert sk._lds_kernels(x, MULT, CAP) is not None
    loss, grad = _run_softcap_ce(x, target, upstream, round_once, zero_ignored)
    monkeypatch.setattr(sk, "_lds_kernels", lambda *a: None)
    monkeypatch.setattr(sk, "_gluon_kernels", lambda *a: None)
    loss0, grad0 = _run_softcap_ce(x, target, upstream, round_once, zero_ignored)
    assert torch.equal(_bits(loss), _bits(loss0)) and torch.equal(_bits(grad), _bits(grad0))


@pytest.mark.parametrize("vocab", [5000, 202112])
def test_softcap_cross_entropy_under_torch_compile(monkeypatch, vocab):
    """One graph (no break) for the forward, and its compiled backward; the forward / backward ops still take the
    FlyDSL kernels on gfx1250, with the eager bits."""
    torch.manual_seed(2)
    x = (torch.randn(64, vocab, device=DEV) * 50).bfloat16()
    target = torch.randint(0, vocab, (64,), device=DEV)
    target[::5] = -100
    upstream = torch.randn(64, device=DEV)
    taken = []
    lds_kernels = sk._lds_kernels
    monkeypatch.setattr(sk, "_lds_kernels", lambda *a: taken.append(lds_kernels(*a)) or taken[-1])
    loss, grad = _run_softcap_ce(x, target, upstream, False, False)
    n_eager = len(taken)
    loss_c, grad_c = _run_softcap_ce(x, target, upstream, False, False, compiled=True)
    assert torch.equal(_bits(loss_c), _bits(loss)) and torch.equal(_bits(grad_c), _bits(grad))
    assert len(taken) == 2 * n_eager
    assert taken[n_eager:] == taken[:n_eager]


def test_checks_accept_the_kernels_and_reject_a_mismatch():
    x = _logits(32 * 2, 3000).view(32, 2, 3000)
    target = torch.randint(0, 3000, (32, 2), device=DEV)
    assert sk.softcap_matches_eager(x, MULT, CAP, msm._apply_softcap)
    assert sk.softcap_cross_entropy_matches(x, target, MULT, CAP, True, _deferred_ce(True), None)
    assert sk.softcap_cross_entropy_matches(x, target, MULT, CAP, False, _deferred_ce(False), None)
    # another cap is another case; a wrong reference or the other rounding is refused
    assert not sk.softcap_matches_eager(x, MULT, 30.0, lambda t, m, c: msm._apply_softcap(t, m, c) * 2)
    assert not sk.softcap_cross_entropy_matches(x, target, MULT, 30.0, True, _deferred_ce(False), None)


def _model(**cfg):
    m = object.__new__(msm.MuseSparkModel)
    torch.nn.Module.__init__(m)
    m.config = SimpleNamespace(
        use_mup=False, mup_output_mult=1.0, output_logit_multiplier=MULT, final_logit_softcapping=CAP, **cfg
    )
    m.pg_collection = SimpleNamespace(tp=None)
    m.triton_softcap = True
    m._muse_defer_softcap = False
    return m


@pytest.mark.parametrize("round_once", [False, True])
def test_model_defers_the_softcap_into_the_cross_entropy_once(monkeypatch, round_once):
    monkeypatch.setattr(language_module, "te_parallel_cross_entropy", _deferred_ce(round_once))
    m = _model()
    x = _logits(32 * 2, 3000).view(32, 2, 3000)
    labels = torch.randint(0, 3000, (2, 32), device=DEV)
    # not deferred: the Triton soft-cap, bitwise the eager one
    assert torch.equal(m._scale_logits(x), msm.softcap_logits(x, MULT, CAP))
    m._muse_defer_softcap = True
    tagged = m._scale_logits(x.clone())
    assert not m._muse_defer_softcap and tagged.__dict__["_muse_pending_softcap"] == (MULT, CAP)
    assert torch.equal(m._scale_logits(x), sk.fused_softcap(x, MULT, CAP))  # later calls are not deferred
    loss = m.compute_language_model_loss(labels, tagged)
    assert "_muse_pending_softcap" not in tagged.__dict__
    want = sk.softcap_cross_entropy(x.clone(), labels.t().contiguous(), MULT, CAP, round_once)
    assert loss.shape == (2, 32) and torch.equal(loss, want.t().contiguous())


def test_model_folds_the_softcap_into_te_that_builds_the_gradient_itself(monkeypatch, require_bitwise):
    monkeypatch.setattr(language_module, "te_parallel_cross_entropy", _te_ce())
    seen = _record_parent_loss(monkeypatch)
    m = _model()
    x = _logits(32 * 2, 3000).view(32, 2, 3000)
    labels = torch.randint(0, 3000, (2, 32), device=DEV)
    labels[0, 5] = -100
    tagged = x.clone()
    tagged.__dict__["_muse_pending_softcap"] = (MULT, CAP)
    loss = m.compute_language_model_loss(labels, tagged)
    # the fused soft-cap + cross entropy, not the soft-cap then TE
    require_bitwise(not seen, "muse_spark_softcap_cross_entropy")
    want = sk.softcap_cross_entropy(x.clone(), labels.t().contiguous(), MULT, CAP, True, zero_ignored=True)
    assert torch.equal(loss, want.t().contiguous())


def test_postprocess_decides_the_deferral_without_forward(monkeypatch):
    """The combined 1F1B schedule (expert-parallel all-to-all overlap) calls _postprocess, not forward."""
    seen = []
    monkeypatch.setattr(GPTModel, "_postprocess", lambda self, **kw: seen.append(self._muse_defer_softcap))
    monkeypatch.setattr(msm.MuseSparkModel, "_softcap_into_loss", lambda self: True)
    m = _model()
    m._postprocess(hidden_states=None, labels=torch.zeros(2, 4, device=DEV))
    m._postprocess(hidden_states=None, labels=None)
    assert seen == [True, False] and not m._muse_defer_softcap
    monkeypatch.setattr(msm.MuseSparkModel, "_softcap_into_loss", lambda self: False)
    m._postprocess(hidden_states=None, labels=torch.zeros(2, 4, device=DEV))
    assert seen[-1] is False


def _record_parent_loss(monkeypatch):
    seen = []
    monkeypatch.setattr(
        GPTModel, "compute_language_model_loss", lambda self, labels, z: seen.append(z) or z.float().sum()
    )
    return seen


def test_model_cross_entropy_falls_back_for_ineligible_logits(monkeypatch):
    monkeypatch.setattr(language_module, "te_parallel_cross_entropy", _deferred_ce(True))
    seen = _record_parent_loss(monkeypatch)
    m = _model()
    # not contiguous: the deferred cross entropy does not take it
    x = _logits(16 * 2, 1000).view(16, 2, 1000)[:, :, :999]
    x.__dict__["_muse_pending_softcap"] = (MULT, CAP)
    m.compute_language_model_loss(torch.zeros(2, 16, dtype=torch.long, device=DEV), x)
    assert len(seen) == 1 and torch.equal(seen[0], msm.softcap_logits(x, MULT, CAP))


def test_model_keeps_the_eager_softcap_when_the_check_fails(monkeypatch):
    monkeypatch.setattr(language_module, "te_parallel_cross_entropy", _deferred_ce(True))
    monkeypatch.setattr(sk, "softcap_matches_eager", lambda *a: False)
    fused = []
    monkeypatch.setattr(sk, "fused_softcap", lambda *a: fused.append(1))
    monkeypatch.setattr(sk, "softcap_cross_entropy", lambda *a: fused.append(1))
    seen = _record_parent_loss(monkeypatch)
    m = _model()
    x = _logits(16 * 2, 1000).view(16, 2, 1000)
    assert torch.equal(m._scale_logits(x), msm.softcap_logits(x, MULT, CAP))
    x.__dict__["_muse_pending_softcap"] = (MULT, CAP)
    m.compute_language_model_loss(torch.zeros(2, 16, dtype=torch.long, device=DEV), x)
    assert not fused and torch.equal(seen[0], msm.softcap_logits(x, MULT, CAP))
