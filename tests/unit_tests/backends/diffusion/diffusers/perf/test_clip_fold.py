###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Gradient clip folded into the fused optimizer step, and ``optimizer.impl: auto`` (CPU, plain tensors).

Stated tolerance (clipping): the folded step divides the gradient by ``s = max(1, (norm + 1e-6) / max_norm)`` inside the
fused kernel, the explicit clip multiplies it by ``c = min(1, max_norm / (norm + 1e-6))``. Each is two fp32 roundings, so
the gradient the kernel sees differs by at most 2 ulp per element (measured max: 2, ``test_grad_scale_is_within_two_ulp``);
a not-clipping step is exactly 1.0 on both sides and is bitwise equal. Over a trajectory the ulp differences go through
the Adam normalisation and the model, so the 50-step loss history is compared at 1e-6 relative (measured ~2e-7).
"""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    engine as engine_mod,
)
from primus.backends.diffusion.diffusers.engine.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402


def make(impl="fused", fold=False, max_norm=1.0, **kw):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4))
    eng = DiffusersEngine(
        model,
        EngineConfig(
            lr=1e-3, weight_decay=0.01, max_grad_norm=max_norm, optimizer_impl=impl, fold_grad_clip=fold, **kw
        ),
        extension_points=ExtensionPoints(),
    )
    eng.initialize()
    return eng


def step(eng, i):
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(100 + i)) * 3
    eng.optimizer_zero_grad()
    loss = eng.module(x).pow(2).mean()
    loss.backward()
    return loss.item(), eng.optimizer_step()


def run(eng, n):
    return [step(eng, i) for i in range(n)]


def same_state(a, b):
    for p, q in zip(a.module.parameters(), b.module.parameters()):
        if not torch.equal(p, q):
            return False
        for k in ("exp_avg", "exp_avg_sq", "step"):
            if not torch.equal(a.optimizer.state[p][k], b.optimizer.state[q][k]):
                return False
    return True


def ulp_diff(a, b):
    spacing = torch.nextafter(a.abs(), torch.tensor(float("inf"))) - a.abs()
    return ((a - b).abs() / spacing.clamp_min(1e-45)).max().item()


# ------------------------------------------------------------------ bitwise when not clipping
@pytest.mark.parametrize("impl", ["fused", "local_shard"])
def test_folded_clip_is_bitwise_equal_when_not_clipping(impl):
    ref, fold = make(impl, fold=False, max_norm=1e6), make(impl, fold=True, max_norm=1e6)
    assert fold.fold_grad_clip and not ref.fold_grad_clip
    assert run(ref, 20) == run(fold, 20)  # losses and grad norms, bitwise
    assert same_state(ref, fold)


def test_folded_clip_without_a_max_norm_measures_only():
    ref, fold = make("fused", fold=False, max_norm=None), make("fused", fold=True, max_norm=None)
    assert run(ref, 5) == run(fold, 5) and same_state(ref, fold)


def test_norm_and_scale_leave_the_gradients_alone():
    eng = make("fused", fold=True, max_norm=0.01)
    step(eng, 0)  # the step itself may unscale a CPU kernel's gradients in place; measure on fresh ones
    eng.optimizer_zero_grad()
    eng.module(torch.ones(3, 8)).pow(2).sum().backward()
    params = [p for p in eng.module.parameters()]
    before = [p.grad.clone() for p in params]
    norm, scale = DiffusersEngine._norm_and_scale(params, 0.01)
    assert all(torch.equal(g, p.grad) for g, p in zip(before, params))  # no multiply pass over the gradients
    assert scale.dtype == torch.float32 and scale.item() == pytest.approx(
        (norm.item() + 1e-6) / 0.01, rel=1e-6
    )
    assert norm.item() > 0.01
    assert not hasattr(norm, "full_tensor")  # the gathered norm: gn needs no second all-reduce
    _, none = DiffusersEngine._norm_and_scale(params, 1e9)
    assert none.item() == 1.0  # not clipping: exactly 1.0, a division that changes no bit
    assert DiffusersEngine._norm_and_scale(params, float("inf"))[1] is None


# ------------------------------------------------------------------ within tolerance when clipping
def test_grad_scale_is_within_two_ulp():
    """g * c (explicit clip) against g / s (what the fused kernel does with grad_scale): at most 2 ulp per element."""
    worst = 0.0
    for seed in range(100):
        gen = torch.Generator().manual_seed(seed)
        g = torch.randn(4096, generator=gen) * 10 ** torch.randn(1, generator=gen).item()
        norm = g.norm()
        max_norm = norm * (torch.rand(1, generator=gen).item() * 0.9 + 0.001)  # always clipping
        c = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        s = (norm + 1e-6) / max_norm
        s = torch.where(s > 1.0, s, torch.ones(()))
        worst = max(worst, ulp_diff(g * c, g / s))
    assert worst <= 2.0


@pytest.mark.parametrize("impl", ["fused", "local_shard"])
def test_clipping_first_step_state_is_within_two_ulp(impl):
    ref, fold = make(impl, fold=False, max_norm=0.01), make(impl, fold=True, max_norm=0.01)
    (l0, g0), (l1, g1) = step(ref, 0), step(fold, 0)
    assert l0 == l1 and g0 == g1  # the same norm: the same get_total_norm call as clip_grad_norm_
    assert g0 > 0.01  # it really clipped
    for p, q in zip(ref.module.parameters(), fold.module.parameters()):
        assert ulp_diff(ref.optimizer.state[p]["exp_avg"], fold.optimizer.state[q]["exp_avg"]) <= 2.0
        assert ulp_diff(ref.optimizer.state[p]["exp_avg_sq"], fold.optimizer.state[q]["exp_avg_sq"]) <= 4.0
        torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("max_norm", [0.01, 0.5])
def test_clipping_loss_history_over_50_steps_is_within_1e_6(max_norm):
    ref, fold = make("fused", fold=False, max_norm=max_norm), make("fused", fold=True, max_norm=max_norm)
    a, b = run(ref, 50), run(fold, 50)
    assert any(g > max_norm for _, g in a)  # the clip was active
    for (la, _), (lb, _) in zip(a, b):
        assert abs(la - lb) <= 1e-6 * abs(la)


# ------------------------------------------------------------------ non-finite, pinning, safety conditions
def test_non_finite_norm_still_skips_the_step_when_folded():
    eng = make("fused", fold=True, max_norm=1.0)
    step(eng, 0)
    before = [p.clone() for p in eng.module.parameters()]
    steps_before = eng.global_step
    eng.optimizer_zero_grad()
    eng.module(torch.full((2, 8), float("nan"))).sum().backward()
    gn = eng.optimizer_step()
    assert gn != gn and eng._skipped and eng.global_step == steps_before
    assert all(torch.equal(p, q) for p, q in zip(before, eng.module.parameters()))


def test_non_finite_norm_raises_before_the_step_when_folded_and_skipping_is_off():
    """The MLPerf raise path (skip_nonfinite_grad=False): the error comes before the optimizer step, parameters and
    the step counter are untouched."""
    eng = make("fused", fold=True, max_norm=1.0, skip_nonfinite_grad=False)
    step(eng, 0)
    before = [p.clone() for p in eng.module.parameters()]
    steps_before = eng.global_step
    eng.optimizer_zero_grad()
    eng.module(torch.full((2, 8), float("nan"))).sum().backward()
    with pytest.raises(FloatingPointError, match="non-finite gradient norm"):
        eng.optimizer_step()
    assert eng.global_step == steps_before
    assert all(torch.equal(p, q) for p, q in zip(before, eng.module.parameters()))


def test_fold_is_pinned_off_for_the_foreach_optimizer():
    eng = make("torch", fold=True)
    assert eng.fold_grad_clip is False and "grad_scale" in eng.perf_notes["fold_grad_clip"]
    ref = make("torch", fold=False)
    assert run(ref, 5) == run(eng, 5) and same_state(ref, eng)  # exactly the explicit clip


def test_a_non_fp32_gradient_pins_the_fold_off(caplog):
    """bf16 parameters have bf16 gradients (the Megatron bf16-multiplier lesson): the step clips explicitly, once warned."""

    def bf16(fold):
        return make("fused", fold=fold, max_norm=0.01, dtype=torch.bfloat16)

    eng, ref = bf16(True), bf16(False)
    assert eng.fold_grad_clip  # decided at build time from the impl; the gradient dtype is checked per step
    for e in (eng, ref):
        e.optimizer_zero_grad()
        e.module(torch.ones(2, 8, dtype=torch.bfloat16)).sum().backward()
    with caplog.at_level("WARNING"):
        gn = eng.optimizer_step()
        assert gn == ref.optimizer_step()
    assert (
        "not folded" in caplog.text
        and eng.perf_notes["fold_grad_clip"] == "pinned off at step time: a gradient is not fp32"
    )
    assert same_state(ref, eng)  # exactly the explicit clip


def test_the_step_time_pin_updates_the_perf_record():
    """The record that reaches run_summary and later checkpoints says the fold did not apply."""
    from primus.backends.diffusion.diffusers.perf import policy as pp

    eng = make("fused", fold=True, max_norm=0.01, dtype=torch.bfloat16)
    eng.perf_record = {
        "policy": "performance",
        "values": {pp.K_FOLD: True},
        "sources": {pp.K_FOLD: "policy"},
        "notes": {},
        "pinned": {},
    }
    eng.optimizer_zero_grad()
    eng.module(torch.ones(2, 8, dtype=torch.bfloat16)).sum().backward()
    eng.optimizer_step()
    rec = eng.perf_record
    assert rec["values"][pp.K_FOLD] is False and rec["sources"][pp.K_FOLD] == "pinned"
    assert rec["pinned"][pp.K_FOLD] == "pinned off at step time: a gradient is not fp32"
    assert rec["notes"][pp.K_FOLD] == rec["pinned"][pp.K_FOLD]


def test_fold_off_by_default_everywhere():
    assert EngineConfig().fold_grad_clip is False
    assert EngineConfig.from_sections({}).fold_grad_clip is False


# ------------------------------------------------------------------ optimizer.impl: auto
def test_auto_is_fused_for_plain_parameters():
    eng = make("auto")
    assert eng.optimizer_impl == "fused" and eng.optimizer.param_groups[0]["fused"] is True
    assert eng.perf_notes["optimizer.impl"].startswith("auto -> fused")


def test_auto_falls_back_to_torch_with_a_reason_when_fused_is_unsupported(monkeypatch):
    real = torch.optim.AdamW

    def no_fused(params, *a, **kw):
        if kw.get("fused"):
            raise RuntimeError("fused AdamW needs a CUDA device")
        return real(params, *a, **kw)

    monkeypatch.setattr(engine_mod.torch.optim, "AdamW", no_fused)
    eng = make("auto", fold=True)
    assert eng.optimizer_impl == "torch" and "not supported" in eng.perf_notes["optimizer.impl"]
    assert (
        eng.fold_grad_clip is False and "grad_scale" in eng.perf_notes["fold_grad_clip"]
    )  # the fold follows the pin


def test_explicit_impl_is_never_resolved():
    assert make("torch").optimizer_impl == "torch" and not make("torch").perf_notes
    eng = make("local_shard")
    assert eng.optimizer_impl == "local_shard" and type(eng.optimizer).__name__ == "LocalShardAdamW"


def test_a_checkpoint_resume_keeps_the_resolved_impl(tmp_path):
    eng = make("auto")
    run(eng, 2)
    eng.save_checkpoint(str(tmp_path / "c"), global_step=2, async_save=False)
    other = make("auto")
    other.load_checkpoint(str(tmp_path / "c"))
    assert other.optimizer.param_groups[0]["fused"] is True and other.global_step == eng.global_step
    run(eng, 1)
    run(other, 0)
    assert other.perf_record is None  # not set outside a trainer


def _record(policy="performance", **values):
    return {"policy": policy, "values": dict(values), "sources": {}, "notes": {}, "pinned": {}}


def _resume(tmp_path, saved, current):
    eng = make("fused")
    eng.perf_record = saved
    run(eng, 1)
    eng.save_checkpoint(str(tmp_path / "c"), global_step=1, async_save=False)
    other = make("fused")
    other.perf_record = current
    other.load_checkpoint(str(tmp_path / "c"))
    return other


def test_resume_under_a_changed_policy_warns_with_the_diff_and_records_it(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        other = _resume(
            tmp_path,
            _record("performance", **{"optimizer.impl": "local_shard", "x": 1}),
            _record("conservative", **{"optimizer.impl": "torch", "x": 1}),
        )
    assert other.global_step == 1  # not refused
    diff = other.perf_record["resumed_diff"]["changed"]
    assert diff == {"policy": ["performance", "conservative"], "optimizer.impl": ["local_shard", "torch"]}
    text = caplog.text
    assert "different perf policy" in text and "'local_shard' -> 'torch'" in text and "x:" not in text


def test_resume_under_the_same_policy_records_nothing(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        other = _resume(tmp_path, _record(a=1), _record(a=1))
    assert "resumed_diff" not in other.perf_record and "perf policy" not in caplog.text


def test_resume_from_a_checkpoint_without_a_record_is_unknown(tmp_path):
    other = _resume(tmp_path, None, _record(a=1))
    assert "unknown" in other.perf_record["resumed_diff"]
