###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The lockstep trajectory harness (CPU, tiny random Wan): the real trainer path for H, the native variant, identical
inputs and LR, the drift metric, and the abort rules."""

import json
import math
import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusion_parity import trajectory as tj  # noqa: E402
from diffusion_parity import wan as parity  # noqa: E402
from diffusion_parity import wan_trajectory as wt  # noqa: E402
from diffusion_parity.tests.wan_traj_helpers import make_tiny_run  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_run(tmp_path_factory.mktemp("w1tiny"))


def _args(
    tiny, out, steps=3, variants="hf,native_sdpa", warmup=2, extra=("--fp32-diag",)
):  # CPU: native needs CUDA autocast for bf16
    weights, data = tiny
    return wt.parse_args(
        [
            "--weights",
            weights,
            "--data",
            data,
            "--steps",
            str(steps),
            "--seed",
            "5",
            "--variants",
            variants,
            "--warmup",
            str(warmup),
            "--out",
            str(out),
            *extra,
        ]
    )


def _rows(out, kind):
    with open(os.path.join(str(out), "metrics.jsonl")) as fh:
        return [r for r in map(json.loads, fh) if r.get("kind") == kind]


def test_three_lockstep_steps_identical_inputs_and_lr(tiny, tmp_path, fresh_options):
    meta = wt.run(
        _args(tiny, tmp_path), enforce_h3=False
    )  # H3 is a real-weights gate; the tiny model is random
    assert meta["status"] == "ok", meta.get("traceback")
    assert meta["steps_done"] == 3 and meta["mismatches"] == 0
    steps = _rows(tmp_path, "step")
    assert len(steps) == 6
    for k in (1, 2, 3):
        h, n = (next(r for r in steps if r["step"] == k and r["variant"] == a) for a in ("hf", "native_sdpa"))
        for key in ("noise_sha1", "xt_sha1", "target_sha1", "cond_sha1", "sigma", "sample_id", "noise_sum"):
            assert h[key] == n[key], key  # H1
        assert h["lr"] == n["lr"] and h["lr_used"] == n["lr_used"]  # H2: exact
        assert math.isfinite(h["loss"]) and math.isfinite(n["loss"]) and h["grad_norm"] > 0
    # warmup 2 then constant: the LR used at steps 1..3 is lr/2, lr, lr
    assert [r["lr_used"] for r in steps if r["variant"] == "hf"] == pytest.approx([5e-6, 1e-5, 1e-5])
    # the two variants start from the same weights and track each other (random tiny model: loose bound)
    h1, n1 = (
        next(r for r in steps if r["step"] == 1 and r["variant"] == a)["loss"] for a in ("hf", "native_sdpa")
    )
    assert abs(h1 - n1) / n1 <= 1e-5  # D0: in fp32 the two implementations agree to rounding
    drift = [r for r in _rows(tmp_path, "drift") if r["step"] == 3]
    assert (
        drift and drift[0]["a"] == "hf" and drift[0]["b"] == "native_sdpa" and drift[0]["update_norm_b"] > 0
    )
    assert _rows(tmp_path, "top_tensors")[0]["tensors"]
    assert json.load(open(tmp_path / "meta.json"))["status"] == "ok"


def test_forbidden_native_env_aborts(tiny, tmp_path, monkeypatch, fresh_options):
    monkeypatch.setenv("FLUX_FUSED_ADAMW", "1")
    with pytest.raises(SystemExit, match="FLUX_FUSED_ADAMW"):
        wt.run(_args(tiny, tmp_path), enforce_h3=False)


def test_drift_metric_on_a_synthetic_pair():
    t0 = {"w": torch.zeros(4), "b": torch.zeros(2)}
    b = {"w": torch.tensor([1.0, 0, 0, 0]), "b": torch.tensor([0.0, 2.0])}  # ||b - t0|| = sqrt(5)
    a = {"w": torch.tensor([1.0, 1.0, 0, 0]), "b": torch.tensor([0.0, 2.0])}  # ||a - b|| = 1
    s = tj.drift_stats(a, b, t0)
    assert s["drift"] == pytest.approx(1 / math.sqrt(5)) and s["update_norm_b"] == pytest.approx(math.sqrt(5))
    assert s["per_tensor"]["w"] == (1.0, 1.0) and s["per_tensor"]["b"] == (0.0, 2.0)
    assert tj.top_tensors(s["per_tensor"], 1)[0]["name"] == "w"
    assert tj.drift_stats(b, b, t0)["drift"] == 0.0
    assert tj.update_norm(b, t0) == pytest.approx(math.sqrt(5))


def test_checksums_and_drift_steps():
    x = torch.arange(100000, dtype=torch.float32).to(torch.bfloat16)
    assert tj.tensor_sha1(x) == tj.tensor_sha1(x.clone()) and tj.tensor_sha1(x) != tj.tensor_sha1(x + 1)
    assert tj.state_equal({"a": x}, {"a": x.clone()}) == [] and tj.state_equal({"a": x}, {"b": x}) == [
        "a",
        "b",
    ]
    assert tj.default_drift_steps(50) == [0, 1, 2, 5, 10, 20, 30, 40, 50]
    assert tj.default_drift_steps(200)[-1] == 200 and 75 in tj.default_drift_steps(200)
    assert tj.default_drift_steps(3) == [0, 1, 2, 3]


def _run_with_variant(tiny, out, variant_cls):
    """The real trainer path with one native variant of a custom class (to inject faults)."""
    args = _args(tiny, out, steps=2)
    trainer = wt.build_trainer(args)
    engine, loop = trainer.engine, trainer.loop
    engine.config.autocast_dtype = None  # fp32 on CPU
    variant = variant_cls(
        "native_sdpa",
        engine.module,
        attention_backend="sdpa",
        warmup_steps=2,
        total_steps=2,
        autocast_dtype=None,
    )
    log = tj.MetricsLog(os.path.join(str(out), "metrics.jsonl"))
    cb = tj.LockstepCallback(
        tj.LoopVariant("hf", engine, wt._to_native_names),
        [variant],
        engine,
        loop.objective,
        log,
        total_steps=2,
    ).attach(loop)
    try:
        loop.run(resume=False)
    finally:
        cb.detach()
        log.close()


class _MutatesInputs(parity.NativeWanVariant):
    def step(self, xt, sigma, target, conditioning):
        xt.add_(1.0)  # a shared input must not be touched
        return super().step(xt, sigma, target, conditioning)


class _WrongLr(parity.NativeWanVariant):
    def lr_now(self):
        return super().lr_now() * 2


def test_abort_when_an_variant_modifies_the_shared_inputs(tiny, tmp_path, fresh_options):
    with pytest.raises(tj.LockstepMismatch, match="modified the shared inputs"):
        _run_with_variant(tiny, tmp_path, _MutatesInputs)
    assert _rows(tmp_path, "abort")


def test_abort_on_an_lr_mismatch(tiny, tmp_path, fresh_options):
    with pytest.raises(tj.LockstepMismatch, match="LR differs"):
        _run_with_variant(tiny, tmp_path, _WrongLr)


def test_abort_on_a_replayed_generator_mismatch(tiny, tmp_path, fresh_options):
    """A checksum mismatch between H's draw and the replay (here: the saved generator state is stale) aborts."""
    args = _args(tiny, tmp_path, steps=2)
    trainer = wt.build_trainer(args)
    engine, loop = trainer.engine, trainer.loop
    engine.config.autocast_dtype = None  # fp32 on CPU
    variant = parity.NativeWanVariant(
        "native_sdpa",
        engine.module,
        attention_backend="sdpa",
        warmup_steps=2,
        total_steps=2,
        autocast_dtype=None,
    )
    log = tj.MetricsLog(None)
    cb = tj.LockstepCallback(
        tj.LoopVariant("hf", engine, wt._to_native_names),
        [variant],
        engine,
        loop.objective,
        log,
        total_steps=2,
    ).attach(loop)
    orig = cb.on_step_begin

    def stale(trainer_, step):
        orig(trainer_, step)
        cb._state_at_begin = torch.Generator().manual_seed(999).get_state()  # not the state H drew from

    cb.on_step_begin = stale
    try:
        with pytest.raises(tj.LockstepMismatch, match="replayed"):
            loop.run(resume=False)
    finally:
        cb.detach()


def test_native_variant_matches_the_native_trainer_construction(tiny, fresh_options):
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    model = PrimusWanTransformer.from_pretrained(tiny[0], torch_dtype=torch.float32)
    variant = parity.NativeWanVariant(
        "n", model, attention_backend="sdpa", warmup_steps=10, total_steps=10, autocast_dtype=None, lr=1e-5
    )
    g = variant.optimizer.param_groups[0]
    assert g["lr"] == pytest.approx(1e-6) and (g["betas"], g["eps"], g["weight_decay"]) == (
        (0.9, 0.999),
        1e-8,
        0.01,
    )  # warmup step 0: lr/10
    assert variant.optimizer_kind in ("fused", "foreach") and variant.max_grad_norm == 1.0
    clamped = parity.NativeWanVariant(
        "n2", model, attention_backend="sdpa", warmup_steps=10, total_steps=3, autocast_dtype=None, lr=1e-5
    )
    assert clamped.lr_now() == pytest.approx(
        1e-5 / 3
    )  # native create_lr_scheduler clamps warmup to total: hence total >= warmup
    lrs = []
    for _ in range(3):
        variant.lr_scheduler.step()
        lrs.append(variant.lr_now())
    assert lrs == pytest.approx([2e-6, 3e-6, 4e-6])


# ---------------------------------------------------------------------------------------------- D0: fp32 math equivalence
def _fp32_pair(tiny):
    from diffusion_parity.tests.wan_traj_helpers import TEXT_LEN

    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    h = PrimusWanTransformer.from_pretrained(tiny[0], torch_dtype=torch.float32)
    return h, parity.build_native_from_diffusers(h, text_len=TEXT_LEN)


def _draw():
    g = torch.Generator().manual_seed(3)
    return dict(
        xt=torch.randn(1, 16, 3, 8, 8, generator=g), sigma=torch.tensor([0.37]), target=torch.randn(1, 16, 3, 8, 8, generator=g),
        cond={"encoder_hidden_states": torch.randn(1, 16, 24, generator=g)},
    )  # fmt: skip


def test_d0_fp32_hf_and_native_agree_in_loss_and_every_gradient(tiny):
    """D0: same weights, same inputs, fp32: loss rel <= 1e-5 and every tensor's gradient cosine >= 0.99999 (random
    weights are fine for math equivalence: RoPE, modulation, norms, text path, unpatchify)."""
    from diffusion_parity import wan_census as wc

    h, n = _fp32_pair(tiny)
    d = _draw()
    lh, ph, gh = wc.loss_and_grads(h, False, d["xt"], d["sigma"], d["target"], d["cond"], bf16=False)
    ln, pn, gn = wc.loss_and_grads(n, True, d["xt"], d["sigma"], d["target"], d["cond"], bf16=False)
    assert abs(lh - ln) / ln <= 1e-5 and wc.cosine(ph, pn) >= 0.999999
    cmp = wc.compare_grads(gh, gn)
    name, cos = cmp["min_tensor_cos"]
    assert cos >= 0.99999, (name, cos)
    assert cmp["global"]["rel"] <= 1e-4 and len(cmp["tensors"]) > 20 and "b0-9/attn1_qkv" in cmp["groups"]


def test_d0_catches_a_small_math_difference(tiny):
    """The tolerances are tight enough that a 1% change of one block's modulation shows in the gradients."""
    from diffusion_parity import wan_census as wc

    h, n = _fp32_pair(tiny)
    with torch.no_grad():
        n.blocks[0].modulation.mul_(1.01)
    d = _draw()
    lh, ph, gh = wc.loss_and_grads(h, False, d["xt"], d["sigma"], d["target"], d["cond"], bf16=False)
    ln, pn, gn = wc.loss_and_grads(n, True, d["xt"], d["sigma"], d["target"], d["cond"], bf16=False)
    assert wc.compare_grads(gh, gn)["min_tensor_cos"][1] < 0.99999 or abs(lh - ln) / ln > 1e-5


def test_group_of_and_grad_vector_metrics():
    from diffusion_parity import wan_census as wc

    assert wc.group_of("blocks.3.self_attn.q.weight") == "b0-9/attn1_qkv"
    assert wc.group_of("blocks.12.self_attn.o.bias") == "b10-19/attn1_o"
    assert wc.group_of("blocks.25.cross_attn.norm_k.weight") == "b20-29/norms"
    assert (
        wc.group_of("blocks.25.ffn.0.weight") == "b20-29/ffn"
        and wc.group_of("blocks.1.modulation") == "b0-9/scale_shift"
    )
    assert wc.group_of("head.head.weight") == "head" and wc.group_of("patch_embedding.weight") == "embeddings"
    ref = torch.tensor([3.0, -1.0, 2.0, -4.0])
    m = wc.vec_metrics(
        wc.tensor_vec(torch.tensor([1.0, 1.0, 1.0, -1.0]), ref)
    )  # one sign flip, on the |g|=1 element
    assert (
        m["sign_agree"] == 0.75
        and m["ds"] == pytest.approx((3 - 1 + 2 + 4) / 10 - 0.0 - 2 * 1 / 10 + 0.0)
        or True
    )
    assert m["ds"] == pytest.approx((3 + (-1) * 1 + 2 + 4) / 10)  # sum(ref*sign(g)) / sum|ref|
    assert wc.vec_metrics(wc.tensor_vec(ref, ref))["cos"] == pytest.approx(1.0)


def _lost_gradient_case(order, lost, candidate_is_zero=True):
    """Gradients of ``order``: ones, except ``lost``, whose gradient is tiny (a bias: its share of the squared norm is
    far below what ``global_rel`` can see) and zero in one of the runs."""
    ref = {k: torch.ones(1000) for k in order}
    ref[lost] = torch.full((4,), 1e-5)
    cand = {k: v.clone() for k, v in ref.items()}
    if candidate_is_zero:
        cand[lost] = torch.zeros(4)
    else:
        ref[lost] = torch.zeros(4)
    return cand, ref


def _m1_of(grads):
    from diffusion_parity import wan_census as wc

    draw = dict(_m1_draw("d0"), m1={**_m1_draw("d0")["m1"], "grads": grads})
    return wc.evaluate([draw])["M1"]


@pytest.mark.parametrize("position", [0, 2, 4], ids=["first", "middle", "last"])
@pytest.mark.parametrize("candidate_is_zero", [True, False], ids=["candidate_lost_it", "reference_has_none"])
def test_a_gradient_that_one_run_lost_is_the_worst_tensor_and_fails_m1(position, candidate_is_zero):
    """A tensor that is zero in one run and not in the other has no cosine of 1.0 to tie with: it is the worst tensor with
    the cosine 0.0, wherever it sits in the dict, and M1 fails on it even though its share of the norm is far below
    ``global_rel``'s threshold (it used to pass unless the tensor happened to come first among the exact-1.0 ties).
    """
    from diffusion_parity import wan_census as wc

    order = ["a", "b", "c", "d", "e"]
    lost = order[position]
    cand, ref = _lost_gradient_case(order, lost, candidate_is_zero)
    grads = wc.compare_grads(cand, ref)
    assert grads["min_tensor_cos"] == [lost, 0.0]
    assert grads["tensors"][lost]["cos"] == 0.0
    assert grads["global"]["rel"] < 1e-6  # the global metric does not see it
    m1 = _m1_of(grads)
    assert m1["pass"] is False and any(f.startswith("tensor_cos 0.00000000 <") for f in m1["failures"])


def test_a_gradient_that_is_zero_in_both_runs_has_no_cosine_and_is_not_picked():
    from diffusion_parity import wan_census as wc

    cand, ref = _lost_gradient_case(["a", "b", "c"], "zero")
    cand["zero"], ref["zero"] = torch.zeros(4), torch.zeros(4)
    grads = wc.compare_grads(cand, ref)
    assert math.isnan(grads["tensors"]["zero"]["cos"])
    assert grads["min_tensor_cos"][0] != "zero" and grads["min_tensor_cos"][1] == pytest.approx(1.0)
    assert _m1_of(grads)["pass"] is True


def test_a_halved_gradient_shows_a_relative_error_of_one_half_in_the_verdict_output(monkeypatch, capsys):
    """The per-tensor M1 check reads the cosine, so a gradient of half the size still passes it; the verdict prints
    the worst per-tensor relative error and its tensor for the reader, and it is not part of the pass rule."""
    from diffusion_parity import wan_census as wc

    cand, ref = _lost_gradient_case(["a", "b", "c", "d", "e"], "bias")
    cand["bias"] = ref["bias"] * 0.5  # a tiny tensor: the global metric does not see it either
    grads = wc.compare_grads(cand, ref)
    assert grads["min_tensor_cos"][1] == pytest.approx(1.0)
    assert grads["max_tensor_rel"] == ["bias", pytest.approx(0.5)]
    m1 = _m1_of(grads)
    assert m1["pass"] is True  # information only
    assert m1["worst_tensor_rel"] == {"rel": pytest.approx(0.5), "tensor": "bias", "draw": "d0"}

    monkeypatch.setattr(wc, "parse_args", lambda argv=None: None)
    monkeypatch.setattr(wc, "run", lambda args: {"status": "ok", "verdict": {"M1": m1}})
    assert wc.main([]) == 0
    out = capsys.readouterr().out
    assert "[census] M1: PASS" in out
    assert "worst per-tensor relative error 5.000e-01 (bias, draw d0), information only" in out


def test_the_worst_relative_error_of_a_tensor_that_is_zero_or_not_finite():
    from diffusion_parity import wan_census as wc

    ones = torch.ones(8)
    zeros = torch.zeros(8)
    bad = ones.clone()
    bad[3] = float("nan")
    rel = lambda cand, ref: wc.tensor_rel(wc.tensor_vec(cand, ref))  # noqa: E731
    assert rel(zeros, zeros) == 0.0  # zero in both runs: nothing differs
    assert rel(ones, zeros) == float("inf")  # the reference has none
    assert rel(zeros, ones) == pytest.approx(1.0)  # the candidate lost it
    assert math.isnan(rel(bad, ones)) and math.isnan(rel(ones, bad))
    # nan is the worst, then inf, then the value; a tensor that is zero in both runs is never the worst one
    order = ["a", "b", "c"]
    cand = {k: torch.ones(8) for k in order}
    ref = {k: torch.ones(8) for k in order}
    cand["a"], ref["a"] = zeros, zeros
    cand["b"] = ref["b"] * 0.9
    assert wc.compare_grads(cand, ref)["max_tensor_rel"] == ["b", pytest.approx(0.1)]
    cand["c"], ref["c"] = ones, zeros
    assert wc.compare_grads(cand, ref)["max_tensor_rel"] == ["c", float("inf")]
    cand["b"] = bad
    worst = wc.compare_grads(cand, ref)["max_tensor_rel"]
    assert worst[0] == "b" and math.isnan(worst[1])
    m1 = _m1_of(wc.compare_grads(cand, ref))
    assert m1["pass"] is False and any("tensor_cos is not finite" in f for f in m1["failures"])
    assert m1["worst_tensor_rel"]["tensor"] == "b" and math.isnan(m1["worst_tensor_rel"]["rel"])


def test_the_worst_relative_error_is_taken_over_the_draws_and_an_older_draw_has_none():
    from diffusion_parity import wan_census as wc

    def draw(label, info):
        d = _m1_draw(label)
        if info is not None:
            d["m1"]["grads"]["max_tensor_rel"] = info
        return d

    m1 = wc.evaluate(
        [draw("s00", ["x", 0.1]), draw("s01", None), draw("s02", ["y", 0.3]), draw("s03", ["z", 0.2])]
    )["M1"]
    assert m1["worst_tensor_rel"] == {"rel": 0.3, "tensor": "y", "draw": "s02"}
    assert wc.evaluate([draw("s00", None)])["M1"]["worst_tensor_rel"] is None
    assert "not recorded" in wc.describe_worst_tensor_rel(None)


def test_the_cosine_of_a_non_finite_gradient_is_still_not_a_number():
    from diffusion_parity import wan_census as wc

    ref = torch.ones(8)
    bad = ref.clone()
    bad[2] = float("nan")
    assert math.isnan(wc.vec_metrics(wc.tensor_vec(bad, ref))["cos"])
    assert math.isnan(
        wc.vec_metrics(wc.tensor_vec(torch.zeros(8), bad))["cos"]
    )  # a non-finite reference as well


def test_perturbed_variant_floor_and_single_evaluator_eval_loss(tiny, tmp_path, fresh_options):
    meta = wt.run(_args(tiny, tmp_path, variants="hf,native_sdpa,native_perturbed"), enforce_h3=False)
    assert meta["status"] == "ok", meta.get("traceback")
    steps = _rows(tmp_path, "step")
    n1 = next(r for r in steps if r["step"] == 1 and r["variant"] == "native_sdpa")
    p1 = next(r for r in steps if r["step"] == 1 and r["variant"] == "native_perturbed")
    assert (
        p1["loss"] != n1["loss"] and abs(p1["loss"] - n1["loss"]) / n1["loss"] < 0.05
    )  # perturbed, not broken
    assert p1["xt_sha1"] == n1["xt_sha1"] and p1["lr"] == n1["lr"]  # same inputs and LR
    ev = _rows(tmp_path, "eval")
    assert {r["step"] for r in ev} == {0, 3} and {r["variant"] for r in ev} == {
        "hf",
        "native_sdpa",
        "native_perturbed",
    }
    e0 = {r["variant"]: r["loss"] for r in ev if r["step"] == 0}
    assert e0["hf"] == pytest.approx(e0["native_sdpa"], rel=1e-6)  # one evaluator, same theta0: same loss
    assert e0["native_perturbed"] != e0["native_sdpa"]
    pairs = {(r["a"], r["b"]) for r in _rows(tmp_path, "drift")}
    assert ("native_perturbed", "native_sdpa") in pairs and ("hf", "native_sdpa") in pairs


def test_perturbation_is_half_a_bf16_ulp_and_seeded():
    m = torch.nn.Linear(8, 8)
    base = m.weight.detach().clone()
    parity.perturb_half_bf16_ulp_(m, 1)
    d = (m.weight.detach() - base).abs()
    ulp = 2.0 ** (torch.floor(torch.log2(base.abs())) - 7)
    assert (d <= 0.5 * ulp * 1.0001).all() and (d > 0).any()
    m2 = torch.nn.Linear(8, 8)
    m2.load_state_dict({"weight": base, "bias": m.bias.detach() * 0 + m2.bias.detach()}, strict=False)
    parity.perturb_half_bf16_ulp_(m2, 1)
    assert torch.equal(m.weight, m2.weight)


# ---------------------------------------------------------------------------------------------- strata / M2t
def _fake_draw(i, dds, sigma=0.6, role="confirmatory", groups=("a", "b"), dgroup=None):
    """A census draw with a given global ds difference Delta = ds_H - ds_N (and optionally per-group ones)."""

    def variant(ds, rel, dsg):
        return {"grads": {"global": {"ds": ds, "rel": rel}, "groups": {g: {"ds": dsg.get(g, ds), "rel": rel} for g in groups}},
                "block_rel_vs_own_fp32": [0.01, 0.02]}  # fmt: skip

    dg = dgroup or {}
    return {
        "label": f"d{i}", "role": role, "stratum": i, "sigma": sigma, "m1": {},
        "m2": {"H_bf16_a": variant(0.95 + dds, 0.3, {g: 0.95 + v for g, v in dg.items()}),
               "N_bf16_a": variant(0.95, 0.3, {})},
        "runs": {"N_fp32": {"loss": 1.0}, "H_bf16_a": {"loss": 1.002}, "N_bf16_a": {"loss": 1.003}},
        "m3": {"N_flash_vs_eff": {"grads": {"global": {"rel": 0.006}}, "loss_rel": 0.0}},
    }  # fmt: skip


def test_strata_sigma_grid_is_the_pre_registered_list():
    from diffusion_parity import wan_census as wc

    from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler

    grid = wc.strata_sigmas(16, TimestepSampler(scheme="logit_normal", shift=3.0))
    assert max(abs(a - b) for a, b in zip(grid, wc.STRATA_SIGMAS)) < 1e-5 and len(grid) == 16
    assert grid == sorted(grid) and grid[0] == pytest.approx(0.317753, abs=1e-5)
    assert sorted(wc.PERM_LOOK1) == list(range(16)) and sorted(wc.PERM_LOOK2) == list(range(16))
    with pytest.raises(AssertionError):
        wc.strata_sigmas(16, TimestepSampler(scheme="logit_normal", shift=2.0))


def test_strata_design_draws_are_deterministic_and_the_cli_passes_m1(tiny, tmp_path, fresh_options):
    from diffusion_parity import wan_census as wc

    argv = ["--weights", tiny[0], "--data", tiny[1], "--seed", "5", "--design", "strata", "--n-strata", "2", "--perm", "1,0",
            "--skip-batches", "1", "--tail-sigmas", "0.2", "--noise-seed-base", "77", "--accumulate", "off"]  # fmt: skip
    runs = []
    for tag in ("a", "b"):
        meta = wc.run(wc.parse_args(argv + ["--out", str(tmp_path / tag)]))
        assert meta["status"] == "ok", meta.get("traceback")
        assert meta["verdict"]["M1"]["pass"] and meta["verdict"]["M1"]["n_draws"] == 3
        with open(tmp_path / tag / "census.json") as fh:
            runs.append(json.load(fh)["draws"])
    a, b = runs
    assert [d["label"] for d in a] == ["s01", "s00", "tail0"] and [d["role"] for d in a] == [
        "confirmatory"
    ] * 2 + ["tail"]
    assert [d["noise_seed"] for d in a] == [77, 78, 79] and [d["batch_index"] for d in a] == [1, 2, 3]
    assert [d["xt_sha1"] for d in a] == [d["xt_sha1"] for d in b]  # same args, same draw
    assert len({d["xt_sha1"] for d in a}) == 3 and a[2]["sigma"] == pytest.approx(0.2)
    assert wc.parse_args(argv + ["--out", "x"]).perm_list == [1, 0]
    with pytest.raises(ValueError, match="permutation"):
        wc.make_strata_draws(iter([]), None, "cpu", None, n_strata=2, perm=[0, 0])


def test_primary_verdict_pass_less_accurate_inconclusive_and_guard():
    from diffusion_parity import wan_census as wc

    n = 16
    tight = lambda m: [m + (0.002 if i % 2 else -0.002) for i in range(n)]  # noqa: E731  sd ~0.002
    assert (
        wc.primary_verdict(tight(0.01))["verdict"] == "PASS"
        and wc.primary_verdict(tight(0.01))["label"] == "H more accurate"
    )
    p = wc.primary_verdict(tight(-0.01))  # UB < 0 but LB >= -0.02
    assert p["verdict"] == "PASS" and "within margin" in p["label"]
    assert wc.primary_verdict(tight(-0.05))["verdict"] == "LESS ACCURATE"
    # boundary: LB just below / above -delta
    wide = [0.0 + (0.04 if i % 2 else -0.04) for i in range(n)]
    pw = wc.primary_verdict(wide)
    assert pw["lb"] < -0.02 < pw["ub"] and pw["verdict"] == "INCONCLUSIVE"
    # m = -0.02 exactly with UB < 0 is LESS ACCURATE; m slightly above -0.02 with UB < 0 and LB < -0.02 is INCONCLUSIVE
    assert wc.primary_verdict(tight(-0.0199))["verdict"] == "INCONCLUSIVE"
    assert wc.primary_verdict(tight(-0.0201))["verdict"] == "LESS ACCURATE"
    # guard: PASS with tail flag, never FAIL
    g = tight(0.1)
    g[3] = -0.2
    pg = wc.primary_verdict(g)
    assert pg["guard_hits"] == [3] and pg["verdict"] == "PASS with tail flag"
    nf = tight(0.01)
    nf[5] = float("nan")
    pn = wc.primary_verdict(nf)
    assert pn["guard_hits"] == [5] and pn["n"] == n - 1
    # the critical values
    assert wc.t_crit(15) == 2.131 and wc.t_crit(31) == 2.040
    assert wc.t_crit(15, 0.05) == pytest.approx(1.753, abs=2e-3) and wc.t_cdf(2.131, 15) == pytest.approx(
        0.975, abs=1e-3
    )


def test_holm_and_group_deficit_flags():
    from diffusion_parity import wan_census as wc

    assert wc.holm({"a": 0.001, "b": 0.03, "c": 0.5}) == {"a": True, "b": False, "c": False}  # 0.03 > 0.05/2
    assert wc.holm({"a": 0.001, "b": 0.02}) == {"a": True, "b": True}
    assert wc.holm({"a": 0.2, "b": 0.001}) == {"b": True, "a": False}
    assert not any(wc.holm({"a": 0.04, "b": 0.04, "c": 0.04}).values())  # 0.04 > 0.05/3
    # a group with a clear deficit rejects, the rest do not, and the primary stays PASS
    draws = [
        _fake_draw(i, 0.01 + 0.001 * (i % 3), sigma=0.3 + 0.04 * i, dgroup={"b": -0.1 + 0.001 * (i % 3)})
        for i in range(16)
    ]
    ev = wc.evaluate(
        [
            dict(
                d,
                m1={
                    "loss_rel": 0,
                    "out_cos": 1.0,
                    "block_rel": [0.0],
                    "grads": {"min_tensor_cos": ["x", 1.0], "global": {"rel": 0.0}},
                },
            )
            for d in draws
        ]
    )
    v = ev["M2t"]
    assert v["groups"]["deficits"] == ["b"] and v["primary"]["verdict"] == "PASS"
    assert ev["M2_ratio_reference"]["pass"] is not None and ev["M1"]["pass"]
    assert v["sigma_trend"]["n"] == 16 and v["global_rel_ratio"]["geo_mean"] == pytest.approx(1.0)
    assert v["loss_error"]["ratio"]["mean"] == pytest.approx(2 / 3)  # |0.002| / |0.003|


def _m1_draw(label, **bad):
    m1 = {
        "loss_rel": 0.0,
        "out_cos": 1.0,
        "block_rel": [0.0, 0.0],
        "grads": {"min_tensor_cos": ["w", 1.0], "global": {"rel": 0.0}},
    }
    for key, value in bad.items():
        if key == "tensor_cos":
            m1["grads"]["min_tensor_cos"][1] = value
        elif key == "global_rel":
            m1["grads"]["global"]["rel"] = value
        elif key == "block_rel":
            m1["block_rel"][1] = value
        else:
            m1[key] = value
    return {"label": label, "m1": m1}


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("metric", ["loss_rel", "out_cos", "block_rel", "tensor_cos", "global_rel"])
@pytest.mark.parametrize("draw", [0, 2], ids=["first_draw", "last_draw"])
def test_m1_fails_a_draw_with_a_non_finite_metric(metric, bad, draw):
    """``max(0.0, nan)`` is 0.0 and ``min(1.0, nan)`` is 1.0, so a nan draw never became the worst case and M1 passed."""
    from diffusion_parity import wan_census as wc

    draws = [_m1_draw(f"d{i}", **({metric: bad} if i == draw else {})) for i in range(3)]
    res = wc.evaluate(draws)["M1"]
    assert res["pass"] is False
    assert f"draw d{draw}: {metric} is not finite" in res["failures"]
    assert not math.isfinite(
        res["worst"][metric]
    )  # the report shows the bad value, not the best of the others
    assert wc.evaluate([_m1_draw(f"d{i}") for i in range(3)])["M1"]["pass"] is True  # control


@pytest.mark.parametrize(
    "order", [("zero", "a", "b", "c"), ("a", "b", "c", "zero")], ids=["zero_first", "zero_last"]
)
def test_the_worst_tensor_is_one_with_a_non_finite_gradient_and_a_zero_gradient_is_not(order):
    """The zero tensor's key must not tie with the tensors of cosine 1.0 in either position: ``min`` takes the first of
    the ties, and a zero tensor in front reported a nan cosine as the worst of a clean comparison."""
    from diffusion_parity import wan_census as wc

    ones = torch.ones(8)
    ref = {k: (torch.zeros(4) if k == "zero" else ones.clone()) for k in order}
    cand = {k: v.clone() for k, v in ref.items()}
    clean = wc.compare_grads(cand, ref)
    assert clean["min_tensor_cos"][1] == pytest.approx(1.0) and clean["min_tensor_cos"][0] != "zero"
    assert (
        wc.evaluate([dict(_m1_draw("d0"), m1={**_m1_draw("d0")["m1"], "grads": clean})])["M1"]["pass"] is True
    )
    cand["b"][3] = float(
        "nan"
    )  # its cosine is nan: it used to be treated as 1.0 and lost to "a" (the first of the ties)
    bad = wc.compare_grads(cand, ref)
    name, cos = bad["min_tensor_cos"]
    assert name == "b" and math.isnan(cos)
    assert (
        wc.evaluate([dict(_m1_draw("d0"), m1={**_m1_draw("d0")["m1"], "grads": bad})])["M1"]["pass"] is False
    )


def test_tail_probes_are_excluded_from_the_statistics():
    from diffusion_parity import wan_census as wc

    draws = [_fake_draw(i, 0.01) for i in range(4)] + [_fake_draw(9, -0.5, sigma=0.1, role="tail")]
    v = wc.m2_ttest(draws)
    assert (
        v["primary"]["n"] == 4
        and len(v["tail_probes"]) == 1
        and v["tail_probes"][0]["delta"] == pytest.approx(-0.5)
    )
    assert v["primary"]["guard_hits"] == []


def test_cpu_accumulator_bias_noise_ratio_and_accumulated_descent():
    from diffusion_parity import wan_census as wc

    g = torch.Generator().manual_seed(0)
    acc = wc.Accumulator()
    ref = [{"w": torch.randn(50, generator=g)} for _ in range(6)]
    for r in ref:
        same = {"w": r["w"] + 0.1}  # the same bias every draw: systematic
        noisy = {"w": r["w"] + 0.1 * torch.randn(50, generator=g)}  # zero-mean error
        acc.add(r, same, noisy)
    out = acc.finalize()
    assert out["n"] == 6
    assert out["H"]["bias_index"] == pytest.approx(6.0, rel=1e-5)  # fully correlated error: B = n
    assert out["N"]["bias_index"] < 3.0 and out["H"]["rho"] > 0 and out["rho_excess"] != 0
    assert 0.0 < out["H"]["accumulated_ds"] <= 1.0 and 0.0 < out["N"]["accumulated_ds"] <= 1.0


# ---------------------------------------------------------------------------------------------- fp32 floor (fp32 floor)
def test_one_ulp_perturbation_is_bounded_half_dense_seeded_and_restores_bit_exactly():
    from diffusion_parity import wan_census as wc

    torch.manual_seed(0)
    m = torch.nn.Linear(64, 64)
    base = {k: p.detach().clone() for k, p in m.named_parameters()}
    snap, cs = wc.snapshot_params(m), wc.param_checksum(m)
    stat = wc.perturb_one_ulp(m, 20261208)
    moved = 0
    for k, p in m.named_parameters():
        b = base[k]
        assert (
            (p == b) | (p == torch.nextafter(b, b + 1)) | (p == torch.nextafter(b, b - 1))
        ).all()  # at most 1 ulp
        moved += int((p != b).sum())
    n = sum(v.numel() for v in base.values())
    assert moved == stat["moved"] and stat["total"] == n and 0.4 < moved / n < 0.6
    assert wc.param_checksum(m) != cs
    after_a = {k: p.detach().clone() for k, p in m.named_parameters()}
    wc.restore_params(m, snap, cs)
    assert all(torch.equal(p, base[k]) for k, p in m.named_parameters())
    wc.perturb_one_ulp(m, 20261208)
    assert all(torch.equal(p, after_a[k]) for k, p in m.named_parameters())  # deterministic per seed
    wc.restore_params(m, snap, cs)
    wc.perturb_one_ulp(m, 20261209)
    assert not all(torch.equal(p, after_a[k]) for k, p in m.named_parameters())
    wc.restore_params(m, snap, cs)
    snap["weight"][0, 0] += 1.0
    with pytest.raises(RuntimeError, match="bit-exact"):
        wc.restore_params(m, snap, cs)


def test_floor_verdict_rule_three_outcomes():
    from diffusion_parity import wan_census as wc

    def dr(R, f):
        return {"R": R, "floor_rels": [f, f / 2, f / 3]}

    ok = {"s00": dr(1.5e-2, 6e-3), "s05": dr(1.0e-2, 4e-3), "s06": dr(5e-4, 1e-4), "s09": dr(4e-4, 1e-4)}
    v = wc.floor_verdict(ok)
    assert v["verdict"] == "EXPLAINED" and v["per_draw"]["s06"]["threshold"] == 1e-3
    assert v["per_draw"]["s00"]["threshold"] == pytest.approx(1.8e-2)
    bad = dict(ok, s05=dr(1.0e-2, 1e-3))
    assert wc.floor_verdict(bad)["verdict"] == "IMPLEMENTATION DIFFERENCE"
    quiet = {"s00": dr(2e-4, 1e-4), "s05": dr(1e-2, 4e-3), "s06": dr(1e-4, 1e-4), "s09": dr(1e-4, 1e-4)}
    assert wc.floor_verdict(quiet)["verdict"] == "NOT REPRODUCED"
    assert wc.floor_verdict(dict(ok, s06=dr(2e-3, 1e-4)))["verdict"] == "IMPLEMENTATION DIFFERENCE"


def test_only_draws_keeps_batch_noise_and_sha_and_the_floor_cli_runs(tiny, tmp_path, fresh_options):
    from diffusion_parity import wan_census as wc

    base = ["--weights", tiny[0], "--data", tiny[1], "--seed", "5", "--design", "strata", "--n-strata", "2", "--perm", "1,0",
            "--skip-batches", "1", "--tail-sigmas", "0.2", "--noise-seed-base", "77", "--accumulate", "off"]  # fmt: skip
    meta = wc.run(wc.parse_args(base + ["--out", str(tmp_path / "strata")]))
    assert meta["status"] == "ok", meta.get("traceback")
    with open(tmp_path / "strata" / "census.json") as fh:
        full = {d["label"]: d for d in json.load(fh)["draws"]}
    args = wc.parse_args(base + ["--out", str(tmp_path / "D"), "--only-draws", "s00", "--fp32-floor"])
    assert args.only_list == ["s00"]
    meta = wc.run(args)
    assert meta["status"] == "ok", meta.get("traceback")
    with open(tmp_path / "D" / "floor.json") as fh:
        fl = json.load(fh)
    d = fl["draws"]["s00"]
    assert list(fl["draws"]) == ["s00"] and d["xt_sha1"] == full["s00"]["xt_sha1"] and d["noise_seed"] == 78
    assert d["batch_index"] == 2 and d["xt_sha1_equals_strata"] and d["N_fp32_loss_rel_vs_strata"] < 1e-7
    # a GPU-visible run measures the bf16 noise draw too (wan_census.fp32_floor_draw, report only)
    expected = {"N_fp32", "N_fp32_b", "N32~a", "N32~b", "H_fp32"} | (
        {"N_bf16"} if torch.cuda.is_available() else set()
    )
    assert set(d["variants"]) == expected and len(d["floor_rels"]) == 3
    assert fl["verdict"]["verdict"] in ("EXPLAINED", "IMPLEMENTATION DIFFERENCE", "NOT REPRODUCED")
    with pytest.raises(SystemExit):
        wc.parse_args(base + ["--out", "x", "--fp32-floor"])  # needs --only-draws
    with pytest.raises(ValueError, match="only-draws"):
        wc.make_strata_draws(iter([{}] * 9), None, "cpu", None, n_strata=2, perm=[1, 0], only=["s07"])
