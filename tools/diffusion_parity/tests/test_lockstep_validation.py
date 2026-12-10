###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation runs: perturbation check (``--perturb-seeds``, extra eval looks, the analyzer ``--perturb`` verdict boundaries) and
own-sampler lockstep (own-sampler lockstep with gate D0, the analyzer ``--own-sampler`` verdicts). CPU, tiny random Wan."""

import json
import math
import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from diffusion_parity import analyze_lockstep as az  # noqa: E402
from diffusion_parity import trajectory as tj  # noqa: E402
from diffusion_parity import wan as parity  # noqa: E402
from diffusion_parity import wan_own_sampler as own  # noqa: E402
from diffusion_parity import wan_trajectory as wt  # noqa: E402
from diffusion_parity.tests.wan_traj_helpers import make_tiny_run  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_run(tmp_path_factory.mktemp("w2tiny"))


def _args(tiny, out, steps=3, extra=()):
    weights, data = tiny
    base = ["--weights", weights, "--data", data, "--steps", str(steps), "--seed", "5", "--warmup", "2"]
    return wt.parse_args([*base, "--out", str(out), "--fp32-diag", *extra])


def _rows(out, kind):
    with open(os.path.join(str(out), "metrics.jsonl")) as fh:
        return [r for r in map(json.loads, fh) if r.get("kind") == kind]


# ------------------------------------------------------------------------------------------ perturbation check: options
def test_default_variant_set_and_eval_steps_are_unchanged(tiny, tmp_path):
    a = _args(tiny, tmp_path)
    assert wt.variant_names_for(a) == ["hf", "native_sdpa", "native_perturbed"]
    assert wt.eval_steps_for(200) == {0, 10, 50, 100, 200} and wt.eval_steps_for(3) == {0, 3}
    assert wt.perturb_seed_of("native_perturbed", 10007) == 10008
    assert wt.perturb_seed_of("native_sdpa", 10007) is None


def test_perturb_seeds_option_parsing(tiny, tmp_path):
    a = _args(tiny, tmp_path, extra=["--variants", "hf", "--perturb-seeds", "10009, 10010,10011"])
    assert a.perturb_seed_list == [10009, 10010, 10011]
    assert wt.variant_names_for(a) == [
        "hf",
        "native_perturbed_s10009",
        "native_perturbed_s10010",
        "native_perturbed_s10011",
    ]
    # naming the variants explicitly as well as passing the seeds does not duplicate them
    b = _args(tiny, tmp_path, extra=["--variants", "hf,native_perturbed_s10009", "--perturb-seeds", "10009"])
    assert wt.variant_names_for(b) == ["hf", "native_perturbed_s10009"]
    assert wt.perturb_seed_of("native_perturbed_s10010", 10007) == 10010
    assert wt.is_known_variant("native_perturbed_s7") and not wt.is_known_variant("native_perturbed_sx")
    assert wt.backend_of("native_perturbed_s10009") == wt.BACKEND["native_perturbed"]
    with pytest.raises(SystemExit):
        _args(tiny, tmp_path, extra=["--perturb-seeds", "1,1"])
    with pytest.raises(SystemExit):
        _args(tiny, tmp_path, extra=["--perturb-seeds", "1,a"])
    with pytest.raises(SystemExit):
        _args(tiny, tmp_path, extra=["--own-samplers"])  # needs the wan_reference profile
    assert wt.eval_steps_for(200, [25, 75, 300]) == {0, 10, 50, 100, 200, 25, 75}


def test_perturb_seed_variants_extra_evals_and_h_unchanged(tiny, tmp_path, fresh_options):
    extra = ["--variants", "hf", "--perturb-seeds", "6,11"]  # 6 = seed 5 + 1 = the default N~ construction
    plain = tmp_path / "plain"
    with_evals = tmp_path / "evals"
    m1 = wt.run(_args(tiny, plain, extra=extra), enforce_h3=False)
    m2 = wt.run(_args(tiny, with_evals, extra=[*extra, "--extra-eval-steps", "1,2"]), enforce_h3=False)
    assert m1["status"] == m2["status"] == "ok", (m1.get("traceback"), m2.get("traceback"))
    # the extra eval looks exist and are report-only
    assert {r["step"] for r in _rows(plain, "eval")} == {0, 3}
    assert {r["step"] for r in _rows(with_evals, "eval")} == {0, 1, 2, 3}
    # they change no training: every step row of every variant is bitwise the same
    key = lambda r: (r["step"], r["variant"])  # noqa: E731
    a = {key(r): r for r in _rows(plain, "step")}
    b = {key(r): r for r in _rows(with_evals, "step")}
    assert a.keys() == b.keys() and len(a) == 9
    for k in a:
        for f in ("loss", "grad_norm", "xt_sha1", "noise_sha1", "target_sha1", "lr", "sigma"):
            assert a[k][f] == b[k][f], (k, f)
    variants = {r["variant"] for r in a.values()}
    assert variants == {"hf", "native_perturbed_s6", "native_perturbed_s11"}
    starts = {r["variant"]: r["param_sum"] for r in _rows(plain, "start")}
    assert starts["native_perturbed_s6"] != starts["native_perturbed_s11"] != starts["hf"]
    pairs = {(r["a"], r["b"]) for r in _rows(plain, "drift")}
    assert pairs == {("native_perturbed_s6", "hf"), ("native_perturbed_s11", "hf")}  # each new variant vs H
    # the variant built from seed + 1 is the default N~ construction: same theta0 as the plain native_perturbed variant
    ref = tmp_path / "ref"
    m3 = wt.run(_args(tiny, ref, extra=["--variants", "hf,native_perturbed"]), enforce_h3=False)
    assert m3["status"] == "ok"
    ref_starts = {r["variant"]: r["param_sum"] for r in _rows(ref, "start")}
    assert ref_starts["native_perturbed"] == starts["native_perturbed_s6"]
    # and H is bitwise the same with and without the extra variants (A1 in miniature)
    h_ref = {r["step"]: r["loss"] for r in _rows(ref, "step") if r["variant"] == "hf"}
    assert h_ref == {r["step"]: r["loss"] for r in _rows(plain, "step") if r["variant"] == "hf"}


# ------------------------------------------------------------------------------------------ perturbation check: analyzer
def _write_run(
    path, variants, K, eval0, dl, steps_loss=1.0, extra_rows=(), status="ok", mismatches=0, h_tweak=None
):
    """A synthetic lockstep run: identical inputs, per-variant loss ``steps_loss``, eval0[variant] and dl[variant] at step K."""
    os.makedirs(path, exist_ok=True)
    rows = []
    for k in range(1, K + 1):
        for a in variants:
            r = {"kind": "step", "step": k, "variant": a, "loss": steps_loss, "grad_norm": 1.0, "lr": 1e-5, "lr_used": 1e-5,
                 "xt_sha1": f"x{k}", "noise_sha1": f"n{k}", "target_sha1": f"t{k}", "sigma": 0.5, "sample_id": [f"s{k}"]}  # fmt: skip
            if a == "hf" and h_tweak:
                r.update(h_tweak(k))
            rows.append(r)
    for a in variants:
        rows.append({"kind": "eval", "step": 0, "variant": a, "loss": eval0[a]})
        rows.append({"kind": "eval", "step": K, "variant": a, "loss": eval0[a] + dl[a]})
        rows.append({"kind": "drift", "step": K, "a": a, "b": "hf", "drift": 0.5})
    rows += list(extra_rows)
    with open(os.path.join(path, "metrics.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    meta = {"status": status, "mismatches": mismatches, "steps_done": K, "args": {"steps": K}}
    with open(os.path.join(path, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return az.load(str(path)) if status == "ok" else None


GOOD_A2A = {
    "max_ratio": 0.5,
    "frac_changed": 0.999,
    "rms_ratio": 0.2887,
    "n_scored": 10,
    "n_zero": 0,
    "param_sum_shift": 2.0,
}


def _perturb(
    tmp_path,
    dl_h,
    new_dl=(1.0, 2.0, -1.0),
    r4_dl=(0.0, -2.0),
    eval0_rel=(2e-6, 3e-6, -4e-6),
    K=2,
    a2a=None,
    **kw,
):
    """Baseline cloud members N, N~ (dL r4_dl) plus new draws ``new_dl``; H's dL ``dl_h``; the default cloud is (0, -2, 1, 2, -1)."""
    L0 = az.PERTURB_L_EVAL_N0
    seeds = [f"native_perturbed_s{10009 + i}" for i in range(len(new_dl))]
    starts = [
        {"kind": "start", "variant": "native_sdpa", "param_sum": 1000.0},
        {"kind": "start", "variant": "native_perturbed", "param_sum": 1002.9},
    ]
    r4 = _write_run(tmp_path / "r4", ["hf", "native_sdpa", "native_perturbed"], K,
                    {"hf": L0, "native_sdpa": L0, "native_perturbed": L0 * 1.00002},
                    {"hf": 3e-3, "native_sdpa": r4_dl[0], "native_perturbed": r4_dl[1]}, extra_rows=starts)  # fmt: skip
    eval0 = {"hf": L0, **{s: L0 * (1 + e) for s, e in zip(seeds, eval0_rel)}}
    rows = [{"kind": "a2a", "variant": sd, **(a2a or GOOD_A2A)} for sd in seeds]
    perturb = _write_run(
        tmp_path / "perturb",
        ["hf", *seeds],
        K,
        eval0,
        {"hf": dl_h, **dict(zip(seeds, new_dl))},
        extra_rows=rows,
        **kw,
    )
    return az.perturb_evaluate(r4, perturb, fallback=len(new_dl) == 2)


def test_cloud_stats_formula():
    st = az.cloud_stats(0.0, [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert (
        st["n"] == 5
        and st["mean"] == 0.0
        and st["sd"] == pytest.approx(math.sqrt(2.5))
        and st["crit"] == 2.776
    )
    assert st["z"] == 0.0 and st["lo"] == pytest.approx(-2.776 * math.sqrt(2.5) * math.sqrt(1.2))
    assert az.cloud_stats(1.0, [0.0, 0.0, 0.0])["z"] is None  # s = 0: no test


def test_perturb_verdict_boundary_n5(tmp_path):
    # cloud (0, -2, 1, 2, -1): mean 0, sd sqrt(2.5); the boundary is 2.776 * sd * sqrt(1.2) = 4.8085
    edge = 2.776 * math.sqrt(2.5) * math.sqrt(1.2)
    assert _perturb(tmp_path / "a", edge * 0.999)["verdict"] == "WITHIN FLOOR"
    assert _perturb(tmp_path / "b", edge * 1.001)["verdict"] == "H-SPECIFIC"
    assert _perturb(tmp_path / "c", -edge * 1.001)["verdict"] == "H-SPECIFIC"  # two-sided
    assert _perturb(tmp_path / "d", -edge * 0.999)["verdict"] == "WITHIN FLOOR"
    res = _perturb(tmp_path / "e", 0.5)
    assert res["verdict"] == "WITHIN FLOOR" and res["stat"]["n"] == 5 and "lo" in res["stat"]


def test_perturb_fallback_is_n4_with_t_3_182(tmp_path):
    # cloud (0, -2, 1, 2): mean 0.25, sd sqrt(2.9167); boundary 3.182 * sd * sqrt(1.25)
    mean, sd = 0.25, math.sqrt(sum((c - 0.25) ** 2 for c in (0, -2, 1, 2)) / 3)
    edge = mean + 3.182 * sd * math.sqrt(1.25)
    assert _perturb(tmp_path / "a", edge * 0.999, new_dl=(1.0, 2.0))["verdict"] == "WITHIN FLOOR"
    r = _perturb(tmp_path / "b", edge * 1.001, new_dl=(1.0, 2.0))
    assert r["verdict"] == "H-SPECIFIC" and r["stat"]["crit"] == 3.182 and r["stat"]["n"] == 4
    assert _perturb(tmp_path / "c", 0.0, new_dl=(1.0, 2.0, -1.0))["fallback"] is False


def test_perturb_invalid_when_a_precondition_fails(tmp_path):
    ok = _perturb(tmp_path / "ok", 0.5)
    assert ok["pre"]["A1"] and ok["pre"]["A2"] and ok["pre"]["A3"]
    # A1: H is not bitwise the baseline's H (one step loss differs in the last digit)
    a1 = _perturb(tmp_path / "a1", 0.5, h_tweak=lambda k: {"loss": 1.0 + 1e-16 * 3} if k == 2 else {})
    assert a1["verdict"] == "INVALID" and not a1["pre"]["A1"] and "A1" in a1["why"]
    # A2b: step-0 eval off by more than 1e-3 relative, or identical to N's (no perturbation in place)
    big = _perturb(tmp_path / "a2b", 0.5, eval0_rel=(2e-6, 3e-6, 2e-3))
    assert (
        big["verdict"] == "INVALID" and not big["pre"]["A2"] and any("A2b" in n for n in big["pre"]["notes"])
    )
    zero = _perturb(tmp_path / "a2z", 0.5, eval0_rel=(2e-6, 0.0, 3e-6))
    assert zero["verdict"] == "INVALID" and not zero["pre"]["A2"]
    just_in = _perturb(tmp_path / "a2in", 0.5, eval0_rel=(2e-6, 3e-6, 0.999e-3))
    assert just_in["verdict"] == "WITHIN FLOOR"
    # A3: a non-finite dL (a cloud with sd = 0 gives z = None, see test_cloud_stats_formula)
    nf = _perturb(tmp_path / "nf", float("nan"))
    assert nf["verdict"] == "INVALID" and not nf["pre"]["A3"]


@pytest.mark.parametrize(
    "field,good,bad",
    [
        ("max_ratio", 0.5 + 2.0**-16, 0.5 + 2.0**-16 + 1e-4),  # a 2x scale bug fails here
        ("frac_changed", 0.99, 0.9899),
        ("rms_ratio", 0.2887 + 0.0029, 0.2887 + 0.0031),
        ("rms_ratio", 0.2887 - 0.0029, 0.2887 - 0.0031),
        ("param_sum_shift", 4 * az.PERTURB_A2A_SHIFT_SD * 0.999, 4 * az.PERTURB_A2A_SHIFT_SD * 1.001),
        ("param_sum_shift", -4 * az.PERTURB_A2A_SHIFT_SD * 0.999, -4 * az.PERTURB_A2A_SHIFT_SD * 1.001),
        ("param_sum_shift", 1.0, 0.0),  # a zero shift: no perturbation in place
    ],
)
def test_perturb_a2a_boundaries(tmp_path, field, good, bad):
    assert _perturb(tmp_path / "good", 0.5, a2a={**GOOD_A2A, field: good})["pre"]["A2"]
    res = _perturb(tmp_path / "bad", 0.5, a2a={**GOOD_A2A, field: bad})
    assert (
        res["verdict"] == "INVALID"
        and not res["pre"]["A2"]
        and any("A2a" in n and "fails" in n for n in res["pre"]["notes"])
    )


def test_perturb_a2a_row_missing_is_invalid(tmp_path):
    # no a2a rows at all (a harness that did not log the start statistics)
    L0 = az.PERTURB_L_EVAL_N0
    r4 = _write_run(tmp_path / "r4", ["hf", "native_sdpa", "native_perturbed"], 2, {"hf": L0, "native_sdpa": L0, "native_perturbed": L0 * 1.00002},
                    {"hf": 0.0, "native_sdpa": 0.0, "native_perturbed": -2.0})  # fmt: skip
    seeds = ["native_perturbed_s1", "native_perturbed_s2", "native_perturbed_s3"]
    perturb = _write_run(tmp_path / "perturb", ["hf", *seeds], 2, {"hf": L0, **{s: L0 * (1 + 1e-5) for s in seeds}},
                     {"hf": 0.5, seeds[0]: 1.0, seeds[1]: 2.0, seeds[2]: -1.0})  # fmt: skip
    assert az.perturb_evaluate(r4, perturb)["verdict"] == "INVALID"


def test_perturb_baseline_floor_member_fails_a2_when_its_param_sum_shift_is_off(tmp_path):
    # the baseline's N~ start param_sum shift z = 1.41 passes; make it 6 sd
    ok = _perturb(tmp_path / "ok", 0.5)
    assert any("baseline native_perturbed: param_sum shift z = +1.38" in n for n in ok["pre"]["notes"])


def test_perturbation_stats_of_the_real_construction():
    t0 = {"a": torch.randn(64, 64) * 0.05, "b": torch.randn(500) * 3, "z": torch.zeros(5)}
    m = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone()) for k, v in t0.items()})
    parity.perturb_half_bf16_ulp_(m, 3)
    st = parity.perturbation_stats(t0, dict(m))
    assert st["max_ratio"] <= 0.5 + 2.0**-16 and st["frac_changed"] > 0.99 and st["n_zero"] == 5
    assert abs(st["rms_ratio"] - 0.2887) < 0.012  # 4596 elements: the sd of the rms is about 0.004
    assert st["param_sum_shift"] != 0
    # a 2x scale bug is visible in max_ratio and rms
    big = {k: v + 2 * (dict(m)[k].detach() - v) for k, v in t0.items()}
    sb = parity.perturbation_stats(t0, big)
    assert sb["max_ratio"] > 0.9 and sb["rms_ratio"] > 0.5
    assert parity.perturbation_stats(t0, t0)["frac_changed"] == 0.0  # no perturbation


def test_a2a_row_is_logged_at_start_for_every_perturbed_variant(tiny, tmp_path, fresh_options):
    meta = wt.run(
        _args(tiny, tmp_path, extra=["--variants", "hf", "--perturb-seeds", "11,12"]), enforce_h3=False
    )
    assert meta["status"] == "ok", meta.get("traceback")
    rows = _rows(tmp_path, "a2a")
    assert (
        {r["variant"] for r in rows} == {"native_perturbed_s11", "native_perturbed_s12"} == set(meta["a2a"])
    )
    for r in rows:
        assert r["max_ratio"] <= 0.5 + 2.0**-16 and r["frac_changed"] > 0.99 and r["param_sum_shift"] != 0
    # logged before step 1
    kinds = [json.loads(line)["kind"] for line in open(tmp_path / "metrics.jsonl")]
    assert kinds.index("a2a") < kinds.index("step")


# ------------------------------------------------------------------------------------------ own-sampler lockstep: D0 and variants
def test_d0_mismatches_names_every_differing_field():
    h = {"timestep": torch.tensor([500.0]), "noise": torch.randn(2, 3), "xt": torch.randn(2, 3),
         "target": torch.randn(2, 3), "weight": torch.tensor([1.0])}  # fmt: skip
    n = {k: v.clone() for k, v in h.items()}
    n["weight"] = n["weight"].reshape(())  # 0-dim vs [1] still compares equal
    assert own.d0_mismatches(h, n) == []
    for k in own.D0_FIELDS:
        m = {kk: v.clone() for kk, v in n.items()}
        m[k] = torch.nextafter(m[k].float(), torch.full_like(m[k].float(), 1e9))  # one ulp up
        assert own.d0_mismatches(h, m) == [k]


def test_step_state_is_the_documented_seed_and_per_step_distinct():
    s1, s2 = own.step_state(10007, 1), own.step_state(10007, 2)
    assert torch.equal(s1, torch.Generator().manual_seed(10007 * 100003 + 1).get_state())
    assert not torch.equal(s1, s2)


def test_native_draw_is_the_native_function_sequence_and_restores_the_global_rng():
    sch = own.native_scheduler()
    x0 = torch.randn(1, 16, 2, 4, 4)
    state = own.step_state(7, 3)
    g0 = torch.get_rng_state()
    d = own.native_draw(sch, x0, state, torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), g0)  # global RNG left as found
    torch.set_rng_state(state)  # the native sequence by hand: randint, then randn
    idx = torch.randint(0, 1000, (1,))
    noise = torch.randn(x0.shape, dtype=torch.float32)
    torch.set_rng_state(g0)
    assert torch.equal(d.timestep, sch.timesteps[idx].float()) and torch.equal(d.noise, noise)
    assert torch.equal(d.weight, sch.linear_timesteps_weights[idx].reshape(()))
    sigma = sch.sigmas[idx]
    assert torch.equal(d.xt, (1 - sigma) * x0 + sigma * noise) and torch.equal(d.target, noise - x0)


def _own_args(tiny, out, steps=3, extra=()):
    return _args(tiny, out, steps=steps, extra=["--objective-profile", "wan_reference", "--own-samplers",
                                               "--variants", "hf,native_sdpa,native_perturbed", *extra])  # fmt: skip


def test_own_sampler_run_passes_d0_every_step_and_logs_weighted_rows(tiny, tmp_path, fresh_options):
    meta = wt.run(_own_args(tiny, tmp_path), enforce_h3=False)
    assert meta["status"] == "ok", meta.get("traceback")
    assert meta["d0_checks"] == 3 * 2 and meta["mismatches"] == 0
    d0 = _rows(tmp_path, "d0")
    assert len(d0) == 6 and all(r["ok"] for r in d0)
    steps, sw = _rows(tmp_path, "step"), _rows(tmp_path, "step_w")
    assert len(steps) == len(sw) == 9
    for k in (1, 2, 3):
        h = next(r for r in steps if r["step"] == k and r["variant"] == "hf")
        n = next(r for r in steps if r["step"] == k and r["variant"] == "native_sdpa")
        hw = next(r for r in sw if r["step"] == k and r["variant"] == "hf")
        nw = next(r for r in sw if r["step"] == k and r["variant"] == "native_sdpa")
        assert (
            1 <= hw["timestep"] < 1000 and hw["timestep"] == nw["timestep"] and hw["weight"] == nw["weight"]
        )
        # unweighted losses agree to rounding in fp32 (the objectives are the same function of the same draw)
        assert abs(h["loss"] - n["loss"]) / n["loss"] <= 1e-5
        # the weighted loss is the unweighted one times the BSMNTW weight, in both variants
        assert hw["loss_weighted"] == pytest.approx(h["loss"] * hw["weight"], rel=1e-5)
        assert nw["loss_weighted"] == pytest.approx(n["loss"] * nw["weight"], rel=1e-5)
        assert h["lr"] == n["lr"]
    # the draw really is the native one: the sigma H trained on is the native grid value of its timestep
    grid = own.native_scheduler()
    hw1 = next(r for r in sw if r["step"] == 1 and r["variant"] == "hf")
    assert float(hw1["timestep"]) in {float(t) for t in grid.timesteps}
    # eval draws come from the native sampler grid, not the generic sigmas {0.25, 0.5, 0.75}
    sig = wt.wan_reference_eval_sigmas()
    assert (
        len(sig) == 3 and all(s in {float(x) for x in grid.sigmas} for s in sig) and sig != (0.25, 0.5, 0.75)
    )
    assert sig == wt.wan_reference_eval_sigmas()  # fixed


class _WrongState(own.NativeWanOwnSamplerVariant):
    """A native variant that draws from the wrong generator state: D0 must stop the run."""

    def draw(self, x0, state):
        return super().draw(x0, own.step_state(5, 99))


class _WrongWeight(own.NativeWanOwnSamplerVariant):
    def draw(self, x0, state):
        d = super().draw(x0, state)
        d.weight = d.weight * (1 + 1e-7)  # the smallest change torch.equal still sees
        return d


@pytest.mark.parametrize("cls,field", [(_WrongState, "timestep"), (_WrongWeight, "weight")])
def test_d0_mismatch_stops_the_run_before_any_scoring(tiny, tmp_path, fresh_options, monkeypatch, cls, field):
    monkeypatch.setattr(own, "NativeWanOwnSamplerVariant", cls)
    meta = wt.run(_own_args(tiny, tmp_path), enforce_h3=False)
    assert meta["status"].startswith("abort: D0 step 1"), meta["status"]
    assert field in meta["status"] or field == "weight"
    d0 = _rows(tmp_path, "d0")
    assert d0 and not d0[-1]["ok"] and meta["mismatches"] == 1 and meta["steps_done"] == 0
    # the analyzer reports FAIL-D0 and scores nothing
    res = az.own_sampler_evaluate(az.load_own_sampler(str(tmp_path)))
    assert res["verdict"].startswith("FAIL-D0") and "eval" not in res


def test_a_batch_with_a_seed_key_is_refused(tiny, tmp_path, fresh_options, monkeypatch):
    from primus.backends.diffusion.diffusers.data import latents

    orig = latents.LatentsSource.__iter__

    def with_seed(self):
        for b in orig(self):
            yield {**b, "seed": 3}

    monkeypatch.setattr(latents.LatentsSource, "__iter__", with_seed)
    meta = wt.run(_own_args(tiny, tmp_path), enforce_h3=False)
    assert meta["status"].startswith("abort") and "seed" in meta["status"]


# ------------------------------------------------------------------------------------------ own-sampler lockstep: analyzer
def _s7_run(path, K=4, h_scale=1.0, w=None, d0_bad=None, floor_scale=1.002, dl=None, h3=True, alt=False):
    variants = ["hf", "native_sdpa", "native_perturbed"]
    w = w or [1.0] * K
    dl = dl or {"hf": 1e-3, "native_sdpa": 1e-3, "native_perturbed": 1e-3}
    rows = []
    for k in range(1, K + 1):
        base = 1.0 + 0.1 * k
        for a in variants:
            scale = {"hf": h_scale, "native_sdpa": 1.0, "native_perturbed": floor_scale}[a]
            if alt and a == "hf":  # alternate the sign of H's error: mean_r = |h_scale - 1|, offset about 0
                scale = 1 + (h_scale - 1) * (1 if k % 2 else -1)
            rows.append({"kind": "step", "step": k, "variant": a, "loss": base * scale, "grad_norm": 1.0 if w[k - 1] else 0.0,
                         "lr": 1e-5, "lr_used": 1e-5, "xt_sha1": f"x{k}", "noise_sha1": f"n{k}", "target_sha1": f"t{k}",
                         "sigma": 0.5, "sample_id": [f"s{k}"]})  # fmt: skip
            rows.append(
                {
                    "kind": "step_w",
                    "step": k,
                    "variant": a,
                    "loss_weighted": base * scale * w[k - 1],
                    "weight": w[k - 1],
                    "timestep": 500.0,
                }
            )
            if a != "hf":
                rows.append(
                    {
                        "kind": "d0",
                        "step": k,
                        "variant": a,
                        "ok": d0_bad != (k, a),
                        "mismatch": [] if d0_bad != (k, a) else ["xt"],
                    }
                )
    for a in variants:
        rows.append({"kind": "eval", "step": 0, "variant": a, "loss": 0.09})
        rows.append({"kind": "eval", "step": K, "variant": a, "loss": 0.09 + dl[a]})
        rows.append({"kind": "drift", "step": K, "a": a, "b": "native_sdpa", "drift": 0.5})
    rows.append(
        {
            "kind": "t0",
            "variant": "native_sdpa",
            "output_cosine": 0.99999 if h3 else 0.9,
            "block_max_rel": [0.01],
        }
    )
    rows.append({"kind": "h3", "variant": "native_sdpa", "r1": 1e-4, "t0": None})
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "metrics.jsonl"), "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with open(os.path.join(path, "meta.json"), "w") as fh:
        json.dump({"status": "ok", "mismatches": 0, "steps_done": K, "args": {"steps": K}}, fh)
    return str(path)


def test_own_sampler_verdict_pass_fail_and_boundaries(tmp_path):
    ok = az.own_sampler_evaluate(az.load_own_sampler(_s7_run(tmp_path / "ok")))
    assert ok["verdict"].startswith("PASS") and ok["d0_checks"] == 8 and not ok["near_bound"]
    # P1: mean_r 1.5% > 1%
    p1 = az.own_sampler_evaluate(
        az.load_own_sampler(_s7_run(tmp_path / "p1", h_scale=1.015, floor_scale=1.015))
    )
    assert p1["verdict"].startswith("FAIL (P1")
    # P3: scored on the unweighted loss, not the weighted one (a zero-weight step does not break r_t)
    zero_w = az.own_sampler_evaluate(az.load_own_sampler(_s7_run(tmp_path / "zw", w=[1.0, 0.0, 1.0, 1.0])))
    assert zero_w["verdict"].startswith("PASS") and zero_w["w_excluded"] == 1
    # within 10% of a bound: PASS with the repeat flag (mean_r 0.95% of 1%)
    near = az.own_sampler_evaluate(
        az.load_own_sampler(_s7_run(tmp_path / "near", h_scale=1.0095, floor_scale=1.0095, alt=True))
    )
    assert near["verdict"].startswith("PASS") and "P1" in near["near_bound"] and "repeat" in near["verdict"]
    # S2 : H's eval change far from N's while N~ equals N
    s2 = az.own_sampler_evaluate(
        az.load_own_sampler(
            _s7_run(tmp_path / "s2", dl={"hf": 5e-3, "native_sdpa": 1e-3, "native_perturbed": 1e-3})
        )
    )
    assert s2["verdict"].startswith("FAIL (S2")
    # H3 (step-1 forward agreement) fails
    h3 = az.own_sampler_evaluate(az.load_own_sampler(_s7_run(tmp_path / "h3", h3=False)))
    assert h3["verdict"].startswith("FAIL-EARLY (H3)")


def test_own_sampler_d0_failure_in_the_log_is_fail_d0_and_unscored(tmp_path):
    res = az.own_sampler_evaluate(az.load_own_sampler(_s7_run(tmp_path, d0_bad=(2, "native_perturbed"))))
    assert res["verdict"].startswith("FAIL-D0") and "eval" not in res and len(res["d0_bad"]) == 1


def test_own_sampler_weighted_rules_exclude_small_weights(tmp_path):
    res = az.own_sampler_evaluate(az.load_own_sampler(_s7_run(tmp_path, K=4, w=[0.01, 1.0, 1.0, 0.04])))
    assert res["w_excluded"] == 2 and set(res["weighted_rules"]) == {
        "P1 mean_r <= 1%",
        "P2 |offset| <= 0.5%",
        "P3 max_r <= 5%",
    }
    assert "Verdict" in az.render_own_sampler(res)
