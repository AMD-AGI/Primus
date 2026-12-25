###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The curve gate and the run-artifact converter: synthetic curves with known drifts and a
fake run directory. Pure Python; no GPU, no model."""

import copy
import json
import math

import pytest
from diffusion_parity import curves_from_runs as cr
from diffusion_parity import parity_gate as pg


def make_curve(n=40, model="m", config="c1", hardware="hw", loss0=1.0, ms=1000.0, mem=100.0):
    steps = [
        {
            "step": i,
            "loss": loss0 * (1.0 + 0.5 / i),
            # step 1 carries the compile cost
            "step_ms": ms * (3.0 if i == 1 else 1.0),
            "peak_mem_gib": mem * (0.9 if i == 1 else 1.0),
        }
        for i in range(1, n + 1)
    ]
    return {
        "schema_version": 1,
        "metadata": {"model": model, "config": config, "commit": "abc", "hardware": hardware},
        "steps": steps,
    }


def status(results):
    return {r.name: r.status for r in results}


def test_identical_curves_pass():
    ref = make_curve()
    res = pg.run_gate(ref, copy.deepcopy(ref))
    assert (
        status(res)["steps"] == status(res)["loss"] == status(res)["time"] == status(res)["memory"] == pg.PASS
    )
    assert pg.overall(res) == pg.PASS
    # the fp32 block / cosine criteria have no data: NOT RUN, never PASS; strict mode makes that a failure
    assert status(res)["blocks"] == status(res)["cosine"] == pg.NOT_RUN
    assert pg.overall(res, strict=True) == pg.FAIL


def test_loss_drift_1p5_percent_fails_and_half_percent_passes():
    ref = make_curve()
    bad = copy.deepcopy(ref)
    for s in bad["steps"]:
        s["loss"] *= 1.015
    r = pg.check_loss(ref, bad)
    assert r.status == pg.FAIL and r.value == pytest.approx(0.015)
    ok = copy.deepcopy(ref)
    for s in ok["steps"]:
        s["loss"] *= 1.005
    assert pg.check_loss(ref, ok).status == pg.PASS


def test_late_drift_fails_even_when_the_mean_is_small():
    ref = make_curve(n=100)
    cand = copy.deepcopy(ref)
    for s in cand["steps"][-10:]:  # the final 10 % diverge by 5 %; the mean over 100 steps is only 0.5 %
        s["loss"] *= 1.05
    r = pg.check_loss(ref, cand)
    assert r.status == pg.FAIL


def test_step_time_regression_3_percent_fails_and_1_percent_passes():
    ref = make_curve()
    slow = copy.deepcopy(ref)
    for s in slow["steps"][1:]:
        s["step_ms"] *= 1.03
    r = pg.check_time(ref, slow)
    assert r.status == pg.FAIL and r.value == pytest.approx(0.03)
    near = copy.deepcopy(ref)
    for s in near["steps"][1:]:
        s["step_ms"] *= 1.01
    assert pg.check_time(ref, near).status == pg.PASS
    assert pg.check_time(ref, slow, tol=0.01).status == pg.FAIL  # the +-1 % MLPerf Flux bar
    half = copy.deepcopy(ref)
    for s in half["steps"][1:]:
        s["step_ms"] *= 1.005
    assert pg.check_time(ref, half, tol=0.01).status == pg.PASS


def test_memory_regression_6_percent_fails_and_4_percent_passes():
    ref = make_curve()
    big = copy.deepcopy(ref)
    for s in big["steps"]:
        s["peak_mem_gib"] *= 1.06
    assert pg.check_memory(ref, big).status == pg.FAIL
    ok = copy.deepcopy(ref)
    for s in ok["steps"]:
        s["peak_mem_gib"] *= 1.04
    assert pg.check_memory(ref, ok).status == pg.PASS


def test_step_one_is_not_timed_but_its_loss_is_compared():
    ref = make_curve()
    cand = copy.deepcopy(ref)
    cand["steps"][0]["step_ms"] *= 5  # a slower compile in step 1 only
    assert pg.check_time(ref, cand).status == pg.PASS
    cand["steps"][0]["peak_mem_gib"] *= 0.5  # step 1 memory below the peak does not matter either
    assert pg.check_memory(ref, cand).status == pg.PASS
    # a different step-1 loss (different init / data) is a real difference: with a 40-step mean it is diluted, with a
    # 2-step curve it fails
    short_ref, short_cand = make_curve(n=2), make_curve(n=2)
    short_cand["steps"][0]["loss"] *= 1.5
    assert pg.check_loss(short_ref, short_cand).status == pg.FAIL


def test_time_skip_is_clamped_on_short_curves():
    ref, cand = make_curve(n=4), make_curve(n=4)
    assert pg.check_time(ref, cand, skip=10).status == pg.PASS  # still times the second half


def test_length_mismatch_fails_and_does_not_compare_a_prefix():
    ref, cand = make_curve(n=40), make_curve(n=30)
    res = pg.run_gate(ref, cand)
    st = status(res)
    assert st["steps"] == pg.FAIL
    assert st["loss"] == st["time"] == st["memory"] == pg.NOT_RUN
    assert pg.overall(res) == pg.FAIL


def test_missing_timing_and_memory_is_not_run():
    ref = make_curve()
    cand = copy.deepcopy(ref)
    for s in cand["steps"]:
        s["step_ms"] = s["peak_mem_gib"] = None
    st = status(pg.run_gate(ref, cand))
    assert st["loss"] == pg.PASS and st["time"] == st["memory"] == pg.NOT_RUN


def test_parity_fields_from_metadata():
    ref = make_curve()
    cand = copy.deepcopy(ref)
    cand["metadata"]["parity"] = {"block_fp32_rel_err": 5e-5, "full_bf16_cosine": 0.99995}
    st = status(pg.run_gate(ref, cand))
    assert st["blocks"] == st["cosine"] == pg.PASS
    cand["metadata"]["parity"] = {"block_fp32_rel_err": 2e-4, "full_bf16_cosine": 0.9998}
    st = status(pg.run_gate(ref, cand))
    assert st["blocks"] == st["cosine"] == pg.FAIL


def test_tensor_parity():
    r = [1.0, -2.0, 3.0, 4.0]
    assert pg.tensor_parity(r, r) == {"rel_err": 0.0, "cosine": pytest.approx(1.0)}
    p = pg.tensor_parity(r, [1.0, -2.0, 3.0, 4.0004])
    assert p["rel_err"] == pytest.approx(1e-4) and p["cosine"] > 0.9999
    with pytest.raises(ValueError):
        pg.tensor_parity(r, r[:3])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("where", ["cand", "ref"])
@pytest.mark.parametrize("position", [0, 3], ids=["first", "last"])
def test_a_non_finite_element_is_not_dropped_from_the_tensor_parity_and_fails_the_gate(bad, where, position):
    """``max`` over the elements keeps what it holds when a comparison is false, so a nan after the first element did
    not reach the relative error (the gate then passed the blocks criterion on the finite part)."""
    r, c = [1.0, -2.0, 3.0, 4.0], [1.0, -2.0, 3.0, 4.0]
    (c if where == "cand" else r)[position] = bad
    p = pg.tensor_parity(r, c)
    assert not math.isfinite(p["rel_err"])
    cand = make_curve()
    cand["metadata"]["parity"] = {"block_fp32_rel_err": p["rel_err"], "full_bf16_cosine": 0.99999}
    assert status(pg.run_gate(make_curve(), cand))["blocks"] == pg.FAIL


@pytest.mark.parametrize("key,value", [("model", "other"), ("config", "c2"), ("hardware", "other-node")])
def test_gate_rejects_metadata_mismatch(key, value):
    ref = make_curve()
    cand = make_curve()
    cand["metadata"][key] = value
    with pytest.raises(pg.MetadataMismatch, match=key):
        pg.run_gate(ref, cand)


def test_commit_may_differ():
    ref, cand = make_curve(), make_curve()
    cand["metadata"]["commit"] = "def"
    assert pg.overall(pg.run_gate(ref, cand)) == pg.PASS


def test_reader_rejects_expected_model_or_config_mismatch(tmp_path):
    path = tmp_path / "ref.json"
    pg.write_curve(str(path), make_curve(model="wan", config="c1"))
    assert pg.load_curve(str(path), expect={"model": "wan", "config": "c1"})["metadata"]["model"] == "wan"
    with pytest.raises(pg.MetadataMismatch, match="model"):
        pg.load_curve(str(path), expect={"model": "flux"})
    with pytest.raises(pg.MetadataMismatch, match="config"):
        pg.load_curve(str(path), expect={"config": "c2"})


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(schema_version=2),
        lambda c: c["metadata"].pop("commit"),
        lambda c: c["steps"].pop(3),  # a hole in the step numbers
        lambda c: c["steps"][0].update(loss=float("nan")),
        lambda c: c["steps"][1].update(step_ms=-1.0),
        lambda c: c.update(steps=[]),
    ],
)
def test_reader_rejects_malformed_curves(tmp_path, mutate):
    c = make_curve(n=6)
    mutate(c)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(c))  # json.dumps writes NaN as a bare token, which json.load reads back
    with pytest.raises(pg.CurveError):
        pg.load_curve(str(path))


def test_cli_exit_codes(tmp_path, capsys):
    ref, bad, other = make_curve(), make_curve(), make_curve(model="other")
    for s in bad["steps"]:
        s["loss"] *= 1.015
    paths = {}
    for name, c in (("ref", ref), ("same", copy.deepcopy(ref)), ("bad", bad), ("other", other)):
        paths[name] = str(tmp_path / f"{name}.json")
        pg.write_curve(paths[name], c)
    assert pg.main(["--reference", paths["ref"], "--candidate", paths["same"]]) == 0
    assert "GATE PASS" in capsys.readouterr().out
    assert pg.main(["--reference", paths["ref"], "--candidate", paths["bad"]]) == 1
    assert "GATE FAIL" in capsys.readouterr().out
    assert pg.main(["--reference", paths["ref"], "--candidate", paths["other"]]) == 2
    assert (
        pg.main(["--reference", paths["ref"], "--candidate", paths["ref"], "--strict"]) == 1
    )  # blocks NOT RUN
    assert pg.main(["--reference", paths["ref"], "--candidate", str(tmp_path / "missing.json")]) == 2


# ----------------------------------------------------------------------------- the converter
def fake_run(root, name, losses, step_ms, mem, config="cfg", commit="sha1"):
    d = root / name
    (d / "out").mkdir(parents=True)
    steps = [{"step": i + 1, "loss": l, "step_time_ms": t} for i, (l, t) in enumerate(zip(losses, step_ms))]
    (d / "out" / "run_summary.json").write_text(
        json.dumps({"steps": steps, "steps_completed": len(steps), "config_hash_no_paths": config})
    )
    lines = [
        f"[2026] \x1b[36mrank-0/8\x1b[0m [diffusers] step {i + 1} loss={l:.4f} lr=1e-05 mem_peak_allocated_gb={m}"
        for i, (l, m) in enumerate(zip(losses, mem))
    ]
    lines.insert(
        1, "[2026] rank-3/8 [diffusers] step 1 loss=9 mem_peak_allocated_gb=999"
    )  # not matched twice: last wins
    (d / "log.txt").write_text("\n".join(lines) + "\n")
    (d / "wrapper_meta.txt").write_text(f"image=x\ngit_sha={commit}\n")
    return str(d)


def test_converter_run_dirs_median_of_three(tmp_path):
    a = fake_run(tmp_path, "r1", [1.0, 2.0], [100.0, 10.0], [5.0, 6.0])
    b = fake_run(tmp_path, "r2", [1.0, 2.2], [120.0, 12.0], [5.0, 6.0])
    c = fake_run(tmp_path, "r3", [1.0, 2.1], [110.0, 11.0], [5.0, 6.0])
    curve = cr.curve_from_run_dirs([a, b, c], {"model": "wan", "hardware": "hw", "label": "t"})
    pg.validate_curve(curve)
    assert [s["step_ms"] for s in curve["steps"]] == [110.0, 11.0]
    assert curve["steps"][1]["loss"] == pytest.approx(2.1)
    assert (
        curve["steps"][1]["peak_mem_gib"] == 6.0
    )  # the rank-3 line of step 1 was not the last: log order, last wins
    assert curve["metadata"]["config"] == "cfg" and curve["metadata"]["commit"] == "sha1"
    assert curve["metadata"]["n_runs"] == 3
    assert curve["metadata"]["max_loss_spread_between_runs"] == pytest.approx(0.2 / 2.1)


def test_converter_rejects_mixed_configs_and_unfinished_runs(tmp_path):
    a = fake_run(tmp_path, "r1", [1.0, 2.0], [1.0, 1.0], [1.0, 1.0], config="A")
    b = fake_run(tmp_path, "r2", [1.0, 2.0], [1.0, 1.0], [1.0, 1.0], config="B")
    with pytest.raises(pg.CurveError, match="configs"):
        cr.curve_from_run_dirs([a, b], {"model": "m", "hardware": "h"})
    (tmp_path / "empty").mkdir()
    with pytest.raises(pg.CurveError, match="run_summary"):
        cr.curve_from_run_dirs([str(tmp_path / "empty")], {"model": "m", "hardware": "h"})


def test_converter_losses_jsonl_is_loss_only(tmp_path):
    f = tmp_path / "losses_ref.jsonl"
    f.write_text(
        "\n".join(json.dumps({"step": i, "loss": str(1.0 / i), "loss_hex": "0x0"}) for i in (1, 2, 3)) + "\n"
    )
    out = tmp_path / "c.json"
    rc = cr.main(
        [
            "--losses-jsonl",
            str(f),
            "--out",
            str(out),
            "--model",
            "m",
            "--hardware",
            "h",
            "--config",
            "c",
            "--commit",
            "x",
        ]
    )
    assert rc == 0
    curve = pg.load_curve(str(out))
    assert [s["step_ms"] for s in curve["steps"]] == [None] * 3
    st = status(pg.run_gate(curve, copy.deepcopy(curve)))
    assert st["loss"] == pg.PASS and st["time"] == st["memory"] == pg.NOT_RUN
    # config and commit are mandatory for the loss-only source
    with pytest.raises(SystemExit):
        cr.main(["--losses-jsonl", str(f), "--out", str(out), "--model", "m", "--hardware", "h"])


def test_converter_rejects_gaps_in_jsonl(tmp_path):
    f = tmp_path / "l.jsonl"
    f.write_text(json.dumps({"step": 1, "loss": 1}) + "\n" + json.dumps({"step": 3, "loss": 1}) + "\n")
    with pytest.raises(pg.CurveError):
        cr.read_losses_jsonl(str(f))


# ----------------------------------------------------------------------------- a curve written and read back
def test_written_curve_is_labelled_and_gates_itself(tmp_path):
    path = str(tmp_path / "ref.json")
    curve = make_curve(model="wan2.1-14b")
    curve["metadata"]["label"] = "40-STEP STAND-IN, NOT a 1000-step curve"
    pg.write_curve(path, curve)
    ref = pg.load_curve(path, expect={"model": "wan2.1-14b"})
    assert len(ref["steps"]) == 40
    label = ref["metadata"]["label"]
    assert "40-STEP STAND-IN" in label and "NOT a 1000-step" in label
    res = pg.run_gate(ref, copy.deepcopy(ref))
    assert pg.overall(res) == pg.PASS
    assert status(res)["time"] == status(res)["memory"] == pg.PASS
    # the curve is sensitive to the gate: 1.5 % loss drift fails on it
    bad = copy.deepcopy(ref)
    for s in bad["steps"]:
        s["loss"] *= 1.015
    assert pg.check_loss(ref, bad).status == pg.FAIL
