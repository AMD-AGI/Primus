###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``analyze_lockstep`` command line itself (the other tests call its evaluate functions directly). CPU, no model."""

import json

import pytest
from diffusion_parity import analyze_lockstep as az


def test_census_option_prints_the_census_report(tmp_path, capsys):
    (tmp_path / "census.json").write_text(
        json.dumps({"verdict": {"M1": {"pass": True, "worst": "ok", "failures": []}}, "draws": []})
    )
    assert az.main(["--census", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "## Gradient census" in out and "M1: PASS" in out


def test_census_report_prints_the_worst_per_tensor_relative_error(tmp_path, capsys):
    m1 = {
        "loss_rel": 0.0,
        "out_cos": 1.0,
        "block_rel": [0.0],
        "grads": {"min_tensor_cos": ["w", 1.0], "global": {"rel": 0.0}, "max_tensor_rel": ["w", 0.5]},
        "massive_activations": {"17": {"top_abs": [1.0], "rms": 1.0}},
    }
    draw = {"label": "s00", "sigma": 0.3, "runs": {}, "m1": m1}
    verdict = {
        "M1": {
            "pass": True,
            "worst": "ok",
            "failures": [],
            "worst_tensor_rel": {"rel": 0.5, "tensor": "w", "draw": "s00"},
        }
    }
    (tmp_path / "census.json").write_text(json.dumps({"verdict": verdict, "draws": [draw]}))
    assert az.main(["--census", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert (
        "M1 worst per-tensor relative error: {'rel': 0.5, 'tensor': 'w', 'draw': 's00'} (information only)"
        in out
    )
    assert "max tensor rel ['w', 0.5] (information only)" in out
    del m1["grads"]["max_tensor_rel"]  # a census file of an older run has none: the report still renders
    del verdict["M1"]["worst_tensor_rel"]
    (tmp_path / "census.json").write_text(json.dumps({"verdict": verdict, "draws": [draw]}))
    assert az.main(["--census", str(tmp_path)]) == 0
    assert "max tensor rel" not in capsys.readouterr().out


def test_no_mode_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        az.main([])
    assert exc.value.code == 2
    assert "--census" in capsys.readouterr().err
