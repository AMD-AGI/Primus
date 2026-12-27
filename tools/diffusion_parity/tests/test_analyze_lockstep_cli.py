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


def test_no_mode_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        az.main([])
    assert exc.value.code == 2
    assert "--census" in capsys.readouterr().err
