###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The gradient census on a GPU (tiny random Wan): fp32 H vs native (M1, AC on, TF32 off), the bf16 runs, the metric
tables. Exercises every code path of the full-size run; the thresholds of M2 are not asserted on a random tiny model."""

import json

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusion_parity import wan_census as wc  # noqa: E402
from diffusion_parity.tests.wan_traj_helpers import make_tiny_run  # noqa: E402

from tests.integration_tests.backends.diffusion.diffusers.hardware import (  # noqa: E402
    require_gpus,
)

pytestmark = pytest.mark.gpu


def test_tiny_wan_census_m1_passes_and_bf16_tables_are_complete(tmp_path):
    require_gpus(1)
    weights, data = make_tiny_run(tmp_path / "run")
    out = tmp_path / "out"
    meta = wc.run(wc.parse_args(["--weights", weights, "--data", data, "--seed", "3", "--out", str(out)]))
    assert meta["status"] == "ok", meta.get("traceback") or meta["status"]
    assert (
        meta["fp32_settings"]["cuda.matmul.allow_tf32"] is False
        and meta["fp32_settings"]["cudnn.allow_tf32"] is False
    )
    v = meta["verdict"]
    assert v["M1"]["pass"], v["M1"]
    d = json.load(open(out / "census.json"))["draws"]
    assert [x["label"] for x in d] == ["step1", "step2", "lowsigma"]
    for x in d:
        assert set(x["runs"]) == {
            "N_fp32",
            "H_fp32",
            "H_bf16_a",
            "N_bf16_a",
            "H_bf16_b",
            "N_bf16_b",
            "N_bf16_eff",
        }
        assert x["m2"]["H_bf16_a"]["grads"]["groups"] and set(x["m3"]) == {
            "H_repeat",
            "N_repeat",
            "N_flash_vs_eff",
        }
        assert x["m2"]["N_bf16_a"]["grads"]["global"]["cos"] > 0.9
    assert "M2t" in v and "M2_ratio_reference" in v


def test_tiny_wan_strata_census_runs_end_to_end_with_accumulation_and_a_verdict(tmp_path):
    """The strata design on a GPU: strata, tail probe, repeats on the first draw only, CPU accumulation, M2t output."""
    require_gpus(1)
    weights, data = make_tiny_run(tmp_path / "run")
    out = tmp_path / "out"
    argv = ["--weights", weights, "--data", data, "--seed", "3", "--design", "strata", "--n-strata", "4", "--perm", "2,0,3,1",
            "--skip-batches", "1", "--tail-sigmas", "0.2", "--repeat-draws", "1", "--out", str(out)]  # fmt: skip
    meta = wc.run(wc.parse_args(argv))
    assert meta["status"] == "ok", meta.get("traceback") or meta["status"]
    v = meta["verdict"]
    assert v["M1"]["pass"] and v["M1"]["n_draws"] == 5
    m2 = v["M2t"]
    assert m2["primary"]["n"] == 4 and m2["primary"]["verdict"] in (
        "PASS",
        "PASS with tail flag",
        "LESS ACCURATE",
        "INCONCLUSIVE",
    )
    assert len(m2["tail_probes"]) == 1 and len(m2["groups"]["per_group"]) >= 6 and m2["accumulated"]["n"] == 4
    assert m2["floors"]["repeat_bit_identical"]["H_repeat"] == [True]
    d = json.load(open(out / "census.json"))["draws"]
    assert "H_bf16_b" in d[0]["runs"] and "H_bf16_b" not in d[1]["runs"] and "N_bf16_eff" in d[4]["runs"]
