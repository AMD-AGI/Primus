###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``sampler_parity.py`` on a GPU: the random tiny Wan (every code path of the full run, seconds) and the real Wan 2.1
T2V 1.3B weights (480x832x17 frames, 10 ODE steps, one GPU, about 10 minutes).

The real-weight test skips when the weights are not on the machine; ``--require-gpu`` only turns a missing GPU into a
failure. Run through the project's GPU wrapper, never on a shared device directly::

    pytest tools/diffusion_parity/tests/test_sampler_parity_gpu.py --require-gpu -s

The JSON of the real run is written under pytest's temporary directory and its path is printed (``-s``)."""

import json

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusion_parity import sampler_parity as sp  # noqa: E402

from tests.integration_tests.backends.diffusion.diffusers.hardware import (  # noqa: E402
    require_gpus,
)

pytestmark = pytest.mark.gpu


def test_tiny_wan_runs_every_variant_on_a_gpu(tmp_path):
    require_gpus(1)
    out = tmp_path / "tiny.json"
    argv = ["--tiny", "--device", "cuda", "--height", "32", "--width", "32", "--frames", "5", "--steps", "4",
            "--sde-steps", "3", "--out", str(out)]  # fmt: skip
    res = sp.run(sp.parse_args(argv))
    assert res["status"] == "ok", res.get("traceback")
    assert res["ode"]["fp32"]["rel_l2"] < 1e-5, res["ode"]["fp32"]
    assert res["gates"]["ode_bf16_rel_l2"] and res["gates"]["sde_fp32_max_abs"], res["gates"]
    assert set(res["sde"]) == {"fp32", "bf16_autocast", "bf16_rollout"}
    assert json.loads(out.read_text())["meta"]["device"] == "cuda"


def real_snapshot_or_skip(weights=None):
    """The local snapshot of the real Wan 2.1 T2V 1.3B weights; skips the test when they are not on the machine."""
    try:
        return sp.resolve_snapshot(weights or sp.DEFAULT_WEIGHTS)
    except FileNotFoundError as exc:
        pytest.skip(f"Wan 2.1 T2V 1.3B weights not available: {exc}")


def test_real_wan_1_3b_sampler_matches_the_stock_pipeline(tmp_path_factory):
    require_gpus(1)
    snapshot = real_snapshot_or_skip()
    missing = sp.missing_weight_files(snapshot)
    if missing:
        pytest.skip(f"Wan 2.1 T2V 1.3B files missing under {snapshot}: {missing}")
    out = tmp_path_factory.mktemp("sampler_parity") / "sampler_parity.json"
    res = sp.run(sp.parse_args(["--out", str(out)]))
    print("sampler_parity json:", out)
    print(json.dumps({"ode": res.get("ode"), "gates": res.get("gates")}, indent=1))
    assert res["status"] == "ok", res.get("traceback") or res.get("error")
    # gates: ODE bf16 relative L2 <= 1e-2, SDE fp32 replay <= 1e-3 per step. The fp32 ODE variant and the
    # bf16 SDE variants are recorded in the JSON, not gated here.
    assert res["gates"]["ode_bf16_rel_l2"], res["ode"]["bf16"]
    assert res["gates"]["sde_fp32_max_abs"], res["sde"]["fp32"]
