###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What examples/megatron/models/minimax-m3/run_minimax_m3_mi455x.sh decides about MegaMoE, gradient
accumulation fusion and the grouped GEMM backend, run in a copy of the tree: `primus-cli` records its
arguments, the Triton patch is a stub and TURBO_DIR names a stand-in Primus-Turbo checkout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "examples" / "megatron" / "models"

GATE = "def grouped_gemm_bf16_variable_k_accum_supported(OUT_M, OUT_N, avg_m=0{}):\n    return True\n"


def _turbo(path, gate_takes_out_dtype):
    """A Primus-Turbo checkout as the launch script reads it: the gfx1250 attention and MegaMoE
    directories, and the grouped GEMM module with its accumulate gate."""
    flydsl = path / "primus_turbo" / "flydsl"
    for package in ("attention/gfx1250", "mega/gfx1250", "grouped_gemm"):
        (flydsl / package).mkdir(parents=True)
    for package in (path / "primus_turbo", flydsl, flydsl / "grouped_gemm"):
        (package / "__init__.py").write_text("")
    (flydsl / "grouped_gemm" / "grouped_gemm_bf16_kernel_gfx1250.py").write_text(
        GATE.format(", out_dtype=None" if gate_takes_out_dtype else "")
    )
    return path


@pytest.fixture
def tree(tmp_path):
    models = tmp_path / "repo" / "examples" / "megatron" / "models"
    (models / "minimax-m3").mkdir(parents=True)
    shutil.copy(MODELS / "mi455x_launcher.sh", models / "mi455x_launcher.sh")
    shutil.copy(MODELS / "minimax-m3" / "run_minimax_m3_mi455x.sh", models / "minimax-m3")
    patches = tmp_path / "repo" / "runner" / "helpers" / "patches"
    patches.mkdir(parents=True)
    (patches / "13_triton_gfx1250_expert_scheduling.sh").write_text("exit 2\n")
    primus_cli = tmp_path / "repo" / "primus-cli"
    primus_cli.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    primus_cli.chmod(0o755)
    _turbo(tmp_path / "turbo_0_7_1", gate_takes_out_dtype=True)
    _turbo(tmp_path / "turbo_before", gate_takes_out_dtype=False)
    return tmp_path


def launch(tree, turbo, **env):
    keep = {k: v for k, v in os.environ.items() if k in ("HOME", "LANG", "LC_ALL")}
    keep.update(
        # the interpreter of this test run first, for `python3 -m primus.core.utils.turbo_capability`
        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        PYTHONPATH=str(ROOT),
        PRIMUS_USER="tester",
        PRIMUS_LAUNCHER="direct",
        TURBO_DIR=str(tree / turbo),
        HIPBLASLT_TUNING_OVERRIDE_FILE="",
        **env,
    )
    script = tree / "repo" / "examples" / "megatron" / "models" / "minimax-m3" / "run_minimax_m3_mi455x.sh"
    return subprocess.run(["/bin/bash", str(script)], env=keep, text=True, capture_output=True, cwd=tree)


def decisions(result):
    """The three switches as the launch script passes them to `primus-cli`."""
    args = result.stdout.splitlines()
    return tuple(
        args[args.index(f"--{name}") + 1]
        for name in ("use_turbo_mega_moe", "gradient_accumulation_fusion", "turbo_grouped_gemm_backend")
    )


@pytest.mark.parametrize(
    "turbo, gpus, mega_moe, fusion, expected",
    [
        # one GPU: the fusion with the FlyDSL grouped GEMM, from the Primus-Turbo whose gate takes out_dtype
        ("turbo_0_7_1", 1, None, None, ("False", "True", "bf16:flydsl")),
        ("turbo_0_7_1", 1, "False", None, ("False", "True", "bf16:flydsl")),
        ("turbo_0_7_1", 1, "False", "True", ("False", "True", "bf16:flydsl")),
        ("turbo_0_7_1", 1, "False", "False", ("False", "False", "bf16:flydsl")),
        ("turbo_before", 1, None, None, ("False", "False", "bf16:flydsl")),
        ("turbo_before", 1, "False", None, ("False", "False", "bf16:flydsl")),
        ("turbo_before", 1, "False", "True", ("False", "True", "default")),
        # four GPUs: MegaMoE, whose own kernel accumulates; without it the fusion stays off
        ("turbo_0_7_1", 4, None, None, ("True", "True", "default")),
        ("turbo_0_7_1", 4, "True", None, ("True", "True", "default")),
        ("turbo_0_7_1", 4, "False", None, ("False", "False", "bf16:flydsl")),
        ("turbo_before", 4, None, None, ("True", "True", "default")),
        ("turbo_before", 4, "False", None, ("False", "False", "bf16:flydsl")),
    ],
)
def test_switches_resolve_the_same_whether_use_turbo_mega_moe_is_given_or_auto(
    tree, turbo, gpus, mega_moe, fusion, expected
):
    env = {"GPUS_PER_NODE": str(gpus)}
    if mega_moe is not None:
        env["USE_TURBO_MEGA_MOE"] = mega_moe
    if fusion is not None:
        env["GRADIENT_ACCUMULATION_FUSION"] = fusion
    result = launch(tree, turbo, **env)
    assert result.returncode == 0, result.stderr
    assert "unbound variable" not in result.stderr
    assert decisions(result) == expected


def test_asking_for_the_fusion_on_flydsl_is_refused_where_its_gate_has_no_out_dtype(tree):
    env = {"GRADIENT_ACCUMULATION_FUSION": "True", "TURBO_GROUPED_GEMM_BACKEND": "bf16:flydsl"}
    result = launch(tree, "turbo_before", USE_TURBO_MEGA_MOE="False", **env)
    assert result.returncode == 2
    assert "gradient accumulation fusion needs TURBO_GROUPED_GEMM_BACKEND=default" in result.stderr
    assert str(tree / "turbo_before" / "primus_turbo") in result.stderr
    assert launch(tree, "turbo_0_7_1", USE_TURBO_MEGA_MOE="False", **env).returncode == 0
