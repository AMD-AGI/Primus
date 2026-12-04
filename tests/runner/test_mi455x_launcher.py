###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""examples/megatron/models/mi455x_launcher.sh, the library the MI455X launch scripts source, driven by a
small launch script in a copy of the tree: `docker` is a recorder and the Triton patch a stub."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "examples" / "megatron" / "models" / "mi455x_launcher.sh"

DEMO = """#!/bin/bash
set -euo pipefail
source "$(dirname "$(realpath "$0")")/../mi455x_launcher.sh"
mi455x_init
export GPUS_PER_NODE=${GPUS_PER_NODE:-1}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export DEMO_SETTING=${DEMO_SETTING:-x}
mi455x_hipblaslt_tuning "$(dirname "${SCRIPT}")/tuning.txt"
mi455x_experiment demo_exp
mi455x_launch demo-mi455x "${MI455X_FORWARD[@]}" DEMO_SETTING -- "$@"
mi455x_patch_triton
mi455x_env_args DEMO=1
mi455x_log_dir
printf 'ENV_ARGS %s\\n' "${ENV_ARGS[*]}"
echo "HIPBLASLT ${HIPBLASLT_TUNING_OVERRIDE_FILE-unset}"
echo "LOG_DIR ${LOG_DIR}"
"""


@pytest.fixture
def tree(tmp_path):
    """A repository root with the library, a launch script that uses all of it, and stand-ins."""
    models = tmp_path / "repo" / "examples" / "megatron" / "models"
    (models / "demo").mkdir(parents=True)
    shutil.copy(LIBRARY, models / "mi455x_launcher.sh")
    (models / "demo" / "run.sh").write_text(DEMO)
    (models / "demo" / "tuning.txt").write_text("tuned\n")
    patches = tmp_path / "repo" / "runner" / "helpers" / "patches"
    patches.mkdir(parents=True)
    (patches / "13_triton_gfx1250_expert_scheduling.sh").write_text('exit "${STUB_PATCH_RC:-2}"\n')
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin" / "docker"
    docker.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    docker.chmod(0o755)
    (tmp_path / "turbo").mkdir()
    return tmp_path


def launch(tree, *args, **env):
    keep = {k: v for k, v in os.environ.items() if k in ("HOME", "LANG", "LC_ALL")}
    keep.update(PATH=f"{tree / 'bin'}:{os.environ['PATH']}", PRIMUS_USER="tester", UNRELATED="1", **env)
    script = tree / "repo" / "examples" / "megatron" / "models" / "demo" / "run.sh"
    return subprocess.run(
        ["/bin/bash", str(script), *args], env=keep, text=True, capture_output=True, cwd=tree
    )


def test_direct_mode_builds_the_primus_cli_environment(tree):
    turbo, repo = tree / "turbo", tree / "repo"
    result = launch(tree, PRIMUS_LAUNCHER="direct", TURBO_DIR=str(turbo))
    assert result.returncode == 0, result.stderr
    env_args, tuning, log_dir = result.stdout.splitlines()
    assert env_args == (
        "ENV_ARGS --env PRIMUS_GPU_MODEL=MI455X --env NNODES=1 --env GPUS_PER_NODE=1 --env HIP_VISIBLE_DEVICES=0"
        " --env TRITON_HIP_USE_EXPERT_SCHEDULING=0 --env DEMO=1 --env HSA_COREDUMP_PATTERN=/dev/null"
        f" --env PYTHONPATH={turbo}:{turbo}/build/pydeps:{repo}:{repo}/third_party/Megatron-LM"
        " --env PYTHONDONTWRITEBYTECODE=1"
    )
    assert tuning == f"HIPBLASLT {repo}/examples/megatron/models/demo/tuning.txt"
    assert log_dir == "LOG_DIR output/amd/tester/demo_exp"
    assert (repo / "output" / "amd" / "tester" / "demo_exp").is_dir()


@pytest.mark.parametrize("env", [{"HIPBLASLT_TUNING_OVERRIDE_FILE": ""}, {"PRIMUS_HIPBLASLT_TUNING": "1"}])
def test_no_tuning_file_leaves_the_variable_unset(tree, env):
    """hipBLASLt would take a set but empty variable as a file named ""; the tuning stages bring their own."""
    result = launch(tree, PRIMUS_LAUNCHER="direct", **env)
    assert result.returncode == 0, result.stderr
    assert "HIPBLASLT unset" in result.stdout.splitlines()
    assert "PYTHONPATH" not in result.stdout  # no TURBO_DIR: the image's primus_turbo


def test_container_mode_reruns_the_script_in_docker(tree):
    turbo, repo = tree / "turbo", tree / "repo"
    script = repo / "examples" / "megatron" / "models" / "demo" / "run.sh"
    result = launch(tree, "--seq_length", "2048", TURBO_DIR=str(turbo), DOCKER_IMAGE="example/image:tag")
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    assert "ENV_ARGS" not in result.stdout  # exec: the rest runs in the container
    assert argv[:3] == ["run", "--rm", "--name"] and argv[3].startswith("demo-mi455x-")
    assert argv[-5:] == ["example/image:tag", "bash", str(script), "--seq_length", "2048"]
    forwarded = {argv[i + 1] for i, arg in enumerate(argv) if arg == "-e"}
    assert {
        "PRIMUS_LAUNCHER=direct",
        "GPUS_PER_NODE",
        "HIP_VISIBLE_DEVICES",
        "DEMO_SETTING",
        "TURBO_DIR",
    } <= forwarded
    assert {"HIPBLASLT_TUNING_OVERRIDE_FILE", "PRIMUS_EXP_NAME", "PRIMUS_USER"} <= forwarded
    assert not {"UNRELATED", "PRIMUS_LAUNCHER", "PATH", "HOME"} & forwarded
    mounts = {argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"}
    tuning = repo / "examples" / "megatron" / "models" / "demo" / "tuning.txt"
    assert mounts == {f"{repo}:{repo}", f"{turbo}:{turbo}", f"{tuning}:{tuning}:ro"}


def test_an_unknown_launcher_is_refused(tree):
    result = launch(tree, PRIMUS_LAUNCHER="slurm")
    assert result.returncode == 2
    assert result.stderr == "PRIMUS_LAUNCHER must be container or direct, not 'slurm'\n"


@pytest.mark.parametrize(("patch_rc", "expected"), [("0", 0), ("2", 0), ("1", 2)])
def test_the_triton_patch_stops_the_launch_only_when_it_cannot_patch(tree, patch_rc, expected):
    """0 patched and 2 nothing to do go on; 1 (cannot patch) stops the launch script with exit code 2."""
    result = launch(tree, PRIMUS_LAUNCHER="direct", STUB_PATCH_RC=patch_rc)
    assert result.returncode == expected
    assert ("ENV_ARGS" in result.stdout) is (expected == 0)
