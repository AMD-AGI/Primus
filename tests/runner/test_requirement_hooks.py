###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEGATRON_REQUIREMENTS_HOOK = (
    ROOT / "runner" / "helpers" / "hooks" / "train" / "pretrain" / "megatron" / "00_install_requirements.sh"
)
BRIDGE_POSTTRAIN_REQUIREMENTS_HOOK = (
    ROOT / "runner/helpers/hooks/train/posttrain/megatron_bridge/00_install_requirements.sh"
)
MAXDIFFUSION_REQUIREMENTS_HOOK = (
    ROOT / "runner/helpers/hooks/train/pretrain/maxdiffusion/00_install_requirements.sh"
)


def test_primus_skip_pip_makes_megatron_hook_clean_noop(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pip_marker = tmp_path / "pip-was-called"
    fake_pip = fake_bin / "pip"
    fake_pip.write_text(
        f"#!/bin/bash\ntouch '{pip_marker}'\nexit 99\n",
        encoding="utf-8",
    )
    fake_pip.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "PRIMUS_SKIP_PIP": "1",
        }
    )
    result = subprocess.run(
        ["/bin/bash", str(MEGATRON_REQUIREMENTS_HOOK), "--data_path", str(tmp_path / "data")],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "PRIMUS_SKIP_PIP=1" in result.stdout
    assert not pip_marker.exists()
    assert not (tmp_path / "data").exists()


def test_primus_skip_pip_makes_megatron_bridge_posttrain_hook_clean_noop(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pip_marker = tmp_path / "pip-was-called"
    fake_pip = fake_bin / "pip"
    fake_pip.write_text(
        f"#!/bin/bash\ntouch '{pip_marker}'\nexit 99\n",
        encoding="utf-8",
    )
    fake_pip.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "PRIMUS_SKIP_PIP": "1",
        }
    )
    result = subprocess.run(
        ["/bin/bash", str(BRIDGE_POSTTRAIN_REQUIREMENTS_HOOK)],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "PRIMUS_SKIP_PIP=1" in result.stdout
    assert not pip_marker.exists()


def test_maxdiffusion_hook_completes_without_flax_in_transformers(tmp_path):
    """transformers 5 ships no modeling_flax_t5.py; the hook must not require it."""
    site = tmp_path / "site"
    sharding = site / "transformer_engine" / "jax" / "sharding.py"
    sharding.parent.mkdir(parents=True)
    sharding.write_text(
        "def get_mesh_axis_size(axis, mesh=None):\n    if axis is None:\n        return 1\n    return 2\n"
    )

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pip_log = tmp_path / "pip.log"
    redirect = f"import sys, sysconfig; sysconfig.get_paths = lambda: dict(purelib={str(site)!r}); exec(sys.stdin.read())"
    fakes = {
        "pip": f"#!/bin/bash\necho \"$@\" >> '{pip_log}'\n",
        # `-` is the site-packages patch step; every other call is a torch probe.
        "python3": f'#!/bin/bash\n[[ "$1" == - ]] && exec \'{sys.executable}\' -c "$REDIRECT"\nexit 0\n',
    }
    for name, text in fakes.items():
        (fake_bin / name).write_text(text, encoding="utf-8")
        (fake_bin / name).chmod(0o755)

    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "REDIRECT": redirect}
    env.pop("PRIMUS_SKIP_PIP", None)
    result = subprocess.run(
        ["/bin/bash", str(MAXDIFFUSION_REQUIREMENTS_HOOK), "--data_path", str(tmp_path / "data")],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "requirements-maxdiffusion.txt" in pip_log.read_text()
    assert "if not axis:" in sharding.read_text()
