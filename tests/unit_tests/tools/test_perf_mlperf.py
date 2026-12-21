###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the recipe and data helpers of tools/perf/lib/mlperf.sh.

They decide which recipe, system config and experiment YAML an mlperf catalog
entry runs, and whether a benchmark's data is complete or has to be filled
(flux1). The library is sourced under the runners' shell options
(set -uo pipefail, nullglob).

Pure CPU; needs bash and python3, no GPU and no root.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
LIB = REPO_ROOT / "tools" / "perf" / "lib"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def bash(script: str, **env: str) -> str:
    """Run ``script`` after sourcing lib/mlperf.sh for one MI355X node."""
    out = subprocess.run(
        [
            "bash",
            "-c",
            "set -uo pipefail\nshopt -s nullglob\nGPU=MI355X NNODES=1 GPUS_PER_NODE=8\n"
            f"source {LIB}/mlperf.sh\n{script}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PRIMUS_PATH": str(REPO_ROOT), **env},
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "unbound variable" not in out.stderr, out.stderr
    return out.stdout


def _catalog_mlperf_entries():
    with (REPO_ROOT / "tools" / "perf" / "configs.yaml").open() as fh:
        catalog = yaml.safe_load(fh)
    return [entry for gpu in catalog.values() for entry in (gpu or {}).get("mlperf") or []]


@pytest.mark.parametrize("entry", _catalog_mlperf_entries())
def test_catalog_entry_is_the_yaml_its_recipe_runs(entry):
    """The benchmark, its system config and the EXP it runs resolve to the catalog entry."""
    benchmark, dgxsystem, exp = bash(
        f'b=$(perf_mlperf_benchmark "$PRIMUS_PATH/{entry}")\n'
        'echo "$b"; perf_mlperf_dgxsystem "$b"; perf_mlperf_exp "$b"'
    ).splitlines()
    assert entry.startswith(f"examples/mlperf/{benchmark}/")
    assert (REPO_ROOT / "examples" / "mlperf" / benchmark / f"config_{dgxsystem}.sh").is_file()
    assert exp == entry


def _locale_available(name: str) -> bool:
    """Whether ``locale -a`` lists ``name`` (it prints ``en_US.utf8`` for ``en_US.UTF-8``)."""
    if shutil.which("locale") is None:
        return False
    listed = subprocess.run(["locale", "-a"], capture_output=True, text=True, check=False).stdout.split()

    def norm(s: str) -> str:
        return s.lower().replace("-", "")

    return norm(name) in {norm(x) for x in listed}


@pytest.mark.parametrize("locale", ["C.UTF-8", "en_US.UTF-8"])
def test_flux1_system_config_and_batch(locale):
    """flux1 runs config_MI355X_1x8x32.sh; its YAML takes the batch from the
    environment, so MBS/GBS come from that config, not the YAML's fallback.

    The glob that finds the config sorts by the locale's collation: under en_US
    config_MI355X_1x8x32_diffusers_a6w6.sh (another recipe of the same node
    count) sorts before config_MI355X_1x8x32.sh, so the answer must not depend on it.
    """
    if not _locale_available(locale):
        pytest.skip(f"locale {locale} is not installed")
    out = bash(
        "MBS=1 GBS=8 FRAMEWORK=diffusion\n"
        'perf_mlperf_fields "$PRIMUS_PATH/examples/mlperf/flux1/flux.1_schnell_t2i-pretrain.yaml"\n'
        'echo "$(perf_mlperf_dgxsystem flux1) $MODEL $MBS $GBS"',
        LC_ALL=locale,
    )
    assert out.split() == ["MI355X_1x8x32", "flux1", "32", "512"]


@pytest.mark.parametrize(
    "path",
    [
        "examples/mlperf/flux1/scripts/x.yaml",
        "examples/mlperf/flux1/configs",
        "examples/megatron/configs/MI355X/llama3.1_8B-BF16-pretrain.yaml",
    ],
)
def test_not_an_mlperf_config(path):
    assert bash(f'perf_mlperf_benchmark "$PRIMUS_PATH/{path}" || true') == ""


def _arrow_dir(root: Path, shards: dict[str, int], state: bool = True) -> Path:
    root.mkdir(parents=True)
    if state:
        (root / "state.json").write_text("{}")
    for name, size in shards.items():
        (root / name).write_bytes(b"x" * size)
    return root


@pytest.mark.parametrize(
    "shards,state,complete",
    [
        pytest.param({f"data-0000{i}-of-00003.arrow": 8 for i in range(3)}, True, True, id="complete"),
        pytest.param({f"data-0000{i}-of-00003.arrow": 8 for i in (0, 2)}, True, False, id="shard-missing"),
        pytest.param({f"data-0000{i}-of-00003.arrow": 8 for i in range(3)}, False, False, id="no-state-json"),
        pytest.param(
            {"data-00000-of-00002.arrow": 8, "data-00001-of-00002.arrow": 0}, True, False, id="empty-shard"
        ),
        pytest.param(
            {"data-00000-of-00002.arrow": 8, "data-00001-of-00002.arrow": 8, "data-00002-of-00003.arrow": 8},
            True,
            False,
            id="mixed-sets",
        ),
        pytest.param({}, True, False, id="no-shards"),
    ],
)
def test_arrow_complete(tmp_path, shards, state, complete):
    d = _arrow_dir(tmp_path / "ds", shards, state)
    assert bash(f'perf_mlperf_arrow_complete "{d}" && echo yes || echo no').strip() == (
        "yes" if complete else "no"
    )


def _flux1_data(root: Path) -> None:
    _arrow_dir(root / "cc12m_preprocessed", {f"data-0000{i}-of-00002.arrow": 16 for i in range(2)})
    _arrow_dir(root / "coco_preprocessed", {"data-00000-of-00001.arrow": 16})
    (root / "empty_encodings").mkdir()
    for name in ("t5_empty.npy", "clip_empty.npy"):
        (root / "empty_encodings" / name).write_bytes(b"x")


def test_flux1_missing_data_names_the_first_gap(tmp_path):
    data_root = tmp_path / "mlperf"
    assert "flux1/cc12m_preprocessed" in bash(
        "perf_mlperf_missing_data flux1", MLPERF_DATA_ROOT=str(data_root)
    )
    _flux1_data(data_root / "flux1")
    assert bash("perf_mlperf_missing_data flux1", MLPERF_DATA_ROOT=str(data_root)) == ""
    (data_root / "flux1" / "empty_encodings" / "clip_empty.npy").unlink()
    assert "clip_empty.npy" in bash("perf_mlperf_missing_data flux1", MLPERF_DATA_ROOT=str(data_root))


@pytest.mark.parametrize(
    "benchmark,env,can",
    [
        pytest.param("flux1", {}, False, id="flux1-nothing-set"),
        pytest.param("flux1", {"MLPERF_FLUX1_SOURCE": "/src"}, True, id="flux1-source"),
        pytest.param("flux1", {"MLPERF_FLUX1_DOWNLOAD": "1"}, True, id="flux1-download"),
        pytest.param("dlrm_v4", {"MLPERF_FLUX1_SOURCE": "/src"}, False, id="other-benchmark"),
    ],
)
def test_can_fill(benchmark, env, can):
    out = bash(f"perf_mlperf_can_fill {benchmark} && echo yes || echo no", **env)
    assert out.strip() == ("yes" if can else "no")


@pytest.mark.skipif(shutil.which("python3") is None, reason="the stage script needs python3")
def test_flux1_fill_copies_once_from_the_source(tmp_path):
    """The fill copies a complete source into MLPERF_DATA_ROOT/flux1; a second
    fill finds nothing left to copy."""
    source, data_root = tmp_path / "source", tmp_path / "mlperf"
    _flux1_data(source)
    env = {"MLPERF_DATA_ROOT": str(data_root), "MLPERF_FLUX1_SOURCE": str(source)}
    out = bash("perf_mlperf_fill_data flux1 && perf_mlperf_missing_data flux1 && echo filled", **env)
    assert out.rstrip().endswith("filled")
    copied = data_root / "flux1" / "cc12m_preprocessed" / "data-00001-of-00002.arrow"
    assert copied.read_bytes() == (source / "cc12m_preprocessed" / "data-00001-of-00002.arrow").read_bytes()
    assert "0 files to copy" in bash("perf_mlperf_fill_data flux1", **env)


def test_flux1_fill_failure_is_reported(tmp_path):
    """A fill that fails returns non-zero, and the data stays missing."""
    env = {"MLPERF_DATA_ROOT": str(tmp_path / "mlperf"), "MLPERF_FLUX1_SOURCE": str(tmp_path / "nowhere")}
    out = bash(
        "perf_mlperf_fill_data flux1 >/dev/null 2>&1; echo rc=$?; perf_mlperf_missing_data flux1", **env
    )
    assert "rc=0" not in out and "flux1/cc12m_preprocessed" in out
