###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""tools/perf/lib/hf_cache_prune.py, and the runner's bookkeeping of the automodel
runs' Hugging Face downloads (lib/control.sh)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PERF_DIR = REPO_ROOT / "tools" / "perf"


def _load_prune():
    spec = importlib.util.spec_from_file_location(
        "perf_hf_cache_prune", PERF_DIR / "lib" / "hf_cache_prune.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prune = _load_prune()


def shared_repo(hub: Path, repo: str, files: dict[str, tuple[str, int]]) -> None:
    """A repository in the shared-blob layout: <repo>/blobs/<etag> links to
    blobs/<xx>/<sha>, whose .refs lists the repository files using it."""
    (hub / "blobs").mkdir(parents=True, exist_ok=True)
    (hub / "blobs" / ".huggingface-shared-blobs").write_text("1")
    snapshot = hub / repo / "snapshots" / "rev1"
    (hub / repo / "blobs").mkdir(parents=True, exist_ok=True)
    (hub / repo / "refs").mkdir(exist_ok=True)
    (hub / repo / "refs" / "main").write_text("rev1")
    (hub / ".locks" / repo).mkdir(parents=True, exist_ok=True)
    for name, (sha, size) in files.items():
        etag = f"etag-{sha}"
        shared = hub / "blobs" / sha[:2] / sha
        shared.parent.mkdir(exist_ok=True)
        if not shared.exists():
            shared.write_bytes(b"x" * size)
            (shared.parent / f"{sha}.lock").write_text("")
        with open(f"{shared}.refs", "a") as f:
            f.write(f"{repo}/blobs/{etag}\n")
        os.symlink(f"../../blobs/{sha[:2]}/{sha}", hub / repo / "blobs" / etag)
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(hub / repo / "blobs" / etag, (snapshot / name).parent), snapshot / name)


def test_prune_removes_a_shared_layout_repository_and_its_files(tmp_path):
    hub = tmp_path / "hub"
    shared_repo(
        hub,
        "models--org--a",
        {"transformer/config.json": ("aa01", 10), "weights.safetensors": ("bb02", 1000)},
    )
    freed, errors = prune.prune(str(hub), ["models--org--a"])
    assert errors == []
    assert freed >= 1010
    assert not (hub / "models--org--a").exists() and not (hub / ".locks" / "models--org--a").exists()
    assert sorted(p.name for p in (hub / "blobs").iterdir()) == [".huggingface-shared-blobs"]


def test_prune_keeps_files_another_repository_uses(tmp_path):
    hub = tmp_path / "hub"
    shared_repo(hub, "models--org--a", {"config.json": ("aa01", 10), "common.bin": ("cc03", 500)})
    shared_repo(hub, "models--org--b", {"common.bin": ("cc03", 500), "own.bin": ("dd04", 70)})
    freed, errors = prune.prune(str(hub), ["models--org--a"])
    assert errors == []
    common = hub / "blobs" / "cc" / "cc03"
    assert common.is_file()
    assert Path(f"{common}.refs").read_text() == "models--org--b/blobs/etag-cc03\n"
    assert not (hub / "blobs" / "aa" / "aa01").exists()
    # b still resolves every one of its files.
    assert (hub / "models--org--b" / "snapshots" / "rev1" / "common.bin").read_bytes() == b"x" * 500
    assert (hub / "models--org--b" / "snapshots" / "rev1" / "own.bin").is_file()


def test_prune_finishes_a_removal_that_was_cut_short(tmp_path):
    """The repository folder is gone, its shared files are not: found from .refs."""
    hub = tmp_path / "hub"
    shared_repo(hub, "models--org--a", {"weights.bin": ("bb02", 1000)})
    shared_repo(hub, "models--org--b", {"other.bin": ("cc03", 20)})
    shutil.rmtree(hub / "models--org--a")
    freed, errors = prune.prune(str(hub), ["models--org--a"])
    assert errors == [] and freed >= 1000
    assert not (hub / "blobs" / "bb").exists()
    assert (hub / "blobs" / "cc" / "cc03").is_file()


def test_prune_removes_a_classic_layout_repository(tmp_path):
    hub = tmp_path / "hub"
    blobs = hub / "models--org--a" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"y" * 300)
    snapshot = hub / "models--org--a" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    os.symlink("../../blobs/abc", snapshot / "model.bin")
    (hub / "models--org--keep" / "blobs").mkdir(parents=True)
    freed, errors = prune.prune(str(hub), ["models--org--a", "models--org--missing"])
    assert errors == [] and freed >= 300
    assert not (hub / "models--org--a").exists()
    assert (hub / "models--org--keep").is_dir()


@pytest.mark.parametrize("name", ["..", "blobs", "models--a/../../x", ".locks"])
def test_prune_refuses_what_is_not_a_repository_folder(tmp_path, name):
    hub = tmp_path / "hub"
    (hub / "blobs").mkdir(parents=True)
    freed, errors = prune.prune(str(hub), [name])
    assert freed == 0 and len(errors) == 1
    assert (hub / "blobs").is_dir()


def _mikefarah_yq() -> bool:
    yq = shutil.which("yq")
    if not yq:
        return False
    out = subprocess.run([yq, "--version"], capture_output=True, text=True, check=False)
    return "mikefarah" in out.stdout


AUTOMODEL_CONFIG = """\
modules:
  pre_trainer:
    framework: automodel
    config: wan_synthetic_pre_trainer.yaml
    model: %s
    overrides:
%s      step_scheduler:
        max_steps: 40
"""


def _bash(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)


def _prelude(primus: Path, configs: list[Path], extra_env: str = "", data_path: str = "") -> str:
    listed = " ".join(f"'{c}'" for c in configs)
    return (
        f"PRIMUS_PATH={primus}\nPRIMUS_MODE=container\nNNODES=1\nCONFIG_FILES=({listed})\n"
        f"DATA_PATH='{data_path}'\nEXTRA_ENV='{extra_env}'\n"
        f"source {PERF_DIR}/lib/common.sh\nsource {PERF_DIR}/lib/run.sh\nsource {PERF_DIR}/lib/control.sh\n"
        f"source {PERF_DIR}/lib/mlperf.sh\nperf_parse_extra_env || exit 9\n"
    )


@pytest.mark.skipif(not _mikefarah_yq(), reason="needs mikefarah yq v4")
def test_the_batch_prunes_only_the_repositories_it_downloads(tmp_path):
    """The model ids come from the configs (override, else the preset); the
    folders the cache already holds before the first run are kept."""
    primus = tmp_path / "primus"
    presets = primus / "primus" / "configs" / "models" / "automodel"
    presets.mkdir(parents=True)
    (presets / "wan.yaml").write_text(
        "model:\n  pretrained_model_name_or_path: Wan-AI/Wan2.1-T2V-14B-Diffusers\n"
    )
    (presets / "flux.yaml").write_text("model:\n  pretrained_model_name_or_path: /models/FLUX.1-schnell\n")
    configs = []
    for name, model, overrides in (
        ("wan.yaml", "wan.yaml", ""),
        ("wan-fp8.yaml", "wan.yaml", ""),
        (
            "flux.yaml",
            "flux.yaml",
            "      model:\n        pretrained_model_name_or_path: black-forest-labs/FLUX.1-schnell\n",
        ),
        ("flux-local.yaml", "flux.yaml", ""),
    ):
        configs.append(tmp_path / name)
        configs[-1].write_text(AUTOMODEL_CONFIG % (model, overrides))
    data = tmp_path / "data"
    hub = data / "huggingface" / "hub"
    (hub / "models--black-forest-labs--FLUX.1-schnell").mkdir(parents=True)  # cached before the batch
    script = _prelude(primus, configs, data_path=str(data)) + (
        "perf_prepare_data_path || exit 8\nperf_automodel_hf_prepare\n"
        'echo "hub=$PERF_AUTOMODEL_HF_HUB"\necho "repos=${PERF_AUTOMODEL_HF_REPOS[*]}"\n'
        'perf_automodel_hf_record\necho "prune=${PERF_AUTOMODEL_HF_PRUNE[*]}"\necho "text=$PERF_AUTOMODEL_HF_TEXT"\n'
    )
    out = _bash(script)
    assert out.returncode == 0, out.stderr
    lines = dict(line.split("=", 1) for line in out.stdout.strip().splitlines())
    assert lines["hub"] == str(hub)
    assert (
        lines["repos"] == "models--Wan-AI--Wan2.1-T2V-14B-Diffusers models--black-forest-labs--FLUX.1-schnell"
    )
    assert lines["prune"] == "models--Wan-AI--Wan2.1-T2V-14B-Diffusers"
    assert "removed at its end" in lines["text"]


@pytest.mark.skipif(not _mikefarah_yq(), reason="needs mikefarah yq v4")
@pytest.mark.parametrize(
    "keep,extra_env,text",
    [
        pytest.param("1", "", "kept (AUTOMODEL_KEEP_HF_CACHE=1)", id="keep"),
        pytest.param(
            "0", "HF_HOME=/elsewhere", "kept (the run's environment sets HF_HOME)", id="moved-cache"
        ),
    ],
)
def test_the_batch_keeps_the_downloads_when_asked(tmp_path, keep, extra_env, text):
    primus = tmp_path / "primus"
    primus.mkdir()
    config = tmp_path / "wan.yaml"
    config.write_text(
        AUTOMODEL_CONFIG % ("wan.yaml", "      model:\n        pretrained_model_name_or_path: Wan-AI/Wan\n")
    )
    script = (
        f"AUTOMODEL_KEEP_HF_CACHE={keep}\n"
        + _prelude(primus, [config], extra_env=extra_env)
        + (
            'perf_automodel_hf_prepare\nperf_automodel_hf_record\necho "prune=${PERF_AUTOMODEL_HF_PRUNE[*]}"\n'
            'echo "text=$PERF_AUTOMODEL_HF_TEXT"\nperf_automodel_hf_cleanup; echo "rc=$?"\n'
        )
    )
    out = _bash(script)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines() == ["prune=", f"text={text}", "rc=0"]


def test_cleanup_in_direct_mode_runs_the_prune_script(tmp_path):
    """Direct mode has no container: the script runs with the host's python3."""
    hub = tmp_path / "hub"
    shared_repo(hub, "models--org--a", {"config.json": ("aa01", 10)})
    (hub / "models--org--kept").mkdir()
    script = (
        f"PRIMUS_PATH={REPO_ROOT}\nPRIMUS_MODE=direct\nSUMMARY_FILE=''\n"
        f"source {PERF_DIR}/lib/common.sh\nsource {PERF_DIR}/lib/run.sh\nsource {PERF_DIR}/lib/control.sh\n"
        f"PERF_AUTOMODEL_HF_HUB='{hub}'\nPERF_AUTOMODEL_HF_PRUNE=(models--org--a models--org--gone)\n"
        'perf_automodel_hf_cleanup; echo "rc=$?"\nperf_automodel_hf_cleanup; echo "again=$?"\n'
    )
    out = _bash(script)
    assert out.returncode == 0, out.stderr
    assert "removed models--org--a" in out.stdout and "rc=0" in out.stdout and "again=0" in out.stdout
    assert not (hub / "models--org--a").exists() and (hub / "models--org--kept").is_dir()
    assert out.stdout.count("removing the Hugging Face downloads") == 1


@pytest.mark.skipif(not _mikefarah_yq(), reason="needs mikefarah yq v4")
def test_direct_mode_keeps_a_cache_the_shell_moves(tmp_path):
    """In direct mode the run inherits this shell's HF_HOME, so the cache is elsewhere."""
    primus = tmp_path / "primus"
    primus.mkdir()
    config = tmp_path / "wan.yaml"
    config.write_text(
        AUTOMODEL_CONFIG % ("wan.yaml", "      model:\n        pretrained_model_name_or_path: Wan-AI/Wan\n")
    )
    script = "export HF_HOME=/elsewhere\n" + _prelude(primus, [config]).replace(
        "PRIMUS_MODE=container", "PRIMUS_MODE=direct"
    )
    script += 'perf_automodel_hf_prepare\necho "text=$PERF_AUTOMODEL_HF_TEXT"\n'
    out = _bash(script)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "text=kept (the run's environment sets HF_HOME)"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove from a read-only directory")
def test_a_cleanup_that_fails_is_retried_by_the_next_call(tmp_path):
    hub = tmp_path / "hub"
    shared_repo(hub, "models--org--a", {"config.json": ("aa01", 10)})
    (hub / "models--org--a" / "snapshots").chmod(0o500)
    script = (
        f"PRIMUS_PATH={REPO_ROOT}\nPRIMUS_MODE=direct\nSUMMARY_FILE=''\n"
        f"source {PERF_DIR}/lib/common.sh\nsource {PERF_DIR}/lib/run.sh\nsource {PERF_DIR}/lib/control.sh\n"
        f"PERF_AUTOMODEL_HF_HUB='{hub}'\nPERF_AUTOMODEL_HF_PRUNE=(models--org--a)\n"
        'perf_automodel_hf_cleanup; echo "left=${PERF_AUTOMODEL_HF_PRUNE[*]}"\n'
        f"chmod 700 '{hub}/models--org--a/snapshots'\n"
        'perf_automodel_hf_cleanup; echo "left=${PERF_AUTOMODEL_HF_PRUNE[*]}"\n'
    )
    try:
        out = _bash(script)
    finally:
        if (hub / "models--org--a" / "snapshots").exists():
            (hub / "models--org--a" / "snapshots").chmod(0o700)
    assert out.returncode == 0, out.stderr
    assert "[WARN] automodel: the Hugging Face downloads were not all removed" in out.stdout
    assert "left=models--org--a" in out.stdout and out.stdout.rstrip().endswith("left=")
    assert not (hub / "models--org--a").exists()
