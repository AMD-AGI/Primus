###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for tools/ci/select_tests.py, on this repository."""

import importlib.util
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("select_tests", _ROOT / "tools/ci/select_tests.py")
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

SUITES = {"megatron", "torchtitan", "maxtext"}


def e2e(*files):
    return _MOD.select_e2e(files, SUITES)


@pytest.mark.parametrize(
    "file",
    [
        ".github/workflows/ci.yaml",
        ".github/workflows/docker/Dockerfile",
        "requirements.txt",
        "runner/primus-cli-direct.sh",
        "runner/helpers/hooks/train/pretrain/prepare_experiment.sh",
        "primus/core/launcher/parser.py",
        "primus/backends/backend_aliases.py",
        "primus/configs/modules/module_base.yaml",
        "examples/__init__.py",
        "tests/trainer/conftest.py",
        "third_party/Megatron-LM",
        "a_new_directory/file.py",
        "examples/a_new_backend/configs/x.yaml",
    ],
)
def test_shared_and_unknown_paths_run_every_suite(file):
    assert e2e(file) == SUITES


def test_no_changed_files_run_every_suite():
    assert e2e() == SUITES


@pytest.mark.parametrize(
    "file, suite",
    [
        ("primus/backends/megatron/patches/x_patches.py", "megatron"),
        ("primus/configs/models/megatron/x.yaml", "megatron"),
        ("examples/maxtext/configs/x.yaml", "maxtext"),
        ("runner/helpers/hooks/train/pretrain/torchtitan/prepare.py", "torchtitan"),
        ("tests/trainer/test_megatron_trainer_sft_lora.yaml", "megatron"),
        # No suite of their own, but the Megatron backend imports them.
        ("primus/backends/transformer_engine/x.py", "megatron"),
        ("primus/backends/megatron_bridge/patches/x.py", "megatron"),
    ],
)
def test_backend_paths_run_the_suites_that_use_the_backend(file, suite):
    assert e2e(file) == {suite}


@pytest.mark.parametrize(
    "file",
    [
        "docs/README.md",
        "primus/core/README.md",
        "tests/unit_tests/core/patches/test_patch.py",
        ".github/workflows/benchmark.yaml",
        "primus/backends/automodel/x.py",
        "primus/configs/models/diffusion/x.yaml",
    ],
)
def test_paths_no_e2e_run_uses_run_none(file):
    assert e2e(file) == set()


def test_selections_add_up():
    assert e2e("docs/x.md", "examples/maxtext/x.yaml", "primus/backends/megatron/x.py") == {
        "maxtext",
        "megatron",
    }


def test_a_new_trainer_is_picked_up():
    assert _MOD.select_e2e(["primus/backends/vision/x.py"], SUITES | {"vision"}) == {"vision"}


def test_imports():
    code = """
from primus.a import (  # why (not)
    b as c,
    d,
)
from . import e
from ..f import g
import primus.h, primus.i as i
run("import primus.j; from primus.l import m")
importlib.import_module("primus.k")  # from primus.not_this import x
"""
    found = set(_MOD.imports("primus/p/q/r.py", code))
    assert {"primus.a.b", "primus.a.d", "primus.p.q.e", "primus.p.f.g"} <= found
    assert {"primus.h", "primus.i", "primus.j", "primus.k", "primus.l.m"} <= found
    assert not any("not_this" in name for name in found)


def test_shared_code_imports_no_backend_that_runs_no_suite():
    """select_e2e() does not look for this: such a backend would have to run every suite."""
    users = _MOD.backend_users()
    for path in (_ROOT / "primus").rglob("*.py"):
        file = path.relative_to(_ROOT).as_posix()
        # The CLI imports only the subcommand it runs, and no E2E run uses "primus data".
        if file.startswith("primus/backends/") or file == "primus/cli/subcommands/data.py":
            continue
        for name in _MOD.imports(file, path.read_text(encoding="utf-8")):
            backend = re.match(r"primus\.backends\.(\w+)", name)
            if backend and backend[1] in users:
                assert users[backend[1]] & SUITES, f"{file} imports {name}"
