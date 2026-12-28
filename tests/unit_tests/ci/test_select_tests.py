###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for tools/ci/select_tests.py, on this repository."""

import importlib.util
import os
import re
import subprocess
import sys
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
        "tools/ci/select_tests.py",
        "tools/hybrid/patch_fla_triton_autotune_hang.sh",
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
        # Only its trainer test runs "primus-cli projection".
        ("primus/core/projection/x.py", "megatron"),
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
        "primus/tools/preflight/x.py",
        "tools/hybrid/x.py",
        "tools/ci/coverage_summary.py",
        "requirements-maxdiffusion.txt",
    ],
)
def test_paths_no_e2e_run_uses_run_none(file):
    assert e2e(file) == set()


def test_selections_add_up():
    assert e2e("docs/x.md", "examples/maxtext/x.yaml", "primus/backends/megatron/x.py") == {
        "maxtext",
        "megatron",
    }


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


def test_e2e_runs_use_nothing_that_is_left_out():
    """What training imports, or a hook runs, must not be in NO_E2E or MEGATRON_E2E."""
    left_out = [_MOD.NO_E2E, _MOD.MEGATRON_E2E]
    users = _MOD.backend_users()
    for path in (p for top in ("primus", "runner", "tests/trainer") for p in (_ROOT / top).rglob("*")):
        file = path.relative_to(_ROOT).as_posix()
        backend = _MOD.BACKEND.match(file)
        # The CLI imports only the subcommand it runs, and some backends have no suite.
        if any(p.fullmatch(file) for p in left_out) or file.startswith("primus/cli/subcommands/"):
            continue
        if backend and not users.get(backend[1] or backend[2], SUITES) & SUITES:
            continue
        used = set()
        if path.suffix == ".py":
            names = _MOD.imports(file, path.read_text(encoding="utf-8"))
            used = {
                name.replace(".", "/") + ".py" for name in names if name.startswith(("primus.", "tools."))
            }
        elif path.suffix == ".sh":
            used = set(re.findall(r"^[^#\n]*?\b(tools/[\w./-]+)", path.read_text(encoding="utf-8"), re.M))
        assert not [name for name in used if any(p.fullmatch(name) for p in left_out)], file


def unit(*files):
    """The selected unit tests without tests/unit_tests/ and .py, None for all of them."""
    selected = _MOD.select_unit(files)
    return selected and {name[len("tests/unit_tests/") : -len(".py")] for name in selected}


@pytest.mark.parametrize(
    "files",
    [
        [],
        ["docs/README.md", ".github/workflows/ci.yaml"],
        ["requirements.txt"],
        # In two pieces, or this file would name them and so count as their test.
        ["a_new_directory/a_file." "py"],
        ["primus/core/utils/an_untested_module." "py"],
    ],
)
def test_changes_that_may_affect_any_unit_test_run_them_all(files):
    assert unit(*files) is None


def test_a_unit_test_runs_itself():
    selected = unit("tests/unit_tests/core/patches/test_patch.py")
    assert "core/patches/test_patch" in selected
    assert "megatron/moe/test_mega_moe" not in selected


def test_a_module_runs_the_tests_that_import_it_through_others():
    selected = unit("primus/backends/transformer_engine/pytorch/permutation.py")
    assert "backends/transformer_engine/test_moe_gather_quantization" in selected
    # Launches training, which applies the Megatron patch that uses it.
    assert "backends/megatron/test_pp_warmup_patches" in selected


def test_a_patch_runs_its_tests_and_those_that_apply_patches():
    selected = unit("primus/backends/megatron/patches/light_log_sync_patches.py")
    assert "backends/megatron/test_light_log_sync_patches" in selected
    assert "core/patches/test_patch_registration" in selected  # looks patches up
    assert "core/runtime/test_train_runtime" in selected  # imports what applies them
    assert "backends/megatron/test_pp_warmup_patches" in selected  # launches training
    # Imports the Megatron backend, which only registers the patch.
    assert "megatron/moe/test_mega_moe" not in selected


def test_a_trainer_runs_its_tests_and_those_that_get_it_from_the_registry():
    selected = unit("primus/backends/megatron/megatron_sft_trainer." "py")
    assert "backends/megatron/test_megatron_registration" in selected
    assert "backends/megatron/test_pp_warmup_patches" in selected  # launches training
    # Imports a module of the Megatron backend, whose package registers the trainer.
    assert "megatron/moe/test_mega_moe" not in selected


def test_a_name_imported_from_a_package_leads_to_its_module():
    adapter, launcher = (
        "primus/backends/megatron/megatron_adapter." "py",
        "primus/core/launcher/initialize." "py",
    )
    assert adapter in _MOD.modules("primus.backends.megatron.MegatronAdapter", "tests")
    assert launcher in _MOD.modules("primus.init", "tests")
    # A module, whose package only happens to import the others.
    assert adapter not in _MOD.modules("primus.backends.megatron.training", "tests")
    assert launcher not in _MOD.modules("primus.core", "tests")
    assert "megatron/moe/test_mega_moe" not in unit("primus/core/config/preset_loader." "py")


def test_what_a_package_registers_is_used_by_what_gets_it_by_name():
    test = "tests/unit_tests/backends/recommendation/test_recommendation_backend." "py"
    assert "primus/backends/recommendation/__init__.py in use" in _MOD.scan()[test][0]
    # Applied with the patches of the backends, by the training runtime.
    assert "core/runtime/test_train_runtime" in unit("primus/core/patches/triton_bufops_war_patches." "py")


def test_the_runner_runs_the_tests_that_name_it_or_launch_training():
    selected = unit("runner/helpers/envs/MI355X.sh")
    assert "backends/megatron/test_pp_warmup_patches" in selected
    assert "megatron/moe/test_mega_moe" not in selected


def test_a_config_runs_only_the_tests_that_may_read_it():
    selected = unit("primus/configs/models/megatron/muse_spark/muse_spark_base." "yaml")
    assert "configs/test_example_configs" in selected
    assert "megatron/moe/test_mega_moe" not in selected


def test_a_backend_leaves_out_the_tests_of_the_others():
    for file in ("automodel_adapter.py", "a_module_without_a_test." "py"):
        selected = unit(f"primus/backends/automodel/{file}")
        assert "backends/automodel/test_attention_overrides" in selected
        assert "megatron/moe/test_mega_moe" not in selected


def test_files_loaded_by_name_run_their_tests():
    kernel = "primus/backends/megatron/patches/te_patches/fused_adam_clip_kernel.cu"
    assert "backends/megatron/test_fused_adam_clip_patches" in unit(kernel)
    assert "tools/test_perf_extract" in unit("tools/perf/extract_results.py")
    # Another test loads its helpers from this one.
    assert "backends/megatron/test_minimax_m3_owner_carry" in unit(
        "tests/unit_tests/backends/megatron/test_minimax_m3_dq_from_ds.py"
    )
    # A hook that the test loads by its path imports it.
    assert "backends/megatron/muse_spark/test_muse_spark_vision" in unit(
        "primus/core/config/primus_config.py"
    )


def test_configs_run_the_tests_that_read_their_directory():
    script = unit("examples/megatron/models/deepseek-v4/run_deepseek_v4.sh")
    assert {"configs/test_example_configs", "examples/test_deepseek_v4_run_script_defaults"} <= script
    assert "backends/megatron/test_minimax_m3_config" in unit(
        "primus/configs/models/megatron/language_model.yaml"
    )


def test_a_recipe_runs_the_tests_that_read_any_recipe_or_name_it():
    warmup = "backends/megatron/test_pp_warmup_patches"  # launches one recipe
    named = unit("examples/megatron/configs/MI355X/deepseek_v2_lite-BF16-pretrain.yaml")
    assert {"configs/test_example_configs", warmup} <= named
    other = unit("examples/megatron/configs/MI355X/llama3_8B-BF16-pretrain.yaml")
    assert "configs/test_example_configs" in other
    assert warmup not in other


def test_a_recipe_uses_the_one_it_extends():
    base, recipe = (f"examples/megatron/configs/MI355X/llama3_8B-BF16-{n}.yaml" for n in ("sft", "lora-sft"))
    assert recipe in _MOD.dependents([base])[1][base]


def test_docs_run_no_unit_test():
    assert unit("docs/02-user-guide/projection." "md") == set()


def test_pytest_collects_only_the_selected_files():
    """Through tests/unit_tests/conftest.py, as CI does it."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests/unit_tests/ci"]

    def collect(selected):
        env = {**os.environ, "PRIMUS_CI_UNIT_TESTS": selected}
        env.pop("PYTEST_XDIST_WORKER", None)
        result = subprocess.run(command, cwd=_ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return set(re.findall(r"^tests/unit_tests/ci/(\w+)\.py::", result.stdout, re.M))

    assert collect("tests/unit_tests/ci/test_coverage_summary.py") == {"test_coverage_summary"}
    assert collect("none") == set()
    assert collect("all") == {"test_coverage_summary", "test_select_tests"}
