###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Tests for the import-free validation-timestep constants.

The generic evaluation guard in ``eval_budget`` reads them, so they must not live
in the diffusion forward step (the Flux model utilities) or in the
Energon task encoder, and the old import locations must keep working.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import primus.backends.megatron.training.eval_timesteps as eval_timesteps

_NAMES = ("NUM_VALIDATION_TIMESTEPS", "DATASET_TIMESTEPS", "EQUIDISTANT_TIMESTEPS", "EVAL_TIMESTEP_SOURCES")


def test_the_values():
    assert eval_timesteps.NUM_VALIDATION_TIMESTEPS == 8
    assert eval_timesteps.DATASET_TIMESTEPS == "dataset"
    assert eval_timesteps.EQUIDISTANT_TIMESTEPS == "equidistant"
    assert eval_timesteps.EVAL_TIMESTEP_SOURCES == ("dataset", "equidistant")


def test_the_module_imports_nothing():
    tree = ast.parse(Path(eval_timesteps.__file__).read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert imports == []


def _assigned_names(module):
    """Names bound by an assignment anywhere in the module's source (not by an import)."""
    names = set()
    for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        for target in targets:
            names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    return names


def test_the_forward_step_still_exports_the_names():
    from primus.backends.megatron.training.diffusion import forward_step

    for name in _NAMES:
        assert getattr(forward_step, name) is getattr(eval_timesteps, name), name


def test_the_task_encoder_still_exports_the_count():
    from primus.backends.megatron.data.diffusion.task_encoders import image

    assert image.NUM_VALIDATION_TIMESTEPS is eval_timesteps.NUM_VALIDATION_TIMESTEPS


def test_the_old_locations_re_export_rather_than_redefine():
    """``is`` cannot tell a copy of 8 or of a string literal from the original (small-int caching,
    interning), so a local redefinition has to be caught in the source."""
    from primus.backends.megatron.data.diffusion.task_encoders import image
    from primus.backends.megatron.training.diffusion import forward_step

    for module in (forward_step, image):
        assert _assigned_names(module) & set(_NAMES) == set(), module.__name__


def test_the_evaluation_guard_does_not_import_the_forward_step_or_energon():
    """In a fresh interpreter: another test importing them first would mask a regression.

    Runs both branches of the guard, the accepting one and the rejecting one, so a heavy import
    that only the rejection branch makes is caught as well.
    """
    code = (
        "import sys\n"
        "from types import SimpleNamespace\n"
        "from primus.backends.megatron.training.eval_budget import (\n"
        "    EvalCoverageError,\n"
        "    assert_mlperf_timestep_source,\n"
        ")\n"
        "assert_mlperf_timestep_source(SimpleNamespace(mlperf_mode=True, eval_timestep_source='dataset'))\n"
        "try:\n"
        "    assert_mlperf_timestep_source(\n"
        "        SimpleNamespace(mlperf_mode=True, eval_timestep_source='equidistant')\n"
        "    )\n"
        "except EvalCoverageError:\n"
        "    pass\n"
        "else:\n"
        "    sys.exit('the guard accepted equidistant timesteps under mlperf_mode')\n"
        "heavy = [m for m in sys.modules if m == 'megatron.energon'"
        " or m.endswith('training.diffusion.forward_step')"
        " or m.endswith('task_encoders.image')]\n"
        "print(heavy)\n"
        "sys.exit(1 if heavy else 0)\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr
