###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The generated support-matrix block of the diffusers docs is up to date (CPU).

``gen_support_matrix.py`` builds the table from the model registry and the declared options. A change that adds a
model, a capability or a key must regenerate the block (``python docs/04-technical-guides/diffusion-models/diffusers/
gen_support_matrix.py``); this test fails until it does.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

ROOT = Path(__file__).resolve().parents[5]
SCRIPT = ROOT / "docs" / "04-technical-guides" / "diffusion-models" / "diffusers" / "gen_support_matrix.py"


def test_the_support_matrix_block_is_current():
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])),
    }
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
