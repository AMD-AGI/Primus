###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Fixtures of the parity tools tests: the diffusers-path unit-test fixtures, with the repository root importable.

Run from the repository root: ``pytest tools/diffusion_parity/tests`` (``tools/`` goes on ``sys.path`` through the
package ``__init__`` files, so ``import diffusion_parity`` works).

``gpu`` and ``weekly`` are registered here (the tools session does not load ``tests/conftest.py``). ``--require-gpu``
turns the skip of a ``gpu``-marked test into a failure; the CI GPU step passes it, so a runner without a GPU cannot go
green by skipping."""

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests.unit_tests.backends.diffusion.diffusers.conftest import (  # noqa: E402,F401
    _no_parallel_mesh_leaks,
    clean_options,
    fresh_options,
    isolated_registry,
    pytest_ignore_collect,
    registered_tiny_models,
)


def pytest_addoption(parser):
    parser.addoption(
        "--require-gpu",
        action="store_true",
        default=False,
        help="fail, instead of skip, a gpu-marked parity tool test",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires a GPU")
    config.addinivalue_line("markers", "weekly: runs only in the full / weekly tier")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if (
        item.config.getoption("--require-gpu")
        and report.skipped
        and not hasattr(report, "wasxfail")
        and item.get_closest_marker("gpu") is not None
    ):
        report.outcome = "failed"
        report.longrepr = f"--require-gpu: {item.nodeid} was skipped (no GPU or a missing dependency)"
