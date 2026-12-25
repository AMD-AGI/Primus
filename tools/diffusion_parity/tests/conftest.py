###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Fixtures of the parity tools tests: the diffusers-path unit-test fixtures, with the repository root importable.

Run from the repository root: ``pytest tools/diffusion_parity/tests`` (``tools/`` goes on ``sys.path`` through the
package ``__init__`` files, so ``import diffusion_parity`` works).

``gpu`` and ``weekly`` are registered here (the tools session does not load ``tests/conftest.py``). ``--require-gpu``
works as in ``tests/integration_tests/backends/diffusion/diffusers/``: a ``gpu`` test that is skipped because the
machine has no GPU (a ``HardwareSkip``, or the collection-time skip below) fails. Any other skip stays a skip: the
tests that need the real Wan weights skip when the weights are not on the machine. No CI step runs the ``gpu`` tests
of this directory; they are run by hand (see ``README.md``)."""

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests.integration_tests.backends.diffusion.diffusers.conftest import (  # noqa: E402
    _HW_SKIP,
    apply_require_gpu,
)
from tests.integration_tests.backends.diffusion.diffusers.hardware import (  # noqa: E402
    gpu_count,
)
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


def pytest_collection_modifyitems(config, items):
    """On a machine without a GPU, skip every ``gpu`` test at collection and tag the skip as hardware, so that a
    ``skipif(not torch.cuda.is_available())`` mark counts like ``require_gpus``."""
    if gpu_count() >= 1:
        return
    for item in items:
        if item.get_closest_marker("gpu") is not None and str(item.path).startswith(str(_HERE)):
            item.add_marker(pytest.mark.skip(reason="no GPU"))
            item.stash.setdefault(_HW_SKIP, "no GPU")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    apply_require_gpu(outcome.get_result(), item, call, item.config.getoption("--require-gpu"))
