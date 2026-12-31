###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Markers and guards for the diffusers-path integration tests.

* ``gpu``: needs at least one GPU.
* ``gfx950``: needs an MI355X (gfx950) device.
* ``multi_gpu``: needs 2 or more GPUs (``@pytest.mark.multi_gpu(4)`` asks for 4).

Tests are skipped, not failed, when the hardware is missing or diffusers is not installed, unless
``--require-gpu`` is given (a CI GPU step would pass it): then a ``gpu``-marked test that is skipped
because of missing GPUs, a missing gfx950 device, missing Primus-Turbo or missing diffusers FAILS, so a CI job
without GPUs or Turbo cannot go green by skipping everything. Only skips tagged structurally count (see
``hardware.py``: ``HardwareSkip``, ``require_gpus``, ``require_turbo`` and the collection-time skips below);
reasons are never matched. Other skips (an unmounted dataset, ``TURBO_FAULTS`` known faults) stay skips, and an
xfail is never converted. The precision gate's ``GATE_SKIP`` ("this Turbo / GPU cannot run the mode") is a
``HardwareSkip``: the CI image's Turbo is expected to run every gated mode, so a probe failure must be visible.
``--update-golden`` makes the golden files of ``e2e/test_golden_gpu.py`` (see ``e2e/golden.py``) instead of comparing with
them. Both options are registered here, so pass this directory (or a path below it) on the pytest command line.
An installed diffusers that fails to import is not skipped: modules marked ``# requires-diffusers``
are collected and error. A module that vanishes at collection (a module-level skip, or no diffusers) has no item
to convert, so under ``--require-gpu`` the modules in ``_MUST_COLLECT`` that the command line covers must collect
at least one test, or the session stops. The diffusers/requirements.txt pins must be installed (see docs/04-technical-guides/diffusion-models/diffusers/dependencies.md).
"""

import importlib.util
import re
from pathlib import Path

import pytest

try:
    from .hardware import HardwareSkip, gpu_count
except ImportError:  # collected as a top-level conftest (the subprocess tests copy it next to hardware.py)
    from hardware import HardwareSkip, gpu_count  # noqa: F401

_HERE = Path(__file__).resolve().parent
_HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None
# The install the messages name: the three pinned packages as constraints and without their dependencies, so torch and
# torchao stay as the image has them (``-r requirements.txt`` would replace torchao).
_INSTALL = "pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft"
_REQUIRES_DIFFUSERS = re.compile(r"^# requires-diffusers", re.MULTILINE)


_HW_SKIP = pytest.StashKey[str]()  # item.stash: the reason of a collection-time hardware skip
_COLLECTED = pytest.StashKey[set]()  # config.stash: the modules that collected at least one test

#: Modules (relative to this directory) that must collect a test under ``--require-gpu``: in the CI image nothing
#: they import is missing, so an empty module means a broken environment, not a machine without hardware.
_MUST_COLLECT = (
    "e2e/test_smoke_gpu.py",
    "e2e/test_golden_gpu.py",
    "quantization/test_quantized_linear_vs_bf16.py",
)


def pytest_addoption(parser):
    parser.addoption(
        "--require-gpu",
        action="store_true",
        default=False,
        help="fail, instead of skip, gpu-marked diffusers-path tests that lack GPUs, gfx950, Primus-Turbo or diffusers",
    )
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="make the golden-value files of e2e/test_golden_gpu.py instead of comparing with them "
        "(each selected case runs in fresh processes, the tolerance is decided from the repeats; commit the JSON)",
    )


def _is_hardware_skip(report, item, call) -> bool:
    """A structural check, never the reason text: a ``HardwareSkip`` raised in the phase, or a collection-time
    hardware skip (stashed on the item) reported at setup."""
    if call is not None and call.excinfo is not None and call.excinfo.errisinstance(HardwareSkip):
        return True
    return report.when == "setup" and _HW_SKIP in item.stash


def apply_require_gpu(report, item, call, require_gpu: bool) -> None:
    """Turn a hardware skip of a gpu-marked test into a failure when ``require_gpu`` (mutates ``report``).
    An xfail (``wasxfail``) is never converted."""
    if not require_gpu or not report.skipped or hasattr(report, "wasxfail"):
        return
    if item.get_closest_marker("gpu") is None or not _is_hardware_skip(report, item, call):
        return
    reason = item.stash.get(_HW_SKIP, None) or (call.excinfo.value.msg if call and call.excinfo else "")
    report.outcome = "failed"
    report.longrepr = f"--require-gpu: {item.nodeid} was skipped for missing hardware or Turbo: {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    apply_require_gpu(outcome.get_result(), item, call, item.config.getoption("--require-gpu"))


def pytest_itemcollected(item):
    item.config.stash.setdefault(_COLLECTED, set()).add(Path(str(item.path)).resolve())


def modules_without_tests(root: Path, targets, collected) -> list:
    """The ``_MUST_COLLECT`` modules under ``root`` that exist, are covered by ``targets`` (the command-line paths,
    a file or a directory above it) and are not in ``collected``. Tests deselected later (``-m``, ``-k``) still
    count as collected."""
    missing = []
    for rel in _MUST_COLLECT:
        module = (root / rel).resolve()
        if not module.exists() or module in collected:
            continue
        if any(t == module or t in module.parents for t in targets):
            missing.append(rel)
    return missing


def pytest_collection_finish(session):
    config = session.config
    if not config.getoption("--require-gpu"):
        return
    base = Path(str(config.invocation_params.dir))
    targets = [(base / str(arg).split("::")[0]).resolve() for arg in config.args]
    missing = modules_without_tests(_HERE, targets, config.stash.get(_COLLECTED, set()))
    if missing:
        pytest.exit(
            f"--require-gpu: {', '.join(missing)} collected no tests (a module-level skip or a missing "
            f"dependency; {_INSTALL}), so nothing in it can pass or fail",
            returncode=int(pytest.ExitCode.TESTS_FAILED),
        )


def pytest_ignore_collect(collection_path, config):
    """Modules that import diffusers at module level are not collected when it is not installed."""
    if _HAVE_DIFFUSERS or collection_path.suffix != ".py":
        return None
    try:
        return True if _REQUIRES_DIFFUSERS.search(collection_path.read_text(errors="replace")) else None
    except OSError:
        return None


def _is_gfx950() -> bool:
    try:
        import torch

        return torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires a GPU")
    config.addinivalue_line("markers", "gfx950: requires an MI355X (gfx950) GPU")
    config.addinivalue_line("markers", "multi_gpu(n=2): requires n or more GPUs")


def pytest_collection_modifyitems(config, items):
    if not _HAVE_DIFFUSERS:
        # Skip per test instead of importorskip at module level, which would abort or
        # silently drop the whole directory when collected from a parent.
        reason = f"diffusers is not installed ({_INSTALL})"
        for item in items:
            if str(item.fspath).startswith(str(_HERE)):
                item.add_marker(pytest.mark.skip(reason=reason))
                item.stash[_HW_SKIP] = reason
    n_gpus = gpu_count()
    gfx950 = _is_gfx950()
    for item in items:

        def hw_skip(reason):
            item.add_marker(pytest.mark.skip(reason=reason))
            item.stash.setdefault(_HW_SKIP, reason)

        if item.get_closest_marker("gpu") and n_gpus < 1:
            hw_skip("no GPU")
        if item.get_closest_marker("gfx950") and not gfx950:
            hw_skip("not a gfx950 device")
        marker = item.get_closest_marker("multi_gpu")
        if marker is not None:
            need = marker.args[0] if marker.args else 2
            if n_gpus < need:
                hw_skip(f"needs {need} GPUs, have {n_gpus}")


@pytest.fixture(autouse=True)
def _isolate_process_state():
    """Process-wide state a test can leak into the next one: the loaded options (the precision gate sets
    ``primus_diffusion_precision``) and the parallel mesh. Cleared before and after every test."""
    try:
        from primus.backends.diffusion.diffusers import options
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )
    except ImportError:  # no diffusers/torch in this environment: the tests are skipped anyway
        yield
        return
    options.reset_for_tests()
    set_parallel_mesh(None)
    yield
    options.reset_for_tests()
    set_parallel_mesh(None)


def dead_context_message(exc: BaseException, nodeid: str):
    """The ``pytest.exit`` message when ``exc`` (raised by the post-test synchronize) says the CUDA context is dead
    (illegal memory access), else ``None``."""
    text = str(exc).lower()
    if "illegal" in text or "hiperrorillegaladdress" in text:
        return (
            f"illegal memory access after {nodeid}: the CUDA context is dead, "
            f"stopping instead of failing every later GPU test ({type(exc).__name__}: {str(exc)[:200]})"
        )
    return None


@pytest.fixture(autouse=True)
def _fail_fast_on_a_dead_gpu_context(request):
    """A kernel fault (``hipErrorIllegalAddress``) kills the CUDA context of the process, and every later GPU test
    in it fails with the same unrelated error. After each GPU test, synchronize: on an illegal-access error stop
    the session and name the test that caused it instead of reporting a cascade of failures."""
    yield
    if request.node.get_closest_marker("gpu") is None:
        return
    try:
        import torch

        if not torch.cuda.is_available():
            return
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        message = dead_context_message(exc, request.node.nodeid)
        if message is not None:
            pytest.exit(message, returncode=3)
        raise
