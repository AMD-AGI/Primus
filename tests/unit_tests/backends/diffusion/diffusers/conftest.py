###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Shared pytest fixtures for the diffusers-path unit tests."""

import importlib.util
import logging
import re
import sys
import warnings
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

# Modules that need the pinned diffusers carry a ``# requires-diffusers`` line. They are not collected (one warning)
# when diffusers is missing or an installed distribution named in requirements.txt does not satisfy it. Every other
# module (routing, options, registry, protocols, prepare hook) imports no diffusers and is always collected.
# ``--require-diffusers`` turns the skip into a collection error, for the CI step that must run these modules. The
# option is registered in tests/unit_tests/conftest.py, so every pytest run under tests/unit_tests knows it.
_HERE = Path(__file__).resolve().parent
_REQUIREMENTS = _HERE.parents[4] / "primus" / "backends" / "diffusion" / "diffusers" / "requirements.txt"
_REQUIRES_DIFFUSERS = re.compile(r"^# requires-diffusers", re.MULTILINE)
_HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None
# The install the skip and error messages name: the three pinned packages, as constraints and without their
# dependencies, so torch and torchao stay as the image has them (``-r requirements.txt`` would replace torchao).
_INSTALL = "pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt diffusers transformers peft"


def unmet_pins(requirements_path=_REQUIREMENTS, version_of=metadata.version):
    """``["name<spec> (installed X)", ...]`` for installed distributions that violate the requirements file."""
    try:
        lines = Path(requirements_path).read_text().splitlines()
    except OSError:
        return []
    unmet = []
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        req = Requirement(line)
        try:
            installed = version_of(req.name)
        except metadata.PackageNotFoundError:
            continue
        if not req.specifier.contains(installed, prereleases=True):
            unmet.append(f"{req.name}{req.specifier} (installed {installed})")
    return unmet


_UNMET = unmet_pins()
_WARNED = False


def pytest_ignore_collect(collection_path, config):
    """Skip only the modules marked ``# requires-diffusers`` when the pinned diffusers is not available."""
    global _WARNED
    if collection_path.suffix != ".py" or (_HAVE_DIFFUSERS and not _UNMET):
        return None
    try:
        needs = bool(_REQUIRES_DIFFUSERS.search(collection_path.read_text(errors="replace")))
    except OSError:
        return None
    if not needs:
        return None
    reason = (
        "installed packages do not satisfy primus/backends/diffusion/diffusers/requirements.txt: "
        + "; ".join(_UNMET)
        if _UNMET
        else f"diffusers is not installed ({_INSTALL})"
    )
    if config.getoption("--require-diffusers", default=False):
        raise pytest.Collector.CollectError(
            f"--require-diffusers: the diffusers backend tests cannot run here, {reason}"
        )
    if not _WARNED:
        _WARNED = True
        warnings.warn(
            f"diffusers backend test modules marked requires-diffusers are not collected: {reason}",
            stacklevel=1,
        )
    return True


@pytest.fixture
def clean_options():
    """Fresh ``options`` state for the test, restored (cleared) afterwards."""
    from primus.backends.diffusion.diffusers import options

    decls = options.snapshot_declarations()
    options.reset_for_tests()
    options.restore_declarations({})  # tests start with nothing declared
    yield options
    options.reset_for_tests()
    options.restore_declarations(decls)


@pytest.fixture(scope="session", autouse=True)
def _in_tree_models_and_components_are_loaded():
    """Import the in-tree models and components once per process, before the first test.

    They register on first import only. Without this, whether a test finds ``nucleus_moe`` or the ``moe_router_fp32``
    hook depends on which test ran before it on the same xdist worker, and a registry snapshot taken before the
    first import drops the registration again on restore (the module stays imported, so ``load_all`` cannot redo it).
    """
    if _HAVE_DIFFUSERS and not _UNMET:
        from primus.backends.diffusion.diffusers import components, models

        models.load_all()
        components.load_all()
    yield


@pytest.fixture
def isolated_registry():
    """Registry snapshot restored after the test, for tests that register temporary models."""
    from primus.backends.diffusion.diffusers import registry

    state = registry.snapshot()
    yield registry
    registry.restore(state)


@pytest.fixture
def registered_tiny_models(isolated_registry):
    """The tiny Wan and Qwen-Image fixtures registered under ``tiny-wan`` / ``tiny-qwen-image``."""
    from diffusers import QwenImageTransformer2DModel, WanTransformer3DModel

    from tests.unit_tests.backends.diffusion.diffusers.fixtures.tiny_models import (
        TinyQwenImage,
        TinyWan,
    )

    isolated_registry.register_model(WanTransformer3DModel, name="tiny-wan")(TinyWan)
    isolated_registry.register_model(QwenImageTransformer2DModel, name="tiny-qwen-image")(TinyQwenImage)
    return isolated_registry


@pytest.fixture
def fresh_options():
    """Loaded values cleared, import-time declarations kept (for tests that run real components)."""
    from primus.backends.diffusion.diffusers import options

    options.reset_for_tests()
    yield options
    options.reset_for_tests()


@pytest.fixture(autouse=True)
def _no_parallel_mesh_leaks():
    """The parallel mesh is process-wide state (``distributed/state.py``): no test may see another's."""
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(None)
    yield
    set_parallel_mesh(None)


@pytest.fixture(autouse=True)
def _no_attention_state_leaks():
    """What the attention build hook left in place (the backend it recorded, the rebound diffusers FLASH/AITER
    functions) is process-wide: no test may see another's. Nothing to undo until a test imported the hook module.
    """

    def reset():
        turbo = sys.modules.get("primus.backends.diffusion.diffusers.attention.turbo")
        if turbo is not None:
            turbo.reset_installed()
            if "diffusers.models.attention_dispatch" in sys.modules:
                turbo.db.uninstall_turbo_attention()

    reset()
    yield
    reset()


@pytest.fixture
def flash_attn_present(monkeypatch):
    """diffusers' FLASH name needs the flash_attn package, and the key-unset attention answer reads that flag: a test
    that expects the shipped flash (or fp8) default to install sets it rather than depend on the image. The missing-package
    branch sets it False itself."""
    from diffusers.models import attention_dispatch as ad

    monkeypatch.setattr(ad, "_CAN_USE_FLASH_ATTN", True, raising=False)


@pytest.fixture(autouse=True)
def _fresh_process_logging(monkeypatch):
    """Each test sees the logging of a fresh process, whatever ran earlier on the same xdist worker.

    Tests elsewhere configure the Primus logger and never undo it (the session ``setup_logger`` fixture in
    ``tests/unit_tests/backends/megatron/conftest.py``, ``tests/utils.py``'s ``PrimusUT``). After that,
    ``log_rank_0`` goes to a loguru sink instead of stdout, and the root logger is at NOTSET with Primus's
    intercept handler, so INFO records reach ``caplog``. Both are undone for the test and put back after."""
    from primus.core.utils import logger as primus_logger

    monkeypatch.setattr(primus_logger, "_logger", None)
    root = logging.getLogger()
    level = root.level
    primus_handlers = [h for h in root.handlers if type(h).__module__ == primus_logger.__name__]
    for handler in primus_handlers:
        root.removeHandler(handler)
    root.setLevel(logging.WARNING)
    yield
    for handler in [h for h in root.handlers if type(h).__module__ == primus_logger.__name__]:
        root.removeHandler(handler)
    for handler in primus_handlers:
        root.addHandler(handler)
    root.setLevel(level)
