###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""Import compatibility of the pinned diffusers and transformers with the diffusers package (CPU).

Not collected when diffusers is not installed, or when an installed package does not satisfy requirements.txt (the
conftest guard, one warning). An installed diffusers that satisfies the pins but fails to import fails these tests.
"""

import importlib
import importlib.util
import pkgutil
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import primus.backends.diffusion.diffusers as primus_diffusers  # noqa: E402

if importlib.util.find_spec("diffusers") is None:
    pytest.skip("diffusers is not installed", allow_module_level=True)

from primus.backends.diffusion.diffusers import components, models  # noqa: E402

_REQUIREMENTS = Path(components.__file__).with_name("requirements.txt")


def _pins():
    pins = {}
    for line in _REQUIREMENTS.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            req = Requirement(line)
            pins[req.name.lower()] = req.specifier
    return pins


def test_requirements_pin_diffusers_and_transformers():
    assert {"diffusers", "transformers"} <= set(_pins())


@pytest.mark.parametrize("name", ["diffusers", "transformers"])
def test_installed_version_matches_pin(name):
    assert _pins()[name].contains(
        metadata.version(name), prereleases=True
    ), f"{name} differs from diffusers/requirements.txt; run pip install -r primus/backends/diffusion/diffusers/requirements.txt"


def test_diffusers_and_transformers_import():
    for mod in ("diffusers", "transformers", "diffusers.models", "diffusers.schedulers"):
        importlib.import_module(mod)


def test_every_component_package_imports():
    loaded = components.load_all(strict=True)  # raises on the first broken register module
    assert loaded, "no component package registered"


def test_every_model_package_imports():
    names = {i.name for i in pkgutil.iter_modules(models.__path__) if i.ispkg and not i.name.startswith("_")}
    loaded = models.load_all(strict=True)
    assert names <= set(loaded)


def test_every_hf_module_imports():
    """Import every module under diffusers/ on CPU; a module may defer only an optional GPU extra."""
    failures = []
    for info in pkgutil.walk_packages(primus_diffusers.__path__, prefix=f"{primus_diffusers.__name__}."):
        try:
            importlib.import_module(info.name)
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] in {"primus_turbo", "aiter"}:
                continue  # optional GPU kernel packages, guarded at use
            failures.append(f"{info.name}: {exc!r}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{info.name}: {exc!r}")
    assert not failures, "\n".join(failures)
