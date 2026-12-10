###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import sys

import pytest

from primus.backends.diffusion.diffusers import models


def test_load_all_discovers_subpackages(tmp_path, monkeypatch):
    pkg = tmp_path / "newmodel"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("LOADED = True\n")
    bad = tmp_path / "badmodel"
    bad.mkdir()
    (bad / "__init__.py").write_text("import not_a_real_module_xyz\n")
    monkeypatch.setattr(models, "__path__", [str(tmp_path)] + list(models.__path__))
    loaded = models.load_all()
    assert "newmodel" in loaded and "badmodel" not in loaded  # bad import is skipped, not fatal
    assert sys.modules["primus.backends.diffusion.diffusers.models.newmodel"].LOADED
    for name in ("newmodel", "badmodel"):
        sys.modules.pop(f"primus.backends.diffusion.diffusers.models.{name}", None)
    import pytest

    with pytest.raises(ImportError):
        models.load_all(strict=True)


def test_a_model_package_that_raises_does_not_stop_discovery_of_the_others(tmp_path, monkeypatch):
    bad = tmp_path / "brokenmodel"
    bad.mkdir()
    (bad / "__init__.py").write_text("raise ValueError('duplicate name')\n")
    good = tmp_path / "goodmodel"
    good.mkdir()
    (good / "__init__.py").write_text("LOADED = True\n")
    monkeypatch.setattr(models, "__path__", [str(tmp_path)])
    try:
        loaded = models.load_all()
        assert loaded == ["goodmodel"]
        assert models.FAILED["brokenmodel"].startswith("ValueError: duplicate name")
        with pytest.raises(ValueError):
            models.load_all(strict=True)
    finally:
        for name in ("goodmodel", "brokenmodel"):
            sys.modules.pop(f"primus.backends.diffusion.diffusers.models.{name}", None)
        models.FAILED.clear()


def test_a_failed_model_import_is_named_when_the_model_is_requested(tmp_path, monkeypatch):
    import pytest

    from primus.backends.diffusion.diffusers import registry

    bad = tmp_path / "badmodel2"
    bad.mkdir()
    (bad / "__init__.py").write_text("import not_a_real_module_xyz\n")
    monkeypatch.setattr(models, "__path__", [str(tmp_path)] + list(models.__path__))
    monkeypatch.setattr(models, "FAILED", dict(models.FAILED))  # restored on teardown
    try:
        models.load_all()
        assert "badmodel2" in models.FAILED
        with pytest.raises(registry.RegistryError, match="badmodel2"):
            registry.get_by_name("badmodel2")
    finally:
        sys.modules.pop("primus.backends.diffusion.diffusers.models.badmodel2", None)
