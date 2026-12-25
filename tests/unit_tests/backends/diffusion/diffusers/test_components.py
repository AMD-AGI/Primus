###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import importlib.util
import sys

import pytest

from primus.backends.diffusion.diffusers import components


def _make(tmp_path, monkeypatch):
    import primus.backends.diffusion.diffusers as hf

    pkg = tmp_path / "fakecomp"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "register.py").write_text("REGISTERED = True\n")
    bad = tmp_path / "badcomp"
    bad.mkdir()
    (bad / "__init__.py").write_text("")
    (bad / "register.py").write_text("import not_a_real_module_xyz\n")
    (tmp_path / "nocomp").mkdir()
    (tmp_path / "nocomp" / "__init__.py").write_text("")  # no register module: ignored
    monkeypatch.setattr(hf, "__path__", [str(tmp_path)] + list(hf.__path__))


def test_load_all_imports_register_modules_and_a_broken_one_raises(tmp_path, monkeypatch):
    _make(tmp_path, monkeypatch)
    with pytest.raises(ImportError, match="badcomp"):  # not declared optional: strict
        components.load_all()


def test_a_declared_optional_package_is_skipped_with_a_warning(tmp_path, monkeypatch, caplog):
    _make(tmp_path, monkeypatch)
    monkeypatch.setattr(components, "OPTIONAL_PACKAGES", frozenset({"badcomp"}))
    loaded = components.load_all()
    assert "fakecomp" in loaded and "badcomp" not in loaded and "nocomp" not in loaded
    assert sys.modules["primus.backends.diffusion.diffusers.fakecomp.register"].REGISTERED
    assert "badcomp" in caplog.text
    with pytest.raises(ImportError, match="badcomp"):  # strict=True raises for optional ones too
        components.load_all(strict=True)


@pytest.mark.parametrize("core", sorted(components.CORE_PACKAGES))
def test_a_failing_core_package_raises_with_its_name(core, monkeypatch):
    monkeypatch.setitem(sys.modules, f"primus.backends.diffusion.diffusers.{core}.register", None)
    with pytest.raises(ImportError, match=core):
        components.load_all()


def test_the_core_packages_are_loaded_and_every_component_is_classified():
    import pkgutil

    import primus.backends.diffusion.diffusers as hf

    loaded = set(components.load_all())
    assert components.CORE_PACKAGES <= loaded
    found = {
        i.name
        for i in pkgutil.iter_modules(hf.__path__)
        if i.ispkg and importlib.util.find_spec(f"{hf.__name__}.{i.name}.register")
    }
    assert found <= components.CORE_PACKAGES | components.OPTIONAL_PACKAGES, (
        "a new component package must be listed in CORE_PACKAGES or OPTIONAL_PACKAGES: "
        f"{found - components.CORE_PACKAGES - components.OPTIONAL_PACKAGES}"
    )


def test_a_core_register_module_that_raises_importerror_is_reported_with_its_package(monkeypatch):
    real = importlib.import_module

    def fake(name, *a, **k):
        if name == "primus.backends.diffusion.diffusers.metrics.register":
            raise ImportError("boom", name="some_dep")
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", fake)
    with pytest.raises(ImportError, match=r"core component package 'metrics' failed to import \(boom\)"):
        components.load_all()
    monkeypatch.setattr(components, "OPTIONAL_PACKAGES", frozenset({"metrics"}))
    monkeypatch.setattr(components, "CORE_PACKAGES", components.CORE_PACKAGES - {"metrics"})
    monkeypatch.setitem(components.REQUIRES, "metrics", [])
    assert "metrics" not in components.load_all()  # declared optional: skipped with a warning


def test_a_missing_core_directory_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(components, "CORE_PACKAGES", components.CORE_PACKAGES | {"renamed_away"})
    with pytest.raises(ImportError, match="renamed_away"):
        components.load_all()


def test_a_broken_package_init_respects_the_core_rule(tmp_path, monkeypatch):
    import primus.backends.diffusion.diffusers as hf

    bad = tmp_path / "badinit"
    bad.mkdir()
    (bad / "__init__.py").write_text("import not_a_real_module_xyz\n")
    monkeypatch.setattr(hf, "__path__", [str(tmp_path)] + list(hf.__path__))
    with pytest.raises(ImportError, match="badinit"):
        components.load_all()
    monkeypatch.setattr(components, "OPTIONAL_PACKAGES", frozenset({"badinit"}))
    assert "badinit" not in components.load_all()


def test_a_register_module_that_registers_nothing_is_reported(monkeypatch):
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()  # everything imported once: a second load_all re-runs no register module
    monkeypatch.setattr(
        extension_points,
        "model_build_hooks",
        [h for h in extension_points.model_build_hooks if h.name != "fsdp"],
    )
    with pytest.raises(ImportError, match=r"distributed.*did not register.*fsdp"):
        components.load_all()
