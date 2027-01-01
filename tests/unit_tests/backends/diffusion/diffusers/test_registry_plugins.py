###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Entry-point discovery of out-of-tree models (``registry.load_plugins``) and capability declarations."""

import dataclasses
import importlib
import sys
import textwrap
from typing import Optional, Tuple

import pytest

from primus.backends.diffusion.diffusers import interface, models, registry
from primus.backends.diffusion.diffusers.interface import (
    Capabilities,
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.registry import RegistryError, register_model
from tests.unit_tests.backends.diffusion.diffusers.fixtures import example_plugin

HEADER = textwrap.dedent(
    """
    from primus.backends.diffusion.diffusers import interface
    from primus.backends.diffusion.diffusers.interface import Capabilities, PrimusDiffusionModel
    from primus.backends.diffusion.diffusers.registry import register_model

    class Stock:
        pass
"""
)


@pytest.fixture(autouse=True)
def _plugin_state(isolated_registry):
    registry.FAILED_PLUGINS.clear()
    yield
    registry.FAILED_PLUGINS.clear()


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    """``plugins({"ep_name": "module:attr" or "module"}, modules={"module": source})``: writes the modules and a
    real ``*.dist-info/entry_points.txt`` on ``sys.path``, so ``importlib.metadata`` discovers them."""

    def make(entry_points, modules=None):
        for mod, source in (modules or {}).items():
            (tmp_path / f"{mod}.py").write_text(HEADER + textwrap.dedent(source))
        info = tmp_path / "plug_dist-1.0.dist-info"
        info.mkdir(exist_ok=True)
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: plug-dist\nVersion: 1.0\n")
        lines = "\n".join(f"{k} = {v}" for k, v in entry_points.items())
        (info / "entry_points.txt").write_text(f"[{registry.ENTRY_POINT_GROUP}]\n{lines}\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()
        for mod in modules or {}:
            monkeypatch.delitem(sys.modules, mod, raising=False)

    return make


GOOD = """
    class Good(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = interface.INTERFACE_VERSION
        capabilities = Capabilities(cp=True)
    register_model(Stock, name="plug-good")(Good)
"""


def test_example_package_registers_through_a_function_entry_point(plugins):
    plugins({"example": f"{example_plugin.__name__}:register"})
    assert registry.load_plugins(strict=True) == ["example"]
    reg = registry.get_by_name(example_plugin.EXAMPLE_NAME)
    assert reg.primus_cls is example_plugin.ExamplePluginModel
    registry.validate_requests(reg.primus_cls, {"cp": 2, "lora": True})
    with pytest.raises(RegistryError, match="fp8"):
        registry.validate_requests(reg.primus_cls, {"fp8": True})


def test_module_entry_point_registers_on_import(plugins):
    plugins({"good": "plug_mod_a"}, {"plug_mod_a": GOOD})
    assert registry.load_plugins(strict=True) == ["good"]
    assert registry.get_by_name("plug-good").primus_cls.capabilities.cp


def test_no_entry_points_is_a_noop(plugins):
    assert registry.load_plugins(strict=True) == []
    assert registry.FAILED_PLUGINS == {}


def test_a_loaded_plugin_is_not_loaded_twice(plugins, monkeypatch):
    calls = []
    original = example_plugin.register
    monkeypatch.setattr(example_plugin, "register", lambda: (calls.append(1), original()))
    plugins({"example": f"{example_plugin.__name__}:register"})
    assert registry.load_plugins() == ["example"]
    assert registry.load_plugins() == ["example"]
    assert calls == [1]
    assert registry.get_by_name(example_plugin.EXAMPLE_NAME)


def test_version_mismatch_is_skipped_named_and_leaves_nothing(plugins):
    plugins(
        {"stale": "plug_mod_b"},
        {
            "plug_mod_b": """
    class Stale(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = 99
        capabilities = Capabilities()
    register_model(Stock, name="plug-stale")(Stale)
"""
        },
    )
    assert registry.load_plugins() == []
    assert "interface version" in registry.FAILED_PLUGINS["stale=plug_mod_b"]
    with pytest.raises(RegistryError, match=r"plugins that failed to load.*stale.*interface version"):
        registry.get_by_name("plug-stale")
    assert "plug-stale" not in registry.registered_names()
    with pytest.raises(RegistryError, match="interface version"):
        registry.load_plugins(strict=True)


def test_a_plugin_that_omits_interface_version_is_refused(plugins):
    # an inherited INTERFACE_VERSION is the installed one: the version check would compare it with itself
    plugins(
        {"unversioned": "plug_mod_v"},
        {
            "plug_mod_v": """
    class Unversioned(PrimusDiffusionModel, Stock):
        capabilities = Capabilities()
    register_model(Stock, name="plug-unversioned")(Unversioned)
"""
        },
    )
    assert registry.load_plugins() == []
    assert "does not declare INTERFACE_VERSION" in registry.FAILED_PLUGINS["unversioned=plug_mod_v"]
    assert "plug-unversioned" not in registry.registered_names()
    with pytest.raises(RegistryError, match="does not declare INTERFACE_VERSION"):
        registry.load_plugins(strict=True)


def test_a_plugin_cannot_take_an_in_tree_model_name(plugins, monkeypatch):
    # in non-strict mode an in-tree model that failed to import is only in models.FAILED; its name stays reserved
    monkeypatch.setattr(models, "FAILED", {"plug-good": "ImportError: boom"})
    plugins({"thief": "plug_mod_t"}, {"plug_mod_t": GOOD})
    assert registry.load_plugins() == []
    assert "reserved for the in-tree model" in registry.FAILED_PLUGINS["thief=plug_mod_t"]
    assert "plug-good" not in registry.registered_names()


def test_a_plugin_cannot_take_an_in_tree_package_name(plugins):
    # the name must be reserved by its package directory alone, not by a registered in-tree model of that name
    for reg in [r for r in registry._BY_NAME.values() if r.name == "wan"]:
        registry._BY_NAME.pop(reg.name)
        registry._BY_PRIMUS.pop(reg.primus_cls)
    plugins({"thief": "plug_mod_u"}, {"plug_mod_u": GOOD.replace("plug-good", "wan")})
    assert registry.load_plugins() == []
    assert "reserved for the in-tree model" in registry.FAILED_PLUGINS["thief=plug_mod_u"]


def test_a_plugin_cannot_take_a_secondary_in_tree_name_when_the_package_fails(plugins):
    # "wan2_2_a14b" is registered by the wan package, whose own name is "wan"; with that package failing to
    # import neither models.FAILED nor the package directories name it, only the static list does
    for name in models.IN_TREE_NAMES:
        for reg in [r for r in registry._BY_NAME.values() if r.name == name]:
            registry._BY_NAME.pop(reg.name)
            registry._BY_PRIMUS.pop(reg.primus_cls)
    plugins({"thief": "plug_mod_w"}, {"plug_mod_w": GOOD.replace("plug-good", "wan2_2_a14b")})
    assert registry.load_plugins() == []
    assert "reserved for the in-tree model" in registry.FAILED_PLUGINS["thief=plug_mod_w"]


def test_in_tree_names_match_the_registry():
    pytest.importorskip("diffusers")  # the in-tree models import diffusers
    models.load_all(strict=True, plugins=False)
    registered = {
        r.name
        for r in registry._BY_NAME.values()
        if r.primus_cls.__module__.startswith(models.__name__ + ".")
    }
    listed = set(models.IN_TREE_NAMES)
    assert listed == registered, (
        f"models.IN_TREE_NAMES is out of date: registered but not listed {sorted(registered - listed)}, "
        f"listed but not registered {sorted(listed - registered)}"
    )


def test_first_strict_load_raises_the_plugin_error(plugins):
    # a fresh strict load (no earlier non-strict load, so no recorded failure to replay)
    plugins({"boom": "plug_mod_s"}, {"plug_mod_s": "raise RuntimeError('first boom')\n"})
    with pytest.raises(RuntimeError, match="first boom"):
        registry.load_plugins(strict=True)
    assert registry.FAILED_PLUGINS == {}  # strict raises; it does not record-and-continue


def test_support_matrix_ignores_installed_plugins(plugins):
    # gen_support_matrix --check must give the same answer with or without a plugin installed
    pytest.importorskip("diffusers")
    import importlib.util
    from pathlib import Path

    gen_path = (
        Path(__file__).resolve().parents[5]
        / "docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py"
    )
    spec = importlib.util.spec_from_file_location("gen_support_matrix_under_test", gen_path)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    plain = gen.render()
    plugins(
        {"example": f"{example_plugin.__name__}:register", "broken": "plug_mod_w"},
        {"plug_mod_w": "import no_such_module_xyz\n"},
    )
    assert gen.render() == plain  # neither the working nor the broken plugin changes or breaks it
    assert example_plugin.EXAMPLE_NAME not in plain
    registry.load_plugins()  # now the plugin is registered in this process: still not listed
    assert example_plugin.EXAMPLE_NAME in registry.registered_names()
    assert gen.render() == plain


def test_undeclared_capabilities_are_refused(plugins):
    plugins(
        {"quiet": "plug_mod_c"},
        {
            "plug_mod_c": """
    class Quiet(PrimusDiffusionModel, Stock):
        pass
    register_model(Stock, name="plug-quiet")(Quiet)
"""
        },
    )
    assert registry.load_plugins() == []
    assert "does not declare capabilities" in registry.FAILED_PLUGINS["quiet=plug_mod_c"]
    assert "plug-quiet" not in registry.registered_names()
    with pytest.raises(RegistryError, match="does not declare capabilities"):
        registry.load_plugins(strict=True)


def test_a_plugin_subclassing_an_in_tree_model_must_declare_its_own_capabilities(plugins):
    # inheriting a registered model's non-default capabilities is a silent over-claim: refused like no declaration
    plugins(
        {"variant": "plug_mod_o"},
        {
            "plug_mod_o": """
    class Parent(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = interface.INTERFACE_VERSION
        capabilities = Capabilities(cp=True, tp=True, fp8=True)
    class Variant(Parent):
        pass
    register_model(Stock, name="plug-variant")(Variant)
"""
        },
    )
    assert registry.load_plugins() == []
    assert "does not declare capabilities" in registry.FAILED_PLUGINS["variant=plug_mod_o"]
    assert "plug-variant" not in registry.registered_names()
    with pytest.raises(RegistryError, match="does not declare capabilities"):
        registry.load_plugins(strict=True)


def test_a_second_load_keeps_the_original_error(plugins):
    plugins(
        {"quiet": "plug_mod_p"},
        {
            "plug_mod_p": "class Q(PrimusDiffusionModel, Stock):\n    pass\nregister_model(Stock, name='plug-q')(Q)\n"
        },
    )
    registry.load_plugins()
    first = dict(registry.FAILED_PLUGINS)
    assert "does not declare capabilities" in first["quiet=plug_mod_p"]
    registry.load_plugins()  # the module is imported already: it must not turn into "registered no model"
    assert registry.FAILED_PLUGINS == first
    with pytest.raises(RegistryError, match="does not declare capabilities"):
        registry.load_plugins(strict=True)


def test_failures_are_keyed_by_name_and_value(plugins):
    plugins({"same": "plug_mod_q"}, {"plug_mod_q": "raise RuntimeError('one')\n"})
    registry.load_plugins()
    assert list(registry.FAILED_PLUGINS) == ["same=plug_mod_q"]


def test_an_explicit_empty_declaration_is_accepted(plugins):
    plugins(
        {"none": "plug_mod_d"},
        {
            "plug_mod_d": """
    class NoneCaps(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = interface.INTERFACE_VERSION
        capabilities = Capabilities()
    register_model(Stock, name="plug-none")(NoneCaps)
"""
        },
    )
    assert registry.load_plugins(strict=True) == ["none"]


def test_a_plugin_registering_nothing_is_refused(plugins):
    plugins({"empty": "plug_mod_e"}, {"plug_mod_e": "VALUE = 1\n"})
    assert registry.load_plugins() == []
    assert "registered no model" in registry.FAILED_PLUGINS["empty=plug_mod_e"]
    with pytest.raises(RegistryError, match="registered no model"):
        registry.load_plugins(strict=True)


def test_a_class_entry_point_is_refused(plugins):
    plugins({"cls": "plug_mod_f:Good"}, {"plug_mod_f": GOOD})
    assert registry.load_plugins() == []
    assert "names a class" in registry.FAILED_PLUGINS["cls=plug_mod_f:Good"]
    assert "plug-good" not in registry.registered_names()  # the import registered it; rolled back


def test_any_exception_from_a_plugin_is_recorded(plugins):
    plugins({"boom": "plug_mod_g"}, {"plug_mod_g": "raise RuntimeError('boom')\n"})
    assert registry.load_plugins() == []
    assert registry.FAILED_PLUGINS["boom=plug_mod_g"] == "RuntimeError: boom"
    with pytest.raises(RuntimeError, match="boom"):
        registry.load_plugins(strict=True)


def test_a_failing_plugin_does_not_block_the_others(plugins):
    plugins(
        {"a_bad": "plug_mod_h", "b_good": "plug_mod_i"},
        {"plug_mod_h": "raise ImportError('missing dep')\n", "plug_mod_i": GOOD},
    )
    assert registry.load_plugins() == ["b_good"]
    assert list(registry.FAILED_PLUGINS) == ["a_bad=plug_mod_h"]
    assert "plug-good" in registry.registered_names()


def test_name_clash_with_an_existing_model_rolls_back_the_plugin(plugins):
    class Base:
        pass

    class Existing(PrimusDiffusionModel, Base):
        INTERFACE_VERSION = interface.INTERFACE_VERSION
        capabilities = Capabilities(cp=True)

    register_model(Base, name="plug-good")(Existing)
    plugins({"clash": "plug_mod_j"}, {"plug_mod_j": GOOD})
    assert registry.load_plugins() == []
    assert "already registered" in registry.FAILED_PLUGINS["clash=plug_mod_j"]
    assert registry.get_by_name("plug-good").primus_cls is Existing


def test_partial_registration_is_rolled_back(plugins):
    plugins(
        {"partial": "plug_mod_k"},
        {
            "plug_mod_k": GOOD
            + """
    class Second(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = 99
    register_model(Stock, name="plug-second")(Second)
"""
        },
    )
    assert registry.load_plugins() == []
    assert not {"plug-good", "plug-second"} & set(registry.registered_names())
    assert registry._BY_PRIMUS.keys() == {r.primus_cls for r in registry._BY_NAME.values()}


def test_capabilities_must_be_a_capabilities_instance(isolated_registry):
    class Stock:
        pass

    class Bad(PrimusDiffusionModel, Stock):
        capabilities = {"cp": True}

    with pytest.raises(RegistryError, match="must be a Capabilities"):
        register_model(Stock, name="bad-caps")(Bad)


def test_in_tree_models_may_keep_the_default_declaration(isolated_registry):
    class Stock:
        pass

    class Plain(PrimusDiffusionModel, Stock):
        pass

    register_model(Stock, name="plain")(Plain)  # only plugins must declare explicitly
    assert registry.capabilities_of(Plain) == Capabilities()


def test_refusal_lists_what_the_model_declares(isolated_registry):
    class Stock:
        pass

    class Some(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = interface.INTERFACE_VERSION
        capabilities = Capabilities(cp=True, pp=True, varlen=True)

    class Nothing(PrimusDiffusionModel, Stock):
        INTERFACE_VERSION = interface.INTERFACE_VERSION
        capabilities = Capabilities()

    with pytest.raises(RegistryError, match=r"for: fp8, tp \(declares: cp, pp, varlen\)"):
        registry.validate_requests(Some, {"fp8": True, "tp": 2})
    with pytest.raises(RegistryError, match=r"\(declares: none\)"):
        registry.validate_requests(Nothing, {"cp": 2})


def test_declared_capabilities_covers_every_field():
    fields = list(Capabilities.__dataclass_fields__)
    # every field is a flag, except mx_formats (a tuple that narrows mx), which gets one value
    every = Capabilities(**{f: ("mxfp8",) if f == "mx_formats" else True for f in fields})
    # mx_formats is shown on mx, not as a capability of its own
    expected = [
        ("mx (mxfp8 only)" if f == "mx" and "mx_formats" in fields else f)
        for f in fields
        if f != "mx_formats"
    ]
    assert registry.declared_capabilities(every) == expected
    assert registry.declared_capabilities(Capabilities()) == []


def test_mx_formats_is_shown_on_mx_and_is_not_listed_as_a_capability():
    @dataclasses.dataclass(frozen=True)
    class Caps:  # the fields the listing reads; it works on any dataclass of flags
        cp: bool = False
        mx: bool = False
        mx_formats: Optional[Tuple[str, ...]] = None

    assert registry.declared_capabilities(Caps(cp=True, mx=True, mx_formats=("mxfp8",))) == [
        "cp",
        "mx (mxfp8 only)",
    ]
    assert registry.declared_capabilities(Caps(mx=True, mx_formats=("mxfp8", "mxfp4"))) == [
        "mx (mxfp8/mxfp4 only)"
    ]
    assert registry.declared_capabilities(Caps(cp=True, mx=True)) == [
        "cp",
        "mx",
    ]  # no allow-list: every MX format
    assert registry.declared_capabilities(Caps(cp=True)) == ["cp"]


def test_load_all_loads_plugins_and_passes_strict(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(models, "__path__", [str(tmp_path)])  # no in-tree models: only the plugin step runs
    monkeypatch.setattr(registry, "load_plugins", lambda strict=False: seen.append(strict))
    assert models.load_all() == []
    assert models.load_all(strict=True) == []
    assert models.load_all(plugins=False) == []
    assert seen == [False, True]  # plugins=False does not load them


def test_load_all_registers_an_installed_plugin(plugins, tmp_path, monkeypatch):
    empty = tmp_path / "no_models"
    empty.mkdir()
    monkeypatch.setattr(models, "__path__", [str(empty)])
    plugins({"example": f"{example_plugin.__name__}:register"})
    models.load_all(strict=True)
    assert example_plugin.EXAMPLE_NAME in registry.registered_names()


def test_interface_version_constant_is_unchanged():
    assert interface.INTERFACE_VERSION == 1  # the plugin contract; bump only with a breaking hook change


def test_failures_are_reset_on_every_load(plugins, monkeypatch):
    plugins({"boom": "plug_mod_l"}, {"plug_mod_l": "raise RuntimeError('boom')\n"})
    registry.load_plugins()
    assert "boom=plug_mod_l" in registry.FAILED_PLUGINS
    monkeypatch.setattr(registry, "_entry_points", lambda: [])
    registry.load_plugins()
    assert registry.FAILED_PLUGINS == {}


def test_snapshot_restore_covers_the_loaded_plugin_cache(plugins):
    plugins({"example": f"{example_plugin.__name__}:register"})
    registry.load_plugins(strict=True)
    state = registry.snapshot()
    registry._PLUGINS.clear()
    registry.restore(state)
    assert list(registry._PLUGINS) == [f"example={example_plugin.__name__}:register"]
    registry.restore(({}, {}, {}))
    assert registry._PLUGINS == {} and example_plugin.EXAMPLE_NAME not in registry.registered_names()


def test_plugins_load_in_entry_point_name_order(plugins):
    other = GOOD.replace("plug-good", "plug-other").replace("Good", "Other")
    plugins({"b_second": "plug_mod_n", "a_first": "plug_mod_m"}, {"plug_mod_m": GOOD, "plug_mod_n": other})
    assert registry.load_plugins(strict=True) == ["a_first", "b_second"]
