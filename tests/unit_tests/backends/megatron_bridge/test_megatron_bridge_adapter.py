###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for MegatronBridgeAdapter's ROCm-compat dependency-stub machinery.

These shims let ``import megatron.bridge`` succeed without the NV-only optional
stack (modelopt[torch], megatron-energon, VLM transformers classes). They are pure
sys.modules/attribute/AST logic with real regression risk (the dunder-passthrough
and sys.modules-before-sentinel rules are load-bearing), so they're worth a CPU test.

Import is deferred into a fixture (like test_config_utils.py) so the package's
torch-pulling __init__ doesn't run at collection time under the coverage C tracer.
"""

import contextlib
import sys

import pytest


@pytest.fixture
def adapter():
    import primus.backends.megatron_bridge.megatron_bridge_adapter as m

    return m


@contextlib.contextmanager
def _isolated_modules(prefixes):
    """Hide every module under ``prefixes`` from ``sys.modules``, then put the originals back.

    Restoring matters as much as hiding. A module imported again after it was
    dropped is a second copy of the package, and the modules that bound names
    from the first copy at import time (the Energon provider does, for
    ``RepeatDataset`` and the other wrappers) no longer share class identity
    with it. Energon then fails its ``isinstance`` checks on every dataset a
    later test builds in the same worker process.
    """

    def under(key):
        return any(key == p or key.startswith(p + ".") for p in prefixes)

    def parent_namespace(key):
        return getattr(sys.modules.get(key.rpartition(".")[0]), "__dict__", None)

    saved = {key: module for key, module in sys.modules.items() if under(key)}
    for key in saved:
        del sys.modules[key]
    try:
        yield
    finally:
        for key in [key for key in sys.modules if under(key)]:
            module = sys.modules.pop(key)
            namespace = parent_namespace(key)
            child = key.rpartition(".")[2]
            if namespace is not None and namespace.get(child) is module:
                del namespace[child]
        sys.modules.update(saved)
        for key, module in saved.items():
            namespace = parent_namespace(key)
            if namespace is not None and module is not None:
                namespace[key.rpartition(".")[2]] = module


@pytest.fixture
def sys_modules_guard(adapter):
    """Isolate stub-eligible modules for the duration of a test.

    Drops any relevant modules BOTH before and after the test. The
    before-drop matters because some entries (e.g. ``megatron.energon``) are
    real, top-level packages that may already be installed and cached in
    ``sys.modules`` from elsewhere in the session. If left in place, the stub
    installer's ``if pkg_name in sys.modules: continue`` fast-path would skip
    them, bypassing a test's forced-missing ``import_module`` mock and breaking
    assertions that expect every package to be stubbed. Afterwards the original
    modules are put back (see ``_isolated_modules``); everything under the
    prefixes is the guard's to clean up, so a test assigns into ``sys.modules``
    directly rather than through ``monkeypatch``, whose undo would otherwise
    delete the restored originals.
    """
    with _isolated_modules(("modelopt",) + adapter._BRIDGE_OPTIONAL_PACKAGES):
        yield


def test_isolated_modules_hands_the_original_modules_back():
    """The guard may not leave a second copy of a package behind for the tests that run after it.

    ``isolation_pkg.dep`` stands for ``megatron.energon``: a package under the guard's
    prefixes whose parent is not, and whose parent holds an attribute pointing at it.
    """
    import types

    parent = types.ModuleType("isolation_pkg")
    dep = types.ModuleType("isolation_pkg.dep")
    dep_sub = types.ModuleType("isolation_pkg.dep.sub")
    bystander = types.ModuleType("isolation_pkg.bystander")
    parent.dep, parent.bystander, dep.sub = dep, bystander, dep_sub
    originals = {
        "isolation_pkg": parent,
        "isolation_pkg.dep": dep,
        "isolation_pkg.dep.sub": dep_sub,
        "isolation_pkg.bystander": bystander,
    }
    sys.modules.update(originals)
    try:
        with _isolated_modules(("isolation_pkg.dep", "isolation_pkg.stubbed")):
            assert "isolation_pkg.dep" not in sys.modules
            assert "isolation_pkg.dep.sub" not in sys.modules
            assert sys.modules["isolation_pkg.bystander"] is bystander

            # What a fresh import, or the stub installer, does inside the block.
            fresh = types.ModuleType("isolation_pkg.dep")
            stub = types.ModuleType("isolation_pkg.stubbed")
            sys.modules["isolation_pkg.dep"] = fresh
            sys.modules["isolation_pkg.stubbed"] = stub
            parent.dep, parent.stubbed = fresh, stub

        assert sys.modules["isolation_pkg.dep"] is dep
        assert sys.modules["isolation_pkg.dep.sub"] is dep_sub
        assert parent.dep is dep
        assert dep.sub is dep_sub
        assert sys.modules["isolation_pkg.bystander"] is bystander
        assert "isolation_pkg.stubbed" not in sys.modules
        assert not hasattr(parent, "stubbed")
    finally:
        for name in [*originals, "isolation_pkg.stubbed"]:
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# _BridgeOptionalStub / _BridgeOptionalSentinel (module-level, env-independent)
# ---------------------------------------------------------------------------
def test_bridge_optional_stub_looks_like_namespace_package(adapter):
    import os

    stub = adapter._BridgeOptionalStub("megatron.bridge.models.qwen_vl")
    assert stub.__file__ == os.devnull  # never "" (would read as builtin)
    assert stub.__path__ == []
    assert stub.__all__ == []  # `from stub import *` exports nothing
    assert stub.__spec__ is None


def test_bridge_optional_stub_dunder_access_raises_attributeerror(adapter):
    # Must NOT mint a sentinel for dunders: Primus patch infra walks sys.modules
    # and calls module.__file__.endswith(...); intercepting dunders would crash it.
    stub = adapter._BridgeOptionalStub("pkg")
    with pytest.raises(AttributeError):
        stub.__some_missing_dunder__


def test_bridge_optional_stub_mints_sentinel_for_normal_attr(adapter):
    stub = adapter._BridgeOptionalStub("pkg")
    cls = stub.SomeClass
    # isinstance against a real object must be False (bridge relies on this)
    assert isinstance(object(), cls) is False
    # instantiating the sentinel is a loud, helpful error
    with pytest.raises(RuntimeError, match="stubbed out by Primus"):
        cls()


def test_bridge_optional_stub_prefers_existing_sys_module(adapter):
    # `import a.b.c as X` is `X = getattr(a.b, 'c')`; if a child stub already
    # lives in sys.modules it must be returned instead of a fresh sentinel.
    parent = adapter._BridgeOptionalStub("pkg")
    child = adapter._BridgeOptionalStub("pkg.child")
    sys.modules["pkg.child"] = child
    try:
        assert parent.child is child
    finally:
        sys.modules.pop("pkg.child", None)


# ---------------------------------------------------------------------------
# _install_bridge_optional_stubs (force the "missing" path via importlib mock)
# ---------------------------------------------------------------------------
def test_install_bridge_optional_stubs_injects_and_wires(adapter, monkeypatch, sys_modules_guard):
    def _always_missing(name):
        raise ImportError(f"forced-missing: {name}")

    monkeypatch.setattr(adapter.importlib, "import_module", _always_missing)

    stubbed = adapter._install_bridge_optional_stubs()

    assert set(stubbed) == set(adapter._BRIDGE_OPTIONAL_PACKAGES)
    for pkg in adapter._BRIDGE_OPTIONAL_PACKAGES:
        assert isinstance(sys.modules.get(pkg), adapter._BridgeOptionalStub)
    # parent -> child attribute wiring for dotted entries
    for pkg in adapter._BRIDGE_OPTIONAL_PACKAGES:
        if "." in pkg:
            parent_name, child_name = pkg.rsplit(".", 1)
            parent = sys.modules.get(parent_name)
            if isinstance(parent, adapter._BridgeOptionalStub):
                assert getattr(parent, child_name) is sys.modules[pkg]


def test_install_bridge_optional_stubs_is_idempotent(adapter, monkeypatch, sys_modules_guard):
    monkeypatch.setattr(
        adapter.importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError(name)),
    )
    adapter._install_bridge_optional_stubs()
    # second call: everything already in sys.modules -> nothing new stubbed
    assert adapter._install_bridge_optional_stubs() == []


# ---------------------------------------------------------------------------
# _install_transformers_stub (transformers must be importable)
# ---------------------------------------------------------------------------
def test_install_transformers_stub_adds_placeholders_for_missing(adapter, monkeypatch):
    transformers = pytest.importorskip("transformers")

    # Append a synthetic always-missing class to the real list to drive the
    # "missing class" branch deterministically. Deleting a real class won't
    # work: transformers' lazy module re-caches it before the installer's
    # hasattr check, and newer transformers ship every class anyway.
    fake_name = "_PrimusFakeMissingTransformersClass_ForUnitTest"
    monkeypatch.setattr(
        adapter,
        "_TRANSFORMERS_PLACEHOLDER_CLASSES",
        adapter._TRANSFORMERS_PLACEHOLDER_CLASSES + ((fake_name, "models/fake/fake_bridge.py"),),
    )
    assert not hasattr(transformers, fake_name)
    try:
        stubbed = adapter._install_transformers_stub()
        assert fake_name in stubbed
        placeholder = getattr(transformers, fake_name)
        assert getattr(placeholder, "_primus_placeholder", False) is True
        with pytest.raises(RuntimeError, match="Primus placeholder"):
            placeholder()
    finally:
        # Remove every placeholder the call injected: our synthetic entry plus
        # any real classes that were genuinely missing in this environment.
        for cname, _ in adapter._TRANSFORMERS_PLACEHOLDER_CLASSES:
            obj = getattr(transformers, cname, None)
            if getattr(obj, "_primus_placeholder", False):
                delattr(transformers, cname)


def test_install_transformers_stub_skips_existing_classes(adapter):
    transformers = pytest.importorskip("transformers")

    name, _used_by = adapter._TRANSFORMERS_PLACEHOLDER_CLASSES[0]
    sentinel = type("RealClass", (), {})
    had_attr = hasattr(transformers, name)
    original = getattr(transformers, name, None)
    setattr(transformers, name, sentinel)
    try:
        stubbed = adapter._install_transformers_stub()
        assert name not in stubbed  # already present -> not overwritten
        assert getattr(transformers, name) is sentinel
    finally:
        for cname, _ in adapter._TRANSFORMERS_PLACEHOLDER_CLASSES:
            obj = getattr(transformers, cname, None)
            if getattr(obj, "_primus_placeholder", False):
                delattr(transformers, cname)
        if had_attr:
            setattr(transformers, name, original)
        elif hasattr(transformers, name):
            delattr(transformers, name)


# ---------------------------------------------------------------------------
# _install_modelopt_stub: force the "missing" branch (env-independent).
# The real modelopt[torch] is often half-installed on ROCm, so we drop any
# cached modelopt modules and make every `import modelopt...` fail, which is
# exactly the situation the stub exists to handle.
# ---------------------------------------------------------------------------
def test_install_modelopt_stub_injects_when_missing(adapter, monkeypatch, sys_modules_guard):
    import builtins

    real_import = builtins.__import__
    for key in [k for k in sys.modules if k == "modelopt" or k.startswith("modelopt.")]:
        monkeypatch.delitem(sys.modules, key, raising=False)

    def fake_import(name, *args, **kwargs):
        if name.startswith("modelopt"):
            raise ImportError("forced-missing modelopt for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert adapter._install_modelopt_stub() is True
    for path in ("modelopt", "modelopt.torch", "modelopt.torch.distill"):
        assert path in sys.modules

    stub = sys.modules["modelopt.torch.distill"]
    # dunder passthrough (must not mint sentinel; patch infra relies on this)
    with pytest.raises(AttributeError):
        stub.__some_missing_dunder__
    # normal attr mints a sentinel: isinstance False, call raises a guiding error
    sentinel_cls = stub.DistillationModel
    assert isinstance(object(), sentinel_cls) is False
    with pytest.raises(RuntimeError, match="nvidia-modelopt"):
        sentinel_cls()


def test_install_modelopt_stub_fills_partial_modelopt(adapter, monkeypatch, sys_modules_guard):
    # An importable but partial modelopt (e.g. an image's on-disk stub with only the
    # checkpoint functions) keeps its names and gains sentinels for the missing ones,
    # so Bridge's `class ModelOptDistillConfig(mtd_mcore.DistillationConfig)` imports.
    import types

    def adjust_fn(*_a, **_k):
        return None

    mods = {}
    for path in (
        "modelopt",
        "modelopt.torch",
        "modelopt.torch.distill",
        "modelopt.torch.distill.plugins",
        "modelopt.torch.distill.plugins.megatron",
        "modelopt.torch.opt",
        "modelopt.torch.opt.plugins",
    ):
        mods[path] = types.ModuleType(path)
        sys.modules[path] = mods[path]  # sys_modules_guard clears it again
        if "." in path:
            parent, child = path.rsplit(".", 1)
            setattr(mods[parent], child, mods[path])
    mods["modelopt.torch.distill.plugins.megatron"].get_tensor_shapes_adjust_fn_for_distillation = adjust_fn

    assert adapter._install_modelopt_stub() is False
    mcore = sys.modules["modelopt.torch.distill.plugins.megatron"]
    assert mcore is mods["modelopt.torch.distill.plugins.megatron"]
    assert mcore.get_tensor_shapes_adjust_fn_for_distillation is adjust_fn

    class Sub(mcore.DistillationConfig):  # subclassable at import time
        pass

    assert isinstance(object(), sys.modules["modelopt.torch.distill"].DistillationModel) is False
    with pytest.raises(RuntimeError, match="nvidia-modelopt"):
        Sub()


# ---------------------------------------------------------------------------
# detect_backend_version (AST parse of package_info.py; env-independent)
# ---------------------------------------------------------------------------
def test_detect_backend_version_parses_package_info(adapter, tmp_path, monkeypatch):
    pkg_info = tmp_path / "megatron" / "bridge" / "package_info.py"
    pkg_info.parent.mkdir(parents=True)
    pkg_info.write_text('__version__ = "9.9.9-test"\nfoo = 1\n')
    monkeypatch.syspath_prepend(str(tmp_path))

    a = adapter.MegatronBridgeAdapter()
    assert a.detect_backend_version() == "9.9.9-test"


# ---------------------------------------------------------------------------
# load_trainer_class (registry path + invalid stage; no trainer import)
# ---------------------------------------------------------------------------
def test_load_trainer_class_uses_registry(adapter, monkeypatch):
    sentinel = type("DummyTrainer", (), {})
    monkeypatch.setattr(
        adapter.BackendRegistry,
        "get_trainer_class",
        staticmethod(lambda framework, stage: sentinel),
    )
    a = adapter.MegatronBridgeAdapter()
    assert a.load_trainer_class("sft") is sentinel


def test_load_trainer_class_invalid_stage_raises(adapter, monkeypatch):
    def _miss(framework, stage):
        raise ValueError("not registered")

    monkeypatch.setattr(adapter.BackendRegistry, "get_trainer_class", staticmethod(_miss))
    a = adapter.MegatronBridgeAdapter()
    with pytest.raises(ValueError, match="Invalid stage"):
        a.load_trainer_class("not-a-real-stage")


# ---------------------------------------------------------------------------
# _install_nvrx_inprocess_stub: nvidia-resiliency-ext 0.7.1 removed the
# ``inprocess`` subpackage that Megatron-Bridge's pretrain.py imports. Each test
# builds a throwaway ``nvidia_resiliency_ext`` package under tmp_path so the
# result doesn't depend on which nvidia-resiliency-ext (if any) is installed.
# ---------------------------------------------------------------------------
def _nvrx_keys():
    return [k for k in sys.modules if k == "nvidia_resiliency_ext" or k.startswith("nvidia_resiliency_ext.")]


@pytest.fixture
def fake_nvrx(tmp_path, monkeypatch):
    """Factory that puts a throwaway ``nvidia_resiliency_ext`` package on sys.path."""
    import importlib

    for key in _nvrx_keys():
        monkeypatch.delitem(sys.modules, key)

    def _make(inprocess: str | None = None) -> None:
        """inprocess: None (removed), "ok", "broken" (raises on import) or "leftover" (no __init__.py)."""
        pkg = tmp_path / "nvidia_resiliency_ext"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        if inprocess is not None:
            (pkg / "inprocess").mkdir()
            init = {
                "ok": "class CallWrapper:\n    pass\n",
                "broken": "raise ImportError('real inprocess import error')\n",
            }.get(inprocess)
            if init is not None:
                (pkg / "inprocess" / "__init__.py").write_text(init)
            else:
                (pkg / "inprocess" / "__pycache__").mkdir()
        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()

    yield _make

    for key in _nvrx_keys():
        sys.modules.pop(key, None)


def test_install_nvrx_inprocess_stub_when_inprocess_removed(adapter, fake_nvrx):
    from typing import Optional

    fake_nvrx()

    assert adapter._install_nvrx_inprocess_stub() is True
    stub = sys.modules["nvidia_resiliency_ext.inprocess"]
    assert sys.modules["nvidia_resiliency_ext"].inprocess is stub

    # Bridge's module-level import resolves, and the sentinel works in the
    # annotations Bridge uses (Optional[CallWrapper] / CallWrapper | None).
    from nvidia_resiliency_ext.inprocess import CallWrapper

    assert isinstance(CallWrapper, type)
    assert Optional[CallWrapper] == (CallWrapper | None)
    with pytest.raises(RuntimeError, match="0.7.1"):
        CallWrapper()

    # Anything else (i.e. actually enabling in-process restart) fails with the
    # explanation; hasattr() stays False and dunders pass through.
    with pytest.raises(AttributeError, match="removed in-process restart"):
        stub.Wrapper
    assert hasattr(stub, "Wrapper") is False
    with pytest.raises(AttributeError):
        stub.__some_missing_dunder__

    # find_spec() on the stub returns its spec instead of raising ValueError
    import importlib.util

    assert importlib.util.find_spec("nvidia_resiliency_ext.inprocess") is not None

    # second call: already in sys.modules -> no-op
    assert adapter._install_nvrx_inprocess_stub() is False


def test_install_nvrx_inprocess_stub_noop_when_inprocess_present(adapter, fake_nvrx):
    fake_nvrx("ok")

    assert adapter._install_nvrx_inprocess_stub() is False
    # left alone, and not imported eagerly
    assert "nvidia_resiliency_ext.inprocess" not in sys.modules
    from nvidia_resiliency_ext.inprocess import CallWrapper

    assert CallWrapper is not adapter._NvrxCallWrapperSentinel


def test_install_nvrx_inprocess_stub_does_not_mask_broken_inprocess(adapter, fake_nvrx):
    fake_nvrx("broken")

    assert adapter._install_nvrx_inprocess_stub() is False
    # the real import error surfaces instead of the 0.7.1 removal message
    with pytest.raises(ImportError, match="real inprocess import error"):
        import nvidia_resiliency_ext.inprocess  # noqa: F401


def test_install_nvrx_inprocess_stub_when_only_leftover_dir(adapter, fake_nvrx):
    # an inprocess/ dir with no __init__.py (stale __pycache__) is a namespace
    # package to find_spec(), but CallWrapper isn't there: treat it as removed
    fake_nvrx("leftover")

    assert adapter._install_nvrx_inprocess_stub() is True
    from nvidia_resiliency_ext.inprocess import CallWrapper

    assert CallWrapper is adapter._NvrxCallWrapperSentinel


def test_install_nvrx_inprocess_stub_noop_when_package_missing(adapter, fake_nvrx, monkeypatch):
    # sys.modules[name] = None makes ``import name`` raise ImportError
    monkeypatch.setitem(sys.modules, "nvidia_resiliency_ext", None)

    assert adapter._install_nvrx_inprocess_stub() is False
    assert "nvidia_resiliency_ext.inprocess" not in sys.modules
