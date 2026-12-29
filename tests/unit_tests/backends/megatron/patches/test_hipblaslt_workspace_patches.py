# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
A malformed PRIMUS_TE_GEMM_WORKSPACE_MIB has to be reported, not dropped.

The patch leaves TE's workspace alone for an invalid value, and a run that
needed the larger workspace then fails later inside hipBLASLt, far from the
setting that caused it.
"""

import functools
import re
import types

import pytest

from primus.backends.megatron.patches.te_patches import (
    hipblaslt_workspace_patches as patches,
)


@pytest.fixture(autouse=True)
def _fresh_failure_log(monkeypatch):
    """Each test starts with no import failure logged yet (they are logged once per process)."""
    monkeypatch.setattr(patches, "_LOGGED_FAILURES", set())


@pytest.fixture(autouse=True)
def _no_other_loaded_te(monkeypatch):
    """Only the modules a test builds are resized: the real TE modules an image may have imported
    are not seen as the other workspace modules."""
    monkeypatch.setattr(patches, "_loaded_module", lambda name: None)


@pytest.fixture
def warnings(monkeypatch):
    # a fresh once-per-value record per test
    seen = []
    monkeypatch.setattr(patches, "warning_rank_0", lambda msg, *a, **k: seen.append(msg))
    return seen


def test_unset_is_silent(monkeypatch, warnings):
    monkeypatch.delenv(patches.ENV_VAR, raising=False)

    assert patches.requested_workspace_mib() is None
    assert warnings == []


def test_a_whole_number_of_mib_is_used(monkeypatch, warnings):
    monkeypatch.setenv(patches.ENV_VAR, " 128 ")

    assert patches.requested_workspace_mib() == 128
    assert warnings == []


@pytest.mark.parametrize("raw", ["128MiB", "1.5", "0", "-64"])
def test_a_malformed_value_warns_and_is_ignored(monkeypatch, warnings, raw):
    monkeypatch.setenv(patches.ENV_VAR, raw)

    assert patches.requested_workspace_mib() is None
    assert len(warnings) == 1
    assert repr(raw) in warnings[0]
    # read again (another patch in the same phase): ignored again, not warned twice
    assert patches.requested_workspace_mib() is None
    assert len(warnings) == 1


@pytest.mark.parametrize("raw,want", [("+512", 512), ("1_000", 1000)])
def test_int_spellings_are_accepted_as_before(monkeypatch, warnings, raw, want):
    """The variable is read with int(), unchanged for every model that sets it."""
    monkeypatch.setenv(patches.ENV_VAR, raw)
    assert patches.requested_workspace_mib() == want
    assert warnings == []


MIB = 1024 * 1024


def _resolver(monkeypatch, modules):
    """Make ``patches._import_module`` see only ``modules`` ({name: module or exception}); every
    other name is absent (ModuleNotFoundError naming it), so the real TE of an image is never
    touched."""

    def fake(name):
        found = modules.get(name)
        if found is None:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        if isinstance(found, BaseException):
            raise found
        return found

    monkeypatch.setattr(patches, "_import_module", fake)
    return modules


@pytest.fixture
def te_gemm(monkeypatch):
    """A stand-in for TE's gemm module: the size getter and the memoized workspace."""
    module = types.ModuleType("transformer_engine.pytorch.cpp_extensions.gemm")
    module.get_cublas_workspace_size_bytes = lambda: 64 * MIB

    @functools.lru_cache(maxsize=None)
    def get_cublas_workspace():
        return module.get_cublas_workspace_size_bytes()

    module.get_cublas_workspace = get_cublas_workspace
    _resolver(monkeypatch, {"transformer_engine.pytorch.cpp_extensions.gemm": module})
    monkeypatch.setattr(patches, "log_rank_0", lambda *a, **k: None)
    return module


def test_the_requested_size_reaches_every_gemm(monkeypatch, te_gemm):
    monkeypatch.setenv(patches.ENV_VAR, "128")
    assert te_gemm.get_cublas_workspace() == 64 * MIB

    assert patches._needs_te_gemm_workspace_patch(None)
    patches.patch_te_gemm_workspace_size(None)

    assert te_gemm.get_cublas_workspace_size_bytes() == 128 * MIB
    assert te_gemm.get_cublas_workspace() == 128 * MIB, "the memoized 64 MiB workspace was kept"


def test_a_larger_workspace_is_not_shrunk(monkeypatch, te_gemm):
    """GLM-5's own patch enlarges it to 512 MiB through a different variable."""
    te_gemm.get_cublas_workspace_size_bytes = lambda: 512 * MIB
    monkeypatch.setenv(patches.ENV_VAR, "128")

    patches.patch_te_gemm_workspace_size(None)

    assert te_gemm.get_cublas_workspace_size_bytes() == 512 * MIB


def test_unset_leaves_te_alone(monkeypatch, te_gemm):
    monkeypatch.delenv(patches.ENV_VAR, raising=False)

    assert not patches._needs_te_gemm_workspace_patch(None)


def _fail_te_gemm_import(monkeypatch, exc):
    """Make the import of every TE module that could hold the workspace getter raise ``exc``."""
    _resolver(monkeypatch, {name: exc for name in patches.TE_WORKSPACE_MODULES})


@pytest.mark.parametrize(
    "name",
    [
        "transformer_engine",
        "transformer_engine.pytorch",
        "transformer_engine.pytorch.cpp_extensions",
        "transformer_engine.pytorch.cpp_extensions.gemm",
        "transformer_engine.pytorch.module",
        "transformer_engine.pytorch.module.base",
    ],
)
def test_no_te_gemm_module_warns_and_skips(monkeypatch, warnings, name):
    """No TE GEMM module to resize (TE not installed, a JAX- or core-only build, no
    cpp_extensions.gemm): an explicit request is skipped with a warning,
    never silently, and the patch is not selected."""
    monkeypatch.setenv(patches.ENV_VAR, "128")
    _fail_te_gemm_import(monkeypatch, ModuleNotFoundError(f"No module named '{name}'", name=name))

    # the condition warns once and does not select the patch (it is not reported as applied)
    assert not patches._needs_te_gemm_workspace_patch(None)
    assert len(warnings) == 1 and "no Transformer Engine module has the GEMM workspace API" in warnings[0]


def test_te_package_without_gemm_submodule_is_absent_not_broken(monkeypatch, warnings):
    """A TE package without cpp_extensions.gemm raises a plain ImportError naming the parent
    package: reported as no TE GEMM module, not as a broken install."""
    monkeypatch.setenv(patches.ENV_VAR, "128")
    exc = ImportError(
        "cannot import name 'gemm' from 'transformer_engine.pytorch.cpp_extensions'",
        name="transformer_engine.pytorch.cpp_extensions",
    )
    _fail_te_gemm_import(monkeypatch, exc)

    patches.patch_te_gemm_workspace_size(None)
    assert len(warnings) == 1 and "no Transformer Engine module has the GEMM workspace API" in warnings[0]
    assert "Traceback" not in warnings[0] and "HIPBLASLT Error: 6" in warnings[0]


def test_enlarge_is_callable_without_the_variable(monkeypatch, te_gemm):
    """A model patch enlarges the workspace in process, without writing the variable: no
    environment write happens, and the variable still reads as unset afterwards."""
    import os

    monkeypatch.delenv(patches.ENV_VAR, raising=False)
    writes = []
    monkeypatch.setattr(os, "putenv", lambda *a: writes.append(a))
    real_setitem = type(os.environ).__setitem__
    monkeypatch.setattr(
        type(os.environ), "__setitem__", lambda self, k, v: (writes.append((k, v)), real_setitem(self, k, v))
    )
    assert te_gemm.get_cublas_workspace() == 64 * MIB  # fill the memoized workspace first
    patches.enlarge_te_gemm_workspace(te_gemm, 512, "a model default")

    assert te_gemm.get_cublas_workspace() == 512 * MIB
    assert writes == []
    assert patches.requested_workspace_mib(warn=False) is None


@pytest.mark.parametrize("mib", [None, 0, -5, 1.5, True, "512"])
def test_enlarge_warns_and_skips_a_bad_size(te_gemm, warnings, mib):
    """Never raises: a bad size warns and changes nothing."""
    getter = te_gemm.get_cublas_workspace_size_bytes
    patches.enlarge_te_gemm_workspace(te_gemm, mib, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes is getter
    assert len(warnings) == 1 and "positive whole number" in warnings[0]


@pytest.mark.parametrize(
    "name,named",
    [
        # the warning names exactly what is missing (not a substring of the size getter's name)
        ("get_cublas_workspace_size_bytes", r"has no get_cublas_workspace_size_bytes \("),
        ("get_cublas_workspace", r"has no get_cublas_workspace or get_workspace \("),
    ],
)
def test_enlarge_warns_and_skips_a_module_without_the_workspace_api(te_gemm, warnings, name, named):
    """The action checks the same attributes as the gate (te_gemm_module) and warns, never raises."""
    delattr(te_gemm, name)
    getter = getattr(te_gemm, "get_cublas_workspace_size_bytes", None)
    patches.enlarge_te_gemm_workspace(te_gemm, 512, "a test")
    assert getattr(te_gemm, "get_cublas_workspace_size_bytes", None) is getter
    assert len(warnings) == 1 and "not TE's GEMM module" in warnings[0] and re.search(named, warnings[0])


def test_base_patch_with_size_getter_but_no_workspace_cache_warns(monkeypatch, te_gemm, warnings):
    """A TE with the size getter but no get_cublas_workspace: the base patch warns and skips."""
    del te_gemm.get_cublas_workspace
    getter = te_gemm.get_cublas_workspace_size_bytes
    monkeypatch.setenv(patches.ENV_VAR, "128")
    patches.patch_te_gemm_workspace_size(None)
    assert te_gemm.get_cublas_workspace_size_bytes is getter
    # names the missing cached getter, not the size getter that is present
    assert len(warnings) == 1 and re.search(
        r"get_cublas_workspace(?!_size_bytes) or get_workspace", warnings[0]
    )


def test_te_without_the_size_getter_warns(monkeypatch, te_gemm, warnings):
    del te_gemm.get_cublas_workspace_size_bytes
    workspace = te_gemm.get_cublas_workspace
    monkeypatch.setenv(patches.ENV_VAR, "128")

    patches.patch_te_gemm_workspace_size(None)
    assert len(warnings) == 1 and "get_cublas_workspace_size_bytes" in warnings[0]
    # nothing installed or cleared: no getter added, the memoized workspace function untouched
    assert not hasattr(te_gemm, "get_cublas_workspace_size_bytes")
    assert te_gemm.get_cublas_workspace is workspace


@pytest.mark.parametrize(
    "exc,match",
    [
        # TE's Python package is there but its compiled extension is not (a broken install)
        (
            ModuleNotFoundError(
                "No module named 'transformer_engine_torch'", name="transformer_engine_torch"
            ),
            "transformer_engine_torch",
        ),
        (ModuleNotFoundError("No module named 'some_dep'", name="some_dep"), "some_dep"),
        (ImportError("libtransformer_engine.so: undefined symbol: foo"), "undefined symbol"),
        # import failures of other types (a .so load, a version / arch check)
        (OSError("libcudart.so: cannot open shared object file"), "cannot open shared object"),
        (RuntimeError("TE requires a newer PyTorch"), "newer PyTorch"),
        (AssertionError("unsupported arch"), "unsupported arch"),
    ],
)
def test_a_broken_te_install_is_logged_and_skipped(monkeypatch, warnings, exc, match):
    """Any other import failure (a broken install): the patch does not raise, changes nothing, and
    logs the failure once with its traceback instead of skipping silently."""
    monkeypatch.setenv(patches.ENV_VAR, "128")
    _fail_te_gemm_import(monkeypatch, exc)

    patches.patch_te_gemm_workspace_size(None)
    assert len(warnings) == 1 and "fails to import" in warnings[0]
    assert match in warnings[0] and "Traceback" in warnings[0]


def test_a_broken_te_install_does_not_stop_the_patch_phase(monkeypatch, warnings):
    """Through run_patches: the patch is not selected (not reported as applied), one warning
    names the failure, and the phase goes on."""
    from collections import defaultdict

    from primus.core.patches import patch_runner
    from primus.core.patches.patch_registry import PatchRegistry

    # an isolated registry holding only this patch (other tests clear the global one)
    monkeypatch.setattr(PatchRegistry, "_patches_by_backend_phase", defaultdict(lambda: defaultdict(list)))
    monkeypatch.setattr(PatchRegistry, "_all_patches", [])
    # the module's own @register_patch, run again into the isolated registry by a fresh import of
    # the module file (the id, phase and condition are the production ones)
    import importlib.util

    spec = importlib.util.spec_from_file_location("_hipblaslt_ws_fresh", patches.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    entry = PatchRegistry.get(patches.BASE_PATCH_ID)
    assert entry.phase == "before_train" and entry.backend == "megatron"
    assert entry.condition is fresh._needs_te_gemm_workspace_patch
    monkeypatch.setattr(fresh, "warning_rank_0", lambda msg, *a, **k: warnings.append(msg))
    monkeypatch.setattr(fresh, "_import_module", patches._import_module)
    monkeypatch.setenv(patches.ENV_VAR, "128")
    _fail_te_gemm_import(monkeypatch, ImportError("libtransformer_engine.so: undefined symbol: foo"))
    monkeypatch.setattr(fresh, "_import_module", patches._import_module)
    monkeypatch.setattr(patch_runner, "log_rank_0", lambda *a, **k: None)

    applied = patch_runner.run_patches(
        backend="megatron",
        phase="before_train",
        enabled_ids=["megatron.te.hipblaslt_gemm_workspace"],
    )

    assert applied == 0  # the condition skipped it; nothing raised
    assert sum("undefined symbol" in w for w in warnings) == 1


def _unreadable_size(te_gemm):
    def broken():
        raise RuntimeError("no device")

    te_gemm.get_cublas_workspace_size_bytes = broken
    return broken


def test_unreadable_size_installs_the_request(monkeypatch, te_gemm):
    """When the current size cannot be read, the request is installed and logged as
    'unknown -> N MiB'."""
    logged = []
    monkeypatch.setattr(patches, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    assert te_gemm.get_cublas_workspace() == 64 * MIB  # fill the memoized workspace first
    _unreadable_size(te_gemm)
    patches.enlarge_te_gemm_workspace(te_gemm, 128, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes() == 128 * MIB
    assert te_gemm.get_cublas_workspace() == 128 * MIB
    assert "unknown -> 128 MiB" in logged[-1]


def test_a_numpy_int_size_is_a_known_size(te_gemm, warnings):
    """A getter returning a numpy integer (e.g. a replacement getter) is a known
    size: compared, not treated as unknown."""
    np = pytest.importorskip("numpy")
    te_gemm.get_cublas_workspace_size_bytes = lambda: np.int64(512 * MIB)
    patches.enlarge_te_gemm_workspace(te_gemm, 128, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes() == 512 * MIB
    assert warnings == []


@pytest.mark.parametrize("mib", [64, 128, 512])
def test_unreadable_size_installs_a_request_at_or_above_te_default_with_a_warning(te_gemm, warnings, mib):
    """With the size unknown and nothing held, a request of at least TE's default is installed, with
    one warning that the size cannot be read."""
    _unreadable_size(te_gemm)
    patches.enlarge_te_gemm_workspace(te_gemm, mib, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes() == mib * MIB
    assert len(warnings) == 1 and "cannot be read" in warnings[0]


@pytest.mark.parametrize("mib", [4, 32, 63])
def test_unreadable_size_never_installs_below_te_default(te_gemm, warnings, mib):
    """With the size unknown and nothing held, a request below TE's default is not applied: it could
    shrink the workspace and cause 'HIPBLASLT Error: 6' (review on #1802)."""
    _unreadable_size(te_gemm)
    getter = te_gemm.get_cublas_workspace_size_bytes
    patches.enlarge_te_gemm_workspace(te_gemm, mib, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes is getter
    assert len(warnings) == 1 and "not resized" in warnings[0] and str(patches._TE_DEFAULT_MIB) in warnings[0]


def test_every_te_module_ends_at_one_size(monkeypatch, warnings):
    """Two TE modules at different sizes both end at the largest of the request and their sizes (review on
    #1802: before, a module already above the request kept its size and the other got only the request)."""
    a = types.ModuleType("transformer_engine.pytorch.cpp_extensions.gemm")
    b = types.ModuleType("transformer_engine.pytorch.module.base")
    for m, size in ((a, 1024), (b, 64)):
        m.get_cublas_workspace_size_bytes = (lambda s: lambda: s * MIB)(size)
        m.get_cublas_workspace = functools.lru_cache(maxsize=None)(
            lambda m=m: m.get_cublas_workspace_size_bytes()
        )
    monkeypatch.setattr(patches, "_loaded_module", lambda name: {a.__name__: a, b.__name__: b}.get(name))
    monkeypatch.setattr(patches, "log_rank_0", lambda *x, **k: None)
    patches.enlarge_te_gemm_workspace(a, 512, "a test")
    assert (
        a.get_cublas_workspace_size_bytes() == 1024 * MIB
        and b.get_cublas_workspace_size_bytes() == 1024 * MIB
    )


def test_log_lines_carry_the_patch_id(monkeypatch, te_gemm):
    """Resize lines are tagged [Patch:<id>] of the patch that asks (the base one by default)."""
    logged = []
    monkeypatch.setattr(patches, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    patches.enlarge_te_gemm_workspace(te_gemm, 128, "a test")
    # a larger request, so the second call resizes too (not the 'already ... left as is' line)
    patches.enlarge_te_gemm_workspace(te_gemm, 256, "a test", "megatron.some_model.ws")
    assert logged[0].startswith("[Patch:megatron.te.hipblaslt_gemm_workspace]") and "-> 128 MiB" in logged[0]
    assert logged[1].startswith("[Patch:megatron.some_model.ws]") and "128 MiB -> 256 MiB" in logged[1]


@pytest.mark.parametrize("now", [None, "abc"])
def test_patch_body_with_the_variable_gone_warns_and_keeps_the_size(monkeypatch, te_gemm, warnings, now):
    """The condition held, then the variable was unset or made invalid before the body ran: one
    warning, no resize."""
    if now is None:
        monkeypatch.delenv(patches.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(patches.ENV_VAR, now)
    patches.patch_te_gemm_workspace_size(None)
    assert te_gemm.get_cublas_workspace_size_bytes() == 64 * MIB
    assert len(warnings) == 1 and "unset or invalid now" in warnings[0], warnings


def test_the_real_te_has_a_module_with_the_api_the_patch_replaces():
    """On an image with Transformer Engine: one of the modules the patch searches
    (cpp_extensions.gemm, or module.base on TE 2.8) has the workspace API.
    Skipped without TE."""
    pytest.importorskip("transformer_engine.pytorch")
    module = patches.te_gemm_module("a test")
    assert module is not None and module.__name__ in patches.TE_WORKSPACE_MODULES
    assert callable(module.get_cublas_workspace_size_bytes)


def test_the_real_te_hands_out_a_workspace_of_the_new_size(monkeypatch):
    """On a GPU image with Transformer Engine: after the resize, the workspace TE itself hands out
    (``get_workspace`` / ``get_cublas_workspace``) has the new size, on whichever module holds it
    (cpp_extensions.gemm, or module.base on TE 2.8). The module's getter, held workspace and caches are
    restored afterwards. Skipped without TE or a GPU (review on #1802)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformer_engine.pytorch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    monkeypatch.setattr(patches, "_loaded_module", lambda name: None)
    module = patches.te_gemm_module("a test")
    get = getattr(module, "get_workspace", None) or getattr(module, "get_cublas_workspace", None)
    if get is None:
        pytest.skip(f"{module.__name__} hands out no single workspace")
    monkeypatch.setattr(module, "get_cublas_workspace_size_bytes", module.get_cublas_workspace_size_bytes)
    if hasattr(module, "_cublas_workspace"):
        monkeypatch.setattr(module, "_cublas_workspace", getattr(module, "_cublas_workspace"))
    target = module.get_cublas_workspace_size_bytes() // MIB + 64
    patches.enlarge_te_gemm_workspace(module, target, "a test")
    try:
        import inspect

        params = inspect.signature(get).parameters
        # TE 2.21: get_cublas_workspace(device, ub, grouped_gemm); older TE: get_workspace()
        ws = get(torch.cuda.current_device(), False, False) if len(params) >= 3 else get()
        held = ws[0] if isinstance(ws, (list, tuple)) else ws
        assert held.numel() * held.element_size() >= target * MIB
    finally:
        for f in (get, getattr(module, "get_cublas_workspace_size_bytes", None)):
            if hasattr(f, "cache_clear"):
                f.cache_clear()


def test_te_module_base_holds_the_api(monkeypatch, warnings):
    """A TE whose cpp_extensions.gemm has no workspace getter but whose
    module.base has get_cublas_workspace_size_bytes / get_workspace (TE 2.8): the patch finds and
    enlarges it there; the held smaller workspace is dropped so it is allocated again."""
    torch = pytest.importorskip("torch")
    gemm = types.ModuleType("transformer_engine.pytorch.cpp_extensions.gemm")
    base = types.ModuleType("transformer_engine.pytorch.module.base")
    base.get_cublas_workspace_size_bytes = lambda: 64 * MIB
    base._cublas_workspace = None

    def get_workspace():
        if base._cublas_workspace is None:
            base._cublas_workspace = torch.empty(base.get_cublas_workspace_size_bytes(), dtype=torch.uint8)
        return base._cublas_workspace

    base.get_workspace = get_workspace
    _resolver(
        monkeypatch,
        {
            "transformer_engine.pytorch.cpp_extensions.gemm": gemm,
            "transformer_engine.pytorch.module.base": base,
        },
    )
    logged = []
    monkeypatch.setattr(patches, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    get_workspace()  # a 64 MiB workspace is held
    # GroupedLinear's per-stream workspaces (TE 2.8 module.base), already allocated at 64 MiB
    streams = [torch.empty(64 * MIB, dtype=torch.uint8)] * 4
    base._multi_stream_cublas_workspace = streams
    assert patches.te_gemm_module("a test") is base
    patches.enlarge_te_gemm_workspace(base, 128, "a test")
    assert base.get_cublas_workspace_size_bytes() == 128 * MIB
    assert base._cublas_workspace is None  # dropped: allocated again with the new size
    # the multi-stream list is emptied in place, so the grouped GEMMs reallocate
    assert base._multi_stream_cublas_workspace is streams and streams == []
    assert warnings == [] and "64 MiB -> 128 MiB" in logged[-1]
    # per-stream workspaces already at least the new size are kept as they are
    big = [torch.empty(256 * MIB, dtype=torch.uint8) for _ in range(2)]
    kept = list(big)
    base._multi_stream_cublas_workspace = big
    patches.enlarge_te_gemm_workspace(base, 256, "a test")
    assert (
        base._multi_stream_cublas_workspace is big
        and all(a is b for a, b in zip(big, kept))
        and len(big) == 2
    )


def _ub_module(torch, getter, held, ub):
    base = types.ModuleType("transformer_engine.pytorch.module.base")
    base.get_cublas_workspace_size_bytes = getter
    base.get_workspace = lambda: base._cublas_workspace
    base._cublas_workspace = held
    base._NUM_MAX_UB_STREAMS = 3
    base._ub_communicators = {"qkv_fprop": object()} if ub else None
    return base


def _size_getter_raising():
    raise RuntimeError("no size")


def test_failed_drop_restores_getter_and_held_userbuffer_workspace(warnings):
    """A failure after the userbuffers' copies were re-allocated (here a getter's cache_clear
    raises) puts back both the size getter and the held workspace, so they agree on the size."""
    torch = pytest.importorskip("torch")
    held = torch.empty(1 * MIB, dtype=torch.uint8).repeat(3)
    getter = lambda: 1 * MIB  # noqa: E731
    base = _ub_module(torch, getter, held, ub=True)

    def broken():
        return None

    def raise_clear():
        raise RuntimeError("cache_clear failed")

    broken.cache_clear = raise_clear
    base.get_cublas_workspace = broken
    patches.enlarge_te_gemm_workspace(base, 4, "a test")
    assert base.get_cublas_workspace_size_bytes is getter
    assert base._cublas_workspace is held
    assert any("held workspace are restored" in w for w in warnings), warnings


@pytest.mark.parametrize("readable", [True, False], ids=["readable", "unreadable"])
def test_userbuffer_workspace_with_an_unknown_repeat_count_is_kept(warnings, monkeypatch, readable):
    """Userbuffers active but no readable _NUM_MAX_UB_STREAMS (a renamed TE constant): the repeated
    workspace and the size getter are left as they are (TE would rebuild only one copy, and a new
    getter would over-report the per-stream workspace), with a readable or an unreadable size
    getter; one warning names the repeat count and no 'left as is' success line is logged."""
    torch = pytest.importorskip("torch")
    logged = []
    monkeypatch.setattr(patches, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    held = torch.empty(4 * MIB, dtype=torch.uint8).repeat(3)
    getter = (lambda: 4 * MIB) if readable else _size_getter_raising  # noqa: E731
    base = _ub_module(torch, getter, held, ub=True)
    del base._NUM_MAX_UB_STREAMS
    patches.enlarge_te_gemm_workspace(base, 8, "a test")
    assert base._cublas_workspace is held
    assert base.get_cublas_workspace_size_bytes is getter
    assert not any("left as is" in m for m in logged), logged
    assert len(warnings) == 1 and "repeat count" in warnings[0], warnings


@pytest.mark.parametrize("readable", [True, False], ids=["readable", "unreadable"])
def test_userbuffer_repeated_workspace_is_enlarged_not_dropped(monkeypatch, readable):
    """With userbuffers initialised (TE's _ub_communicators set), the single workspace is TE's
    repeated one (_NUM_MAX_UB_STREAMS copies) and is never built again: the resize keeps the
    copies at the new size instead of dropping it to one, whether or not the current size can be
    read (with an unreadable getter, the held workspace gives the current size, and the log says so)."""
    torch = pytest.importorskip("torch")
    logged = []
    monkeypatch.setattr(patches, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    held = torch.empty(4 * MIB, dtype=torch.uint8).repeat(3)
    getter = (lambda: 4 * MIB) if readable else _size_getter_raising
    base = _ub_module(torch, getter, held, ub=True)
    patches.enlarge_te_gemm_workspace(base, 8, "a test")
    assert base._cublas_workspace.numel() == 3 * 8 * MIB and base._cublas_workspace.dtype == torch.uint8
    unreadable_lines = [m for m in logged if "size getter unreadable (RuntimeError: no size)" in m]
    assert len(unreadable_lines) == (0 if readable else 1), logged


def test_a_failed_reallocation_restores_the_getter(warnings):
    """An allocation failure while the userbuffers' workspace is replaced (e.g. out of memory)
    does not escape the patch: the old size getter is put back and a warning says so."""
    torch = pytest.importorskip("torch")

    class Held:
        def numel(self):
            return 3 * 4 * MIB

        def element_size(self):
            return 1

        def new_empty(self, *a, **k):
            raise RuntimeError("HIP out of memory")

    getter = lambda: 4 * MIB  # noqa: E731
    base = _ub_module(torch, getter, Held(), ub=True)
    cleared = []
    memo = lambda: None  # noqa: E731 - a memoized workspace getter
    memo.cache_clear = lambda: cleared.append(True)
    base.get_multi_stream_cublas_workspace = memo
    patches.enlarge_te_gemm_workspace(base, 512, "a test")
    assert base.get_cublas_workspace_size_bytes is getter
    # the failed allocation comes before any memoized workspace is dropped
    assert cleared == []
    assert len(warnings) == 1 and "HIP out of memory" in warnings[0]


def test_unreadable_size_uses_the_held_workspace_and_does_not_shrink(warnings):
    """An unreadable getter with a 64 MiB workspace held: a 16 MiB request is not a resize (the
    held size is the current size), a 128 MiB one enlarges it."""
    torch = pytest.importorskip("torch")

    def unreadable():
        raise RuntimeError("no size")

    held = torch.empty(64 * MIB, dtype=torch.uint8)
    base = _ub_module(torch, unreadable, held, ub=False)
    patches.enlarge_te_gemm_workspace(base, 16, "a test")
    assert base._cublas_workspace is held and base.get_cublas_workspace_size_bytes is unreadable
    patches.enlarge_te_gemm_workspace(base, 128, "a test")
    assert base._cublas_workspace is None and base.get_cublas_workspace_size_bytes() == 128 * MIB


def test_a_larger_held_workspace_without_userbuffers_is_dropped_not_repeated():
    """No userbuffers: a held workspace whose size is a multiple of the getter's is not taken for
    a repeated one; one smaller than the request is dropped and allocated again at its size."""
    torch = pytest.importorskip("torch")
    base = _ub_module(torch, lambda: 4 * MIB, torch.empty(8 * MIB, dtype=torch.uint8), ub=False)
    patches.enlarge_te_gemm_workspace(base, 16, "a test")
    assert base._cublas_workspace is None


def test_a_resize_that_does_not_take_effect_warns(monkeypatch, te_gemm, warnings):
    """The new size is read back; a getter that cannot be replaced (here a module
    whose attribute assignment is ignored) gives a warning, not the success line."""
    logged = []
    monkeypatch.setattr(patches, "log_rank_0", lambda msg, *a, **k: logged.append(msg))

    class Sticky(types.ModuleType):
        def __setattr__(self, name, value):
            if name != "get_cublas_workspace_size_bytes":
                super().__setattr__(name, value)

    sticky = Sticky("sticky")
    object.__setattr__(sticky, "get_cublas_workspace_size_bytes", lambda: 64 * MIB)
    sticky.get_cublas_workspace = te_gemm.get_cublas_workspace
    held, streams = object(), [object(), object()]
    sticky._cublas_workspace = held
    sticky._multi_stream_cublas_workspace = list(streams)
    patches.enlarge_te_gemm_workspace(sticky, 128, "a test")
    assert len(warnings) == 1 and "did not take effect" in warnings[0]
    assert logged == []
    # read back before the drop: the allocated workspaces are left as they are
    assert sticky._cublas_workspace is held and sticky._multi_stream_cublas_workspace == streams


def test_enlarge_warns_when_the_workspace_cache_cannot_be_cleared(te_gemm, warnings):
    """A get_cublas_workspace without cache_clear: the size getter is replaced, and a warning (not
    the success line) says an already-allocated workspace keeps its size."""
    te_gemm.get_cublas_workspace = lambda: 64 * MIB  # not memoized: no cache_clear
    logged = []
    import primus.backends.megatron.patches.te_patches.hipblaslt_workspace_patches as m

    m_log = m.log_rank_0
    m.log_rank_0 = lambda msg, *a, **k: logged.append(msg)
    try:
        patches.enlarge_te_gemm_workspace(te_gemm, 128, "a test")
    finally:
        m.log_rank_0 = m_log
    assert te_gemm.get_cublas_workspace_size_bytes() == 128 * MIB
    assert len(warnings) == 1 and "no cache_clear" in warnings[0] and "new workspaces only" in warnings[0]
    assert logged == []


@pytest.mark.parametrize("value", ["64", 64.0, None])
def test_a_getter_returning_no_byte_count_is_an_unknown_size(te_gemm, warnings, value):
    """A replacement getter returning a str / float / None is an unknown size (installed with
    the warning, as when the getter raises), never compared or divided."""
    te_gemm.get_cublas_workspace_size_bytes = lambda: value
    patches.enlarge_te_gemm_workspace(te_gemm, 128, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes() == 128 * MIB
    assert len(warnings) == 1 and "cannot be read" in warnings[0]


def test_a_missing_te_symbol_is_broken_not_absent(monkeypatch, warnings):
    """``cannot import name`` of a function inside TE (an API rename, a partial build) names a TE
    module as the source, but the module is there: a broken TE, logged with its traceback."""
    monkeypatch.setenv(patches.ENV_VAR, "128")
    exc = ImportError(
        "cannot import name 'general_gemm' from 'transformer_engine.pytorch.cpp_extensions.gemm'",
        name="transformer_engine.pytorch.cpp_extensions.gemm",
    )
    _fail_te_gemm_import(monkeypatch, exc)

    assert not patches._needs_te_gemm_workspace_patch(None)
    assert len(warnings) == 1 and "fails to import" in warnings[0]
    assert "Traceback" in warnings[0] and "general_gemm" in warnings[0]


def test_a_broken_first_module_is_warned_when_the_second_is_used(monkeypatch, warnings):
    """cpp_extensions.gemm fails for another reason than being absent, module.base has the API:
    module.base is used, and the failure of the first is still logged with its traceback."""
    base = types.ModuleType("transformer_engine.pytorch.module.base")
    base.get_cublas_workspace_size_bytes = lambda: 64 * MIB
    base.get_workspace = lambda: None
    _resolver(
        monkeypatch,
        {
            "transformer_engine.pytorch.cpp_extensions.gemm": RuntimeError("TE requires a newer PyTorch"),
            "transformer_engine.pytorch.module.base": base,
        },
    )
    assert patches.te_gemm_module("PRIMUS_TE_GEMM_WORKSPACE_MIB=128") is base
    assert len(warnings) == 1 and "newer PyTorch" in warnings[0] and "Traceback" in warnings[0]


def test_a_resize_read_back_wrong_restores_the_getter(te_gemm, warnings):
    """A getter that is replaced but reads back another size (a wrapper that rounds or clamps):
    the old getter is put back, so the module never holds a getter the warning says did not work."""
    old = te_gemm.get_cublas_workspace_size_bytes

    class Clamping(types.ModuleType):
        def __setattr__(self, name, value):
            if name == "get_cublas_workspace_size_bytes" and value is not old:
                value = lambda: 96 * MIB  # noqa: E731 - a getter that does not give the request
            super().__setattr__(name, value)

    m = Clamping("clamping")
    m.get_cublas_workspace_size_bytes = old
    m.get_cublas_workspace = te_gemm.get_cublas_workspace
    patches.enlarge_te_gemm_workspace(m, 128, "a test")
    assert len(warnings) == 1 and "did not take effect" in warnings[0] and "restored" in warnings[0]
    assert m.get_cublas_workspace_size_bytes is old


def test_a_broken_te_traceback_is_logged_once_for_condition_and_body(monkeypatch, warnings):
    """The condition and the patch body both look up TE's module: one traceback, not two."""
    monkeypatch.setenv(patches.ENV_VAR, "128")
    _fail_te_gemm_import(monkeypatch, RuntimeError("TE requires a newer PyTorch"))
    assert not patches._needs_te_gemm_workspace_patch(None)
    patches.patch_te_gemm_workspace_size(None)
    assert len(warnings) == 1 and "Traceback" in warnings[0]


def test_every_loaded_workspace_module_is_resized(monkeypatch, warnings):
    """A TE where cpp_extensions.gemm and module.base both hold the workspace API: the module
    te_gemm_module returned and the other loaded one (GroupedLinear's per-stream workspaces) are
    both resized."""
    gemm = types.ModuleType("transformer_engine.pytorch.cpp_extensions.gemm")
    base = types.ModuleType("transformer_engine.pytorch.module.base")
    for m in (gemm, base):
        m.get_cublas_workspace_size_bytes = lambda: 64 * MIB
        m.get_workspace = lambda: None
        m._cublas_workspace = None
    loaded = {gemm.__name__: gemm, base.__name__: base}
    monkeypatch.setattr(patches, "_loaded_module", loaded.get)
    patches.enlarge_te_gemm_workspace(gemm, 128, "a test")
    assert gemm.get_cublas_workspace_size_bytes() == 128 * MIB
    assert base.get_cublas_workspace_size_bytes() == 128 * MIB
    assert warnings == []


# ---- GLM-5.3's own workspace patch goes through the same helpers (TE 2.8: module.base) ----------------------------


def _fake_te_module(name, size_mib=64):
    module = types.ModuleType(name)
    module.get_cublas_workspace_size_bytes = lambda: size_mib * MIB

    @functools.lru_cache(maxsize=None)
    def get_cublas_workspace():
        return module.get_cublas_workspace_size_bytes()

    module.get_cublas_workspace = get_cublas_workspace
    return module


@pytest.fixture
def glm5(monkeypatch):
    import sys

    from primus.backends.megatron.patches import glm5_next_patches

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(version=types.SimpleNamespace(hip="6.4")))
    monkeypatch.setattr(patches, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(glm5_next_patches, "log_rank_0", lambda *a, **k: None)
    return glm5_next_patches


@pytest.mark.parametrize(
    "where", ["transformer_engine.pytorch.cpp_extensions.gemm", "transformer_engine.pytorch.module.base"]
)
def test_glm5_next_enlarges_the_workspace_wherever_te_keeps_it(monkeypatch, glm5, where):
    module = _fake_te_module(where)
    _resolver(monkeypatch, {where: module})
    monkeypatch.delenv("PRIMUS_TE_GEMM_WORKSPACE_MB", raising=False)
    glm5.patch_glm5_next_te_gemm_workspace(None)
    assert module.get_cublas_workspace_size_bytes() == 512 * MIB
    assert module.get_cublas_workspace() == 512 * MIB


def test_glm5_next_reads_its_own_variable_in_mib_and_never_shrinks(monkeypatch, glm5):
    module = _fake_te_module("transformer_engine.pytorch.cpp_extensions.gemm")
    _resolver(monkeypatch, {"transformer_engine.pytorch.cpp_extensions.gemm": module})
    monkeypatch.setenv("PRIMUS_TE_GEMM_WORKSPACE_MB", "256")
    glm5.patch_glm5_next_te_gemm_workspace(None)
    assert module.get_cublas_workspace_size_bytes() == 256 * MIB
    big = _fake_te_module("transformer_engine.pytorch.cpp_extensions.gemm", size_mib=1024)
    _resolver(monkeypatch, {"transformer_engine.pytorch.cpp_extensions.gemm": big})
    glm5.patch_glm5_next_te_gemm_workspace(None)
    assert big.get_cublas_workspace_size_bytes() == 1024 * MIB


def test_glm5_next_skips_without_te(monkeypatch, glm5, warnings):
    _resolver(monkeypatch, {})
    monkeypatch.delenv("PRIMUS_TE_GEMM_WORKSPACE_MB", raising=False)
    glm5.patch_glm5_next_te_gemm_workspace(None)  # warns, never raises
    assert any("GLM-5.3's default 512 MiB" in w for w in warnings)


@pytest.mark.parametrize(
    "raw,warned", [("", False), ("  ", False), ("512MiB", True), ("1.5", True), ("abc", True)]
)
def test_glm5_next_a_blank_or_malformed_value_uses_512_and_never_raises(
    monkeypatch, glm5, warnings, raw, warned
):
    """Blank is GLM-5.3's 512 MiB default, silently; a malformed value is warned about once and the default is
    used; neither raises."""
    module = _fake_te_module("transformer_engine.pytorch.cpp_extensions.gemm")
    _resolver(monkeypatch, {"transformer_engine.pytorch.cpp_extensions.gemm": module})
    monkeypatch.setenv("PRIMUS_TE_GEMM_WORKSPACE_MB", raw)
    glm5.patch_glm5_next_te_gemm_workspace(None)
    assert module.get_cublas_workspace_size_bytes() == 512 * MIB
    assert any("PRIMUS_TE_GEMM_WORKSPACE_MB" in w for w in warnings) is warned


@pytest.mark.parametrize("raw", ["0", "-64"])
def test_glm5_next_a_value_at_or_below_zero_turns_the_resize_off(monkeypatch, glm5, raw):
    """PRIMUS_TE_GEMM_WORKSPACE_MB <= 0 leaves TE's workspace as it is (GLM-5.3's opt-out, as before)."""
    module = _fake_te_module("transformer_engine.pytorch.cpp_extensions.gemm")
    _resolver(monkeypatch, {"transformer_engine.pytorch.cpp_extensions.gemm": module})
    monkeypatch.setenv("PRIMUS_TE_GEMM_WORKSPACE_MB", raw)
    getter = module.get_cublas_workspace_size_bytes
    glm5.patch_glm5_next_te_gemm_workspace(None)
    assert module.get_cublas_workspace_size_bytes is getter and getter() == 64 * MIB
