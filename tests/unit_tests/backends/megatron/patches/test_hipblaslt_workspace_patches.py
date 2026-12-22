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


@pytest.fixture
def warnings(monkeypatch):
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
    cpp_extensions.gemm): an explicit request is skipped with a warning, never silently
    (owner decision dec-fd41a477), and the patch is not selected."""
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
    """A model patch enlarges the workspace in process, without writing the variable."""
    monkeypatch.delenv(patches.ENV_VAR, raising=False)
    assert te_gemm.get_cublas_workspace() == 64 * MIB  # fill the memoized workspace first
    patches.enlarge_te_gemm_workspace(te_gemm, 512, "a model default")

    assert te_gemm.get_cublas_workspace() == 512 * MIB
    assert patches.ENV_VAR not in __import__("os").environ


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
    from primus.core.patches.patch_registry import PatchRegistry, register_patch

    # an isolated registry holding only this patch (other tests clear the global one)
    monkeypatch.setattr(PatchRegistry, "_patches_by_backend_phase", defaultdict(lambda: defaultdict(list)))
    monkeypatch.setattr(PatchRegistry, "_all_patches", [])
    register_patch(
        "megatron.te.hipblaslt_gemm_workspace",
        backend="megatron",
        phase="before_train",
        condition=patches._needs_te_gemm_workspace_patch,
    )(patches.patch_te_gemm_workspace_size)
    monkeypatch.setenv(patches.ENV_VAR, "128")
    _fail_te_gemm_import(monkeypatch, ImportError("libtransformer_engine.so: undefined symbol: foo"))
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
    """pub-2e13ebcfa1: a getter returning a numpy integer (e.g. a replacement getter) is a known
    size: compared, not treated as unknown."""
    np = pytest.importorskip("numpy")
    te_gemm.get_cublas_workspace_size_bytes = lambda: np.int64(512 * MIB)
    patches.enlarge_te_gemm_workspace(te_gemm, 128, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes() == 512 * MIB
    assert warnings == []


@pytest.mark.parametrize("mib", [4, 32, 63, 64, 128])
def test_unreadable_size_installs_any_request_with_a_warning(te_gemm, warnings, mib):
    """Owner decision dec-705e5e06 (main's behaviour): with the size unknown, any explicit request
    is installed, small ones included, and one warning says it could be below TE's default."""
    _unreadable_size(te_gemm)
    patches.enlarge_te_gemm_workspace(te_gemm, mib, "a test")
    assert te_gemm.get_cublas_workspace_size_bytes() == mib * MIB
    assert len(warnings) == 1 and "cannot be read" in warnings[0]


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
    assert sum("unset or invalid now" in w for w in warnings) == 1


def test_the_real_te_has_a_module_with_the_api_the_patch_replaces():
    """On an image with Transformer Engine: one of the modules the patch searches
    (cpp_extensions.gemm, or module.base on TE 2.8) has the workspace API (pub-817f7b73f6).
    Skipped without TE."""
    pytest.importorskip("transformer_engine.pytorch")
    module = patches.te_gemm_module("a test")
    assert module is not None and module.__name__ in patches.TE_WORKSPACE_MODULES
    assert callable(module.get_cublas_workspace_size_bytes)


def test_te_module_base_holds_the_api(monkeypatch, warnings):
    """pub-817f7b73f6: a TE whose cpp_extensions.gemm has no workspace getter but whose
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
    # pub-dc97e4886f: the multi-stream list is emptied in place, so the grouped GEMMs reallocate
    assert base._multi_stream_cublas_workspace is streams and streams == []
    assert warnings == [] and "64 MiB -> 128 MiB" in logged[-1]


def test_a_resize_that_does_not_take_effect_warns(monkeypatch, te_gemm, warnings):
    """pub-164d654510: the new size is read back; a getter that cannot be replaced (here a module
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
    patches.enlarge_te_gemm_workspace(sticky, 128, "a test")
    assert len(warnings) == 1 and "did not take effect" in warnings[0]
    assert logged == []


def test_enlarge_warns_when_the_workspace_cache_cannot_be_cleared(te_gemm, warnings):
    """A get_cublas_workspace without cache_clear: the size getter is replaced, and a warning (not
    the success line, pub-01a8c9a6ad) says an already-allocated workspace keeps its size."""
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
