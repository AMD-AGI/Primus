###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Tests of the guards in this directory's conftest: ``--require-gpu`` (hardware skip -> failure) and the
fail-fast CUDA-poison fixture. No GPU fault is needed, and the results do not depend on the host: the inner
pytest runs with a plugin that makes torch report exactly one GPU, and the per-test outcomes are asserted by nodeid."""

import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import conftest as guards
from . import hardware

_HERE = Path(guards.__file__).parent

_NO_GPU_PLUGIN = """
import torch
torch.cuda.is_available = lambda: True  # exactly one fake GPU: the same on a CPU box and on an 8-GPU box
torch.cuda.device_count = lambda: 1
torch.cuda.synchronize = lambda *a, **k: None
"""

_TEST_FILE = """
import pytest
from hardware import HardwareSkip, hardware_skip, require_gpus, require_turbo

@pytest.mark.gpu
@pytest.mark.multi_gpu(99)
def test_collection_time_skip():
    pass

@pytest.mark.gpu
def test_call_phase_require_gpus():
    require_gpus(99)

@pytest.mark.gpu
def test_call_phase_hardware_skip():
    hardware_skip("this Turbo cannot run the mode")

@pytest.mark.gpu
def test_plain_skip_stays_a_skip():
    pytest.skip("needs 4 GPUs")  # text that looks like hardware, but is not tagged

@pytest.mark.gpu
def test_xfail_is_not_converted():
    pytest.xfail("needs 99 GPUs")

def test_cpu_test_with_a_hardware_skip():
    hardware_skip("no GPU")
"""

_CONVERTED = ["test_collection_time_skip", "test_call_phase_require_gpus", "test_call_phase_hardware_skip"]


def _run(tmp_path, *args):
    shutil.copy(guards.__file__, tmp_path / "conftest.py")
    shutil.copy(hardware.__file__, tmp_path / "hardware.py")
    (tmp_path / "det_plugin.py").write_text(_NO_GPU_PLUGIN)
    (tmp_path / "test_sample.py").write_text(_TEST_FILE)
    env = {"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "det_plugin",
            "-v",
            "--no-header",
            str(tmp_path),
            *args,
        ],  # fmt: skip
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.returncode, proc.stdout + proc.stderr


def _outcomes(out):
    """``{test name: status}`` from the ``-v`` lines ``test_sample.py::name STATUS``."""
    found = re.findall(
        r"^test_sample\.py::(\w+) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)", out, re.MULTILINE
    )
    return dict(found)


def test_without_the_option_nothing_fails(tmp_path):
    pytest.importorskip("torch")
    code, out = _run(tmp_path)
    assert code == 0, out
    got = _outcomes(out)
    assert all(got[name] == "SKIPPED" for name in _CONVERTED), got
    assert got["test_xfail_is_not_converted"] == "XFAIL", got


def test_require_gpu_converts_exactly_the_tagged_hardware_skips_of_gpu_tests(tmp_path):
    pytest.importorskip("torch")
    code, out = _run(tmp_path, "--require-gpu")
    assert code == 1, out
    got = _outcomes(out)
    assert all(got[name] in ("FAILED", "ERROR") for name in _CONVERTED), got  # call -> FAILED, setup -> ERROR
    assert (
        got["test_call_phase_require_gpus"] == "FAILED" and got["test_collection_time_skip"] == "ERROR"
    ), got
    assert got["test_plain_skip_stays_a_skip"] == "SKIPPED", got  # reasons are never matched
    assert got["test_xfail_is_not_converted"] == "XFAIL", got
    assert got["test_cpu_test_with_a_hardware_skip"] == "SKIPPED", got  # only gpu-marked tests convert
    assert "--require-gpu" in out and "needs 99 GPUs" in out


def test_require_gpu_option_is_registered_and_collects(tmp_path):
    pytest.importorskip("torch")
    code, out = _run(tmp_path, "--require-gpu", "--collect-only")
    assert code == 0 and "6 tests collected" in out, out


class _Stash(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def _item(gpu=True, stash=None):
    return SimpleNamespace(
        get_closest_marker=lambda name: object() if (name == "gpu" and gpu) else None,
        nodeid="t.py::t",
        stash=_Stash(stash or {}),
    )


def _report(when="call"):
    return SimpleNamespace(skipped=True, outcome="skipped", when=when, longrepr=("f.py", 1, "Skipped: x"))


def _call(exc=None):
    if exc is None:
        return SimpleNamespace(excinfo=None)
    return SimpleNamespace(excinfo=SimpleNamespace(errisinstance=lambda t: isinstance(exc, t), value=exc))


def test_apply_require_gpu_converts_a_call_phase_hardware_skip_only_for_gpu_tests():
    skip = hardware.HardwareSkip("needs 4 GPUs, have 2")
    for gpu, option, expected in [(True, True, "failed"), (False, True, "skipped"), (True, False, "skipped")]:
        report = _report()
        guards.apply_require_gpu(report, _item(gpu=gpu), _call(skip), option)
        assert report.outcome == expected, (gpu, option)
    report = _report()
    guards.apply_require_gpu(report, _item(), _call(pytest.skip.Exception("no GPU")), True)
    assert report.outcome == "skipped"  # an untagged skip, whatever its text


def test_apply_require_gpu_converts_a_collection_time_skip_at_setup_and_never_an_xfail():
    report = _report(when="setup")
    guards.apply_require_gpu(report, _item(stash={guards._HW_SKIP: "no GPU"}), _call(), True)
    assert report.outcome == "failed" and "no GPU" in report.longrepr
    report = _report(when="call")
    guards.apply_require_gpu(report, _item(stash={guards._HW_SKIP: "no GPU"}), _call(), True)
    assert report.outcome == "skipped"  # the stash only applies to the setup report
    report = _report()
    report.wasxfail = "reason"
    guards.apply_require_gpu(report, _item(), _call(hardware.HardwareSkip("x")), True)
    assert report.outcome == "skipped"


def test_require_helpers_raise_the_tagged_skip(monkeypatch):
    monkeypatch.setattr(hardware, "gpu_count", lambda: 1)
    hardware.require_gpus(1)
    with pytest.raises(hardware.HardwareSkip, match="needs 4 GPUs, have 1"):
        hardware.require_gpus(4)
    monkeypatch.setitem(sys.modules, "primus_turbo", None)
    with pytest.raises(hardware.HardwareSkip, match="primus_turbo"):
        hardware.require_turbo()


def test_dead_context_message_names_the_test_and_ignores_other_errors():
    exc = RuntimeError("HIP error: an illegal memory access was encountered")
    message = guards.dead_context_message(exc, "tests/x.py::test_a")
    assert message is not None and "tests/x.py::test_a" in message and "context is dead" in message
    assert guards.dead_context_message(RuntimeError("out of memory"), "t") is None


def _fixture_body(monkeypatch, sync):
    """Run the poison fixture's post-test part with ``torch.cuda.synchronize`` replaced by ``sync``."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    node = SimpleNamespace(get_closest_marker=lambda name: object(), nodeid="tests/x.py::test_gpu")
    gen = guards._fail_fast_on_a_dead_gpu_context.__wrapped__(SimpleNamespace(node=node))
    next(gen)  # up to the yield
    with pytest.raises(StopIteration):
        next(gen)


def test_fixture_exits_the_session_on_illegal_memory_access(monkeypatch):
    def boom():
        raise RuntimeError("HIP error: an illegal memory access was encountered")

    with pytest.raises(pytest.exit.Exception) as info:
        _fixture_body(monkeypatch, boom)
    assert info.value.returncode == 3 and "tests/x.py::test_gpu" in info.value.msg


def test_fixture_reraises_other_errors_and_passes_when_healthy(monkeypatch):
    def oom():
        raise RuntimeError("HIP out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        _fixture_body(monkeypatch, oom)
    _fixture_body(monkeypatch, lambda: None)


def test_modules_without_tests_names_the_covered_empty_modules(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "_MUST_COLLECT", ("e2e/test_a.py", "quant/test_b.py", "gone/test_c.py"))
    for rel in ("e2e/test_a.py", "quant/test_b.py"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text("")
    a, b = (tmp_path / "e2e/test_a.py").resolve(), (tmp_path / "quant/test_b.py").resolve()
    # a directory above both covers them: the one that collected nothing is named, a file that does not exist is not
    assert guards.modules_without_tests(tmp_path, [tmp_path.resolve()], {a}) == ["quant/test_b.py"]
    # a command line that does not cover the empty module (a single file, another directory) says nothing
    assert guards.modules_without_tests(tmp_path, [a], {a}) == []
    assert guards.modules_without_tests(tmp_path, [(tmp_path / "other").resolve()], set()) == []
    assert guards.modules_without_tests(tmp_path, [b], set()) == ["quant/test_b.py"]


def test_collection_finish_stops_the_session_only_under_require_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "_HERE", tmp_path)
    monkeypatch.setattr(guards, "_MUST_COLLECT", ("test_x.py",))
    (tmp_path / "test_x.py").write_text("")

    def session(require_gpu, collected=()):
        stash = {guards._COLLECTED: {Path(p).resolve() for p in collected}}
        config = SimpleNamespace(
            getoption=lambda name: require_gpu,
            invocation_params=SimpleNamespace(dir=tmp_path),
            args=["."],
            stash=stash,
        )
        return SimpleNamespace(config=config)

    guards.pytest_collection_finish(session(False))  # without the option nothing is checked
    guards.pytest_collection_finish(session(True, [tmp_path / "test_x.py"]))  # collected: fine
    with pytest.raises(pytest.exit.Exception) as info:
        guards.pytest_collection_finish(session(True))
    assert (
        info.value.returncode == 1
        and "test_x.py" in info.value.msg
        and "collected no tests" in info.value.msg
    )
    assert _names_the_isolated_install(info.value.msg)


def _names_the_isolated_install(text):
    """The install a message names leaves the image's torch and torchao alone: constraints, no dependencies, no -r."""
    return (
        "pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt" in text
        and "diffusers transformers peft" in text
        and " -r " not in text
    )


def test_a_missing_diffusers_skips_every_test_with_a_reason_that_names_the_isolated_install(monkeypatch):
    monkeypatch.setattr(guards, "_HAVE_DIFFUSERS", False)
    monkeypatch.setattr(guards, "gpu_count", lambda: 0)
    markers = []
    item = SimpleNamespace(
        fspath=_HERE / "test_x.py",
        stash={},
        add_marker=markers.append,
        get_closest_marker=lambda name: None,
    )
    guards.pytest_collection_modifyitems(SimpleNamespace(), [item])
    assert "diffusers is not installed" in item.stash[guards._HW_SKIP]
    assert _names_the_isolated_install(item.stash[guards._HW_SKIP])
    assert markers[0].kwargs["reason"] == item.stash[guards._HW_SKIP]
