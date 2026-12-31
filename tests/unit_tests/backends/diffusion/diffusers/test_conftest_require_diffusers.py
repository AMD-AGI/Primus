###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``--require-diffusers``: unmet diffusers pins are a collection error, not a warning.

The hook is in this directory's conftest.py; the option is registered in tests/unit_tests/conftest.py, next to
``--dist-only``, so the core unit step can pass it.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit_tests import conftest as unit_conftest
from tests.unit_tests.backends.diffusion.diffusers import conftest as backend_conftest

_REPO_ROOT = Path(__file__).resolve().parents[5]
_UNMET = ["diffusers==0.43.0 (installed 0.38.0)"]


class _Config:
    def __init__(self, require):
        self._require = require

    def getoption(self, name, default=None):
        assert name == "--require-diffusers"
        return self._require


def _module(tmp_path, name, marked):
    path = tmp_path / name
    path.write_text(("# requires-diffusers\n" if marked else "") + "def test_x():\n    pass\n")
    return path


@pytest.fixture
def pins(monkeypatch):
    """Set what the conftest believes about the installed diffusers; the warning flag is restored afterwards."""

    def _set(have_diffusers=True, unmet=()):
        monkeypatch.setattr(backend_conftest, "_HAVE_DIFFUSERS", have_diffusers)
        monkeypatch.setattr(backend_conftest, "_UNMET", list(unmet))
        monkeypatch.setattr(backend_conftest, "_WARNED", False)

    return _set


def test_unmet_pins_only_warn_without_the_option(pins, tmp_path):
    pins(unmet=_UNMET)
    marked, plain = _module(tmp_path, "test_marked.py", True), _module(tmp_path, "test_plain.py", False)
    with pytest.warns(UserWarning, match=r"requires-diffusers are not collected.*diffusers==0\.43\.0"):
        assert backend_conftest.pytest_ignore_collect(marked, _Config(False)) is True
    assert backend_conftest.pytest_ignore_collect(plain, _Config(False)) is None


def test_unmet_pins_are_a_collection_error_with_the_option(pins, tmp_path):
    pins(unmet=_UNMET)
    with pytest.raises(
        pytest.Collector.CollectError, match=r"--require-diffusers.*diffusers==0\.43\.0.*0\.38\.0"
    ):
        backend_conftest.pytest_ignore_collect(_module(tmp_path, "test_marked.py", True), _Config(True))


def test_missing_diffusers_is_a_collection_error_with_the_option(pins, tmp_path):
    pins(have_diffusers=False)
    with pytest.raises(pytest.Collector.CollectError, match="diffusers is not installed") as info:
        backend_conftest.pytest_ignore_collect(_module(tmp_path, "test_marked.py", True), _Config(True))
    # The install it names leaves the image's torch and torchao alone: constraints, no dependencies, no -r.
    message = str(info.value)
    assert "pip install --no-deps -c primus/backends/diffusion/diffusers/requirements.txt" in message
    assert message.endswith("diffusers transformers peft)") and " -r " not in message


def test_modules_without_the_marker_are_never_an_error(pins, tmp_path):
    pins(unmet=_UNMET)
    assert (
        backend_conftest.pytest_ignore_collect(_module(tmp_path, "test_plain.py", False), _Config(True))
        is None
    )


def test_met_pins_collect_everything_in_both_modes(pins, tmp_path):
    pins()
    marked = _module(tmp_path, "test_marked.py", True)
    assert backend_conftest.pytest_ignore_collect(marked, _Config(False)) is None
    assert backend_conftest.pytest_ignore_collect(marked, _Config(True)) is None


def test_the_option_is_declared_and_defaults_to_off():
    options = []
    parser = SimpleNamespace(addoption=lambda *a, **kw: options.append((a, kw)))
    unit_conftest.pytest_addoption(parser)
    ((names, kwargs),) = [opt for opt in options if opt[0] == ("--require-diffusers",)]
    assert names == ("--require-diffusers",)
    assert kwargs["action"] == "store_true" and kwargs["default"] is False


def _run_pytest(tmp_path, *args):
    """Run pytest on a one-module project whose conftest reuses this backend's hook with diffusers 'missing'."""
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent(
            """
            from tests.unit_tests.backends.diffusion.diffusers import conftest as real

            real._HAVE_DIFFUSERS = False
            pytest_ignore_collect = real.pytest_ignore_collect


            def pytest_addoption(parser):
                parser.addoption("--require-diffusers", action="store_true", default=False)
            """
        )
    )
    _module(tmp_path, "test_marked.py", True)
    env = dict(os.environ, PYTHONPATH=f"{_REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", str(tmp_path), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_pytest_run_with_the_option_ends_in_a_collection_error(tmp_path):
    result = _run_pytest(tmp_path, "--require-diffusers")
    out = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.INTERRUPTED, out
    assert "diffusers is not installed" in out and "error during collection" in out, out


def test_pytest_run_without_the_option_skips_the_module_and_exits_cleanly(tmp_path):
    result = _run_pytest(tmp_path)
    out = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, out
    assert "requires-diffusers are not collected" in out, out
