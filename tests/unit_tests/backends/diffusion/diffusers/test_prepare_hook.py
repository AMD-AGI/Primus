###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Prepare hook behaviour for the two ``model.impl`` values (CPU only)."""

import importlib.util
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[5] / "runner/helpers/hooks/train/pretrain/diffusion/prepare.py"


@pytest.fixture(scope="module")
def prepare():
    spec = importlib.util.spec_from_file_location("diffusion_prepare_hook", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_native_requirements_untouched():
    text = (HOOK.parent / "requirements-diffusion.txt").read_text()
    assert "diffusers" not in text


def test_unknown_impl_is_a_clean_error(prepare, monkeypatch, capsys):
    cfg = type("C", (), {})()
    module = type("M", (), {"framework": "diffusion", "params": {"model": {"name": "wan", "impl": "hf"}}})()
    monkeypatch.setattr(prepare, "load_primus_config", lambda p: cfg)
    monkeypatch.setattr(prepare, "get_module_config", lambda c, n: module)
    with pytest.raises(SystemExit):
        prepare.validate_diffusion_config(Path("x.yaml"), module_name="pre_trainer")
    assert "Unsupported model.impl" in capsys.readouterr().err


def test_diffusers_impl_is_refused_before_any_install(prepare, monkeypatch, capsys):
    """While the trainer is a placeholder: clear error, no pip, no import check, no ``env.PREPARED``."""
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)
    cfg = type("C", (), {})()
    module = type(
        "M", (), {"framework": "diffusion", "params": {"model": {"name": "wan", "impl": "diffusers"}}}
    )()
    monkeypatch.setattr(prepare, "load_primus_config", lambda p: cfg)
    monkeypatch.setattr(prepare, "get_module_config", lambda c, n: module)

    def _no_subprocess(*a, **k):
        raise AssertionError("the hook must not run a subprocess for model.impl: diffusers")

    monkeypatch.setattr("subprocess.run", _no_subprocess)
    with pytest.raises(SystemExit):
        prepare.validate_diffusion_config(Path("x.yaml"), module_name="pre_trainer")
    out = capsys.readouterr()
    assert "model.impl: diffusers is not available yet" in out.err
    assert "env.PREPARED" not in out.out
