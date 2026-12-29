###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Prepare hook behaviour for the two ``model.impl`` values (CPU only)."""

import importlib.util
import json
from importlib import metadata
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[5] / "runner/helpers/hooks/train/pretrain/diffusion/prepare.py"


@pytest.fixture(scope="module")
def prepare():
    spec = importlib.util.spec_from_file_location("diffusion_prepare_hook", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hf_requirements_pins(prepare):
    lines = {ln.strip() for ln in prepare.HF_REQUIREMENTS.read_text().splitlines() if ln.strip()}
    assert {"diffusers==0.43.0", "transformers>=5.10,<6", "torchao>=0.16.0", "peft>=0.22.0"} == {
        ln for ln in lines if not ln.startswith("#")
    }


def test_native_requirements_untouched():
    text = (HOOK.parent / "requirements-diffusion.txt").read_text()
    assert "diffusers" not in text


def test_skip_pip_installs_nothing(prepare, monkeypatch):
    monkeypatch.setenv("PRIMUS_SKIP_PIP", "1")
    called = []
    monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **k: called.append(a))
    prepare._install_hf_requirements()
    assert not called


class _Ok:
    returncode = 0


def _fake_pip(monkeypatch, prepare, calls):
    monkeypatch.setattr(prepare.subprocess, "run", lambda cmd, **k: calls.append(cmd) or _Ok())


def _installed_torchao(monkeypatch, version):
    """Pretend the environment has torchao ``version`` (``None``: not installed); other packages are as they are."""
    real = metadata.version

    def fake(name):
        if name != "torchao":
            return real(name)
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(metadata, "version", fake)


def test_install_is_no_deps_against_the_pins_as_constraints(prepare, monkeypatch):
    """Only the packages the image can take are named; versions come from requirements.txt as constraints and no
    dependency is resolved, so the install cannot move torch, triton or any other package."""
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)
    _installed_torchao(monkeypatch, "0.18.0")
    calls = []
    _fake_pip(monkeypatch, prepare, calls)
    prepare._install_hf_requirements()
    (cmd,) = calls
    assert cmd[1:4] == ["-m", "pip", "install"]
    assert "--no-deps" in cmd
    assert cmd[cmd.index("-c") + 1] == str(prepare.HF_REQUIREMENTS)
    assert "-r" not in cmd
    assert cmd[cmd.index(str(prepare.HF_REQUIREMENTS)) + 1 :] == ["diffusers", "transformers", "peft"]


@pytest.mark.parametrize("installed", ["0.15.0", "0.15.0.dev20260301+rocm", "0.9.0"])
def test_old_torchao_is_refused_before_any_pip_call(prepare, monkeypatch, capsys, installed):
    """A torchao below the pin is never replaced from PyPI (that wheel's compiled extensions do not load on ROCm): the
    hook stops and names the image to use."""
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)
    _installed_torchao(monkeypatch, installed)
    calls = []
    _fake_pip(monkeypatch, prepare, calls)
    with pytest.raises(SystemExit):
        prepare._install_hf_requirements()
    err = capsys.readouterr().err
    assert not calls
    assert f"torchao {installed} is installed" in err and "torchao>=0.16.0" in err
    assert ".github/workflows/docker/Dockerfile" in err and "compiled extensions do not load on ROCm" in err


def test_torchao_is_never_named_to_pip(prepare, monkeypatch):
    """Neither a missing nor a satisfying torchao is fetched or reinstalled."""
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)
    for installed in (None, "0.18.0", "0.16.0"):
        _installed_torchao(monkeypatch, installed)
        calls = []
        _fake_pip(monkeypatch, prepare, calls)
        prepare._install_hf_requirements()
        assert len(calls) == 1 and "torchao" not in calls[0]


def test_skip_pip_also_skips_the_torchao_refusal(prepare, monkeypatch):
    monkeypatch.setenv("PRIMUS_SKIP_PIP", "1")
    _installed_torchao(monkeypatch, "0.15.0")
    calls = []
    _fake_pip(monkeypatch, prepare, calls)
    prepare._install_hf_requirements()
    assert not calls


def test_diffusers_impl_valid_config_passes(prepare, monkeypatch, capsys):
    monkeypatch.setenv("PRIMUS_SKIP_PIP", "1")
    monkeypatch.setattr(prepare, "_check_hf_imports", lambda sections=None: None)
    module_cfg = type("M", (), {"params": {"model": {"name": "wan", "impl": "diffusers"}}})()
    prepare._validate_diffusers_impl("pre_trainer", module_cfg)
    assert "env.PREPARED=1" in capsys.readouterr().out


def test_diffusers_impl_invalid_config_fails_before_any_install(prepare, monkeypatch, capsys):
    """The config is validated first: a bad config runs no pip install and no import check."""
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)
    called = []
    monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **k: called.append(a))
    module_cfg = type("M", (), {"params": {"model": {"impl": "diffusers"}, "typo": 1}})()
    with pytest.raises(SystemExit):
        prepare._validate_diffusers_impl("pre_trainer", module_cfg)
    out = capsys.readouterr()
    assert "model.name is required" in out.err
    assert not called
    assert "env.PREPARED" not in out.out


def test_diffusers_impl_valid_config_installs_after_validation(prepare, monkeypatch, capsys):
    order = []
    real = prepare.DiffusionAdapter.convert_config
    monkeypatch.setattr(
        prepare.DiffusionAdapter, "convert_config", lambda self, p: order.append("validate") or real(self, p)
    )
    monkeypatch.setattr(prepare, "_install_hf_requirements", lambda: order.append("install"))
    monkeypatch.setattr(prepare, "_check_hf_imports", lambda sections=None: order.append("import_check"))
    module_cfg = type("M", (), {"params": {"model": {"name": "wan", "impl": "diffusers"}}})()
    prepare._validate_diffusers_impl("pre_trainer", module_cfg)
    assert order == ["validate", "install", "import_check"]
    assert "env.PREPARED=1" in capsys.readouterr().out


def test_pip_failure_exits(prepare, monkeypatch, capsys):
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)

    class _R:
        returncode = 1

    monkeypatch.setattr(prepare.subprocess, "run", lambda cmd, **k: _R())
    with pytest.raises(SystemExit):
        prepare._install_hf_requirements()
    assert "failed with exit code 1" in capsys.readouterr().err


def test_unknown_impl_is_a_clean_error(prepare, monkeypatch, capsys):
    cfg = type("C", (), {})()
    module = type("M", (), {"framework": "diffusion", "params": {"model": {"name": "wan", "impl": "hf"}}})()
    monkeypatch.setattr(prepare, "load_primus_config", lambda p: cfg)
    monkeypatch.setattr(prepare, "get_module_config", lambda c, n: module)
    with pytest.raises(SystemExit):
        prepare.validate_diffusion_config(Path("x.yaml"), module_name="pre_trainer")
    assert "Unsupported model.impl" in capsys.readouterr().err


def test_import_check_failure_exits(prepare, monkeypatch, capsys):
    class _R:
        returncode = 1
        stdout = ""
        stderr = "ImportError: boom"

    monkeypatch.setattr(prepare.subprocess, "run", lambda cmd, **k: _R())
    with pytest.raises(SystemExit):
        prepare._check_hf_imports()
    assert "check failed" in capsys.readouterr().err


def test_import_check_hands_the_sections_to_the_fresh_process(prepare, monkeypatch):
    seen = {}

    class _R:
        returncode = 0
        stdout = "0.43.0 5.10.0"
        stderr = ""

    def run(cmd, **k):
        seen.update(cmd=cmd, **k)
        return _R()

    monkeypatch.setattr(prepare.subprocess, "run", run)
    prepare._check_hf_imports({"primus_diffusion_lora": {"rank": 4}})
    assert json.loads(seen["input"]) == {"primus_diffusion_lora": {"rank": 4}}
    assert seen["cmd"][-1] == str(prepare.HF_REQUIREMENTS)
    assert "options.validate()" in seen["cmd"][2]


def test_installed_version_below_the_pin_fails(prepare, monkeypatch, tmp_path, capsys):
    """The check reads requirements.txt in a real fresh process: an unsatisfiable pin must exit non-zero."""
    req = tmp_path / "requirements.txt"
    req.write_text("pytest==0.0.1  # never installed in this version\n")
    monkeypatch.setattr(prepare, "HF_REQUIREMENTS", req)
    # pytest is installed but is not diffusers/transformers: the script ignores a missing non-core pin, but a
    # mismatching installed one fails.
    with pytest.raises(SystemExit):
        prepare._check_hf_imports()
    err = capsys.readouterr().err
    assert "do not satisfy requirements.txt" in err and "pytest" in err


def test_structurally_bad_sections_fail_before_any_install(prepare, monkeypatch, capsys):
    monkeypatch.delenv("PRIMUS_SKIP_PIP", raising=False)
    called = []
    monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **k: called.append(a))
    module_cfg = type(
        "M", (), {"params": {"model": {"name": "wan", "impl": "diffusers"}, "primus_diffusion_lora": 3}}
    )()
    with pytest.raises(SystemExit):
        prepare._validate_diffusers_impl("pre_trainer", module_cfg)
    assert "must be a mapping" in capsys.readouterr().err
    assert not called


def test_a_raw_key_error_from_the_config_is_a_clean_failure(prepare, monkeypatch, capsys):
    def boom(self, params):
        raise KeyError("model")

    monkeypatch.setattr(prepare.DiffusionAdapter, "convert_config", boom)
    module_cfg = type("M", (), {"params": {}})()
    with pytest.raises(SystemExit):
        prepare._validate_diffusers_impl("pre_trainer", module_cfg)
    assert "invalid diffusers-path config: KeyError" in capsys.readouterr().err
