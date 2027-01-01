###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

# requires-diffusers
"""The prepare hook's fresh-process check against the real pinned install: an unknown ``primus_diffusion_*`` section
or key fails in the hook, not after the job started."""

import importlib.util
from pathlib import Path

import pytest

from primus.core.config.primus_config import get_module_config, load_primus_config

ROOT = Path(__file__).resolve().parents[5]
HOOK = ROOT / "runner/helpers/hooks/train/pretrain/diffusion/prepare.py"
EXAMPLES = sorted((ROOT / "examples/diffusion/configs/MI355X").glob("*diffusers*.yaml"))


@pytest.fixture(scope="module")
def prepare():
    spec = importlib.util.spec_from_file_location("diffusion_prepare_hook_options", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_known_sections_pass(prepare):
    prepare._check_hf_imports({"primus_diffusion_lora": {"rank": 4}})


def test_unknown_section_fails(prepare, capsys):
    with pytest.raises(SystemExit):
        prepare._check_hf_imports({"primus_diffusion_bogus_section": {"x": 1}})
    assert "primus_diffusion_bogus_section" in capsys.readouterr().err


def test_unknown_key_in_a_known_section_fails(prepare, capsys):
    with pytest.raises(SystemExit):
        prepare._check_hf_imports({"primus_diffusion_lora": {"rnak": 4}})
    assert "primus_diffusion_lora.rnak" in capsys.readouterr().err


def test_the_shipped_example_configs_are_found():
    assert len(EXAMPLES) >= 10


@pytest.mark.parametrize("config", EXAMPLES, ids=lambda p: p.name)
def test_every_shipped_diffusers_example_config_passes_the_check(prepare, config, tmp_path, monkeypatch):
    """The sections of each shipped recipe, objective and perf included, are all declared when the hook's fresh
    process has run its imports (these two are declared by the trainer module, not by ``components.load_all()``).
    Loading a config creates its experiment directory, which is put under ``tmp_path``, not in the working directory.
    """
    monkeypatch.setenv("PRIMUS_WORKSPACE", str(tmp_path))
    cfg = load_primus_config(config)
    module = prepare._select_module_name(cfg, None)
    params = get_module_config(cfg, module).params
    sections = prepare.options.extract_sections(params)
    prepare._check_hf_imports(sections)


def test_option_lines_and_excluded_markers_in_requirements_are_skipped(prepare, tmp_path, monkeypatch):
    req = tmp_path / "requirements.txt"
    req.write_text(
        "--extra-index-url https://example.invalid/simple\n-r other.txt\n"
        'diffusers-not-installed-pin==99 ; python_version < "3"\n'
    )
    monkeypatch.setattr(prepare, "HF_REQUIREMENTS", req)
    prepare._check_hf_imports({})


def test_the_check_process_does_not_get_the_cwd_on_its_path(prepare, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    seen = {}

    def fake_run(cmd, **kw):
        seen["pp"] = kw["env"]["PYTHONPATH"]
        return type("R", (), {"returncode": 0, "stdout": "x y", "stderr": ""})()

    monkeypatch.setattr(prepare.subprocess, "run", fake_run)
    prepare._check_hf_imports({})
    assert [p for p in seen["pp"].split(":") if not p] == []
