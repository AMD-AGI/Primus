###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The conftest pin guard (CPU, needs no diffusers): unmet requirements.txt pins skip only the modules marked ``# requires-diffusers``."""

import warnings
from importlib import metadata
from types import SimpleNamespace

from tests.unit_tests.backends.diffusion.diffusers import conftest as guard


def _versions(table):
    def version_of(name):
        if name not in table:
            raise metadata.PackageNotFoundError(name)
        return table[name]

    return version_of


def _write(tmp_path, text):
    path = tmp_path / "requirements.txt"
    path.write_text(text)
    return path


def test_satisfied_pins_report_nothing(tmp_path):
    path = _write(tmp_path, "diffusers==0.43.0\ntransformers>=5.10,<6\npeft>=0.22.0\n")
    versions = {"diffusers": "0.43.0", "transformers": "5.18.0", "peft": "0.22.0"}
    assert guard.unmet_pins(path, _versions(versions)) == []


def test_old_peft_and_diffusers_are_reported(tmp_path):
    path = _write(tmp_path, "diffusers==0.43.0\ntransformers>=5.10,<6\npeft>=0.22.0\n")
    versions = {"diffusers": "0.38.0", "transformers": "5.10.0", "peft": "0.21.2"}
    unmet = guard.unmet_pins(path, _versions(versions))
    assert len(unmet) == 2
    assert unmet[0].startswith("diffusers") and "0.38.0" in unmet[0]
    assert unmet[1].startswith("peft") and "0.21.2" in unmet[1]


def test_transformers_major_6_is_rejected_and_5_10_accepted(tmp_path):
    path = _write(tmp_path, "transformers>=5.10,<6\n")
    assert guard.unmet_pins(path, _versions({"transformers": "5.10.0"})) == []
    assert guard.unmet_pins(path, _versions({"transformers": "6.0.0"})) != []
    assert guard.unmet_pins(path, _versions({"transformers": "5.9.0"})) != []


def test_uninstalled_distribution_is_not_checked(tmp_path):
    path = _write(tmp_path, "torchao>=0.16.0\n")
    assert guard.unmet_pins(path, _versions({})) == []


def test_comments_and_blank_lines_are_ignored(tmp_path):
    path = _write(tmp_path, "# note torchao>=0.16.0\n\npeft>=0.22.0  # trailing\n")
    assert guard.unmet_pins(path, _versions({"peft": "0.22.0"})) == []
    assert guard.unmet_pins(path, _versions({"peft": "0.21.2"})) != []


def test_missing_requirements_file_reports_nothing(tmp_path):
    assert guard.unmet_pins(tmp_path / "absent.txt", _versions({"peft": "0.1"})) == []


def test_repository_requirements_file_parses():
    # The real file must stay parseable by the guard and carry the pins the CI image block installs.
    names = {line.split("#")[0].strip() for line in guard._REQUIREMENTS.read_text().splitlines()}
    assert "diffusers==0.43.0" in names and "transformers>=5.10,<6" in names and "peft>=0.22.0" in names
    guard.unmet_pins(guard._REQUIREMENTS, _versions({}))


def test_guard_skips_only_marked_modules_when_pins_unmet(monkeypatch, tmp_path):
    marked = tmp_path / "test_marked.py"
    marked.write_text("# requires-diffusers\n")
    plain = tmp_path / "test_plain.py"
    plain.write_text("import os\n")
    monkeypatch.setattr(guard, "_UNMET", ["peft>=0.22.0 (installed 0.21.2)"])
    monkeypatch.setattr(guard, "_WARNED", False)
    config = SimpleNamespace(getoption=lambda name, default=False: default)  # no --require-diffusers
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert guard.pytest_ignore_collect(marked, config) is True
        assert guard.pytest_ignore_collect(plain, config) is None
        assert guard.pytest_ignore_collect(tmp_path / "data.json", config) is None
    assert len(caught) == 1 and "peft>=0.22.0" in str(caught[0].message)
