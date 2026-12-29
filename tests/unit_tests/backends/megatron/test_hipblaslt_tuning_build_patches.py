###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
from types import SimpleNamespace

import pytest

from primus.backends.megatron.patches import hipblaslt_tuning_build_patches as patch
from primus.core.patches import PatchContext, PatchRegistry

_ENV = "HIPBLASLT_TUNING_OVERRIDE_FILE"
# the tuning files of one model for two hipBLASLt builds, a second one of the newer build that
# sorts before the first, and the same names for another model and another architecture
_A = "model-gfx1250-hipblaslt_e1e7fdcab9-rocm_10.2.0a20261011.txt"
_B = "model-gfx1250-hipblaslt_702906f4c-rocm_10.4.0a20261215.txt"
_A950, _B950 = _A.replace("gfx1250", "gfx950"), _B.replace("gfx1250", "gfx950")
_FILES = (_A, _B, _B.replace("20261215", "20261101"), "other-" + _B, _A950, _B950)
# the header of a build that defines the commit as a token and, for C++, as a string
_HEADER = (
    "#define HIPBLASLT_VERSION_PATCH     1\n#ifndef __cplusplus\n#define HIPBLASLT_VERSION_TWEAK     {0}\n"
    '#else\n#define HIPBLASLT_VERSION_TWEAK     "{0}"\n#endif\n'
)


@pytest.fixture
def tuning_dir(tmp_path, monkeypatch):
    """A directory with these tuning files, in an environment whose hipBLASLt is the newer build."""
    header = tmp_path / "rocm/include/hipblaslt/hipblaslt-version.h"
    header.parent.mkdir(parents=True)
    header.write_text(_HEADER.format("702906f4c"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    for name in _FILES:
        (tmp_path / name).write_text("")
    return tmp_path


def _ctx(**params):
    return PatchContext(
        backend="megatron",
        phase="build_args",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


def _run(**params) -> bool:
    """What the patch runner does: apply the patch when its condition holds."""
    registered, ctx = PatchRegistry.get(patch._KEY), _ctx(**params)
    applies = registered.applies_to(ctx)
    if applies:
        registered.apply(ctx)
    return applies


def test_build_is_read_from_the_version_header(tuning_dir, monkeypatch):
    assert patch.hipblaslt_build() == "702906f4c"
    header = tuning_dir / "rocm/include/hipblaslt/hipblaslt-version.h"
    # a build of a modified tree counts as its commit; a value that is not a commit is no build
    for value, build in (('"e1e7fdcab9-dirty"', "e1e7fdcab9"), ("702906F4C", ""), ("1.2", "")):
        header.write_text(f"#define HIPBLASLT_VERSION_TWEAK {value}\n")
        assert patch.hipblaslt_build() == build
    monkeypatch.setenv("ROCM_PATH", str(tuning_dir / "missing"))
    assert patch.hipblaslt_build() == ""


@pytest.mark.parametrize(
    ("name", "build", "expected", "logged"),
    [
        (_A, "702906f4c", _B, "the file of hipBLASLt build 702906f4c, in place of"),
        (_A, "0123abc", _A, "build e1e7fdcab9, the installed build is 0123abc and has no file next to it"),
        (_A, "", _A, "build e1e7fdcab9, the installed build is unknown"),
        (_B, "702906f4c", _B, None),  # already the installed build's file
        (_A950, "702906f4c", _A950, None),  # not a gfx1250 file
        ("own.txt", "702906f4c", "own.txt", None),  # not named after a build
    ],
)
def test_patch_switches_the_file_or_logs_why_not(tuning_dir, monkeypatch, name, build, expected, logged):
    (tuning_dir / "rocm/include/hipblaslt/hipblaslt-version.h").write_text(_HEADER.format(build))
    monkeypatch.setenv(_ENV, str(tuning_dir / name))
    lines = []
    monkeypatch.setattr(patch, "log_rank_0", lines.append)
    assert _run() is (logged is not None)
    assert os.environ[_ENV] == str(tuning_dir / expected)
    assert len(lines) == (1 if logged else 0) and all(logged in line for line in lines)


@pytest.mark.parametrize(
    ("option", "value", "applies"),
    [
        (True, _A, True),
        (None, _A, True),
        (False, _A, False),
        (True, "", False),
        (True, None, False),
        # a quoted YAML value or a CLI override arrives as a string or an int
        ("true", _A, True),
        (1, _A, True),
        ("False", _A, False),
        (0, _A, False),
        ("off", _A, False),
    ],
)
def test_patch_condition(tuning_dir, monkeypatch, option, value, applies):
    monkeypatch.delenv(_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(_ENV, value and str(tuning_dir / value))
    assert PatchRegistry.get(patch._KEY).applies_to(_ctx(hipblaslt_tuning_match_build=option)) is applies


@pytest.mark.parametrize("option", ["flase", 2, ""])
def test_other_option_values_are_refused(monkeypatch, option):
    monkeypatch.delenv(_ENV, raising=False)
    with pytest.raises(ValueError, match="hipblaslt_tuning_match_build must be true or false"):
        PatchRegistry.get(patch._KEY).applies_to(_ctx(hipblaslt_tuning_match_build=option))
