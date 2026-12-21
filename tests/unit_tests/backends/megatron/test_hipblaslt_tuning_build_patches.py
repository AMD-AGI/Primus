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
from primus.core.utils import gpu_arch

_ENV = "HIPBLASLT_TUNING_OVERRIDE_FILE"
# the tuning files of one model for two hipBLASLt builds, and the same names for another architecture
_A = "model-gfx1250-hipblaslt_e1e7fdcab9-rocm_10.2.0a20261011.txt"
_B = "model-gfx1250-hipblaslt_702906f4c-rocm_10.4.0a20261215.txt"
_A950, _B950 = _A.replace("gfx1250", "gfx950"), _B.replace("gfx1250", "gfx950")
# the header of a build that defines the commit as a token and, for C++, as a string
_HEADER = (
    "#define HIPBLASLT_VERSION_PATCH     1\n#ifndef __cplusplus\n#define HIPBLASLT_VERSION_TWEAK     {0}\n"
    '#else\n#define HIPBLASLT_VERSION_TWEAK     "{0}"\n#endif\n'
)


@pytest.fixture
def tuning_dir(tmp_path, monkeypatch):
    """A directory with the tuning files of two builds, in an environment whose hipBLASLt is the newer one."""
    header = tmp_path / "rocm/include/hipblaslt/hipblaslt-version.h"
    header.parent.mkdir(parents=True)
    header.write_text(_HEADER.format("702906f4c"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    monkeypatch.setattr(gpu_arch, "is_gfx1250", lambda: True)
    for name in (_A, _B, "other-" + _B, _A950, _B950):
        (tmp_path / name).write_text("")
    return tmp_path


def _ctx(**params):
    return PatchContext(
        backend="megatron",
        phase="build_args",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


def test_build_is_read_from_the_version_header(tuning_dir, monkeypatch):
    assert patch.hipblaslt_build() == "702906f4c"
    header = tuning_dir / "rocm/include/hipblaslt/hipblaslt-version.h"
    header.write_text('#define HIPBLASLT_VERSION_TWEAK "e1e7fdcab9"\n')
    assert patch.hipblaslt_build() == "e1e7fdcab9"
    monkeypatch.setenv("ROCM_PATH", str(tuning_dir / "missing"))
    assert patch.hipblaslt_build() == ""


@pytest.mark.parametrize(
    ("name", "build", "expected"),
    [
        (_A, "702906f4c", _B),  # another build's file, and this build has one
        (_B, "702906f4c", None),  # already this build's file
        (_A, "0123abc", None),  # no file of this build
        (_A, "", None),  # build unknown
        (_A950, "702906f4c", None),  # not a gfx1250 file
        ("tune_hipblas_gemm_results.txt", "702906f4c", None),  # not named after a build
    ],
)
def test_file_of_build(tuning_dir, name, build, expected):
    found = patch.file_of_build(str(tuning_dir / name), build)
    assert found == (expected and str(tuning_dir / expected))


def _never():
    raise AssertionError("the GPU is asked only when there is a file to switch to")


@pytest.mark.parametrize(
    ("name", "gfx1250", "expected"),
    [(_A, lambda: True, _B), (_A, lambda: False, _A), (_B, _never, _B), ("own.txt", _never, "own.txt")],
)
def test_patch_sets_the_variable_on_gfx1250_only(tuning_dir, monkeypatch, name, gfx1250, expected):
    monkeypatch.setattr(gpu_arch, "is_gfx1250", gfx1250)
    monkeypatch.setenv(_ENV, str(tuning_dir / name))
    registered = PatchRegistry.get(patch._KEY)
    assert registered.applies_to(_ctx()) is (expected != name)
    registered.apply(_ctx())
    assert os.environ[_ENV] == str(tuning_dir / expected)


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
