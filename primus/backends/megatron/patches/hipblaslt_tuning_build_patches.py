###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Use the gfx1250 hipBLASLt tuning file of the installed hipBLASLt build (``hipblaslt_tuning_match_build``).

A tuning file (``HIPBLASLT_TUNING_OVERRIDE_FILE``) names kernels by their solution index in one
hipBLASLt build. Another build drops the rows whose index no longer names the same kernel and
says nothing, so a run on a new image loses the tuning. The gfx1250 examples keep one file per
build, ``<name>-gfx1250-hipblaslt_<build>-rocm_<version>.txt`` with ``<build>`` spelled as in the
build's header (``HIPBLASLT_VERSION_TWEAK`` in
``$ROCM_PATH/include/hipblaslt/hipblaslt-version.h``), and their launch scripts and recipes point
the variable at one of them.

When the variable, however it was set, names such a file of another build than the installed
one, this patch points it at the installed build's file in the same directory. Without such a
file, or when the header gives no commit, the variable stays and the log says why. Any other
value is left as it is, without a log line. No GPU is asked: the file name says gfx1250.
The header is taken for the build of the hipBLASLt library the run loads; where the two can
differ, turn the option off. hipBLASLt reads the variable at its first call, which comes after
this phase.

``hipblaslt_tuning_match_build``: ``true`` (default) on, ``false`` off.
"""

import glob
import os
import re
from typing import Optional

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

_KEY = "megatron.env.hipblaslt_tuning_match_build"
_TAG = f"[Patch:{_KEY}]"
_ENV = "HIPBLASLT_TUNING_OVERRIDE_FILE"
_FILE = re.compile(r"(?P<stem>.+-gfx1250-hipblaslt_)(?P<build>[0-9a-f]+)-.+\.txt")
_TWEAK = re.compile(
    r'^#define[ \t]+HIPBLASLT_VERSION_TWEAK[ \t]+"?([0-9a-f]+)(?:-dirty)?"?[ \t]*$', re.MULTILINE
)
_SPELLINGS = {
    **dict.fromkeys(("true", "1", "on", "yes"), True),
    **dict.fromkeys(("false", "0", "off", "no"), False),
}


def match_build_option(value) -> bool:
    """``hipblaslt_tuning_match_build`` as True or False; None (not set) is the default, True. A
    quoted YAML value or a CLI override can arrive as a string or an int (``"false"``, ``0``,
    ``"off"``); anything that is not a spelling of the two is refused."""
    if value is None or isinstance(value, bool):
        return value is not False
    try:
        return _SPELLINGS[str(value).strip().lower()]
    except KeyError:
        raise ValueError(f"hipblaslt_tuning_match_build must be true or false, got {value!r}") from None


def version_header() -> str:
    return os.path.join(os.environ.get("ROCM_PATH") or "/opt/rocm", "include/hipblaslt/hipblaslt-version.h")


def hipblaslt_build() -> str:
    """The commit of the installed hipBLASLt as its version header spells it, also for a build of
    a modified tree (``<commit>-dirty``); "" when the header is missing or gives no commit."""
    try:
        with open(version_header()) as f:
            found = _TWEAK.search(f.read())
    except (OSError, UnicodeError):
        return ""
    return found.group(1) if found else ""


def file_of_build(path: str, build: str) -> Optional[str]:
    """The file of ``build`` next to the gfx1250 tuning file ``path``: the last in name order if
    there are several, which all fit the build; None if there is none or ``build`` is unknown."""
    stem = _FILE.fullmatch(os.path.basename(path))["stem"]
    pattern = os.path.join(glob.escape(os.path.dirname(path)), f"{glob.escape(stem)}{build}-*.txt")
    return max(glob.glob(pattern), default=None) if build else None


def _names_another_build(ctx: PatchContext) -> bool:
    """Whether the variable names a gfx1250 tuning file of another build than the installed one."""
    if not match_build_option(getattr(get_args(ctx), "hipblaslt_tuning_match_build", None)):
        return False
    name = _FILE.fullmatch(os.path.basename(os.environ.get(_ENV) or ""))
    return name is not None and name["build"] != hipblaslt_build()


@register_patch(
    _KEY,
    backend="megatron",
    phase="build_args",
    description="Use the gfx1250 hipBLASLt tuning file of the installed hipBLASLt build",
    condition=_names_another_build,
)
def patch_hipblaslt_tuning_match_build(ctx: PatchContext) -> None:
    path, build = os.environ[_ENV], hipblaslt_build()
    mine = file_of_build(path, build)
    if mine is not None:
        os.environ[_ENV] = mine
        log_rank_0(f"{_TAG} {_ENV}={mine}: the file of hipBLASLt build {build}, in place of {path}")
        return
    name = _FILE.fullmatch(os.path.basename(path))
    installed = (
        f"{build} and has no file next to it ({name['stem']}{build}-*.txt)"
        if build
        else f"unknown (no commit in {version_header()})"
    )
    log_rank_0(
        f"{_TAG} {_ENV}={path} is the file of hipBLASLt build {name['build']}, the installed build is "
        f"{installed}: hipBLASLt uses a row only while its solution index still names the same kernel"
    )
