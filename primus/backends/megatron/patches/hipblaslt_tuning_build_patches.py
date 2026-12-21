###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Use the hipBLASLt tuning file of the running hipBLASLt build on gfx1250 (``hipblaslt_tuning_match_build``).

A tuning file (``HIPBLASLT_TUNING_OVERRIDE_FILE``) names kernels by their solution index in one
hipBLASLt build. Another build drops the rows whose index no longer names the same kernel and
says nothing, so a run on a new image loses the tuning. The gfx1250 examples keep one file per
build, ``<name>-gfx1250-hipblaslt_<build>-rocm_<version>.txt``, and their launch scripts and
recipes point the variable at one of them.

When the variable names such a file, its build is not the installed one
(``HIPBLASLT_VERSION_TWEAK`` in ``$ROCM_PATH/include/hipblaslt/hipblaslt-version.h``), the same
directory has the file of the installed build and the GPU is a gfx1250, this patch points the
variable at that file. In every other case the patch does not apply and the variable is left
as it is. hipBLASLt reads the variable at its first call, which comes after this phase.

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
_TWEAK = re.compile(r'^#define\s+HIPBLASLT_VERSION_TWEAK\s+"?([0-9a-f]+)', re.MULTILINE)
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


def hipblaslt_build() -> str:
    """The commit of the installed hipBLASLt, as its version header gives it; "" when unknown."""
    header = os.path.join(os.environ.get("ROCM_PATH") or "/opt/rocm", "include/hipblaslt/hipblaslt-version.h")
    try:
        with open(header) as f:
            found = _TWEAK.search(f.read())
    except (OSError, UnicodeError):
        return ""
    return found.group(1) if found else ""


def file_of_build(path: str, build: str) -> Optional[str]:
    """The tuning file of ``build`` next to ``path``, or None when ``path`` is to be kept: it is
    not a gfx1250 file named after its build, it is the file of ``build``, or ``build`` (the
    installed one, "" when unknown) has none."""
    name = _FILE.fullmatch(os.path.basename(path))
    if not name or name["build"] == build:
        return None
    pattern = f"{glob.escape(name['stem'])}{build}-*.txt"
    found = glob.glob(os.path.join(glob.escape(os.path.dirname(path)), pattern))
    return max(found) if found else None


def _file_to_use(ctx: PatchContext) -> Optional[str]:
    """The file to point the variable at, or None when the variable stays as it is. The GPU is
    asked last, only when there is a file to switch to."""
    wanted = match_build_option(getattr(get_args(ctx), "hipblaslt_tuning_match_build", None))
    path = os.environ.get(_ENV)
    if not wanted or not path:
        return None
    mine = file_of_build(path, hipblaslt_build())
    if mine is None:
        return None
    from primus.core.utils.gpu_arch import is_gfx1250

    return mine if is_gfx1250() else None


@register_patch(
    _KEY,
    backend="megatron",
    phase="build_args",
    description="Use the hipBLASLt tuning file of the running hipBLASLt build on gfx1250",
    condition=lambda ctx: _file_to_use(ctx) is not None,
)
def patch_hipblaslt_tuning_match_build(ctx: PatchContext) -> None:
    path, mine = os.environ.get(_ENV), _file_to_use(ctx)
    if mine is None:
        return
    os.environ[_ENV] = mine
    log_rank_0(f"{_TAG} {_ENV}={mine}: the file of this hipBLASLt build, in place of {path}")
