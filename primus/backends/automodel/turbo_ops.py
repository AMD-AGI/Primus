###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Look up the Primus-Turbo ops a patch calls, so that a Primus-Turbo without them makes the patch decline.

Used by the FLUX and Wan patches; every op they call comes from ``primus_turbo.pytorch.ops``. A patch asks for its
ops when it installs and declines with a warning if any is missing, instead of failing later at the first call."""

import logging
from types import ModuleType
from typing import Optional

logger = logging.getLogger(__name__)


def turbo_ops(tag: str, *names: str) -> Optional[ModuleType]:
    """``primus_turbo.pytorch.ops`` if it has every one of ``names``, else None after logging why the
    ``tag`` patch is not applied."""
    try:
        import primus_turbo.pytorch.ops as ops
    except ImportError as exc:
        logger.warning("[%s] Primus-Turbo is not importable (%s); not applied.", tag, exc)
        return None
    missing = [name for name in names if not hasattr(ops, name)]
    if missing:
        logger.warning("[%s] this Primus-Turbo has no %s; not applied.", tag, ", ".join(missing))
        return None
    return ops
