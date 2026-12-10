###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Model classes, one subpackage per model (``models/<name>/``).

Subpackages are discovered by :func:`load_all`, so adding a model means adding a directory, not
editing this file: any ``models/<name>/__init__.py`` that imports its ``model.py`` (which runs
``@register_model``) is picked up. A model whose import fails (a missing optional dependency, a registry conflict)
is skipped with a warning, and recorded in :data:`FAILED` so that asking the registry for that model names the
import error; set ``strict=True`` (tests, CI) to raise instead.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import List

_LOG = logging.getLogger(__name__)

#: ``{model package: import error}`` of the models skipped by the last non-strict ``load_all``.
FAILED: dict = {}


def load_all(strict: bool = False) -> List[str]:
    """Import every ``models/<name>`` subpackage; return the names loaded."""
    loaded: List[str] = []
    FAILED.clear()
    for info in pkgutil.iter_modules(__path__):  # type: ignore[name-defined]
        if not info.ispkg or info.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"{__name__}.{info.name}")
            loaded.append(info.name)
        except Exception as exc:  # one broken model package must not stop discovery of the others
            if strict:
                raise
            FAILED[info.name] = f"{type(exc).__name__}: {exc}"
            _LOG.warning("diffusers-path model %r not loaded: %s: %s", info.name, type(exc).__name__, exc)
    return loaded
