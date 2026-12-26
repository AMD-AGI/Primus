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

Out-of-tree models (the ``primus.diffusion.models`` entry-point group, see ``registry.load_plugins``) are loaded
after the in-tree ones, with the same strict/non-strict behaviour.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import List

_LOG = logging.getLogger(__name__)

#: Every model name the in-tree packages register, listed statically so that a plugin cannot take one of them
#: even when its in-tree package fails to import (non-strict mode). A test checks it against the registry
#: after a strict ``load_all``; add a name here when an in-tree model registers one.
IN_TREE_NAMES = ("flux", "flux2", "mochi", "nucleus_moe", "qwen_image", "wan", "wan2_2_a14b")

#: ``{model package: import error}`` of the models skipped by the last non-strict ``load_all``.
FAILED: dict = {}


def load_all(strict: bool = False, plugins: bool = True) -> List[str]:
    """Import every ``models/<name>`` subpackage; return the names loaded.

    ``plugins=False`` skips the entry-point plugins (in-tree models only, e.g. for the generated support matrix).
    """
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
    if plugins:
        from primus.backends.diffusion.diffusers import registry

        registry.load_plugins(strict=strict)
    return loaded
