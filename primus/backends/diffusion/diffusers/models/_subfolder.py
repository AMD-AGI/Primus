###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""One rule for the ``subfolder`` that Wan, Qwen-Image and Flux pass to ``from_pretrained``."""

from __future__ import annotations

import os
from typing import Optional


def resolve_subfolder(path, subfolder: Optional[str] = None) -> Optional[str]:
    """Return the ``subfolder`` argument for ``from_pretrained(path, subfolder=...)``.

    * ``subfolder`` given (including ``''``): returned as is.
    * ``path`` does not exist and looks like a filesystem path (starts with ``/``, ``./``, ``../`` or ``~``, or is
      ``.`` / ``..``): ``ValueError`` "does not exist" (a mistyped path is not handed to the hub; hub ids look like
      ``org/name``).
    * ``path`` does not exist otherwise: a hub id, ``"transformer"``.
    * a local directory with ``config.json`` at its root: a bare transformer, ``None`` (the root).
    * a local directory with ``model_index.json`` or ``transformer/config.json`` (a pipeline directory, also a partial
      snapshot that lacks ``model_index.json``): ``"transformer"``.
    * any other existing path: ``ValueError`` naming the path and what was looked for (a mistyped path is not
      silently handed to the hub).
    """
    if subfolder is not None:
        return subfolder
    p = str(path)
    if not os.path.exists(p):
        if p.startswith(("/", "./", "../", "~")) or p in (".", ".."):
            raise ValueError(
                f"load_from_pretrained_path {p!r} does not exist (a path starting with '/', './', '../' or '~' is "
                "never a hub id; hub ids look like 'org/name')"
            )
        return "transformer"  # a hub id
    if os.path.isdir(p):
        if os.path.isfile(os.path.join(p, "config.json")):
            return None
        if os.path.isfile(os.path.join(p, "model_index.json")) or os.path.isfile(
            os.path.join(p, "transformer", "config.json")
        ):
            return "transformer"
    raise ValueError(
        f"load_from_pretrained_path {p!r} exists but is not a diffusers model directory: looked for config.json "
        "(a bare transformer), model_index.json or transformer/config.json (a pipeline directory). Fix the path "
        "or set model.config.subfolder explicitly ('' for the directory root)."
    )
