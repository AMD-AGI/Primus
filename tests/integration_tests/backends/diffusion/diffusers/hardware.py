###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Structural tags for "this machine lacks the hardware or Turbo" skips.

``--require-gpu`` (see ``conftest.py``) turns exactly these skips of a ``gpu`` test into failures: a skip raised
through :func:`hardware_skip` / :func:`require_gpus` / :func:`require_turbo` (a :class:`HardwareSkip`), and the
collection-time skips the conftest adds for missing GPUs, gfx950 or diffusers. A pinned dependency that a
test imports itself (``peft``) is tagged the same way (:func:`require_peft`). Any other skip (an unmounted
dataset, ``TURBO_FAULTS`` known-fault skips, model gating) stays a skip: the reason text is never inspected.
"""

import pytest


class HardwareSkip(pytest.skip.Exception):
    """A skip that means the machine lacks the GPUs / gfx950 / Primus-Turbo this test needs."""


def hardware_skip(reason: str):
    raise HardwareSkip(reason)


def gpu_count() -> int:
    try:
        import torch

        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        return 0


def require_gpus(n: int = 1) -> None:
    have = gpu_count()
    if have < n:
        raise HardwareSkip(f"needs {n} GPUs, have {have}")


def require_turbo() -> None:
    try:
        import primus_turbo  # noqa: F401
    except ImportError as exc:
        raise HardwareSkip(f"primus_turbo is not importable: {exc}") from exc


def require_peft() -> None:
    """The LoRA smokes need the pinned ``peft`` (diffusers/requirements.txt). Imported here, inside the test, so a
    missing package leaves the test collected and skipped with a tag (``--require-gpu`` fails it) instead of
    dropping the whole module."""
    try:
        import peft  # noqa: F401
    except ImportError as exc:
        raise HardwareSkip(f"peft is not importable: {exc}") from exc
