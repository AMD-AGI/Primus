###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Primus-side settings of the diffusers path, read from ``primus_diffusion_<area>`` sections.

Options flow from the Primus YAML into the code that reads them; there are no environment
variables. Each area (``attention``, ``precision``, ``resilience``, ...) owns one section::

    primus_diffusion_precision:
      linear: mxfp4

The package that reads a section ``declare``s its keys at import time; ``validate()`` (called
by the trainer after all components are imported) raises on any loaded key nobody declared,
so a misspelled option fails the run instead of silently turning a feature off. An option of a component
that is not imported (feature off, Turbo absent) counts as undeclared too: components must declare their
keys at import of their *options module*, which the trainer imports unconditionally.

Same accessor shape as ``primus.backends.automodel.options`` but with a hard failure on
undeclared keys, and import-light (no torch, no diffusers).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Mapping, Optional

SECTION_PREFIX = "primus_diffusion_"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

_sections: dict = {}
_declared: dict = {}
_removed: dict = {}
#: ``section.key`` paths whose value was written by :func:`inject` (a resolved default of the perf policy), not by the
#: user: an injected value never counts as an explicit setting (:func:`explicit`).
_injected: set = set()


def _as_dict(obj: Any) -> Any:
    if isinstance(obj, SimpleNamespace):
        return {k: _as_dict(v) for k, v in vars(obj).items()}
    if isinstance(obj, Mapping):
        return {k: _as_dict(v) for k, v in obj.items()}
    return obj


def extract_sections(params: Any) -> dict:
    """The ``primus_diffusion_*`` sections of ``params`` (namespace or mapping), as plain dicts."""
    params = _as_dict(params) or {}
    sections = {k: v for k, v in params.items() if k.startswith(SECTION_PREFIX)}
    for name, section in sections.items():
        if section is not None and not isinstance(section, dict):
            raise ValueError(f"{name} must be a mapping of settings, got {section!r}")
    return sections


def load(params: Any) -> None:
    """Keep the sections of ``params``, replacing whatever was loaded before.

    A malformed section raises and leaves the earlier settings in place.
    """
    global _sections
    # one level copied: inject() adds keys to a section and must not write into the caller's mapping
    _sections = {k: (dict(v) if isinstance(v, dict) else v) for k, v in extract_sections(params).items()}
    _injected.clear()


def loaded_sections() -> dict:
    """A copy of the loaded ``primus_diffusion_*`` sections (for logging the run's configuration)."""
    return {k: dict(v or {}) for k, v in _sections.items()}


def declare(section: str, *keys: str) -> None:
    """Record that code reads ``section.<key>`` for each of ``keys``."""
    if not section.startswith(SECTION_PREFIX):
        raise ValueError(f"{section} is not a {SECTION_PREFIX}* section")
    _declared.setdefault(section, set()).update(keys)


def declare_removed(section: str, key: str, reason: str) -> None:
    """Record that ``section.key`` was removed; setting it fails ``validate()`` with ``reason`` (not just 'unknown')."""
    _removed[(section, key)] = reason


def undeclared() -> List[str]:
    """Loaded settings no module declared, sorted; a whole unknown section is listed by name."""
    unknown: List[str] = []
    for name in sorted(_sections):
        keys = _declared.get(name)
        if keys is None:
            unknown.append(name)
        else:
            unknown.extend(f"{name}.{key}" for key in sorted(_sections[name] or {}) if key not in keys)
    return unknown


def validate() -> None:
    """Raise ``ValueError`` listing every loaded setting that no module declared."""
    removed = [
        f"{name}.{key}: {reason}"
        for (name, key), reason in sorted(_removed.items())
        if key in (_sections.get(name) or {})
    ]
    if removed:
        raise ValueError("removed primus_diffusion option(s): " + "; ".join(removed))
    unknown = undeclared()
    if unknown:
        raise ValueError(
            "unknown primus_diffusion option(s): "
            + ", ".join(unknown)
            + ". Check the spelling; a misspelled option would otherwise be ignored."
        )


def get(path: str, default: Any = None) -> Any:
    """The value at ``section.key`` (dotted), or ``default`` when unset or null."""
    current: Any = _sections
    for part in path.split("."):
        if not isinstance(current, dict) or current.get(part) is None:
            return default
        current = current[part]
    return current


def explicit(path: str) -> bool:
    """True when the user set ``section.key`` (a value that :func:`inject` wrote does not count, and an empty string
    counts as unset, as it does for :func:`string`)."""
    return path not in _injected and not _blank(get(path))


def inject(path: str, value: Any) -> None:
    """Write a resolved default at ``section.key`` (the perf policy; creates the section). The value is marked as not
    explicit, so a second resolution over the same loaded sections still sees what the user actually set."""
    section, _, key = path.partition(".")
    if not key or not section.startswith(SECTION_PREFIX):
        raise ValueError(f"{path} is not a {SECTION_PREFIX}<area>.<key> path")
    _sections.setdefault(section, {})
    if _sections[section] is None:
        _sections[section] = {}
    _sections[section][key] = value
    _injected.add(path)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def flag(path: str, default: bool = False) -> bool:
    """A boolean setting; raises on a value that is neither true nor false."""
    value = get(path)
    if _blank(value):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"{path} must be true or false, got {value!r}")


def integer(path: str, default: Optional[int]) -> Optional[int]:
    """An integer setting; raises rather than falling back on a malformed value."""
    value = get(path)
    if _blank(value):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{path} must be an integer, got {value!r}")
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{path} must be an integer, got {value!r}") from exc


def number(path: str, default: Optional[float]) -> Optional[float]:
    """A float setting; raises on a malformed value."""
    value = get(path)
    if _blank(value):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{path} must be a number, got {value!r}")
    try:
        return float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{path} must be a number, got {value!r}") from exc


def string(path: str, default: str) -> str:
    """A string setting, with empty treated as unset."""
    value = get(path)
    if _blank(value):
        return default
    return str(value).strip()


def reset_for_tests() -> None:
    """Clear the loaded sections (tests only). Declarations are made by imports and are kept; use
    :func:`snapshot_declarations` / :func:`restore_declarations` to isolate a test that declares."""
    _sections.clear()
    _injected.clear()


# ``_removed`` is declared at import like ``_declared`` but is not part of snapshot/restore_declarations: tests
# that isolate declarations never add removed options, and a removed option must keep failing in every test.
def snapshot_declarations() -> dict:
    return {k: set(v) for k, v in _declared.items()}


def restore_declarations(state: dict) -> None:
    _declared.clear()
    _declared.update({k: set(v) for k, v in state.items()})
