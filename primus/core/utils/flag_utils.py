###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Strict yes/no parsing of config values (a YAML value from an environment substitution other
than true/false stays a string, which plain truthiness would read as True).

Shared by all models."""

import numbers

__all__ = ["FALSE_TEXT", "TRUE_TEXT", "bool_flag", "config_flag", "is_unset"]

TRUE_TEXT = ("1", "true", "yes", "on")
FALSE_TEXT = ("0", "false", "no", "off")


def is_unset(value) -> bool:
    """None or a blank string (an unset env-substituted value): the one "unset" rule."""
    return value is None or (isinstance(value, str) and not value.strip())


def _parse(value):
    """``value`` as a bool, or None when it is not one of the accepted forms."""
    if isinstance(value, bool):
        return value
    if getattr(getattr(value, "dtype", None), "kind", None) == "b" and getattr(value, "ndim", None) == 0:
        return bool(value)  # np.bool_ (not a numbers.Integral)
    if isinstance(value, numbers.Integral) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in TRUE_TEXT:
            return True
        if text in FALSE_TEXT:
            return False
    return None


def bool_flag(value, key, default=False) -> bool:
    """A boolean config key (``key``) as a bool.

    * None or a blank string (unset, or an unset env-substituted value): ``default``, parsed by
      these same rules (a None or blank default is False);
    * a bool: as is; a numpy bool (``np.bool_``): converted with ``bool()`` (a torch tensor is not
      a config value and is refused like any other non-boolean);
    * the ints 0 / 1: False / True;
    * a string: true for 1 / true / yes / on, false for 0 / false / no / off (any case, surrounding
      whitespace stripped).

    Anything else (e.g. a typo such as ``"ture"``, ``"none"``, ``2``, ``1.0``) raises ValueError
    naming ``key``: a typo must not silently turn a feature on or off.

    ``default`` is parsed only when the value is unset (a set value is parsed and returned without
    looking at the default). A bad default is a
    bug in the calling code: when it is read, its ValueError says so instead of blaming the
    config value of ``key``."""
    if is_unset(value):
        if is_unset(default):
            return False
        parsed = _parse(default)
        if parsed is None:
            raise ValueError(
                f"bool_flag: {key}=<unset>; the calling code's default {default!r} for it is not a boolean "
                "(a bug in the calling code, not in the config)"
            )
        return parsed
    parsed = _parse(value)
    if parsed is None:
        raise ValueError(
            f"{key}={value!r} is not a boolean: use true / false (also yes / no, on / off, 1 / 0)"
        )
    return parsed


def config_flag(config, key, default) -> bool:
    """The boolean ``key`` of a config or args namespace, read with ``getattr``, parsed with :func:`bool_flag`:
    ``default`` when it has no such attribute or it is unset (e.g. YAML ``~`` or an unset env
    value), so a default-on feature is not turned off by an empty value; ``"false"`` / ``"0"``
    are False and a typo raises ValueError. For a dict or other Mapping use
    ``bool_flag(mapping.get(key), key, default)``: ``getattr`` does not look into it."""
    return bool_flag(getattr(config, key, None), key, default)
