###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import copy
import functools
import os
import re

from primus.core.config.merge_utils import deep_merge

ENV_PATTERN = re.compile(r"\${([^:{}]+)(?::([^}]*))?}")
# Matches floats like: 1.2, .5, 1., 1e5, 1.2e-5, -1.2
FLOAT_PATTERN = re.compile(r"^-?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")
_BOOL_MAP = {"true": True, "false": False}


def parse_yaml(path: str) -> dict:
    """Load YAML with env replacement and extends merging."""
    cfg = _load_yaml(path)
    if cfg is None:
        raise ValueError(f"YAML configuration file '{path}' is empty or invalid.")
    cfg = _resolve_env(cfg)
    cfg = _apply_extends(path, cfg)  # Apply extends inheritance with deep merge
    return cfg


# ================================================================
# 1. Load YAML
# ================================================================
@functools.lru_cache(maxsize=512)
def _parse_text(text: str):
    """Parse one YAML document, memoised on its text.

    A projection sweep (and the tuning agent) loads the same handful of preset
    files for every candidate, and parsing them was most of the cost of one.
    The key is the file's content rather than its path and mtime, so a file
    rewritten in place -- even within one timestamp tick -- is never served stale.

    libyaml's parser feeds the same resolver and SafeConstructor as the
    pure-Python SafeLoader, so it builds the same objects several times faster;
    PyYAML built without libyaml has no CSafeLoader and uses the Python one.
    """
    import yaml

    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _load_yaml(path: str):
    import yaml

    with open(path, "r") as f:
        text = f.read()
    try:
        doc = _parse_text(text)
    except yaml.YAMLError:
        # Anything the fast path rejects goes through the original loader, read
        # from the file so the error names it: same result or same error as before.
        with open(path, "r") as f:
            return yaml.load(f, Loader=yaml.SafeLoader)
    # Callers own what they get back; the cached document is never handed out.
    return copy.deepcopy(doc)


# ================================================================
# 2. Resolve environment variables
# ================================================================
def _resolve_env(obj):
    if isinstance(obj, dict):
        return {k: _resolve_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env(v) for v in obj]
    if isinstance(obj, str):
        return _resolve_env_in_string(obj)
    return obj


def _resolve_env_in_string(s: str):
    """
    Replace environment variable patterns in a string.

    This function replaces `${VAR}` and `${VAR:default}` patterns in the input string
    with the value of the corresponding environment variable, or a default value if provided.

    Parameters
    ----------
    s : str
        The input string possibly containing environment variable patterns.

    Returns
    -------
    str, bool, int, or float
        The resolved value.
        - If environment variable substitution occurs:
            - If the resulting string is ``true``/``false`` (case-insensitive), it is converted to bool.
            - If the resulting string represents a number, it is converted to int or float.
            - Otherwise, returns the substituted string.
        - If no substitution occurs: returns the original string unchanged (even if it looks numeric).

    Raises
    ------
    ValueError
        If a required environment variable is not set and no default is provided.

    Examples
    --------
    >>> os.environ["FOO"] = "bar"
    >>> _resolve_env_in_string("Value: ${FOO}")
    'Value: bar'
    >>> _resolve_env_in_string("Value: ${MISSING:default}")
    'Value: default'
    >>> _resolve_env_in_string("${NUM}")
    # If os.environ["NUM"] = "42", returns 42 (int)
    42
    """

    def replace_match(m):
        var, default = m.group(1), m.group(2)

        # ${VAR} → must exist
        if default is None:
            if var not in os.environ:
                raise ValueError(f"Environment variable '{var}' is required but not set.")
            return os.environ[var]

        # ${VAR:default} → use default
        return os.environ.get(var, default)

    replaced = ENV_PATTERN.sub(replace_match, s)
    return _try_scalar(replaced) if replaced != s else replaced


def _try_scalar(v: str):
    """
    Attempt to convert a string value to bool, int, or float.
    Returns the original string if conversion fails.
    """
    # 1. Boolean check (whole-string, case-insensitive)
    lowered = v.lower()
    if lowered in _BOOL_MAP:
        return _BOOL_MAP[lowered]

    # 2. Integer check
    if re.fullmatch(r"-?\d+", v):
        return int(v)

    # 3. Float check using regex to avoid exceptions for non-numeric strings
    if FLOAT_PATTERN.fullmatch(v):
        try:
            return float(v)
        except ValueError:
            return v

    # 4. Return original string
    return v


# ================================================================
# 3. extends: preset composition (deep merge overlay)
# ================================================================
def _apply_extends(path: str, cfg: dict):
    """
    New preset system:

        extends:
          - preset1.yaml
          - preset2.yaml

    A lone preset may also be given as a scalar: ``extends: preset1.yaml``.

    merge order:
        result = deep_merge(preset1, preset2)
        result = deep_merge(result, current_cfg)
    """
    if "extends" not in cfg:
        return cfg

    merged = {}

    extends = cfg["extends"]
    # A single preset may be written as a scalar. Without this, iterating the
    # string walks it character by character and reports a missing file named
    # after its first letter.
    if isinstance(extends, str):
        extends = [extends]

    for ext in extends:
        ext_path = os.path.join(os.path.dirname(path), ext)
        ext_cfg = parse_yaml(ext_path)
        merged = deep_merge(merged, ext_cfg)  # later preset overrides earlier

    local_cfg = {k: v for k, v in cfg.items() if k != "extends"}

    merged = deep_merge(merged, local_cfg)  # current file highest priority

    return merged
