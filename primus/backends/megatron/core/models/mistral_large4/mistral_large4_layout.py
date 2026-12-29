###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4 per-layer layout rules, shared by the config, the layer specs, the converter
and the patches. No Megatron import (the patches load before Megatron is on the path); the
tracker name comes from native_convert_common (torch and the standard library only)."""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
import numbers
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from typing import List

# torch and the standard library only (no Megatron): the module stays importable before Megatron
from primus.backends.megatron.checkpoint.native_convert_common import TRACKER_FILENAME
from primus.core.utils.flag_utils import FALSE_TEXT, TRUE_TEXT, config_flag, is_unset

__all__ = [
    "DEFAULT_FIRST_K_DENSE_REPLACE",
    "INDEXER_FULL",
    "INDEXER_SHARED",
    "experts_on_turbo_grouped_gemm",
    "first_k_dense_count",
    "holds_megatron_checkpoint",
    "is_mistral_large4_args",
    "is_mistral_large4_run",
    "is_unset",
    "kv_carrier_rows",
    "turbo_enabled",
    "MODEL_TYPE",
    "RUN_MARK",
    "live_megatron_args",
    "LAYER_LISTS",
    "LIST_KINDS",
    "check_kv_sources",
    "check_layer_list",
    "hf_layer_lists",
    "kv_carrier_needed",
    "kv_sharing_active",
    "moe_layer_freq_list",
    "normalize_precision_format",
    "num_hidden_layers",
    "precision_format_set",
    "whole_number",
    "normalize_layer_list",
    "text_config",
    "cut_layout_config",
    "write_layout_config",
]

# the Primus model_type of this model (presets, patches, model provider)
MODEL_TYPE = "mistral_large4"


# set on Megatron's args by the model builder: marks this model's run after Megatron's get_model has
# replaced args.model_type with its ModelType enum (read by training-time patches)
RUN_MARK = "_primus_mistral_large4_run"


def live_megatron_args():
    """Megatron's global args, or None when this process has set none: Megatron's global_vars not
    imported (a run that set global args has imported it; read from ``sys.modules``, never
    imported here) or its args not initialised (``get_args`` asserts). The one "which run is live"
    lookup of this model's patches."""
    global_vars = sys.modules.get("megatron.training.global_vars")
    if global_vars is None:
        return None
    try:
        return global_vars.get_args()
    except AssertionError:  # Megatron's "args is not initialized"
        return None


def is_mistral_large4_args(args) -> bool:
    """This model's run, from an args / params namespace (the Primus ``model_type`` key). One check
    for the setup / before_train patches, which read the module params (``get_args(ctx)``); the
    build_args patches pass those params through ``_param`` the same way."""
    return getattr(args, "model_type", None) == MODEL_TYPE


def is_mistral_large4_run(args) -> bool:
    """``args`` are this model's run: the Primus ``model_type`` string (``is_mistral_large4_args``),
    or the builder's ``RUN_MARK``. Megatron's ``get_model`` replaces ``args.model_type`` with its
    ``ModelType`` enum before training and any save, so on the live global args only the mark (set
    by the model builder) identifies this model. The one predicate of the save-layout and PP
    wire-shape patches."""
    return is_mistral_large4_args(args) or bool(getattr(args, RUN_MARK, False))


# the copy of the release's config.json the converter writes beside a converted checkpoint (next to
# Megatron's tracker file), so a fine-tune started from that checkpoint reads the per-layer layout
# of the checkpoint it loads, not the preset's
CHECKPOINT_CONFIG_NAME = "mistral_large4_config.json"


def holds_megatron_checkpoint(path) -> bool:
    """``path`` is a directory with Megatron's tracker file (``TRACKER_FILENAME``; Megatron reads a
    checkpoint only through it). Without it Megatron only warns and
    starts from random weights: the load == save auto-resume pattern on its first run, a mistyped
    or stale path, a ``release/`` or ``iter_N/`` subdirectory, or the empty output directory of a
    failed conversion."""
    # an empty path (also Path(""), which is truthy and means ".", or "./") is no checkpoint,
    # not the CWD
    text = "" if path is None else str(path).strip()
    if not text or os.path.normpath(text) == ".":
        return False
    return os.path.isfile(os.path.join(text, TRACKER_FILENAME))


def checkpoint_iteration_dir(path, step=None):
    """The iteration directory of the checkpoint in ``path`` that Megatron loads or just saved:
    ``iter_<step:07d>`` for an explicit ``step`` (``ckpt_step``), else the tracker's
    (``TRACKER_FILENAME``: a number, or ``release``); None when ``path`` holds no tracker, the tracker
    cannot be read, or the directory does not exist."""
    if not holds_megatron_checkpoint(path):
        return None
    base = os.path.expanduser(str(path).strip())
    if step is None:
        try:
            with open(os.path.join(base, TRACKER_FILENAME)) as f:
                text = f.read().strip()
        except OSError:
            return None
        if text == "release":
            sub = "release"
        elif text.isdigit():
            sub = f"iter_{int(text):07d}"
        else:
            return None
    else:
        sub = f"iter_{int(step):07d}"
    d = os.path.join(base, sub)
    return d if os.path.isdir(d) else None


# false-like texts (flag_utils.FALSE_TEXT) and the YAML null spellings: not a precision format
_UNSET_FORMAT_TEXT = tuple(FALSE_TEXT) + ("none", "null", "~")
# the format names each precision arg takes: Megatron's fp8 formats (e4m3, hybrid) and its fp4
# format (e2m1). FP4 recipe names (nvfp4, mxfp4) belong to fp4_recipe, not fp4, and are refused
# here. This model refuses FP4 training in the model config, so only the fp8 names are suggested
PRECISION_FORMATS = {"fp8": ("e4m3", "hybrid"), "fp4": ("e2m1",)}
KNOWN_PRECISION_FORMATS = PRECISION_FORMATS["fp8"] + PRECISION_FORMATS["fp4"]
_NO_FORMAT_HINT = "set an FP8 format such as 'e4m3' or 'hybrid', or leave it unset (FP4 training is refused)"
_NO_FP4_HINT = "leave fp4 unset: FP4 training is refused for this model"


def _format_hint(kind):
    """The refusal hint for ``kind``: an FP8 format for fp8 (or no kind); for fp4, leave it unset."""
    return _NO_FP4_HINT if kind == "fp4" else _NO_FORMAT_HINT


def normalize_precision_format(value, kind="fp8"):
    """An ``fp8`` / ``fp4`` value as Megatron must see it: None when ``precision_format_set`` reads
    it as not set (None, blank or false-like text, False, 0), so Megatron's ``if args.fp8:`` and
    this model's patches agree; else the known format name, stripped and lower-cased (Megatron and
    Transformer Engine compare it exactly, e.g. with ``'e4m3'``). Anything else is refused by
    ``precision_format_set`` (``kind`` as there)."""
    if not precision_format_set(value, kind):
        return None
    # precision_format_set returns True only for a known format name (a string)
    return value.strip().lower()


def precision_format_set(value, kind="fp8") -> bool:
    """Whether an ``fp8`` / ``fp4`` arg names a format (e.g. ``e4m3``, ``hybrid``): unset (None,
    blank text) and false-like text from an env-substituted value (``false``, ``0``, ``no``,
    ``off``, ``none``, ``null``) count as not set, so such a string does not switch a BF16 run onto
    a low-precision path by truthiness. True-like text (``true``, ``1``, ``yes``, ``on``) and a bool
    or a number are not format names: ``False`` / 0 are
    not set, and ``True`` or another number is refused (``fp8: true`` names no format; Megatron
    expects e.g. ``e4m3`` or ``hybrid``). A text that is none of these must be a known format
    name for ``kind`` (``"fp8"``, the default, or ``"fp4"``: ``PRECISION_FORMATS[kind]``, so
    ``fp8: nvfp4`` is refused; ``kind=None`` accepts any of ``KNOWN_PRECISION_FORMATS``); a
    misspelled one is refused. The build_args patch
    ``megatron.mistral_large4.precision_format`` sets a not-set value to None in the args
    (``normalize_precision_format``), so Megatron reads it as off too."""
    if kind is not None and kind not in PRECISION_FORMATS:
        raise ValueError(f"precision_format_set: kind {kind!r} is not one of {sorted(PRECISION_FORMATS)}")
    name = kind or "fp8 / fp4"
    known = PRECISION_FORMATS[kind] if kind else KNOWN_PRECISION_FORMATS
    if is_unset(value):
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in TRUE_TEXT:  # a boolean, not a format name
            # an env-substituted ``true`` / ``1`` / ``yes`` / ``on``: refused like True and 1
            raise ValueError(
                f"Mistral Large 4: {name} = {value!r} names no precision format; {_format_hint(kind)}"
            )
        if text in _UNSET_FORMAT_TEXT:
            return False
        if text not in known:
            # a misspelled name (e.g. 'e4m3x'), or another precision's (fp8: nvfp4), would reach
            # Megatron and Transformer Engine as is
            raise ValueError(
                f"Mistral Large 4: {name} = {value!r} is not a known {name} precision format "
                f"({', '.join(known)}); {_format_hint(kind)}"
            )
        return True
    if getattr(getattr(value, "dtype", None), "kind", None) == "b" and getattr(value, "ndim", None) == 0:
        value = bool(value)  # np.bool_ (not a numbers.Number): read as a bool, as bool_flag does
    if isinstance(value, (bool, numbers.Number)) and not value:
        return False
    # any other value (True, a non-zero number incl. numpy scalars, a list, a dict) names no format
    raise ValueError(f"Mistral Large 4: {name} = {value!r} names no precision format; {_format_hint(kind)}")


def turbo_enabled(cfg) -> bool:
    """Primus-Turbo modules may be used: ``enable_primus_turbo`` set and ``primus_turbo``
    installed, the gate of the shared ``megatron.turbo.*`` patches (``is_primus_turbo_can_patch``).
    Without it the layer specs read every ``use_turbo_*`` switch as off."""
    return (
        config_flag(cfg, "enable_primus_turbo", False)
        and importlib.util.find_spec("primus_turbo") is not None
    )


def experts_on_turbo_grouped_gemm(cfg) -> bool:
    """Whether the layer specs build the routed experts on Primus-Turbo's grouped GEMM
    (``PrimusGroupedMLP``): Primus-Turbo enabled (``turbo_enabled``), ``use_turbo_grouped_gemm`` and
    ``moe_grouped_gemm``. Otherwise they run on TE GEMMs (``SequentialMLP``, or TE's grouped GEMM)."""
    return (
        turbo_enabled(cfg)
        and config_flag(cfg, "use_turbo_grouped_gemm", False)
        and config_flag(cfg, "moe_grouped_gemm", False)
    )


# dense MLP on the first layers, then MoE (the release: 1)
DEFAULT_FIRST_K_DENSE_REPLACE = 1


def kv_carrier_rows(seq_len: int, kv_lora_rank: int, hidden_size: int) -> int:
    """Rows the shared KV latent adds to the pipeline P2P tensor: the hidden states ``[s, b, h]``
    are followed by each sample's latent ``[s, kv_lora_rank]`` packed densely into
    ``ceil(s * kv_lora_rank / h)`` rows of width ``h`` (the last one zero-padded). The decoder
    block (sender and receiver) and the PP shape patch (buffer size) both use this one rule."""
    for name, v in (("seq_len", seq_len), ("kv_lora_rank", kv_lora_rank), ("hidden_size", hidden_size)):
        if (
            isinstance(v, bool)
            or not isinstance(v, numbers.Integral)
            or v < 0
            or (v == 0 and name == "hidden_size")
        ):
            raise ValueError(
                f"kv_carrier_rows: {name} {v!r} is not a non-negative whole number (hidden_size > 0)"
            )
    s, r, h = int(seq_len), int(kv_lora_rank), int(hidden_size)
    return -(-s * r // h)


# the per-layer lists of a release config.json
LAYER_LISTS = ("no_rope_layers", "indexer_types", "kv_source_layers")
# the two indexer_types values: a layer with its own DSA indexer, or one reusing the previous top-k
INDEXER_FULL = "full"
INDEXER_SHARED = "shared"
# a config.json that omits a list means the HF config's default for it
_HF_LIST_DEFAULTS = {
    "no_rope_layers": lambda n: [1] * n,  # every layer applies rope
    "kv_source_layers": lambda n: list(range(n)),  # every layer its own KV
    "indexer_types": lambda n: [INDEXER_FULL] * n,  # every layer its own indexer
}


# entry type and allowed values of each per-layer list (None: any value of that type)
LIST_KINDS = {
    "no_rope_layers": (int, (0, 1)),
    "indexer_types": (str, (INDEXER_FULL, INDEXER_SHARED)),
    "kv_source_layers": (int, None),
}


def check_layer_list(name: str, value: List) -> List:
    """``value`` (already a list of the right type) has only the values ``name`` allows, and an
    ``indexer_types`` list does not start with "shared" (layer 0 has no top-k to reuse)."""
    allowed = LIST_KINDS[name][1]
    if allowed is not None:
        for i, v in enumerate(value):
            if v not in allowed:
                raise ValueError(f"{name}[{i}] = {v!r}; expected one of {list(allowed)}")
    if name == "indexer_types" and value and value[0] == INDEXER_SHARED:
        # the model config's rule too: a shared layer reuses the top-k of an earlier full layer
        raise ValueError("indexer_types[0] is 'shared': layer 0 has no earlier top-k to reuse")
    return value


def check_kv_sources(kv_source_layers: List[int], no_rope_layers: List[int] = None) -> List[int]:
    """``kv_source_layers`` follows the KV-sharing rule: layer ``i`` reuses the KV of itself or of an
    earlier layer ``s`` (``0 <= s <= i``) that owns its KV (``kv_source_layers[s] == s``), and, with
    ``no_rope_layers``, of a layer of the same rope / NoPE kind. Raises ValueError otherwise. One
    rule for the model config, the converter and the patches (the PP wire size depends on it)."""
    if no_rope_layers is not None and len(no_rope_layers) < len(kv_source_layers):
        raise ValueError(
            f"no_rope_layers has {len(no_rope_layers)} entries, fewer than the {len(kv_source_layers)} of "
            "kv_source_layers"
        )
    for i, s in enumerate(kv_source_layers):
        if s < 0 or s > i:
            raise ValueError(
                f"kv_source_layers[{i}] = {s} breaks the rule 0 <= s <= {i} (a layer reuses only the KV of "
                "itself or of an earlier layer)"
            )
        if kv_source_layers[s] != s:
            raise ValueError(
                f"kv_source_layers[{i}] = {s}, but layer {s} does not own its KV "
                f"(kv_source_layers[{s}] = {kv_source_layers[s]}): a layer reuses only the KV of a layer "
                "that owns it"
            )
        if no_rope_layers is not None and s != i and no_rope_layers[s] != no_rope_layers[i]:
            raise ValueError(f"layer {i} reuses layer {s}'s KV but their rope/NoPE kinds differ")
    return kv_source_layers


def hf_layer_lists(t: dict):
    """``(lists, defaulted)``: the per-layer lists of the text config ``t``, each the config's own
    or, when it omits it, the HF default for ``num_hidden_layers`` layers (no NoPE layers, no
    sharing); ``defaulted`` names the lists that took the default. One policy for the converter
    and the training-side patch."""
    n = num_hidden_layers(t)
    lists, defaulted = {}, []
    for k in LAYER_LISTS:
        v = t.get(k)
        if not is_unset(v):
            # the same parsing and checks as the model config (type, length >= num_hidden_layers,
            # allowed values): a string is a list literal, not a sequence of characters
            lists[k] = check_layer_list(k, normalize_layer_list(v, n, k, LIST_KINDS[k][0]))
        else:
            lists[k] = _HF_LIST_DEFAULTS[k](n)
            defaulted.append(k)
    check_kv_sources(lists["kv_source_layers"], lists["no_rope_layers"])
    return lists, defaulted


def cut_layout_config(cfg: dict, num_layers: int) -> dict:
    """A copy of the release ``config.json`` dict ``cfg`` cut to its first ``num_layers`` layers:
    ``num_hidden_layers`` set to ``num_layers`` and every per-layer list present cut to that length
    (in ``text_config`` when the release has one), so a checkpoint trained at that depth carries the
    layout of the layers it holds. ``num_layers`` above the config's depth is refused."""
    out = json.loads(json.dumps(cfg))  # a deep copy of plain JSON data
    t = text_config(out)
    n = whole_number(num_layers)
    if n is None or n < 1:
        # the same rule as num_hidden_layers: a copy no reader accepts is not written
        raise ValueError(f"num_layers {num_layers!r} must be a whole number > 0")
    have = num_hidden_layers(t)
    if n > have:
        raise ValueError(f"num_layers {n} exceeds the config's num_hidden_layers {have}")
    # the dense prefix must fit the cut (the readers refuse first_k_dense_replace > num_layers
    # when there are routed experts): such a cut is refused here, not written as a copy no reader takes
    moe_layer_freq_list(t.get("first_k_dense_replace"), n, t.get("n_routed_experts"))
    t["num_hidden_layers"] = n
    if t is not out and "num_hidden_layers" in out:
        # a top-level depth beside text_config: kept consistent with it
        out["num_hidden_layers"] = n
    for k in LAYER_LISTS + ("layer_types", "mlp_layer_types"):
        v = t.get(k)
        if isinstance(v, str) and not is_unset(v):
            # a list literal (env-substituted): parsed as the readers parse it (normalize_layer_list's
            # error naming the key for a malformed or non-literal string), then cut
            try:
                v = ast.literal_eval(v.strip())
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as e:
                raise ValueError(f"{k}: {v!r} is not a list literal") from e
            if not isinstance(v, (list, tuple)):
                # a literal that is not a list (e.g. '5'): refused here, as the readers
                # (normalize_layer_list) refuse it, not written into the copy
                raise ValueError(f"{k}: expected a per-layer list, got {t.get(k)!r}")
        if isinstance(v, (list, tuple)):
            t[k] = list(v)[:n]
    # the readers' own checks (types, values, length, sharing sources) on the cut lists: a copy no
    # reader accepts is refused here, not written for a later fine-tune to fail on
    hf_layer_lists(t)
    return out


# the common default umask, used when the process umask cannot be read without changing it
_DEFAULT_UMASK = 0o022


def _process_umask() -> int:
    """The process umask, read from ``/proc/self/status`` (Linux) without changing it; where that
    cannot be read, ``_DEFAULT_UMASK``. ``os.umask`` has no read-only form, and setting and
    restoring it would race with other threads creating files (e.g. the async checkpoint writer)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        # no /proc (not Linux) or an unexpected format: the default below
        pass
    return _DEFAULT_UMASK


def write_layout_config(cfg: dict, save_dir: str) -> str:
    """Write ``cfg`` as ``CHECKPOINT_CONFIG_NAME`` in ``save_dir``: a unique temporary file in the
    same directory (``tempfile.mkstemp``), flushed and fsynced, given the mode a plain ``open``
    would give (``0o666`` minus the process umask: ``mkstemp`` creates ``0o600``, which another
    user or service account resuming from a shared checkpoint directory could not read), then
    ``os.replace`` and an fsync of the directory (best effort: some file systems refuse a
    directory fsync). A reader sees the old file or the new one, never a partial one, also after a
    crash. The one writer of the layout copy, used by the converter and by training saves.
    Returns the path written."""
    os.makedirs(save_dir, exist_ok=True)
    dst = os.path.join(save_dir, CHECKPOINT_CONFIG_NAME)
    fd, tmp = tempfile.mkstemp(prefix=f".{CHECKPOINT_CONFIG_NAME}.", suffix=".tmp", dir=save_dir)
    try:
        try:
            os.fchmod(fd, 0o666 & ~_process_umask())
            f = os.fdopen(fd, "w")
        except BaseException:
            os.close(fd)
            raise
        with f:
            json.dump(cfg, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    try:
        dir_fd = os.open(save_dir, os.O_RDONLY)
    except OSError:
        # the directory cannot be opened for its fsync (best effort): the file is in place
        return dst
    try:
        os.fsync(dir_fd)
    except OSError:
        # some file systems refuse fsync on a directory; the file itself is already synced
        pass
    finally:
        os.close(dir_fd)
    return dst


def text_config(cfg: dict) -> dict:
    """The text decoder's settings of a release ``config.json``: ``text_config`` when present and not
    None, else the top level (None counts as absent). A ``text_config`` that is set (not None) but
    is not a non-empty dict raises ValueError (rather than the top level being read in its place)."""
    if "text_config" not in cfg or cfg["text_config"] is None:
        return cfg
    t = cfg["text_config"]
    if not isinstance(t, dict) or not t:
        raise ValueError(f"config.json text_config {t!r} is not a non-empty dict")
    return t


def normalize_layer_list(value, num_layers: int, name: str, kind=int, default=None) -> List:
    """A per-layer list from a sequence (a list, a tuple, an OmegaConf ListConfig), a python-literal
    string, or None or a blank string (``default`` per layer; a blank string is an unset
    env-substituted value, as for ``is_unset``). Integer entries of any integral type (e.g. numpy
    ints) are taken as int.

    A longer list is cut to ``num_layers`` (a depth-reduced run takes the release's first
    layers), with a warning (once per list, length and depth in a process), so a list written for another layer count
    does not go unnoticed; a shorter one, or anything that is not a sequence, raises ValueError
    naming ``name``."""
    if isinstance(num_layers, bool) or not isinstance(num_layers, numbers.Integral) or num_layers < 0:
        raise ValueError(f"{name}: num_layers {num_layers!r} is not a non-negative whole number")
    if is_unset(value):
        if default is None:
            raise ValueError(f"{name}: not given and no default per layer")
        value = [default(i) for i in range(num_layers)] if callable(default) else [default] * num_layers
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as e:
            raise ValueError(f"{name}: {value!r} is not a list literal") from e
    if hasattr(value, "tolist") and getattr(value, "ndim", None) == 1:
        value = value.tolist()  # a 1-d numpy array (or tensor): its entries as Python numbers
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name}: expected a per-layer list, got {value!r}")
    value = list(value)
    entry_type = numbers.Integral if kind is int else kind
    if not all(isinstance(v, entry_type) and not isinstance(v, bool) for v in value):
        raise ValueError(f"{name}: entries of {value!r} are not all {kind.__name__}")
    if kind is int:
        value = [int(v) for v in value]
    if len(value) < num_layers:
        raise ValueError(f"{name} has {len(value)} entries, fewer than num_layers={num_layers}")
    if len(value) > num_layers and (name, len(value), num_layers) not in _CUT_WARNED:
        # once per (list, length, depth) and process: the config, each block stage and the patches
        # normalise the same list
        _CUT_WARNED.add((name, len(value), num_layers))
        logging.getLogger(__name__).warning(
            "%s has %d entries; using the first %d (num_layers) and dropping the last %d. Expected for a "
            "depth-reduced run; otherwise the list was written for another layer count",
            name,
            len(value),
            num_layers,
            len(value) - num_layers,
        )
    return value[:num_layers]


# the cuts normalize_layer_list has warned about in this process
_CUT_WARNED = set()


def whole_number(value):
    """``value`` as an int when it is an int, an integral float (2.0) or an integral decimal string
    ("2", "2.0": an env-substituted YAML number; parsed exactly, no exponent form); None otherwise
    (a bool, 2.7, "x", "1e3")."""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        # float and numpy floats of any width (np.float32 is not a float subclass)
        value = float(value)
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        m = re.fullmatch(r"\s*([+-]?[0-9]+)(?:\.0*)?\s*", value)
        return int(m.group(1)) if m else None
    return None


def num_hidden_layers(t: dict) -> int:
    """The text config ``t``'s ``num_hidden_layers`` as a whole number > 0 (``whole_number``: 4.0 and
    "4" are taken, 4.7 and "x" refused), with ValueError naming it; the one parse for the converter
    and the training-side patch."""
    if t.get("num_hidden_layers") is None:
        raise ValueError("the text config has no num_hidden_layers")
    n = _whole_count(t["num_hidden_layers"], "num_hidden_layers")
    if n <= 0:
        raise ValueError(f"num_hidden_layers {t['num_hidden_layers']!r} must be > 0")
    return n


def _whole_count(value, name: str) -> int:
    """``value`` as a non-negative int (``whole_number``); ValueError naming ``name`` otherwise."""
    k = whole_number(value)
    if k is None or k < 0:
        raise ValueError(f"{name} {value!r} is not a whole number (it must be >= 0)")
    return k


def first_k_dense_count(value) -> int:
    """``first_k_dense_replace`` as a count >= 0: None or a blank string (an unset env-substituted
    value) is the release's 1; an int, an integral string ("2") or an integral float (2.0) is
    taken; anything else (2.7, "x", a bool, a negative count) raises ValueError naming the key."""
    if is_unset(value):
        return DEFAULT_FIRST_K_DENSE_REPLACE
    return _whole_count(value, "first_k_dense_replace")  # "2" and "2.0" (env-substituted) too


def moe_layer_freq_list(first_k_dense_replace, num_layers: int, num_experts) -> List[int]:
    """Per-layer MoE pattern (1 = MoE, 0 = dense): the first ``first_k_dense_replace`` layers
    dense (None: the release's 1), the rest MoE; all dense without experts (``num_experts`` None
    or 0). The one rule the preset patch, the layer specs and the converter share."""
    n = _whole_count(num_layers, "num_layers")
    # parsed first, so a bad value is refused whatever num_experts is
    first_k = first_k_dense_count(first_k_dense_replace)
    # no experts (unset, or a parsed count of 0): every layer dense; a set count is parsed first
    if is_unset(num_experts) or not _whole_count(num_experts, "num_experts"):
        return [0] * n
    # above num_layers: a mistyped depth or first_k_dense_replace, refused (it would build a dense
    # model where experts are set), as the model config refuses it (also for num_layers 0)
    if first_k > n:
        raise ValueError(
            f"Mistral Large 4: first_k_dense_replace {first_k} > num_layers {n} with num_experts set: "
            "no MoE layer would be built; use first_k_dense_replace <= num_layers"
        )
    # equal to num_layers (a depth-reduced cut keeping only the dense prefix): every layer dense.
    # The build_args patch (patch_mistral_large4_moe_layer_freq) warns about it once
    if first_k == n and (first_k, n) not in _ALL_DENSE_WARNED:
        # experts are set but no layer is MoE: said here too, for the converter / spec paths
        _ALL_DENSE_WARNED.add((first_k, n))
        logging.getLogger(__name__).warning(
            "Mistral Large 4: first_k_dense_replace %d == num_layers %d: every layer is dense although "
            "num_experts is set (no MoE layer is built)",
            first_k,
            n,
        )
    if n == 0:
        return []  # first_k_dense_replace 0 and no layers: nothing to build
    return [0] * first_k + [1] * (n - first_k)


# the (first_k_dense_replace, num_layers) pairs moe_layer_freq_list has warned about
_ALL_DENSE_WARNED = set()


def kv_sharing_active(kv_source_layers, num_layers: int, no_rope_layers=None) -> bool:
    """Whether any of the first ``num_layers`` layers reuses another layer's latent KV. The list is
    checked by ``check_kv_sources``, with the rope / NoPE kind rule when ``no_rope_layers`` is given
    (as the model config checks it). None or a blank string is unset: no sharing (the model
    config's default, each layer its own source). ``num_layers`` and ``no_rope_layers`` are
    checked first, either way."""
    n = _whole_count(num_layers, "num_layers")
    nope = None
    if not is_unset(no_rope_layers):
        # the model config's check too: 0 / 1 values only (checked whether or not KV is shared)
        nope = check_layer_list(
            "no_rope_layers", normalize_layer_list(no_rope_layers, n, "no_rope_layers", int)
        )
    if is_unset(kv_source_layers):
        return False
    srcs = check_kv_sources(normalize_layer_list(kv_source_layers, n, "kv_source_layers", int), nope)
    return any(s != i for i, s in enumerate(srcs))


def kv_carrier_needed(
    kv_source_layers, num_layers: int, pipeline_model_parallel_size, no_rope_layers=None
) -> bool:
    """Whether the pipeline P2P tensor carries the shared KV latent: ``[s + kv_carrier_rows(s, r, h), b, h]``.

    The decoder block (sender and receiver of the latent) and the PP shape patch (the size of
    the receive buffer) both decide with this one function, both passing ``no_rope_layers`` so the
    lists are checked by the model config's rule.

    It does not depend on how the layers are split: with PP > 1 every P2P tensor of the run
    carries the rows (zeros before the source layer has run), so an uneven split
    (``decoder_first/last_pipeline_num_layers``), a ``pipeline_model_parallel_layout`` and VPP
    chunks all get the same wire shape. Each built stage checks that its consumer layers can reach
    the latent (``MistralLarge4TransformerBlock._check_latent_reachable``); the unit tests run the
    carrier through even, uneven, VPP and layout splits.
    """
    pp = 1 if is_unset(pipeline_model_parallel_size) else pipeline_model_parallel_size
    pp = _whole_count(pp, "pipeline_model_parallel_size")
    if pp < 1:
        raise ValueError(f"pipeline_model_parallel_size {pipeline_model_parallel_size!r} must be >= 1")
    # the lists are checked whatever the PP size: a bad list fails on one stage as on many
    sharing = kv_sharing_active(kv_source_layers, num_layers, no_rope_layers)
    return pp > 1 and sharing
