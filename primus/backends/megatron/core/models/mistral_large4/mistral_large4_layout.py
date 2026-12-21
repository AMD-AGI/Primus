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
import logging
import numbers
import os
from collections.abc import Sequence
from typing import List

# torch and the standard library only (no Megatron): the module stays importable before Megatron
from primus.backends.megatron.checkpoint.native_convert_common import TRACKER_FILENAME
from primus.core.utils.flag_utils import config_flag, is_unset

__all__ = [
    "DEFAULT_FIRST_K_DENSE_REPLACE",
    "experts_on_turbo_grouped_gemm",
    "first_k_dense_count",
    "holds_megatron_checkpoint",
    "is_mistral_large4_args",
    "is_unset",
    "kv_carrier_rows",
    "turbo_enabled",
    "MODEL_TYPE",
    "RUN_MARK",
    "LAYER_LISTS",
    "LIST_KINDS",
    "check_kv_sources",
    "check_layer_list",
    "hf_layer_lists",
    "kv_carrier_needed",
    "kv_sharing_active",
    "moe_layer_freq_list",
    "precision_format_set",
    "normalize_layer_list",
    "text_config",
]

# the Primus model_type of this model (presets, patches, model provider)
MODEL_TYPE = "mistral_large4"


# set on Megatron's args by the model builder: marks this model's run after Megatron's get_model has
# replaced args.model_type with its ModelType enum (read by training-time patches)
RUN_MARK = "_primus_mistral_large4_run"


def is_mistral_large4_args(args) -> bool:
    """This model's run, from an args / params namespace (the Primus ``model_type`` key). One check
    for the setup / before_train patches, which read the module params (``get_args(ctx)``); the
    build_args patches pass those params through ``_param`` the same way."""
    return getattr(args, "model_type", None) == MODEL_TYPE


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


def precision_format_set(value) -> bool:
    """Whether an ``fp8`` / ``fp4`` arg names a format (e.g. ``e4m3``, ``hybrid``): unset (None,
    blank text) and false-like text from an env-substituted value (``false``, ``0``, ``no``,
    ``off``, ``none``, ``null``) count as not set, so such a string does not switch a BF16 run onto
    a low-precision path by truthiness."""
    if is_unset(value) or value is False:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "none", "null", "~")
    return bool(value)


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
# a config.json that omits a list means the HF config's default for it
_HF_LIST_DEFAULTS = {
    "no_rope_layers": lambda n: [1] * n,  # every layer applies rope
    "kv_source_layers": lambda n: list(range(n)),  # every layer its own KV
    "indexer_types": lambda n: ["full"] * n,  # every layer its own indexer
}


# entry type and allowed values of each per-layer list (None: any value of that type)
LIST_KINDS = {
    "no_rope_layers": (int, (0, 1)),
    "indexer_types": (str, ("full", "shared")),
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
    if name == "indexer_types" and value and value[0] == "shared":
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
    if "num_hidden_layers" not in t:
        raise ValueError("the text config has no num_hidden_layers")
    n = _whole_count(t["num_hidden_layers"], "num_hidden_layers")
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


def _whole_number(value):
    """``value`` as an int when it is an int, an integral float (2.0) or an integral string ("2",
    "2.0": an env-substituted YAML number); None otherwise (a bool, 2.7, "x")."""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            f = float(value.strip())
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    return None


def _whole_count(value, name: str) -> int:
    """``value`` as a non-negative int (``_whole_number``); ValueError naming ``name`` otherwise."""
    k = _whole_number(value)
    if k is None or k < 0:
        raise ValueError(f"{name} {value!r} is not a non-negative whole number")
    return k


def first_k_dense_count(value) -> int:
    """``first_k_dense_replace`` as a count >= 0: None or a blank string (an unset env-substituted
    value) is the release's 1; an int, an integral string ("2") or an integral float (2.0) is
    taken; anything else (2.7, "x", a bool, a negative count) raises ValueError naming the key."""
    if is_unset(value):
        return DEFAULT_FIRST_K_DENSE_REPLACE
    k = _whole_number(value)  # "2" and "2.0" (an env-substituted YAML number) too
    if k is None:
        raise ValueError(f"first_k_dense_replace {value!r} is not a whole number of layers")
    if k < 0:
        raise ValueError(f"first_k_dense_replace must be >= 0, got {k}")
    return k


def moe_layer_freq_list(first_k_dense_replace, num_layers: int, num_experts) -> List[int]:
    """Per-layer MoE pattern (1 = MoE, 0 = dense): the first ``first_k_dense_replace`` layers
    dense (None: the release's 1), the rest MoE; all dense without experts (``num_experts`` None
    or 0). The one rule the preset patch, the layer specs and the converter share."""
    n = _whole_count(num_layers, "num_layers")
    # parsed first, so a bad value is refused whatever num_experts is
    first_k = first_k_dense_count(first_k_dense_replace)
    if is_unset(num_experts):
        return [0] * n
    num_experts = _whole_count(num_experts, "num_experts")
    if not num_experts:
        return [0] * n
    # a count above num_layers (a depth-reduced cut keeping only dense layers): every layer dense.
    # The build_args patch (patch_mistral_large4_moe_layer_freq) warns about it once; the model
    # config refuses k > num_layers, so only such a cut's converter / preset path reaches this
    k = min(first_k, n)
    return [0] * k + [1] * (n - k)


def kv_sharing_active(kv_source_layers, num_layers: int, no_rope_layers=None) -> bool:
    """Whether any of the first ``num_layers`` layers reuses another layer's latent KV. The list is
    checked by ``check_kv_sources``, with the rope / NoPE kind rule when ``no_rope_layers`` is given
    (as the model config checks it). None or a blank string is unset: no sharing (the model
    config's default, each layer its own source). ``num_layers`` is checked first, either way."""
    n = _whole_count(num_layers, "num_layers")  # the one parser of the layout helpers
    if is_unset(kv_source_layers):
        return False
    nope = None
    if not is_unset(no_rope_layers):
        # the model config's check too: 0 / 1 values only
        nope = check_layer_list(
            "no_rope_layers", normalize_layer_list(no_rope_layers, n, "no_rope_layers", int)
        )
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
    return pp > 1 and kv_sharing_active(kv_source_layers, num_layers, no_rope_layers)
