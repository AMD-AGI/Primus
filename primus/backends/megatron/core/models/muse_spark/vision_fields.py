###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Muse Spark vision sizes from an HF config dict (pure Python: no torch, no Megatron).

* ``RELEASED_VISION``: the released vision tower and projector sizes (``config.json`` of
  ``meta-models/Muse-Spark-Open-816B-A42B``), the one copy of these defaults
  (``MuseSparkVisionTransformerConfig`` takes its field defaults from it);
* :func:`vision_fields_set`: whether ``muse_spark_vision_fields`` is set;
* :func:`check_vision_tp`: the sizes TP splits, checked against the TP size;
* :func:`vision_fields_from_hf`: the vision config fields of an HF ``MuseSparkConfig`` dict;
  it rejects a vision layout this port does not build (non-axial RoPE, a non-GELU
  activation, a non-square position table, unknown layer types);
* :func:`cut_vision_fields`: the fields cut to the tower's first layers;
* :func:`vision_param_count`: the parameters of the tower and projector."""

import json
import math
import os
import socket
import warnings

from primus.backends.megatron.core.models.muse_spark.number_utils import (
    PLACEHOLDER_ID_FIELDS,
    check_placeholder_ids,
    parse_int,
    require_positive_int,
)

__all__ = [
    "VISION_RECORD",
    "check_vision_fields",
    "same_vision_sizes",
    "read_record_placeholder_ids",
    "read_vision_record",
    "remove_vision_record",
    "write_vision_record",
    "RELEASED_VISION",
    "VISION_LAYER_TYPES",
    "VISION_IN_CHANNELS",
    "VISION_LINEAR_BACKENDS",
    "VISION_TP_FIELDS",
    "check_vision_tp",
    "cut_for_text_config",
    "cut_vision_fields",
    "default_vision_layer_types",
    "released_layer_types",
    "parse_vision_num_layers",
    "resolve_vision_fields",
    "vision_fields_from_hf",
    "vision_fields_set",
    "vision_param_count",
    "vision_param_split",
]

VISION_LAYER_TYPES = ("window_attention", "full_attention")
# the image channels of the patch embedding (RGB): the build (in_channels) and the count
VISION_IN_CHANNELS = 3
# the vision tower's linear / norm backends (muse_spark_vision_linear_backend)
VISION_LINEAR_BACKENDS = ("local", "te")

# the released sizes (vision_config, plus the projector keys of the top-level config and the
# text model's width and eps), by MuseSparkVisionTransformerConfig field name
RELEASED_VISION = {
    "num_layers": 50,
    "hidden_size": 1536,
    "num_attention_heads": 16,
    "ffn_hidden_size": 8960,
    "layernorm_epsilon": 1e-5,
    "patch_size": 14,
    "patch_temporal": 2,
    "pos_emb_size": 32,
    "merge_size": 2,
    "vision_rope_theta": 10000.0,
    "out_hidden_size": 6144,
    "projector_hidden_size": 4096,
    "text_hidden_size": 8192,
    "perception_norm_eps": 1e-5,
}

# field name -> (config section, HF key): "v" vision_config, "top" the top-level config,
# "text" text_config, "rope" vision_config.rope_parameters
_HF_KEYS = {
    "num_layers": ("v", "num_hidden_layers"),
    "hidden_size": ("v", "hidden_size"),
    "num_attention_heads": ("v", "num_attention_heads"),
    "ffn_hidden_size": ("v", "intermediate_size"),
    "layernorm_epsilon": ("v", "layer_norm_eps"),
    "patch_size": ("v", "patch_size"),
    "patch_temporal": ("v", "patch_temporal"),
    "pos_emb_size": ("v", "pos_emb_height"),
    "merge_size": ("v", "merge_size"),
    "vision_rope_theta": ("rope", "rope_theta"),
    "out_hidden_size": ("top", "out_hidden_size"),
    "projector_hidden_size": ("top", "projector_hidden_size"),
    "text_hidden_size": ("text", "hidden_size"),
    "perception_norm_eps": ("text", "rms_norm_eps"),
}


def default_vision_layer_types(num_layers: int) -> list:
    """The released pattern: every 4th layer (0-based 3, 7, ...) and the last are full
    attention, the others window attention."""
    return [
        "full_attention" if (i % 4 == 3 or i == num_layers - 1) else "window_attention"
        for i in range(num_layers)
    ]


def released_layer_types(num_layers: int, where="muse_spark_vision_fields") -> list:
    """The layer types of the released tower: the default of a field set (an explicit
    ``muse_spark_vision_fields`` or a record) without ``vision_layer_types``, which only the
    released depth may omit. Any other depth raises ValueError (give the types): the HF
    default for a depth (:func:`default_vision_layer_types`, the last layer full attention)
    and the released tower cut to it (its last layer may be window attention) differ, so
    neither is assumed."""
    total = RELEASED_VISION["num_layers"]
    if num_layers != total:
        raise ValueError(
            f"Muse Spark vision ({where}): num_layers={num_layers} is not the released depth ({total}): "
            "give vision_layer_types explicitly (one 'window_attention' / 'full_attention' per layer)"
        )
    return default_vision_layer_types(total)


def _get(d, key, default):
    value = d.get(key)
    return default if value is None else value


def vision_fields_set(value) -> bool:
    """Whether ``muse_spark_vision_fields`` is set: False for None or a blank string, True
    for any other value (also ``{}``, which :func:`check_vision_fields` then refuses)."""
    return not (value is None or (isinstance(value, str) and not value.strip()))


def vision_fields_from_hf(cfg: dict) -> dict:
    """The vision config fields of an HF Muse Spark config dict (the top-level
    ``MuseSparkConfig``). Raises ValueError on a vision layout the port does not build, or
    when the config has no ``vision_config``."""
    if not isinstance(cfg, dict):
        raise ValueError(f"the HF config must be a dict, got {type(cfg).__name__}")
    v = cfg.get("vision_config")
    if not v:
        raise ValueError("the HF config has no vision_config (a text-only Muse Spark checkpoint)")
    if not isinstance(v, dict):
        raise ValueError(f"the HF vision_config must be a dict, got {type(v).__name__}")
    rope = v.get("rope_parameters") or {}
    if not isinstance(rope, dict):
        raise ValueError(f"the HF vision_config.rope_parameters must be a dict, got {type(rope).__name__}")
    if not isinstance(cfg.get("text_config") or {}, dict):
        raise ValueError(f"the HF text_config must be a dict, got {type(cfg.get('text_config')).__name__}")
    if _get(rope, "rope_type", "axial") != "axial":
        raise ValueError(f"Muse Spark vision: only axial 2D RoPE is supported, got {rope.get('rope_type')!r}")
    for key, act in (
        ("vision_config.hidden_act", _get(v, "hidden_act", "gelu")),
        ("projector_hidden_act", _get(cfg, "projector_hidden_act", "gelu")),
    ):
        if act != "gelu":
            raise ValueError(
                f"Muse Spark vision: {key}={act!r} is not supported (the port builds exact GELU)"
            )
    h = _get(v, "pos_emb_height", RELEASED_VISION["pos_emb_size"])
    w = _get(v, "pos_emb_width", RELEASED_VISION["pos_emb_size"])
    if h != w:
        raise ValueError(
            f"Muse Spark vision: a non-square position table ({h}x{w}) is not supported (HF assumes square too)"
        )
    sections = {"v": v, "top": cfg, "text": cfg.get("text_config") or {}, "rope": rope}
    out, defaulted = {}, []
    for name, (section, key) in _HF_KEYS.items():
        value = _get(sections[section], key, None)
        if value is None:
            # HF's config classes default a missing key to the released value too; say so
            defaulted.append(f"{key}={RELEASED_VISION[name]!r}")
            value = RELEASED_VISION[name]
        out[name] = value
    if defaulted:
        warnings.warn(
            "Muse Spark vision: the HF config does not set "
            + ", ".join(defaulted)
            + " (the released values are used, as HF's config defaults)"
        )
    # the HF config's own default when it has no layer_types (every 4th and the last layer
    # full attention, for its depth)
    n = out["num_layers"]
    if isinstance(n, int) and not isinstance(n, bool) and n > 0:
        lt = v.get("layer_types")
        out["vision_layer_types"] = default_vision_layer_types(n) if lt is None else lt
    else:
        out["vision_layer_types"] = v.get("layer_types")  # a bad depth: refused below
    return check_vision_fields(out, "the HF vision_config")


def _coerce(name, value, kind, where):
    """``value`` as ``kind`` (int: ``number_utils.parse_int``, an integral number, not a bool;
    float: any finite number, not a bool, or its text: PyYAML's SafeLoader reads ``1e-5``
    without a dot as a string), or ValueError naming ``name`` and ``where``."""
    bad = (
        f"Muse Spark vision ({where}): {name}={value!r} must be {'an integer' if kind is int else 'a number'}"
    )
    if kind is int:
        if not isinstance(value, (int, float)):  # a JSON number: no strings in a record
            raise ValueError(bad)
        return parse_int(value, bad)
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            raise ValueError(bad) from None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(bad)
    return float(value)


def check_vision_fields(fields, where="muse_spark_vision_fields") -> dict:
    """``fields`` (a dict, its JSON text from a CLI override, or a namespace of it) checked and normalised: every
    ``RELEASED_VISION`` key present with a number of the right kind (sizes positive integers,
    no fractions), ``hidden_size`` divisible by ``num_attention_heads``, ``out_hidden_size``
    = ``hidden_size * merge_size**2`` (the pixel shuffle), the head width
    ``hidden_size / num_attention_heads`` a multiple of 4 (the 2D axial RoPE), and
    ``vision_layer_types`` with one supported entry per layer (only the released depth may
    omit them: :func:`released_layer_types`; an empty list is refused). ``text_hidden_size``
    and ``perception_norm_eps`` may be left out: the text model's width and eps replace them
    (:func:`cut_for_text_config`). Raises ValueError naming the key; returns a new dict."""
    if isinstance(fields, str):
        try:
            fields = json.loads(fields)
        except ValueError:
            raise ValueError(f"Muse Spark vision ({where}): not a JSON object: {fields!r}") from None
    if not isinstance(fields, (dict, str, list, tuple)) and hasattr(fields, "__dict__"):
        # Primus's module config holds a nested dict as a namespace (a value the record patch
        # set during build_args reaches the Megatron args that way)
        fields = dict(vars(fields))
    if not isinstance(fields, dict):
        raise ValueError(
            f"Muse Spark vision ({where}): expected a dict of vision sizes, got {type(fields).__name__}"
        )
    # the projector's output width and eps are the text model's (cut_for_text_config sets
    # them): optional here, the released values standing in until the text model's replace them
    fields = {**{k: RELEASED_VISION[k] for k in _TEXT_SIDE_FIELDS if k not in fields}, **fields}
    missing = sorted(set(RELEASED_VISION) - set(fields))
    if missing:
        raise ValueError(f"Muse Spark vision ({where}): missing keys {missing}")
    unknown = sorted(set(fields) - set(RELEASED_VISION) - {"vision_layer_types"})
    if unknown:
        raise ValueError(f"Muse Spark vision ({where}): unknown keys {unknown}")
    out = {}
    for name, default in RELEASED_VISION.items():
        kind = int if isinstance(default, int) else float
        out[name] = _coerce(name, fields[name], kind, where)
        if out[name] <= 0:
            raise ValueError(f"Muse Spark vision ({where}): {name}={fields[name]!r} must be positive")
    h, heads, merge = out["hidden_size"], out["num_attention_heads"], out["merge_size"]
    if h % heads:
        raise ValueError(
            f"Muse Spark vision ({where}): hidden_size={h} is not divisible by num_attention_heads={heads}"
        )
    if (h // heads) % 4:
        raise ValueError(
            f"Muse Spark vision ({where}): the head width hidden_size / num_attention_heads = {h // heads} "
            "must be a multiple of 4 (2D axial RoPE)"
        )
    if out["out_hidden_size"] != h * merge**2:
        raise ValueError(
            f"Muse Spark vision ({where}): out_hidden_size={out['out_hidden_size']} must be "
            f"hidden_size * merge_size**2 = {h * merge ** 2} (the pixel shuffle's width)"
        )
    n = out["num_layers"]
    layer_types = fields.get("vision_layer_types")
    if layer_types is None:
        layer_types = released_layer_types(n, where)
    elif isinstance(layer_types, str) or not isinstance(layer_types, (list, tuple)):
        raise ValueError(
            f"Muse Spark vision ({where}): vision_layer_types must be a list, got {type(layer_types).__name__}"
        )
    else:
        layer_types = list(layer_types)
    unknown = sorted(set(layer_types) - set(VISION_LAYER_TYPES))
    if unknown:
        raise ValueError(f"Muse Spark vision ({where}): layer_types has unsupported values {unknown}")
    if len(layer_types) != n:
        raise ValueError(
            f"Muse Spark vision ({where}): layer_types has {len(layer_types)} entries for {n} layers"
        )
    out["vision_layer_types"] = layer_types
    return out


# the fields the text model sets in every build (resolve_vision_fields): not part of the
# tower's own sizes when two records are compared
_TEXT_SIDE_FIELDS = ("text_hidden_size", "perception_norm_eps")


def vision_differences(a: dict, b: dict) -> list:
    """``[(key, value in a, value in b)]`` of the tower keys in which two checked field dicts
    (:func:`check_vision_fields`) differ, sorted by key; the text model's width and eps, which
    every build takes from the text config, aside, and omitted ``vision_layer_types`` at the
    released depth read as the released types."""

    def own(f):
        out = {k: v for k, v in f.items() if k not in _TEXT_SIDE_FIELDS}
        if out.get("vision_layer_types") is None and out.get("num_layers") == RELEASED_VISION["num_layers"]:
            # the released depth may omit them (RELEASED_VISION itself): the released types
            out["vision_layer_types"] = released_layer_types(out["num_layers"])
        return out

    x, y = own(a), own(b)
    return [(k, x.get(k), y.get(k)) for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]


def same_vision_sizes(a: dict, b: dict) -> bool:
    """Whether two checked field dicts (:func:`check_vision_fields`) build the same tower
    (:func:`vision_differences` is empty)."""
    return not vision_differences(a, b)


def parse_vision_num_layers(value):
    """``muse_spark_vision_num_layers`` as a positive int, or None when unset (None or a blank
    string). Parsed by ``number_utils.require_positive_int`` (the Muse Spark config-integer
    rule): a bool, a fraction, a non-numeric string or a value below 1 raises ValueError
    naming the key (an integral float such as ``4.0`` and a numeric string are accepted)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return require_positive_int(value, f"muse_spark_vision_num_layers={value!r} must be a positive integer")


def cut_vision_fields(fields: dict, num_layers) -> dict:
    """``fields`` cut to the tower's first ``num_layers`` layers (their layer types too); the
    full depth when ``num_layers`` is None. Always a new dict with ``vision_layer_types``
    (:func:`released_layer_types` when ``fields`` has none). Layer i of the cut is the
    released layer i. ``num_layers`` is checked by :func:`parse_vision_num_layers`; a depth
    above the fields' raises ValueError."""
    total = int(fields["num_layers"])
    n = parse_vision_num_layers(num_layers)
    if n is None:
        n = total
    if not 1 <= n <= total:
        raise ValueError(
            f"muse_spark_vision_num_layers={num_layers!r}: the vision tower has {total} layers (use 1..{total})"
        )
    types = fields.get("vision_layer_types")
    if types is None:
        types = released_layer_types(total)
    return dict(fields, num_layers=n, vision_layer_types=list(types)[:n])


# the vision sizes the tower's TP-split linears divide by tensor_model_parallel_size: the
# heads (so the QKV width 3 * hidden_size splits per head), the MLP's fc1, the projector's
# adapter_fc1 / adapter_fc2 and its projection (the text width)
VISION_TP_FIELDS = ("num_attention_heads", "ffn_hidden_size", "projector_hidden_size", "text_hidden_size")


def check_vision_tp(fields: dict, tp, where="muse_spark_vision_fields"):
    """Raise ValueError naming the field when a :data:`VISION_TP_FIELDS` size of ``fields``
    does not divide by ``tp`` (``tensor_model_parallel_size``)."""
    tp = int(tp or 1)
    for name in VISION_TP_FIELDS:
        if int(fields[name]) % tp:
            raise ValueError(
                f"Muse Spark vision ({where}): {name}={fields[name]} is not divisible by "
                f"tensor_model_parallel_size={tp}"
            )


def resolve_vision_fields(text_config) -> dict:
    """The vision sizes a text config builds the tower with: its ``muse_spark_vision_fields``
    (the converter's), else ``RELEASED_VISION``, cut to ``muse_spark_vision_num_layers``, with
    the projector's output width (``text_hidden_size``) and the perception norm eps
    (``perception_norm_eps``) taken from the text model (``hidden_size``,
    ``layernorm_epsilon`` when it has one). The one chain that ``vision_config_from_text_config``
    (the build) and the memory check both use."""
    fields = getattr(text_config, "muse_spark_vision_fields", None)
    if not vision_fields_set(fields):
        return cut_for_text_config(RELEASED_VISION, text_config)
    # the same rule as the config's __post_init__ and the record patch (check_vision_fields):
    # a dict (or its JSON text from a CLI override) names every size; a partial dict is
    # refused here too, so the memory check never sizes a tower the build refuses
    return cut_for_text_config(check_vision_fields(fields), text_config)


def cut_for_text_config(fields: dict, text_config) -> dict:
    """``fields`` cut to ``text_config.muse_spark_vision_num_layers``, with ``text_hidden_size``
    and ``perception_norm_eps`` from the text model (``hidden_size``, ``layernorm_epsilon``
    when it has one); a new dict."""
    fields = dict(cut_vision_fields(fields, getattr(text_config, "muse_spark_vision_num_layers", None)))
    fields["text_hidden_size"] = int(text_config.hidden_size)
    eps = getattr(text_config, "layernorm_epsilon", None)
    if eps is not None:
        fields["perception_norm_eps"] = float(eps)
    return fields


# the vision sizes of a conversion with the vision tower, written into the checkpoint
# directory (next to latest_checkpointed_iteration.txt) by the converter
VISION_RECORD = "muse_spark_vision.json"


def write_vision_record(checkpoint_dir, vision_fields: dict, placeholder_ids=None) -> str:
    """Write ``<checkpoint_dir>/muse_spark_vision.json`` with the vision fields the converted
    tower has (:func:`vision_fields_from_hf`, cut) and, when given, the checkpoint's
    placeholder ids (``{config field: id}``, the image / video / audio ids the converter took
    from the HF config), so training merges image features where the checkpoint expects
    them; returns the path."""
    # checked before it is written, with the rule read_vision_record applies: a bad record
    # fails in the job that writes it, not in a later one that reads it
    vision_fields = check_vision_fields(vision_fields, VISION_RECORD)
    data = {"muse_spark_vision_fields": vision_fields}
    if placeholder_ids:
        data["placeholder_ids"] = check_placeholder_ids(dict(placeholder_ids))
    path = os.path.join(str(checkpoint_dir), VISION_RECORD)
    # atomic: a per-process temp file, then a rename, so a reader never sees a partial
    # record and a killed writer never leaves one; ranks writing the same record do not collide
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass  # the rename happened, or the file was never created
        raise
    return path


def remove_vision_record(checkpoint_dir):
    """Remove ``<checkpoint_dir>/muse_spark_vision.json`` if it is there (a text-only
    conversion into a directory that a killed vision conversion used)."""
    try:
        os.unlink(os.path.join(str(checkpoint_dir), VISION_RECORD))
    except FileNotFoundError:
        # nothing to remove: the directory has no record (the usual case)
        return


def read_vision_record(checkpoint_dir):
    """The vision fields recorded with the converted checkpoint in ``checkpoint_dir``, or None
    (no directory, or no record: a text-only conversion, or a checkpoint from elsewhere). A
    record that is not a JSON object with a ``muse_spark_vision_fields`` dict raises ValueError."""
    if not checkpoint_dir:
        return None
    path = os.path.join(str(checkpoint_dir), VISION_RECORD)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        data = json.load(f)
    fields = data.get("muse_spark_vision_fields") if isinstance(data, dict) else None
    if not isinstance(fields, dict) or "num_layers" not in fields:
        raise ValueError(
            f"{path}: not a Muse Spark vision record (expected a 'muse_spark_vision_fields' dict with "
            f"'num_layers', got {fields!r})"
        )
    return check_vision_fields(fields, path)


def read_record_placeholder_ids(checkpoint_dir):
    """The placeholder ids recorded with the converted checkpoint in ``checkpoint_dir``
    (``{config field: id}``, checked), or None: no record, or a record without them."""
    if not checkpoint_dir:
        return None
    path = os.path.join(str(checkpoint_dir), VISION_RECORD)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):  # as read_vision_record: not a record
        raise ValueError(f"{path}: not a Muse Spark vision record (expected a JSON object, got {data!r})")
    ids = data.get("placeholder_ids")
    if ids is None:
        return None
    if not isinstance(ids, dict):
        raise ValueError(f"{path}: placeholder_ids must be a dict of config field: id, got {ids!r}")
    unknown = sorted(set(ids) - set(PLACEHOLDER_ID_FIELDS))
    if unknown:
        raise ValueError(f"{path}: unknown placeholder id fields {unknown} (one of {PLACEHOLDER_ID_FIELDS})")
    return check_placeholder_ids(ids)


def vision_param_split(f: dict):
    """``(tp_split, replicated)`` parameters of the tower and projector: the column / row
    parallel weights (and the column-parallel biases) that TP splits, and what every TP rank
    holds whole (the patch embedding, the position table, every LayerNorm and the
    row-parallel biases). Their sum is :func:`vision_param_count`."""
    f = {**RELEASED_VISION, **f}
    h, ffn, n = f["hidden_size"], f["ffn_hidden_size"], f["num_layers"]
    patch = f["patch_temporal"] * VISION_IN_CHANNELS * f["patch_size"] ** 2 * h
    table = f["pos_emb_size"] ** 2 * h
    p = f["projector_hidden_size"]
    projector = f["out_hidden_size"] * p + p * p + p * f["text_hidden_size"]
    # per layer: qkv (3h x h + 3h bias) and fc1 (ffn x h + ffn bias) column-parallel; proj and
    # fc2 weights row-parallel (their biases replicated); two LayerNorms replicated
    split = n * ((3 * h * h + 3 * h) + h * h + (h * ffn + ffn) + ffn * h) + projector
    replicated = patch + table + 4 * h + n * (4 * h + 2 * h)
    return split, replicated


def vision_param_count(f: dict) -> int:
    """Parameters of the vision tower and projector with the fields ``f``
    (:func:`vision_fields_from_hf`): the sum of :func:`vision_param_split` (the patch
    embedding, the position table, the LayerNorms, the QKV / output and MLP linears with
    biases, and the bias-free adapter and projection)."""
    return sum(vision_param_split(f))
