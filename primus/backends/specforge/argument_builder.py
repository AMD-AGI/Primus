###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""
Translate Primus module params into a SpecForge command line.

SpecForge is configured by its own Hydra-style YAML plus dotted ``key=value``
overrides on the command line. Primus therefore does not rebuild SpecForge's
config tree; it only points at a SpecForge config and forwards overrides.
Primus launches local capture servers and passes their URLs to SpecForge; SpecForge still owns preprocessing and the persisted feature schema.

Params consumed here:

    specforge_config      Path to the SpecForge YAML (required for train)
    specforge_overrides   Nested mapping flattened to dotted Hydra overrides
    specforge_entrypoint  argv[0] for the SpecForge CLI (default ``specforge``)
    specforge_root        SpecForge checkout used as cwd (see resolve_specforge_root)
    specforge_mode        ``train`` or ``capture`` (``train`` if omitted)
    specforge_train_mode  ``online`` or ``offline`` (required when mode is ``train``)
    specforge_role        ``producer`` / ``consumer`` (online train only)
    specforge_capture     Nested mapping of ``prepare_hidden_states.py`` flags
    specforge_online      Nested mapping for sidecars / node+GPU split / run root
    output_dir            Convenience alias for ``specforge_overrides.output_dir``
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

from primus.core.utils.yaml_utils import nested_namespace_to_dict

DEFAULT_ENTRYPOINT = "specforge"
DEFAULT_CAPTURE_MODULE = "primus.backends.specforge.offline_capture"
DEFAULT_TORCHRUN_MASTER_PORT = "29500"
CAPTURE_STORE_TRUE = frozenset(
    {
        "trust_remote_code",
        "is_preformatted",
        "compress",
        "sglang_enable_nccl_nvls",
        "sglang_enable_symm_mem",
        "sglang_enable_torch_compile",
        "sglang_enable_dp_attention",
        "sglang_enable_dp_lm_head",
        "sglang_disable_radix_cache",
    }
)
SGLANG_SWITCHES = sorted(key for key in CAPTURE_STORE_TRUE if key.startswith("sglang_"))
SGLANG_OPTIONS = {
    "sglang_ep_size",
    "sglang_attention_backend",
    "sglang_context_length",
    "sglang_mem_fraction_static",
}
DRAFT_MIGRATION = (
    "Replace strategy and draft_model_config with a canonical YAML preset, e.g. "
    "draft: specforge/config/draft/presets/qwen3.5-4b-dflash.yaml"
)
CAPTURE_SKIP_KEYS = frozenset(
    {
        "nproc_per_node",
        "nnodes",
        "node_rank",
        "master_addr",
        "master_port",
        "filter_output_path",
        "filter_block_size",
        "filter_min_kept",
        "torchrun",
        "script",
    }
)


VALID_MODES = frozenset({"train", "capture"})
VALID_TRAIN_MODES = frozenset({"online", "offline"})


def specforge_mode(params: Any) -> str:
    raw = getattr(params, "specforge_mode", None) or "train"
    mode = str(raw).strip().lower()
    if mode in {"online", "offline"}:
        raise ValueError(
            "[Primus:specforge] specforge_mode is 'train' or 'capture'; "
            f"got '{mode}'. Set specforge_train_mode: {mode} with specforge_mode: train"
        )
    if mode not in VALID_MODES:
        raise ValueError(f"[Primus:specforge] unknown specforge_mode '{mode}'; use 'train' or 'capture'")
    return mode


def specforge_train_mode(params: Any) -> Optional[str]:
    """Required when ``specforge_mode`` is ``train``. Ignored for capture."""

    mode = specforge_mode(params)
    raw = getattr(params, "specforge_train_mode", None)
    if mode == "capture":
        return None
    if raw is None or str(raw).strip() == "":
        raise ValueError(
            "[Primus:specforge] specforge_train_mode is required when specforge_mode is train "
            "('online' or 'offline')"
        )
    train_mode = str(raw).strip().lower()
    if train_mode not in VALID_TRAIN_MODES:
        raise ValueError(
            f"[Primus:specforge] unknown specforge_train_mode '{train_mode}'; use 'online' or 'offline'"
        )
    return train_mode


def is_online_train(params: Any) -> bool:
    try:
        return specforge_mode(params) == "train" and specforge_train_mode(params) == "online"
    except ValueError:
        return False


def specforge_role(params: Any) -> Optional[str]:
    raw = getattr(params, "specforge_role", None)
    if raw is None or str(raw).strip() == "":
        return None
    role = str(raw).strip().lower()
    if role == "both":
        raise ValueError(
            "[Primus:specforge] specforge_role 'both' is not supported; "
            "online train assigns producer/consumer by node rank"
        )
    if role not in {"producer", "consumer"}:
        raise ValueError(f"[Primus:specforge] unknown specforge_role '{role}'; use 'producer' or 'consumer'")
    return role


def _as_override_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_as_override_value(v) for v in value) + "]"
    return str(value)


def flatten_overrides(obj: Any, prefix: str = "") -> dict[str, str]:
    """Flatten a nested mapping into dotted Hydra keys.

    Keys that already contain dots are kept verbatim, so a config may mix
    ``training: {max_steps: 20}`` and ``training.max_steps: 20``.
    """

    if obj is None:
        return {}
    if isinstance(obj, SimpleNamespace):
        obj = nested_namespace_to_dict(obj)
    if not isinstance(obj, dict):
        return {prefix: _as_override_value(obj)} if prefix else {}

    flat: dict[str, str] = {}
    for key, value in obj.items():
        next_prefix = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, (dict, SimpleNamespace)):
            flat.update(flatten_overrides(value, next_prefix))
        else:
            flat[next_prefix] = _as_override_value(value)
    return flat


def homogeneous_nnodes(params: Any, env: Optional[Mapping[str, str]] = None) -> int:
    """Node count for homogeneous capture / offline train (not online C+T).

    YAML ``specforge_capture.nnodes`` or ``deployment.trainer.nnodes`` wins;
    otherwise ``NNODES`` / Slurm.
    """

    capture = flatten_overrides(getattr(params, "specforge_capture", None))
    raw = capture.get("nnodes")
    if raw not in (None, "", "null"):
        return max(1, int(raw))
    overrides = flatten_overrides(getattr(params, "specforge_overrides", None))
    raw = overrides.get("deployment.trainer.nnodes")
    if raw not in (None, "", "null"):
        return max(1, int(raw))
    environ = os.environ if env is None else env
    raw = environ.get("NNODES") or environ.get("SLURM_NNODES") or environ.get("SLURM_JOB_NUM_NODES") or "1"
    return max(1, int(str(raw).strip()))


def homogeneous_rendezvous_dir(params: Any) -> Path:
    """Shared directory for ``head.ip`` (parent of capture shards, or ``output_dir``)."""

    if specforge_mode(params) == "capture":
        capture = flatten_overrides(getattr(params, "specforge_capture", None))
        raw = capture.get("output_path") or getattr(params, "output_dir", None)
        if not raw:
            raise ValueError(
                "[Primus:specforge] multi-node capture needs specforge_capture.output_path "
                "or output_dir on shared storage"
            )
        return Path(str(raw)).parent
    overrides = flatten_overrides(getattr(params, "specforge_overrides", None))
    raw = getattr(params, "output_dir", None) or overrides.get("output_dir")
    if not raw:
        raise ValueError("[Primus:specforge] multi-node offline train needs output_dir on shared storage")
    return Path(str(raw))


def offline_multinode_overrides(params: Any, *, master_addr: str, nnodes: int) -> list[str]:
    """Hydra keys SpecForge needs when ``deployment.trainer.nnodes > 1``."""

    overrides = flatten_overrides(getattr(params, "specforge_overrides", None))
    extra: list[str] = []
    if "deployment.trainer.nnodes" not in overrides:
        extra.append(f"deployment.trainer.nnodes={int(nnodes)}")
    if "deployment.trainer.master_addr" not in overrides:
        extra.append(f"deployment.trainer.master_addr={master_addr}")
    return extra


def build_specforge_argv(
    params: Any,
    extra_overrides: Optional[list[str]] = None,
    role: Optional[str] = None,
    node_rank: Optional[int] = None,
) -> list[str]:
    """Build the ``specforge train`` argv for a Primus pre_trainer module."""

    specforge_config = getattr(params, "specforge_config", None)
    if not specforge_config:
        raise ValueError(
            "[Primus:specforge] 'specforge_config' is required; point it at a SpecForge YAML "
            "(e.g. a SpecForge examples/configs YAML)."
        )

    overrides = flatten_overrides(getattr(params, "specforge_overrides", None))

    output_dir = getattr(params, "output_dir", None)
    if output_dir and "output_dir" not in overrides:
        overrides["output_dir"] = str(output_dir)

    entrypoint = getattr(params, "specforge_entrypoint", None) or DEFAULT_ENTRYPOINT
    chosen_role = role if role is not None else specforge_role(params)

    argv = [str(entrypoint), "train", "--config", str(specforge_config)]
    if chosen_role:
        argv.extend(["--role", str(chosen_role)])
    if node_rank is not None:
        argv.extend(["--node-rank", str(int(node_rank))])
    items = [f"{key}={value}" for key, value in sorted(overrides.items())]
    if extra_overrides:
        items.extend(extra_overrides)
    argv.extend(item for item in items if _keep_role_override(chosen_role, item))
    return argv


def _keep_role_override(role: Optional[str], item: str) -> bool:
    """SpecForge rejects trainer-only Hydra keys on the producer."""

    if role != "producer":
        return True
    key = item.split("=", 1)[0].lstrip("-")
    return key != "training.resume_from"


def _capture_flag_name(key: str) -> str:
    return "--" + str(key).replace("_", "-")


def _is_true_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def capture_workers(capture: Mapping[str, str], env: Mapping[str, str]) -> str:
    """One native client per TP group. Custom scripts own their worker layout."""
    raw = capture.get("nproc_per_node")
    if raw in (None, "", "null"):
        raw = env.get("NPROC_PER_NODE") or "1"
    if capture.get("script"):
        return raw
    if {"strategy", "draft_model_config"}.intersection(capture):
        raise ValueError(DRAFT_MIGRATION)
    for key in capture:
        if key.startswith("sglang_") and key not in SGLANG_OPTIONS and key not in SGLANG_SWITCHES:
            raise ValueError(f"Unsupported SGLang capture option: {key}")
    tp_raw = capture.get("tp_size")
    if tp_raw in (None, "", "null"):
        tp_raw = "1"
    if raw in ("gpu", "auto") and tp_raw == "1":
        return raw
    try:
        tp, count = int(tp_raw), int(raw)
    except ValueError as exc:
        raise ValueError(
            f"[Primus:specforge] expected integer nproc_per_node={raw!r} and tp_size={tp_raw!r}; "
            "gpu/auto require tp_size=1"
        ) from exc
    if tp < 1 or count < 1 or count % tp:
        raise ValueError(
            f"[Primus:specforge] positive tp_size={tp} must divide nproc_per_node={count} "
            "(TP stays within a node)"
        )
    return str(count // tp)


def has_config_layout(root: Path) -> bool:
    return any((root / directory).is_dir() for directory in ("specforge/config/draft", "configs"))


def build_capture_argv(
    params: Any,
    extra_args: Optional[list[str]] = None,
    *,
    nnodes: Optional[int] = None,
    node_rank: Optional[int] = None,
    master_addr: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> list[str]:
    """Build ``torchrun --module …offline_capture`` for offline capture.

    ``nnodes=1`` (the default when the kwargs are omitted) uses ``--standalone``.
    Multi-node matches SpecForge train: ``--nnodes/--node_rank/--master_addr/--master_port``.
    AITER and ``--sglang-disable-radix-cache`` are injected when omitted so
    recipes do not expose those knobs.
    """

    capture = flatten_overrides(getattr(params, "specforge_capture", None))
    environ = os.environ if env is None else env
    nproc = capture_workers(capture, environ)
    torchrun = capture.get("torchrun") or "torchrun"
    script = capture.get("script")
    nodes = int(nnodes) if nnodes is not None else 1
    rank = int(node_rank) if node_rank is not None else 0
    addr = master_addr or capture.get("master_addr")
    port = capture.get("master_port") or environ.get("SPECFORGE_MASTER_PORT") or DEFAULT_TORCHRUN_MASTER_PORT

    if nodes <= 1:
        launch = [str(torchrun), "--standalone", "--nproc_per_node", str(nproc)]
    else:
        if not addr:
            raise ValueError("[Primus:specforge] multi-node capture requires master_addr")
        launch = [
            str(torchrun),
            "--nnodes",
            str(nodes),
            "--node_rank",
            str(rank),
            "--master_addr",
            str(addr),
            "--master_port",
            str(port),
            "--nproc_per_node",
            str(nproc),
        ]

    argv = [
        *launch,
        *([str(script)] if script else ["--module", DEFAULT_CAPTURE_MODULE]),
    ]
    if capture.get("sglang_attention_backend") in (None, "", "null"):
        capture["sglang_attention_backend"] = "aiter"
    if capture.get("sglang_disable_radix_cache") in (None, "", "null"):
        capture["sglang_disable_radix_cache"] = "true"
    for key, value in sorted(capture.items()):
        if key in CAPTURE_SKIP_KEYS:
            continue
        flag = _capture_flag_name(key)
        if key in CAPTURE_STORE_TRUE:
            if _is_true_flag(value):
                argv.append(flag)
            continue
        if value is None or str(value).lower() in {"none", "null", ""}:
            continue
        argv.extend([flag, str(value)])
    if extra_args:
        argv.extend(extra_args)
    return argv


def resolve_specforge_root(params: Any, env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """Directory to chdir into before exec'ing SpecForge.

    SpecForge resolves draft/model config paths relative to its own checkout,
    so running from an arbitrary cwd silently breaks config resolution.
    Resolution order: explicit param, ``SPECFORGE_ROOT``, then the nearest
    ancestor of the config that looks like a SpecForge checkout.
    """

    environ = os.environ if env is None else env

    explicit = getattr(params, "specforge_root", None)
    if explicit and Path(explicit).is_dir():
        return Path(explicit)

    from_env = environ.get("SPECFORGE_ROOT")
    if from_env and Path(from_env).is_dir():
        return Path(from_env)

    specforge_config = getattr(params, "specforge_config", None)
    if not specforge_config:
        return None
    config_path = Path(specforge_config)
    if not config_path.is_absolute():
        return None
    for parent in config_path.parents:
        looks_like_checkout = has_config_layout(parent) and (parent / "pyproject.toml").is_file()
        if parent.name == "SpecForge" or looks_like_checkout:
            return parent
    return None
