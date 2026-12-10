###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PRIMUS_ROOT = Path(__file__).resolve().parents[6]
if str(PRIMUS_ROOT) not in sys.path:
    sys.path.insert(0, str(PRIMUS_ROOT))

from primus.backends.diffusion.diffusers import uses_diffusers_impl
from primus.backends.diffusion.diffusion_adapter import DiffusionAdapter
from primus.core.config.primus_config import get_module_config, load_primus_config
from primus.core.utils.yaml_utils import nested_namespace_to_dict


def _log(message: str) -> None:
    print(f"[INFO] diffusion prepare: {message}", file=sys.stderr)


def _fail(message: str) -> None:
    print(f"[ERROR] diffusion prepare: {message}", file=sys.stderr)
    raise SystemExit(1)


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return nested_namespace_to_dict(value)


def _select_module_name(cfg: Any, requested: str | None) -> str:
    if requested:
        get_module_config(cfg, requested)
        return requested

    for module_name in ("pre_trainer", "post_trainer"):
        try:
            get_module_config(cfg, module_name)
            return module_name
        except Exception:
            continue

    _fail("config must contain either modules.pre_trainer or modules.post_trainer")
    raise AssertionError("unreachable")


def _is_placeholder(path: str | None) -> bool:
    return not path or path.startswith("/path/to/")


def _require_path(path: str | None, description: str, *, kind: str = "any") -> None:
    if _is_placeholder(path):
        _fail(f"{description} is not configured: {path!r}")

    resolved = Path(path).expanduser()
    if kind == "file" and not resolved.is_file():
        _fail(f"{description} file not found: {resolved}")
    if kind == "dir" and not resolved.is_dir():
        _fail(f"{description} directory not found: {resolved}")
    if kind == "any" and not resolved.exists():
        _fail(f"{description} path not found: {resolved}")

    _log(f"{description}: {resolved}")


def _require_optional_path(path: str | None, description: str, *, kind: str = "any") -> None:
    if _is_placeholder(path):
        _log(f"{description}: not configured; skipping optional initialization")
        return
    _require_path(path, description, kind=kind)


def _looks_like_local_path(value: str) -> bool:
    if value.startswith(("/", "./", "../", "~")):
        return True
    parts = value.split("/")
    return len(parts) == 2 and parts[-1].endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt"))


def _looks_like_hf_reference(value: str) -> bool:
    if _looks_like_local_path(value):
        return False
    parts = value.split("/")
    return len(parts) >= 2 and all(part for part in parts[:2])


def _reject_unbuilt_benchmark(model_name: str) -> None:
    if model_name in _UNBUILT_BENCHMARKS:
        _fail(
            f"{model_name} has no diffusion model builder. "
            "This release registers flux-dev, wan2.1-i2v, sdxl, mochi-1, and hunyuan-video only; "
            "refusing to download its assets."
        )


def _encoder_config(model_cfg: dict[str, Any], model: dict[str, Any], model_name: str) -> dict[str, Any]:
    encoder_cfg = model_cfg.get("encoder") or model.get("encoder") or {}
    if not isinstance(encoder_cfg, dict):
        _fail(f"{model_name} model.encoder must be a mapping, got {type(encoder_cfg).__name__}")
    return encoder_cfg


def _validate_local_or_hf_id(value: str | None, description: str) -> None:
    if _is_placeholder(value):
        _fail(f"{description} is not configured: {value!r}")
    value = str(value)
    path = Path(value).expanduser()
    if path.exists():
        _log(f"{description}: {path}")
    elif _looks_like_local_path(value):
        _fail(f"{description} path not found: {path}")
    elif _looks_like_hf_reference(value):
        _log(f"{description}: {value} (assuming Hugging Face reference)")
    else:
        _fail(f"{description} is neither an existing path nor a Hugging Face reference: {value!r}")


_BENCHMARK_DOWNLOADS = {
    "flux-dev",
    "wan2.1-i2v",
    "sdxl",
    "stable-diffusion-xl",
    "mochi-1",
    "hunyuan-video",
}

# Names that have download metadata but no model builder in this release.
# Reject them before stage_benchmark_assets so a config cannot download
# checkpoints and then crash in get_model_builder.
_UNBUILT_BENCHMARKS: set[str] = set()


def _stage_benchmark_downloads(
    model_name: str,
    dataset_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    model: dict[str, Any],
) -> dict[str, str]:
    """Download the benchmark checkpoint and dataset, then expose their paths."""
    from primus.backends.diffusion.utils.download import (
        _ENCODER_ENV_KEYS,
        stage_benchmark_assets,
    )

    encoder_cfg = model_cfg.get("encoder") or model.get("encoder") or {}
    if not isinstance(encoder_cfg, dict):
        encoder_cfg = {}
    try:
        env = stage_benchmark_assets(
            model_name,
            dataset_path=dataset_cfg.get("dataset_path"),
            pretrained=model_cfg.get("load_from_pretrained_path"),
            revision=dataset_cfg.get("revision"),
            encoder=encoder_cfg,
        )
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        lowered = message.lower()
        if any(token in lowered for token in ("401", "403", "gated", "unauthorized")):
            message = f"{message} Check ~/.hf_token and repo access."
        _fail(message)
    if env.get("PRETRAINED_PATH"):
        model_cfg["load_from_pretrained_path"] = env["PRETRAINED_PATH"]
    if env.get("DATASET_PATH"):
        dataset_cfg["dataset_path"] = env["DATASET_PATH"]
    model_cfg["encoder"] = encoder_cfg
    for env_key, cfg_key in _ENCODER_ENV_KEYS.items():
        if env.get(env_key):
            encoder_cfg[cfg_key] = env[env_key]
    return env


def _validate_benchmark_model(
    model_name: str,
    dataset_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    model: dict[str, Any],
) -> None:
    dataset_path = str(dataset_cfg.get("dataset_path") or "")
    if dataset_path.startswith("synthetic:"):
        _log(f"{model_name} denoiser-only synthetic batch: {dataset_path}")
        return
    if dataset_path.endswith(".pt") and Path(dataset_path).is_file():
        _log(f"{model_name} cached AMDiffusionBenchmark encodings: {dataset_path}")
        return
    if not dataset_path.strip():
        _log(f"{model_name} dataset: official default")
    else:
        _validate_local_or_hf_id(dataset_cfg.get("dataset_path"), f"{model_name} dataset")
    encoder_cfg = model_cfg.get("encoder", {}) or model.get("encoder", {})
    _require_optional_path(
        model_cfg.get("load_from_pretrained_path"),
        f"{model_name} initialization checkpoint",
    )
    if model_name in {"sdxl", "stable-diffusion-xl"}:
        _validate_local_or_hf_id(encoder_cfg.get("clip_l"), "SDXL CLIP-L encoder")
        _validate_local_or_hf_id(encoder_cfg.get("clip_g"), "SDXL CLIP-G encoder")
        _require_optional_path(encoder_cfg.get("autoencoder"), "SDXL VAE checkpoint")
    elif model_name == "wan2.1-i2v":
        _validate_local_or_hf_id(encoder_cfg.get("tokenizer"), "Wan2.1 text tokenizer")
        _require_optional_path(encoder_cfg.get("t5_encoder"), "Wan2.1 text encoder checkpoint")
        _require_optional_path(encoder_cfg.get("autoencoder"), "Wan2.1 VAE checkpoint")
        _require_optional_path(encoder_cfg.get("image_encoder"), "Wan2.1 CLIP vision checkpoint")
    elif model_name == "mochi-1":
        _validate_local_or_hf_id(encoder_cfg.get("t5"), "Mochi T5 encoder")
        _require_optional_path(encoder_cfg.get("autoencoder"), "Mochi VAE encoder checkpoint")
    elif model_name == "hunyuan-video":
        _validate_local_or_hf_id(encoder_cfg.get("llm"), "HunyuanVideo LLaMA encoder")
        _validate_local_or_hf_id(encoder_cfg.get("clip"), "HunyuanVideo CLIP encoder")


def _validate_diffusers_impl(selected_module: str, module_cfg: Any) -> None:
    """Refuse ``model.impl: diffusers`` while the diffusers trainer is a placeholder.

    The run is refused before ``convert_config``, before any diffusers-specific install or download and before
    ``env.PREPARED`` is printed; nothing from ``diffusers/requirements.txt`` is installed. (The unchanged
    ``00_install_requirements.sh`` hook runs earlier and installs the native ``requirements-diffusion.txt``.)
    The native model-name and weight-path checks do not apply to this path.
    """
    _fail(
        f"module {selected_module}: model.impl: diffusers is not available yet (the trainer has not landed yet); "
        "remove model.impl or set model.impl: native"
    )


def validate_diffusion_config(config_path: Path, module_name: str | None = None) -> None:
    cfg = load_primus_config(config_path)
    selected_module = _select_module_name(cfg, module_name)
    module_cfg = get_module_config(cfg, selected_module)

    if getattr(module_cfg, "framework", None) != "diffusion":
        _log(f"module {selected_module} framework is not diffusion; skipping")
        return

    try:
        diffusers_impl = uses_diffusers_impl(module_cfg.params)
    except ValueError as exc:
        _fail(str(exc))
    if diffusers_impl:
        _validate_diffusers_impl(selected_module, module_cfg)
        return

    backend_args = DiffusionAdapter().convert_config(module_cfg.params)
    model = _as_dict(backend_args.model)
    dataset = _as_dict(backend_args.dataset)
    trainer = _as_dict(backend_args.trainer)

    dataset_cfg = dataset.get("config", {})
    processor_cfg = dataset_cfg.get("processor_config", {})
    model_cfg = model.get("config", {})
    model_name = model.get("name")
    download_env: dict[str, str] = {}
    _reject_unbuilt_benchmark(str(model_name))
    if model_name in _BENCHMARK_DOWNLOADS:
        download_env = _stage_benchmark_downloads(model_name, dataset_cfg, model_cfg, model)

    if model_name == "wan":
        encoder_cfg = _encoder_config(model_cfg, model, str(model_name))
        _require_path(dataset_cfg.get("dataset_path"), "dataset metadata", kind="file")
        _require_path(dataset_cfg.get("data_folder"), "dataset media folder", kind="dir")
        _require_path(processor_cfg.get("text_tokenizer"), "text tokenizer", kind="dir")
        _require_path(model_cfg.get("load_from_pretrained_path"), "DiT initialization checkpoint")
        _require_path(encoder_cfg.get("t5_encoder"), "text encoder checkpoint", kind="file")
        _require_path(encoder_cfg.get("autoencoder"), "VAE checkpoint", kind="file")
    elif str(model_name).startswith("flux"):
        dataset_type = str(dataset_cfg.get("dataset_type", "precomputed")).lower()
        if dataset_type == "raw":
            dataset_name = dataset_cfg.get("dataset")
            dataset_format = str(dataset_cfg.get("dataset_format", "webdataset")).lower()
            if dataset_name == "cc12m-test":
                if _is_placeholder(dataset_cfg.get("dataset_path")):
                    _log("FLUX raw image-text dataset: zirui3/cc12m-test (Hugging Face dataset)")
                elif dataset_format == "hf_repo":
                    _validate_local_or_hf_id(dataset_cfg.get("dataset_path"), "FLUX raw Hugging Face dataset")
                else:
                    kind = "file" if dataset_format == "jsonl" else "dir"
                    _require_path(dataset_cfg.get("dataset_path"), "FLUX raw image-text dataset", kind=kind)
            elif dataset_name == "cc12m-wds":
                if _is_placeholder(dataset_cfg.get("dataset_path")):
                    _log("FLUX raw image-text dataset: pixparse/cc12m-wds (Hugging Face dataset)")
                else:
                    _validate_local_or_hf_id(dataset_cfg.get("dataset_path"), "FLUX raw Hugging Face dataset")
            elif dataset_format == "hf_repo":
                _validate_local_or_hf_id(dataset_cfg.get("dataset_path"), "FLUX raw Hugging Face dataset")
            else:
                kind = "file" if dataset_format == "jsonl" else "dir"
                _require_path(dataset_cfg.get("dataset_path"), "FLUX raw image-text dataset", kind=kind)
            encoder_cfg = _encoder_config(model_cfg, model, str(model_name))
            _validate_local_or_hf_id(encoder_cfg.get("t5_encoder"), "FLUX T5 encoder")
            _validate_local_or_hf_id(encoder_cfg.get("clip_encoder"), "FLUX CLIP encoder")
            _validate_local_or_hf_id(encoder_cfg.get("autoencoder"), "FLUX autoencoder checkpoint")
        elif dataset_type == "precomputed":
            _require_path(dataset_cfg.get("dataset_path"), "FLUX precomputed dataset", kind="dir")
            prompt_dropout_prob = float(processor_cfg.get("prompt_dropout_prob", 0.0) or 0.0)
            if prompt_dropout_prob > 0.0:
                empty_dir = processor_cfg.get("empty_encodings_path")
                _require_path(empty_dir, "FLUX empty encodings directory", kind="dir")
                _require_path(str(Path(empty_dir) / "t5_empty.npy"), "FLUX empty T5 encoding", kind="file")
                _require_path(
                    str(Path(empty_dir) / "clip_empty.npy"), "FLUX empty CLIP encoding", kind="file"
                )
        else:
            _fail(f"unsupported FLUX dataset_type: {dataset_type!r}")
        _require_optional_path(
            model_cfg.get("load_from_pretrained_path"),
            "FLUX DiT initialization checkpoint",
        )
    elif model_name in _BENCHMARK_DOWNLOADS - {"flux-dev"}:
        _validate_benchmark_model(model_name, dataset_cfg, model_cfg, model)
    else:
        _fail(f"unsupported diffusion model for prepare hook: {model_name!r}")

    _log(
        "validated "
        f"module={selected_module} stage={getattr(backend_args, 'stage', None)} "
        f"trainer={trainer.get('name')} model={model.get('name')}"
    )
    for key, value in download_env.items():
        print(f"env.{key}={value}")
    print("env.PREPARED=1")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Primus diffusion training environment")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config")
    parser.add_argument("--data_path", type=Path, required=False, help="Reserved for hook API compatibility")
    parser.add_argument(
        "--primus_path", type=Path, required=False, help="Reserved for hook API compatibility"
    )
    parser.add_argument("--patch_args", type=Path, required=False, help="Reserved for hook API compatibility")
    parser.add_argument("--backend_path", type=str, default=None, help="Unused; diffusion is in-tree")
    parser.add_argument("--module_name", type=str, default=None, help="Override module name to validate")
    args, _unknown = parser.parse_known_args()

    if args.backend_path:
        _fail("diffusion is an in-tree backend and does not support --backend_path")

    validate_diffusion_config(args.config, module_name=args.module_name)


if __name__ == "__main__":
    main()
