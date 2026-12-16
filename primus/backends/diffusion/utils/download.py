###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Download AMDiffusionBenchmark models and datasets into the Hugging Face cache.

``primus-cli`` runs this from the diffusion prepare hook, before the training
processes start. Model repos land in ``<cache>/hub``. Dataset repos land in
``<cache>/datasets/<org>/<name>``. The cache root is ``PRIMUS_HF_HOME`` when
that is set. Otherwise an explicit ``HF_HOME`` is used, except when it equals
the runner's automatic ``$DATA_PATH/huggingface``. The fallback is
``~/cache/huggingface``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# PR 4 adds metadata.csv so prompts load next to the clips. Pin the commit:
# ``refs/pr/4`` moves when that pull request gains another commit.
DISNEY_DATASET_REPO = "Wild-Heart/Disney-VideoGeneration-Dataset"
DISNEY_DATASET_REVISION = "316b85f5d7c263260cc526a25eece96cc30e0c06"

_MODEL_FILES: dict[str, tuple[str, str]] = {
    "flux-dev": ("black-forest-labs/FLUX.1-dev", "flux1-dev.safetensors"),
    "wan2.1-i2v": ("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers", "transformer"),
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors"),
    "stable-diffusion-xl": ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors"),
    "mochi-1": ("genmo/mochi-1-preview", "dit.safetensors"),
    "hunyuan-video": ("hunyuanvideo-community/HunyuanVideo", "transformer"),
}
_MODEL_DOWNLOAD_PATTERNS: dict[str, list[str]] = {
    # ae.safetensors is the FLUX autoencoder; _companion_paths reads it from the
    # same snapshot as the DiT weights, so it has to be fetched here too.
    "flux-dev": ["flux1-dev.safetensors", "ae.safetensors"],
    "mochi-1": ["dit.safetensors", "encoder.safetensors"],
    # A pattern of "transformer" matches no files: the weights live under that
    # directory. The LLaMA encoder, its tokenizer, and the VAE are fetched by
    # _companion_paths, which denoiser-only and synthetic runs never call.
    "hunyuan-video": ["transformer/*"],
    "wan2.1-i2v": ["transformer/*"],
}
_MOCHI_T5_DOWNLOAD_PATTERNS = [
    "config.json",
    "pytorch_model*.bin",
    "pytorch_model.bin.index.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]
_DATASETS: dict[str, tuple[str, str | None]] = {
    "flux-dev": ("frank-chieng/chinese_architecture_siheyuan", None),
    "wan2.1-i2v": (DISNEY_DATASET_REPO, DISNEY_DATASET_REVISION),
    "sdxl": ("frank-chieng/chinese_architecture_siheyuan", None),
    "stable-diffusion-xl": ("frank-chieng/chinese_architecture_siheyuan", None),
    "mochi-1": (DISNEY_DATASET_REPO, DISNEY_DATASET_REVISION),
    "hunyuan-video": (DISNEY_DATASET_REPO, DISNEY_DATASET_REVISION),
}


def _log(message: str) -> None:
    print(f"[INFO] diffusion assets: {message}", file=sys.stderr)


def huggingface_home() -> Path:
    """Cache directory for benchmark downloads."""
    requested = os.environ.get("PRIMUS_HF_HOME")
    if requested:
        return Path(requested).expanduser()
    current = os.environ.get("HF_HOME")
    data_path = os.environ.get("DATA_PATH")
    automatic = str(Path(data_path) / "huggingface") if data_path else None
    if current and current != automatic:
        return Path(current).expanduser()
    return Path.home() / "cache" / "huggingface"


def dataset_root() -> Path:
    """Folder that holds dataset repos, separate from the model hub cache."""
    root = huggingface_home() / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def dataset_folder(repo_id: str) -> Path:
    """Stable directory for one dataset repo: ``datasets/<org>/<name>``."""
    return dataset_root() / repo_id


def configure_huggingface_cache() -> Path:
    """Point Hugging Face clients at the benchmark cache for this process."""
    home = huggingface_home()
    hub = home / "hub"
    processed = home / "datasets-cache"
    home.mkdir(parents=True, exist_ok=True)
    hub.mkdir(parents=True, exist_ok=True)
    dataset_root()
    processed.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(home)
    os.environ["HF_HUB_CACHE"] = str(hub)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub)
    os.environ["HF_DATASETS_CACHE"] = str(processed)
    _link_existing_token(home)
    return home


def cache_env() -> dict[str, str]:
    """Environment lines the prepare hook exports to the training processes."""
    home = configure_huggingface_cache()
    return {
        "HF_HOME": str(home),
        "HF_HUB_CACHE": str(home / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(home / "hub"),
        "HF_DATASETS_CACHE": str(home / "datasets-cache"),
    }


def _link_existing_token(home: Path) -> None:
    """Use an existing ``~/.hf_token`` without copying or printing it."""
    destination = home / "token"
    source = Path.home() / ".hf_token"
    if destination.exists() or destination.is_symlink() or not source.is_file():
        return
    destination.symlink_to(source)


def _is_hf_repo(value: str) -> bool:
    path = Path(value).expanduser()
    if path.exists() or value.startswith(("/", "./", "../", "~")):
        return False
    parts = value.split("/")
    if len(parts) != 2 or not all(parts):
        return False
    return not value.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt"))


def _distributed_rank() -> int | None:
    """Return the process rank, or None when distributed is not initialized."""
    try:
        import torch.distributed as dist
    except ImportError:
        return None
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return None


def _on_rank0_then_others(download):
    """Run ``download`` on rank 0 first so other ranks hit a warm cache."""
    rank = _distributed_rank()
    result = download() if rank in (None, 0) else None
    if rank is None:
        return result
    import torch.distributed as dist

    dist.barrier()
    if rank != 0:
        result = download()
    return result


MIRROR_URL_ENV = "PRIMUS_HF_MIRROR_URL"
MIRROR_SAS_ENV = "PRIMUS_HF_MIRROR_SAS"
MIRROR_MANIFEST = "manifest.sha256"


def _mirror_url(base: str, relative: str) -> str:
    from urllib.parse import quote

    url = f"{base.rstrip('/')}/{quote(relative)}"
    sas = os.environ.get(MIRROR_SAS_ENV, "").lstrip("?")
    return f"{url}?{sas}" if sas else url


def _mirror_manifest(base: str, repo_id: str) -> list[tuple[str, str]]:
    """``(sha256, relative path)`` for every file the mirror holds for ``repo_id``."""
    import urllib.request

    with urllib.request.urlopen(_mirror_url(base, f"{repo_id}/{MIRROR_MANIFEST}"), timeout=60) as response:
        text = response.read().decode()
    entries = []
    for line in text.splitlines():
        if line.strip():
            digest, relative = line.strip().split(None, 1)
            entries.append((digest.lower(), relative.lstrip("*").strip()))
    return entries


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _mirror_snapshot(repo_id: str, allow_patterns: list[str] | None) -> str:
    """Fetch ``repo_id`` from our blob mirror into ``<cache>/mirror/<repo_id>``.

    The mirror keeps a repo the hub no longer serves (genmo/mochi-1-preview
    disappeared on 2026-12-07) at ``<mirror>/<repo_id>/<path>``, listed with
    sha256 sums in ``<repo_id>/manifest.sha256``. Every file is checked against
    its sum, so a damaged or swapped blob fails here instead of in training.
    """
    import fnmatch
    import urllib.request

    base = os.environ[MIRROR_URL_ENV]
    entries = _mirror_manifest(base, repo_id)
    if allow_patterns:
        entries = [e for e in entries if any(fnmatch.fnmatch(e[1], p) for p in allow_patterns)]
    if not entries:
        raise FileNotFoundError(f"mirror has no files for {repo_id} matching {allow_patterns}")
    root = huggingface_home() / "mirror" / repo_id
    for digest, relative in entries:
        target = (root / relative).resolve()
        if Path(relative).is_absolute() or not target.is_relative_to(root.resolve()):
            raise ValueError(f"mirror path escapes the repository cache: {relative!r}")
        if target.is_file() and _sha256(target) == digest:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False
        ) as handle:
            partial = Path(handle.name)
        try:
            _log(f"Downloading {repo_id}/{relative} from the mirror")
            with urllib.request.urlopen(_mirror_url(base, f"{repo_id}/{relative}"), timeout=600) as response:
                with partial.open("wb") as handle:
                    for block in iter(lambda: response.read(16 << 20), b""):
                        handle.write(block)
            actual = _sha256(partial)
            if actual != digest:
                raise ValueError(
                    f"mirror copy of {repo_id}/{relative} has sha256 {actual}, manifest says {digest}"
                )
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return str(root)


def _snapshot(
    repo_id: str,
    *,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> str:
    from huggingface_hub import snapshot_download

    def download() -> str:
        home = configure_huggingface_cache()
        _log(f"Downloading {repo_id} (model) into {home / 'hub'}")
        kwargs: dict[str, object] = {"repo_id": repo_id, "cache_dir": str(home / "hub")}
        if revision:
            kwargs["revision"] = revision
        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        try:
            return snapshot_download(**kwargs)
        except Exception as error:
            if not os.environ.get(MIRROR_URL_ENV):
                raise
            # The mirror holds one copy per repo, not per revision.
            _log(f"Hugging Face download of {repo_id} failed ({error!r}); trying the mirror")
            try:
                return _mirror_snapshot(repo_id, allow_patterns)
            except Exception as mirror_error:
                raise mirror_error from error

    return _on_rank0_then_others(download)


def _snapshot_dataset(repo_id: str, *, revision: str | None = None) -> str:
    """Download a dataset repo into ``datasets/<org>/<name>``, not the model hub."""
    from huggingface_hub import snapshot_download

    def download() -> str:
        configure_huggingface_cache()
        local_dir = dataset_folder(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        blob_cache = dataset_root() / ".hub"
        blob_cache.mkdir(parents=True, exist_ok=True)
        _log(f"Downloading {repo_id} (dataset) into {local_dir}")
        kwargs: dict[str, str] = {
            "repo_id": repo_id,
            "repo_type": "dataset",
            "cache_dir": str(blob_cache),
            "local_dir": str(local_dir),
        }
        if revision:
            kwargs["revision"] = revision
        snapshot_download(**kwargs)
        return str(local_dir)

    return _on_rank0_then_others(download)


def materialize_pretrained(model_name: str, pretrained: str | None) -> str:
    """Return a local checkpoint path, downloading the official repo when needed."""
    spec = _MODEL_FILES.get(model_name)
    if spec is None:
        return str(pretrained or "")
    default_repo, relative = spec
    text = str(pretrained or "").strip()
    # YAML templates ship ``/path/to/...`` as "not set"; download the official file.
    if not text or text.startswith("/path/to/"):
        text = ""
    local = Path(text).expanduser() if text else None
    if local is not None and local.exists():
        return str(local)
    repo_id = default_repo
    filename = relative
    if text and _is_hf_repo(text):
        repo_id = text
    elif text:
        raise FileNotFoundError(f"{model_name} checkpoint does not exist: {text}")
    patterns = _MODEL_DOWNLOAD_PATTERNS.get(model_name)
    if patterns is None and filename:
        patterns = [filename]
    snapshot = _snapshot(repo_id, allow_patterns=patterns)
    target = Path(snapshot) / filename
    if not target.exists():
        raise FileNotFoundError(f"{repo_id} has no {filename} in {snapshot}")
    _log(f"{model_name} checkpoint: {target}")
    return str(target)


def materialize_dataset(model_name: str, dataset_path: str | None, revision: str | None = None) -> str:
    """Return a local dataset directory, downloading the repo when needed."""
    default = _DATASETS.get(model_name)
    text = str(dataset_path or "").strip()
    if text.startswith("synthetic:") or text.endswith(".pt"):
        return text
    local = Path(text).expanduser() if text else None
    if local is not None and local.exists():
        return str(local)
    if text and _is_hf_repo(text):
        repo_id = text
        rev = revision
    elif not text and default is not None:
        repo_id, default_rev = default
        # An explicit revision wins over the table, including the empty-path default.
        rev = revision or default_rev
    else:
        return text
    if repo_id == DISNEY_DATASET_REPO and not rev:
        rev = DISNEY_DATASET_REVISION
    return _snapshot_dataset(repo_id, revision=rev)


def prefetch_huggingface_repo(value: str | None, *, allow_patterns: list[str] | None = None) -> None:
    text = str(value or "").strip()
    if text and _is_hf_repo(text):
        if allow_patterns is None:
            # Root weight and tokenizer files only. Nested fp16/onnx/openvino copies
            # are not used by the SDXL CLIP encoders.
            allow_patterns = ["*.safetensors", "*.bin", "*.json", "*.txt", "*.model", "*.tiktoken"]
        _snapshot(text, allow_patterns=allow_patterns)


def _blank(value: object) -> bool:
    text = str(value or "").strip()
    return not text or text.startswith("/path/to/")


def _checkpoint_root(weights: str) -> Path:
    path = Path(weights)
    if path.is_file() or path.name == "transformer":
        return path.parent
    return path


def tokenizer_dir(model_path: str) -> str:
    """Tokenizer folder for a downloaded text encoder.

    Diffusers snapshots keep ``tokenizer/`` next to ``text_encoder/``.
    """
    path = Path(model_path)
    if (path / "tokenizer_config.json").is_file():
        return str(path)
    sibling = path.parent / "tokenizer"
    if (sibling / "tokenizer_config.json").is_file():
        return str(sibling)
    return str(path)


def _require_file(path: Path, description: str) -> str:
    if not path.exists():
        raise FileNotFoundError(f"{description} was not in the downloaded snapshot: {path}")
    return str(path)


def _companion_paths(model_name: str, weights: str, encoder: dict[str, object]) -> dict[str, str]:
    """Local encoder files that belong to the downloaded checkpoint."""
    if not weights:
        return {}
    root = _checkpoint_root(weights)
    found: dict[str, str] = {}
    if model_name == "flux-dev" and _blank(encoder.get("autoencoder")):
        found["VAE_CHECKPOINT"] = _require_file(root / "ae.safetensors", "FLUX autoencoder")
    elif model_name == "wan2.1-i2v":
        needed = {
            "TEXT_ENCODER": "t5_encoder",
            "VAE_CHECKPOINT": "autoencoder",
            "CLIP_CHECKPOINT": "image_encoder",
        }
        if any(_blank(encoder.get(key)) for key in needed.values()):
            snapshot = _snapshot(
                "Wan-AI/Wan2.1-I2V-14B-480P",
                allow_patterns=[
                    "Wan2.1_VAE.pth",
                    "models_t5_umt5-xxl-enc-bf16.pth",
                    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                ],
            )
            files = {
                "TEXT_ENCODER": Path(snapshot) / "models_t5_umt5-xxl-enc-bf16.pth",
                "VAE_CHECKPOINT": Path(snapshot) / "Wan2.1_VAE.pth",
                "CLIP_CHECKPOINT": Path(snapshot) / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            }
            for env_key, cfg_key in needed.items():
                if _blank(encoder.get(cfg_key)):
                    found[env_key] = _require_file(files[env_key], env_key)
    elif model_name in {"sdxl", "stable-diffusion-xl"} and _blank(encoder.get("autoencoder")):
        vae = Path(weights) if Path(weights).is_file() else root / "sd_xl_base_1.0.safetensors"
        found["VAE_CHECKPOINT"] = _require_file(vae, "SDXL autoencoder")
    elif model_name == "mochi-1" and _blank(encoder.get("autoencoder")):
        found["VAE_CHECKPOINT"] = _require_file(root / "encoder.safetensors", "Mochi VAE encoder")
    elif model_name == "hunyuan-video":
        # Keep these out of _MODEL_DOWNLOAD_PATTERNS. materialize_pretrained
        # runs for denoiser-only and for build_hunyuan_model, including
        # synthetic runs that skip this function.
        llm_root, vae_root = _hunyuan_companion_roots(root, encoder)
        if _blank(encoder.get("llm")):
            found["LLM_ENCODER"] = _require_file(llm_root / "text_encoder", "HunyuanVideo LLaMA encoder")
        # The community snapshot sometimes ships ``vae/`` and sometimes does not.
        # Latent batches do not need it; raw video does, and the caller can set
        # ``encoder.autoencoder`` when the folder lives somewhere else.
        if _blank(encoder.get("autoencoder")) and (vae_root / "vae").exists():
            found["VAE_CHECKPOINT"] = str(vae_root / "vae")
    return found


def _hunyuan_companion_roots(root: Path, encoder: dict[str, object]) -> tuple[Path, Path]:
    """Download the LLaMA encoder, and the VAE with it, when the encoder is absent.

    A transformer-only snapshot has neither companion, so a full run fetches
    both. A tree that already has ``text_encoder/`` but no ``vae/`` is the
    community layout that does not ship a VAE. Latent batches do not need one,
    and downloading it here would turn that optional folder into a hub fetch.
    """
    llm_root = root
    vae_root = root
    missing_llm = _blank(encoder.get("llm")) and not (root / "text_encoder").exists()
    if not missing_llm:
        return llm_root, vae_root
    patterns = ["text_encoder/*", "tokenizer/*"]
    missing_vae = _blank(encoder.get("autoencoder")) and not (root / "vae").exists()
    if missing_vae:
        patterns.append("vae/*")
    downloaded = Path(_snapshot(_MODEL_FILES["hunyuan-video"][0], allow_patterns=patterns))
    if missing_vae:
        return downloaded, downloaded
    return downloaded, vae_root


_ENCODER_ENV_KEYS = {
    "VAE_CHECKPOINT": "autoencoder",
    "LLM_ENCODER": "llm",
    "TEXT_ENCODER": "t5_encoder",
    "CLIP_CHECKPOINT": "image_encoder",
}


def _replace_with_download(value: str | None) -> bool:
    text = str(value or "").strip()
    return not text or text.startswith("/path/to/") or _is_hf_repo(text)


def stage_benchmark_assets(
    model_name: str,
    *,
    dataset_path: str | None,
    pretrained: str | None,
    revision: str | None = None,
    encoder: dict[str, object] | None = None,
) -> dict[str, str]:
    """Download benchmark weights and the dataset, and return env exports."""
    env = cache_env()
    encoder = dict(encoder or {})
    dataset_text = str(dataset_path or "").strip()
    if dataset_text.startswith("synthetic:"):
        _log(f"Skipping asset downloads for pre-encoded benchmark dataset: {dataset_text}")
        return env
    weights = materialize_pretrained(model_name, pretrained)
    if weights and _replace_with_download(pretrained):
        env["PRETRAINED_PATH"] = weights
    data = materialize_dataset(model_name, dataset_path, revision=revision)
    if data and data != str(dataset_path or "").strip() and _replace_with_download(dataset_path):
        env["DATASET_PATH"] = data
    if os.environ.get("BENCHMARK_DENOISER_ONLY") != "1":
        env.update(_companion_paths(model_name, weights, encoder))
        for key, value in encoder.items():
            if isinstance(value, str):
                patterns = (
                    _MOCHI_T5_DOWNLOAD_PATTERNS
                    if model_name == "mochi-1" and key in {"t5", "text_encoder"}
                    else None
                )
                prefetch_huggingface_repo(value, allow_patterns=patterns)
    return env
