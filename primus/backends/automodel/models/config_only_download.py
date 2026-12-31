###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Download only the config files of a Hub model that pretraining builds from scratch.

WHY:
  ``NeMoAutoDiffusionPipeline.from_config`` -- the random-initialisation path of
  pretraining (``model.mode: pretrain``) -- resolves a Hugging Face Hub id with
  ``resolve_diffusion_model_dir``, which runs ``snapshot_download`` on the whole
  repository: the transformer weights, the text encoders and the VAE (54 GB for
  FLUX.1-schnell, 75 GB for Wan 2.1 T2V 14B, 118 GB for Wan 2.2 T2V A14B). Unless
  ``pipeline_spec`` asks for the full pipeline, it then reads only
  ``model_index.json`` and ``<subfolder>/config.json`` and builds the transformer
  with random weights; a transformer with a custom AutoModel implementation is
  built from its ``config.json`` too, with no weights loaded.

WHAT (NO AutoModel fork):
  Wraps ``from_config`` so a Hub id is first downloaded with
  ``allow_patterns=["*.json"]`` (the repository's configs and indexes, a few hundred
  KB), and the snapshot directory is passed on in its place. AutoModel takes a
  local directory as it is, so it downloads nothing more, and it builds the same
  transformer from the same config. Where a cache already holds the full
  snapshot, that same directory is returned. Everything else is passed on
  unchanged, so the call behaves as AutoModel's own:

    - a local path;
    - ``pipeline_spec`` with ``load_full_pipeline`` and ``pipeline_cls`` (the
      full pipeline is loaded, so its weights are needed);
    - ``HF_HUB_OFFLINE=1`` (AutoModel resolves the id from the cache);
    - a config-only download that fails: AutoModel then downloads the repository
      itself and reports any error as before, with a warning logged here.

  Fine-tuning loads weights through ``from_pretrained`` and is not affected.
  Unconditional: the result is the same model, from fewer downloaded files.
"""
from __future__ import annotations

import functools
import logging
import os
import re
from typing import Any, Callable

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusConfigOnlyDownload]"
_PATCHED_ATTR = "_primus_config_only_download"
CONFIG_PATTERNS = ["*.json"]
# A Hub repository id, ``<namespace>/<name>``.
_HUB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$")


def _spec_value(pipeline_spec: Any, key: str) -> Any:
    if pipeline_spec is None:
        return None
    if isinstance(pipeline_spec, dict):
        return pipeline_spec.get(key)
    getter = getattr(pipeline_spec, "get", None)
    if callable(getter):
        return getter(key, None)
    return getattr(pipeline_spec, key, None)


def loads_full_pipeline(pipeline_spec: Any) -> bool:
    """Whether ``from_config`` loads the full pipeline (and so its weights)."""
    return bool(_spec_value(pipeline_spec, "load_full_pipeline")) and bool(
        _spec_value(pipeline_spec, "pipeline_cls")
    )


def config_only_dir(model_id: Any, pipeline_spec: Any, download: Callable[..., str] | None = None) -> Any:
    """The directory to build ``model_id`` from: a config-only snapshot of a Hub
    id, or ``model_id`` itself where the full repository is needed or the id is
    not a Hub id. ``download`` is ``huggingface_hub.snapshot_download``."""
    if not isinstance(model_id, str) or os.path.isdir(model_id) or not _HUB_ID_RE.match(model_id):
        return model_id
    if loads_full_pipeline(pipeline_spec) or os.environ.get("HF_HUB_OFFLINE", "0") == "1":
        return model_id
    try:
        if download is None:
            from huggingface_hub import snapshot_download as download
        local = download(model_id, allow_patterns=CONFIG_PATTERNS)
    except Exception as exc:  # noqa: BLE001 -- AutoModel retries and reports it
        logger.warning(
            "%s could not download the config files of %s (%s: %s); AutoModel downloads the whole repository",
            _LOG_PREFIX,
            model_id,
            type(exc).__name__,
            exc,
        )
        return model_id
    logger.info(
        "%s %s: downloaded its config files only (pretraining starts from random weights) -> %s",
        _LOG_PREFIX,
        model_id,
        local,
    )
    return local


def install(pipeline_cls: Any = None) -> bool:
    """Wrap ``NeMoAutoDiffusionPipeline.from_config``.

    Idempotent: returns True if it is already wrapped. Returns False, and changes
    nothing, when the class or method is not there.
    """
    if pipeline_cls is None:
        try:
            from nemo_automodel._diffusers.auto_diffusion_pipeline import (
                NeMoAutoDiffusionPipeline as pipeline_cls,
            )
        except ImportError as exc:
            logger.warning(
                "%s NeMoAutoDiffusionPipeline is not importable (%s); not installed", _LOG_PREFIX, exc
            )
            return False

    if pipeline_cls.__dict__.get(_PATCHED_ATTR, False):
        return True
    original = pipeline_cls.__dict__.get("from_config")
    if not isinstance(original, classmethod):
        logger.warning(
            "%s %s.from_config is not a classmethod in this AutoModel; not installed, so pretraining "
            "downloads whole Hub repositories",
            _LOG_PREFIX,
            pipeline_cls.__name__,
        )
        return False
    func = original.__func__

    @functools.wraps(func)
    def from_config(cls, model_id, pipeline_spec, *args, **kwargs):
        return func(cls, config_only_dir(model_id, pipeline_spec), pipeline_spec, *args, **kwargs)

    pipeline_cls.from_config = classmethod(from_config)
    setattr(pipeline_cls, _PATCHED_ATTR, True)
    logger.info("%s from_config downloads only the config files of a Hub model", _LOG_PREFIX)
    return True
