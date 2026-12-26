###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Registers the data sources (imported by ``components.load_all``): ``latents``, ``online``,
``synthetic_latents`` (random latents of a configured shape, for step-time runs) and ``preference_pairs`` (the DPO source)."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from primus.backends.diffusion.diffusers.data.config import DataConfig
from primus.backends.diffusion.diffusers.data.latents import (
    LatentsSource,
    resolve_adapter,
)
from primus.backends.diffusion.diffusers.trainer.data_source import (
    dp_slice,
    register_data_source,
)


def _path(config: Mapping[str, Any]) -> str:
    path = config.get("path")
    if not path:
        raise ValueError("data.path is required by this data source")
    return str(path)


def _adapter(model: Any, cfg: DataConfig, synthetic: bool = False):
    return resolve_adapter(model, cfg.adapter, cfg.normalize_latents, synthetic)


def build_latents(model: Any = None, config: Optional[Mapping[str, Any]] = None) -> LatentsSource:
    config = config or {}
    cfg = DataConfig.from_options()
    dp_rank, dp_size = dp_slice(config)
    return LatentsSource(_path(config), cfg, dp_rank, dp_size, adapter=_adapter(model, cfg))


def build_synthetic_latents(model: Any = None, config: Optional[Mapping[str, Any]] = None):
    from primus.backends.diffusion.diffusers.data.synthetic import (
        SyntheticConfig,
        SyntheticLatentsSource,
    )

    cfg = DataConfig.from_options()
    dp_rank, dp_size = dp_slice(config or {})
    return SyntheticLatentsSource(
        SyntheticConfig.from_options(),
        cfg,
        dp_rank,
        dp_size,
        adapter=_adapter(model, cfg, synthetic=True),
        device=(config or {}).get("device"),
    )


def build_online(model: Any = None, config: Optional[Mapping[str, Any]] = None):
    from primus.backends.diffusion.diffusers.data.online import (
        OnlineEncodingSource,
        load_callable,
    )

    config = config or {}
    cfg = DataConfig.from_options()
    missing = [k for k in ("reader", "vae", "text_encoder") if not getattr(cfg, k)]
    if missing:
        raise ValueError("the online data source needs primus_diffusion_data." + ", ".join(missing))
    device = config.get("device")  # the trainer's device (a gloo run on a GPU node is on the CPU)
    if device is None:
        try:
            import torch

            device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            device = "cpu"
    dp_rank, dp_size = dp_slice(config)
    parts = {
        k: load_callable(getattr(cfg, k))(config=config, device=device)
        for k in ("reader", "vae", "text_encoder")
    }
    return OnlineEncodingSource(
        parts["reader"], parts["vae"], parts["text_encoder"], cfg, dp_rank, dp_size,
        adapter=_adapter(model, cfg), device=device,
    )  # fmt: skip


def build_preference_pairs(model: Any = None, config: Optional[Mapping[str, Any]] = None):
    from primus.backends.diffusion.diffusers.data.pairs import PreferencePairSource

    config = config or {}
    rejected = config.get("rejected_path")
    if not rejected:
        raise ValueError(
            "data.source preference_pairs needs data.rejected_path (the rejected latents; data.path is the chosen)"
        )
    from primus.backends.diffusion.diffusers.data.pairs import check_aligned

    chosen = build_latents(model, config)
    rejected_source = build_latents(model, {**config, "path": rejected})
    check_aligned(chosen, rejected_source)
    return PreferencePairSource(chosen, rejected_source)


register_data_source("latents", build_latents)
register_data_source("online", build_online)
register_data_source("synthetic_latents", build_synthetic_latents)
register_data_source("preference_pairs", build_preference_pairs, provides_pairs=True)
