###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Report the run's model TFLOP per sample on one ``[PERF]`` line.

HOW THIS RELATES TO THE OTHER METRICS HERE

The automodel backend's throughput metrics -- ``step_time``,
``samples_per_sec``, ``samples_per_sec_per_gpu``, ``mem`` -- are produced by
nemo_automodel itself on its ``[TRAIN]`` line, one per logging window. Primus
does not own that line. TFLOP/s is the one performance figure the backend does
not compute at all, so Primus supplies the per-sample FLOP count once, and any
window's TFLOP/s per GPU is ``tflops_per_sample x samples_per_sec_per_gpu``.

NOT A PATCH

Nothing here wraps an upstream method. ``AutoModelPretrainTrainer.train()``
calls :func:`perf_line` once, after the recipe's ``setup()`` has built the model
and the dataloader and before the train loop, and logs the line on rank 0. The
setting is read at that call, so every job honours its own value. The module
lives in the patches package because that is where the backend's ``primus_*``
settings are declared (the trainer's unknown-setting warning and the settings
tests read the declarations from here).

SCOPE

Only the synthetic FLUX.1 and Wan dataloaders, whose geometry is in the config
(``latent_*``, ``text_seq_len``). The real-data loaders pick a resolution from
cache buckets at run time, so their per-sample count is not known up front and
nothing is reported rather than a count for the wrong shape. Architectures are
matched by exact class name; anything else (e.g. FLUX.3) reports nothing.

WHAT THE NUMBER MEANS

Model FLOPs: 1 forward + 2 backward, no recompute term. The arithmetic is in
``primus.tools.metrics.flops``: Wan follows an established upstream accounting
for the same architecture; FLUX.1 uses nemo_automodel's ``flux_flops``, a slight
undercount -- it understates rather than flatters.
"""

import logging
from typing import Any, Optional

from primus.backends.automodel import options
from primus.tools.metrics.automodel_log import format_perf_line
from primus.tools.metrics.flops import (
    FluxGeometry,
    WanGeometry,
    flux_tflops_per_sample,
    wan_tflops_per_sample,
)

logger = logging.getLogger(__name__)

options.declare("primus_perf", "emit_model_tflops")

FLUX_SYNTHETIC_LOADER = "primus.backends.automodel.models.flux.data.synthetic.SyntheticFluxDataloaderConfig"
WAN_SYNTHETIC_LOADER = "primus.backends.automodel.models.wan.data.synthetic.SyntheticWanDataloaderConfig"


def enabled() -> bool:
    """``primus_perf.emit_model_tflops``, on by default: reporting a number changes no numerics."""
    return options.flag("primus_perf.emit_model_tflops", True)


def _dotted_name(target: Any) -> str:
    """AutoModel's config resolves ``_target_`` to the object; accept that or the string."""
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", "")
    qualname = getattr(target, "__qualname__", "")
    return f"{module}.{qualname}" if module and qualname else ""


def _dataloader(recipe: Any) -> str:
    return _dotted_name(recipe.cfg.get("data.dataloader._target_", None))


def _flux_tflops_per_sample(recipe: Any, config: Any) -> Optional[float]:
    """Per-sample model TFLOP for FLUX.1 on the synthetic loader, from its configured geometry."""
    if _dataloader(recipe) != FLUX_SYNTHETIC_LOADER:
        logger.debug("[PrimusPerf] FLUX run without the synthetic loader: geometry unknown, no TFLOP/s")
        return None
    from primus.backends.automodel.models.flux.data.synthetic import (
        SyntheticFluxDataloaderConfig as Loader,
    )

    geometry = FluxGeometry.from_diffusers(config)
    # latent_h/latent_w are res/8 (the VAE latent); the model packs 2x2 into tokens.
    latent_h = int(recipe.cfg.get("data.dataloader.latent_h", Loader.latent_h))
    latent_w = int(recipe.cfg.get("data.dataloader.latent_w", Loader.latent_w))
    text_tokens = int(recipe.cfg.get("data.dataloader.text_seq_len", Loader.text_seq_len))
    image_tokens = geometry.image_tokens_per_sample(latent_h, latent_w)
    return flux_tflops_per_sample(geometry, image_tokens=image_tokens, text_tokens=text_tokens)


def _wan_tflops_per_sample(recipe: Any, config: Any) -> Optional[float]:
    """Per-sample model TFLOP for Wan on the synthetic loader, from its configured geometry."""
    if _dataloader(recipe) != WAN_SYNTHETIC_LOADER:
        logger.debug("[PrimusPerf] Wan run without the synthetic loader: geometry unknown, no TFLOP/s")
        return None
    # Imported here: the dataloader module pulls in torch.
    from primus.backends.automodel.models.wan.data.synthetic import (
        DEFAULT_LATENT_H,
        DEFAULT_LATENT_T,
        DEFAULT_LATENT_W,
        DEFAULT_TEXT_SEQ,
    )

    geometry = WanGeometry.from_diffusers(config)
    latent_t = int(recipe.cfg.get("data.dataloader.latent_t", DEFAULT_LATENT_T))
    latent_h = int(recipe.cfg.get("data.dataloader.latent_h", DEFAULT_LATENT_H))
    latent_w = int(recipe.cfg.get("data.dataloader.latent_w", DEFAULT_LATENT_W))
    text_seq_len = int(recipe.cfg.get("data.dataloader.text_seq_len", DEFAULT_TEXT_SEQ))
    query_tokens = geometry.query_tokens_per_sample(latent_t, latent_h, latent_w)
    # One sequence per sample: the synthetic loader does not pack several clips into
    # one, so the sum of squares is just query_tokens**2 (see flops.wan_flops).
    return wan_tflops_per_sample(geometry, query_tokens=query_tokens, context_tokens=text_seq_len)


# Exact class names: a substring match would send FLUX.3 (Flux3Transformer2DModel)
# to the FLUX.1 formula.
_FORMULAS = {
    "FluxTransformer2DModel": _flux_tflops_per_sample,
    "WanTransformer3DModel": _wan_tflops_per_sample,
}


def model_tflops_per_sample(recipe: Any) -> Optional[float]:
    """TFLOP executed per sample, as model FLOPs, or None when unknown.

    None is a deliberate outcome, not a failure: an architecture or dataloader whose
    per-sample count cannot be computed reports no TFLOP/s rather than a wrong one.
    """
    config = getattr(getattr(recipe, "model", None), "config", None)
    if config is None:
        logger.debug("[PrimusPerf] no model config to count FLOPs from")
        return None
    architecture = str(getattr(config, "_class_name", "") or "")
    formula = _FORMULAS.get(architecture)
    if formula is None:
        logger.debug("[PrimusPerf] no FLOPs formula for %s; TFLOP/s will be absent", architecture or "?")
        return None
    return formula(recipe, config)


def perf_line(recipe: Any) -> Optional[str]:
    """The ``[PERF]`` line for ``recipe``, or None when there is nothing to report.

    Never raises: a measurement line does not get to end a training run.
    """
    try:
        tflops = model_tflops_per_sample(recipe)
    except Exception as exc:  # noqa: BLE001 -- degrade, never fail the run
        logger.warning("[PrimusPerf] could not compute the per-sample FLOP count: %s", exc)
        return None
    if tflops is None or not tflops > 0:
        return None
    return format_perf_line(tflops)
