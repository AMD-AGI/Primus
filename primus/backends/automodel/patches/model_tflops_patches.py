###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Report the run's model TFLOP per sample, as a standard performance metric.

HOW THIS RELATES TO THE OTHER METRICS HERE

The automodel backend's throughput metrics -- ``step_time``,
``samples_per_sec``, ``samples_per_sec_per_gpu``, ``mem`` -- are produced by
nemo_automodel itself on its ``[TRAIN]`` line, one per logging window. Primus
does not own that line. TFLOP/s is the one performance figure the backend does
not compute at all (``grep -ci tflop`` over the recipe returns 0), so Primus
supplies it, and this patch is where.

It is on by default, like any other performance metric, and reports nothing
rather than a wrong number for an architecture with no formula.

WHY ONE LINE AT RUN START RATHER THAN ONE PER STEP

The per-sample count is a constant for a run: it falls out of the model config
and the dataloader geometry, neither of which changes. TFLOP/s for any window is
therefore ``tflops_per_sample x samples_per_sec_per_gpu``, and the second factor
is already on every ``[TRAIN]`` line. Emitting the constant once is
information-complete and costs one log line instead of one per window.

Appending it to the ``[TRAIN]`` line itself -- which is how the Primus diffusion
backend reports ``tflops/s=`` -- is not available here: that line lives inside
``run_train_validation_loop``, and ``_source_patch`` allows a method to be
rewritten only once, which ``primus_train.defer_host_sync`` already does.

WHY IT WRAPS THE TRAIN LOOP

``_apply_patches()`` runs ``before_train``, which is deliberately *before*
``TrainDiffusionRecipe`` is constructed, so that patches land before the
transformer is built. There is no recipe and no model config at that point.
Wrapping the loop entry is the earliest place a built recipe exists. A wrapper
composes with ``defer_host_sync``'s source rewrite of the same method.

WHAT THE NUMBER MEANS

Model FLOPs: 1 forward + 2 backward, no recompute term. The arithmetic itself is
shared with every other consumer in the tree via
``primus.tools.metrics.flops`` -- one formula per architecture, so this and the
MLflow run-tracking path cannot disagree. Wan is a port of Megatron-Bridge's
``WanModelProvider`` accounting; FLUX wires up nemo_automodel's ``flux_flops``,
which is ~2.2% low (an undercount, so it understates rather than flatters).
"""

import logging
from typing import Any, Optional

from primus.backends.automodel import options
from primus.core.patches import PatchContext, register_patch

logger = logging.getLogger(__name__)

options.declare("primus_perf", "emit_model_tflops")

_PERF_LINE_PREFIX = "[PERF]"
_INSTALLED_FLAG = "_primus_perf_tflops_installed"
TFLOPS_CONVENTION_TAG = "tflops_convention"
TFLOPS_CONVENTION_MODEL = "model_flops"


def _flux_tflops_per_sample(recipe: Any, config: Any) -> Optional[float]:
    """Per-sample model TFLOP for FLUX, from the resolved latent and text geometry."""
    from primus.tools.metrics.flops import FluxGeometry, flux_tflops_per_sample

    try:
        geometry = FluxGeometry.from_diffusers(config)
        # The FLUX synthetic loader declares no module-level defaults -- they
        # live in flux_synth_pre_trainer.yaml, which every FLUX EXP extends.
        # These mirror that file (a 1024px sample) so a recipe that somehow
        # resolves without them still reports a number rather than nothing.
        latent_h = int(recipe.cfg.get("data.dataloader.latent_h", 128))
        latent_w = int(recipe.cfg.get("data.dataloader.latent_w", 128))
        text_tokens = int(recipe.cfg.get("data.dataloader.text_seq_len", 512))
    except Exception as exc:
        logger.warning("[PrimusPerf] could not resolve FLUX FLOPs geometry: %s", exc)
        return None

    # latent_h/latent_w are res/8 (the VAE latent), not the token grid: the model
    # packs 2x2, so 128 here is a 64x64 grid and 4096 image tokens.
    image_tokens = geometry.image_tokens_per_sample(latent_h, latent_w)
    return flux_tflops_per_sample(geometry, image_tokens=image_tokens, text_tokens=text_tokens)


def _wan_tflops_per_sample(recipe: Any, config: Any) -> Optional[float]:
    """Per-sample model TFLOP for Wan, from the resolved latent and text geometry."""
    from primus.tools.metrics.flops import WanGeometry, wan_tflops_per_sample

    try:
        # Imported here rather than at module scope: the dataloader module pulls
        # in torch, and this module is imported by the patch registry.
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
    except Exception as exc:
        logger.warning("[PrimusPerf] could not resolve Wan FLOPs geometry: %s", exc)
        return None

    query_tokens = geometry.query_tokens_per_sample(latent_t, latent_h, latent_w)
    # One sequence per sample: this dataloader does not pack several clips into
    # one, so the sum of squares is just query_tokens**2. A packing dataloader
    # would have to call wan_flops directly with a true sum of squares.
    return wan_tflops_per_sample(geometry, query_tokens=query_tokens, context_tokens=text_seq_len)


def model_tflops_per_sample(recipe: Any) -> Optional[float]:
    """TFLOP executed per sample, as model FLOPs, or None when unknown.

    None is a deliberate outcome, not a failure: an architecture whose per-sample
    count we cannot compute reports no TFLOP/s rather than a wrong one.
    """
    try:
        config = recipe.model.config
    except Exception as exc:
        logger.debug("[PrimusPerf] no model config to count FLOPs from: %s", exc)
        return None

    cls_name = type(config).__name__ if config is not None else ""
    architecture = str(getattr(config, "_class_name", "") or cls_name)

    if "Flux" in architecture:
        return _flux_tflops_per_sample(recipe, config)
    if "Wan" in architecture:
        return _wan_tflops_per_sample(recipe, config)

    logger.debug("[PrimusPerf] no FLOPs formula for %s; TFLOP/s will be absent", architecture or "?")
    return None


def emit(recipe: Any) -> Optional[float]:
    """Log the ``[PERF]`` line for ``recipe``. Returns the value, or None."""
    tflops = model_tflops_per_sample(recipe)
    if tflops is None:
        return None
    logger.info(
        "%s model_tflops_per_sample=%.2f %s=%s",
        _PERF_LINE_PREFIX,
        tflops,
        TFLOPS_CONVENTION_TAG,
        TFLOPS_CONVENTION_MODEL,
    )
    return tflops


def install() -> bool:
    """Emit the ``[PERF]`` line once, on entry to the diffusion train loop.

    The recipe is not in the patch context, and the model config only exists
    once the recipe has been built, so this wraps the train loop and takes
    ``self`` -- the same hook ``mlflow_patches`` uses, for the same reason.

    Idempotent: a second call with the wrapper already in place is a no-op, so
    two jobs in one process do not nest wrappers.
    """
    from nemo_automodel.recipes.diffusion.train import TrainDiffusionRecipe

    if getattr(TrainDiffusionRecipe, _INSTALLED_FLAG, False):
        return True

    original = TrainDiffusionRecipe.run_train_validation_loop

    def patched_loop(self: Any) -> Any:
        try:
            emit(self)
        except Exception as exc:
            # A measurement line does not get to end a training run.
            logger.warning("[PrimusPerf] could not emit the [PERF] line: %s", exc)
        return original(self)

    TrainDiffusionRecipe.run_train_validation_loop = patched_loop
    setattr(TrainDiffusionRecipe, _INSTALLED_FLAG, True)
    return True


def _enabled(ctx: PatchContext) -> bool:
    return options.flag("primus_perf.emit_model_tflops", True)


@register_patch(
    "automodel.perf.model_tflops",
    backend="automodel",
    phase="before_train",
    description="Log per-sample model TFLOP on a [PERF] line (primus_perf.emit_model_tflops)",
    condition=_enabled,
    # Late: the wrapper only needs to be outside the train loop, and running
    # after the model-shaping patches means the config it reads is the final one.
    priority=95,
)
def apply(ctx: PatchContext) -> None:
    install()
