###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Build the diffusion model under the same seed on every rank.

WHY:
  For a model initialized from random weights, AutoModel's diffusion recipe
  seeds every rank with ``seed + rank`` before it builds the transformer, and
  every rank builds the full model. FSDP2's ``fully_shard`` then keeps each
  rank's own slice of its own copy; nothing broadcasts. Training starts from a
  patchwork of differently seeded tensors whose pieces depend on the world
  size: the same config and seed give different initial weights on 4 and on 8
  GPUs, or on one node and on four, so runs at different world sizes (a scaling
  check, context parallelism against none) cannot be compared step by step.

WHAT (NO AutoModel fork):
  Wraps the recipe's ``build_diffusion_pipeline`` so the build runs with the
  CPU generator and the current device's generator seeded with the config's
  seed alone. Every rank builds identical weights and keeps its slice of the
  same tensor. Both generators are restored afterwards, so what the recipe
  draws after the build (timesteps, noise, its context-parallel re-seed) comes
  from the same per-rank streams as before; the CPU stream is no longer
  advanced by the initialization, which nothing relies on.
"""
from __future__ import annotations

import contextlib
import functools
import logging

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusRankIndependentInit]"
_PATCHED_ATTR = "_primus_rank_independent_init"


@contextlib.contextmanager
def seeded(seed: int):
    """Run the body with the CPU and current-device generators at ``seed``, then restore them."""
    import torch

    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        yield


def install(seed: int) -> bool:
    """Wrap the recipe's pipeline build. Idempotent; False if the hook is gone."""
    try:
        import nemo_automodel.recipes.diffusion.train as recipe
    except ImportError as exc:
        logger.warning("%s could not import the diffusion recipe (%s); not installed.", _LOG_PREFIX, exc)
        return False

    original = getattr(recipe, "build_diffusion_pipeline", None)
    if original is None:
        logger.warning(
            "%s the diffusion recipe has no build_diffusion_pipeline; the AutoModel layout "
            "changed, so the initial weights may depend on the world size again.",
            _LOG_PREFIX,
        )
        return False
    if getattr(original, _PATCHED_ATTR, False):
        return True

    @functools.wraps(original)
    def build_diffusion_pipeline(*args, **kwargs):
        with seeded(seed):
            return original(*args, **kwargs)

    setattr(build_diffusion_pipeline, _PATCHED_ATTR, True)
    recipe.build_diffusion_pipeline = build_diffusion_pipeline
    logger.info("%s the model is built under seed %d on every rank.", _LOG_PREFIX, seed)
    return True
