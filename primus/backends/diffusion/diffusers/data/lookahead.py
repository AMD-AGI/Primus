###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_data.device_lookahead`` (default false): keep the next batch one step ahead on the device.

Without it the engine copies a batch to the device at the start of ``forward_backward_batch``, after the optimizer step of
the step before. With ``zero1_flat`` and ``all_gather_backend: rccl_sdma`` the optimizer step has queued its all-gathers on
the copy engine by then, the batch's host-to-device copies run on the same engine in the order they were issued, and the
forward cannot start before they have run. With the key on, the loop asks the data stream (``_Stream.stage_next``) to take
the batch of the **next** step and copy it to the device on the current stream after the last backward of this step and
before its optimizer step, so in host order the copies sit in front of the optimizer's gathers; the next step's forward
takes the staged device batch. Only the first micro-batch of the next step is staged: the later ones are copied at their
own forward, as without the key, after the first micro-batch has run (the optimizer step's gathers overlap that one).

What does not change: the values (the copy keeps the dtype, the engine casts at use as before), the order of the batches,
the data position (a staged batch counts when ``next()`` returns it, so a checkpoint, a resume and a rollback see the
positions of the key-off run), the end of the data (held and raised by the ``next()`` that would have met it).

Not combinable: ``prefetch_to_device`` (two device paths for one batch: its prefetch thread already copies the batch and
then waits on the host for the copy engine, behind the same gathers), a source that builds its batches on the device
(``synthetic_latents`` with ``device_resident: true``, the ``online`` source on a GPU), and a source that is not a
``BatchSource`` stream (``synthetic_latents`` without ``device_resident``, ``preference_pairs``). The check runs at setup
(:func:`validate_options`) and once the source is built (:func:`check_source`).
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.data import (  # noqa: F401  (declares the key)
    config as _config,
)
from primus.backends.diffusion.diffusers.data.source import lookahead_refusal

_LOG = logging.getLogger(__name__)

KEY = "primus_diffusion_data.device_lookahead"
PREFETCH_KEY = "primus_diffusion_data.prefetch_to_device"


def enabled() -> bool:
    """The key (default false); raises on a value that is neither true nor false."""
    return options.flag(KEY, False)


def validate_options(data_section: Mapping[str, Any]) -> None:
    """Setup-time check of what the options alone decide (before the model and the data are built)."""
    if not enabled():
        return
    if options.flag(PREFETCH_KEY, False):
        raise ValueError(
            f"{KEY}: true cannot be combined with {PREFETCH_KEY}: true: both put the batch on the device ahead of its "
            "step (two device paths). prefetch_to_device copies in the prefetch thread, which then waits on the host for "
            "the copy engine, behind the same all-gathers; turn one of the two off"
        )
    if data_section.get("source") == "synthetic_latents":
        from primus.backends.diffusion.diffusers.data.synthetic import SyntheticConfig

        if SyntheticConfig.from_options().device_resident:
            raise ValueError(
                f"{KEY}: true has nothing to do with data.source: synthetic_latents and "
                f"primus_diffusion_data.synthetic.device_resident: true: the batch already lives on the GPU; turn the key off"
            )
        raise ValueError(
            f"{KEY}: true needs a source that reads its batches on the host and streams them (latents, flux_precomputed); "
            "data.source: synthetic_latents does not stage batches (use synthetic.device_resident: true for a "
            "device-resident batch and leave the key off)"
        )


def warn_prefetch_only() -> bool:
    """Warn once, at setup, when ``prefetch_to_device`` is on, the key is off and the optimizer step queues
    copy-engine work (``zero1_flat`` with ``all_gather_backend: rccl_sdma``): the prefetch thread's copies still
    wait behind the gathers there, and ``device_lookahead`` moves them. Returns whether it warned."""
    if enabled() or not options.flag(PREFETCH_KEY, False):
        return False
    from primus.backends.diffusion.diffusers.distributed import ddp, sdma_all_gather

    if ddp.sharding_from_options() != "zero1_flat":
        return False
    if sdma_all_gather.all_gather_backend_from_options() != "rccl_sdma":
        return False
    _LOG.warning(
        "prefetch_to_device does not move the batch copies ahead of the copy-engine all-gathers (%s: zero1_flat with "
        "%s: rccl_sdma); use device_lookahead",
        ddp.KEY,
        sdma_all_gather.BACKEND_KEY,
    )
    return True


def check_source(source: Any) -> None:
    """Check of the built data source: a ``BatchSource`` that still has host batches to copy."""
    if not enabled():
        return
    why = lookahead_refusal(source)
    if why:
        raise ValueError(f"{KEY}: true cannot be used with this data source: {why}")
