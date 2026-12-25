###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the resilience features (section ``primus_diffusion_resilience``).

Imported unconditionally by the trainer so the keys are declared before ``options.validate()``.
Every feature is off by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_resilience"

options.declare(
    SECTION,
    "async_checkpoint",  # stage the checkpoint to CPU and write it in the background
    "hang_timeout_s",  # abort when no step finishes within this many seconds (0 = off)
    "heartbeat_interval_s",  # period of the per-rank heartbeat file
    "heartbeat_dir",  # default: <output_dir>/heartbeat
    "collective_timeout_s",  # process-group collective timeout (unset: the torch default)
    "straggler_interval",  # all-gather the step time every N steps and report the slowest rank (0 = off)
    "spike_factor",  # a loss above factor x running median is a spike (0 = off: a NaN loss is left to the
    # engine's non-finite-gradient skip)
    "spike_action",  # "skip" | "rollback"
    "spike_window",  # losses in the running median
    "spike_min_steps",  # no spike decisions before this many losses are seen
    "max_rollbacks",  # consecutive rollbacks before the run is stopped
    "max_consecutive_skips",  # consecutive skipped spikes before the run is stopped (0 = no cap)
    "keep_last_n",  # keep the newest N complete checkpoints, delete older ones (0 = keep all)
    "keep_every_n_steps",  # with keep_last_n: also keep every checkpoint whose step is a multiple of this (0 = off)
)


_NON_NEGATIVE = (
    "hang_timeout_s",
    "straggler_interval",
    "spike_min_steps",
    "max_rollbacks",
    "max_consecutive_skips",
)


@dataclass(frozen=True)
class ResilienceConfig:
    async_checkpoint: bool = False
    hang_timeout_s: float = 0.0
    heartbeat_interval_s: float = 10.0
    heartbeat_dir: Optional[str] = None
    straggler_interval: int = 0
    spike_factor: float = 0.0
    spike_action: str = "skip"
    spike_window: int = 50
    spike_min_steps: int = 10
    max_rollbacks: int = 3
    max_consecutive_skips: int = 20
    keep_last_n: int = 0
    keep_every_n_steps: int = 0

    @classmethod
    def from_options(cls) -> "ResilienceConfig":
        p = SECTION + "."
        cfg = cls(
            async_checkpoint=options.flag(p + "async_checkpoint", False),
            hang_timeout_s=float(options.number(p + "hang_timeout_s", 0.0) or 0.0),
            heartbeat_interval_s=float(options.number(p + "heartbeat_interval_s", 10.0)),
            heartbeat_dir=options.get(p + "heartbeat_dir"),
            straggler_interval=int(options.integer(p + "straggler_interval", 0) or 0),
            spike_factor=float(options.number(p + "spike_factor", 0.0) or 0.0),
            spike_action=options.string(p + "spike_action", "skip"),
            spike_window=int(options.integer(p + "spike_window", 50)),
            spike_min_steps=int(options.integer(p + "spike_min_steps", 10)),  # 0 means no warm-up
            max_rollbacks=int(options.integer(p + "max_rollbacks", 3)),
            max_consecutive_skips=int(options.integer(p + "max_consecutive_skips", 20)),
            keep_last_n=int(options.integer(p + "keep_last_n", 0) or 0),
            keep_every_n_steps=int(options.integer(p + "keep_every_n_steps", 0) or 0),
        )
        if cfg.keep_last_n < 0 or cfg.keep_every_n_steps < 0:
            raise ValueError(f"{p}keep_last_n and {p}keep_every_n_steps must be >= 0")
        if cfg.keep_every_n_steps and not cfg.keep_last_n:
            raise ValueError(
                f"{p}keep_every_n_steps needs {p}keep_last_n >= 1 (0 keeps every checkpoint anyway)"
            )
        for key in _NON_NEGATIVE:  # a negative value would be read as "off" or as zero: refuse it
            if getattr(cfg, key) < 0:
                raise ValueError(f"{p}{key} must be >= 0, got {getattr(cfg, key)}")
        if cfg.heartbeat_interval_s <= 0:
            raise ValueError(f"{p}heartbeat_interval_s must be > 0, got {cfg.heartbeat_interval_s}")
        if cfg.spike_window < 1:
            raise ValueError(f"{p}spike_window must be >= 1, got {cfg.spike_window}")
        if cfg.spike_factor and cfg.spike_window < cfg.spike_min_steps:
            raise ValueError(
                f"{p}spike_window {cfg.spike_window} is below {p}spike_min_steps {cfg.spike_min_steps}: the window "
                "never holds enough losses for a median, so only a non-finite loss would be caught. Raise "
                f"{p}spike_window or lower {p}spike_min_steps"
            )
        if cfg.spike_action not in ("skip", "rollback"):
            raise ValueError(f"{p}spike_action must be 'skip' or 'rollback', got {cfg.spike_action!r}")
        if cfg.spike_factor and cfg.spike_factor <= 1.0:
            raise ValueError(f"{p}spike_factor must be > 1 (or 0 to disable), got {cfg.spike_factor}")
        return cfg


def collective_timeout() -> Optional[timedelta]:
    """The process-group timeout from the options, or None for the torch default."""
    seconds = options.number(SECTION + ".collective_timeout_s", None)
    return timedelta(seconds=seconds) if seconds else None
