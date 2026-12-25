###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Options of the metrics features (section ``primus_diffusion_metrics``), declared at import."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_metrics"

options.declare(
    SECTION,
    "throughput",  # report samples/s, TFLOPs/GPU and MFU per step (default on)
    "peak_tflops",  # override the device peak table (TFLOPs per GPU)
    "peak_dtype",  # row of the peak table: bf16 | fp8 | fp4 (default: from primus_diffusion_precision.linear)
    "mlflow",  # log to MLflow (rank 0; needs the mlflow package)
    "mlflow_experiment",
    "mlflow_run_name",
    "mlflow_tracking_uri",
    "mlflow_log_interval",  # log metrics every N steps (default 1)
    "log_interval",  # sync-free loop: pack and read the step metrics every N steps (default 1), one collective per window
    "memory",  # report the peak allocated / reserved GPU memory (max over ranks) at log steps (default off)
    "memory_interval",  # memory metrics every N steps (default 1)
    "attention_calls",  # report the per-step Turbo usp / fallback attention call counts (min / max over ranks) (default off)
    "tp_replica_check_steps",  # TP runs: steps (1-based list, e.g. [1, 100, 200]) at which to compare the TP-replicated parameters across the TP peers; off when unset
    "profile",  # torch.profiler window: {start_step, num_steps, ranks, warmup_steps}; off when unset
)

_PROFILE_KEYS = ("start_step", "num_steps", "ranks", "warmup_steps")


@dataclass(frozen=True)
class ProfileConfig:
    """A profiler window over training steps ``start_step .. start_step + num_steps - 1`` (1-based, as logged)."""

    start_step: int
    num_steps: int = 5
    ranks: Tuple[int, ...] = (0,)
    warmup_steps: int = 0  #: profiler warm-up steps before the window (not in the trace)

    def __post_init__(self) -> None:
        key = f"{SECTION}.profile"
        if self.start_step < 1:
            raise ValueError(
                f"{key}.start_step must be >= 1 (steps count from 1 as in the log), got {self.start_step}"
            )
        if self.num_steps < 1:
            raise ValueError(f"{key}.num_steps must be >= 1, got {self.num_steps}")
        if not self.ranks or any(r < 0 for r in self.ranks) or len(set(self.ranks)) != len(self.ranks):
            raise ValueError(
                f"{key}.ranks must be a non-empty list of distinct ranks >= 0, got {list(self.ranks)}"
            )

        if self.warmup_steps < 0 or self.warmup_steps > self.start_step - 1:
            raise ValueError(
                f"{key}.warmup_steps must be 0..start_step-1 ({self.start_step - 1}): the warm-up steps come "
                f"before the window, got {self.warmup_steps}"
            )

    @property
    def first_step(self) -> int:
        """The step the profiler starts at: the warm-up steps precede the window."""
        return self.start_step - self.warmup_steps

    @property
    def end_step(self) -> int:
        return self.start_step + self.num_steps - 1

    @classmethod
    def from_options(cls) -> Optional["ProfileConfig"]:
        raw = options.get(SECTION + ".profile")
        if raw is None:
            return None
        key = f"{SECTION}.profile"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{key} must be a mapping with {', '.join(_PROFILE_KEYS)}, got {raw!r}")
        unknown = sorted(set(raw) - set(_PROFILE_KEYS))
        if unknown:
            raise ValueError(f"unknown {key} option(s): {', '.join(unknown)}; known: {list(_PROFILE_KEYS)}")
        if raw.get("start_step") is None:
            raise ValueError(f"{key}.start_step is required")

        def whole(name: str, value: Any) -> int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key}.{name} must be an integer, got {value!r}")
            return value

        ranks = raw.get("ranks", [0])
        if isinstance(ranks, int) and not isinstance(ranks, bool):
            ranks = [ranks]
        if not isinstance(ranks, (list, tuple)):
            raise ValueError(f"{key}.ranks must be a list of integers, got {ranks!r}")
        return cls(
            start_step=whole("start_step", raw["start_step"]),
            num_steps=whole("num_steps", raw.get("num_steps", 5)),
            ranks=tuple(whole("ranks", r) for r in ranks),
            warmup_steps=whole("warmup_steps", raw.get("warmup_steps", 0)),
        )


def tp_replica_check_steps() -> Tuple[int, ...]:
    """``primus_diffusion_metrics.tp_replica_check_steps``: a step number or a list of them (1-based, as logged), or
    ``()`` when unset. Raises on anything else (a malformed value must not silently turn the check off)."""
    key = f"{SECTION}.tp_replica_check_steps"
    raw = options.get(key)
    if raw is None:
        return ()
    items = [raw] if isinstance(raw, int) and not isinstance(raw, bool) else raw
    if not isinstance(items, (list, tuple)) or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in items
    ):
        raise ValueError(f"{key} must be a step number or a list of step numbers >= 1, got {raw!r}")
    return tuple(sorted(set(items)))
