###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``run_summary.json``: one machine-readable record of a finished run, written by rank 0 at train end under
``training.output_dir`` (atomically; a run without ``output_dir`` or one that aborts writes none). Written whenever the
metrics callbacks run and ``output_dir`` is set; the content is host-side bookkeeping (no extra collective: the peak
memory comes from the memory metric's train-end reduce when ``primus_diffusion_metrics.memory`` is on).

Schema (``schema_version`` 1)::

    schema_version, git {sha, dirty[, git_unavailable_reason]}, config_hash (sha256 of the resolved settings: the
    training/data/optimizer/... sections, the model entry and every loaded primus_diffusion_* section),
    config_hash_no_paths (the same without training.output_dir, equal across repeats of one variant), world_size, dp_size, start_step,
    steps_completed, grad_accum, final_save, samples_per_step (global), tokens_per_sample (image/latent tokens only,
    null if unknown), tokens_per_sample_inferred (true when taken from the latent shape, not the model hook),
    image_tokens_per_sample, text_tokens_per_sample (null if unknown), tokens_per_sample_with_text,
    first_step_begin_wall_s / last_step_end_wall_s (time.time(), rank 0),
    tokens_per_step, flops_per_sample (null without the model hook; the figure behind ``tflops_per_gpu``, so a
    preference (DPO) batch counts the pair factor of ``ThroughputCallback``), peak_memory (null unless memory is on:
    mem_peak_{allocated,reserved}_final_gb, max over ranks, whole run incl. saves),
    sync_census (null unless ``primus_diffusion_perf.sync_census`` is on: schema, mode, world, rank0 {violations, allowed,
    steady_state_skip2, steady_state_skip2_excl_tags}, files [sync_census_rank<r>.json]),
    noise_ahead (null unless the objective runs with ``primus_diffusion_flux.noise_ahead``: its early_drawn / early_taken /
    early_dropped counters, rank 0; early_taken = early_drawn - 1 and early_dropped = 0 when the key took effect),
    options (the loaded primus_diffusion_* sections: the policy fields that exist), run_config, perf_policy (the
    resolved perf-policy record: policy, effective value / source / note of every knob, pinned items; null when no
    policy was resolved, e.g. engine API runs),
    steps [{step, loss, grad_norm, lr, step_time_ms, step_period_ms, data_wait_ms, tokens_per_s}],
    step_time_ms {median, mean, count} (the first step, which carries warm-up, excluded when more than one step ran).

``step_time_ms`` is from device events (``metrics/timing.py``); ``step_period_ms`` is the contiguous begin-to-begin
period (sums to wall time; the host work between steps is inside it). A non-finite loss is written as NaN (Python's json).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import statistics
import subprocess
from typing import Any, Callable, Dict, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.metrics.memory import MemoryCallback
from primus.backends.diffusion.diffusers.metrics.throughput import ThroughputCallback
from primus.backends.diffusion.diffusers.metrics.timing import StepTimingCallback
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

SCHEMA_VERSION = 1
FILE_NAME = "run_summary.json"


def git_state(cwd: Optional[str] = None) -> Dict[str, Any]:
    """``{"sha", "dirty"}`` of the checkout this code runs from. When git is unavailable (no git binary, or e.g. a
    container whose worktree ``.git`` points to an unmounted path) the values are None and ``git_unavailable_reason``
    says why."""
    cwd = cwd or os.path.dirname(os.path.abspath(__file__))
    reasons = []

    def run(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
            )
            return out.stdout.strip()
        except subprocess.CalledProcessError as exc:  # provenance is best effort
            msg = (exc.stderr or "").strip().splitlines()
            reasons.append(f"git {args[0]} rc={exc.returncode}: {msg[0] if msg else 'no output'}")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"git {args[0]}: {type(exc).__name__}: {exc}")
        return None

    sha = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    state: Dict[str, Any] = {"sha": sha, "dirty": None if status is None else bool(status)}
    if sha is None or status is None:
        state["git_unavailable_reason"] = "; ".join(reasons) or "unknown"
    return state


#: per-run paths: never part of ``config_hash_no_paths``, so repeats of one variant hash equal
_PATH_KEYS = {"training": ("output_dir",)}


def _drop_paths(run_config: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(run_config)
    for section, keys in _PATH_KEYS.items():
        if isinstance(out.get(section), dict):
            out[section] = {k: v for k, v in out[section].items() if k not in keys}
    return out


def config_hash(config: Any) -> str:
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _world() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return 1


class RunSummaryCallback(BaseStepCallback):
    def __init__(
        self,
        timing: StepTimingCallback,
        memory: Optional[MemoryCallback] = None,
        rank: Callable[[], int] = _rank,
        world: Callable[[], int] = _world,
        git: Callable[[], Dict[str, Any]] = git_state,
        log: Optional[Callable[[str], None]] = None,
        throughput: Optional[ThroughputCallback] = None,
    ):
        self.timing, self.memory = timing, memory
        self.throughput = throughput or ThroughputCallback()  #: the per-sample FLOPs are counted there, once
        self._rank, self._world, self._git, self._log = rank, world, git, log
        self._rows: Dict[int, Dict[str, Any]] = {}
        self._start_step = 0
        self.path: Optional[str] = None  #: where the summary was written (rank 0)

    def on_train_begin(self, trainer: Any) -> None:
        self._rows, self._start_step, self.path = {}, int(getattr(trainer, "step", 0)), None
        out = getattr(trainer, "output_dir", None)
        if out and self._rank() == 0:
            # a summary left by an earlier process of this directory would tell the restart wrapper that this run has
            # finished (``--target-step``) if it is killed after its last checkpoint and before it writes its own
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(out, FILE_NAME))

    def on_step_end(self, trainer: Any, step: int, metrics) -> None:
        if getattr(trainer, "lagged", None) is None:
            self._record(step, metrics)

    def on_metrics(self, trainer: Any, step: int, metrics) -> None:
        self._record(step, metrics)  # sync-free loop: the numbers arrive here, a step late

    def _record(self, step: int, metrics) -> None:
        self._rows[step] = {
            k: metrics.get(k) for k in ("loss", "grad_norm", "lr") if k in metrics
        }  # host floats already (the loop read them)

    def _flops_per_sample(self, trainer: Any) -> Optional[float]:
        """The figure behind the logged ``tflops_per_gpu`` (the DPO pair factor included)."""
        value = self.throughput.flops_per_sample(trainer)
        return None if value is None else float(value)

    def _sync_census(self, trainer: Any) -> Optional[Dict[str, Any]]:
        """Rank 0's census numbers and the per-rank record files (``null`` without ``sync_census``). The per-rank files
        are written by every rank at the train end; this block is built before them, from rank 0's live census.
        """
        census = getattr(trainer, "census", None)
        if census is None:
            return None
        from primus.backends.diffusion.diffusers.sync_free import census as census_mod

        rec = census.to_dict(rank=self._rank(), world=self._world())
        return {
            "schema": rec["schema"],
            "mode": rec["mode"],
            "world": rec["world"],
            "rank0": {
                k: rec[k]
                for k in ("violations", "allowed", "steady_state_skip2", "steady_state_skip2_excl_tags")
            },
            "files": [census_mod.FILE_PATTERN.format(rank=r) for r in range(rec["world"])],
        }

    @staticmethod
    def _noise_ahead(trainer: Any) -> Optional[Dict[str, Any]]:
        """The objective's early-draw counters (``noise_ahead_record``), ``None`` when it keeps none (key off, another objective)."""
        record = getattr(getattr(trainer, "objective", None), "noise_ahead_record", None)
        rec = record() if callable(record) else None
        return rec if isinstance(rec, dict) else None

    def build(self, trainer: Any) -> Dict[str, Any]:
        run_config = dict(getattr(trainer, "run_config", {}) or {})
        loaded = options.loaded_sections()
        steps = []
        for step in sorted(self._rows):
            rec = self.timing.records.get(step, {})
            steps.append(
                {
                    "step": step,
                    **self._rows[step],
                    "step_time_ms": rec.get("step_time_ms"),
                    "step_period_ms": self.timing.periods.get(step),
                    "data_wait_ms": rec.get("data_wait_ms"),
                    "tokens_per_s": rec.get("tokens_per_s"),
                }
            )
        times = [s["step_time_ms"] for s in steps if s["step_time_ms"] is not None]
        used = times[1:] if len(times) > 1 else times
        tps, samples = self.timing.tokens_per_sample_value, self.timing.samples_per_step
        dp = None
        try:
            dp = int(trainer.engine.get_data_parallel_size())
        except Exception:  # noqa: BLE001 - the data-parallel size is optional in the summary
            logging.getLogger(__name__).debug("data-parallel size not available", exc_info=True)
        return {
            "schema_version": SCHEMA_VERSION,
            "git": self._git(),
            "config_hash": config_hash({"run_config": run_config, "options": loaded}),
            "config_hash_no_paths": config_hash({"run_config": _drop_paths(run_config), "options": loaded}),
            "world_size": self._world(),
            "dp_size": dp,
            "start_step": self._start_step,
            "steps_completed": int(getattr(trainer, "step", 0)),
            "grad_accum": int(getattr(trainer, "grad_accum", 1)),
            "final_save": bool(getattr(trainer, "final_save", True)),
            "samples_per_step": samples,
            "tokens_per_sample": tps,
            "tokens_per_sample_inferred": self.timing.tokens_inferred,
            "image_tokens_per_sample": tps,
            "text_tokens_per_sample": self.timing.text_tokens_per_sample_value,
            "tokens_per_sample_with_text": (
                tps + self.timing.text_tokens_per_sample_value
                if tps is not None and self.timing.text_tokens_per_sample_value is not None
                else None
            ),
            "first_step_begin_wall_s": self.timing.first_step_begin_wall_s,
            "last_step_end_wall_s": self.timing.last_step_end_wall_s,
            "tokens_per_step": tps * samples if tps and samples else None,
            "flops_per_sample": self._flops_per_sample(trainer),
            "peak_memory": getattr(self.memory, "final", None),
            "options": loaded,
            "run_config": run_config,
            "perf_policy": getattr(getattr(trainer, "engine", None), "perf_record", None),
            "sync_census": self._sync_census(trainer),
            "noise_ahead": self._noise_ahead(trainer),
            "steps": steps,
            "step_time_ms": {
                "median": statistics.median(used) if used else None,
                "mean": statistics.fmean(used) if used else None,
                "count": len(used),
            },
        }

    def on_train_end(self, trainer: Any) -> None:
        out = getattr(trainer, "output_dir", None)
        if not out or self._rank() != 0:
            return
        path = os.path.join(out, FILE_NAME)
        os.makedirs(out, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.build(trainer), f, indent=1, default=str)
        os.replace(tmp, path)
        self.path = path
        if self._log is not None:
            self._log(f"[summary] wrote {path}")
