###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The per-action record of a pipeline step, written by the real pipeline engine and by the slice engine in one format.

YAML (``primus_diffusion_pp``, off by default, no environment variables)::

    primus_diffusion_pp:
      record_actions: /path/actions_pp{pp_rank}_dp{dp_rank}.jsonl      # the per-action record of every step after the warm-up
      record_warmup_steps: 1                                            # steps <= this are not written (default 1)
      record_pipeline: /path/pipeline_pp{pp_rank}_dp{dp_rank}_s{step}.pt  # real pipeline only: what the rank received, per step

``{pp_rank}``, ``{dp_rank}`` and ``{cp_rank}`` in a path are the rank's pipeline stage (the virtual rank of a slice), data-parallel
index and context-parallel index (the ranks of one CP group hold different sequence shards, so with ``sp_size > 1`` the path needs
``{cp_rank}``); a path that would be shared by several ranks of the run is refused at start-up. ``record_pipeline`` has one file per step
(``{step}``, 1-based, required).

* **Per-action record** (``record_actions``, JSON lines). The first line is the header (``format``, ``version``, ``source``:
  ``engine`` for the real pipeline, ``slice`` for the slice run, the layout, ``microbatches``, ``warmup_steps``); then one line
  per step after the warm-up: ``{"step": n, "actions": [[type, stage, micro-batch, seconds], ...], "peak_allocated": bytes,
  "peak_reserved": bytes}``. ``type`` is ``F``, ``B``, ``REDUCE_GRAD`` or ``WAIT_REDUCE_GRAD`` (a slice with ``1f1b`` and FSDP2; the
  micro-batch is ``null`` for the two reductions). The seconds are the time of the stage call itself (the real engine's
  wrappers and the slice runner's timer): the pipeline's point-to-point sends and receives are outside it, and on the last stage the
  loss of the micro-batch is inside its ``F``. On a CUDA device the times are CUDA events (a reduction record is the issue cost,
  its wait is in ``WAIT_REDUCE_GRAD``); the peaks are ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved`` since the step
  began, with the counters reset at its start, and ``null`` on the CPU.
* **Pipeline recording** (``record_pipeline``, real pipeline only): for every step after the warm-up, the activations and gradients
  the rank received from other ranks and the global squared gradient norm of that step (``Recording``, one file per step). A slice
  replays them (``neighbours: {mode: replay, path: ...{step}...}``): its step ``n`` takes the recording of the real step ``n`` and clips
  with its norm, so its update equals the real stage's at every step it has a recording for (set ``record_warmup_steps: 0`` to record
  step 1 as well). The tensors are copied while the step runs, inside the timed ``F`` and ``B`` calls: ``record_actions`` and
  ``record_pipeline`` are refused together (record twice, once for the replay and once for the times).

The wrappers touch nothing when the keys are unset: no stage method is replaced.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_pp"
KEYS = ("record_actions", "record_warmup_steps", "record_pipeline")
FORMAT = "pipeline-action-record"
VERSION = 1

Action = Tuple[str, int, Optional[int]]


@dataclass(frozen=True)
class RecordConfig:
    actions: Optional[str] = None  #: path template of the per-action record (``None``: off)
    warmup_steps: int = 1  #: steps <= this are not written
    pipeline: Optional[str] = None  #: path template of the replay recording, with ``{step}`` (``None``: off)

    @classmethod
    def from_options(cls) -> "RecordConfig":
        def path(key: str) -> Optional[str]:
            value = options.get(f"{SECTION}.{key}")
            if value is None or (isinstance(value, str) and not value.strip()):
                return None
            if not isinstance(value, str):
                raise ValueError(f"{SECTION}.{key} must be a path, got {value!r}")
            return value

        warm = options.integer(f"{SECTION}.record_warmup_steps", 1)
        if warm is None or warm < 0:
            raise ValueError(f"{SECTION}.record_warmup_steps must be an integer >= 0, got {warm!r}")
        cfg = cls(path("record_actions"), warm, path("record_pipeline"))
        if cfg.pipeline is not None and "{step}" not in cfg.pipeline:
            raise ValueError(
                f"{SECTION}.record_pipeline {cfg.pipeline!r} needs {{step}}: the real run writes one recording per step and a slice "
                "replays the recording of its own step"
            )
        return cfg

    @property
    def enabled(self) -> bool:
        return self.actions is not None or self.pipeline is not None


def resolve_path(
    template: str,
    key: str,
    pp_rank: int,
    dp_rank: int,
    pp_ranks: int,
    dp_size: int,
    keep: Sequence[str] = (),
    cp_rank: int = 0,
    cp_size: int = 1,
) -> str:
    """``template`` with ``{pp_rank}``, ``{dp_rank}`` and ``{cp_rank}`` filled in (the placeholders in ``keep``, e.g. ``step``, stay for a
    later ``format``). A template that several ranks of the run would resolve to the same file is an error (the ranks would overwrite each
    other): ``{cp_rank}`` is needed when ``cp_size > 1``, and is optional otherwise."""
    where = f"{SECTION}.{key}"
    for field, count in (("pp_rank", pp_ranks), ("dp_rank", dp_size), ("cp_rank", cp_size)):
        if count > 1 and "{" + field + "}" not in template:
            raise ValueError(
                f"{where} {template!r} is shared by the {count} ranks it varies over: put {'{' + field + '}'} in the path"
            )
    try:
        return template.format(
            pp_rank=pp_rank, dp_rank=dp_rank, cp_rank=cp_rank, **{k: "{" + k + "}" for k in keep}
        )
    except (KeyError, IndexError, ValueError) as exc:
        allowed = ", ".join("{" + f + "}" for f in ("pp_rank", "dp_rank", "cp_rank", *keep))
        raise ValueError(f"{where} {template!r}: only {allowed} may be used in it ({exc})") from exc


def _device_type(device: Any) -> str:
    return torch.device(device).type


class ActionRecorder:
    """Writes the per-action record of one rank (:mod:`action_record` docstring). One instance per run; call :meth:`begin_step` at the
    start of every step, :meth:`set_times` with the step's ``(action, seconds)`` list and :meth:`end_step` when the step (optimizer
    included) is done. Steps ``<= warmup_steps`` are counted but not written."""

    def __init__(self, path: str, header: Dict[str, Any], warmup_steps: int, device: Any = "cpu"):
        self.path, self.warmup_steps = path, int(warmup_steps)
        self.device = torch.device(device)
        self.step = 0
        self._times: Optional[List[Tuple[Action, float]]] = None
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w") as f:
            f.write(
                json.dumps(
                    dict(
                        format=FORMAT,
                        version=VERSION,
                        warmup_steps=self.warmup_steps,
                        device=self.device.type,
                        **header,
                    )
                )
                + "\n"
            )

    @property
    def cuda(self) -> bool:
        return self.device.type == "cuda"

    def begin_step(self) -> None:
        self.step += 1
        self._times = None
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def set_times(self, times: Sequence[Tuple[Action, float]]) -> None:
        self._times = list(times)

    def end_step(self) -> bool:
        """Write the step if it is past the warm-up and has times. Returns whether a line was written."""
        if self.step <= self.warmup_steps or self._times is None:
            return False
        line = dict(
            step=self.step,
            actions=[[a[0], a[1], a[2], float(t)] for a, t in self._times],
            peak_allocated=int(torch.cuda.max_memory_allocated(self.device)) if self.cuda else None,
            peak_reserved=int(torch.cuda.max_memory_reserved(self.device)) if self.cuda else None,
        )
        with open(self.path, "a") as f:
            f.write(json.dumps(line) + "\n")
        self._times = None
        return True


def read_action_record(path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """``(header, step lines)`` of a per-action record file."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or rows[0].get("format") != FORMAT:
        raise ValueError(f"{path} is not a pipeline action record")
    return rows[0], rows[1:]


class StageActionTimer:
    """Times the calls a real ``PipelineStage`` makes for the record: ``forward_one_chunk``, ``backward_one_chunk`` and, for an FSDP2
    stage, ``start_gradient_reduction`` / ``wait_for_gradient_reduction``. Nothing else is timed (the schedule's point-to-point
    waits are outside these calls). On the last stage the forward's record ends after the loss of the micro-batch, which the schedule
    computes right after the call (``attach`` wraps the schedule's loss function). ``reset`` starts a new step.
    """

    def __init__(self, device: Any = "cpu"):
        from primus.backends.diffusion.diffusers.distributed.slice_runner import (
            ActionTimer,
        )

        self._timer_cls, self.device = ActionTimer, device
        self.timer = ActionTimer(device)
        self._deferred: Optional[Action] = None

    def reset(self) -> None:
        self.timer = self._timer_cls(self.device)
        self._deferred = None

    def seconds(self) -> List[Tuple[Action, float]]:
        self._close()
        return self.timer.seconds()

    def _close(self) -> None:
        if self._deferred is not None:
            self.timer.stop(self._deferred)
            self._deferred = None

    def attach(self, stage: Any, schedule: Any = None) -> "StageActionTimer":
        idx = stage.stage_index
        last = bool(getattr(stage, "is_last", False))
        fwd, bwd = stage.forward_one_chunk, stage.backward_one_chunk
        start = getattr(stage, "start_gradient_reduction", None)
        wait = getattr(stage, "wait_for_gradient_reduction", None)
        timer = self

        def forward_one_chunk(chunk_id, *args, **kwargs):
            action = ("F", idx, int(chunk_id))
            timer.timer.start()
            out = fwd(chunk_id, *args, **kwargs)
            if last and schedule is not None:
                timer._deferred = action  # ends after the loss
            else:
                timer.timer.stop(action)
            return out

        def backward_one_chunk(chunk_id, loss=None, full_backward=True, last_backward=False):
            timer._close()
            timer.timer.start()
            out = bwd(chunk_id, loss=loss, full_backward=full_backward, last_backward=last_backward)
            timer.timer.stop(("B" if full_backward else "I", idx, int(chunk_id)))
            return out

        stage.forward_one_chunk = forward_one_chunk
        stage.backward_one_chunk = backward_one_chunk
        if start is not None and wait is not None:

            def start_gradient_reduction():
                timer._close()
                timer.timer.start()
                out = start()
                timer.timer.stop(("REDUCE_GRAD", idx, None))
                return out

            def wait_for_gradient_reduction(grad_scale_factor):
                timer.timer.start()
                out = wait(grad_scale_factor)
                timer.timer.stop(("WAIT_REDUCE_GRAD", idx, None))
                return out

            stage.start_gradient_reduction = start_gradient_reduction
            stage.wait_for_gradient_reduction = wait_for_gradient_reduction
        if last and schedule is not None:
            loss_fn = schedule._loss_fn

            def timed_loss(output, target, *args, **kwargs):
                try:
                    return loss_fn(output, target, *args, **kwargs)
                finally:
                    timer._close()

            schedule._loss_fn = timed_loss
        return self


class EngineRecords:
    """What an engine keeps for the record keys (:class:`RecordConfig`): the per-action record, and for a real pipeline the timing
    wrappers and the recorder of the replay recording. Built only when a key is set (``None`` otherwise), so a run without them has no
    wrapper and no file. The engine calls :meth:`begin_step` first in a step, :meth:`end_schedule` after the schedule ran and
    :meth:`end_step` after the optimizer step."""

    def __init__(
        self,
        cfg: RecordConfig,
        pmesh: Any,
        pp_rank: int,
        pp: int,
        microbatches: int,
        device: Any,
        source: str,
        schedule: str = "1f1b",
        ranks_over_pp: Optional[int] = None,
    ):
        """``ranks_over_pp``: how many pipeline stages the run's ranks cover (the real pipeline's ``pp``; 1 for a slice run, whose ranks
        all play the same stage): a path without ``{pp_rank}`` is refused when it is more than 1."""
        self.cfg, self.device = cfg, device
        self.pp_rank, self.pp, self.microbatches, self.schedule = pp_rank, pp, int(microbatches), schedule
        self.step = 0
        self.actions: Optional[ActionRecorder] = None
        self.pipeline_path: Optional[str] = None
        dp_rank, dp_size = pmesh.dp_rank, pmesh.dp_size
        dims = getattr(pmesh, "dims", None)
        cp_size = int(getattr(dims, "cp", 1) or 1)
        cp_rank = pmesh.cp_rank if cp_size > 1 else 0
        pp_ranks = pp if ranks_over_pp is None else ranks_over_pp
        if cfg.actions is not None:
            header = dict(
                source=source,
                pp=pp,
                pp_rank=pp_rank,
                dp_rank=dp_rank,
                schedule=schedule,
                microbatches=int(microbatches),
            )
            if cp_size > 1:  # a run without context parallelism writes the header it always wrote
                header.update(cp=cp_size, cp_rank=cp_rank)
            path = resolve_path(
                cfg.actions,
                "record_actions",
                pp_rank,
                dp_rank,
                pp_ranks,
                dp_size,
                cp_rank=cp_rank,
                cp_size=cp_size,
            )
            self.actions = ActionRecorder(path, header, cfg.warmup_steps, device)
        self.dp_size, self.ep, self.cp = dp_size, int(getattr(dims, "ep", 1) or 1), cp_size
        if cfg.pipeline is not None:
            self.pipeline_path = resolve_path(
                cfg.pipeline,
                "record_pipeline",
                pp_rank,
                dp_rank,
                pp_ranks,
                dp_size,
                keep=("step",),
                cp_rank=cp_rank,
                cp_size=cp_size,
            )
        self.timer: Optional[StageActionTimer] = None
        self.recorder: Any = None
        self._snapshot: Any = None

    def attach(self, stage: Any, schedule: Any) -> None:
        """The real pipeline's stage and schedule object, once the schedule is built."""
        if self.actions is not None:
            self.timer = StageActionTimer(self.device).attach(stage, schedule)
        if self.pipeline_path is not None:
            from primus.backends.diffusion.diffusers.distributed.slice_runner import (
                PipelineRecorder,
            )

            self.recorder = PipelineRecorder(
                self.pp, 1, self.pp_rank, self.schedule, self.microbatches
            ).attach([stage])
        self._arm()

    @property
    def recording_step(self) -> bool:
        """Whether the replay recording takes this step (every step after the warm-up)."""
        return self.step > self.cfg.warmup_steps

    def _arm(self) -> None:
        if self.recorder is not None:
            self.recorder.trace.clear()
            self.recorder.active = self.recording_step

    def begin_step(self) -> None:
        self.step += 1
        if self.actions is not None:
            self.actions.begin_step()
        if self.timer is not None:
            self.timer.reset()
        self._arm()

    def end_schedule(self, times: Optional[Sequence[Tuple[Action, float]]] = None) -> None:
        """``times``: the slice's ``(action, seconds)`` list; ``None`` for a real pipeline (the wrappers' own)."""
        if self.actions is not None:
            self.actions.set_times(times if times is not None else self.timer.seconds())
        if self.recorder is not None and self.recording_step:
            # host copies: the recorder's device clones are dropped at once, so the stage carries no extra device memory into the next
            # step (and none into the memory record of a run that records its times)
            rec = self.recorder.recording()
            self._snapshot = rec.snapshot(cpu=True)
            self._snapshot.step, self._snapshot.dp_size, self._snapshot.ep = self.step, self.dp_size, self.ep
            self._snapshot.cp = self.cp
            rec.forward.clear()
            rec.backward.clear()

    def end_step(self, grad_norm_sq: Optional[torch.Tensor]) -> None:
        if self.actions is not None:
            self.actions.end_step()
        if self._snapshot is not None:
            snapshot, self._snapshot = self._snapshot, None
            snapshot.grad_norm_sq = None if grad_norm_sq is None else float(grad_norm_sq)
            path = self.pipeline_path.format(step=snapshot.step)
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            snapshot.save(path)


def engine_records(
    engine: Any, pmesh: Any, pp_rank: int, pp: int, microbatches: int, source: str, schedule: str = "1f1b"
):
    """:class:`EngineRecords` for the engine's record keys, or ``None`` when none is set. ``schedule`` is the one the run steps (the
    header of the per-action record names it)."""
    cfg = RecordConfig.from_options()
    if not cfg.enabled:
        return None
    return EngineRecords(cfg, pmesh, pp_rank, pp, microbatches, engine.config.device, source, schedule)
