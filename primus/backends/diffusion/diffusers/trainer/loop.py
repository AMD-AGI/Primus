###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The training loop. Framework-free (no Primus runtime), so tests and RL code can drive it.

Everything else joins through ``ExtensionPoints``: step callbacks observe, state providers add to
checkpoints (data position, RNG, anything a PR registers), model-build hooks ran at engine initialize.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

import torch

from primus.backends.diffusion.diffusers.data.source import lookahead_refusal
from primus.backends.diffusion.diffusers.engine import DiffusersEngine, objective_loss
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
from primus.backends.diffusion.diffusers.resilience.retention import (
    discard_resave,
    resave_dir,
    settle_resaves,
    swap_resave,
)


class _RngState:
    """The loop's noise generator and the process-wide generators. The latter feed what the forward pass draws (LoRA
    dropout, any module with dropout), so a resume continues that stream instead of starting it over. One rank of
    each model-parallel group and pipeline stage writes its ``providers_dp*.pt`` file and the other ranks of that
    stage load it, so after a resume every stage continues its own stream, also when stages draw different amounts.
    A checkpoint records that (``providers_per_stage``), and a stage's file missing from such a checkpoint is an error.
    A checkpoint from before, with no record and stage 0's file only, loads: a later stage reads that file, and does
    not continue its own stream bitwise. A checkpoint from before the global state was saved has only
    ``generator``; loading it leaves the global state as it is.
    """

    name = "rng"

    def __init__(self, generator: torch.Generator):
        self.generator = generator

    def state_dict(self) -> Dict[str, Any]:
        state = {"generator": self.generator.get_state(), "torch_cpu": torch.get_rng_state()}
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            state["torch_cuda"] = torch.cuda.get_rng_state()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.generator.set_state(state["generator"])
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["torch_cuda"])


class _DataState:
    name = "data"

    def __init__(self, source):
        self.source = source

    def state_dict(self):
        return self.source.state_dict()

    def load_state_dict(self, state):
        self.source.load_state_dict(state)


_LOG = logging.getLogger(__name__)
_STEP_DIR = re.compile(r"^step_(\d+)$")


def latest_checkpoint(output_dir: str) -> Optional[str]:
    """Newest ``step_N`` directory that finished writing (has the COMPLETE marker)."""
    if not os.path.isdir(output_dir):
        return None
    steps = []
    for name in os.listdir(output_dir):
        m = _STEP_DIR.match(name)
        if m and os.path.exists(os.path.join(output_dir, name, "COMPLETE")):
            steps.append((int(m.group(1)), name))
    return os.path.join(output_dir, max(steps)[1]) if steps else None


class TrainerLoop:
    def __init__(
        self,
        engine: DiffusersEngine,
        objective: Any,
        data: Any,
        *,
        steps: int,
        grad_accum: int = 1,
        save_steps: int = 0,
        output_dir: Optional[str] = None,
        seed: int = 0,
        extension_points: Optional[ExtensionPoints] = None,
        final_export: Optional[Callable[[str], Any]] = None,
        keep_last_n: int = 0,
        keep_every_n_steps: int = 0,
        final_save: bool = True,
        log: Optional[Callable[[int, Dict[str, float]], None]] = None,
        sync_free: bool = False,
        metrics_interval: int = 1,
        census: Optional[Any] = None,
        lagged_event: Optional[Callable[[], Any]] = None,
        device_lookahead: bool = False,
    ):
        self.engine = engine
        self.objective = objective
        self.data = data
        self.steps = steps
        self.grad_accum = max(1, grad_accum)
        self.save_steps = save_steps
        self.output_dir = output_dir
        self.log = log
        self.final_export = (
            final_export  #: ``fn(output_dir)`` after the final save; a collective (every rank)
        )
        self.keep_last_n = keep_last_n  #: retention (resilience.retention); 0 keeps every checkpoint
        self.keep_every_n_steps = keep_every_n_steps
        self.final_save = final_save  #: False: no end-of-run checkpoint, ``final/`` weights or export
        self.ext = extension_points if extension_points is not None else engine.extension_points
        self._seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.step = 0
        self.history: List[Dict[str, float]] = []
        self.history_steps: List[int] = (
            []
        )  #: the step of each ``history`` entry (the sync-free loop appends late)
        self.last_batch: Any = None  #: the latest micro-batch (a reference; callbacks read shapes from it)
        self.last_checkpoint: Optional[str] = None  #: path of the latest save (complete once waited for)
        self.step_batches: List[Any] = []  #: this step's micro-batches on this rank (references)
        self.last_data_wait_s = (
            0.0  #: host time this step spent blocked in the data iterator (no device sync)
        )
        self.run_config: Dict[str, Any] = (
            {}
        )  #: resolved settings, set by the trainer; hashed into run_summary.json
        self.rollbacks = 0
        #: batches the data position is ahead of "``step`` x ``grad_accum`` since the start": the windows that rollbacks
        #: dropped. A checkpoint holds the data position with the drops made before it; ``_dropped_at_checkpoint`` is this
        #: count when ``last_checkpoint`` was saved, so a rollback knows which drops came after it
        self._dropped_batches = 0
        self._dropped_at_checkpoint = 0
        # a step guard asked to stop (``check_step`` returned ``"stop"``); the run ended there
        self.stopped = False
        self.busy_depth = (
            0  #: >0 while the loop is in a long non-step operation (save, reload); watchdogs pause
        )
        self.last_progress_time = time.monotonic()
        # state providers of this loop; registered per loop instance on a private copy of names
        # sync-free mode (``primus_diffusion_perf.sync_free``): no host read of a device value between steps; the metrics
        # of step k reach the host one step later, gated on a CUDA event (``sync_free.LaggedMetrics``)
        self.sync_free = bool(sync_free)
        self.metrics_interval = max(1, int(metrics_interval))
        self.census = (
            census  #: a ``SyncCensus`` (marked once per step), set by the trainer for ``sync_census``
        )
        self._lagged_event = (
            lagged_event  #: event factory of the lagged read (tests inject a controllable one)
        )
        self.lagged: Optional[Any] = None  #: the ``LaggedMetrics`` of a sync-free run (None: the sync loop)
        self._late_stop: Optional[int] = None  #: step whose lagged loss made a guard answer "stop"
        #: the noise generator's and the data source's state at the start of the step in progress; taken at every step
        #: while any step guard is installed (one may answer "stop"), so a stop can hand the step's batches and noise
        #: back. Components install their guards when their module is imported (the loss-spike and the MLPerf stop
        #: guards do), so a run that loads them takes it at every step; it is small (generator states, a position)
        self._step_begin_state: Optional[Dict[str, Any]] = None
        self._late_rollback: Optional[int] = None  #: step whose lagged loss made a guard answer "rollback"
        self._late_skip_warned = False
        if self.sync_free:
            blockers = engine.sync_free_blockers() if hasattr(engine, "sync_free_blockers") else []
            if blockers:
                raise ValueError("sync_free: " + "; ".join(blockers))
            engine.config.sync_free = True
        # ``primus_diffusion_data.device_lookahead``: the data stream copies the next step's first micro-batch to the device
        # right before the optimizer step (``data/lookahead.py``)
        self.device_lookahead = bool(device_lookahead)
        self._lookahead_device = (
            getattr(getattr(engine, "config", None), "device", None) if self.device_lookahead else None
        )
        if self.device_lookahead and not self._lookahead_device:
            raise ValueError("device_lookahead needs the engine's device (engine.config.device)")
        self._register("rng", _RngState(self.generator))
        if hasattr(data, "state_dict") and hasattr(data, "load_state_dict"):
            self._register("data", _DataState(data))

    #: the providers a step consumes: the noise (and forward-time randomness) it draws and the batches it reads
    _STEP_PROVIDERS = ("rng", "data")

    def _snapshot_step_begin(self) -> None:
        """Remember what a step is about to consume, while any step guard is installed (one of them could stop it).
        A stop drops the step's gradients and ends the run before the update, so the final checkpoint must not count
        the batches and noise the dropped step drew: a resume from it would skip them instead of redoing the step.
        The copy is made at every step of such a run, not only of a run that is expected to stop: a guard does not
        say whether it will, and the copy is small (the generators' states and the data source's position)."""
        if not self.ext.step_guards:
            self._step_begin_state = None
            return
        self._step_begin_state = {
            name: copy.deepcopy(self.ext.state_providers[name].state_dict())
            for name in self._STEP_PROVIDERS
            if name in self.ext.state_providers
        }

    def _hand_back_stopped_step(self) -> None:
        """After a guard stopped the step: put the providers back to where the step began (see above)."""
        snapshot, self._step_begin_state = self._step_begin_state, None
        for name, state in (snapshot or {}).items():
            self.ext.state_providers[name].load_state_dict(state)

    def _register(self, name: str, provider: Any) -> None:
        """Register a loop-owned provider. A previous loop's provider is replaced; a provider registered
        by another component under the same name (the data loader) wins and the loop's is skipped."""
        existing = self.ext.state_providers.get(name)
        if existing is not None:
            if not getattr(existing, "_loop_owned", False):
                return
            self.ext.state_providers.pop(name)
        provider._loop_owned = True
        self.ext.add_state_provider(provider)

    # ------------------------------------------------------------------ progress (for watchdogs)
    def touch(self) -> None:
        """Mark progress (a micro-batch done, a long operation finished)."""
        self.last_progress_time = time.monotonic()

    @contextlib.contextmanager
    def busy(self):
        """A long operation that is not a training step (checkpoint save or wait, reload, final export): a
        stall watchdog does not trip inside it and counts its end as progress."""
        self.busy_depth += 1
        try:
            yield
        finally:
            self.busy_depth -= 1
            self.touch()

    def eval_scope(self):
        """Context manager around ONE evaluation pass (the whole validation sampling, the whole MLPerf evaluation): the step callbacks
        that keep state an evaluation must not change (``ExtensionPoints.eval_scope``) take it before the pass and restore it after.
        """
        return self.ext.eval_scope(self)

    def eval_batch_end(self) -> None:
        """After each batch of the MLPerf evaluation (``mlperf.evaluation.evaluate``): the step callbacks that advance state per
        evaluation batch (``on_eval_batch_end``, an optional member) do so. Runs inside ``eval_scope``."""
        self.ext.fire_if_present("on_eval_batch_end", self)

    def warmup_step_end(self) -> None:
        """After each training pass of the warm-up's precompile pass (``mlperf.evaluation.warmup``): the step callbacks that advance state
        per training step (``on_warmup_step_end``, an optional member) do so, as ``on_step_end`` does after an optimizer step.
        """
        self.ext.fire_if_present("on_warmup_step_end", self)

    def precompile_scope(self):
        """Context manager around one extra warm-up pass in the forward of the steps after the A6W4 -> FP8 switch
        (``ExtensionPoints.precompile_scope``): yields ``True`` when a callback put the model in it, ``False`` when there is nothing to precompile.
        """
        return self.ext.precompile_scope(self)

    # ------------------------------------------------------------------ checkpoints
    def save(self, resave: bool = False) -> Optional[str]:
        """Save ``step_N``. With an async engine this returns once the state is staged; ``on_checkpoint`` then
        fires with a path that is complete only after :meth:`wait_for_saves`.

        ``resave``: ``step_N`` exists and is complete, and stays so while the new state is written beside it, into
        ``step_N.resave`` (a name no loader, retention pass or wrapper takes for a checkpoint). The caller waits for the
        save and then calls :meth:`finish_resave`, which puts the new directory in place of the old one and then fires
        ``on_checkpoint`` (a re-save fires it once, when ``step_N`` holds the new state, not here).

        Retention keeps ``keep_last_n`` complete checkpoints. A synchronous save is complete when it returns, so the
        policy is applied right after it and the directory holds ``keep_last_n`` checkpoints. An async save is still
        being written, and the retention barrier must not meet its collectives, so the policy is applied before the
        next save starts: up to ``keep_last_n + 1`` checkpoints exist until then."""
        if not self.output_dir:
            return None
        path = os.path.join(self.output_dir, f"step_{self.step}")
        target = resave_dir(self.output_dir, self.step) if resave else path
        self._census_tag("save")
        with self.busy():
            # nothing is in flight here and the previous save is COMPLETE: the retention barrier cannot meet the
            # async writer's collectives on the checkpoint group
            self.wait_for_saves()
            self.prune_checkpoints()
            if resave:  # the write starts in an empty directory, so a left-over one cannot mix into it
                self._rank0_then_barrier(lambda: discard_resave(self.output_dir, self.step))
            self.engine.save_checkpoint(
                target,
                global_step=self.step,
                extra_state={"providers": self.ext.collect_state(), "rollbacks": self.rollbacks},
            )
            self.last_checkpoint = path
            self._dropped_at_checkpoint = self._dropped_batches
            in_flight = getattr(self.engine, "_pending_checkpoint", None) is not None
            if not in_flight:  # a synchronous save is COMPLETE already
                self.prune_checkpoints()
        if not resave:  # a re-save fires it from finish_resave, when the path holds the new state
            self.ext.fire("on_checkpoint", self, self.step, path)
        return path

    def _census_mark(self) -> None:
        if self.census is not None:
            self.census.mark_step(self.step)

    def _census_tag(self, name: str) -> None:
        if self.census is not None:
            self.census.tag(name)

    def prune_checkpoints(self) -> List[str]:
        """Apply the retention policy: rank 0 deletes, then every rank waits for it (a collective).

        Call it only with no async save in flight (the barrier uses the checkpoint group, which the background writer
        also uses). Only checkpoints at or below the current step are candidates; only COMPLETE directories are candidates, so an in-flight async save is never touched; the newest complete
        checkpoint and the rollback target (``last_checkpoint``) are always kept. A failed deletion is logged and
        does not stop the run."""
        if not self.output_dir or self.keep_last_n <= 0:
            return []
        from primus.backends.diffusion.diffusers.resilience.retention import prune

        group_fn = getattr(self.engine, "_checkpoint_group", None)
        group = group_fn() if group_fn else None
        deleted: List[str] = []
        if group is None or torch.distributed.get_rank() == 0:
            try:
                deleted = prune(
                    self.output_dir,
                    self.keep_last_n,
                    self.keep_every_n_steps,
                    protect=[self.last_checkpoint],
                    max_step=self.step,
                )
            except Exception:  # noqa: BLE001 - retention must never fail a training run
                _LOG.warning("checkpoint retention failed", exc_info=True)
            if deleted:
                _LOG.info("checkpoint retention removed %s", [os.path.basename(p) for p in deleted])
        if group is not None:
            torch.distributed.barrier(group=group)
        return deleted

    def _warn_newer_checkpoints(self) -> None:
        """Checkpoints of steps beyond the current one are another run's (or an earlier trajectory's)."""
        if not self.output_dir or not os.path.isdir(self.output_dir):
            return
        newer = sorted(
            n
            for n in os.listdir(self.output_dir)
            if (m := _STEP_DIR.match(n)) and int(m.group(1)) > self.step
        )
        if newer:
            _LOG.warning(
                "%s holds checkpoints beyond the current step %d (%s): one run per output_dir; they are not "
                "loaded and retention never deletes them, but a save at the same step overwrites it",
                self.output_dir,
                self.step,
                ", ".join(newer[:5]),
            )

    def wait_for_saves(self) -> None:
        """Block until an in-flight async save is complete (a no-op for engines without async saves)."""
        wait = getattr(self.engine, "wait_for_checkpoint", None)
        if wait is not None:
            with self.busy():
                wait()

    def _rank0_then_barrier(self, work: Callable[[], Any]) -> None:
        """Run ``work`` on rank 0 of the checkpoint group (on the only process without one), then wait for it on every
        rank (a collective)."""
        group_fn = getattr(self.engine, "_checkpoint_group", None)
        group = group_fn() if group_fn else None
        if group is None or torch.distributed.get_rank() == 0:
            work()
        if group is not None:
            torch.distributed.barrier(group=group)

    def finish_resave(self) -> None:
        """Put the complete ``step_N.resave`` (see ``save(resave=True)``, after :meth:`wait_for_saves`) in the place of
        ``step_N``: the old directory is renamed aside, the new one renamed into place, the directory flushed, the old
        one removed. A crash at any point leaves one complete checkpoint; the next start that resumes (or the restart
        wrapper) finishes the swap. Fires ``on_checkpoint`` with ``step_N`` once the new directory is in place (the hook
        :meth:`save` holds back for a re-save)."""
        if self.output_dir:
            self._rank0_then_barrier(lambda: swap_resave(self.output_dir, self.step))
            self.ext.fire(
                "on_checkpoint", self, self.step, os.path.join(self.output_dir, f"step_{self.step}")
            )

    def _agreed_latest(self) -> Optional[str]:
        """The newest complete checkpoint as rank 0 sees it, broadcast so every rank loads the same one. Rank 0 first
        finishes or discards the swap of an interrupted re-save, before anything is chosen or pruned."""
        path = None
        group_fn = getattr(self.engine, "_checkpoint_group", None)
        group = group_fn() if group_fn else None
        if self.output_dir and (group is None or torch.distributed.get_rank() == 0):
            settle_resaves(self.output_dir)
            path = latest_checkpoint(self.output_dir)
        if group is not None:
            box = [path]
            torch.distributed.broadcast_object_list(box, src=0, group=group)
            path = box[0]
        return path

    def resume(self, path: Optional[str] = None) -> bool:
        self.wait_for_saves()  # a pending save must be COMPLETE before we look for the latest checkpoint
        path = path or self._agreed_latest()
        if not path:
            return False
        with self.busy():
            meta = self.engine.load_checkpoint(path)
            self.ext.restore_state(meta["extra"].get("providers", {}))
        self.step = int(meta["global_step"])
        # the count of rollbacks the run made: a later rollback draws a new noise stream (seed + 1_000_003 * count), so a
        # resumed process continues the count instead of starting it over; a rollback's own reload must not lower it
        self.rollbacks = max(self.rollbacks, int(meta["extra"].get("rollbacks", 0)))
        if path != self.last_checkpoint:  # one this process did not save: no drop of this process is in it
            self._dropped_at_checkpoint = self._dropped_batches
        self.last_checkpoint = path
        return True

    def _rollback(self, bad_step: int):
        """Loss-spike recovery: restore model, optimizer and schedule from the last complete checkpoint, then move
        past the window that produced the spike so a replay cannot hit the same batch and noise.

        The data source is restored to the checkpoint position and advanced over the batches of steps
        ``checkpoint+1 .. bad_step`` (the window is dropped, not retrained) and over the windows that earlier rollbacks
        to this checkpoint already dropped (the checkpoint's data position does not include them, so without them a
        second rollback would retrain the batch that caused the first), and the noise generator is reseeded
        with an offset derived from the rollback count. Returns the new data iterator, or ``None`` when rollback
        is impossible: no complete checkpoint yet, or a data source that cannot be repositioned (no
        ``state_dict``/``load_state_dict``), in which case a rollback would silently restart the epoch.

        The checkpoint is ``last_checkpoint``, which every rank knows, so the choice is rank-consistent."""
        self._census_tag("rollback")
        with self.busy():
            self.wait_for_saves()
            path = self.last_checkpoint
            if path is None or not os.path.exists(os.path.join(path, "COMPLETE")):
                return None
            if "data" not in self.ext.state_providers:
                _LOG.warning(
                    "rollback needs a data source with state_dict/load_state_dict to reposition it: skipping instead"
                )
                return None
            self.resume(path)
            ckpt_step = self.step
            while (
                self.history_steps and self.history_steps[-1] > ckpt_step
            ):  # the metrics of the rolled-back steps
                self.history_steps.pop()
                self.history.pop()
            self.rollbacks += 1
            self.generator.manual_seed(self._seed + 1_000_003 * self.rollbacks)
            # the restored checkpoint also restored the process-wide generators: a replay would draw the dropout masks
            # of the window it replaces, so they get a new stream per rollback as well
            torch.manual_seed(self._seed + 1_000_003 * (self.rollbacks + 1))
            window = (bad_step - ckpt_step) * self.grad_accum
            n_skip = window + (self._dropped_batches - self._dropped_at_checkpoint)
            self._dropped_batches += window
            skip = getattr(self.data, "skip", None)
            if skip is not None:  # O(1): moves the position without reading the window
                skip(n_skip)
                it = iter(self.data)
            else:
                it = iter(self.data)
                for _ in range(n_skip):
                    try:
                        next(it)
                    except (
                        StopIteration
                    ):  # the window reaches the end of the data: the loop then ends cleanly
                        break
            self.ext.notify_rollback(ckpt_step)
            _LOG.warning(
                "rolled back from step %d to %s (step %d); skipped its %d batches and reseeded the noise",
                bad_step,
                path,
                ckpt_step,
                n_skip,
            )
            return it

    # ------------------------------------------------------------------ sync-free: lagged metrics
    def _force_interval_for_guards(self) -> None:
        if self.metrics_interval > 1 and self.ext.guards_need_loss():
            # a window is sent every ``interval`` steps, so a guard would decide up to ``interval`` steps late
            _LOG.warning(
                "metrics log_interval %d is forced to 1: a step guard reads the loss, and with a larger interval its "
                "decision would arrive up to %d steps late (sync-free loop)",
                self.metrics_interval,
                self.metrics_interval,
            )
            self.metrics_interval = 1

    def _metrics_group(self, world: int):
        """The process group of the lagged metrics all-reduce: ``None`` (the default group) except under ``zero1_flat``, where it is
        a communicator of its own. The post-step all-gathers of ``zero1_flat`` are still in flight when the next step starts (the
        forward waits for them bucket by bucket); a synchronous collective on their communicator runs on the compute stream behind
        all of them, so the whole forward would start only after the last all-gather (idle compute at the start of every
        step). FSDP2 gathers inside the forward and has nothing in flight at that point, so it keeps the
        default group."""
        flat = getattr(self.engine, "_is_flat", None)
        if world > 1 and flat is not None and flat():
            # a collective: every rank builds it at the same point (the start of the run)
            return torch.distributed.new_group(ranks=list(range(world)))
        return None

    def _make_lagged(self):
        from primus.backends.diffusion.diffusers.sync_free import LaggedMetrics

        dist = torch.distributed
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        rank = dist.get_rank() if world > 1 else 0
        src = getattr(self.engine, "is_mp_src_rank_with_outputs", None)
        self._force_interval_for_guards()
        return LaggedMetrics(
            interval=self.metrics_interval,
            rank=rank,
            world=world,
            group=self._metrics_group(world),
            is_source=bool(src()) if src is not None else True,
            **({"make_event": self._lagged_event} if self._lagged_event is not None else {}),
        )

    def _lag_keep(self) -> Optional[int]:
        """``1`` when a decision can come out of the lagged read: a loss guard, or MLPerf mode (the engine does not skip a
        non-finite step: the loop raises). Such a read must be rank-deterministic (``LaggedMetrics.poll(keep=1)``).
        """
        if self.ext.guards_need_loss() or not self.engine.config.skip_nonfinite_grad:
            return 1
        return None

    def flush_lagged_metrics(self, include_current: bool = False) -> None:
        """A blocking boundary (checkpoint, evaluation, train end): send the partial window, wait for every pending step
        and process it. No-op in the sync loop. A non-finite step of an MLPerf-mode run raises here; a guard decision
        (``stop`` / ``rollback``) is recorded and acted on by the loop at the next boundary it checks.

        ``include_current``: called from ``on_step_end``, where the step being ended is not yet in a window. In a run that
        does not skip a non-finite step (MLPerf mode) its finite flag is read here too (one scalar, at a boundary that
        blocks anyway), so an evaluation of this step never runs, and never logs, after a non-finite step."""
        if self.lagged is None:
            return
        self._census_tag("flush")
        if include_current:
            self._census_tag("eval")
        self._consume(self.lagged.flush())
        if include_current and not self.engine.config.skip_nonfinite_grad:
            self._check_current_step()

    def _check_current_step(self) -> None:
        rec = self.lagged._current
        if rec is None or rec.ok is None:
            return
        from primus.backends.diffusion.diffusers.sync_free.census import boundary

        with boundary("current_step_check"):
            finite = bool(rec.ok)
        if not finite:
            raise FloatingPointError(
                f"non-finite gradient norm at step {rec.step}, read 0 step(s) later (sync-free loop, evaluation boundary): "
                "this run does not skip such steps. The update of that step was gated off on the device, so the weights "
                "are those before it; no evaluation was run for it"
            )

    def _consume(self, resolved, decide: bool = True) -> None:
        """Process steps whose numbers just reached the host, in step order: the MLPerf raise, the loss guards (with the
        real loss, one step late), the history, the log line and ``on_metrics``.

        Lagged guard semantics (the update of the step is already applied, and usually the next step is enqueued):

        * ``stop``: the loop ends at the next boundary. Weights saved are those after the last *enqueued* step (the one
          being completed when the decision arrived), not those of the step that triggered it; a guard that decides
          without the loss (stop-at-target) is asked before the update and keeps the sync loop's semantics.
        * ``rollback``: the last complete checkpoint is restored, the window up to and including the step is skipped on the
          data (steps after it are replayed, they were never saved), the pending metrics are dropped. A periodic save
          at a boundary is made only after the flush, so it never holds weights a guard rejected; with a rollback decided
          in that flush the save is skipped.
        * ``skip``: cannot be undone (the update is applied); it is logged once and counted in ``metrics["skip_late"]``.
          A non-finite step needs no guard: it is gated on the device. ``primus_diffusion_resilience.spike_action: skip``
          is refused with a sync-free run for this reason.
        """
        needs_loss = decide and self.ext.guards_need_loss()
        for r in resolved:
            if r.nonfinite and not self.engine.config.skip_nonfinite_grad:
                raise FloatingPointError(
                    f"non-finite gradient norm ({r.grad_norm}) at step {r.step}, read {self.step - r.step} step(s) later "
                    "(sync-free loop, lagged raise): this run does not skip such steps. The update of that step was "
                    "gated off on the device, so the weights are those before it"
                )
            if needs_loss and self._late_stop is None:
                action = self.ext.check_step(self, r.step, r.loss, needs_loss=True)
                if action == "stop":
                    self._late_stop = r.step
                elif action == "rollback" and self._late_rollback is None:
                    self._late_rollback = r.step
                elif action == "skip" and not r.skipped:
                    r.metrics["skip_late"] = 1.0
                    if not self._late_skip_warned:
                        self._late_skip_warned = True
                        _LOG.warning(
                            "a step guard asked to skip step %d, but its update was already applied (sync-free loop: the "
                            "loss reaches the host a step late); recorded as skip_late",
                            r.step,
                        )
                if self._late_rollback is not None and self._late_stop is None:
                    return  # the rest of the window is replayed after the rollback: not recorded
            self.history.append(r.metrics)
            self.history_steps.append(r.step)
            if self.log:
                self.log(r.step, r.metrics)
            self.ext.fire_if_present("on_metrics", self, r.step, r.metrics)

    def _handle_late(self, it):
        """Act on a guard decision taken from a lagged loss. Returns ``"stop"``, a new data iterator (rolled back) or
        ``None`` (nothing to do)."""
        if self._late_stop is not None:
            self.stopped = True
            _LOG.info(
                "a step guard asked to stop at step %d (decided from its lagged loss at step %d): ending the run",
                self._late_stop,
                self.step,
            )
            self._late_stop = None
            return "stop"
        if self._late_rollback is not None:
            bad, self._late_rollback = self._late_rollback, None
            self.lagged.drop()  # the steps after the bad one are replayed
            new_it = self._rollback(bad)
            if new_it is None:
                _LOG.warning("rollback is not possible here: the step's update stays (sync-free loop)")
            return new_it
        return None

    # ------------------------------------------------------------------ device look-ahead
    def _check_lookahead(self, it) -> None:
        """Refuse the key before the first step when the data cannot serve it (the trainer checks the built source at setup;
        this is the check for an API caller)."""
        if not self.device_lookahead:
            return
        if not callable(getattr(it, "stage_next", None)):
            raise ValueError(
                f"device_lookahead needs a data stream with stage_next (a BatchSource: latents, flux_precomputed); "
                f"{type(self.data).__name__} yields {type(it).__name__}, which cannot stage a batch ahead"
            )
        why = lookahead_refusal(getattr(it, "src", None))
        if why:
            raise ValueError(f"device_lookahead cannot be used with this data source: {why}")

    def _stage_next_batch(self, it) -> None:
        """Stage the next step's first micro-batch on the device (``_Stream.stage_next``). The wait for the loader and the
        host work of the copies count as this step's data wait. A rolled-back or replaced stream takes its staged batch
        with it, and the data position does not move until the batch is handed out."""
        t_wait = time.perf_counter()
        try:
            it.stage_next(self._lookahead_device)
        finally:
            self.last_data_wait_s += time.perf_counter() - t_wait

    # ------------------------------------------------------------------ loop
    def run(self, resume: bool = True) -> List[Dict[str, float]]:
        try:
            return self._run(resume)
        except BaseException as exc:
            if self.lagged is not None:
                # a rank-local failure: no collective, nothing is read. SystemExit (an orderly exit) still resolves the
                # windows already sent AND already complete (a non-blocking poll): a blocking wait could hang on an
                # all-reduce a peer that did not exit never joins. The rest and the partial window are dropped
                if isinstance(exc, SystemExit):
                    try:
                        self._consume(self.lagged.poll(), decide=False)
                    except Exception:  # noqa: BLE001 - the exit must not be masked
                        _LOG.warning("flushing the pending metrics at exit failed", exc_info=True)
                self.lagged.drop()
            self.ext.fire_optional(
                "on_train_abort", self
            )  # stop watchdogs, close tracking runs; no collectives
            raise
        finally:
            close = getattr(self.data, "close", None)
            if close is not None:  # stop the prefetch / read threads (the data state is kept)
                try:
                    close()
                except Exception:  # noqa: BLE001 - closing must not mask the run's own outcome
                    _LOG.warning("closing the data source failed", exc_info=True)

    def _run(self, resume: bool) -> List[Dict[str, float]]:
        if resume:
            self.resume()
        self._warn_newer_checkpoints()
        loss_fn = objective_loss(self.objective, self.generator)
        sf = self.sync_free
        self.lagged = self._make_lagged() if sf else None  # on_train_begin callbacks declare their keys on it
        self._late_stop = self._late_rollback = None
        self.ext.fire("on_train_begin", self)
        if self.lagged is not None:
            # a guard learns whether it needs the loss in on_train_begin (the spike factor comes from the YAML), so
            # the interval is checked again now
            self._force_interval_for_guards()
            self.lagged.interval = self.metrics_interval
        # the iterator (and its prefetch thread) starts after on_train_begin: callbacks there time INIT_STOP /
        # RUN_START (MLPerf warm-up) and no data may be read before them
        it = iter(self.data)
        self._check_lookahead(it)
        while True:
            if self.step >= self.steps:
                if not sf:
                    break
                self.flush_lagged_metrics()  # the train end: the last steps' numbers, and any decision they carry
                if self._late_stop is None and self._late_rollback is None:
                    break
                outcome = self._handle_late(it)
                if outcome is None or outcome == "stop":
                    break
                it = outcome
                continue
            self.ext.fire("on_step_begin", self, self.step)
            with self.engine.train_mode():
                self.engine.optimizer_zero_grad()
                loss_sum = None if sf else 0.0
                metrics: Dict[str, Any] = {}
                dev_metrics: Dict[str, Any] = {}
                self.step_batches = []
                exhausted = False
                self.last_data_wait_s = 0.0
                self._snapshot_step_begin()
                for micro in range(self.grad_accum):
                    t_wait = time.perf_counter()
                    try:
                        batch = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    finally:
                        self.last_data_wait_s += time.perf_counter() - t_wait
                    self.last_batch = batch
                    self.step_batches.append(batch)
                    # DDP: only the final micro-batch all-reduces (an engine without no_sync reduces every time)
                    no_sync = getattr(self.engine, "no_sync", None)
                    with (
                        no_sync()
                        if (no_sync is not None and micro < self.grad_accum - 1)
                        else contextlib.nullcontext()
                    ):
                        out = self.engine.forward_backward_batch(
                            batch, loss_fn, loss_scale=1.0 / self.grad_accum
                        )
                    self.touch()  # a long gradient accumulation is progress, micro-batch by micro-batch
                    if sf:
                        # fp64 on the device: the same arithmetic as the host float sum of the sync loop
                        term = out["loss"].to(torch.float64) / self.grad_accum
                        loss_sum = term if loss_sum is None else loss_sum + term
                        dev_metrics.update(out["metrics"])
                    else:
                        loss_sum += out["loss"] / self.grad_accum
                        # the objective's other metrics (``sigma_mean``, the DPO keys) are this rank's value of the last
                        # micro-batch here; the sync-free loop logs their data-parallel mean (``LaggedMetrics``). Only
                        # ``loss`` is the same in both loops: the mean over the micro-batches and the data-parallel ranks
                        metrics.update(out["metrics"])
                if (
                    exhausted
                ):  # the data ended (epochs reached): an incomplete accumulation is dropped, not stepped
                    self.engine.optimizer_zero_grad()
                    _LOG.warning(
                        "data exhausted at step %d of %d: ending the run (final save and export follow)",
                        self.step, self.steps,
                    )  # fmt: skip
                    break
                if sf:
                    # the guards that decide without the loss (stop at target) keep the sync loop's timing: before the
                    # update. The loss guards are asked when the loss reaches the host (``_consume``).
                    action = self.ext.check_step(self, self.step + 1, float("nan"), needs_loss=False)
                else:
                    action = self.ext.check_step(self, self.step + 1, loss_sum)
                if action == "stop":
                    # e.g. a target was reached: this step's gradients are dropped, no update
                    self.engine.optimizer_zero_grad()
                    self._hand_back_stopped_step()  # the final save then holds the state a resume redoes the step from
                    self.stopped = True
                    _LOG.info("a step guard asked to stop after step %d: ending the run", self.step)
                    break
                if action == "rollback":
                    if sf:
                        self.lagged.drop()
                    new_it = self._rollback(self.step + 1)
                    if new_it is not None:
                        it = new_it
                        continue
                    _LOG.warning("rollback is not possible here: skipping the step instead")
                    action = "skip"
                if self.device_lookahead and self.step + 1 < self.steps:
                    # after the stop and rollback branches: the batch of the next step goes to the device before the
                    # optimizer step queues its all-gathers, so the copies are not queued behind them
                    self._stage_next_batch(it)
                grad_norm = ok = None
                if action == "skip":
                    self.engine.skip_step()
                    metrics["grad_norm"] = float("nan")
                else:
                    grad_norm = self.engine.optimizer_step()
                    # token-choice gate bias update: after an optimizer step that moved the parameters. The sync loop knows a step
                    # the engine skipped (non-finite gradient) and does not fire; the sync-free loop cannot know without a host
                    # read, the hook reads the engine's device ``last_step_ok`` flag and gates its update with it.
                    if not getattr(self.engine, "_skipped", False):
                        self.ext.fire_if_present("on_optimizer_step", self, self.step + 1)
                    if sf:
                        ok = self.engine.last_step_ok
                    else:
                        metrics["grad_norm"] = grad_norm
                metrics["lr"] = self.engine.lr_scheduler_step()
            if not sf:
                if action == "skip" or getattr(self.engine, "_skipped", False):
                    metrics["skipped"] = 1.0
                metrics["loss"] = loss_sum
            self.step += 1
            if sf:
                self._end_step_lagged(
                    metrics, loss_sum, grad_norm, ok, dev_metrics, host_skipped=action == "skip"
                )
                outcome = self._handle_late(it)
                if outcome == "stop":
                    # the step just completed is the last one: its periodic save (if due) has not happened yet, and the
                    # final-save condition below assumes it did
                    if self.save_steps and self.step % self.save_steps == 0:
                        saved_step = self.step
                        self.flush_lagged_metrics()
                        late = self._handle_late(
                            it
                        )  # the flush can bring a rollback: its weights are not saved
                        if late is not None and late != "stop":
                            # a stop was already asked for and outranks the rollback: the weights are restored, but
                            # the run ends here (``self.stopped`` stays True) instead of training on to ``steps``
                            if self.census is not None:
                                self.census.mark_step(saved_step)
                            break
                        self.save()
                    self._census_mark()
                    break
                if outcome is not None:
                    it = outcome
                    continue
            else:
                self.history.append(metrics)
                self.history_steps.append(self.step)
                self.ext.fire("on_step_end", self, self.step, metrics)
                if self.log:
                    self.log(self.step, metrics)
            if self.save_steps and self.step % self.save_steps == 0:
                # the step's census bucket closes AFTER the save, so the save's reads (and its ``save`` tag) belong to
                # the step that saved, not to the next one
                if sf:
                    saved_step = self.step
                    self.flush_lagged_metrics()  # the saved step's metrics, and any guard decision, come first
                    outcome = self._handle_late(it)
                    if outcome is not None and outcome != "stop":
                        it = outcome  # rolled back: this step's weights are not saved
                        if (
                            self.census is not None
                        ):  # ``self.step`` is the restored step now: close the step that saved
                            self.census.mark_step(saved_step)
                        continue
                    self.save()
                    self._census_mark()
                    if outcome == "stop":
                        break
                    continue
                self.save()
                self._census_mark()
            else:
                self._census_mark()
        if sf:
            self._finish_lagged()
        if self.output_dir and not self.final_save:
            self.wait_for_saves()  # periodic saves still finish; nothing else is written
        elif self.output_dir:
            with self.busy():
                already = self.last_checkpoint is not None and os.path.realpath(
                    self.last_checkpoint
                ) == os.path.realpath(os.path.join(self.output_dir, f"step_{self.step}"))
                # a rollback since that save dropped a window: the directory holds the data position and the noise from
                # before it, and a resume from it would replay the batches that caused the rollback
                stale = already and self._dropped_batches > self._dropped_at_checkpoint
                if stale or (
                    not (self.save_steps and self.step % self.save_steps == 0)
                    and self.step > 0
                    and not already
                ):
                    # final checkpoint when steps is not a multiple of save_steps, or when a rollback left the run at the
                    # step it saved; not again when this step was saved or resumed from (a finished run relaunched has
                    # nothing new to write). A stale one is written beside the old directory and swapped in when
                    # complete, so the old one stays the newest complete checkpoint until then
                    self.save(resave=stale)
                self.wait_for_saves()
                if stale:
                    self.finish_resave()
                self.prune_checkpoints()  # the final save is complete now: apply the policy to it as well
                self.engine.save_pretrained(os.path.join(self.output_dir, "final"))
                if self.final_export is not None:
                    self.final_export(os.path.join(self.output_dir, "export"))
        # on an error the loop does not wait for a pending save (a collective could hang on dead peers); its
        # step directory has no COMPLETE marker and the restart wrapper sets it aside
        if self.census is not None:
            self.census.mark_train_end()  # before on_train_end: run_summary.json carries the census
        self.ext.fire("on_train_end", self)
        return self.history

    def _end_step_lagged(self, metrics, loss_sum, grad_norm, ok, dev_metrics, host_skipped: bool) -> None:
        """The sync-free end of a step: the callbacks see the host part of the metrics now, the device values are read a
        step later (``LaggedMetrics.poll``, gated on an event: never blocks). When a decision can come out of the read
        (a loss guard, or MLPerf mode where a non-finite step raises) the read is held to exactly one step behind, by
        step number and not by event timing (``poll(keep=1)``), so every rank acts at the same step."""
        from primus.backends.diffusion.diffusers.sync_free import Record

        dev = {k: v for k, v in dev_metrics.items() if k != "loss" and torch.is_tensor(v)}
        host_extra = {k: v for k, v in dev_metrics.items() if k != "loss" and not torch.is_tensor(v)}
        metrics.update(host_extra)
        self.lagged.record(Record(self.step, metrics, loss_sum, grad_norm, ok, dev, host_skipped))
        self.ext.fire("on_step_end", self, self.step, metrics)
        self.lagged.commit()
        self._consume(self.lagged.poll(keep=self._lag_keep()))

    def _finish_lagged(self) -> None:
        """After the loop (it ended by a stop, exhausted data or the last step): resolve what is pending and bring the
        engine's device counters to the host. A guard decision that arrives only now cannot be acted on."""
        if self.lagged is not None:  # no more decisions: the run is over (a stop or the last step)
            self._consume(self.lagged.flush(), decide=False)
        if self._late_rollback is not None:
            _LOG.warning(
                "a rollback decided for step %d arrived after the loop ended and is not performed",
                self._late_rollback,
            )
            self._late_rollback = None
        self._late_stop = None
        flush = getattr(self.engine, "flush_counters", None)
        if flush is not None:
            flush()
