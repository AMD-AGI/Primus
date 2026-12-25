###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Restart wrapper for chained jobs: relaunch the training command until it succeeds, resuming from the
latest valid checkpoint.

```
python -m primus.backends.diffusion.diffusers.resilience.restart --output-dir /runs/x --max-restarts 5 -- \\
    <any launch command>
```

The command is generic (torchrun, a scheduler's step launcher, a script). It resumes by itself from the
newest ``step_N`` under ``--output-dir`` that has the COMPLETE marker (``checkpoint.resume`` is on by
default), so the wrapper only has to make sure a half-written step directory cannot be picked: before each
launch it validates the checkpoints and renames an incomplete one to ``step_N.partial`` (never deleted). Before
that it finishes or discards what an interrupted end-of-run re-save left (``step_N.resave``, ``step_N.deleting``:
``retention.settle_resaves``, which the trainer also runs at its start), so a run killed between the two
renames of that swap is seen with the checkpoint it has, not as a launch without one. The
placeholders ``{latest}`` and ``{step}`` in the command are replaced by the latest valid checkpoint path and
step (empty and ``0`` when there is none), for launchers that take a resume path.

The chain ends when the command exits 0, or after ``--max-restarts`` *consecutive* relaunches that did not
reach a newer checkpoint (a relaunch that does resets the count). Run one wrapper around the whole job launcher
(the command that starts all nodes), not one per node. The command runs in its own session, so a signal sent to
the wrapper's process group does not reach it by itself: SIGTERM, SIGINT, SIGHUP (a closing terminal or SSH
session hangs up the foreground job) and SIGQUIT (``Ctrl-\\``) sent to the wrapper are forwarded to the command's
group, so a shell-script launcher, the torchrun it starts and the ranks all get them, and the wrapper then exits
with 128 + the signal it received without relaunching (also when the signal arrives between two launches). SIGQUIT
is forwarded as SIGTERM: torchrun stops its ranks with the signal it received, and SIGQUIT's default action in a rank
writes a core file per rank (the core limit of the image is unlimited); SIGTERM stops torchrun and the ranks all the
same. A wrapper started with SIGHUP ignored (``nohup``) keeps ignoring it, and so does the command it
starts. SIGKILL cannot be forwarded: stopping the wrapper that way leaves the command running. ``--target-step N``
ends the chain when the run has finished: a valid checkpoint at or beyond step N and the run summary, which the run
writes after the final weights and the export. Exit status: 0 on success, otherwise the last failing status (a
child killed by signal N counts as 128 + N).

``--backoff-s S`` waits between relaunches (default 0: none). The wait doubles with each consecutive relaunch that
reached no newer checkpoint (S, 2S, 4S, ... capped at one hour) and a relaunch that did progress does not wait. A
command that exits with ``NO_RETRY_EXIT_CODE`` (87) stopped for a reason a relaunch cannot change, for example the
loss-spike guard when the spike persists after its rollbacks: the chain ends there and the wrapper exits with 87,
whatever ``--max-restarts`` says. Only a launcher that passes on its child's status hands the 87 to the wrapper: a
plain ``python`` launch does, ``torchrun`` lists the worker's status in its error table and exits with 1.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from typing import Callable, List, Optional, Sequence, Tuple

from primus.backends.diffusion.diffusers.resilience.retention import settle_resaves

_LOG = logging.getLogger(__name__)

#: Exit status of a run that stopped for a reason a relaunch cannot change (the same checkpoint, the same data and the
#: same settings stop it again): the loss-spike guard after it ran out of rollbacks or skips. The restart wrapper does
#: not relaunch after it and exits with it.
NO_RETRY_EXIT_CODE = 87
#: Upper bound of one ``--backoff-s`` wait, in seconds.
BACKOFF_MAX_S = 3600.0
_STEP_DIR = re.compile(r"^step_(\d+)$")
_REQUIRED = (
    "COMPLETE",
    "trainer_state.pt",
)  # COMPLETE is written last; the others must exist too
_PAYLOAD = (
    ".metadata",  # DCP checkpoint (FSDP2, DDP)
    "zero1_state.pt",  # ZeRO-1 checkpoint (no DCP metadata)
)
#: What ``metrics/summary.py`` writes at the end of a finished run (atomically, after the final weights and the
#: export); a test keeps the name equal to ``summary.FILE_NAME``.
_SUMMARY = "run_summary.json"


def is_valid_checkpoint(path: str) -> bool:
    """Finished writing: the COMPLETE marker (written last, atomically), the trainer state, and the model payload
    (the DCP metadata, or ``zero1_state.pt`` for a ZeRO-1 save)."""
    has = lambda name: os.path.isfile(os.path.join(path, name))  # noqa: E731
    return all(has(n) for n in _REQUIRED) and any(has(n) for n in _PAYLOAD)


def list_checkpoints(output_dir: str) -> List[Tuple[int, str]]:
    """``(step, path)`` of every ``step_N`` directory, ascending."""
    if not os.path.isdir(output_dir):
        return []
    found = []
    for name in os.listdir(output_dir):
        m = _STEP_DIR.match(name)
        if m and os.path.isdir(os.path.join(output_dir, name)):
            found.append((int(m.group(1)), os.path.join(output_dir, name)))
    return sorted(found)


def run_finished(output_dir: str, target_step: int) -> bool:
    """The run reached ``target_step`` and wrote its last artefact. A valid ``step_N`` is not enough: ``final/`` (not
    written atomically), the export and the run summary come after it, and a kill in between would otherwise end
    the chain as a success."""
    try:
        with open(os.path.join(output_dir, _SUMMARY)) as f:
            return int(json.load(f)["steps_completed"]) >= target_step
    except (OSError, ValueError, KeyError, TypeError):
        return False


def latest_valid_checkpoint(output_dir: str) -> Optional[Tuple[int, str]]:
    """The newest valid ``(step, path)``; incomplete directories are ignored."""
    for step, path in reversed(list_checkpoints(output_dir)):
        if is_valid_checkpoint(path):
            return step, path
    return None


def quarantine_partial(output_dir: str) -> List[str]:
    """Rename each incomplete step directory to ``step_N.partial`` so the trainer can never load or overwrite
    half of it. Returns the new names."""
    moved = []
    for _, path in list_checkpoints(output_dir):
        if is_valid_checkpoint(path):
            continue
        target, i = path + ".partial", 0
        while os.path.exists(target):
            i += 1
            target = f"{path}.partial{i}"
        os.rename(path, target)
        moved.append(target)
        _LOG.warning("incomplete checkpoint %s moved to %s", path, target)
    return moved


def normalize_exit_code(rc: int) -> int:
    """A child killed by signal N reports -N from ``subprocess``; shells use 128 + N."""
    return 128 - rc if rc < 0 else rc


def run_with_restarts(
    launch: Callable[[Optional[str], int], int],
    output_dir: str,
    max_restarts: int = 3,
    target_step: Optional[int] = None,
    interrupted: Callable[[], Optional[int]] = lambda: None,
    backoff_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Call ``launch(latest_checkpoint_or_None, step)`` until it returns 0.

    ``max_restarts`` counts *consecutive* restarts that did not get past the previous latest checkpoint: a
    relaunch that reaches a newer checkpoint resets the count, so a long job may be restarted many times, while a
    crash loop stops after ``max_restarts`` tries. ``target_step``: stop once the run has finished (see
    :func:`run_finished`), even after a failed launch: a job killed after its last artefact has finished its work,
    one killed before it is launched again and finishes it. ``interrupted()`` returns the signal number once the
    wrapper itself was asked to stop (SIGTERM/SIGINT/SIGHUP/SIGQUIT), checked before every launch and after it; the
    chain then ends with status 128 + signal, without a relaunch. ``backoff_s`` > 0 waits before a relaunch that follows
    a launch without progress: ``backoff_s`` x 2^(n-1) seconds (at most :data:`BACKOFF_MAX_S`) for the n-th in a row,
    in slices that a signal to the wrapper cuts short. A launch that exits with :data:`NO_RETRY_EXIT_CODE` ends the
    chain at once and its status is returned."""
    first = True
    no_progress = 0
    last_step = -1
    rc = 1
    while True:
        sig = interrupted()
        if sig is not None:  # a signal between two launches: nothing is running to forward it to
            _LOG.warning("interrupted by signal %d: not relaunching", sig)
            return 128 + sig
        # nothing runs here: a swap the last launch left half done is finished first
        settle_resaves(output_dir)
        quarantine_partial(output_dir)
        latest = latest_valid_checkpoint(output_dir)
        step, path = latest if latest else (0, None)
        if target_step is not None and step >= target_step and run_finished(output_dir, target_step):
            return 0
        if not first:
            no_progress = 0 if step > last_step else no_progress + 1
            if no_progress > max_restarts:
                _LOG.error(
                    "giving up: %d launches in a row without a newer checkpoint (latest step %d, exit status %d)",
                    no_progress,
                    step,
                    rc,
                )
                return rc
            _LOG.warning("restart from step %d (%s); %d without progress so far", step, path, no_progress)
            wait = (
                min(backoff_s * 2 ** (no_progress - 1), BACKOFF_MAX_S)
                if backoff_s > 0 and no_progress
                else 0.0
            )
            if wait:
                _LOG.warning("waiting %g s before the relaunch", wait)
                waited = 0.0
                while waited < wait and interrupted() is None:
                    piece = min(1.0, wait - waited)
                    sleep(piece)
                    waited += piece
                sig = interrupted()
                if sig is not None:
                    _LOG.warning("interrupted by signal %d: not relaunching", sig)
                    return 128 + sig
        last_step = max(last_step, step)
        first = False
        rc = normalize_exit_code(launch(path, step))
        sig = interrupted()
        if sig is not None:
            _LOG.warning("interrupted by signal %d: not relaunching", sig)
            return 128 + sig
        if rc == 0:
            return 0
        if rc == NO_RETRY_EXIT_CODE:
            _LOG.error(
                "the command exited with status %d: it stopped for a reason a relaunch cannot change; not relaunching",
                rc,
            )
            return rc


# The signal the command's group is sent for a signal the wrapper received, where the two differ. SIGQUIT's default
# action writes a core file, and torchrun passes on to its ranks the signal it received.
_SENT_AS = {signal.SIGQUIT: signal.SIGTERM}


class _Launcher:
    """Runs the command as a child in its own process group and forwards SIGTERM/SIGINT/SIGHUP/SIGQUIT to the whole
    group (scheduler preemption, Ctrl-C, a hangup, Ctrl-\\): a launcher script and every process it started get the
    signal, not only the script's shell. ``signal`` is the signal the wrapper received; the group is sent
    ``_SENT_AS`` of it (SIGQUIT as SIGTERM, so no rank dumps core)."""

    def __init__(self, cmd: Sequence[str]):
        self.cmd = cmd
        self.signal: Optional[int] = None
        self.child: Optional[subprocess.Popen] = None

    def _signal_group(self, signum: int) -> None:
        if self.child is not None and self.child.poll() is None:
            try:
                # the child leads its group (start_new_session)
                os.killpg(self.child.pid, _SENT_AS.get(signum, signum))
            except ProcessLookupError:
                pass

    def _forward(self, signum, frame) -> None:
        self.signal = signum
        self._signal_group(signum)

    def __call__(self, path: Optional[str], step: int) -> int:
        argv = [a.replace("{latest}", path or "").replace("{step}", str(step)) for a in self.cmd]
        self.child = subprocess.Popen(argv, start_new_session=True)
        if (
            self.signal is not None
        ):  # it arrived while the child was starting, before there was a group to signal
            self._signal_group(self.signal)
        return self.child.wait()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--output-dir", required=True, help="training.output_dir holding the step_N directories"
    )
    parser.add_argument(
        "--max-restarts", type=int, default=3, help="consecutive restarts without a newer checkpoint"
    )
    parser.add_argument(
        "--backoff-s",
        type=float,
        default=0.0,
        help="seconds to wait before a relaunch that follows a launch without a newer checkpoint, doubling with "
        "each such relaunch in a row (default 0: no wait)",
    )
    parser.add_argument(
        "--target-step",
        type=int,
        default=None,
        help="end the chain when the run has finished: a valid checkpoint at or beyond this step and the run "
        "summary (written after the final weights and the export)",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the launch command")
    args = parser.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        parser.error("a launch command is required after --")
    logging.basicConfig(level=logging.INFO, format="[restart] %(message)s")
    launcher = _Launcher(cmd)
    old = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
            continue  # started under nohup: the hangup is meant to be ignored, by the wrapper and by its command
        old[sig] = signal.signal(sig, launcher._forward)
    try:
        return run_with_restarts(
            launcher,
            args.output_dir,
            args.max_restarts,
            args.target_step,
            interrupted=lambda: launcher.signal,
            backoff_s=args.backoff_s,
        )
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
