###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Checkpoint retention: keep the newest N complete ``step_N`` directories (plus every M-th step), delete the rest.

The loop applies it right after a synchronous save, so N directories exist once the save returns, and before the next
save after an async one: while an async save is in flight (not COMPLETE yet) N + 1 directories exist.

Safety rules, in the order they matter:

* Only directories with the COMPLETE marker are ever candidates. A directory without it is an in-flight async save
  (or an incomplete one that the restart wrapper sets aside as ``step_N.partial``) and is never touched.
* The newest complete checkpoint is never deleted (``keep_last_n >= 1``), and neither is any path in ``protect``
  (the loop passes the rollback target).
* Only checkpoints at or below the current step are candidates (``max_step``), so checkpoints of a newer trajectory
  in the same directory are left alone. One run per ``output_dir`` is the supported use; the directory must be one
  filesystem that every rank (and rank 0 in particular) sees, because rank 0 alone deletes.
* A deleted directory is first renamed to ``step_N.deleting`` (which no loader or wrapper takes for a checkpoint), then
  removed, so a crash in the middle of the removal can never leave a half-deleted directory that still looks like a
  checkpoint. Leftover ``*.deleting`` directories are swept on the next call.
* A checkpoint written again at the step of an existing one (a run that ends after a rollback, at the step the rollback
  returned to) is written into ``step_N.resave``, so the old ``step_N`` stays complete until the new one is. No loader,
  retention pass or wrapper takes ``.resave`` or ``.deleting`` for a checkpoint: the retention pass sweeps a leftover
  ``.deleting``, and the wrapper settles both names. The swap is ``step_N`` to ``step_N.deleting``, ``step_N.resave`` to
  ``step_N``, a flush of the directory, then the removal of ``.deleting`` (:func:`swap_resave`); a crash anywhere in it
  leaves either the old or the new checkpoint, and :func:`settle_resaves` finishes or discards what is left at the next
  start that resumes (``checkpoint.resume`` on, or under the wrapper), before the newest checkpoint is chosen.

Import-light (no torch): the loop calls :func:`prune` on rank 0 and synchronizes the ranks itself.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from typing import Iterable, List, Optional, Set

_LOG = logging.getLogger(__name__)
_STEP_DIR = re.compile(r"^step_(\d+)$")
_DELETING = re.compile(r"^step_\d+\.deleting$")
_RESAVE = re.compile(r"^step_(\d+)\.resave$")


def _fsync_dir(path: str) -> None:
    """Flush a directory's entries (the renames in it). Best effort: a few filesystems refuse it."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        _LOG.debug("fsync of the directory %s is not supported here", path)
    finally:
        os.close(fd)


def resave_dir(output_dir: str, step: int) -> str:
    """The directory a checkpoint of ``step`` is written into when ``step_<step>`` exists and stays complete."""
    return os.path.join(output_dir, f"step_{step}.resave")


def discard_resave(output_dir: str, step: int) -> None:
    """Remove a ``step_<step>.resave`` (and a ``.deleting``) an earlier attempt left, so the write starts in an empty
    directory. Rank 0 only."""
    for name in (f"step_{step}.resave", f"step_{step}.deleting"):
        shutil.rmtree(os.path.join(output_dir, name), ignore_errors=True)


def swap_resave(output_dir: str, step: int) -> None:
    """Put the complete ``step_<step>.resave`` in the place of ``step_<step>``. Rank 0 only, after the re-save is
    complete. Every point of a crash leaves one complete checkpoint (see :func:`settle_resaves` for the next start that
    resumes).
    """
    final = os.path.join(output_dir, f"step_{step}")
    side = resave_dir(output_dir, step)
    old = final + ".deleting"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(final):  # (gone only if something removed it meanwhile: the new one then goes in alone)
        os.rename(final, old)
    os.rename(side, final)
    _fsync_dir(output_dir)
    shutil.rmtree(old, ignore_errors=True)


def unsettled_resaves(output_dir: str) -> List[tuple]:
    """``(step, path of step_N.resave)`` of every complete ``step_N.resave`` whose ``step_N`` is gone, ascending: the
    crash between the two renames of :func:`swap_resave`, and what :func:`settle_resaves` puts in place. Read only, so
    a check that runs before the start of a run (on any rank) can count these as checkpoints."""
    if not os.path.isdir(output_dir):
        return []
    found = []
    for name in os.listdir(output_dir):
        m = _RESAVE.match(name)
        if not m:
            continue
        side = os.path.join(output_dir, name)
        if not os.path.exists(os.path.join(output_dir, f"step_{m.group(1)}")) and os.path.isfile(
            os.path.join(side, "COMPLETE")
        ):
            found.append((int(m.group(1)), side))
    return sorted(found)


def settle_resaves(output_dir: str) -> List[str]:
    """Finish or discard what an interrupted re-save left in ``output_dir``. Rank 0 only, at a start that resumes
    (``checkpoint.resume`` on) and before each launch of the restart wrapper, before the newest checkpoint is chosen and
    before any retention pass.

    A complete ``step_N.resave`` with no ``step_N`` (:func:`unsettled_resaves`) is the crash between the two renames of
    :func:`swap_resave`: it is renamed into place. Every other ``.resave`` (a write that did not finish, or one whose
    ``step_N`` is still there) and every ``.deleting`` is removed. Returns the checkpoints put into place."""
    if not os.path.isdir(output_dir):
        return []
    restored = []
    for _, side in unsettled_resaves(output_dir):
        final = side[: -len(".resave")]  # the name as written, the one the existence check looked at
        os.rename(side, final)
        restored.append(final)
        _LOG.warning("completed an interrupted re-save: %s is in place", final)
    if restored:
        _fsync_dir(output_dir)
    for name in os.listdir(output_dir):
        if _RESAVE.match(name) or _DELETING.match(name):
            shutil.rmtree(os.path.join(output_dir, name), ignore_errors=True)
    return restored


def complete_checkpoints(output_dir: str) -> List[tuple]:
    """``(step, path)`` of every ``step_N`` directory that has the COMPLETE marker, ascending."""
    if not os.path.isdir(output_dir):
        return []
    found = []
    for name in os.listdir(output_dir):
        m = _STEP_DIR.match(name)
        path = os.path.join(output_dir, name)
        if m and os.path.isfile(os.path.join(path, "COMPLETE")):
            found.append((int(m.group(1)), path))
    return sorted(found)


def select_deletions(
    complete: List[tuple], keep_last_n: int, keep_every_n_steps: int = 0, protect: Iterable[str] = ()
) -> List[str]:
    """Paths to delete from the ascending ``(step, path)`` list of complete checkpoints. ``keep_last_n`` of 0 keeps all."""
    if keep_last_n <= 0:
        return []
    protected: Set[str] = {os.path.abspath(p) for p in protect if p}
    keep = {path for _, path in complete[-keep_last_n:]}
    doomed = []
    for step, path in complete:
        if path in keep or os.path.abspath(path) in protected:
            continue
        if keep_every_n_steps > 0 and step % keep_every_n_steps == 0:
            continue
        doomed.append(path)
    return doomed


def prune(
    output_dir: str,
    keep_last_n: int,
    keep_every_n_steps: int = 0,
    protect: Iterable[str] = (),
    max_step: Optional[int] = None,
) -> List[str]:
    """Delete the checkpoints beyond the retention policy. Returns the deleted paths. Single process (rank 0).

    ``max_step``: only checkpoints of steps up to it are candidates, so a directory holding checkpoints of another
    (newer) trajectory, such as a reused ``output_dir``, loses nothing from it; the newest checkpoint at or below
    ``max_step`` is always kept."""
    if keep_last_n <= 0 or not os.path.isdir(output_dir):
        return []
    for name in os.listdir(output_dir):  # leftovers of an interrupted deletion
        if _DELETING.match(name):
            shutil.rmtree(os.path.join(output_dir, name), ignore_errors=True)
    deleted = []
    complete = [c for c in complete_checkpoints(output_dir) if max_step is None or c[0] <= max_step]
    for path in select_deletions(complete, keep_last_n, keep_every_n_steps, protect):
        tmp = path + ".deleting"
        try:
            os.rename(path, tmp)
            shutil.rmtree(tmp)
            deleted.append(path)
        except OSError as exc:
            _LOG.warning("could not delete old checkpoint %s: %s", path, exc)
    return deleted
