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
* A deleted directory is first renamed to ``step_N.deleting`` (which no loader or wrapper matches), then removed, so a
  crash in the middle of the removal can never leave a half-deleted directory that still looks like a checkpoint.
  Leftover ``*.deleting`` directories are swept on the next call.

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
