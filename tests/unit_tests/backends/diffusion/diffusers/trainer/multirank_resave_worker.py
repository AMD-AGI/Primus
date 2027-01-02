###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_loop_resave_multirank.py`` (gloo, CPU, 2 ranks): the steps of a re-save that only rank 0 performs
(the swap of ``step_N.resave`` into ``step_N``, the removal of a left-over one, the settle of an interrupted swap), and
what every rank sees when the call returns.

Rank 0's part is slowed, so a rank that did not wait for it reads the old state: the barrier on the checkpoint group is
what makes the new one visible. The ranks meet on a file (``file://``), so no port is chosen or bound. The loop is built
without its constructor (the steps use only the output directory, the step, the extension points and the engine's
checkpoint group), and the files are plain directories with a ``payload`` and the ``COMPLETE`` marker."""

import os
import time

import torch.distributed as dist

DELAY_S = (
    0.6  # rank 0's part takes this long before it acts: far more than a rank that does not wait needs to read
)


class _Engine:
    """What the loop asks of the engine here: the gloo group of the checkpoint."""

    _group = None

    def _checkpoint_group(self):
        if self._group is None:
            self._group = dist.new_group(backend="gloo")
        return self._group


def _loop(out, step):
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import loop as loop_module

    loop = loop_module.TrainerLoop.__new__(loop_module.TrainerLoop)
    loop.engine, loop.ext, loop.output_dir, loop.step = _Engine(), ExtensionPoints(), out, step
    return loop, loop_module


def _make(out, name, payload, complete=True):
    path = os.path.join(out, name)
    os.makedirs(path)
    with open(os.path.join(path, "payload"), "w") as f:
        f.write(payload)
    if complete:
        open(os.path.join(path, "COMPLETE"), "w").close()


def _payload(path):
    with open(os.path.join(path, "payload")) as f:
        return f.read()


def _slowed(fn):
    def slow(*args, **kwargs):
        time.sleep(DELAY_S)
        return fn(*args, **kwargs)

    return slow


def run(rank, world, init_file, case, out):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        {"finish": _finish, "discard": _discard, "latest": _latest}[case](rank, out)
    finally:
        dist.destroy_process_group()


def _finish(rank, out):
    """``finish_resave``: when it returns on a rank that did not swap, ``step_4`` holds the new state."""
    if rank == 0:
        _make(out, "step_4", "old")
        _make(out, "step_4.resave", "new")
    dist.barrier()
    loop, loop_module = _loop(out, 4)
    real = loop_module.swap_resave
    loop_module.swap_resave = _slowed(real)
    try:
        loop.finish_resave()
    finally:
        loop_module.swap_resave = real
    assert sorted(os.listdir(out)) == ["step_4"], (rank, sorted(os.listdir(out)))
    assert _payload(os.path.join(out, "step_4")) == "new", rank
    dist.barrier()


def _discard(rank, out):
    """The removal of a left-over ``step_4.resave`` before a re-save is written: gone on every rank when it returns."""
    from primus.backends.diffusion.diffusers.resilience.retention import discard_resave

    if rank == 0:
        _make(out, "step_4", "old")
        _make(out, "step_4.resave", "left over", complete=False)
    dist.barrier()
    loop, _ = _loop(out, 4)
    loop._rank0_then_barrier(_slowed(lambda: discard_resave(out, 4)))
    assert sorted(os.listdir(out)) == ["step_4"], (rank, sorted(os.listdir(out)))
    dist.barrier()


def _latest(rank, out):
    """``_agreed_latest`` after a crash between the two renames (``step_4.deleting`` and a complete ``step_4.resave``,
    an older complete ``step_2``): rank 0 settles, slowly; every rank gets ``step_4`` and reads the new state.
    """
    if rank == 0:
        _make(out, "step_2", "s2")
        _make(out, "step_4.deleting", "old")
        _make(out, "step_4.resave", "new")
    dist.barrier()
    loop, loop_module = _loop(out, 4)
    real = loop_module.settle_resaves
    loop_module.settle_resaves = _slowed(real)
    try:
        path = loop._agreed_latest()
    finally:
        loop_module.settle_resaves = real
    assert path == os.path.join(out, "step_4"), (rank, path)
    assert _payload(path) == "new", rank
    assert sorted(os.listdir(out)) == ["step_2", "step_4"], (rank, sorted(os.listdir(out)))
    dist.barrier()
