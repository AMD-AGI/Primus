###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The steps of a re-save that only rank 0 performs, with two ranks (gloo, CPU, spawned workers): the swap of
``step_N.resave`` into ``step_N``, the removal of a left-over ``.resave``, and the settle of an interrupted swap at the
start. ``TrainerLoop._rank0_then_barrier`` makes every rank wait for rank 0 after the swap and the removal, so a rank
that reads the directory when the call returns sees the new state; the settle runs in ``_agreed_latest``, where rank 0
settles and then broadcasts the path it chose. Rank 0's part is slowed in the workers, so without the wait the other
rank reads the old state. See ``multirank_resave_worker.py``. The single-process tests of the protocol are in
``test_loop_stop_after_rollback.py``."""

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
# no requires-diffusers marker: the loop is built without a model, so the module runs where diffusers is missing too

import torch.multiprocessing as mp  # noqa: E402

from tests.unit_tests.backends.diffusion.diffusers.trainer import (  # noqa: E402
    multirank_resave_worker,
)


def _rendezvous_file():
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    os.unlink(path)  # the store creates it; a stale file of an earlier run would be read as a live store
    return path


def _spawn(case, tmp_path, world=2):
    init_file = _rendezvous_file()
    try:
        mp.spawn(
            multirank_resave_worker.run, args=(world, init_file, case, str(tmp_path)), nprocs=world, join=True
        )
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


def test_every_rank_sees_the_new_state_when_the_swap_of_a_re_save_returns(tmp_path):
    _spawn("finish", tmp_path)


def test_every_rank_sees_the_left_over_re_save_gone_when_its_removal_returns(tmp_path):
    _spawn("discard", tmp_path)


def test_every_rank_gets_the_same_checkpoint_when_rank_0_settles_an_interrupted_swap(tmp_path):
    _spawn("latest", tmp_path)
