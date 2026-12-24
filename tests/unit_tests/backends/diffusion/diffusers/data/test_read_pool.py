###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The data read pool: ``close()`` cannot strand jobs that ``map()`` is enqueueing."""

import threading

import pytest

from primus.backends.diffusion.diffusers.data.source import _ReadPool


class _QueueWithHook:
    """A ``SimpleQueue`` stand-in that runs ``before_put`` ahead of the first job a ``map`` enqueues."""

    def __init__(self, inner, before_put):
        self._inner, self._before_put, self._armed = inner, before_put, True

    def put(self, item):
        if self._armed and item is not None:
            self._armed = False
            self._before_put()
        self._inner.put(item)

    def get(self, *a, **kw):
        return self._inner.get(*a, **kw)

    def get_nowait(self):
        return self._inner.get_nowait()


def test_close_between_the_closed_check_and_the_enqueue_does_not_strand_the_jobs():
    pool = _ReadPool(2)
    closer = threading.Thread(target=pool.close, name="closer")

    def close_now():  # the close() lands after map's check and before its first put
        closer.start()
        closer.join(0.3)  # without a lock close() is done here; with one it waits for map's enqueue

    pool._q = _QueueWithHook(pool._q, close_now)
    outcome = []

    def run_map():
        try:
            outcome.append(pool.map(lambda x: x * 2, [1, 2, 3]))
        except BaseException as exc:  # noqa: BLE001 - a cancelled job is a valid outcome of a close
            outcome.append(exc)

    mapper = threading.Thread(target=run_map, name="mapper", daemon=True)
    mapper.start()
    mapper.join(5)
    assert not mapper.is_alive(), "map() waits forever: its jobs sit behind the stop sentinels"
    closer.join(5)
    assert not closer.is_alive()
    assert outcome  # it returned the results or raised, but it did not hang
    with pytest.raises(RuntimeError, match="closed"):
        pool.map(lambda x: x, [1])
