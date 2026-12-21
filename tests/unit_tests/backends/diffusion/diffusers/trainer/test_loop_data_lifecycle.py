###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Data lifecycle in the loop: the iterator (and prefetch thread) starts after ``on_train_begin`` and the data source
is closed when ``run`` ends, on success and on error. Includes an interpreter-exit check in a subprocess."""

import subprocess
import sys
import textwrap
import threading
import time

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.data.config import DataConfig  # noqa: E402
from primus.backends.diffusion.diffusers.data.sampler import (  # noqa: E402
    compact_shapes,
)
from primus.backends.diffusion.diffusers.data.source import BatchSource  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    build_loop,
    make_batch,
)


class Recorder(BaseStepCallback):
    def __init__(self, log):
        self.log = log

    def on_train_begin(self, trainer):
        self.log.append("train_begin")
        time.sleep(0.3)  # long enough for a prefetch thread started too early to read
        self.log.append("train_begin_done")


class LoggedData:
    """A plain (no-thread) data object that records iter() and close()."""

    def __init__(self, log):
        self.log, self.n = log, 0

    def __iter__(self):
        self.log.append("iter")
        return self

    def __next__(self):
        self.n += 1
        return make_batch(self.n)

    def close(self):
        self.log.append("close")


class ReadLogged(BatchSource):
    """A prefetching source over 16 samples; ``_build`` records the read."""

    def __init__(self, log, prefetch=2):
        ids, table = compact_shapes([(16, 16, 5)] * 16)
        super().__init__(ids, table, DataConfig(batch_size=2, prefetch=prefetch, shuffle=False))
        self.log = log

    def _build(self, indices):
        self.log.append("read")
        return make_batch(indices[0])


def run_loop(data, ext, steps=2):
    loop = build_loop(steps, ext=ext, engine=build_engine(ext))
    loop.data = data
    return loop


def test_plain_data_iterates_after_train_begin_and_closes_once():
    log, ext = [], ExtensionPoints()
    ext.add_step_callback(Recorder(log))
    run_loop(LoggedData(log), ext).run(resume=False)
    assert log == ["train_begin", "train_begin_done", "iter", "close"]


def test_prefetch_reads_nothing_before_train_begin_returns():
    log, ext = [], ExtensionPoints()
    ext.add_step_callback(Recorder(log))
    run_loop(ReadLogged(log), ext).run(resume=False)
    first_read = log.index("read")
    assert log.index("train_begin_done") < first_read, log


def test_data_closed_and_threads_gone_after_run():
    log, ext = [], ExtensionPoints()
    before = {t for t in threading.enumerate() if t.name == "diffusers-data-prefetch"}
    src = ReadLogged(log, prefetch=4)  # the queue is full of read-ahead batches when the loop ends
    loop = run_loop(src, ext, steps=2)
    loop.run(resume=False)
    assert src._stream is None
    assert not [t for t in threading.enumerate() if t.name == "diffusers-data-prefetch" and t not in before]


def test_data_closed_when_the_run_fails():
    log, ext = [], ExtensionPoints()

    class Boom(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            raise RuntimeError("boom")

    ext.add_step_callback(Boom())
    with pytest.raises(RuntimeError, match="boom"):
        run_loop(LoggedData(log), ext).run(resume=False)
    assert log[-1] == "close"


def test_interpreter_exit_after_a_run_is_clean():
    """A prefetch thread inside a GIL-released torch op at interpreter teardown aborts the process (exit 134,
    'terminate called'); the loop's close() joins it first. Measured: fails without the close, passes with it.
    """
    code = textwrap.dedent(
        """
        from tests.unit_tests.backends.diffusion.diffusers.trainer.test_loop_data_lifecycle import ReadLogged, run_loop
        from primus.backends.diffusion.diffusers.protocols import ExtensionPoints

        import torch

        A = torch.randn(1024, 1024)

        class Heavy(ReadLogged):
            def _build(self, indices):
                for _ in range(200):  # GIL-released ATen work: a thread caught in it at exit aborts the process
                    (A @ A).sum()
                return super()._build(indices)

        run_loop(Heavy([], prefetch=4), ExtensionPoints(), steps=1).run(resume=False)
        print("DONE")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "DONE" in r.stdout, (r.returncode, r.stderr[-2000:])
    assert "terminate called" not in r.stderr and "Fatal Python error" not in r.stderr
