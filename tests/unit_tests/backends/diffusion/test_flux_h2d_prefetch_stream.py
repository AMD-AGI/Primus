###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests for the Flux H2D prefetch stream: one stream per device, ordered after the compute stream."""

import contextlib

import pytest
import torch

from primus.backends.diffusion.trainers import base as trainer_base

POOL_SIZE = 32


class _Pool:
    """Round-robin pool of normal-priority streams, as in the c10 CUDA stream pool."""

    def __init__(self, start=0):
        self.next_slot = start

    def take(self):
        slot = self.next_slot % POOL_SIZE
        self.next_slot += 1
        return slot


class _Env:
    def __init__(self, pool, log):
        self.pool = pool
        self.log = log
        self.compute = _FakeStream(self, slot="compute")
        self.current = self.compute


class _FakeStream:
    def __init__(self, env, slot=None, device=None):
        self.env = env
        self.handle = slot if slot is not None else env.pool.take()

    def wait_stream(self, other):
        self.env.log.append(("wait_stream", self.handle, other.handle))

    def wait_event(self, event):
        self.env.log.append(("wait_event", self.handle))


class _FakeEvent:
    def record(self, stream):
        pass


class _StagedTensor(torch.Tensor):
    is_cuda = True

    def record_stream(self, stream):
        pass


class _HostTensor(torch.Tensor):
    is_cuda = False
    log = None

    def is_pinned(self):
        return True

    def to(self, device, non_blocking=False):
        _HostTensor.log.append(("copy", _HostTensor.env.active))
        return torch.zeros(1).as_subclass(_StagedTensor)


@pytest.fixture
def env(monkeypatch):
    log = []
    env = _Env(_Pool(), log)
    env.active = None
    _HostTensor.log = log
    _HostTensor.env = env

    @contextlib.contextmanager
    def stream_ctx(stream):
        previous, env.active = env.active, stream.handle
        try:
            yield
        finally:
            env.active = previous

    monkeypatch.setenv("FLUX_BATCH_PREFETCH", "1")
    monkeypatch.setattr(trainer_base, "_FLUX_H2D_STREAMS", {}, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None, **kw: _FakeStream(env, device=device))
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: env.current)
    return env


def _loader(steps=4):
    return [
        {"x": torch.zeros(1).as_subclass(_HostTensor), "y": torch.zeros(1).as_subclass(_HostTensor)}
        for _ in range(steps)
    ]


def _run_epoch(device="cuda:0"):
    return list(trainer_base._flux_h2d_prefetch(_loader(), torch.device(device)))


def test_prefetch_stream_is_created_once_across_epochs(env):
    start = env.pool.next_slot
    for _ in range(40):
        _run_epoch()
        _FakeStream(env)  # other components creating streams between epochs must not change the cached one
    assert env.pool.next_slot - start == 1 + 40


def test_prefetch_stream_cache_key_normalises_default_device_index(env, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    _run_epoch("cuda")
    _run_epoch("cuda:3")
    assert env.pool.next_slot == 1


def test_prefetch_stream_is_per_device(env):
    _run_epoch("cuda:0")
    _run_epoch("cuda:1")
    _run_epoch("cuda:0")
    assert env.pool.next_slot == 2


def test_one_wait_on_compute_stream_before_each_batch_copies(env):
    _run_epoch()
    waits = [e for e in env.log if e[0] == "wait_stream"]
    copies = [e for e in env.log if e[0] == "copy"]
    assert len(waits) == 4  # one per stage() call
    assert len(copies) == 8  # two tensors per batch
    waited = False
    for entry in env.log:
        if entry[0] == "wait_stream":
            # issued from the copy stream, on the compute stream
            assert entry[2] == env.compute.handle
            waited = True
            copy_stream = entry[1]
        elif entry[0] == "copy":
            assert waited and entry[1] == copy_stream
    # every wait is immediately followed by both copies of its batch
    kinds = [e[0] for e in env.log if e[0] in ("wait_stream", "copy")]
    assert kinds == ["wait_stream", "copy", "copy"] * 4
