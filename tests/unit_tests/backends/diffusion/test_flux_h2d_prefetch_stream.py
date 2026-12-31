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
        self.active = None  # stream made current by `with torch.cuda.stream(...)`, or None
        self.computes = {}  # one default (compute) stream per device index

    def compute(self, index):
        if index not in self.computes:
            self.computes[index] = _FakeStream(self, index, slot=("compute", index))
        return self.computes[index]


class _FakeStream:
    def __init__(self, env, index, slot=None):
        self.env = env
        self.device_index = index
        self.handle = slot if slot is not None else env.pool.take()

    def wait_stream(self, other):
        self.env.log.append(("wait_stream", self, other, self.env.active))

    def wait_event(self, event):
        self.env.log.append(("wait_event", self, event))


class _FakeEvent:
    stream = None

    def record(self, stream):
        self.stream = stream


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
        _HostTensor.log.append(("copy", _HostTensor.env.active, device))
        return torch.zeros(1).as_subclass(_StagedTensor)


@pytest.fixture
def env(monkeypatch):
    log = []
    env = _Env(_Pool(), log)
    _HostTensor.log = log
    _HostTensor.env = env

    @contextlib.contextmanager
    def stream_ctx(stream):
        previous, env.active = env.active, stream
        try:
            yield
        finally:
            env.active = previous

    def current_stream(device=None):
        # Like torch: the current stream of the given device, which is the stream set by an active context
        # on that device, else the device's compute (default) stream. The trainer must name its device.
        assert device is not None, "current_stream() must be called with the loader's device"
        index = torch.device(device).index
        if env.active is not None and env.active.device_index == index:
            return env.active
        return env.compute(index)

    monkeypatch.setenv("FLUX_BATCH_PREFETCH", "1")
    monkeypatch.setattr(trainer_base, "_FLUX_H2D_STREAMS", {}, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda device=None, **kw: _FakeStream(env, torch.device(device).index)
    )
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    return env


def _loader(steps=4):
    return [
        {"x": torch.zeros(1).as_subclass(_HostTensor), "y": torch.zeros(1).as_subclass(_HostTensor)}
        for _ in range(steps)
    ]


def _run_epoch(device="cuda:0"):
    return list(trainer_base._flux_h2d_prefetch(_loader(), torch.device(device)))


def _copy_streams(env):
    return [e[1] for e in env.log if e[0] == "copy"]


def test_prefetch_stream_is_created_once_across_epochs(env):
    start = env.pool.next_slot
    for _ in range(40):
        _run_epoch()
        _FakeStream(env, 0)  # other components creating streams between epochs must not change the cached one
    assert env.pool.next_slot - start == 1 + 40


def test_every_epoch_copies_on_the_same_cached_stream(env):
    for _ in range(3):
        _run_epoch()
    cached = trainer_base._FLUX_H2D_STREAMS[("cuda", 0)]
    copies = _copy_streams(env)
    assert len(copies) == 3 * 8
    assert all(stream is cached for stream in copies)


def test_prefetch_stream_cache_key_normalises_default_device_index(env, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    _run_epoch("cuda")
    _run_epoch("cuda:3")
    assert env.pool.next_slot == 1


def test_prefetch_stream_is_per_device(env):
    epoch_streams = []
    for device in ("cuda:0", "cuda:1", "cuda:0"):
        env.log.clear()
        _run_epoch(device)
        streams = _copy_streams(env)
        assert all(stream is streams[0] for stream in streams)
        epoch_streams.append(streams[0])
    stream0, stream1, again = epoch_streams
    assert stream0 is not stream1
    assert again is stream0
    assert (stream0.device_index, stream1.device_index) == (0, 1)
    assert env.pool.next_slot == 2


def test_one_wait_on_compute_stream_before_each_batch_copies(env):
    _run_epoch()
    waits = [e for e in env.log if e[0] == "wait_stream"]
    copies = [e for e in env.log if e[0] == "copy"]
    assert len(waits) == 4  # one per stage() call
    assert len(copies) == 8  # two tensors per batch
    cached = trainer_base._FLUX_H2D_STREAMS[("cuda", 0)]
    for _, waiter, target, active in waits:
        assert waiter is cached
        assert target is env.compute(0) and target is not waiter  # never a self-wait
        assert active is None  # issued outside the prefetch stream context
    # every wait is immediately followed by both copies of its batch
    kinds = [e[0] for e in env.log if e[0] in ("wait_stream", "copy")]
    assert kinds == ["wait_stream", "copy", "copy"] * 4


def test_wait_targets_the_compute_stream_of_the_same_device(env):
    for index in (0, 1):
        env.log.clear()
        _run_epoch(f"cuda:{index}")
        cached = trainer_base._FLUX_H2D_STREAMS[("cuda", index)]
        for entry in env.log:
            if entry[0] == "wait_stream":
                assert entry[1] is cached and entry[1].device_index == index
                assert entry[2] is env.compute(index) and entry[2].device_index == index
            elif entry[0] == "wait_event":
                assert entry[1] is env.compute(index)  # consumer side waits on this device's compute stream
