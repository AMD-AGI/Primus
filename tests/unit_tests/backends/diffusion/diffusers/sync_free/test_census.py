###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The census counts PyTorch's own sync-debug warnings, ``.cpu()`` / ``.to(cpu)``, and only its own thread.

There is no GPU here. A sync-debug warning is emulated with the same text PyTorch uses ("called a synchronizing CUDA
operation"); a pageable host-to-device copy is emulated by a ``Tensor.to`` that warns exactly where ATen would (a device move
from a non-pinned tensor with ``non_blocking=False``). The real thing is the 1-GPU census of the review's protocol.
"""

import threading
import warnings

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    objective as flux_obj,
)
from primus.backends.diffusion.diffusers.objectives import h2d  # noqa: E402
from primus.backends.diffusion.diffusers.sync_free import SyncCensus  # noqa: E402
from primus.backends.diffusion.diffusers.sync_free.census import (  # noqa: E402
    SYNC_WARNING,
    boundary,
)

MSG = f"called a {SYNC_WARNING}"


def sync_warning():
    warnings.warn(MSG, UserWarning, stacklevel=2)


def test_every_sync_debug_warning_is_counted_even_from_one_call_site():
    with SyncCensus(mode="warn") as c:
        for _ in range(5):  # one call site: Python's default filter would show it once
            sync_warning()
    assert c.violations["cuda_sync_debug"] == 5 and c.total() == 5
    assert "sync_debug_warnings=5" in c.summary()


def test_other_warnings_pass_through_and_the_filters_are_restored():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        before = warnings.showwarning
        with SyncCensus(mode="warn") as c:
            warnings.warn("something else", UserWarning)
            sync_warning()
        assert warnings.showwarning is before
    assert [str(w.message) for w in seen] == ["something else"] and c.total() == 1


def test_count_mode_does_not_touch_warnings():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with SyncCensus(mode="count") as c:
            sync_warning()
    assert len(seen) == 1 and c.total() == 0


def test_warnings_inside_a_boundary_are_allowed_not_violations():
    with SyncCensus(mode="warn") as c:
        with boundary("save"):
            sync_warning()
        sync_warning()
    assert c.violations["cuda_sync_debug"] == 1 and c.allowed["save"] == 1


def test_only_the_training_thread_is_counted():
    with SyncCensus(mode="warn", count_cpu=True) as c:
        t = threading.Thread(target=lambda: (sync_warning(), torch.ones(1).item()))
        t.start()
        t.join()
        assert c.total() == 0
        torch.ones(1).item()
    assert c.total() == 1


def test_cpu_copies_are_counted_for_a_device_tensor(monkeypatch):
    # no GPU: make a CPU tensor report is_cuda, the census then sees a device-to-host copy
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    t = torch.ones(2)
    with SyncCensus(mode="count") as c:
        t.cpu()
        t.to("cpu")
        t.to(device=torch.device("cpu"))
        t.to(torch.float64)  # a dtype cast is not a copy to the host
    assert c.violations["cpu"] == 1 and c.violations["to_cpu"] == 2


def test_a_cpu_tensor_cpu_call_is_not_a_sync_even_with_count_cpu():
    with SyncCensus(mode="count", count_cpu=True) as c:
        torch.ones(2).cpu()
        torch.ones(2).to("cpu")
    assert c.total() == 0


# ------------------------------------------------------------------ a pageable copy, before and after the fix
@pytest.fixture
def aten_like(monkeypatch):
    """Every device move warns like ATen unless it is ``non_blocking=True`` from a pinned tensor."""
    pinned = set()
    orig_to = torch.Tensor.to

    def pin(self, *a, **k):
        pinned.add(id(self))
        return self

    def to(self, *a, **k):
        if a and isinstance(a[0], (torch.device, str)) and not (k.get("non_blocking") and id(self) in pinned):
            warnings.warn(MSG, UserWarning, stacklevel=2)
        return orig_to(self, *a, **k)

    monkeypatch.setattr(h2d, "_is_cuda", lambda device: device is not None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "to", to)


def micro_batch_draws(obj, steps=4):
    like = torch.zeros(2, 4, 3, 3, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        flux_obj._randn_like(like, g)  # posterior noise
        flux_obj._randn_like(like, g)  # the objective's noise
        obj.timesteps({}, like, True, g)  # training timesteps


def test_the_pageable_h2_copies_are_counted_and_the_fixed_path_is_zero(aten_like, monkeypatch):
    obj = flux_obj.FluxMLPerfObjective(torch.bfloat16)
    # before the fix: a pageable copy (what the code did) -> 3 per micro-batch
    with monkeypatch.context() as m:
        m.setattr(flux_obj, "to_device_async", lambda t, device, dtype=None: t.to(device, dtype))
        with SyncCensus(mode="warn") as before:
            for step in range(1, 5):
                micro_batch_draws(obj, steps=1)
                before.mark_step(step)
    assert before.violations["cuda_sync_debug"] == 12
    assert before.steady_state(skip=1) == 9  # 3 per micro-batch in every steady-state step: the gate is live
    # after the fix: pinned + non_blocking -> nothing in steady state
    with SyncCensus(mode="warn") as after:
        for step in range(1, 5):
            micro_batch_draws(obj, steps=1)
            after.mark_step(step)
    assert after.total() == 0 and after.steady_state(skip=1) == 0
