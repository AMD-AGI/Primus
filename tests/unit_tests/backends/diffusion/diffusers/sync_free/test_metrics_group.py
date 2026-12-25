###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The lagged metrics all-reduce of a ``zero1_flat`` run gets a communicator of its own (``TrainerLoop._metrics_group``).

The post-step all-gathers of ``zero1_flat`` are in flight when the next step starts; a synchronous collective on their communicator runs on
the compute stream behind all of them and holds the whole forward back (idle compute at the start of every step). Every other engine keeps the default group, and one rank makes no group.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    engine,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (  # noqa: E402
    LagEvents,
)


def _lagged(monkeypatch, *, flat, world):
    """``(new_group calls, the sentinel it returned, the LaggedMetrics)`` of a loop whose engine says it is flat (or not) over ``world`` ranks."""
    ext = ExtensionPoints()
    eng = engine(True, ext)
    calls, sentinel = [], object()
    dist = torch.distributed
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: world)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **k: 0)
    monkeypatch.setattr(dist, "new_group", lambda ranks=None, **k: calls.append(list(ranks)) or sentinel)
    monkeypatch.setattr(eng, "_is_flat", lambda: flat)
    loop = build_loop(2, ext=ext, engine=eng, sync_free=True, lagged_event=LagEvents())
    return calls, sentinel, loop._make_lagged()


def test_a_flat_engine_over_two_ranks_reduces_its_metrics_on_a_group_of_its_own(monkeypatch):
    calls, sentinel, lagged = _lagged(monkeypatch, flat=True, world=2)
    assert calls == [[0, 1]]
    assert lagged.group is sentinel


def test_the_group_covers_every_rank(monkeypatch):
    calls, _, _ = _lagged(monkeypatch, flat=True, world=8)
    assert calls == [list(range(8))]


def test_any_other_engine_keeps_the_default_group(monkeypatch):
    calls, _, lagged = _lagged(monkeypatch, flat=False, world=2)
    assert calls == []
    assert lagged.group is None


def test_one_rank_makes_no_group(monkeypatch):
    calls, _, lagged = _lagged(monkeypatch, flat=True, world=1)
    assert calls == []
    assert lagged.group is None
