###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``_Stream.stage_next`` (``primus_diffusion_data.device_lookahead``): the next batch is taken off the loader and copied to
the device ahead of its step, and the data cursor does not move until ``next()`` hands it out.

CPU only: the copy is a pass-through on the CPU, so these tests pin the part that does not need a GPU: which batch comes next,
where the cursor is at every point a checkpoint could be written, what happens at the end of the data, after a failed read and
when the stream is superseded, and which tensors are copied in which order. The stream and event behaviour is checked on the GPU.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.data import source as source_mod  # noqa: E402
from primus.backends.diffusion.diffusers.data.source import to_device_tree  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    fn_source,
    take,
)


def make(i):
    return {
        "requires_posterior_sampling": True,
        "latents": torch.full((2, 3), float(i)).to(torch.bfloat16),
        "conditioning": {"encoder_hidden_states": torch.full((2, 4), float(i))},
        "timestep": torch.tensor([i]),
    }


def tag(batch):
    return int(batch["timestep"][0])


def cursor(src):
    return (src.epoch, src.position)


PREFETCH = pytest.mark.parametrize("prefetch", [0, 2])


@PREFETCH
def test_the_cursor_moves_when_the_batch_is_handed_out_not_when_it_is_staged(prefetch):
    src = fn_source(make, n=12, prefetch=prefetch)
    it = iter(src)
    take(it, 2)
    assert cursor(src) == (0, 2)
    assert it.stage_next("cpu") is True
    assert (
        cursor(src) == (0, 2) and src.state_dict()["position"] == 2
    )  # a checkpoint here holds the batches received
    staged = it._staged[0]
    batch = next(it)
    assert (
        batch is staged and tag(batch) == 2 and cursor(src) == (0, 3)
    )  # the staged object is what is handed out
    assert it._staged is None


@PREFETCH
def test_staging_in_between_hands_out_the_same_batches_with_the_same_cursors(prefetch):
    plain = fn_source(make, n=12, prefetch=prefetch)
    it = iter(plain)
    ref = []
    for _ in range(10):
        b = next(it)
        ref.append((tag(b), cursor(plain)))
    src = fn_source(make, n=12, prefetch=prefetch)
    it = iter(src)
    got = []
    for k in range(10):
        before = cursor(src)
        if k % 3 != 1:  # stage before some of the steps, not all
            assert it.stage_next("cpu") is True
            assert cursor(src) == before
        b = next(it)
        got.append((tag(b), cursor(src)))
    assert got == ref


@PREFETCH
def test_the_cursor_is_the_unstaged_one_over_an_epoch_boundary(prefetch):
    plain, src = fn_source(make, n=4, prefetch=prefetch), fn_source(make, n=4, prefetch=prefetch)
    ref_it, it = iter(plain), iter(src)
    for _ in range(9):  # two epochs and one batch
        ref = next(ref_it)
        assert it.stage_next("cpu")
        b = next(it)
        assert (tag(b), cursor(src)) == (tag(ref), cursor(plain))
    assert cursor(src) == (2, 1)


@PREFETCH
def test_staging_twice_stages_one_batch(prefetch):
    src = fn_source(make, n=12, prefetch=prefetch)
    it = iter(src)
    assert it.stage_next("cpu") and it.stage_next("cpu")
    assert [tag(next(it)) for _ in range(3)] == [0, 1, 2]


@PREFETCH
def test_the_end_of_the_data_is_held_and_raised_by_the_next_that_meets_it(prefetch):
    src = fn_source(make, n=3, epochs=1, prefetch=prefetch)
    it = iter(src)
    take(it, 2)
    assert it.stage_next("cpu") is True  # the last batch
    assert tag(next(it)) == 2 and cursor(src) == (1, 0)
    assert it.stage_next("cpu") is True  # the end of the data, held
    assert cursor(src) == (1, 0)
    with pytest.raises(StopIteration):
        next(it)
    assert cursor(src) == (1, 0)


@PREFETCH
def test_a_failed_read_is_held_and_raised_by_the_next_that_meets_it(prefetch):
    def flaky(i):
        if i == 3:
            raise RuntimeError("disk gone")
        return make(i)

    src = fn_source(flaky, n=12, prefetch=prefetch)
    it = iter(src)
    take(it, 2)
    assert it.stage_next("cpu") is True and tag(next(it)) == 2  # batch 2 is fine
    assert it.stage_next("cpu") is True  # batch 3 fails: no error here
    assert cursor(src) == (0, 3)
    with pytest.raises(RuntimeError, match="disk gone"):
        next(it)
    with pytest.raises(RuntimeError, match="disk gone"):  # latched, as without staging
        next(it)
    assert cursor(src) == (0, 3)


@PREFETCH
def test_a_superseded_stream_drops_its_staged_batch(prefetch):
    src = fn_source(make, n=12, prefetch=prefetch)
    it = iter(src)
    take(it, 3)
    ckpt = src.state_dict()
    assert it.stage_next("cpu")
    # a rollback: load the checkpoint, skip a window, start a new stream
    src.load_state_dict(ckpt)
    assert src.skip(2) == 2
    with pytest.raises(StopIteration):  # the old stream is closed; its staged batch is never handed out
        next(it)
    assert it.stage_next("cpu") is False
    it2 = iter(src)
    assert [tag(next(it2)) for _ in range(2)] == [5, 6]


@PREFETCH
def test_a_new_iterator_continues_at_the_batch_that_was_staged(prefetch):
    src = fn_source(make, n=12, prefetch=prefetch)
    it = iter(src)
    take(it, 3)
    assert it.stage_next(
        "cpu"
    )  # batch 3 is staged and never handed out: the cursor says 3 batches were received
    assert [tag(b) for b in take(iter(src), 2)] == [3, 4]


def test_a_source_that_builds_its_batches_on_the_device_refuses_staging():
    src = fn_source(make, n=12, device_batches=True)
    with pytest.raises(ValueError, match="already builds its batches on the device"):
        iter(src).stage_next("cpu")


def test_the_flux_and_online_sources_say_where_their_batches_are_born():
    from primus.backends.diffusion.diffusers.data.online import OnlineEncodingSource
    from primus.backends.diffusion.diffusers.models.flux.data import (
        FluxPrecomputedSource,
    )

    class Cuda:  # stands in for the instance: only ``_cuda`` is read
        def __init__(self, cuda):
            self._cuda = cuda

    for cls in (FluxPrecomputedSource, OnlineEncodingSource):
        assert cls.device_batches.fget(Cuda(True)) is True
        assert cls.device_batches.fget(Cuda(False)) is False


# ------------------------------------------------------------------------------------------------ the copy
def test_only_host_tensors_are_copied_in_the_order_of_the_batch_and_keep_their_dtype(monkeypatch):
    calls = []
    orig = source_mod.to_device_async

    def spy(t, device, dtype=None, **kw):
        calls.append((tuple(t.shape), t.dtype, dtype, kw))
        return orig(t, device, dtype, **kw)

    monkeypatch.setattr(source_mod, "to_device_async", spy)
    resident = torch.empty(5, device="meta")  # a tensor that is on a device already (meta stands in for it)
    batch = {
        "requires_posterior_sampling": True,
        "latents": torch.zeros(1, 2, dtype=torch.bfloat16),
        "conditioning": {"t5": torch.zeros(1, 3, dtype=torch.bfloat16), "clip": torch.zeros(1, 4)},
        "mean": torch.zeros(1, 5, dtype=torch.bfloat16),
        "resident": resident,
        "pair": (torch.zeros(1, 6), torch.zeros(1, 7)),
        "timestep": torch.arange(3),
        "name": "x",
    }
    out = to_device_tree(batch, "meta")
    assert [c[0] for c in calls] == [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (3,)]  # batch order
    assert all(
        c[2] is None and c[3] == {} for c in calls
    )  # no cast, no record_stream: the engine casts at use
    assert list(out) == list(batch)  # same keys, same order
    assert out["requires_posterior_sampling"] is True and out["name"] == "x" and out["resident"] is resident
    assert (
        isinstance(out["pair"], tuple)
        and out["latents"].dtype == torch.bfloat16
        and out["timestep"].dtype == torch.int64
    )
    for t in (
        out["latents"],
        out["conditioning"]["t5"],
        out["conditioning"]["clip"],
        out["pair"][1],
        out["timestep"],
    ):
        assert t.device.type == "meta"
