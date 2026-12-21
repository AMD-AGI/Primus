###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Latents and online sources on a synthetic dataset: batches, bucketing, dp slices, exact resume, prefetch,
rollback-style advance, retries, adapters, options."""

import time

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.data import (  # noqa: E402
    latents as latents_mod,
)
from primus.backends.diffusion.diffusers.data.config import (  # noqa: E402
    SECTION,
    DataConfig,
)
from primus.backends.diffusion.diffusers.data.latents import LatentsSource  # noqa: E402
from primus.backends.diffusion.diffusers.data.online import (  # noqa: E402
    OnlineEncodingSource,
    freeze,
)
from primus.backends.diffusion.diffusers.data.sampler import (  # noqa: E402
    BucketPlan,
    compact_shapes,
)
from primus.backends.diffusion.diffusers.data.source import DataReadError  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    MIXED,
    ids,
    sample_ids,
    take,
    write_dataset,
)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("latents"), MIXED)


def plan_of(shapes, bs=2, **kw):
    ids, table = compact_shapes(shapes)
    return BucketPlan(ids, table, bs, **kw)


def batches(plan, epoch, dp=1):
    p = plan.epoch(epoch, dp)
    return [p.batch(g) for g in range(len(p))]


def cfg(**kw):
    kw.setdefault("batch_size", 2)
    kw.setdefault("text_len", 6)  # as written by write_dataset; 0 would read the first sample at construction
    kw.setdefault("read_retries", 1)
    kw.setdefault("retry_backoff_s", 0.0)
    return DataConfig(**kw)


def src(ds, dp_rank=0, dp_size=1, **kw):
    return LatentsSource(ds, cfg(**kw), dp_rank, dp_size)


# ---------------------------------------------------------------------------------------------- batches
def test_batch_keys_and_text_mask(ds):
    b = next(iter(src(ds, shuffle=False, prefetch=0)))
    assert set(b) == {"latents", "conditioning", "prompts", "video_paths", "bucket"}
    assert set(b["conditioning"]) == {"text_embeds", "text_mask"}
    assert b["latents"].shape[0] == 2 and b["latents"].dtype == torch.float16
    assert b["conditioning"]["text_embeds"].shape == (2, 6, 8)
    mask = b["conditioning"]["text_mask"]
    assert mask.dtype == torch.bool
    for row, i in zip(mask, sample_ids(b)):
        assert int(row.sum()) == 2 + i % 5  # the number of real text rows written for sample i
    assert b["prompts"] == [f"prompt {i}" for i in sample_ids(b)]
    assert b["bucket"] == (16, 16, 5)  # shuffle off: buckets in sorted shape order


def test_index_reads_no_sample(ds, monkeypatch):
    def boom(path):
        raise AssertionError("the index must not load samples")

    monkeypatch.setattr(latents_mod, "load_sample", boom)
    s = src(ds)
    assert s.index.shape(0) == (32, 48, 5) and len(s.index) == len(MIXED)


def test_split_subdirectory(tmp_path):
    root = write_dataset(tmp_path, MIXED[:6], split="train")
    assert len(LatentsSource(root, cfg(prefetch=0)).index) == 6


# ---------------------------------------------------------------------------------------------- bucketing
def test_batches_have_one_shape_and_are_deterministic(ds):
    s = src(ds, prefetch=0)
    seen = {}
    for b in take(s, 8):
        shape = tuple(b["latents"].shape[1:])
        assert {MIXED[i] for i in sample_ids(b)} == {b["bucket"]}  # one (h, w, frames) per batch
        seen.setdefault(b["bucket"], shape)
        assert seen[b["bucket"]] == shape
    assert len(seen) >= 3  # the 8 batches cover several shapes
    again = src(ds, prefetch=0)
    assert ids(take(again, 8)) == ids(take(src(ds, prefetch=0), 8))
    assert ids(take(src(ds, seed=1, prefetch=0), 8)) != ids(take(src(ds, prefetch=0), 8))


def test_epoch_changes_order_and_drop_last():
    shapes = MIXED
    p = plan_of(shapes, seed=3)
    e0, e1 = batches(p, 0), batches(p, 1)
    assert e0 != e1
    assert all(len(b) == 2 for b in e0)  # drop_last: the odd-sized buckets lose their last sample
    keep = plan_of(shapes, seed=3, drop_last=False, sync_shapes=False)
    assert sum(len(b) for b in batches(keep, 0)) == len(shapes)


def test_composition_independent_of_world_size():
    shapes = MIXED
    ref = {tuple(b) for b in batches(plan_of(shapes, seed=5, sync_shapes=False), 0, 1)}
    for dp in (2, 4):
        got = {tuple(b) for b in batches(plan_of(shapes, seed=5, sync_shapes=False), 0, dp)}
        assert got <= ref and len(ref) - len(got) < dp  # only a tail shorter than dp_size is cut
    synced = {tuple(b) for b in batches(plan_of(shapes, seed=5), 0, 2)}
    assert synced <= ref  # batches are the same units whatever dp_size and sync_shapes


@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("dp", [2, 3, 4])
def test_dp_slices_disjoint_covering_equal_length(ds, dp, sync):
    srcs = [src(ds, r, dp, sync_shapes=sync, prefetch=0) for r in range(dp)]
    n = len(srcs[0])
    assert all(len(s) == n for s in srcs)  # every rank has the same number of steps
    streams = [take(s, n) for s in srcs]
    flat = [i for st in streams for b in ids(st) for i in b]
    assert len(flat) == len(set(flat))  # disjoint
    plan = batches(srcs[0].plan, 0, dp)
    assert sorted(flat) == sorted(i for b in plan for i in b)  # covering the plan
    if sync:
        for k in range(n):
            assert len({st[k]["bucket"] for st in streams}) == 1  # same shape on all ranks at step k


def test_cp_ranks_share_samples(ds):
    from primus.backends.diffusion.diffusers.data import register  # noqa: F401
    from primus.backends.diffusion.diffusers.trainer.data_source import (
        build_data_source,
    )

    def make(dp_rank):
        return build_data_source("latents", model=None, config={"path": ds, "dp_rank": dp_rank, "dp_size": 2})

    a, b, c = make(0), make(0), make(1)  # a and b: two context-parallel ranks of one dp rank
    assert ids(take(a, 5)) == ids(take(b, 5)) != ids(take(c, 5))


def test_too_small_dataset_fails(tmp_path):
    root = write_dataset(tmp_path, MIXED[:3])
    with pytest.raises(ValueError, match="no batch"):
        LatentsSource(root, cfg(batch_size=8))


# ---------------------------------------------------------------------------------------------- exact resume
@pytest.mark.parametrize("prefetch", [0, 3])
@pytest.mark.parametrize("dp_rank", [0, 1])
def test_resume_reproduces_order_mid_epoch(ds, prefetch, dp_rank):
    n_epoch = len(src(ds, dp_rank, 2, prefetch=0))
    total = 2 * n_epoch + 3  # crosses two epoch boundaries
    full = ids(take(src(ds, dp_rank, 2, prefetch=prefetch), total))
    for k in (1, n_epoch - 1, n_epoch, n_epoch + 2):
        first = src(ds, dp_rank, 2, prefetch=prefetch)
        head = ids(take(first, k))
        state = first.state_dict()  # saved after k batches, wherever the prefetch thread is
        assert (state["epoch"], state["position"]) == divmod(k, n_epoch)
        resumed = src(ds, dp_rank, 2, prefetch=prefetch)
        resumed.load_state_dict(state)
        assert head + ids(take(resumed, total - k)) == full


def test_resume_across_different_consumption_in_one_process(ds):
    full = ids(take(src(ds, prefetch=0), 14))
    s = src(ds, prefetch=2)
    it = iter(s)
    a = ids(take(it, 3))
    saved = s.state_dict()
    b = ids(take(it, 4))  # the process went on: 4 more batches consumed
    assert a + b == full[:7]
    s.load_state_dict(saved)  # then the checkpoint is reloaded
    assert ids(take(iter(s), 6)) == full[3:9]
    # iter() again without a load continues at the consumption point, not at the load point
    assert ids(take(iter(s), 2)) == full[9:11]


def test_iter_again_continues_where_consumption_stopped(ds):
    s = src(ds, prefetch=3)
    first = ids(take(iter(s), 3))
    second = ids(take(iter(s), 3))
    assert first + second == ids(take(src(ds, prefetch=0), 6))


def test_state_counts_consumed_not_prefetched(ds):
    s = src(ds, prefetch=4)
    it = iter(s)
    take(it, 2)
    for _ in range(200):  # let the thread fill its queue
        if it._q.full():
            break
        import time

        time.sleep(0.01)
    assert s.position == 2 and s.state_dict()["position"] == 2


def test_rollback_style_advance(ds):
    full = ids(take(src(ds, prefetch=0), 12))
    s = src(ds, prefetch=2)
    it = iter(s)
    take(it, 3)
    ckpt = s.state_dict()
    take(it, 5)  # steps after the checkpoint, then a spike
    s.load_state_dict(ckpt)
    it = iter(s)
    take(it, 5)  # the loop advances over the skipped window
    assert ids(take(it, 4)) == full[8:12]


def test_old_iterator_stops_after_load(ds):
    s = src(ds, prefetch=2)
    old = iter(s)
    take(old, 1)
    s.load_state_dict(s.state_dict())
    with pytest.raises(StopIteration):
        next(old)


def test_state_mismatch_is_refused(ds):
    s = src(ds)
    state = src(ds, seed=9).state_dict()
    with pytest.raises(ValueError, match="seed"):
        s.load_state_dict(state)
    with pytest.raises(ValueError, match="dp_size"):
        s.load_state_dict(src(ds, 0, 2).state_dict())


def test_epochs_limit(ds):
    s = src(ds, epochs=1, prefetch=2)
    n = len(s)
    assert len(list(s)) == n
    assert list(s) == []  # exhausted


# ---------------------------------------------------------------------------------------------- reads
def test_retries_then_success(ds, monkeypatch):
    real, calls = latents_mod.load_sample, {"n": 0}

    def flaky(path):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError("stale file handle")
        return real(path)

    monkeypatch.setattr(latents_mod, "load_sample", flaky)
    assert len(sample_ids(next(iter(src(ds, read_retries=3, read_threads=1, prefetch=0))))) == 2


def test_persistent_failure_raises_with_prefetch(ds, monkeypatch):
    def broken(path):
        raise EOFError("truncated")

    monkeypatch.setattr(latents_mod, "load_sample", broken)
    for prefetch in (0, 2):
        with pytest.raises(DataReadError, match="after 2 attempts"):
            next(iter(src(ds, read_retries=1, prefetch=prefetch)))


def test_truncated_file_is_retried_then_fails(ds, tmp_path):
    root = write_dataset(tmp_path, MIXED[:6])
    victim = next(p for p in (tmp_path / "48x32").iterdir())
    victim.write_bytes(victim.read_bytes()[:100])
    s = LatentsSource(root, cfg(batch_size=1, shuffle=False, prefetch=0))
    with pytest.raises(DataReadError):
        take(s, 6)


# ---------------------------------------------------------------------------------------------- adapter
class _Adapter:
    def adapt(self, raw):
        return raw["latents"].float() * 2, {"encoder_hidden_states": raw["text_embeds"]}


class _Model:
    def conditioning_adapter(self):
        return _Adapter()


def test_adapter_modes(ds):
    from primus.backends.diffusion.diffusers.data.latents import resolve_adapter

    b = next(iter(LatentsSource(ds, cfg(prefetch=0), adapter=resolve_adapter(_Model(), "auto"))))
    assert set(b["conditioning"]) == {"encoder_hidden_states"} and b["latents"].dtype == torch.float32
    assert {"prompts", "video_paths", "bucket"} <= set(b)
    assert resolve_adapter(object(), "auto") is None and resolve_adapter(_Model(), "none") is None
    with pytest.raises(ValueError, match="conditioning_adapter"):
        resolve_adapter(object(), "model")


# ---------------------------------------------------------------------------------------------- online
class FakeVae(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.calls = []

    def encode(self, pixels, generator=None):
        self.calls.append(torch.is_grad_enabled())
        noise = torch.randn(pixels.shape[0], 1, 1, 1, 1, generator=generator) if generator is not None else 0
        return pixels[:, :, ::4].mean(dim=(1,), keepdim=True) * self.w + 0.01 * noise


class FakeText:
    def encode(self, prompts):
        out = torch.zeros(len(prompts), 5, 4)
        for i, p in enumerate(prompts):
            out[i, : 1 + int(p.split()[-1]) % 4] = 1.0
        mask = out.ne(0).any(-1)
        return out + 0.5, mask  # pads with non-zero values: only the attention mask is right


class FakeReader:
    def __init__(self, shapes):
        self.shapes = shapes

    def read(self, i):
        h, w, f = self.shapes[i]
        return {"pixels": torch.full((3, f, h, w), float(i)), "prompt": f"caption {i}", "video_path": f"v{i}"}


def online(dp_rank=0, dp_size=1, **kw):
    return OnlineEncodingSource(FakeReader(MIXED), FakeVae(), FakeText(), cfg(**kw), dp_rank, dp_size)


def test_online_source_encodes_with_frozen_encoders():
    s = online(prefetch=0)
    assert not s.vae.w.requires_grad and not s.vae.training
    b = next(iter(s))
    assert set(b) == {"latents", "conditioning", "prompts", "video_paths", "bucket"}
    ids_ = [int(round(float(v))) for v in b["latents"].flatten(1)[:, 0]]
    assert b["prompts"] == [f"caption {i}" for i in ids_]
    assert b["conditioning"]["text_embeds"].shape == (2, 5, 4)
    assert [int(r.sum()) for r in b["conditioning"]["text_mask"]] == [1 + i % 4 for i in ids_]
    assert s.vae.calls == [False]  # encoded under no_grad


def test_online_resume_exact():
    full = [b["prompts"] for b in take(online(prefetch=2), 10)]
    s = online(prefetch=2)
    head = [b["prompts"] for b in take(s, 4)]
    r = online(prefetch=2)
    r.load_state_dict(s.state_dict())
    assert head + [b["prompts"] for b in take(r, 6)] == full


def test_freeze_helper_and_plain_objects():
    m = freeze(torch.nn.Linear(2, 2))
    assert not m.training and not m.weight.requires_grad
    plain = FakeText()
    assert freeze(plain, "cpu") is plain


# ---------------------------------------------------------------------------------------------- options
def test_config_defaults_and_validation(clean_options):
    from primus.backends.diffusion.diffusers.data import config  # noqa: F401

    clean_options.declare(SECTION, *DataConfig.__dataclass_fields__)
    clean_options.load(
        {SECTION: {"batch_size": "4", "bucketing": "none", "prefetch": 0, "drop_last": "false"}}
    )
    c = DataConfig.from_options()
    assert (c.batch_size, c.bucketing, c.prefetch, c.drop_last, c.seed) == (4, "none", 0, False, 0)
    clean_options.validate()
    for bad in (
        {"batch_size": 0},
        {"bucketing": "aspect"},
        {"adapter": "x"},
        {"prefetch": -1},
        {"read_threads": 0},
    ):
        clean_options.load({SECTION: bad})
        with pytest.raises(ValueError):
            DataConfig.from_options()


def test_misspelled_option_is_rejected(clean_options):
    import importlib

    from primus.backends.diffusion.diffusers.data import config

    importlib.reload(config)  # re-declares the keys after clean_options emptied them
    clean_options.load({SECTION: {"batch_sise": 2}})
    with pytest.raises(ValueError, match="batch_sise"):
        clean_options.validate()


def test_online_factory_needs_its_options(clean_options):
    from primus.backends.diffusion.diffusers.data.register import build_online

    with pytest.raises(ValueError, match="reader"):
        build_online(config={})


# ---------------------------------------------------------------------------------------------- review fixes
GOLDEN_SHAPES = [(8, 8, 1)] * 5 + [(8, 16, 1)] * 4 + [(16, 8, 5)] * 3


def test_golden_order():
    """Pins the data order of seed 7 (numpy PCG64 permutations): a change of the shuffle, the bucket order or the
    round logic shows here, because it would silently change every run's data order and break resumes."""
    p = plan_of(GOLDEN_SHAPES, seed=7)
    assert batches(p, 0, 1) == [[4, 1], [2, 3], [7, 6], [5, 8], [11, 10]]
    assert batches(p, 1, 1) == [[7, 8], [3, 1], [6, 5], [0, 2], [11, 10]]
    assert batches(p, 0, 2) == [[4, 1], [2, 3], [7, 6], [5, 8]]
    assert batches(p, 1, 2) == [[7, 8], [6, 5], [0, 2], [3, 1]]
    nosync = plan_of(GOLDEN_SHAPES, seed=7, sync_shapes=False)
    assert batches(nosync, 1, 2) == [[7, 8], [3, 1], [6, 5], [0, 2]]
    carry = plan_of(GOLDEN_SHAPES, seed=7, carry_leftovers=True)
    assert batches(carry, 1, 2) == [[7, 8], [6, 5], [11, 10], [9, 11], [0, 0], [2, 3]]


def test_plan_arrays_are_compact():
    p = plan_of(MIXED * 50, seed=1)
    plan = p.epoch(0, 2)
    assert not isinstance(plan.samples, list) and len(plan.samples) <= len(MIXED) * 50
    assert plan.batch(0) == plan.samples[plan.starts[0] : plan.starts[0] + plan.lens[0]].tolist()


def test_skip_equals_reading(ds):
    s = src(ds, 1, 2, prefetch=2)
    n_epoch = len(s)
    full = ids(take(src(ds, 1, 2, prefetch=0), 3 * n_epoch))
    for n in (0, 1, n_epoch - 1, n_epoch, n_epoch + 3, 2 * n_epoch + 1):
        s = src(ds, 1, 2, prefetch=2)
        it = iter(s)
        take(it, 2)
        assert s.skip(n) == n  # closes the running iterator and moves past n unread batches
        with pytest.raises(StopIteration):
            next(it)
        assert ids(take(iter(s), 3)) == full[2 + n : 5 + n]
        assert s.state_dict()["position"] == (5 + n) % n_epoch


def test_skip_stops_at_the_epochs_limit(ds):
    s = src(ds, epochs=2, prefetch=0)
    n = len(s)
    assert s.skip(5 * n) == 2 * n
    assert list(s) == []


def test_fingerprint_refuses_another_dataset(ds, tmp_path):
    same_size = write_dataset(tmp_path, [(16, 16, 5)] * len(MIXED))
    a, b = src(ds), LatentsSource(same_size, cfg())
    assert a.fingerprint != b.fingerprint and a.state_dict()["num_samples"] == b.state_dict()["num_samples"]
    with pytest.raises(ValueError, match="fingerprint"):
        b.load_state_dict(a.state_dict())
    src(ds).load_state_dict(a.state_dict())  # the same dataset loads


def test_index_is_compact_and_keeps_no_prompts(ds):
    idx = src(ds).index
    assert idx.shape_ids.dtype == "int32" and idx.names.dtype.kind == "S"
    assert not any(hasattr(idx, k) for k in ("prompts", "items", "files"))
    assert idx.path(0).endswith(".meta") and "x" in idx.path(0).split("/")[-2]


def test_carry_leftovers_and_drop_report():
    shapes = [(8, 8, 1)] * 14 + [(8, 16, 1)] * 9 + [(16, 8, 5)] * 3  # unit = batch 2 x dp 2 = 4 samples
    plain = plan_of(shapes, seed=1)
    st = {b["shape"]: b for b in plain.epoch(0, 2).stats}
    assert [(st[k]["samples"], st[k]["used"], st[k]["dropped"]) for k in sorted(st)] == [
        (14, 12, 2), (9, 8, 1), (3, 0, 3)
    ]  # fmt: skip
    assert plain.epoch(0, 2).excluded == [(16, 8, 5)] and plain.epoch(0, 2).dropped == 6
    carry = plan_of(shapes, seed=1, carry_leftovers=True)
    used = {k: 0 for k in st}
    for e in range(4):
        for b in carry.epoch(e, 2).stats:
            used[b["shape"]] += b["used"]
            assert b["dropped"] == 0
    assert used == {
        k: 4 * st[k]["samples"] // 4 * 4 for k in st
    }  # floor(E*n/u)*u over E epochs: nothing is lost
    assert used[(16, 8, 5)] == 12 and plain.epoch(1, 2).excluded == [(16, 8, 5)]
    assert (
        carry.epoch(0, 2).excluded == [(16, 8, 5)] and carry.epoch(1, 2).excluded == []
    )  # its leftover arrives
    with pytest.raises(ValueError, match="drop_last"):
        plan_of(shapes, carry_leftovers=True, drop_last=False)


def test_dropped_counts_are_logged_and_in_state(ds, caplog):
    s = src(ds, 0, 2, prefetch=0)
    with caplog.at_level("WARNING"):
        take(s, 1)
    assert "not used" in caplog.text and "data epoch 0" in caplog.text
    st = s.state_dict()
    assert st["dropped_samples"] == s.stats()["dropped"] > 0 and isinstance(st["excluded_shapes"], list)


def test_carry_state_resume_is_exact(ds):
    n = len(src(ds, 0, 2, carry_leftovers=True, prefetch=0))
    full = ids(take(src(ds, 0, 2, carry_leftovers=True, prefetch=2), 3 * n))
    first = src(ds, 0, 2, carry_leftovers=True, prefetch=2)
    head = ids(take(first, n + 1))
    again = src(ds, 0, 2, carry_leftovers=True, prefetch=2)
    again.load_state_dict(first.state_dict())
    assert head + ids(take(again, 2 * n - 1)) == full


def test_dp_size_change_is_refused_with_sync_and_remapped_without(ds):
    big = src(ds, 0, 4, sync_shapes=False, prefetch=0)
    with pytest.raises(ValueError, match="dp_size"):
        src(ds, 0, 2).load_state_dict(src(ds, 0, 4).state_dict())
    old = [src(ds, r, 2, sync_shapes=False, prefetch=0) for r in range(2)]
    taken = [take(o, 4) for o in old]  # 8 batches of the global plan consumed (4 per rank)
    states = [o.state_dict() for o in old]
    new = src(ds, 1, 4, sync_shapes=False, prefetch=0)
    new.load_state_dict(states[0])  # offset 8 = 2 steps of 4 ranks
    assert (new.epoch, new.position) == (0, 2)
    glob = batches(old[0].plan, 0, 1)  # the global batch order does not depend on dp_size
    assert sample_ids(next(iter(new))) == glob[2 * 4 + 1] and len(taken) == 2
    odd = src(ds, 0, 4, sync_shapes=False, prefetch=0)
    with pytest.raises(ValueError, match="remap"):
        odd.load_state_dict({**states[0], "position": 3})  # 6 consumed batches do not divide by 4
    assert big.dp_size == 4


def test_shape_mismatch_between_index_and_file(tmp_path):
    root = write_dataset(tmp_path, [(32, 32, 5)] * 4)
    victim = next((tmp_path / "32x32").iterdir())
    torch.save({"video_latents": torch.zeros(1, 4, 2, 5, 5), "text_embeddings": torch.zeros(1, 6, 8)}, victim)
    s = LatentsSource(root, cfg(shuffle=False, prefetch=0, batch_size=4, read_retries=3))
    with pytest.raises(
        ValueError, match="do not match the indexed shape"
    ):  # not retried, not a DataReadError
        next(iter(s))


def test_deterministic_errors_are_not_retried(ds, monkeypatch):
    import pickle

    calls = {"n": 0}

    def refuse(path):
        calls["n"] += 1
        raise pickle.UnpicklingError("weights_only refused")

    monkeypatch.setattr(latents_mod, "load_sample", refuse)
    with pytest.raises(pickle.UnpicklingError):
        next(iter(src(ds, read_retries=5, read_threads=1, prefetch=0)))
    assert calls["n"] == 1


@pytest.mark.parametrize("prefetch", [0, 2])
def test_read_error_is_raised_again_and_never_hangs(ds, monkeypatch, prefetch):
    def broken(path):
        raise OSError("stale file handle")

    monkeypatch.setattr(latents_mod, "load_sample", broken)
    it = iter(src(ds, read_retries=1, prefetch=prefetch))
    for _ in range(3):
        with pytest.raises(DataReadError):
            next(it)


def test_read_threads_are_shut_down_on_close(ds):
    import time

    s = src(ds, prefetch=0, read_threads=3)
    it = iter(s)
    next(it)
    pool = it.pool
    s.close()
    assert pool._closed
    for t in pool._threads:
        t.join(2)
        assert not t.is_alive()
    assert all(t.daemon for t in pool._threads)  # a hung read could never block interpreter exit
    time.sleep(0)


def test_text_len(ds):
    s = LatentsSource(ds, DataConfig(batch_size=2, read_retries=0, prefetch=0))  # text_len 0: first sample's
    assert s.text_len == 6
    wide = next(iter(src(ds, text_len=9, prefetch=0)))
    assert (
        wide["conditioning"]["text_embeds"].shape[1] == 9
        and wide["conditioning"]["text_mask"].sum(1).max() <= 6
    )
    with pytest.raises(ValueError, match="text_len"):
        next(iter(src(ds, text_len=4, prefetch=0)))


class _QwenStyleAdapter:
    def adapt(self, batch):
        assert (
            batch["prompt_embeds"] is batch["text_embeds"]
            and batch["prompt_embeds_mask"] is batch["text_mask"]
        )
        return batch["latents"].float(), {
            "encoder_hidden_states": batch["prompt_embeds"],
            "encoder_hidden_states_mask": batch["prompt_embeds_mask"],
        }


def test_adapter_sees_qwen_aliases(ds):
    b = next(iter(LatentsSource(ds, cfg(prefetch=0), adapter=_QwenStyleAdapter())))
    assert set(b["conditioning"]) == {"encoder_hidden_states", "encoder_hidden_states_mask"}


def test_adapter_errors_are_not_swallowed_and_normalize_option():
    from primus.backends.diffusion.diffusers.data.latents import resolve_adapter

    class Broken:
        def conditioning_adapter(self):
            return self.missing_attribute  # a bug inside the factory

    with pytest.raises(AttributeError, match="missing_attribute"):
        resolve_adapter(Broken(), "auto")

    class Norm:
        def conditioning_adapter(self, normalize_latents=False):
            return ("adapter", normalize_latents)

    assert resolve_adapter(Norm(), "auto") == ("adapter", False)
    assert resolve_adapter(Norm(), "auto", normalize_latents=True) == ("adapter", True)
    with pytest.raises(ValueError, match="normalize_latents"):
        resolve_adapter(_Model(), "auto", normalize_latents=True)

    class NotImpl:
        def conditioning_adapter(self):
            raise NotImplementedError

    assert resolve_adapter(NotImpl(), "auto") is None
    with pytest.raises(ValueError):
        resolve_adapter(NotImpl(), "model")


def test_new_option_validation(clean_options):
    for bad in (
        {"carry_leftovers": True, "drop_last": False},
        {"text_encoder_device": "gpu"},
        {"text_len": -1},
    ):
        with pytest.raises(ValueError):
            DataConfig(**bad)
    c = DataConfig()
    assert (c.read_retries, c.retry_backoff_s, c.retry_backoff_max_s, c.carry_leftovers) == (
        6,
        1.0,
        30.0,
        False,
    )


# ---------------------------------------------------------------------------------------------- online (review)
def test_online_text_mask_is_the_attention_mask_not_nonzero_rows():
    b = next(iter(online(prefetch=0)))
    emb, mask = b["conditioning"]["text_embeds"], b["conditioning"]["text_mask"]
    assert bool(emb.ne(0).all()) and not bool(mask.all())  # the encoder pads with 0.5: every row is non-zero


def test_online_refuses_an_encoder_without_a_mask():
    class Bare:
        def encode(self, prompts):
            return torch.ones(len(prompts), 3, 4)

    s = OnlineEncodingSource(FakeReader(MIXED), FakeVae(), Bare(), cfg(prefetch=0))
    with pytest.raises(ValueError, match="attention_mask"):
        next(iter(s))


def test_online_vae_gets_a_dedicated_generator_and_resumes_exactly():
    torch.manual_seed(123)
    before = torch.get_rng_state()
    s = online(prefetch=2)
    full = [b["latents"] for b in take(s, 6)]
    assert torch.equal(torch.get_rng_state(), before)  # the global RNG was never touched
    first = online(prefetch=2)
    head = [b["latents"] for b in take(first, 3)]
    r = online(prefetch=2)
    r.load_state_dict(first.state_dict())
    rest = [b["latents"] for b in take(r, 3)]
    assert all(torch.equal(a, b) for a, b in zip(head + rest, full))  # even the sampled values match
    assert not torch.equal(full[0], full[1])


def test_online_text_encoder_on_cpu_option():
    s = OnlineEncodingSource(
        FakeReader(MIXED), FakeVae(), FakeText(), cfg(prefetch=0, text_encoder_device="cpu")
    )
    assert next(iter(s))["conditioning"]["text_embeds"].shape == (2, 5, 4)


def test_megatron_route_is_not_shipped():
    from primus.backends.diffusion.diffusers.data import online as online_mod

    assert not hasattr(online_mod, "from_megatron")


# --------------------------------------------------------------------------------------------- close and threads
def _prefetch_threads():
    import threading

    return [
        t
        for t in threading.enumerate()
        if t.name in ("diffusers-data-prefetch",) or t.name.startswith("diffusers-data-read")
    ]


def test_close_with_pending_prefetch_joins_every_thread(ds):
    before = set(_prefetch_threads())  # other tests may have left threads behind
    s = src(ds, prefetch=4, read_threads=3)
    it = iter(s)
    next(it)  # the prefetch thread is now ahead, with batches queued and reads in flight
    mine = set(_prefetch_threads()) - before
    assert mine
    s.close()
    assert not [t for t in mine if t.is_alive()]
    assert s.position == 1  # the state is kept
    assert next(iter(s)) is not None  # a new iterator works after close


def test_stop_gives_up_on_a_hung_read_after_the_timeout(ds, monkeypatch, caplog):
    import threading

    release = threading.Event()
    s = src(ds, prefetch=2)
    monkeypatch.setattr(s, "_build", lambda idx: release.wait() or {})
    s.close()
    it = iter(s)
    time.sleep(0.2)  # the prefetch thread is stuck inside _build
    t0 = time.monotonic()
    assert s._stream.stop(timeout=0.3) is False  # a thread is left behind
    assert time.monotonic() - t0 < 2.0  # bounded, not a hang
    assert "data threads still running" in caplog.text
    release.set()
    s.close()
    del it
