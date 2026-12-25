###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-step census records (SF-2): allowed reads per step, step tags, the train-end bucket, the save attribution, the
per-rank file and the run_summary block.

The numbers asserted for a flush, a save and the train end are the ones the GPU census gate compares against; they
are counts of calls on the real loop with ``count_cpu=True`` (every tensor counts, so a CPU run exercises the same call
sites as a GPU one).
"""

import json
import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.resilience.spike import (  # noqa: E402
    LossSpikeGuard,
)
from primus.backends.diffusion.diffusers.sync_free import SyncCensus  # noqa: E402
from primus.backends.diffusion.diffusers.sync_free.census import (  # noqa: E402
    GATE_EXCLUDED_TAGS,
    boundary,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_loop,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_loop_sync_free import (  # noqa: E402
    _spiky,
    engine,
)
from tests.unit_tests.backends.diffusion.diffusers.sync_free.test_pipeline import (  # noqa: E402
    LagEvents,
)


def run(steps, tmp_path=None, *, sync_free=True, save_steps=0, interval=1, final_save=False, ext=None, **kw):
    ext = ext or ExtensionPoints()
    sf = build_loop(
        steps,
        ext=ext,
        out=tmp_path,
        save_steps=save_steps,
        engine=engine(sync_free, ext),
        sync_free=sync_free,
        metrics_interval=interval,
        lagged_event=LagEvents() if sync_free else None,
        final_save=final_save,
        **kw,
    )
    with SyncCensus(count_cpu=True) as census:
        sf.census = census
        sf.run(resume=False)
    return sf, census


# ------------------------------------------------------------------ record content
def test_per_step_allowed_reads_and_tags_are_recorded_and_the_train_end_is_its_own_bucket():
    _, c = run(6)
    assert (
        sorted(k for k in c.per_step if isinstance(k, int)) == [1, 2, 3, 4, 5, 6]
        and "train_end" in c.per_step
    )
    # every allowed read is in some bucket: the buckets add up to the totals
    for label, n in c.allowed.items():
        assert sum(b.get(label, 0) for b in c.per_step_allowed.values()) == n
    # a lagged-metrics read tags its bucket as a flush; a bucket with no allowed read carries no tag
    flushed = [k for k, b in c.per_step_allowed.items() if b.get("lagged_metrics")]
    assert flushed and all("flush" in c.tags[k] for k in flushed)
    assert all(not c.tags[k] for k, b in c.per_step_allowed.items() if not b and k != "train_end")
    assert c.tags["train_end"][-1] == "train_end"
    # the last step's bucket holds only its own lag-one read; the flush of the last window is the train end's
    assert c.per_step_allowed[6] == {"lagged_metrics": 1}
    assert c.per_step_allowed["train_end"] == {"lagged_metrics": 1, "engine_counters": 1}


def test_allowed_reads_per_flush_per_save_and_at_the_train_end_are_pinned(tmp_path):
    """The numbers the GPU census compares against (log interval 1, GA 1, one rank): one ``lagged_metrics`` read per window, a save
    adds the ``engine_counters`` read, the train end flushes what is pending."""
    _, c = run(8, tmp_path, save_steps=4, final_save=True)
    assert c.per_step_allowed[2] == {
        "lagged_metrics": 1
    }  # a plain step: the lag-one read of the previous window
    assert c.per_step_allowed[4] == {"lagged_metrics": 2, "engine_counters": 1}  # save: flush + counters
    assert c.per_step_allowed[8] == {"lagged_metrics": 2, "engine_counters": 1}
    assert c.per_step_allowed["train_end"] == {}  # the save at step 8 already flushed everything
    assert c.tags[4] == ["flush", "save"] and c.tags[8] == ["flush", "save"] and c.tags[5] == []
    _, c10 = run(30, interval=10)
    reads = {k: b["lagged_metrics"] for k, b in c10.per_step_allowed.items() if "lagged_metrics" in b}
    assert (
        sum(reads.values()) == 3 == c10.allowed["lagged_metrics"]
    )  # one read per 10-step window, none per step


def test_a_save_without_a_flush_boundary_is_tagged_save_in_the_sync_loop_too(tmp_path):
    _, c = run(6, tmp_path, sync_free=False, save_steps=3)
    assert "save" in c.tags[3] and "save" in c.tags[6] and "save" not in c.tags[4]


# ------------------------------------------------------------------ the attribution fix
def test_the_reads_of_a_periodic_save_land_in_the_save_bucket_not_the_next_step(tmp_path):
    _, c = run(8, tmp_path, save_steps=4)
    assert c.per_step_allowed[4].get("engine_counters") == 1 and "save" in c.tags[4]
    assert "engine_counters" not in c.per_step_allowed[5] and "save" not in c.tags[5]
    # the steady-state gate with the tags excluded does not see the save at all
    assert c.steady_state(skip=2, exclude_tags=GATE_EXCLUDED_TAGS) == 0


def test_the_last_steps_save_closes_the_last_steps_bucket(tmp_path):
    _, c = run(8, tmp_path, save_steps=4, final_save=True)
    assert [k for k in c.per_step if isinstance(k, int)][-1] == 8 and "save" in c.tags[8]
    assert c.per_step_allowed["train_end"] == {}  # the final save is a no-op after the step-8 save


def test_a_violation_in_a_save_is_in_the_save_bucket_and_not_a_steady_step(tmp_path, monkeypatch):
    def census(out, noisy):
        ext = ExtensionPoints()
        loop = build_loop(
            6, ext=ext, out=out, save_steps=3, engine=engine(True, ext), sync_free=True,
            lagged_event=LagEvents(),
        )  # fmt: skip
        real_save = loop.engine.save_checkpoint

        def noisy_save(*a, **k):
            torch.ones(1).item()  # a read the save makes outside any boundary
            return real_save(*a, **k)

        if noisy:
            loop.engine.save_checkpoint = noisy_save
        with SyncCensus(count_cpu=True) as c:
            loop.census = c
            loop.run(resume=False)
        return c

    # The control run has no stray read. On a GPU the save adds a sync of its own (torch's checkpoint writer), so the
    # stray read is compared with what the same save counts without it.
    base = census(tmp_path / "a", noisy=False)
    c = census(tmp_path / "b", noisy=True)
    for s in (3, 6):
        base_s = base.per_step.get(s, {})
        assert c.per_step[s] == {**base_s, "item": base_s.get("item", 0) + 1}
    assert c.per_step.get(4, {}) == {} and c.per_step.get(7, {}) == {}
    # without the tags both saves (steps 3 and 6) would be steady-state violations
    assert c.steady_state(skip=2) == base.steady_state(skip=2) + 2
    assert c.steady_state(skip=2, exclude_tags=GATE_EXCLUDED_TAGS) == 0


# ------------------------------------------------------------------ the gate number
def test_the_gate_skips_two_steps_and_the_train_end_and_leaves_tagged_steps_out():
    c = SyncCensus(count_cpu=True)
    for step, n in ((1, 5), (2, 4), (3, 0), (4, 0)):
        c.violations["item"] += n
        c.mark_step(step)
    c.violations["item"] += 7
    c.mark_train_end()  # a violation after the last step is the train end's, never a step's
    assert c.steady_state(skip=1) == 4 and c.steady_state(skip=2) == 0 and c.steady_state(skip=0) == 9
    c.violations["item"] += 1
    c.tag("save")
    c.mark_step(5)
    c.violations["item"] += 1
    c.mark_step(6)
    assert c.steady_state(skip=2) == 2 and c.steady_state(skip=2, exclude_tags=("save",)) == 1


def test_unknown_tags_are_refused():
    with pytest.raises(ValueError, match="unknown census tag"):
        SyncCensus().tag("flushh")


def test_a_boundary_label_tags_the_bucket_it_is_entered_in():
    c = SyncCensus()
    with c:
        with boundary("lagged_metrics"):
            pass
        with boundary("engine_counters"):
            pass
    c.mark_step(1)
    assert c.tags[1] == ["flush"]


def test_a_step_replayed_after_a_rollback_accumulates_and_is_tagged(tmp_path):
    seen = []

    def make(i):
        seen.append(i)
        return _spiky(6)(i)

    ext = ExtensionPoints()
    ext.add_step_guard(LossSpikeGuard(factor=4.0, action="rollback", min_steps=3))
    ext.step_guards[0].needs_loss = True
    sf = build_loop(
        10, ext=ext, make=make, out=tmp_path, save_steps=4, engine=engine(True, ext), sync_free=True,
        lagged_event=LagEvents(),
    )  # fmt: skip
    with SyncCensus(count_cpu=True) as c:
        sf.census = c
        sf.run(resume=False)
    assert sf.rollbacks == 1
    assert any("rollback" in t for t in c.tags.values())
    assert c.steady_state(skip=2, exclude_tags=GATE_EXCLUDED_TAGS) == 0


def test_the_eval_boundary_tags_the_bucket():
    sf, _ = run(2)
    with SyncCensus(count_cpu=True) as c:
        sf.census = c
        sf.lagged = sf._make_lagged()
        sf.flush_lagged_metrics(include_current=True)
    c.mark_step(1)
    assert "eval" in c.tags[1] and "flush" in c.tags[1]


# ------------------------------------------------------------------ the record
def test_the_per_rank_record_schema(tmp_path):
    _, c = run(6, tmp_path, save_steps=3)
    rec = c.to_dict(rank=2, world=8)
    assert set(rec) == {
        "schema", "rank", "world", "mode", "per_step", "per_step_allowed", "tags", "violations", "allowed",
        "steady_state_skip2", "steady_state_skip2_excl_tags",
    }  # fmt: skip
    assert (rec["schema"], rec["rank"], rec["world"], rec["mode"]) == (1, 2, 8, "count")
    assert (
        set(rec["per_step"])
        == set(rec["per_step_allowed"])
        == set(rec["tags"])
        == {str(i) for i in range(1, 7)} | {"train_end"}
    )
    assert rec["steady_state_skip2"] == c.steady_state(skip=2) and rec["steady_state_skip2_excl_tags"] == 0
    path = c.write(str(tmp_path / "out"), rank=2, world=8)
    assert path.endswith("sync_census_rank2.json") and json.load(open(path)) == json.loads(json.dumps(rec))


def test_the_trainer_writes_the_record_on_every_rank_and_on_an_exception(tmp_path):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    class Boom(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            if step == 3:
                raise RuntimeError("boom")

    ext = ExtensionPoints()
    ext.add_step_callback(Boom())
    sf = build_loop(
        6, ext=ext, out=tmp_path, engine=engine(True, ext), sync_free=True, lagged_event=LagEvents()
    )
    with SyncCensus(count_cpu=True) as c:
        sf.census = c
        with pytest.raises(RuntimeError, match="boom"):
            sf.run(resume=False)
        DiffusersTrainer._write_census(types.SimpleNamespace(loop=sf), c)
    rec = json.load(open(tmp_path / "sync_census_rank0.json"))
    assert (
        "train_end" in rec["per_step"] and "2" in rec["per_step"]
    )  # best effort: what was recorded is there


def test_a_run_without_output_dir_writes_nothing_and_does_not_raise():
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    DiffusersTrainer._write_census(
        types.SimpleNamespace(loop=types.SimpleNamespace(output_dir=None)), SyncCensus()
    )


def test_run_summary_carries_rank0_numbers_and_the_per_rank_file_names(tmp_path):
    from primus.backends.diffusion.diffusers.metrics.summary import RunSummaryCallback

    sf, c = run(6, tmp_path)
    cb = RunSummaryCallback(None, rank=lambda: 0, world=lambda: 8)
    block = cb._sync_census(types.SimpleNamespace(census=c))
    assert (
        block["world"] == 8
        and block["mode"] == "count"
        and block["rank0"]["steady_state_skip2_excl_tags"] == 0
    )
    assert block["files"] == [f"sync_census_rank{r}.json" for r in range(8)]
    assert block["rank0"]["allowed"]["lagged_metrics"] == c.allowed["lagged_metrics"]
    assert cb._sync_census(types.SimpleNamespace(census=None)) is None


def test_the_record_gate_numbers_are_skip2_with_and_without_tagged_steps():
    c = SyncCensus(count_cpu=True)
    for step, n, tag in ((1, 8, None), (2, 4, None), (3, 2, None), (4, 1, "save"), (5, 0, None)):
        c.violations["item"] += n
        if tag:
            c.tag(tag)
        c.mark_step(step)
    c.violations["item"] += 5
    c.mark_train_end()
    rec = c.to_dict()
    assert rec["steady_state_skip2"] == 3  # steps 3, 4, 5; not steps 1 and 2, not the train end
    assert rec["steady_state_skip2_excl_tags"] == 2  # without the save step


def test_a_violation_in_a_flush_bucket_is_a_violation_the_gate_counts():
    """B.5: steady steps exclude save / eval / rollback buckets and the train end, not flush buckets."""
    assert set(GATE_EXCLUDED_TAGS) == {"save", "eval", "rollback"}
    c = SyncCensus(count_cpu=True)
    for step in (1, 2, 3):
        c.mark_step(step)
    with c:
        with boundary("lagged_metrics"):  # tags the bucket as a flush
            pass
        c.violations["item"] += 1
        c.mark_step(4)
    assert c.tags[4] == ["flush"] and c.to_dict()["steady_state_skip2_excl_tags"] == 1
