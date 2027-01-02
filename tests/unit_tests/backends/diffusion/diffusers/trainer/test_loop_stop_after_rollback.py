###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A run that ends right after a rollback (a stop, or the end of the data) saves the state it ends in: the directory of
the rollback target is written again with the data position that already skips the dropped window, so a resume does
not replay the batches that caused the rollback (CPU, tiny Wan).

The new state is written beside the old directory, into ``step_N.resave``, and swapped in when complete, so the old
``step_N`` stays the newest complete checkpoint until then: a crash at any point leaves one complete checkpoint to
resume (the tests inject the crash with ``keep_last_n: 1``, where the old ``step_N`` is the only one, and with
``keep_last_n: 0`` where it is the run's first)."""

import os
import shutil
import time

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.engine import DiffusersEngine  # noqa: E402
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    ExtensionPoints,
)
from primus.backends.diffusion.diffusers.resilience import retention  # noqa: E402
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
)
from primus.backends.diffusion.diffusers.trainer.loop import (  # noqa: E402
    latest_checkpoint,
)
from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (  # noqa: E402
    build_engine,
    make_batch,
)


class SkippingSource(CallableSource):
    """A source that repositions without reading the skipped batches (the real data sources do)."""

    def skip(self, n):
        self.index += n
        return n


class RollbackThen:
    """Answers "rollback" the first time step ``at`` is asked, and ``then`` every time after that (the loop is back at
    the checkpoint step by then)."""

    def __init__(self, then=None, at=5):
        self.then, self.at, self.asked = then, at, 0

    def check(self, trainer, step, loss):
        if step != self.at:
            return None
        self.asked += 1
        return "rollback" if self.asked == 1 else self.then


class Crash(BaseException):
    """The process dies here: nothing in the loop or the engine catches it."""


def _loop(out, ext, data, steps=8, keep=0):
    return TrainerLoop(
        build_engine(ext),
        FlowMatchingObjective(),
        data,
        steps=steps,
        save_steps=2,
        output_dir=str(out),
        seed=7,
        extension_points=ext,
        keep_last_n=keep,
    )


def _resumed_position(out, keep=0):
    """The data position a relaunch starts from."""
    data = SkippingSource(make_batch)
    loop = _loop(out, ExtensionPoints(), data, keep=keep)
    assert loop.resume()
    return loop.step, data.index


def test_a_stop_right_after_a_rollback_saves_the_position_past_the_dropped_window(tmp_path):
    ext = ExtensionPoints()
    ext.add_step_guard(RollbackThen("stop"))
    data = SkippingSource(make_batch)
    loop = _loop(tmp_path, ext, data)
    loop.run(resume=False)
    assert loop.stopped and loop.rollbacks == 1 and loop.step == 4
    assert data.index == 5  # the window (the batch of step 5, the spike's) was skipped
    assert (tmp_path / "step_4" / "COMPLETE").exists() and not (tmp_path / "step_4" / "COMPLETE.tmp").exists()
    # a relaunch resumes past the window; the checkpoint held index 4 before, the batch that caused the rollback
    assert _resumed_position(tmp_path) == (4, 5)


def test_the_end_of_the_data_right_after_a_rollback_saves_the_position_too(tmp_path):
    """The window reaches the end of the data: the run ends at the checkpoint step, and a resume must not train the
    batch again."""
    ext = ExtensionPoints()
    ext.add_step_guard(RollbackThen())
    data = SkippingSource(make_batch, length=5)
    loop = _loop(tmp_path, ext, data)
    loop.run(resume=False)
    assert not loop.stopped and loop.rollbacks == 1 and loop.step == 4 and data.index == 5
    assert _resumed_position(tmp_path) == (4, 5)


def test_a_finished_run_relaunched_does_not_rewrite_its_last_checkpoint(tmp_path):
    """The rewrite is only for a checkpoint that a rollback made stale: a resume from the last step saves nothing, and
    a run that ends at a step it saved (no rollback) does not save it twice."""
    loop = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=4)
    loop.run(resume=False)
    marker = tmp_path / "step_4" / "COMPLETE"
    before = os.stat(marker).st_mtime_ns
    again = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=4)
    again.run(resume=True)
    assert again.step == 4 and os.stat(marker).st_mtime_ns == before


# ------------------------------------------------------------------------------------------------ crash safety
def _run_to_the_stop(out, keep, at=5):
    """Rollback at step ``at``, then a stop: the run ends at the rollback target and writes its final checkpoint."""
    ext = ExtensionPoints()
    ext.add_step_guard(RollbackThen("stop", at=at))
    loop = _loop(out, ext, SkippingSource(make_batch), keep=keep)
    loop.run(resume=False)
    return loop


def _crash_in_the_second_write_of(monkeypatch, step):
    """The second ``COMPLETE`` marker written for ``step_<step>`` (or ``step_<step>.resave``) never comes: the process
    dies after the files of the new state are written, before the marker is."""
    real, seen = DiffusersEngine._mark_complete, []

    def mark(self, path, step_, group=None):
        if os.path.basename(path).split(".")[0] == f"step_{step}":
            seen.append(path)
            if len(seen) > 1:
                raise Crash(path)
        return real(self, path, step_, group)

    monkeypatch.setattr(DiffusersEngine, "_mark_complete", mark)


def _listing(out):
    return sorted(n for n in os.listdir(out) if n.startswith("step_"))


@pytest.mark.parametrize("keep", [1, 0])
def test_a_crash_while_the_re_save_is_written_leaves_the_old_checkpoint_to_resume(
    tmp_path, monkeypatch, keep
):
    """Before the swap the old directory is the newest complete checkpoint, so a crash in the write costs what it costs
    today (the window is replayed), not the run: with ``keep_last_n: 1`` the old ``step_4`` is the only checkpoint.
    """
    _crash_in_the_second_write_of(monkeypatch, 4)
    with pytest.raises(Crash):
        _run_to_the_stop(tmp_path, keep)
    assert (tmp_path / "step_4" / "COMPLETE").exists()
    assert latest_checkpoint(str(tmp_path)) == str(tmp_path / "step_4")
    assert _resumed_position(tmp_path, keep) == (4, 4)  # the old state: the replay of the window the base has
    assert not (tmp_path / "step_4.resave").exists()  # the next start removed the half-written directory


def test_the_old_checkpoint_stays_the_newest_complete_one_while_the_re_save_is_written(tmp_path, monkeypatch):
    real, seen = DiffusersEngine._mark_complete, []

    def mark(self, path, step, group=None):
        if path.endswith(".resave") or os.path.basename(path) == "step_4":
            seen.append((os.path.basename(path), latest_checkpoint(str(tmp_path))))
        return real(self, path, step, group)

    monkeypatch.setattr(DiffusersEngine, "_mark_complete", mark)
    _run_to_the_stop(tmp_path, keep=1)
    # step 2 and 4 are written by the run; the second write of step 4 happens while the old step_4 is the newest
    assert seen[-1][0] == "step_4.resave" and seen[-1][1] == str(tmp_path / "step_4")
    assert _listing(tmp_path) == ["step_4"]


def test_a_crash_between_the_two_renames_is_finished_at_the_next_start(tmp_path, monkeypatch):
    real = os.rename

    def rename(src, dst, *a, **k):
        if str(src).endswith(".resave"):  # the second rename: the old directory is already aside
            raise Crash(src)
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(Crash):
        _run_to_the_stop(tmp_path, keep=1)
    monkeypatch.undo()
    assert _listing(tmp_path) == [
        "step_4.deleting",
        "step_4.resave",
    ]  # no step_4: nothing matches the loaders
    assert latest_checkpoint(str(tmp_path)) is None
    assert _resumed_position(tmp_path, keep=1) == (4, 5)  # the new state: the start put it in place
    assert _listing(tmp_path) == ["step_4"]


def test_a_crash_after_the_renames_before_the_removal_leaves_the_new_checkpoint(tmp_path, monkeypatch):
    real = shutil.rmtree

    def rmtree(path, *a, **k):
        if os.path.basename(str(path)) == "step_4.deleting" and os.path.isdir(path):
            raise Crash(path)
        return real(path, *a, **k)

    monkeypatch.setattr(retention.shutil, "rmtree", rmtree)
    with pytest.raises(Crash):
        _run_to_the_stop(tmp_path, keep=1)
    monkeypatch.undo()
    assert _listing(tmp_path) == ["step_4", "step_4.deleting"]
    assert latest_checkpoint(str(tmp_path)) == str(tmp_path / "step_4")
    assert _resumed_position(tmp_path, keep=1) == (4, 5)  # the new state
    assert _listing(tmp_path) == ["step_4"]  # the start removed the old copy


def test_a_crash_in_the_re_save_of_the_first_checkpoint_leaves_it(tmp_path, monkeypatch):
    """Rollback at step 3 to ``step_2``, the run's first checkpoint, with every checkpoint kept: the re-save of it is
    the only complete one until the swap."""
    assert _resumed_position_after_run(tmp_path / "plain", 0) == (2, 3)  # without a crash: the new state
    _crash_in_the_second_write_of(monkeypatch, 2)
    with pytest.raises(Crash):
        _run_to_the_stop(tmp_path / "crash", 0, at=3)
    assert _resumed_position(tmp_path / "crash") == (2, 2)  # the old state, the replay the base has


def _resumed_position_after_run(out, keep):
    _run_to_the_stop(out, keep, at=3)
    return _resumed_position(out, keep)


def test_a_re_save_with_async_saves_is_swapped_in_once_it_is_complete(tmp_path, monkeypatch):
    """The write is staged and finishes in the background: ``step_4`` is replaced only after ``wait_for_saves``."""
    import torch.distributed.checkpoint as dcp

    targets, real = [], dcp.async_save

    def async_save(state, *, checkpoint_id=None, **kwargs):
        targets.append(os.path.basename(checkpoint_id))
        return real(state, checkpoint_id=checkpoint_id, **kwargs)

    monkeypatch.setattr(dcp, "async_save", async_save)
    ext = ExtensionPoints()
    ext.add_step_guard(RollbackThen("stop"))
    loop = _loop(tmp_path, ext, SkippingSource(make_batch), keep=1)
    loop.engine.async_checkpoint = True
    loop.run(resume=False)
    assert targets[-1] == "step_4.resave"  # the async writer ran for the re-save
    assert _listing(tmp_path) == ["step_4"] and (tmp_path / "step_4" / "COMPLETE").exists()
    assert _resumed_position(tmp_path, keep=1) == (4, 5)


def test_the_checkpoint_hook_of_a_re_save_fires_once_when_the_new_state_is_in_place(tmp_path):
    """``on_checkpoint`` gets ``step_4`` after the swap, not while ``step_4`` still holds the old state."""
    calls = []

    class Hook(BaseStepCallback):
        def on_checkpoint(self, trainer, step, path):
            calls.append((step, os.path.basename(path), _listing(tmp_path)))

    ext = ExtensionPoints()
    ext.add_step_callback(Hook())
    ext.add_step_guard(RollbackThen("stop"))
    _loop(tmp_path, ext, SkippingSource(make_batch), keep=1).run(resume=False)
    assert [c[:2] for c in calls] == [(2, "step_2"), (4, "step_4"), (4, "step_4")]
    assert calls[-1][2] == ["step_4"]  # the re-save's call: no side directory left, the new state in place


def test_a_re_save_that_finishes_leaves_one_directory_and_the_new_state(tmp_path):
    _run_to_the_stop(tmp_path, keep=1)
    assert _listing(tmp_path) == ["step_4"] and (tmp_path / "step_4" / "COMPLETE").exists()
    assert not [n for n in os.listdir(tmp_path) if n.endswith((".resave", ".deleting"))]
    assert _resumed_position(tmp_path, keep=1) == (4, 5)


@pytest.mark.parametrize("async_checkpoint", [False, True])
def test_a_save_into_a_directory_that_holds_one_passes_overwrite_to_the_writer(
    tmp_path, monkeypatch, async_checkpoint
):
    """torch plans to make ``overwrite`` default to False: the engine passes it, so the plan changes nothing here. The
    async save gets the writer too: without one, torch builds a writer from the path alone, without the ``overwrite``
    argument, so it would take torch's default (True today).
    """
    from torch.distributed.checkpoint import FileSystemWriter

    seen = []
    init = FileSystemWriter.__init__

    def record(self, *args, **kwargs):
        seen.append(kwargs.get("overwrite"))
        return init(self, *args, **kwargs)

    monkeypatch.setattr(FileSystemWriter, "__init__", record)
    loop = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=2)
    loop.engine.async_checkpoint = async_checkpoint
    loop.run(resume=False)
    loop.save()  # the same step again: a directory that holds an earlier save
    loop.engine.wait_for_checkpoint()
    assert seen and all(flag is True for flag in seen)


def test_an_async_save_stages_with_the_stager_torch_builds_for_a_save_without_a_writer(tmp_path, monkeypatch):
    """Given a writer, ``dcp.async_save`` stages through it when it is an ``AsyncStager`` (``FileSystemWriter`` is a
    ``BlockingAsyncStager``) and builds nothing. The engine passes the stager torch builds for a call without a writer
    (a blocking copy to CPU memory, no pinned or shared memory): the staging does not depend on whether the writer is
    given. A stager that is passed belongs to the caller, so it is closed when the write ends."""
    from torch.distributed.checkpoint import FileSystemWriter
    from torch.distributed.checkpoint.staging import (
        BlockingAsyncStager,
        DefaultStager,
        StagingOptions,
    )

    built, staged_by_writer, closed, writers = [], [], [], []
    init, stage, close = DefaultStager.__init__, BlockingAsyncStager.stage, DefaultStager.close
    writer_init = FileSystemWriter.__init__

    def record_init(self, config=StagingOptions(), *args, **kwargs):
        built.append(config)
        return init(self, config, *args, **kwargs)

    def record_stage(self, state_dict, *args, **kwargs):
        staged_by_writer.append(type(self).__name__)
        return stage(self, state_dict, *args, **kwargs)

    def record_close(self):
        closed.append(True)
        return close(self)

    def record_writer(self, *args, **kwargs):
        writers.append(self)
        return writer_init(self, *args, **kwargs)

    monkeypatch.setattr(FileSystemWriter, "__init__", record_writer)
    monkeypatch.setattr(DefaultStager, "__init__", record_init)
    monkeypatch.setattr(BlockingAsyncStager, "stage", record_stage)
    monkeypatch.setattr(DefaultStager, "close", record_close)
    loop = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=2)
    loop.engine.async_checkpoint = True
    loop.run(resume=False)
    loop.save()
    loop.engine.wait_for_checkpoint()
    # the close is a done callback of the save's future, which ``Future`` runs after it has woken the waiters
    deadline = time.monotonic() + 10
    while len(closed) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(built) == 2 and all(c == StagingOptions(False, False, False, False) for c in built), built
    assert staged_by_writer == []  # the writer stages nothing: the stager that was passed does
    assert len(closed) == 2  # one per save, each closed when its write ended
    # the writer stages nothing, so its ``stage`` never set ``per_thread_copy_ahead = 0``; the engine sets it (with the
    # default the write thread builds torch's ``_OverlappingCpuLoader`` on a GPU machine, which slows the next step)
    copy_ahead = [w.per_thread_copy_ahead for w in writers]
    assert len(writers) == 2 and copy_ahead == [0, 0], copy_ahead
    assert _resumed_position(tmp_path) == (2, 2)  # the checkpoint the async save wrote loads


def test_an_async_save_is_written_without_torchs_copy_ahead_loader(tmp_path, monkeypatch):
    """The write thread of ``FileSystemWriter`` builds ``_OverlappingCpuLoader`` (a copy-ahead of GPU tensors that
    sorts the items by size and writes the smallest first) when ``per_thread_copy_ahead > 0`` and CUDA is
    available. The state is on the CPU by then, and the next training step, which runs while the small items are
    written, is slowed by that (most likely through contention for the GIL). The writer's own ``stage`` sets the
    copy-ahead to 0; ``dcp.async_save`` does not call it when a stager is passed, so the engine sets it itself.
    Here CUDA is reported available to ``filesystem`` only, so that a CPU run takes the branch a GPU run takes. A
    control save with a copy-ahead of 1 under the same patch must build the loader: without it the test would
    also pass if torch decided in another way whether to build it, and the branch was never reached.
    """
    import types

    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemWriter, filesystem

    built = []

    # stands in for the copy-ahead loader and reads like the serial one
    class Recorder(filesystem._SerialCpuLoader):
        def __init__(self, resolve_fun, stream=None, inflight_threshhold=0):
            built.append(inflight_threshhold)
            super().__init__(resolve_fun)

    class TorchWithCuda:
        cuda = types.SimpleNamespace(is_available=lambda: True)

        def __getattr__(self, name):
            return getattr(torch, name)

    loop = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), steps=2)
    loop.engine.async_checkpoint = True
    loop.run(resume=False)
    monkeypatch.setattr(filesystem, "_OverlappingCpuLoader", Recorder)
    monkeypatch.setattr(filesystem, "torch", TorchWithCuda())
    loop.save()
    loop.engine.wait_for_checkpoint()
    assert built == [], f"the write thread built the copy-ahead loader with a threshold of {built}"
    assert _resumed_position(tmp_path) == (2, 2)
    # control: a writer that keeps a copy-ahead builds the loader under the same patch, so the branch is reached
    control = FileSystemWriter(str(tmp_path / "control"), per_thread_copy_ahead=1)
    dcp.save({"t": torch.zeros(4)}, storage_writer=control)
    assert built == [1], f"the control save did not build the copy-ahead loader: {built}"


# ---------------------------------------------------------------------- the directory protocol on its own
def _make(out, name, complete=True):
    path = out / name
    path.mkdir()
    (path / "payload").write_text(name)
    if complete:
        (path / "COMPLETE").write_text("")
    return path


def test_settle_puts_a_complete_re_save_in_place_when_the_step_directory_is_gone(tmp_path):
    _make(tmp_path, "step_4.resave")
    _make(tmp_path, "step_4.deleting")
    assert retention.settle_resaves(str(tmp_path)) == [str(tmp_path / "step_4")]
    assert (
        sorted(os.listdir(tmp_path)) == ["step_4"]
        and (tmp_path / "step_4" / "payload").read_text() == "step_4.resave"
    )


def test_unsettled_resaves_names_what_settle_puts_in_place_and_changes_nothing(tmp_path):
    """Read only, so a check before the start of a run can count a re-save the crash left as a checkpoint; ascending by
    step number, not by name."""
    _make(tmp_path, "step_10.resave")  # complete, no step_10: unsettled
    _make(tmp_path, "step_9.resave")  # the same, and it comes first by number
    _make(tmp_path, "step_4")
    _make(tmp_path, "step_4.resave")  # step_4 is still there: not unsettled
    _make(tmp_path, "step_6.resave", complete=False)  # a write that did not finish
    before = sorted(os.listdir(tmp_path))
    assert retention.unsettled_resaves(str(tmp_path)) == [
        (9, str(tmp_path / "step_9.resave")),
        (10, str(tmp_path / "step_10.resave")),
    ]
    assert sorted(os.listdir(tmp_path)) == before
    assert retention.settle_resaves(str(tmp_path)) == [str(tmp_path / "step_9"), str(tmp_path / "step_10")]
    assert retention.unsettled_resaves(str(tmp_path)) == []
    assert retention.unsettled_resaves(str(tmp_path / "missing")) == []


def test_settle_keeps_the_name_as_written_so_a_zero_padded_re_save_cannot_collide(tmp_path):
    """``step_04.resave`` next to a complete ``step_4``: the check looks for ``step_04``, so the rename must go to
    ``step_04`` too (it went to ``step_4``, a directory that is there, and failed)."""
    _make(tmp_path, "step_4")
    _make(tmp_path, "step_04.resave")
    assert retention.settle_resaves(str(tmp_path)) == [str(tmp_path / "step_04")]
    assert sorted(os.listdir(tmp_path)) == ["step_04", "step_4"]
    assert (tmp_path / "step_4" / "payload").read_text() == "step_4"


def test_settle_discards_a_re_save_that_did_not_finish(tmp_path):
    _make(tmp_path, "step_4")
    _make(tmp_path, "step_4.resave", complete=False)
    _make(tmp_path, "step_6.resave", complete=False)  # no step_6 either: nothing to put in place
    assert retention.settle_resaves(str(tmp_path)) == []
    assert (
        sorted(os.listdir(tmp_path)) == ["step_4"]
        and (tmp_path / "step_4" / "payload").read_text() == "step_4"
    )


def test_settle_keeps_the_old_directory_when_it_is_still_there(tmp_path):
    """A complete re-save next to an existing ``step_N``: the crash came before the first rename, the old one stays."""
    _make(tmp_path, "step_4")
    _make(tmp_path, "step_4.resave")
    assert retention.settle_resaves(str(tmp_path)) == []
    assert (
        sorted(os.listdir(tmp_path)) == ["step_4"]
        and (tmp_path / "step_4" / "payload").read_text() == "step_4"
    )


def test_swap_puts_the_re_save_in_place_and_removes_the_old_directory(tmp_path):
    _make(tmp_path, "step_4")
    _make(tmp_path, "step_4.resave")
    retention.swap_resave(str(tmp_path), 4)
    assert (
        sorted(os.listdir(tmp_path)) == ["step_4"]
        and (tmp_path / "step_4" / "payload").read_text() == "step_4.resave"
    )


def test_swap_without_an_old_directory_puts_the_re_save_in_place(tmp_path):
    _make(tmp_path, "step_4.resave")
    retention.swap_resave(str(tmp_path), 4)
    assert sorted(os.listdir(tmp_path)) == ["step_4"]


def test_discard_removes_the_side_directories_of_that_step_only(tmp_path):
    for name in ("step_2", "step_4", "step_4.resave", "step_4.deleting", "step_6.resave"):
        _make(tmp_path, name)
    retention.discard_resave(str(tmp_path), 4)
    assert sorted(os.listdir(tmp_path)) == ["step_2", "step_4", "step_6.resave"]
    retention.discard_resave(str(tmp_path), 8)  # nothing there: no error
    assert sorted(os.listdir(tmp_path)) == ["step_2", "step_4", "step_6.resave"]


def test_a_re_save_is_written_into_an_empty_directory_when_an_earlier_attempt_left_one(tmp_path):
    """A start that does not settle (``checkpoint.resume: false``) leaves an old ``step_4.resave`` where it was: the files
    in it (another data-parallel size's provider file, a ZeRO-1 state) must not end up in the new checkpoint.
    """
    stale = tmp_path / "step_4.resave"
    stale.mkdir()
    (stale / "providers_dp9.pt").write_text("stale")
    _run_to_the_stop(tmp_path, keep=1)
    assert _listing(tmp_path) == ["step_4"]
    assert not (tmp_path / "step_4" / "providers_dp9.pt").exists()
    assert _resumed_position(tmp_path, keep=1) == (4, 5)


def test_the_side_names_are_not_step_directories(tmp_path):
    """What no loader or retention pass may match."""
    _make(tmp_path, "step_4.resave")
    _make(tmp_path, "step_4.deleting")
    assert latest_checkpoint(str(tmp_path)) is None
    assert retention.complete_checkpoints(str(tmp_path)) == []
    assert retention.prune(str(tmp_path), keep_last_n=1) == []
    assert "step_4.resave" in os.listdir(tmp_path)  # a retention pass sweeps .deleting only


def test_a_resumed_run_continues_the_count_of_rollbacks_and_its_noise_seeds(tmp_path):
    """After a relaunch the next rollback draws the noise stream of rollback 2, as the run would have without the stop;
    the count started at 0 in every process, so it drew the stream of rollback 1 again."""
    # rollback 1 at step 5, then a stop: step_4 is saved again, with the count
    _run_to_the_stop(tmp_path, keep=1)
    loop = _loop(tmp_path, ExtensionPoints(), SkippingSource(make_batch), keep=1)
    assert loop.resume()
    assert loop.rollbacks == 1
    assert loop._rollback(bad_step=6) is not None
    assert loop.rollbacks == 2
    expected = torch.Generator()
    expected.manual_seed(7 + 1_000_003 * 2)
    assert torch.equal(loop.generator.get_state(), expected.get_state())
    assert loop._rollback(bad_step=6) is not None  # a rollback's own reload does not lower the count
    assert loop.rollbacks == 3
