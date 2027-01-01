###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Restart wrapper: latest valid checkpoint, partial directories ignored/quarantined, bounded retries."""

import json
import os
import sys

import pytest

# the engine's own constant, so a rename cannot drift from what the restart wrapper validates
from primus.backends.diffusion.diffusers.engine.engine import DiffusersEngine
from primus.backends.diffusion.diffusers.resilience import restart

ZERO1_FILE = DiffusersEngine.ZERO1_FILE


def _make(out, step, complete=True, metadata=True, state=True, zero1=False):
    d = out / f"step_{step}"
    d.mkdir(parents=True)
    if metadata and not zero1:
        (d / ".metadata").write_text("x")
    if zero1:  # the ZeRO-1 save writes zero1_state.pt instead of the DCP .metadata
        (d / ZERO1_FILE).write_text("x")
    if state:
        (d / "trainer_state.pt").write_text("x")
    if complete:
        (d / "COMPLETE").write_text("{}")
    return str(d)


def test_latest_valid_ignores_partial_newer_dir(tmp_path):
    _make(tmp_path, 10)
    _make(tmp_path, 20)
    _make(tmp_path, 30, complete=False)  # killed mid-write: no COMPLETE
    _make(tmp_path, 40, metadata=False)  # COMPLETE present but metadata missing: not trusted
    assert restart.latest_valid_checkpoint(str(tmp_path)) == (20, str(tmp_path / "step_20"))


def test_finished_zero1_checkpoint_is_valid_and_not_quarantined(tmp_path):
    z = _make(tmp_path, 10, zero1=True)
    partial = _make(tmp_path, 20, zero1=True, complete=False)
    assert restart.latest_valid_checkpoint(str(tmp_path)) == (10, z)
    assert restart.quarantine_partial(str(tmp_path)) == [partial + ".partial"]
    assert os.path.isdir(z)
    # a ZeRO-1 directory with neither payload file is still not trusted
    _make(tmp_path, 30, metadata=False)
    assert restart.latest_valid_checkpoint(str(tmp_path)) == (10, z)


def test_no_checkpoint(tmp_path):
    assert restart.latest_valid_checkpoint(str(tmp_path)) is None
    assert restart.latest_valid_checkpoint(str(tmp_path / "missing")) is None


def test_step_ordering_is_numeric_not_lexical(tmp_path):
    _make(tmp_path, 9)
    _make(tmp_path, 100)
    assert restart.latest_valid_checkpoint(str(tmp_path))[0] == 100


def test_quarantine_renames_partial_and_keeps_valid(tmp_path):
    valid = _make(tmp_path, 10)
    partial = _make(tmp_path, 20, complete=False)
    moved = restart.quarantine_partial(str(tmp_path))
    assert moved == [partial + ".partial"]
    assert os.path.isdir(valid) and not os.path.exists(partial) and os.path.isdir(partial + ".partial")
    assert restart.quarantine_partial(str(tmp_path)) == []  # idempotent


def test_restarts_until_success_resuming_from_latest(tmp_path):
    calls = []

    def launch(path, step):
        calls.append((path, step))
        if len(calls) == 1:
            _make(tmp_path, 5)
            _make(tmp_path, 8, complete=False)  # crash while writing step 8
            return 1
        if len(calls) == 2:
            _make(tmp_path, 8)  # the new run re-saves step 8 (the partial one was set aside), then crashes
            return 137
        return 0

    rc = restart.run_with_restarts(launch, str(tmp_path), max_restarts=5)
    assert rc == 0
    assert calls == [(None, 0), (str(tmp_path / "step_5"), 5), (str(tmp_path / "step_8"), 8)]
    assert (tmp_path / "step_8.partial").is_dir()


def test_gives_up_after_max_restarts_without_progress(tmp_path):
    n = []

    def launch(path, step):
        n.append(step)
        return 3

    assert restart.run_with_restarts(launch, str(tmp_path), max_restarts=2) == 3
    assert len(n) == 3  # first launch + 2 restarts that made no progress


def test_progress_resets_the_consecutive_failure_count(tmp_path):
    n = []

    def launch(path, step):
        n.append(step)
        if len(n) % 2 == 0:
            _make(tmp_path, 10 * len(n))  # every other launch gets past the previous checkpoint
        return 0 if len(n) == 9 else 3

    # 8 failures in total, but never 2 in a row without a newer checkpoint
    assert restart.run_with_restarts(launch, str(tmp_path), max_restarts=1) == 0
    assert len(n) == 9


def test_exit_codes_are_normalized():
    assert restart.normalize_exit_code(-9) == 137 and restart.normalize_exit_code(2) == 2


def test_wrapper_signal_is_forwarded_and_not_relaunched(tmp_path):
    import signal
    import subprocess

    child = tmp_path / "child.py"
    count = tmp_path / "count"
    child.write_text(
        "import signal,sys,time,os\n"
        f"open({str(count)!r},'a').write('x')\n"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(5))\n"
        "print('READY',flush=True)\n"
        "time.sleep(60)\n"
    )
    out = tmp_path / "ckpt"
    out.mkdir()
    p = subprocess.Popen(
        [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", str(out),
         "--max-restarts", "5", "--", sys.executable, str(child)],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    assert p.stdout.readline().strip() == "READY"
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=20) == 128 + signal.SIGTERM  # forwarded to the child, then no relaunch
    assert count.read_text() == "x"


def _alive(pid):
    """Running, as opposed to gone or a zombie that nobody has reaped yet."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_wrapper_signal_reaches_what_a_shell_launcher_started(tmp_path):
    """A launcher script that runs torchrun is a shell around it: the signal has to reach the process the script
    started, not only the shell (which dies and leaves it running)."""
    import signal
    import subprocess
    import time

    (tmp_path / "grand.py").write_text(
        f"import os,time\nopen({str(tmp_path / 'grand.pid')!r},'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    )
    launcher = tmp_path / "launch.sh"
    launcher.write_text(f"#!/bin/bash\n{sys.executable} {tmp_path / 'grand.py'}\necho launcher finished\n")
    launcher.chmod(0o755)
    out = tmp_path / "ckpt"
    out.mkdir()
    p = subprocess.Popen(
        [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", str(out),
         "--max-restarts", "5", "--", str(launcher)],
    )  # fmt: skip
    pid = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not (tmp_path / "grand.pid").exists():
            time.sleep(0.05)
        time.sleep(0.2)  # the pid is written before the file is closed: let it land
        pid = int((tmp_path / "grand.pid").read_text())
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == 128 + signal.SIGTERM
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and _alive(pid):
            time.sleep(0.05)
        assert not _alive(pid), "the process the launcher script started is still running"
    finally:
        if p.poll() is None:
            p.kill()
        if pid is not None and _alive(pid):
            os.kill(pid, signal.SIGKILL)


def _shell_launcher(tmp_path):
    """A launcher script around a long-running process that records its pid (a torchrun inside a shell script)."""
    (tmp_path / "grand.py").write_text(
        f"import os,time\nopen({str(tmp_path / 'grand.pid')!r},'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    )
    launcher = tmp_path / "launch.sh"
    launcher.write_text(f"#!/bin/bash\n{sys.executable} {tmp_path / 'grand.py'}\necho launcher finished\n")
    launcher.chmod(0o755)
    out = tmp_path / "ckpt"
    out.mkdir()
    return launcher, out


def _wait_for_pid(path):
    import time

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not path.exists():
        time.sleep(0.05)
    time.sleep(0.2)  # the pid is written before the file is closed: let it land
    return int(path.read_text())


def test_a_hangup_to_the_wrappers_process_group_ends_the_launched_job(tmp_path):
    """The command runs in its own session, so the hangup that a shell sends its job when the terminal or the SSH
    session closes reaches only the wrapper. The wrapper has to forward it: it used to die and leave the launcher's
    process holding the GPUs."""
    import signal
    import subprocess
    import time

    launcher, out = _shell_launcher(tmp_path)
    p = subprocess.Popen(
        [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", str(out),
         "--max-restarts", "5", "--", str(launcher)],
        start_new_session=True,  # a job of its own, as under a shell: its group is what the hangup is sent to
    )  # fmt: skip
    pid = None
    try:
        pid = _wait_for_pid(tmp_path / "grand.pid")
        os.killpg(p.pid, signal.SIGHUP)
        assert p.wait(timeout=30) == 128 + signal.SIGHUP  # forwarded, then no relaunch
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and _alive(pid):
            time.sleep(0.05)
        assert not _alive(pid), "the process the launcher script started is still running after the hangup"
    finally:
        if p.poll() is None:
            p.kill()
        if pid is not None and _alive(pid):
            os.kill(pid, signal.SIGKILL)


def test_a_quit_signal_to_the_wrappers_process_group_ends_the_launched_job(tmp_path):
    """``Ctrl-\\`` sends SIGQUIT to the foreground job's group, which reaches only the wrapper (the command has a
    session of its own); torchrun stops its job on SIGQUIT, so before the command got its own session the key
    stopped the job. The wrapper has to pass it on (as SIGTERM: the next test): without that it died of the signal and
    left the launcher's process holding the GPUs."""
    import resource
    import signal
    import subprocess
    import time

    launcher, out = _shell_launcher(tmp_path)
    p = subprocess.Popen(
        [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", str(out),
         "--max-restarts", "5", "--", str(launcher)],
        start_new_session=True,
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)),  # SIGQUIT's default action dumps core
    )  # fmt: skip
    pid = None
    try:
        pid = _wait_for_pid(tmp_path / "grand.pid")
        os.killpg(p.pid, signal.SIGQUIT)
        status = p.wait(timeout=30)
        assert status == 128 + signal.SIGQUIT  # forwarded, then no relaunch: not killed by the signal itself
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and _alive(pid):
            time.sleep(0.05)
        assert not _alive(pid), "the process the launcher script started is still running after the quit"
    finally:
        if p.poll() is None:
            p.kill()
        if pid is not None and _alive(pid):
            os.kill(pid, signal.SIGKILL)


def test_a_quit_signal_reaches_the_command_as_sigterm_and_ends_the_chain(tmp_path):
    """torchrun stops its ranks with the signal it received, and SIGQUIT's default action in a rank writes a core
    file, so the wrapper sends the command SIGTERM for the SIGQUIT it received. Its own status still records the
    SIGQUIT, and the chain ends: a child that exits with a failure is otherwise launched again."""
    import resource
    import signal
    import subprocess

    child = tmp_path / "child.py"
    seen, count = tmp_path / "seen", tmp_path / "count"
    child.write_text(
        "import signal,sys,time\n"
        f"open({str(count)!r},'a').write('x')\n"
        "def record(signum, frame):\n"
        f"    open({str(seen)!r},'a').write(signal.Signals(signum).name + ' ')\n"
        "    sys.exit(5)\n"
        "signal.signal(signal.SIGTERM, record)\n"
        "signal.signal(signal.SIGQUIT, record)\n"
        "print('READY',flush=True)\n"
        "time.sleep(60)\n"
    )
    out = tmp_path / "ckpt"
    out.mkdir()
    p = subprocess.Popen(
        [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", str(out),
         "--max-restarts", "5", "--", sys.executable, str(child)],
        stdout=subprocess.PIPE, text=True,
        start_new_session=True,  # a job of its own, as under a shell: Ctrl-\\ signals its whole group
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)),  # no core file even if it goes wrong
    )  # fmt: skip
    try:
        assert p.stdout.readline().strip() == "READY"
        os.killpg(p.pid, signal.SIGQUIT)
        assert p.wait(timeout=30) == 128 + signal.SIGQUIT  # the signal the wrapper received
        assert seen.read_text().split() == ["SIGTERM"]  # what the command got
        assert count.read_text() == "x"  # not launched again
    finally:
        if p.poll() is None:
            p.kill()


def test_a_quit_signal_that_arrived_while_the_child_started_is_delivered_as_sigterm(tmp_path):
    import resource
    import signal

    launcher = restart._Launcher([sys.executable, "-c", "import time; time.sleep(60)"])
    launcher.signal = signal.SIGQUIT  # recorded by the handler before the child existed
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    # inherited by the child: no core file if it goes wrong
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    try:
        status = restart.normalize_exit_code(launcher(None, 0))
    finally:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))
    assert status == 128 + signal.SIGTERM  # the child (default dispositions) died of SIGTERM, not SIGQUIT


def test_a_wrapper_started_with_the_hangup_ignored_keeps_ignoring_it(tmp_path):
    """``nohup`` starts a job with SIGHUP ignored so that it survives the terminal: the wrapper must not turn that
    into a forwarded signal that ends the chain."""
    import signal
    import subprocess
    import time

    launcher, out = _shell_launcher(tmp_path)
    p = subprocess.Popen(
        [sys.executable, "-m", "primus.backends.diffusion.diffusers.resilience.restart", "--output-dir", str(out),
         "--max-restarts", "5", "--", str(launcher)],
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),
    )  # fmt: skip
    pid = None
    try:
        pid = _wait_for_pid(tmp_path / "grand.pid")
        os.killpg(p.pid, signal.SIGHUP)
        time.sleep(1.0)
        assert p.poll() is None and _alive(pid), "an ignored hangup ended the wrapper or its command"
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        if p.poll() is None:
            p.kill()
        if pid is not None and _alive(pid):
            os.kill(pid, signal.SIGKILL)


def test_a_signal_between_two_launches_ends_the_chain(tmp_path):
    calls = []
    # none before the first launch, none after it; then SIGTERM, which stays pending, so that a second launch fails
    # the assertion below instead of running out of answers
    answers = iter([None, None])

    def launch(path, step):
        calls.append(step)
        return 1

    pending = lambda: next(answers, 15)  # noqa: E731
    rc = restart.run_with_restarts(launch, str(tmp_path), max_restarts=5, interrupted=pending)
    assert rc == 128 + 15 and calls == [0]  # no relaunch


def test_a_signal_that_arrived_while_the_child_started_is_still_delivered(tmp_path):
    import signal

    launcher = restart._Launcher([sys.executable, "-c", "import time; time.sleep(60)"])
    launcher.signal = signal.SIGTERM  # recorded by the handler before the child existed
    assert restart.normalize_exit_code(launcher(None, 0)) == 128 + signal.SIGTERM


def _summary(out, steps_completed):
    """What a finished run writes last (``metrics/summary.py``), reduced to the field the wrapper reads."""
    (out / restart._SUMMARY).write_text(json.dumps({"steps_completed": steps_completed}))


def test_target_step_reached_means_done(tmp_path):
    _make(tmp_path, 50)
    _summary(tmp_path, 50)  # the run also finished writing its final weights, the export and the summary
    assert (
        restart.run_with_restarts(lambda p, s: pytest.fail("must not launch"), str(tmp_path), target_step=50)
        == 0
    )


def test_target_step_is_not_done_before_the_run_summary_exists(tmp_path):
    """A valid step_N exists once the last checkpoint is saved, but final/, the export and the summary come after it:
    a launch killed in between has not finished, and the chain must run it again."""
    _make(tmp_path, 50)
    launches = []

    def launch(path, step):
        launches.append((path, step))
        _summary(tmp_path, 50)  # the relaunch finishes the run
        return 0

    assert restart.run_with_restarts(launch, str(tmp_path), target_step=50) == 0
    assert launches == [(str(tmp_path / "step_50"), 50)]


def test_a_summary_of_an_earlier_shorter_run_does_not_count(tmp_path):
    _make(tmp_path, 100)
    _summary(tmp_path, 60)  # an earlier run of this directory ended at step 60
    assert not restart.run_finished(str(tmp_path), 100)
    (tmp_path / restart._SUMMARY).write_text("{")  # a torn or unreadable file
    assert not restart.run_finished(str(tmp_path), 100)
    (tmp_path / restart._SUMMARY).write_text("{}")  # no steps_completed
    assert not restart.run_finished(str(tmp_path), 100)
    _summary(tmp_path, 100)
    assert restart.run_finished(str(tmp_path), 100)
    assert not restart.run_finished(str(tmp_path / "missing"), 1)


def test_the_summary_name_is_the_one_a_run_writes():
    from primus.backends.diffusion.diffusers.metrics.summary import FILE_NAME

    assert restart._SUMMARY == FILE_NAME


def test_a_run_killed_while_writing_final_is_not_finished_and_a_relaunch_finishes_it(tmp_path):
    """With the real loop: killed inside ``save_pretrained(final)``, the last checkpoint exists but the run is not
    finished; the relaunch resumes from it, writes final/ and the summary, and then it is."""
    # the loop below trains a tiny diffusers model; the module also holds tests that need none
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.metrics.register import MetricsCallback
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_loop,
    )

    out = tmp_path / "run"
    ext = ExtensionPoints()
    ext.add_step_callback(MetricsCallback())
    loop = build_loop(3, out=out, save_steps=3, ext=ext)

    def killed(path, dtype=None):
        os.makedirs(path, exist_ok=True)
        (out / "final" / "config.json").write_text("{")  # a partial file
        raise KeyboardInterrupt("killed while writing final/")

    loop.engine.save_pretrained = killed
    with pytest.raises(KeyboardInterrupt):
        loop.run(resume=False)
    assert restart.latest_valid_checkpoint(str(out))[0] == 3  # the checkpoint is complete ...
    assert not restart.run_finished(str(out), 3)  # ... the run is not

    ext2 = ExtensionPoints()
    ext2.add_step_callback(MetricsCallback())
    relaunched = build_loop(3, out=out, save_steps=3, ext=ext2)
    relaunched.run(resume=True)
    assert relaunched.step == 3 and (out / "final").is_dir()
    assert restart.run_finished(str(out), 3)


def test_a_summary_left_by_an_earlier_process_does_not_finish_a_killed_relaunch(tmp_path):
    """Run 1 finishes: its summary says so. Run 2 in the same directory is killed while writing ``final/``: the chain
    must not take the summary of run 1 for its own, so the summary goes at the start of run 2 (global rank 0).
    """
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.metrics.register import MetricsCallback
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from tests.unit_tests.backends.diffusion.diffusers.resilience.helpers import (
        build_loop,
    )

    out = tmp_path / "run"
    ext = ExtensionPoints()
    ext.add_step_callback(MetricsCallback())
    build_loop(3, out=out, save_steps=3, ext=ext).run(resume=False)
    assert restart.run_finished(str(out), 3)  # run 1 finished and wrote its summary

    ext2 = ExtensionPoints()
    ext2.add_step_callback(MetricsCallback())
    second = build_loop(3, out=out, save_steps=3, ext=ext2)

    def killed(path, dtype=None):
        raise KeyboardInterrupt("killed while writing final/")

    second.engine.save_pretrained = killed
    with pytest.raises(KeyboardInterrupt):
        second.run(resume=True)
    assert restart.latest_valid_checkpoint(str(out))[0] == 3
    assert not restart.run_finished(str(out), 3)  # run 1's summary is gone, run 2 wrote none


def test_cli_relaunches_a_command_with_placeholders(tmp_path):
    marker = tmp_path / "count"
    script = (
        "import os,sys;out=sys.argv[1];m=sys.argv[2];latest=sys.argv[3]\n"
        "n=int(open(m).read()) if os.path.exists(m) else 0\n"
        "open(m,'w').write(str(n+1))\n"
        "d=os.path.join(out,'step_%d'%(n+1));os.makedirs(d)\n"
        "[open(os.path.join(d,f),'w').write('x') for f in ('.metadata','trainer_state.pt')]\n"
        "if n<2: sys.exit(1)\n"  # crash before COMPLETE on the first two launches
        "open(os.path.join(d,'COMPLETE'),'w').write('{}');print('LATEST=',latest)\n"
    )
    f = tmp_path / "job.py"
    f.write_text(script)
    out = tmp_path / "ckpt"
    out.mkdir()
    rc = restart.main(
        ["--output-dir", str(out), "--max-restarts", "4", "--",
         sys.executable, str(f), str(out), str(marker), "{latest}"]
    )  # fmt: skip
    assert rc == 0
    assert (out / "step_3" / "COMPLETE").exists()
    assert (out / "step_1.partial").is_dir() and (out / "step_2.partial").is_dir()


def test_backoff_waits_between_relaunches_without_progress_and_doubles(tmp_path):
    sleeps, launches = [], []

    def launch(path, step):
        launches.append(step)
        return 3

    rc = restart.run_with_restarts(launch, str(tmp_path), max_restarts=3, backoff_s=2.0, sleep=sleeps.append)
    assert rc == 3 and len(launches) == 4
    assert all(piece <= 1.0 for piece in sleeps)  # waited in slices a signal can cut short
    assert sum(sleeps) == 2 + 4 + 8  # before the 2nd, 3rd and 4th launch: S, 2S, 4S


def test_backoff_is_capped(tmp_path):
    sleeps = []
    restart.run_with_restarts(
        lambda path, step: 3, str(tmp_path), max_restarts=1, backoff_s=1e6, sleep=sleeps.append
    )
    assert sum(sleeps) == restart.BACKOFF_MAX_S


def test_a_relaunch_after_progress_does_not_wait(tmp_path):
    sleeps, n = [], []

    def launch(path, step):
        n.append(step)
        _make(tmp_path, 10 * len(n))  # every launch reaches a newer checkpoint
        return 0 if len(n) == 4 else 3

    assert (
        restart.run_with_restarts(launch, str(tmp_path), max_restarts=1, backoff_s=5.0, sleep=sleeps.append)
        == 0
    )
    assert len(n) == 4 and sleeps == []


def test_without_a_backoff_nothing_waits(tmp_path):
    sleeps = []
    restart.run_with_restarts(lambda path, step: 3, str(tmp_path), max_restarts=2, sleep=sleeps.append)
    assert sleeps == []


def test_a_signal_during_the_backoff_ends_the_chain_without_a_relaunch(tmp_path):
    launches, asked = [], []

    def launch(path, step):
        launches.append(step)
        return 3

    def sleep(piece):
        asked.append(piece)

    # the wrapper is asked to stop after its first wait slice
    rc = restart.run_with_restarts(
        launch,
        str(tmp_path),
        max_restarts=3,
        backoff_s=30.0,
        sleep=sleep,
        interrupted=lambda: 15 if asked else None,
    )
    assert rc == 128 + 15 and len(launches) == 1 and len(asked) == 1


def test_a_command_that_stopped_for_a_reason_a_relaunch_cannot_change_is_not_relaunched(tmp_path):
    launches = []

    def launch(path, step):
        launches.append(step)
        return restart.NO_RETRY_EXIT_CODE

    assert restart.run_with_restarts(launch, str(tmp_path), max_restarts=5) == 87
    assert len(launches) == 1 and restart.NO_RETRY_EXIT_CODE == 87


def test_cli_exits_with_the_no_retry_status_after_one_launch(tmp_path):
    marker = tmp_path / "count"
    script = (
        "import os,sys;m=sys.argv[1]\n"
        "n=int(open(m).read()) if os.path.exists(m) else 0\n"
        "open(m,'w').write(str(n+1))\n"
        "sys.exit(87)\n"
    )
    f = tmp_path / "job.py"
    f.write_text(script)
    out = tmp_path / "ckpt"
    out.mkdir()
    rc = restart.main(
        ["--output-dir", str(out), "--max-restarts", "5", "--backoff-s", "30", "--", sys.executable, str(f), str(marker)]
    )  # fmt: skip
    assert rc == 87 and marker.read_text() == "1"


def test_cli_backoff_option_is_parsed_and_passed_on(tmp_path, monkeypatch):
    seen = {}

    def fake(launch, output_dir, max_restarts, target_step, interrupted, backoff_s):
        seen["backoff_s"] = backoff_s
        return 0

    monkeypatch.setattr(restart, "run_with_restarts", fake)
    assert restart.main(["--output-dir", str(tmp_path), "--backoff-s", "2.5", "--", "true"]) == 0
    assert seen["backoff_s"] == 2.5
    assert restart.main(["--output-dir", str(tmp_path), "--", "true"]) == 0
    assert seen["backoff_s"] == 0.0


def _side(out, step, suffix, payload):
    """A complete checkpoint directory under the side name ``step_<step>.<suffix>`` that an end-of-run re-save uses."""
    d = out / f"step_{step}.{suffix}"
    _make(out, step)
    os.rename(out / f"step_{step}", d)
    (d / "payload").write_text(payload)
    return d


def test_a_kill_between_the_two_renames_of_a_re_save_is_not_a_launch_without_progress(tmp_path):
    """The swap of an end-of-run re-save (``step_4`` to ``step_4.deleting``, ``step_4.resave`` to ``step_4``) was killed
    between its renames: no ``step_4`` exists. The wrapper finishes it before it looks, sees step 4, counts progress and
    relaunches from it; it used to see no checkpoint and gave up with ``max_restarts`` 0."""
    calls = []

    def launch(path, step):
        calls.append((path, step))
        if len(calls) == 1:
            _side(tmp_path, 4, "deleting", "old")
            _side(tmp_path, 4, "resave", "new")
            return -9
        return 0

    assert restart.run_with_restarts(launch, str(tmp_path), max_restarts=0) == 0
    assert calls == [(None, 0), (str(tmp_path / "step_4"), 4)]
    assert sorted(os.listdir(tmp_path)) == ["step_4"]
    assert (tmp_path / "step_4" / "payload").read_text() == "new"


def test_a_re_save_that_did_not_finish_is_removed_and_the_old_checkpoint_stays(tmp_path):
    """A kill while the re-save was written: the old ``step_4`` is valid, ``step_4.resave`` is not quarantined or kept."""
    calls = []

    def launch(path, step):
        calls.append((path, step))
        if len(calls) == 1:
            side = _side(tmp_path, 4, "resave", "half")
            os.remove(side / "COMPLETE")
            _make(tmp_path, 4)  # the old, complete step_4
            return -9
        return 0

    assert restart.run_with_restarts(launch, str(tmp_path), max_restarts=0) == 0
    assert calls == [(None, 0), (str(tmp_path / "step_4"), 4)]
    assert sorted(os.listdir(tmp_path)) == ["step_4"]


def test_the_side_names_of_a_re_save_are_no_step_directories_to_the_wrapper(tmp_path):
    _side(tmp_path, 4, "resave", "x")
    _side(tmp_path, 4, "deleting", "x")
    assert restart.list_checkpoints(str(tmp_path)) == []
    assert restart.quarantine_partial(str(tmp_path)) == []
