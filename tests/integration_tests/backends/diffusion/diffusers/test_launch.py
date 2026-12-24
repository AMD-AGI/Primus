###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``launch.run_group``: the output of a finished run, and a timeout that stops the agent and its workers (CPU only).

The "agent" of the timeout tests is a small script that behaves like torchrun in the two ways that matter: it starts its
worker in a session of its own (so the agent's process group does not contain it), and the worker inherits the agent's
output. On ``SIGTERM`` the agent kills the worker's session and exits, as torchrun's does."""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from .launch import run_group

_AGENT = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    pidfile, ignore_term = sys.argv[1], sys.argv[2] == "ignore"
    worker = subprocess.Popen(["sleep", "60"], start_new_session=True)  # inherits stdout and stderr
    open(pidfile, "w").write(str(worker.pid))
    print("agent started", flush=True)

    def on_term(*_):
        os.killpg(worker.pid, signal.SIGKILL)
        sys.exit(143)

    signal.signal(signal.SIGTERM, signal.SIG_IGN if ignore_term else on_term)
    while True:
        time.sleep(1)
    """
)


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"  # a zombie has already stopped running
    except OSError:
        return False


def _wait_gone(pid: int, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not _alive(pid)


def test_a_finished_run_returns_its_output_and_code():
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    proc = run_group([sys.executable, "-c", code], timeout=60)
    assert (proc.returncode, proc.stdout.strip(), proc.stderr.strip()) == (3, "out", "err")


def test_output_can_be_left_uncaptured():
    proc = run_group([sys.executable, "-c", "pass"], timeout=60, capture_output=False)
    assert proc.returncode == 0 and proc.stdout is None
    proc.check_returncode()


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc")
@pytest.mark.parametrize("capture", [True, False], ids=["captured", "uncaptured"])
def test_a_timeout_stops_the_agent_and_the_worker_in_its_own_session(tmp_path, capture):
    pidfile = tmp_path / "worker.pid"
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as info:
        run_group(
            [sys.executable, "-c", _AGENT, str(pidfile), "tear-down"],
            timeout=5,
            capture_output=capture,
            grace=10,
        )
    worker = int(pidfile.read_text())
    try:
        assert time.monotonic() - start < 5 + 10, "the call waited for the worker to exit by itself"
        assert _wait_gone(worker), "the worker survived the timeout"
        if capture:
            assert "agent started" in (info.value.stdout or "")
    finally:
        if _alive(worker):
            os.killpg(worker, signal.SIGKILL)


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc")
def test_an_agent_that_ignores_sigterm_is_killed_after_the_grace_period(tmp_path):
    pidfile = tmp_path / "worker.pid"
    start = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            run_group([sys.executable, "-c", _AGENT, str(pidfile), "ignore"], timeout=5, grace=1)
        # the call returns after the timeout and the grace period even though the worker still holds the output
        assert time.monotonic() - start < 5 + 1 + 5
    finally:
        worker = int(pidfile.read_text())
        if _alive(worker):
            os.killpg(worker, signal.SIGKILL)
