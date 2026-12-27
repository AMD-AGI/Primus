###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The launcher of the torchrun-based integration tests.

``subprocess.run(..., timeout=N)`` kills only the child it started, which for ``torchrun`` is the agent, and its
workers survive and keep the GPUs for the tests that follow. Killing the agent's process group is not enough either:
torchrun starts every worker in a session of its own, so only the agent can reach them. :func:`run_group` therefore
asks the agent to stop (``SIGTERM`` to its group, which makes it tear down each worker), waits a bounded time, and only
then sends ``SIGKILL`` to the group. Output goes to temporary files, not pipes: a worker that outlives the agent holds
the write end of a pipe open, and reading to its end would block until that worker exits.
"""

import os
import signal
import subprocess
import tempfile


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass  # the group is already gone


def _stop_group(proc: subprocess.Popen, grace: float) -> None:
    """``SIGTERM`` to the group, ``grace`` seconds for the agent to stop its workers and exit, then ``SIGKILL``."""
    _signal_group(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(proc, signal.SIGKILL)
    proc.wait()


def _read(f) -> str:
    f.flush()
    f.seek(0)
    return f.read()


def run_group(
    cmd, *, timeout, env=None, cwd=None, capture_output=True, grace=40.0
) -> subprocess.CompletedProcess:
    """Run ``cmd`` like ``subprocess.run(cmd, env=env, cwd=cwd, timeout=timeout, text=True)`` and return the
    ``CompletedProcess``, with ``stdout`` / ``stderr`` captured unless ``capture_output`` is false.

    On a timeout (or an interrupt) the group is stopped as described above, and ``subprocess.TimeoutExpired`` is raised
    with the output written so far in ``stdout`` / ``stderr``. The call returns within ``timeout + grace`` plus the
    time the kill takes, whether or not the workers are still alive. The default ``grace`` is longer than the 30 s
    the torchrun agent waits after SIGTERM before it kills workers that ignore the signal, so they are not orphaned.
    """
    with tempfile.TemporaryFile("w+", errors="replace") as out, tempfile.TemporaryFile(
        "w+", errors="replace"
    ) as err:
        sink = (out, err) if capture_output else (None, None)
        proc = subprocess.Popen(
            cmd, env=env, cwd=cwd, stdout=sink[0], stderr=sink[1], text=True, start_new_session=True
        )
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_group(proc, grace)
            raise subprocess.TimeoutExpired(cmd, timeout, output=_read(out), stderr=_read(err)) from None
        except BaseException:  # an interrupt (Ctrl-C) must not leave the workers behind either
            _stop_group(proc, grace)
            raise
        if not capture_output:
            return subprocess.CompletedProcess(cmd, proc.returncode, None, None)
        return subprocess.CompletedProcess(cmd, proc.returncode, _read(out), _read(err))
