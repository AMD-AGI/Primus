###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Run a Python script many times without importing its heavy dependencies each time.

A simulate-mode projection takes tens of milliseconds, but the process that
runs it spends about two seconds importing torch first (Origami pulls it in),
and the tuning agent starts two such processes per candidate. This module
keeps one process around that has done those imports and nothing else; every
run is a fork of it that then executes the script exactly as ``python script
args...`` would.

What a run sees is deliberately the same as in a fresh interpreter:

* only third-party modules are imported ahead of time. The script and every
  module of this repository are imported by the forked run itself, so edits
  to them (an op model brought up mid-search, a changed config) are picked up
  as they always were;
* the environment, working directory and ``sys.path`` are those the fresh
  process would have had. A server is only ever used for runs with the
  environment it was started with;
* stdout and stderr go to one file through the interpreter's own streams, so
  buffering and the interleaving of the two are what a pipe gives;
* the run ends with the steps of interpreter shutdown that can be observed:
  the exit status, ``atexit`` handlers and the final flush of the streams.

Anything that would make that untrue -- a module that fails to import, prints
while importing, or leaves a Python thread running -- makes the server report
itself unusable, and the caller runs the command as an ordinary subprocess instead.
The same happens on any protocol failure, so a broken server costs time,
never a result.

The file doubles as the server's entry point (``python fork_server.py --serve
<script> [module ...]``), which is why it imports nothing outside the standard
library.
"""

from __future__ import annotations

import atexit
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time

# Third-party modules the projection CLI spends its start-up on.
PRELOAD = ("torch", "origami")

# Set to 0 to always run projections as ordinary subprocesses.
ENV_SWITCH = "PRIMUS_TUNING_FORK_SERVER"

# How long a server may take to import its modules, and how long past a run's
# own timeout its answer is waited for.
_START_TIMEOUT_S = 180.0
_REPLY_GRACE_S = 15.0


# ---------------------------------------------------------------------------
# Server side (runs as a script)
# ---------------------------------------------------------------------------


def _strip_leading_frames(tb, filename: str):
    """Drop the frames above the script's own, which a fresh run does not have.

    No frame of the script at all means it never started -- it did not
    compile -- and the interpreter reports that without a traceback.
    """
    cur = tb
    while cur is not None:
        if cur.tb_frame.f_code.co_filename == filename:
            return cur
        cur = cur.tb_next
    return None


def _flush_io() -> None:
    """What the interpreter does the moment a script stops running, however it stopped."""
    for stream in (sys.stderr, sys.stdout):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass


def _exit_as_the_interpreter_would(status) -> None:
    """End this process the way interpreter shutdown does, short of native teardown.

    ``status`` is what ``SystemExit`` carried. The Python-level steps of
    shutdown run in their usual order -- wait for non-daemon threads, ``atexit``
    handlers, flush the standard streams -- and C stdio is flushed after them,
    as ``exit()`` would. The process then leaves through ``os._exit``: native
    libraries were loaded by the parent of this fork, and their destructors
    may wait for threads that only ever existed there.
    """
    code = 0
    if status is None:
        code = 0
    elif isinstance(status, int):
        code = status
    else:
        # ``sys.exit("message")``: the message goes to stderr and the status is 1.
        try:
            sys.stderr.write(str(status))
            sys.stderr.write("\n")
        except Exception:  # noqa: BLE001
            pass
        code = 1
    try:
        import threading

        threading._shutdown()
    except Exception:  # noqa: BLE001
        pass
    try:
        atexit._run_exitfuncs()
    except Exception:  # noqa: BLE001
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    try:
        import ctypes

        ctypes.CDLL(None).fflush(None)
    except Exception:  # noqa: BLE001
        pass
    try:
        os._exit(code & 0xFF)
    except Exception:  # noqa: BLE001
        os._exit(1)


def _run_script_in_child(script: str, argv: list[str], out_path: str) -> None:
    """Become ``python script argv...``. Never returns."""
    status = None
    try:
        fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
        sys.argv = [script, *argv]
        import runpy

        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as exc:
            _flush_io()
            status = exc.code
        except BaseException as exc:  # noqa: BLE001 - reported the way the interpreter does
            _flush_io()
            tb = _strip_leading_frames(exc.__traceback__, script)
            sys.excepthook(type(exc), exc.with_traceback(tb), tb)
            status = 1
        else:
            _flush_io()
    except BaseException:  # noqa: BLE001 - nothing may escape into the server's loop
        status = 1
    _exit_as_the_interpreter_would(status)


def _wait_for_child(pid: int, timeout: float | None) -> tuple[int | None, bool]:
    """``(exit code, timed out)``; a child that overruns is killed."""
    deadline = None if timeout is None else time.monotonic() + timeout
    pidfd = None
    try:
        pidfd = os.pidfd_open(pid)
    except (AttributeError, OSError):
        pidfd = None
    try:
        while True:
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                return None, True
            if pidfd is not None:
                ready, _, _ = select.select([pidfd], [], [], left)
                if not ready:
                    continue
                _, status = os.waitpid(pid, 0)
                return os.waitstatus_to_exitcode(status), False
            done, status = os.waitpid(pid, os.WNOHANG)
            if done == pid:
                return os.waitstatus_to_exitcode(status), False
            time.sleep(0.002)
    finally:
        if pidfd is not None:
            os.close(pidfd)


def _serve(script: str, preload: list[str]) -> int:
    import importlib
    import importlib.util
    import threading
    import warnings

    # Requests come in on stdin and answers go out on stdout. Keep private
    # copies and point the standard descriptors elsewhere, so nothing a module
    # prints can end up in the conversation.
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")

    def reply(obj: dict) -> None:
        replies.write(json.dumps(obj) + "\n")
        replies.flush()

    printed = tempfile.TemporaryFile()
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 0)
    os.dup2(printed.fileno(), 1)
    os.dup2(printed.fileno(), 2)
    os.close(devnull)

    # ``python script`` puts the script's directory first on the path.
    sys.path[0] = os.path.dirname(os.path.abspath(script))

    loaded: list[str] = []
    reason = ""
    for name in preload:
        try:
            if importlib.util.find_spec(name) is None:
                continue  # not installed: the run will find that out for itself
            importlib.import_module(name)
            loaded.append(name)
        except BaseException as exc:  # noqa: BLE001
            reason = f"importing {name} failed: {type(exc).__name__}: {exc}"
            break
    sys.stdout.flush()
    sys.stderr.flush()
    if not reason and os.fstat(printed.fileno()).st_size > 0:
        # A fresh run would have shown this output; a fork of this process cannot.
        reason = "a preloaded module printed while importing"
    if not reason and threading.active_count() != 1:
        # Native pools (BLAS, a profiler's callback thread) sit idle between
        # runs and are routinely forked past; a Python thread could be anywhere.
        reason = f"{threading.active_count()} Python threads are running after the imports"
    if reason:
        reply({"ready": False, "reason": reason})
        return 0
    # Past this point the standard streams belong to the runs.
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    os.close(devnull)
    printed.close()
    reply({"ready": True, "pid": os.getpid(), "preloaded": loaded})

    for line in requests:
        try:
            req = json.loads(line)
            argv = [str(a) for a in req["argv"]]
            out_path = str(req["out"])
            timeout = req.get("timeout")
            timeout = None if timeout is None else float(timeout)
        except Exception as exc:  # noqa: BLE001
            reply({"error": f"bad request: {exc}"})
            continue
        # Python warns the parent about forking past the native threads; the
        # filter is confined to the call and undone in the run before it starts.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            # The run. It must never get back into the loop above, whatever happens.
            try:
                requests.close()
                replies.close()  # nothing buffered: every answer is flushed as it is written
            except OSError:
                pass
            _run_script_in_child(script, argv, out_path)
            os._exit(70)  # not reached
        rc, timed_out = _wait_for_child(pid, timeout)
        reply({"rc": rc, "timed_out": timed_out})
    return 0


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


class ForkServer:
    """One warm interpreter for one (script, working directory, environment)."""

    def __init__(self, script: str, cwd: str, env: dict, preload=PRELOAD):
        self.script = str(script)
        self.cwd = str(cwd)
        self.env = dict(env)
        self.preload = tuple(preload)
        self.proc: subprocess.Popen | None = None
        self.unusable = ""  # why, once it has been given up on
        self._lock = threading.Lock()  # one conversation with the server at a time

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> bool:
        if self.unusable:
            return False
        if self.proc is not None and self.proc.poll() is None:
            return True
        try:
            self.proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--serve", self.script, *self.preload],
                cwd=self.cwd,
                env=self.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
        except OSError as exc:
            return self._give_up(f"could not start: {exc}")
        hello = self._read_reply(_START_TIMEOUT_S)
        if not hello or not hello.get("ready"):
            return self._give_up((hello or {}).get("reason") or "no answer while starting")
        return True

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()  # end of requests: the server returns
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        finally:
            if proc.stdout:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

    def _give_up(self, why: str) -> bool:
        self.unusable = why or "unknown"
        self.close()
        return False

    def _read_reply(self, timeout: float | None) -> dict | None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return None
        try:
            ready, _, _ = select.select([proc.stdout], [], [], timeout)
            if not ready:
                return None
            line = proc.stdout.readline()
            return json.loads(line) if line else None
        except (OSError, ValueError):
            return None

    # -- one run ------------------------------------------------------------

    def run(self, argv: list[str], timeout: float | None) -> tuple[int, str, float] | None:
        """``(returncode, output, seconds)`` as ``subprocess.run`` of the same
        command would give with stderr folded into stdout, or ``None`` if the
        server could not do it (the caller then runs the command itself)."""
        with self._lock:
            return self._run(argv, timeout)

    def _run(self, argv: list[str], timeout: float | None) -> tuple[int, str, float] | None:
        started = time.time()
        if not os.path.isfile(self.script) or not self.start():
            return None  # a missing script is the interpreter's error to report
        fd, out_path = tempfile.mkstemp(prefix="primus-fork-", suffix=".out")
        os.close(fd)
        try:
            try:
                self.proc.stdin.write(
                    json.dumps({"argv": list(argv), "out": out_path, "timeout": timeout}) + "\n"
                )
                self.proc.stdin.flush()
            except (OSError, ValueError) as exc:
                self._give_up(f"request failed: {exc}")
                return None
            answer = self._read_reply(None if timeout is None else timeout + _REPLY_GRACE_S)
            if not answer or "error" in answer:
                self._give_up((answer or {}).get("error") or "no answer to a run")
                return None
            if answer.get("timed_out"):
                # What subprocess.run leaves behind on a timeout: status 124 by
                # the caller's convention, and the partial output as bytes.
                with open(out_path, "rb") as fh:
                    return 124, fh.read().decode("utf-8", "replace"), time.time() - started
            rc = answer.get("rc")
            if not isinstance(rc, int):
                self._give_up("malformed answer")
                return None
            # Decoded as ``subprocess.run(text=True)`` decodes a pipe.
            with open(out_path, "r") as fh:
                return rc, fh.read(), time.time() - started
        finally:
            try:
                os.unlink(out_path)
            except OSError:
                pass


_SERVERS: dict[tuple, ForkServer] = {}
_SERVERS_LOCK = threading.Lock()
# One server per environment is the normal case; a caller that keeps changing
# its environment should not accumulate idle interpreters.
_MAX_SERVERS = 2


def enabled() -> bool:
    if os.environ.get(ENV_SWITCH, "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    # Linux only: forking an interpreter that has loaded torch is not safe on macOS.
    return sys.platform.startswith("linux") and hasattr(os, "fork")


def run_python_script(
    script: str, argv: list[str], cwd: str, env: dict, timeout: float | None
) -> tuple[int, str, float] | None:
    """Run ``python script argv...`` in a fork of a warm interpreter.

    Returns ``None`` whenever that is not possible, so the caller can fall
    back to starting the process itself.
    """
    if not enabled():
        return None
    key = (str(script), str(cwd), tuple(sorted((str(k), str(v)) for k, v in env.items())))
    with _SERVERS_LOCK:
        server = _SERVERS.get(key)
        if server is None:
            while len(_SERVERS) >= _MAX_SERVERS:
                _retire(_SERVERS.pop(next(iter(_SERVERS))))
            server = _SERVERS[key] = ForkServer(script, cwd, env)
    return server.run(argv, timeout)


def _retire(server: ForkServer) -> None:
    with server._lock:  # let a run in progress finish
        server.close()


def shutdown() -> None:
    """Stop every server. Safe to call at any time; they restart on demand."""
    with _SERVERS_LOCK:
        servers = list(_SERVERS.values())
        _SERVERS.clear()
    for server in servers:
        _retire(server)


atexit.register(shutdown)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--serve":
        sys.exit(_serve(sys.argv[2], sys.argv[3:]))
    print(f"usage: {sys.argv[0]} --serve <script> [module ...]", file=sys.stderr)
    sys.exit(2)
