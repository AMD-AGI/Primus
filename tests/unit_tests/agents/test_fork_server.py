###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
A run through the fork server must be indistinguishable from a fresh process.

The tuning agent scores a candidate by running the projection CLI and reading
what it printed. ``fork_server`` runs the CLI in a fork of an interpreter that
has already imported torch, which is where a fresh process spends nearly all
of its time. That is only acceptable if nothing else changes, so every test
here runs the same script both ways -- ``subprocess.run`` exactly as the
evaluator calls it, and the server -- and requires the same exit status and
the same output, byte for byte.

The scripts are small stand-ins, so the tests need neither torch nor a GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("primus.agents.tuning_agent.evaluator")

from primus.agents.tuning_agent import evaluator as ev_mod  # noqa: E402
from primus.agents.tuning_agent import fork_server  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the fork server is Linux-only")


@pytest.fixture(autouse=True)
def _fresh_servers(monkeypatch):
    monkeypatch.delenv(fork_server.ENV_SWITCH, raising=False)
    fork_server.shutdown()
    yield
    fork_server.shutdown()


def _script(tmp_path: Path, body: str, name: str = "main.py") -> str:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body))
    return str(path)


def _fresh(script: str, argv: list[str], cwd: Path, env: dict, timeout: float = 60):
    """The command the way the evaluator has always run it."""
    try:
        proc = subprocess.run(
            [sys.executable, script, *argv],
            cwd=str(cwd),
            env=env,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        return proc.returncode, proc.stdout or ""
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return 124, out


def _forked(script: str, argv: list[str], cwd: Path, env: dict, timeout: float = 60, preload=()):
    server = fork_server.ForkServer(script, str(cwd), env, preload=preload)
    try:
        done = server.run(argv, timeout)
        assert done is not None, server.unusable
        return done[0], done[1]
    finally:
        server.close()


def _both(tmp_path, body, argv=(), env=None, **kw):
    script = _script(tmp_path, body)
    env = dict(os.environ if env is None else env)
    fresh = _fresh(script, list(argv), tmp_path, env, **kw)
    forked = _forked(script, list(argv), tmp_path, env, **kw)
    assert forked == fresh
    return fresh


# ---------------------------------------------------------------------------
# What a run prints and how it ends
# ---------------------------------------------------------------------------


def test_output_and_arguments(tmp_path):
    rc, out = _both(
        tmp_path,
        """
        import os, sys
        print("argv", sys.argv[1:])
        print("name", __name__, "file", os.path.basename(__file__))
        print("path0", sys.path[0] == os.path.dirname(os.path.abspath(__file__)))
        print("cwd", os.getcwd() == os.path.dirname(os.path.abspath(__file__)))
        print("stdin", sys.stdin.read() if not sys.stdin.isatty() else "")
        """,
        argv=["projection", "memory", "--config", "a b.yaml", "--flag=é"],
    )
    assert rc == 0
    assert "argv ['projection', 'memory', '--config', 'a b.yaml', '--flag=é']" in out
    assert "name __main__ file main.py" in out and "path0 True" in out and "cwd True" in out


def test_stdout_and_stderr_interleave_as_through_a_pipe(tmp_path):
    """stdout is block-buffered and stderr is not, so the order is not the order of writes."""
    rc, out = _both(
        tmp_path,
        """
        import sys
        for i in range(400):
            print(f"out {i:04d} " + "x" * 60)
            if i % 37 == 0:
                print(f"err {i:04d}", file=sys.stderr)
        sys.stdout.write("no newline at the end")
        """,
    )
    assert rc == 0
    assert out.index("err 0000") < out.index("out 0000")  # the pipe ordering, not the source's
    assert out.endswith("no newline at the end")


@pytest.mark.parametrize(
    "ending",
    [
        "sys.exit(0)",
        "sys.exit(3)",
        "sys.exit()",
        "sys.exit(True)",
        "sys.exit(-1)",
        "sys.exit(256 + 7)",
        "sys.exit('gave up: no such config')",
        "sys.exit(['a', 'list'])",
        "raise SystemExit(2)",
        "os._exit(5)",
        "pass",
    ],
)
def test_exit_status(tmp_path, ending):
    _both(
        tmp_path,
        f"""
        import os, sys
        print("before")
        print("on stderr", file=sys.stderr)
        {ending}
        """,
    )


def test_an_uncaught_exception_reads_the_same(tmp_path):
    rc, out = _both(
        tmp_path,
        """
        def inner(x):
            return {"a": 1}[x]

        def outer():
            try:
                inner("missing")
            except KeyError as exc:
                raise RuntimeError("projection failed") from exc

        print("partial output")
        outer()
        """,
    )
    assert rc == 1
    assert "Traceback (most recent call last)" in out and "RuntimeError: projection failed" in out
    assert "runpy" not in out and "fork_server" not in out


def test_a_syntax_error_reads_the_same(tmp_path):
    rc, out = _both(tmp_path, "print('ok')\ndef broken(:\n    pass\n")
    assert rc == 1 and "SyntaxError" in out and "Traceback" not in out


def test_an_error_in_an_imported_module_reads_the_same(tmp_path):
    (tmp_path / "broken_dep.py").write_text("def broken(:\n    pass\n")
    rc, out = _both(tmp_path, "print('before the import')\nimport broken_dep\n")
    assert rc == 1 and "SyntaxError" in out and out.startswith("before the import\nTraceback")
    (tmp_path / "broken_dep.py").write_text("import no_such_module_anywhere\n")
    rc, out = _both(tmp_path, "import broken_dep\n")
    assert rc == 1 and "ModuleNotFoundError: No module named 'no_such_module_anywhere'" in out


def test_a_missing_script_is_left_to_the_interpreter(tmp_path):
    server = fork_server.ForkServer(str(tmp_path / "gone.py"), str(tmp_path), dict(os.environ), preload=())
    try:
        assert server.run([], 60) is None
        assert server.proc is None  # not even started
    finally:
        server.close()


def test_atexit_handlers_and_buffered_output_are_flushed(tmp_path):
    rc, out = _both(
        tmp_path,
        """
        import atexit, logging, sys
        atexit.register(lambda: print("atexit: first registered, runs last"))
        atexit.register(lambda: sys.stderr.write("atexit: on stderr\\n"))
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        logging.getLogger("x").info("logged")
        print("buffered until exit", end="")
        """,
    )
    assert rc == 0 and "atexit: first registered, runs last" in out and "INFO logged" in out


def test_output_written_through_c_stdio_is_not_lost(tmp_path):
    """Native code prints through libc's buffer, which only ``exit()`` flushes."""
    rc, out = _both(
        tmp_path,
        """
        import ctypes
        libc = ctypes.CDLL(None)
        print("python first")
        libc.puts(b"from C stdio")
        print("python last")
        """,
    )
    assert rc == 0 and "from C stdio" in out


def test_a_non_daemon_thread_is_waited_for(tmp_path):
    rc, out = _both(
        tmp_path,
        """
        import threading, time
        def late():
            time.sleep(0.3)
            print("thread finished")
        threading.Thread(target=late).start()
        print("main done")
        """,
    )
    assert rc == 0 and "thread finished" in out


def test_a_child_process_of_the_run_inherits_its_output(tmp_path):
    rc, out = _both(
        tmp_path,
        """
        import subprocess, sys
        print("before child", flush=True)
        subprocess.run([sys.executable, "-c", "print('from the child')"], check=True)
        print("after child")
        """,
    )
    assert rc == 0 and out.splitlines() == ["before child", "from the child", "after child"]


def test_a_run_that_overruns_is_killed_and_reported_as_a_timeout(tmp_path):
    body = """
        import sys, time
        print("started", flush=True)
        time.sleep(30)
        print("never printed")
        """
    script = _script(tmp_path, body)
    env = dict(os.environ)
    t0 = time.time()
    fresh = _fresh(script, [], tmp_path, env, timeout=1.5)
    forked = _forked(script, [], tmp_path, env, timeout=1.5)
    assert forked == fresh == (124, "started\n")
    assert time.time() - t0 < 20


# ---------------------------------------------------------------------------
# What a run sees
# ---------------------------------------------------------------------------


def test_the_environment_is_the_one_given(tmp_path):
    env = dict(os.environ, PRIMUS_TP="4", NNODES="8")
    env.pop("PRIMUS_EP", None)
    rc, out = _both(
        tmp_path,
        """
        import os
        print(os.environ.get("PRIMUS_TP"), os.environ.get("NNODES"), os.environ.get("PRIMUS_EP"))
        """,
        env=env,
    )
    assert out == "4 8 None\n"


def test_each_run_starts_from_scratch(tmp_path):
    """Nothing a run does to the interpreter is there for the next one."""
    script = _script(
        tmp_path,
        """
        import builtins, os, sys
        import helper
        print("seen before:", getattr(builtins, "_marker", None), os.environ.get("LEFT_BEHIND"), helper.calls)
        builtins._marker = "set by an earlier run"
        os.environ["LEFT_BEHIND"] = "yes"
        helper.calls += 1
        sys.argv.append("mutated")
        """,
    )
    (tmp_path / "helper.py").write_text("calls = 0\n")
    server = fork_server.ForkServer(script, str(tmp_path), dict(os.environ), preload=())
    try:
        first = server.run([], 60)
        second = server.run([], 60)
    finally:
        server.close()
    assert first[:2] == second[:2] == (0, "seen before: None None 0\n")


def test_edits_to_the_script_and_its_modules_are_picked_up(tmp_path):
    """Only third-party modules are loaded ahead of time; the repository's own are not."""
    script = _script(tmp_path, "import helper\nprint('script v1', helper.VALUE)\n")
    (tmp_path / "helper.py").write_text("VALUE = 'helper v1'\n")
    server = fork_server.ForkServer(script, str(tmp_path), dict(os.environ), preload=())
    try:
        assert server.run([], 60)[1] == "script v1 helper v1\n"
        (tmp_path / "helper.py").write_text("VALUE = 'helper v2, longer so the size differs'\n")
        assert server.run([], 60)[1] == "script v1 helper v2, longer so the size differs\n"
        (tmp_path / "main.py").write_text("import helper\nprint('script v2', helper.VALUE[:9])\n")
        assert server.run([], 60)[1] == "script v2 helper v2\n"
    finally:
        server.close()


def test_a_preloaded_module_is_already_imported_in_the_run(tmp_path):
    (tmp_path / "heavy_dep.py").write_text("import time\nLOADED_AT = time.time()\n")
    script = _script(
        tmp_path,
        """
        import sys
        print("preloaded", "heavy_dep" in sys.modules)
        import heavy_dep
        print(heavy_dep.LOADED_AT)
        """,
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    server = fork_server.ForkServer(script, str(tmp_path), env, preload=("heavy_dep",))
    try:
        a, b = server.run([], 60), server.run([], 60)
    finally:
        server.close()
    assert a[1].startswith("preloaded True\n") and a[1] == b[1]  # one import, in the server


def test_a_missing_preload_module_is_skipped(tmp_path):
    script = _script(tmp_path, "import sys\nprint('no_such_module_xyz' in sys.modules)\n")
    rc, out = _forked(script, [], tmp_path, dict(os.environ), preload=("no_such_module_xyz",))
    assert (rc, out) == (0, "False\n")


# ---------------------------------------------------------------------------
# When the server cannot be trusted, the caller is told so
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module_body,why",
    [
        ("print('loading...')\n", "printed"),
        ("import sys\nsys.stderr.write('warning: something\\n')\n", "printed"),
        ("raise RuntimeError('broken install')\n", "broken install"),
        (
            "import threading, time\nthreading.Thread(target=time.sleep, args=(60,), daemon=True).start()\n",
            "threads",
        ),
    ],
)
def test_a_preload_that_misbehaves_makes_the_server_unusable(tmp_path, module_body, why):
    (tmp_path / "noisy_dep.py").write_text(module_body)
    script = _script(tmp_path, "print('ran')\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    server = fork_server.ForkServer(script, str(tmp_path), env, preload=("noisy_dep",))
    try:
        assert server.run([], 60) is None
        assert why in server.unusable
        assert server.run([], 60) is None  # and it stays that way
    finally:
        server.close()


def test_a_server_that_dies_hands_the_run_back(tmp_path):
    script = _script(tmp_path, "print('ran')\n")
    server = fork_server.ForkServer(script, str(tmp_path), dict(os.environ), preload=())
    try:
        assert server.run([], 60)[:2] == (0, "ran\n")
        server.proc.kill()
        server.proc.wait()
        # A dead server is restarted once; the run still succeeds.
        assert server.run([], 60)[:2] == (0, "ran\n")
    finally:
        server.close()


def test_the_switch_turns_it_off(tmp_path, monkeypatch):
    script = _script(tmp_path, "print('ran')\n")
    env = dict(os.environ)
    assert fork_server.run_python_script(script, [], str(tmp_path), env, 60)[:2] == (0, "ran\n")
    monkeypatch.setenv(fork_server.ENV_SWITCH, "0")
    assert fork_server.run_python_script(script, [], str(tmp_path), env, 60) is None


def test_a_different_environment_gets_its_own_server(tmp_path):
    script = _script(tmp_path, "import os\nprint(os.environ.get('WHICH'))\n")
    a = dict(os.environ, WHICH="a")
    b = dict(os.environ, WHICH="b")
    c = dict(os.environ, WHICH="c")
    for env, want in ((a, "a\n"), (b, "b\n"), (a, "a\n"), (c, "c\n"), (b, "b\n")):
        assert fork_server.run_python_script(script, [], str(tmp_path), env, 60)[1] == want
    assert len(fork_server._SERVERS) <= fork_server._MAX_SERVERS


# ---------------------------------------------------------------------------
# Which evaluator commands go through it
# ---------------------------------------------------------------------------


def _cli(tmp_path: Path) -> str:
    cli = tmp_path / "primus" / "cli"
    cli.mkdir(parents=True, exist_ok=True)
    main = cli / "main.py"
    main.write_text("import sys\nprint('cli', sys.argv[1:])\nsys.exit(4)\n")
    return str(main)


def test_only_simulate_projections_are_eligible(tmp_path):
    main = _cli(tmp_path)
    py = sys.executable
    perf = [py, main, "projection", "performance", "--config", "c.yaml", "--profiling-mode", "simulate"]
    mem = [py, main, "projection", "memory", "--config", "c.yaml", "--memory-mode", "simulate"]
    assert ev_mod._warm_run_argv(perf, {}) == (main, perf[2:])
    assert ev_mod._warm_run_argv(mem, {}) == (main, mem[2:])

    bench = [py, main, "projection", "performance", "--config", "c.yaml", "--profiling-mode", "benchmark"]
    launcher = [py, "-m", "torch.distributed.run", "--standalone", main, "projection", "performance"]
    mem_bench = [py, main, "projection", "memory", "--config", "c.yaml", "--memory-mode", "benchmark"]
    mem_artifact = mem + ["--load-benchmark", "bench.json"]
    mem_default = [py, main, "projection", "memory", "--config", "c.yaml"]
    other_python = ["/usr/bin/some-other-python", *perf[1:]]
    other_script = [py, str(tmp_path / "train.py"), *perf[2:]]
    train = [py, main, "train", "pretrain", "--config", "c.yaml"]
    for cmd in (bench, launcher, mem_bench, mem_artifact, mem_default, other_python, other_script, train):
        assert ev_mod._warm_run_argv(cmd, {}) is None, cmd
    # The CLI's output filter works on file descriptors and is installed before its imports.
    assert ev_mod._warm_run_argv(perf, {"PRIMUS_LOG_SUPPRESSION": "1"}) is None
    assert ev_mod._warm_run_argv(perf, {"PRIMUS_LOG_SUPPRESSION": "0"}) == (main, perf[2:])


def test_the_evaluators_run_gives_the_same_answer_either_way(tmp_path, monkeypatch):
    main = _cli(tmp_path)
    cmd = [sys.executable, main, "projection", "memory", "--config", "c.yaml", "--memory-mode", "simulate"]
    env = dict(os.environ)
    monkeypatch.setenv(fork_server.ENV_SWITCH, "0")
    rc0, out0, _ = ev_mod._run(cmd, tmp_path, env, 60)
    assert not fork_server._SERVERS
    monkeypatch.setenv(fork_server.ENV_SWITCH, "1")
    monkeypatch.setattr(fork_server, "PRELOAD", ())
    rc1, out1, _ = ev_mod._run(cmd, tmp_path, env, 60)
    assert len(fork_server._SERVERS) == 1
    assert (rc1, out1) == (rc0, out0) == (4, f"cli {cmd[2:]}\n")


def test_an_unusable_server_falls_back_to_a_subprocess(tmp_path, monkeypatch):
    main = _cli(tmp_path)
    (tmp_path / "noisy_dep.py").write_text("print('loading...')\n")
    cmd = [sys.executable, main, "projection", "memory", "--config", "c.yaml", "--memory-mode", "simulate"]
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    real = fork_server.ForkServer

    def noisy(script, cwd, env, preload=("noisy_dep",)):
        return real(script, cwd, env, preload=("noisy_dep",))

    monkeypatch.setattr(fork_server, "ForkServer", noisy)
    rc, out, _ = ev_mod._run(cmd, tmp_path, env, 60)
    assert (rc, out) == (4, f"cli {cmd[2:]}\n")
    assert next(iter(fork_server._SERVERS.values())).unusable
