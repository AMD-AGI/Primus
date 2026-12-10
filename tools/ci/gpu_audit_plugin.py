###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""pytest plugin (`-p gpu_audit_plugin`) recording each test's GPU use in this process for gpu_audit.py.

With GPU_AUDIT_DIR set, each process appends one JSON line per test to <dir>/tests-<pid>.jsonl: start
and end time, xdist worker, whether torch had initialized the GPU before and after the test, and per
visible device the bytes the caching allocator handed out during the test and its peak so far. It
only reads allocator counters (never resets them), and never imports torch or initializes the GPU
itself. While a test runs, <dir>/current/<pid> holds its node id and PRIMUS_AUDIT_TEST is set, so
gpu_audit.py can attribute the GPU memory of the processes the test starts.
"""

import json
import os
import sys
import time

import pytest

DIR = os.environ.get("GPU_AUDIT_DIR")


def _write(path, text, mode=os.O_WRONLY | os.O_CREAT | os.O_APPEND):
    fd = os.open(path, mode, 0o644)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)


def _gpu_state():
    """(initialized, {device: (bytes allocated so far, peak allocated)}) without initializing the GPU."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return False, {}
        devices = {}
        for d in range(torch.cuda.device_count()):
            stats = torch.cuda.memory_stats(d)
            devices[d] = (
                stats.get("allocated_bytes.all.allocated", 0),
                stats.get("allocated_bytes.all.peak", 0),
            )
        return True, devices
    except Exception:
        return False, {}


def _phase(item):
    if "tests/trainer/" in item.nodeid:
        return "model"
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return "parallel"
    return "serial" if item.config.getoption("--dist-only", default=False) else "single"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not DIR:
        yield
        return
    current = os.path.join(DIR, "current", str(os.getpid()))
    os.makedirs(os.path.dirname(current), exist_ok=True)
    _write(current, item.nodeid, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.environ["PRIMUS_AUDIT_TEST"] = item.nodeid
    start, (init_before, before) = time.time(), _gpu_state()
    outcomes = {}
    item._gpu_audit_outcomes = outcomes
    try:
        yield
    finally:
        end, (init_after, after) = time.time(), _gpu_state()
        os.environ.pop("PRIMUS_AUDIT_TEST", None)
        _write(current, "", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        devices = {}
        for d, (allocated, peak) in after.items():
            allocated_before, peak_before = before.get(d, (0, 0))
            if allocated > allocated_before or peak > peak_before:
                devices[d] = {
                    "allocated_mib": round((allocated - allocated_before) / 2**20, 1),
                    "peak_mib": round(peak / 2**20, 1) if peak > peak_before else None,
                }
        record = {
            "test": item.nodeid,
            "phase": _phase(item),
            "worker": os.environ.get("PYTEST_XDIST_WORKER", "main"),
            "pid": os.getpid(),
            "visible": os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES"),
            "start": round(start, 2),
            "end": round(end, 2),
            "outcome": "/".join(f"{k}:{v}" for k, v in outcomes.items() if v != "passed") or "passed",
            "init_before": init_before,
            "init_after": init_after,
            "devices": devices,
        }
        _write(os.path.join(DIR, f"tests-{os.getpid()}.jsonl"), json.dumps(record) + "\n")
        _summarize(record, nextitem)


_module = {}


def _summarize(record, nextitem):
    """Appends a line per finished module (per test for tests/trainer) to <dir>/log.txt, which
    safe_job.py copies into the job log in case the workload is gone before the files are fetched."""
    module = record["test"].split("::")[0]
    visible = (record["visible"] or "").split(",")
    m = _module.setdefault(module, {"tests": 0, "secs": 0.0, "gpu_tests": 0, "gpus": set(), "peak": 0.0})
    m["tests"] += 1
    m["secs"] += record["end"] - record["start"]
    if record["devices"]:
        m["gpu_tests"] += 1
    for d, use in record["devices"].items():
        m["gpus"].add(visible[d] if d < len(visible) and visible[d] else str(d))
        m["peak"] = max(m["peak"], use["peak_mib"] or 0)
    name = record["test"] if record["phase"] == "model" else module
    if record["phase"] == "model" or nextitem is None or nextitem.nodeid.split("::")[0] != module:
        _module.pop(module)
        _write(
            os.path.join(DIR, "log.txt"),
            f"🔎 {record['phase']} {record['worker']} {name} tests={m['tests']} secs={m['secs']:.0f} "
            f"gpu_tests={m['gpu_tests']} gpus={','.join(sorted(m['gpus'])) or '-'} peak_mib={m['peak']:.0f}\n",
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if DIR and hasattr(item, "_gpu_audit_outcomes"):
        report = outcome.get_result()
        item._gpu_audit_outcomes[report.when] = report.outcome
