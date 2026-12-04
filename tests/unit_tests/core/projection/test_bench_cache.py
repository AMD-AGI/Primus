###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the layer-benchmark cache.

None of these needs a GPU: the benchmark itself is replaced by a stand-in that
edits the config the way the real one does and returns canned measurements.
What is pinned is everything around it -- what makes two benchmarks the same,
that a stored measurement comes back exactly as it was measured, that every
rank of a launch takes the same road, and that a cache hit leaves the caller's
state as a real benchmark would.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import itertools
import json
import os
import re
import time
from pathlib import Path

import pytest

from primus.core.launcher.parser import load_primus_config
from primus.core.projection.frameworks import normalize_primus_config
from primus.core.projection.hardware_calibration import calibration
from primus.core.projection.performance_projection import bench_cache
from primus.core.projection.performance_projection import projection as P

REPO = Path(__file__).resolve().parents[4]
CONFIGS = REPO / "examples" / "megatron" / "configs" / "MI300X"
DENSE = CONFIGS / "llama3.1_8B-BF16-pretrain.yaml"
MOE = CONFIGS / "deepseek_v3-BF16-pretrain.yaml"

# What a benchmark hands back, with the shapes that are easy to lose on disk:
# int layer indices at the top, a nested dict keyed by int TP size, a tuple,
# and the memory payload the artifact stores apart.
RESULTS = {
    0: {"type": "dense", "forward_time_ms": 13.0337553024292, "backward_time_ms": 25.675315856933594},
    "embedding": {"type": "embedding", "forward_time_ms": 0.05069899931550026, "shape": (2, 8192)},
    "_tp_allreduce_benchmark": {
        2: {"measured_median_ms": 2.887963056564331},
        4: {"measured_median_ms": 1.4775420427322388},
    },
    "_optimizer_benchmark": {"step_time_ms": 9.813796043395996, "samples_ms": [9.66, 9.78], "steps": 5},
    "_memory_benchmark": {"snapshots": [{"label": "post_setup", "allocated_bytes": 123}], "peak": 456},
}


def _args(config=DENSE, **extra):
    base = dict(config=str(config), data_path="./data", backend_path=None, export_path=None)
    base.update(extra)
    return argparse.Namespace(**base)


def _config(config=DENSE, **module_overrides):
    primus_config, _ = load_primus_config(_args(config), [])
    normalize_primus_config(primus_config)
    module = primus_config.get_module_config("pre_trainer")
    for name, value in module_overrides.items():
        setattr(module, name, value)
    return primus_config


def _shaped(primus_config=None):
    shaped = copy.deepcopy(primus_config or _config())
    P._shape_config_for_benchmark(shaped)
    return shaped


def _key(primus_config=None, overrides=(), args=None):
    return bench_cache.build_key(
        _shaped(primus_config), list(overrides), args or _args(), P._ARTIFACT_SCHEMA_VERSION
    )


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """Each test gets an empty store, a private meeting place and a single-rank environment."""
    for name in list(os.environ):
        if name.startswith("PRIMUS_BENCH_CACHE") or name in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv(bench_cache.DIR_ENV, str(tmp_path / "store"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(bench_cache.tempfile, "tempdir", None)
    yield
    # ``mode`` exports the flag for child processes; do not let it reach the next test.
    os.environ.pop(bench_cache.MODE_ENV, None)


# ---------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------


def test_on_unless_told_otherwise(monkeypatch):
    assert bench_cache.mode() == bench_cache.ON
    monkeypatch.setenv(bench_cache.MODE_ENV, "off")
    assert bench_cache.mode() == bench_cache.OFF
    monkeypatch.setenv(bench_cache.MODE_ENV, "0")
    assert bench_cache.mode() == bench_cache.OFF
    monkeypatch.setenv(bench_cache.MODE_ENV, "Refresh")
    assert bench_cache.mode() == bench_cache.REFRESH


def test_flag_wins_and_reaches_child_processes(monkeypatch):
    monkeypatch.setenv(bench_cache.MODE_ENV, "off")
    assert bench_cache.mode(argparse.Namespace(bench_cache="refresh")) == bench_cache.REFRESH
    # The bg=1 baseline is a subprocess started without the flag.
    assert os.environ[bench_cache.MODE_ENV] == "refresh"
    assert bench_cache.mode(argparse.Namespace(bench_cache=None)) == bench_cache.REFRESH


def test_a_mistyped_mode_is_an_error_not_a_guess(monkeypatch):
    monkeypatch.setenv(bench_cache.MODE_ENV, "of")
    with pytest.raises(ValueError, match="on, off, refresh"):
        bench_cache.mode()


def test_store_sits_beside_the_kernel_caches(monkeypatch, tmp_path):
    monkeypatch.delenv(bench_cache.DIR_ENV)
    monkeypatch.setenv("PRIMUS_CACHE_ROOT", "/workspace/cache_persist")
    assert bench_cache.directory() == Path("/workspace/cache_persist/bench_cache")
    monkeypatch.delenv("PRIMUS_CACHE_ROOT")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert bench_cache.directory() == tmp_path / "xdg" / "primus" / "bench_cache"
    monkeypatch.setenv(bench_cache.DIR_ENV, str(tmp_path / "mine"))
    assert bench_cache.directory() == tmp_path / "mine"


@pytest.mark.parametrize("suite", ["performance", "memory", "both"])
def test_every_suite_takes_the_flag(suite):
    from primus.cli.subcommands import projection as cli

    parser = argparse.ArgumentParser()
    cli.register_subcommand(parser.add_subparsers(dest="command"))
    args, _ = parser.parse_known_args(["projection", suite, "--config", "x.yaml"])
    assert args.bench_cache is None
    args, _ = parser.parse_known_args(["projection", suite, "--config", "x.yaml", "--bench-cache", "refresh"])
    assert args.bench_cache == "refresh"


# ---------------------------------------------------------------------------
# The key
# ---------------------------------------------------------------------------


def test_environment_keeps_what_could_matter_and_no_values():
    environ = {
        "NVTE_CK_USES_BWD_V3": "1",
        "SOME_KNOB_NOBODY_LISTED": "7",
        "WORLD_SIZE": "8",
        "RANK": "3",
        "LOCAL_RANK": "3",
        "MASTER_PORT": "1234",
        "TORCHELASTIC_ERROR_FILE": "/tmp/x/error.json",
        "PWD": "/somewhere",
        "SSH_TTY": "/dev/pts/4",
        "BASH_FUNC_LOG_INFO%%": "() { :; }",
        "PRIMUS_LOG_LEVEL": "DEBUG",
        "PRIMUS_BENCH_CACHE": "refresh",
        "HF_TOKEN": "hf_abcdefghijklmnop",
        "WANDB_API_KEY": "0123456789abcdef",
        "MY_SERVICE_SECRET": "hunter2hunter2",
    }
    fp = bench_cache.environment_fingerprint(environ)
    assert set(fp) == {"NVTE_CK_USES_BWD_V3", "SOME_KNOB_NOBODY_LISTED", "WORLD_SIZE"}
    assert not set(environ.values()) & set(fp.values())
    assert fp != bench_cache.environment_fingerprint({**environ, "SOME_KNOB_NOBODY_LISTED": "8"})
    assert fp == bench_cache.environment_fingerprint({**environ, "RANK": "0", "SSH_TTY": "/dev/pts/9"})


def test_environment_ignore_list_can_be_extended():
    environ = {"JOB_SCRATCH": "/scratch/123", "CI_RUN_7": "x", "KEEP": "1"}
    environ[bench_cache.IGNORE_ENV_ENV] = "JOB_SCRATCH, CI_*"
    assert set(bench_cache.environment_fingerprint(environ)) == {"KEEP"}


def test_key_is_stable_and_names_the_part_that_moved(monkeypatch):
    base = _key()
    assert _key().parts == base.parts
    assert base.filename == f"{base.config_id}-{base.full_id}.json"

    def moved(other):
        return {part for part in bench_cache.Key.PARTS if other.parts[part] != base.parts[part]}

    assert moved(_key(_config(micro_batch_size=7))) == {"config"}
    assert moved(_key(overrides=["--seq_length", "4096"])) == {"config"}
    assert moved(_key(args=_args(skip_hw_calibration=True))) == {"args"}
    assert moved(_key(args=_args(profile_only=True))) == {"args"}
    assert moved(_key(args=_args(data_path="/elsewhere"))) == {"args"}
    # The calibration stored with the measurement is relative to this clock model.
    assert moved(_key(args=_args(gemm_backend="another"))) == {"args"}
    assert moved(_key(args=_args(gpu_arch="mi355x"))) == {"args"}
    monkeypatch.setenv("NVTE_SOME_KERNEL_SWITCH", "1")
    assert moved(_key()) == {"env"}


def test_no_overrides_is_one_thing_however_it_is_spelled():
    # Performance passes the parsed dict, memory the raw list; empty, they mean the same.
    for empty in ({}, None):
        other = bench_cache.build_key(_shaped(), empty, _args(), P._ARTIFACT_SCHEMA_VERSION)
        assert other.filename == _key(overrides=[]).filename
    assert _key(overrides=["--seq_length", "4096"]).filename != _key().filename


def test_what_only_the_projection_reads_is_not_in_the_key():
    base = _key()
    # Where to project to, how to schedule the pipeline, where to write: all after the benchmark.
    other = _key(
        args=_args(
            config="/tmp/a/copy/of/the/same.yaml",
            target_nodes=64,
            pipeline_schedule_algorithm="zerobubble",
            save_benchmark="/tmp/artifact.json",
            hardware_config="hw.yaml",
            skip_hw_calibration=False,
        )
    )
    assert other.parts == base.parts
    assert other.filename == base.filename


def test_fields_the_benchmark_overrides_do_not_split_the_key():
    assert (
        _key(_config(overlap_grad_reduce=True)).filename == _key(_config(overlap_grad_reduce=False)).filename
    )
    # Megatron works its data-parallel size out again from the world size.
    assert _key(_config(data_parallel_size=4)).filename == _key(_config(data_parallel_size=8)).filename
    assert _key(_config(micro_batch_size=3)).filename != _key().filename
    assert _key(_config(tensor_model_parallel_size=2)).filename != _key().filename


def test_the_benchmark_reads_no_argument_the_key_leaves_out():
    """A guard: an argument the benchmark starts reading must be added to ``BENCH_ARGS``."""
    from primus.core.runtime import train_runtime

    sources = [
        inspect.getsource(P._run_layer_benchmark),
        inspect.getsource(P._run_hardware_calibration),
        inspect.getsource(P._build_runtime_primus_config),
        inspect.getsource(calibration.calibration_skip_reason),
        inspect.getsource(train_runtime),
    ]
    read = set()
    for source in sources:
        read |= set(re.findall(r"\bargs\.([a-z_]+)", source))
        read |= set(re.findall(r"getattr\(\s*(?:self\.)?args,\s*\"([a-z_]+)\"", source))
    # `config` is a path whose parsed content is in the key; `trainer_class` is the legacy train entry point's.
    assert read - {"config", "trainer_class"} <= set(bench_cache.BENCH_ARGS), sorted(read)


def test_code_fingerprint_follows_edits(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "sub" / "b.py").write_text("y = 2\n")
    (pkg / "notes.txt").write_text("not code\n")
    first = bench_cache._source_digest(str(pkg))
    (pkg / "notes.txt").write_text("still not code\n")
    os.utime(pkg / "a.py", (1, 1))
    assert bench_cache._source_digest(str(pkg)) == first  # content, not timestamps
    (pkg / "sub" / "b.py").write_text("y = 3\n")
    assert bench_cache._source_digest(str(pkg)) != first
    (pkg / "sub" / "b.py").write_text("y = 2\n")
    assert bench_cache._source_digest(str(pkg)) == first
    assert bench_cache._source_digest(str(pkg), skip=("sub",)) != first


def _install(site, version="1.0", body="x = 1\n"):
    """A minimal installed distribution ``fakekernels`` under *site*."""
    pkg = site / "fakekernels"
    info = site / f"fakekernels-{version}.dist-info"
    pkg.mkdir(parents=True, exist_ok=True)
    info.mkdir(exist_ok=True)
    (pkg / "__init__.py").write_text(body)
    (pkg / "_C.so").write_bytes(b"\x7fELF")
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: fakekernels\nVersion: {version}\n")
    (info / "top_level.txt").write_text("fakekernels\n")
    (info / "RECORD").write_text("fakekernels/__init__.py,,\nfakekernels/_C.so,,\n")
    bench_cache._distributions_by_package.cache_clear()
    return pkg


def test_a_kernel_package_is_stamped_by_what_was_installed(monkeypatch, tmp_path):
    site = tmp_path / "site"
    pkg = _install(site)
    monkeypatch.syspath_prepend(str(site))
    try:
        stamp = bench_cache._installed_stamp("fakekernels", str(pkg))
        assert stamp.startswith("fakekernels==1.0:2:")

        # Kernels compiled on demand land in the package directory; they are not part of the install.
        (pkg / "jit").mkdir()
        (pkg / "jit" / "module_moe_sorting.so").write_bytes(b"\x7fELF" * 100)
        (pkg / "jit" / "build.py").write_text("generated = True\n")
        assert bench_cache._installed_stamp("fakekernels", str(pkg)) == stamp

        # A rebuilt extension or an edited source file is.
        (pkg / "_C.so").write_bytes(b"\x7fELF rebuilt")
        rebuilt = bench_cache._installed_stamp("fakekernels", str(pkg))
        assert rebuilt != stamp
        (pkg / "__init__.py").write_text("x = 2  # edited in place\n")
        assert bench_cache._installed_stamp("fakekernels", str(pkg)) != rebuilt
    finally:
        bench_cache._distributions_by_package.cache_clear()


def test_a_package_without_an_install_record_is_stamped_by_source(tmp_path):
    pkg = tmp_path / "checkout" / "notinstalled"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("x = 1\n")
    stamp = bench_cache._installed_stamp("notinstalled", str(pkg))
    assert stamp.startswith("source:")
    (pkg / "__init__.py").write_text("x = 2\n")
    assert bench_cache._installed_stamp("notinstalled", str(pkg)) != stamp


def test_hardware_fingerprint_names_the_host_when_it_cannot_see_gpus(monkeypatch):
    monkeypatch.setattr(bench_cache.os, "listdir", lambda path: [])
    fp = bench_cache.hardware_fingerprint()
    assert fp["gpus"] == [] and fp["host"]


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


def _store(key, results=RESULTS, seconds=41.0):
    reduction_info = {"benchmark_tp": 1, "benchmark_pp": 1, "benchmark_ep": 1, "benchmark_gpus": 8}
    return bench_cache.store(
        bench_cache.directory(),
        key,
        results,
        seconds,
        lambda path: P._save_profiling_results(results, reduction_info, path),
        lambda path: P._load_profiling_results(path)[0],
    )


def _load(path):
    return bench_cache.load(path, lambda p: P._load_profiling_results(p)[0])


def test_a_stored_measurement_comes_back_as_measured():
    key = _key()
    path, why = _store(key)
    assert path == bench_cache.directory() / key.filename and why == ""

    results, block = _load(path)
    assert bench_cache.same_data(results, RESULTS)
    # The lookups the projection does by number still find their entry.
    assert results["_tp_allreduce_benchmark"][2]["measured_median_ms"] == 2.887963056564331
    assert results[0]["forward_time_ms"] == RESULTS[0]["forward_time_ms"]
    assert block["bench_seconds"] == 41.0 and block["host"]

    # --load-benchmark reads the same file through the plain loader, which finds them too.
    plain, _ = P._load_profiling_results(str(path))
    assert bench_cache.same_data(plain, RESULTS)
    assert plain["_tp_allreduce_benchmark"][2]["measured_median_ms"] == 2.887963056564331
    assert [p.name for p in bench_cache.directory().iterdir()] == [key.filename], "scratch files left behind"
    # A shared store is readable by the team, as far as the umask allows; not owner-only.
    umask = os.umask(0)
    os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask


def test_an_entry_is_an_ordinary_bench_artifact():
    path, _ = _store(_key())
    payload = P._load_artifact(str(path))
    assert payload["schema_version"] == P._ARTIFACT_SCHEMA_VERSION
    assert payload["memory_results"] == RESULTS["_memory_benchmark"]
    assert payload["metadata"]["benchmark_gpus"] == 8


def test_results_that_would_not_survive_are_not_kept():
    mixed = {**RESULTS, "_odd": {1: "a", "b": 2}}
    assert _store(_key(), mixed) == (None, "its results hold keys JSON cannot carry")
    in_a_list = {**RESULTS, "_odd": [{1: "a"}]}
    assert _store(_key(), in_a_list)[0] is None
    assert not list(bench_cache.directory().glob("*.json"))


def test_a_measurement_the_artifact_would_lose_part_of_is_not_kept():
    # The artifact writer keeps the memory payload only when it is a dict; anything it drops
    # would be missing on the next run, so the entry is checked by reading it back.
    lossy = {**RESULTS, "_memory_benchmark": ["not", "a", "dict"]}
    assert _store(_key(), lossy) == (None, "reading it back does not give the same results")
    assert not list(bench_cache.directory().iterdir())


def test_same_data_is_strict_about_numbers_and_loose_about_sequences():
    assert bench_cache.same_data({"a": (1, 2.5)}, {"a": [1, 2.5]})
    assert bench_cache.same_data(float("nan"), float("nan"))
    assert not bench_cache.same_data(1, 1.0)
    assert not bench_cache.same_data(1, True)
    assert not bench_cache.same_data({"a": 1}, {"a": 1, "b": 2})
    assert not bench_cache.same_data({2: 1}, {"2": 1})
    assert not bench_cache.same_data([1.0], [1.0000001])


def test_int_keys_are_restored_at_every_depth():
    measured = {0: {"by_tp": {2: {"by_size": {1024: 1.5}}}}, "flat": {"x": 1}}
    paths = bench_cache.int_keyed_paths(measured)
    assert sorted(paths) == [["0", "by_tp"], ["0", "by_tp", "2", "by_size"]]
    loaded = {0: json.loads(json.dumps(measured[0])), "flat": {"x": 1}}
    bench_cache.restore_int_keys(loaded, paths)
    assert loaded == measured


def test_lookup_finds_the_entry_and_explains_a_miss(monkeypatch):
    cache_dir = bench_cache.directory()
    key = _key()
    assert bench_cache.lookup(cache_dir, key) == (
        None,
        None,
        "this benchmark has not been measured here before",
    )
    path, _ = _store(key)
    found, payload, why = bench_cache.lookup(cache_dir, key)
    assert found == path and payload["cache"]["parts"] == key.parts and why == ""

    monkeypatch.setenv("NVTE_SOME_KERNEL_SWITCH", "1")
    found, _, why = bench_cache.lookup(cache_dir, _key())
    assert found is None
    assert "different environment (NVTE_SOME_KERNEL_SWITCH)" in why
    monkeypatch.delenv("NVTE_SOME_KERNEL_SWITCH")

    found, _, why = bench_cache.lookup(cache_dir, _key(args=_args(skip_hw_calibration=True)))
    assert found is None and "different arguments (skip_hw_calibration)" in why

    # Another benchmark config altogether has no neighbours to compare with.
    _, _, why = bench_cache.lookup(cache_dir, _key(_config(micro_batch_size=5)))
    assert why == "this benchmark has not been measured here before"


def test_an_old_entry_can_be_made_to_expire(monkeypatch):
    key = _key()
    path, _ = _store(key)
    payload = json.loads(path.read_text())
    payload["cache"]["created_unix"] = time.time() - 3 * 3600
    path.write_text(json.dumps(payload))

    assert bench_cache.lookup(bench_cache.directory(), key)[0] == path
    monkeypatch.setenv(bench_cache.MAX_AGE_ENV, "2")
    found, _, why = bench_cache.lookup(bench_cache.directory(), key)
    assert found is None and "3.0 h old" in why
    monkeypatch.setenv(bench_cache.MAX_AGE_ENV, "4")
    assert bench_cache.lookup(bench_cache.directory(), key)[0] == path


def test_a_damaged_or_foreign_file_is_not_an_entry(tmp_path):
    key = _key()
    path, _ = _store(key)
    path.write_text(path.read_text()[:200])
    assert bench_cache.read_entry(path) is None
    assert bench_cache.lookup(bench_cache.directory(), key)[0] is None
    with pytest.raises(ValueError, match="not a readable bench-cache entry"):
        _load(path)
    # A plain --save-benchmark artifact dropped into the store is not trusted as an entry.
    P._save_profiling_results(RESULTS, {}, str(path))
    assert bench_cache.read_entry(path) is None


# ---------------------------------------------------------------------------
# One decision per launch
# ---------------------------------------------------------------------------


def _as_rank(monkeypatch, rank, world_size=8, port="1234", benchmarks_so_far=0):
    """Become a fresh process of *rank*, one that has reached *benchmarks_so_far* benchmarks."""
    monkeypatch.setattr(bench_cache, "_CALLS", itertools.count(benchmarks_so_far))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world_size))
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", port)


def test_a_single_process_needs_no_meeting_place(tmp_path):
    session = bench_cache.open_session(_args(), rank=0)
    assert session.world_size == 1 and session.decision_path is None
    session.publish(tmp_path / "entry.json")
    assert not list(tmp_path.glob("primus_bench_cache_*"))


def test_off_means_no_session(monkeypatch):
    monkeypatch.setenv(bench_cache.MODE_ENV, "off")
    assert bench_cache.open_session(_args(), rank=0) is None
    assert bench_cache.open_session(_args(bench_cache="on"), rank=0) is not None


def test_ranks_spread_over_hosts_do_not_use_the_cache(monkeypatch, capsys):
    _as_rank(monkeypatch, 0, world_size=16)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert bench_cache.open_session(_args(), rank=0) is None
    assert "Off for this run" in capsys.readouterr().out
    assert bench_cache.open_session(_args(), rank=5) is None
    assert capsys.readouterr().out == ""
    # Ranks started by something other than torchrun cannot be told to be on one host.
    monkeypatch.delenv("LOCAL_WORLD_SIZE")
    assert bench_cache.open_session(_args(), rank=0) is None


def test_other_ranks_follow_rank_zero(monkeypatch, tmp_path):
    _as_rank(monkeypatch, 0)
    rank0 = bench_cache.open_session(_args(), rank=0)
    _as_rank(monkeypatch, 3)
    rank3 = bench_cache.open_session(_args(), rank=3)
    assert rank0.decision_path == rank3.decision_path

    rank0.publish(None)
    assert rank3.follow(timeout=1) is None
    rank0.publish(tmp_path / "entry.json")
    assert rank3.follow(timeout=1) == str(tmp_path / "entry.json")

    # Another launch (another port) meets somewhere else.
    _as_rank(monkeypatch, 3, port="4321")
    assert bench_cache.open_session(_args(), rank=3).decision_path != rank0.decision_path


def test_a_second_benchmark_in_one_launch_has_its_own_decision(monkeypatch, tmp_path):
    _as_rank(monkeypatch, 0)
    first0 = bench_cache.open_session(_args(), rank=0)
    second0 = bench_cache.open_session(_args(), rank=0)
    assert first0.decision_path != second0.decision_path
    first0.publish(tmp_path / "first.json")

    # A rank that reaches the second benchmark before rank 0 decides must not act on the first decision.
    _as_rank(monkeypatch, 3, benchmarks_so_far=1)
    second3 = bench_cache.open_session(_args(), rank=3)
    assert second3.decision_path == second0.decision_path
    with pytest.raises(RuntimeError):
        second3.follow(timeout=0.3)
    second0.publish(None)
    assert second3.follow(timeout=1) is None


def test_a_decision_from_an_earlier_launch_is_not_followed(monkeypatch, tmp_path):
    _as_rank(monkeypatch, 0)
    rank0 = bench_cache.open_session(_args(), rank=0)
    rank0.publish(tmp_path / "stale.json")
    decision = json.loads(rank0.decision_path.read_text())
    # Written before this process existed: left over from a launch that used the same port.
    decision["boot_s"] = bench_cache._process_start() - 5.0
    rank0.decision_path.write_text(json.dumps(decision))

    _as_rank(monkeypatch, 3)
    rank3 = bench_cache.open_session(_args(), rank=3)
    with pytest.raises(RuntimeError, match="--bench-cache off"):
        rank3.follow(timeout=0.3)
    rank0.publish(None)
    assert rank3.follow(timeout=1) is None


def test_process_start_is_on_the_boot_clock():
    started, now = bench_cache._process_start(), bench_cache._boot_clock()
    assert started is not None and now is not None
    assert 0 <= now - started < 24 * 3600


# ---------------------------------------------------------------------------
# Around the benchmark
# ---------------------------------------------------------------------------


class _Bench:
    """Stands in for ``_run_layer_benchmark``: the same config edits, canned results."""

    def __init__(self, results=RESULTS):
        self.calls = 0
        self.results = results

    def __call__(self, primus_config, unknown_overrides, reduction_info=None, args=None):
        self.calls += 1
        training_config = P._shape_config_for_benchmark(primus_config)
        if reduction_info is not None:
            reduction_info["bench_training_config_summary"] = P._summarize_bench_training_config(
                training_config
            )
        return copy.deepcopy(self.results)


@pytest.fixture
def bench(monkeypatch):
    stand_in = _Bench()
    monkeypatch.setattr(P, "_run_layer_benchmark", stand_in)
    return stand_in


def _run(primus_config=None, args=None, reduction_info=None):
    primus_config = primus_config or _config()
    reduction_info = {"benchmark_gpus": 8} if reduction_info is None else reduction_info
    results = P._run_layer_benchmark_cached(primus_config, [], reduction_info, args=args or _args())
    return results, primus_config, reduction_info


def test_second_run_reads_what_the_first_measured(bench, capsys):
    measured, measured_config, measured_info = _run()
    out = capsys.readouterr().out
    assert bench.calls == 1
    assert "Measuring: this benchmark has not been measured here before." in out
    assert "Kept this measurement" in out

    reused, reused_config, reused_info = _run()
    out = capsys.readouterr().out
    assert bench.calls == 1, "the benchmark ran again"
    assert "Reusing the layer benchmark measured" in out and "--bench-cache refresh" in out

    # The caller cannot tell the two apart: results, config edits and reduction info all match.
    assert bench_cache.same_data(reused, measured)
    assert reused["_tp_allreduce_benchmark"][4] == measured["_tp_allreduce_benchmark"][4]
    assert vars(reused_config.get_module_config("pre_trainer")) == vars(
        measured_config.get_module_config("pre_trainer")
    )
    assert reused_info == measured_info and "bench_training_config_summary" in reused_info


def _launch(*cli):
    """``projection performance --profile-only`` through the real parser and launcher.

    ``--profile-only`` stops right after the benchmark, so this runs all of the
    launcher's own config handling -- CLI overrides, the reduction to the bench
    GPUs -- with only the benchmark replaced.
    """
    from primus.cli.subcommands import projection as cli_module

    parser = argparse.ArgumentParser()
    cli_module.register_subcommand(parser.add_subparsers(dest="command"))
    argv = ["projection", "performance", "--config", str(MOE), "--profile-only", *cli]
    args, overrides = parser.parse_known_args(argv)
    assert P._launch_projection(args, overrides) is None


def test_the_launcher_shares_one_measurement_between_targets(bench, monkeypatch):
    monkeypatch.setenv("GPUS_PER_NODE", "8")
    _launch()
    assert bench.calls == 1
    # Where to project to, and how deep a pipeline: the benchmark flattens the pipeline anyway.
    _launch("--target-nodes", "64")
    _launch("--pipeline_model_parallel_size", "4", "--target-nodes", "16")
    _launch("--pipeline_model_parallel_size", "2", "--pipeline-schedule-algorithm", "zerobubble")
    assert bench.calls == 1
    # What the benchmark does measure.
    _launch("--micro-batch-size", "3")
    assert bench.calls == 2
    _launch("--seq_length", "2048")
    assert bench.calls == 3
    _launch("--benchmark-gpus", "4")
    assert bench.calls == 4
    _launch("--micro-batch-size", "3", "--target-nodes", "64")
    assert bench.calls == 4


def test_another_target_reuses_the_measurement_and_another_benchmark_does_not(bench):
    _run()
    _run(args=_args(target_nodes=64, pipeline_schedule_algorithm="zerobubble"))
    assert bench.calls == 1
    _run(_config(micro_batch_size=3))
    assert bench.calls == 2
    _run(args=_args(skip_hw_calibration=True))
    assert bench.calls == 3
    assert len(list(bench_cache.directory().glob("*.json"))) == 3


def test_memory_projection_reuses_what_performance_measured(bench):
    # The memory parser has no --profile-only or --skip-hw-calibration; the benchmark is the same.
    _run(args=_args(profile_only=False, skip_hw_calibration=False, profiling_mode="benchmark"))
    memory_args = argparse.Namespace(
        config=str(DENSE), data_path="./data", backend_path=None, memory_mode="benchmark"
    )
    # ... and it hands the runtime its raw override list where performance hands the parsed dict.
    P._run_layer_benchmark_cached(_config(), {}, {"benchmark_gpus": 8}, args=memory_args)
    assert bench.calls == 1


def test_off_is_exactly_the_benchmark(bench, monkeypatch, capsys):
    monkeypatch.setenv(bench_cache.MODE_ENV, "off")
    for _ in range(2):
        results, _, _ = _run()
        assert bench_cache.same_data(results, RESULTS)
    assert bench.calls == 2
    assert not bench_cache.directory().exists()
    assert bench_cache.TAG not in capsys.readouterr().out


def test_refresh_measures_again_and_replaces_the_entry(bench, capsys):
    _run()
    bench.results = {**RESULTS, 0: {**RESULTS[0], "forward_time_ms": 99.0}}
    refreshed, _, _ = _run(args=_args(bench_cache="refresh"))
    assert bench.calls == 2 and refreshed[0]["forward_time_ms"] == 99.0
    assert "Measuring again" in capsys.readouterr().out
    os.environ.pop(bench_cache.MODE_ENV)  # the next run is an ordinary one

    reused, _, _ = _run()
    assert bench.calls == 2 and reused[0]["forward_time_ms"] == 99.0
    assert len(list(bench_cache.directory().glob("*.json"))) == 1


def test_a_hit_restores_the_calibrated_bandwidth(bench, monkeypatch):
    bench.results = {**RESULTS, "_hardware_calibration": {"device": {"name": "stub"}}}
    seen = []
    monkeypatch.setattr(P, "_apply_loaded_calibration", lambda saved, args, is_rank_0: seen.append(saved))
    _run()
    assert seen == [], "the benchmark applies its own calibration"
    _run()
    assert seen == [{"device": {"name": "stub"}}]


def test_a_store_that_cannot_be_written_costs_nothing_but_the_reuse(bench, monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "a_file"
    blocker.write_text("")
    monkeypatch.setenv(bench_cache.DIR_ENV, str(blocker / "below"))
    for _ in range(2):
        results, _, _ = _run()
        assert bench_cache.same_data(results, RESULTS)
    assert bench.calls == 2
    assert "This measurement was not kept" in capsys.readouterr().out


def test_trouble_building_the_key_still_tells_the_other_ranks(bench, monkeypatch, capsys):
    _as_rank(monkeypatch, 0)

    def broken(*a, **k):
        raise OSError("fingerprint failed")

    monkeypatch.setattr(bench_cache, "build_key", broken)
    results, _, _ = _run()
    assert bench.calls == 1 and bench_cache.same_data(results, RESULTS)
    assert "Not used for this run (OSError: fingerprint failed); measuring." in capsys.readouterr().out

    _as_rank(monkeypatch, 5)
    assert bench_cache.open_session(_args(), rank=5).follow(timeout=1) is None


def test_every_rank_of_a_launch_takes_the_same_road(bench, monkeypatch):
    # First launch: rank 0 finds nothing, so every rank benchmarks; only rank 0 stores.
    for rank in (0, 1, 7):
        _as_rank(monkeypatch, rank)
        _run()
    assert bench.calls == 3
    assert len(list(bench_cache.directory().glob("*.json"))) == 1

    # Second launch: rank 0 finds the entry, and the others read the same one without looking.
    builders = []
    real_build_key = bench_cache.build_key

    def build_key(*a, **k):
        builders.append(os.environ["RANK"])
        return real_build_key(*a, **k)

    monkeypatch.setattr(bench_cache, "build_key", build_key)
    for rank in (0, 1, 7):
        _as_rank(monkeypatch, rank)
        reused, _, _ = _run()
        assert bench_cache.same_data(reused, RESULTS)
    assert bench.calls == 3
    assert builders == ["0"]


@pytest.mark.parametrize("config", [DENSE, MOE], ids=["dense", "moe"])
def test_shaping_matches_what_the_real_benchmark_does_to_the_config(config, monkeypatch):
    """Run the real ``_run_layer_benchmark`` up to the model build and compare its edits."""

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    class Recorder:
        def __init__(self, rank=0):
            pass

        def snapshot(self, label):
            pass

    monkeypatch.setattr(P, "_run_hardware_calibration", lambda *a, **k: None)
    monkeypatch.setattr(P, "MemoryBenchmarkRecorder", Recorder)
    monkeypatch.setattr(P, "_build_runtime_primus_config", stop)

    real, real_info = _config(config), {}
    with pytest.raises(Stop):
        P._run_layer_benchmark(real, [], real_info, args=_args(config))

    shaped = _config(config)
    summary = P._summarize_bench_training_config(P._shape_config_for_benchmark(shaped))
    assert vars(shaped.get_module_config("pre_trainer")) == vars(real.get_module_config("pre_trainer"))
    assert summary == real_info["bench_training_config_summary"]
