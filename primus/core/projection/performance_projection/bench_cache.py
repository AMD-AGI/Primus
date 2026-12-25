###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Reuse layer-benchmark measurements between projection runs.

A benchmark-mode projection spends nearly all of its time building the model
and timing it on the GPUs.  What that measures depends on the bench-shaped
config, the software, the hardware and the environment -- not on the cluster
being projected to -- so a later run that would measure the same thing can
read the stored result instead.

A measurement is named by everything that could change it.  Whatever is not
known to be irrelevant is part of the name, so an unrecognised difference
costs a re-measurement and never a stale answer.

Under ``torchrun`` every rank has to take the same road: a rank that
benchmarks while its peers read the cache waits on collectives nobody joins.
Rank 0 alone decides and publishes the decision; the others follow it.
"""

from __future__ import annotations

import fnmatch
import functools
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import math
import os
import platform
import socket
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

TAG = "[Primus:Bench Cache]"

MODE_ENV = "PRIMUS_BENCH_CACHE"
DIR_ENV = "PRIMUS_BENCH_CACHE_DIR"
MAX_AGE_ENV = "PRIMUS_BENCH_CACHE_MAX_AGE_HOURS"
IGNORE_ENV_ENV = "PRIMUS_BENCH_CACHE_IGNORE_ENV"

ON, OFF, REFRESH = "on", "off", "refresh"
MODES = (ON, OFF, REFRESH)

_FORMAT = 1
_FOLLOW_TIMEOUT_S = 300.0

# The CLI arguments the benchmark itself reads: the calibration switches, the
# clock model the calibration is compared against (``--gemm-backend`` and, on
# a GPU without a built-in profile, ``--gpu-arch``), and what the runtime
# needs to build the model.  ``config`` is read too, but as a path whose
# parsed content is already in the key.  Every other argument acts on the
# config before the benchmark (and so is in the key through it) or on the
# projection after it.  A new argument the benchmark reads belongs here;
# ``test_bench_cache.py`` fails when the benchmark reads one that is missing.
BENCH_ARGS = (
    "backend_path",
    "data_path",
    "gemm_backend",
    "gpu_arch",
    "profile_only",
    "skip_hw_calibration",
)

# Environment variables that cannot change a measurement: which rank or launch
# this is, where the shell is, how it logs.  Everything else is in the key.
_ENV_IGNORED = (
    # this launch and this rank
    "RANK",
    "LOCAL_RANK",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_NAME",
    "NODE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_*",
    "SLURM_*",
    # the shell session
    "_",
    "PWD",
    "OLDPWD",
    "SHLVL",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "HOSTNAME",
    "PATH",
    "TMPDIR",
    "TERM",
    "TERM_*",
    "COLORTERM",
    "LANG",
    "LANGUAGE",
    "LC_*",
    "TZ",
    "DISPLAY",
    "WINDOWID",
    "MAIL",
    "EDITOR",
    "VISUAL",
    "PAGER",
    "LESS*",
    "LS_COLORS",
    "PS1",
    "HIST*",
    "SSH_*",
    "TMUX*",
    "XDG_*",
    "DBUS_*",
    "KRB5*",
    "VSCODE_*",
    "CURSOR_*",
    "GIT_*",
    "MOTD_SHOWN",
    "INVOCATION_ID",
    "JOURNAL_STREAM",
    "DEBIAN_FRONTEND",
    "container",
    # the launcher's own bookkeeping and logging
    "BASH_FUNC_*",
    "COLOR_*",
    "__PRIMUS_*",
    "PRIMUS_LOG_*",
    "PRIMUS_BENCH_CACHE*",
    # where downloads are cached, and who is asking
    "HF_*",
    "WANDB_*",
    "*TOKEN*",
    "*SECRET*",
    "*PASSWORD*",
    "*PASSWD*",
    "*CREDENTIAL*",
    "*API_KEY*",
)

# Compiled kernel libraries a rebuild can change without a version bump.
_KERNEL_PACKAGES = (
    "primus_turbo",
    "transformer_engine",
    "flash_attn",
    "aiter",
    "triton",
    "deep_ep",
    "mori",
    "jax",
    "flax",
    "optax",
)

# Config fields the backend derives again for itself, so the value in the YAML
# namespace never reaches the benchmark.  Megatron's ``validate_args`` sets
# ``data_parallel_size`` from the world size and the parallel sizes, which the
# key holds; the namespace's own value is derived before the benchmark's
# pipeline flattening and so differs between runs that measure the same thing.
_DERIVED_BY_BACKEND = {"megatron": ("data_parallel_size",)}

# The importable name of each framework's backend source tree.
_BACKEND_PACKAGES = {"megatron": "megatron", "torchtitan": "torchtitan", "maxtext": "MaxText"}


# ---------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------


def mode(args=None) -> str:
    """``on``, ``off`` or ``refresh``: ``--bench-cache``, else ``PRIMUS_BENCH_CACHE``, else on.

    The flag is copied into the environment so that the bg=1 baseline
    subprocess, which is started without it, behaves the same way.
    """
    flag = getattr(args, "bench_cache", None) if args is not None else None
    if flag:
        os.environ[MODE_ENV] = str(flag)
    value = (os.environ.get(MODE_ENV) or ON).strip().lower()
    if value in ("0", "false", "no"):
        value = OFF
    elif value in ("1", "true", "yes"):
        value = ON
    if value not in MODES:
        raise ValueError(f"{MODE_ENV} / --bench-cache must be one of {', '.join(MODES)}; got {value!r}")
    return value


def directory() -> Path:
    """Where measurements are kept: next to the kernel caches when the launcher set one up."""
    explicit = os.environ.get(DIR_ENV)
    if explicit:
        return Path(explicit).expanduser()
    root = os.environ.get("PRIMUS_CACHE_ROOT")
    if root:
        return Path(root) / "bench_cache"
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "primus" / "bench_cache"


def max_age_hours() -> Optional[float]:
    raw = os.environ.get(MAX_AGE_ENV)
    if not raw:
        return None
    hours = float(raw)
    return hours if hours > 0 else None


# ---------------------------------------------------------------------------
# The key
# ---------------------------------------------------------------------------


def _plain(obj: Any) -> Any:
    """*obj* as JSON-ready data: namespaces become dicts, anything exotic its ``repr``."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else repr(obj)
    if isinstance(obj, SimpleNamespace):
        return _plain(vars(obj))
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(repr(v) for v in obj)
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    return repr(obj)


def _digest(data: Any) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _env_ignored(name: str, extra: Tuple[str, ...] = ()) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _ENV_IGNORED + extra)


def environment_fingerprint(environ=None) -> Dict[str, str]:
    """``{name: digest of value}`` for every variable that could matter.

    Digests, not values: the fingerprint is written into the cache entry to
    explain a later miss, and the environment is no place to copy secrets from.
    """
    environ = os.environ if environ is None else environ
    extra = tuple(p.strip() for p in (environ.get(IGNORE_ENV_ENV) or "").split(",") if p.strip())
    return {name: _short(value) for name, value in sorted(environ.items()) if not _env_ignored(name, extra)}


def _read(path: str) -> Optional[str]:
    try:
        with open(path, errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def hardware_fingerprint() -> Dict[str, Any]:
    """The GPUs, CPU and kernel driver, read without waking a GPU.

    Asking torch would create a device context on GPUs this rank does not
    otherwise touch, which is exactly what a benchmark about to measure
    memory must not do.  A host whose GPUs cannot be told from sysfs is
    fingerprinted by name, so it shares measurements with no other.
    """
    gpus: List[str] = []
    drm = "/sys/class/drm"
    try:
        cards = sorted(c for c in os.listdir(drm) if c.startswith("card") and c[4:].isdigit())
    except OSError:
        cards = []
    for card in cards:
        dev = os.path.join(drm, card, "device")
        vendor, device = _read(os.path.join(dev, "vendor")), _read(os.path.join(dev, "device"))
        if not vendor or not device:
            continue
        gpus.append(
            ":".join(
                str(_read(os.path.join(dev, leaf)) or "")
                for leaf in ("vendor", "device", "revision", "mem_info_vram_total")
            )
        )
    cpu = None
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.lower().startswith("model name"):
            cpu = line.split(":", 1)[-1].strip()
            break
    fp: Dict[str, Any] = {
        "gpus": sorted(gpus),
        "cpu": cpu or platform.processor(),
        "cpus": os.cpu_count(),
        "kernel": platform.release(),
        "gpu_driver": _read("/sys/module/amdgpu/version") or _read("/sys/module/nvidia/version"),
    }
    if not gpus:
        fp["host"] = socket.gethostname()
    return fp


def _source_digest(root: str, skip: Tuple[str, ...] = ()) -> str:
    """Digest of every ``.py`` under *root*: any edit to the code changes it."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d != "__pycache__"
            and not d.startswith(".")
            and os.path.normpath(os.path.join(rel_dir, d)) not in skip
        )
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            try:
                with open(os.path.join(dirpath, name), "rb") as fh:
                    body = fh.read()
            except OSError:
                continue
            h.update(os.path.normpath(os.path.join(rel_dir, name)).encode())
            h.update(b"\0")
            h.update(hashlib.sha256(body).digest())
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def _distributions_by_package() -> Dict[str, List[str]]:
    try:
        return dict(importlib.metadata.packages_distributions())
    except Exception:
        return {}


def _installed_stamp(name: str, location: str) -> str:
    """What was installed as package *name*: its version and the files its installer recorded.

    Only recorded files count.  Kernel libraries compile on demand into their
    own package directory (aiter does), and a stamp that saw those files would
    change every time a benchmark met a new shape.  A package with no install
    record under *location* -- a source checkout on the path, an editable
    install -- is digested by source instead.
    """
    notes: List[str] = []
    recorded_here = 0
    root = os.path.realpath(location)
    for dist_name in sorted(_distributions_by_package().get(name, ())):
        try:
            dist = importlib.metadata.distribution(dist_name)
            files = dist.files or []
        except Exception:
            continue
        count = size = newest = 0
        for entry in files:
            if "__pycache__" in entry.parts or ".dist-info" in str(entry):
                continue
            try:
                path = os.path.realpath(dist.locate_file(entry))
                st = os.stat(path)
            except OSError:
                continue
            if path.startswith(root + os.sep):
                recorded_here += 1
            count += 1
            size += st.st_size
            newest = max(newest, st.st_mtime_ns)
        notes.append(f"{dist_name}=={dist.version}:{count}:{size}:{newest}")
    if not recorded_here and os.path.isdir(location):
        notes.append(f"source:{_source_digest(location)}")
    return "|".join(notes)


def _package_dir(name: str) -> Optional[str]:
    """Where top-level package *name* would be imported from, without importing it."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return next(iter(spec.submodule_search_locations), None)
    return spec.origin


def _version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def code_fingerprint(framework: str = "megatron", backend_path=None) -> Dict[str, Any]:
    """The software a measurement was taken with.

    Primus and the backend are source trees people edit in place, so they are
    digested by content.  ``primus/agents`` is left out: it drives projections
    and is never part of one.
    """
    import primus

    fp: Dict[str, Any] = {
        "python": platform.python_version(),
        "primus": _source_digest(os.path.dirname(os.path.abspath(primus.__file__)), skip=("agents",)),
    }

    if isinstance(backend_path, (list, tuple)):
        backend_path = backend_path[0] if backend_path else None
    backend_dir = (
        os.fspath(backend_path) if backend_path else _package_dir(_BACKEND_PACKAGES.get(framework, framework))
    )
    fp["backend"] = _source_digest(backend_dir) if backend_dir and os.path.isdir(backend_dir) else None

    torch = sys.modules.get("torch")
    if torch is not None:
        version = getattr(torch, "version", None)
        fp["torch"] = "|".join(
            str(v)
            for v in (
                getattr(torch, "__version__", None),
                getattr(version, "git_version", None),
                getattr(version, "hip", None),
                getattr(version, "cuda", None),
            )
        )
    else:
        fp["torch"] = _version("torch")

    for name in _KERNEL_PACKAGES:
        location = _package_dir(name)
        if location is not None:
            fp[name] = _installed_stamp(name, location)
    return fp


class Key:
    """What a measurement depends on, in named parts so a miss can say which part moved."""

    PARTS = ("config", "args", "env", "code", "hardware")

    def __init__(
        self, config: Any, args: Dict[str, Any], env: Dict[str, str], code: Dict[str, Any], hardware
    ):
        self.detail = {"args": args, "env": env, "code": code, "hardware": hardware}
        self.parts = {
            "config": _digest({"format": _FORMAT, "config": config}),
            "args": _digest(args),
            "env": _digest(env),
            "code": _digest(code),
            "hardware": _digest(hardware),
        }

    @property
    def config_id(self) -> str:
        return self.parts["config"][:16]

    @property
    def full_id(self) -> str:
        return _digest(self.parts)[:16]

    @property
    def filename(self) -> str:
        # Entries for one benchmark config sit together, so a miss can look at its neighbours.
        return f"{self.config_id}-{self.full_id}.json"


def build_key(shaped_primus_config, unknown_overrides, args, artifact_schema: int) -> Key:
    """Key of the benchmark that *shaped_primus_config* (bench-shaped already) would run."""
    module = shaped_primus_config.get_module_config("pre_trainer")
    exp = getattr(shaped_primus_config, "_exp", None)
    framework = str(getattr(module, "framework", None) or "megatron")
    fields = _plain(module)
    for name in _DERIVED_BY_BACKEND.get(framework, ()):
        fields.pop(name, None)
    config = {
        "artifact_schema": artifact_schema,
        "module": fields,
        "platform": _plain(getattr(exp, "platform", None)),
        # None, [] and {} all mean "no overrides"; the callers do not agree on which to pass.
        "overrides": _plain(unknown_overrides) or None,
    }
    # Unset, False and absent (the memory parser lacks some) are one and the same.
    bench_args = {name: _plain(getattr(args, name, None) or None) for name in BENCH_ARGS}
    return Key(
        config=config,
        args=bench_args,
        env=environment_fingerprint(),
        code=code_fingerprint(framework, getattr(args, "backend_path", None)),
        hardware=hardware_fingerprint(),
    )


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


def int_keyed_paths(obj: Any, path: Tuple[str, ...] = ()) -> Optional[List[List[str]]]:
    """Paths of the nested dicts keyed by ints, or ``None`` if JSON cannot carry *obj*.

    JSON turns every key into a string, and a consumer that looks a
    measurement up by number then finds nothing.  The paths let a loaded
    entry be given its int keys back; a dict mixing key types, or keyed by
    anything else, cannot be restored and is not cached.  The top level is
    skipped: the artifact loader restores its layer indices itself.
    """
    found: List[List[str]] = []
    if isinstance(obj, dict):
        if path:
            kinds = {type(k) for k in obj}
            if kinds == {int}:
                found.append(list(path))
            elif kinds - {str}:
                return None
        for k, v in obj.items():
            below = int_keyed_paths(v, path + (str(k),))
            if below is None:
                return None
            found.extend(below)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            if isinstance(v, (dict, list, tuple)):
                below = int_keyed_paths(v, path + ("[]",))
                if below is None or below:
                    # Int-keyed dicts inside lists have no stable path to restore them by.
                    return None
    return found


def restore_int_keys(results: Dict[Any, Any], paths: List[List[str]]) -> None:
    """Undo JSON's key stringification at *paths*, deepest first, in place."""
    for path in sorted(paths, key=len, reverse=True):
        parent, node = None, results
        for step in path:
            parent = node
            node = node.get(step) if isinstance(node, dict) else None
            if node is None and isinstance(parent, dict) and step.lstrip("-").isdigit():
                node = parent.get(int(step))
            if node is None:
                break
        if isinstance(node, dict) and parent is not None:
            leaf = path[-1]
            slot = leaf if leaf in parent else int(leaf)
            parent[slot] = {int(k): v for k, v in node.items()}


def same_data(a: Any, b: Any) -> bool:
    """Whether *a* and *b* hold the same measurements (a tuple and a list of the same items do)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_data(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_data(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # JSON keeps 1 and 1.0 apart, and so does this.
        if isinstance(a, float) != isinstance(b, float):
            return False
        return a == b or (a != a and b != b)
    return type(a) is type(b) and a == b


def _scratch_name(path: Path, suffix: str) -> Path:
    """A name beside *path* that no other process is using.

    Plain ``open`` rather than ``mkstemp``: its files are owner-only, and a
    store shared by a team should follow the umask like any other file.
    """
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}{suffix}")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = _scratch_name(path, ".tmp")
    try:
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_entry(path: Path) -> Optional[Dict[str, Any]]:
    """The entry at *path*, or ``None`` if it is missing, unreadable or not an entry."""
    try:
        with open(path) as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return None
    block = payload.get("cache") if isinstance(payload, dict) else None
    if not isinstance(block, dict) or block.get("format") != _FORMAT:
        return None
    if not isinstance(payload.get("profiling_results"), dict):
        return None
    return payload


def _differences(key: Key, block: Dict[str, Any]) -> str:
    """How *key* differs from the stored entry described by *block*, for a human."""
    stored_parts = block.get("parts") or {}
    stored_detail = block.get("detail") or {}
    notes = []
    for part in Key.PARTS:
        if stored_parts.get(part) == key.parts[part]:
            continue
        now, then = key.detail.get(part), stored_detail.get(part)
        if isinstance(now, dict) and isinstance(then, dict):
            names = sorted(k for k in now.keys() | then.keys() if now.get(k) != then.get(k))
            shown = ", ".join(names[:5]) + (f", +{len(names) - 5} more" if len(names) > 5 else "")
            notes.append(f"{_PART_NAMES[part]} ({shown})")
        else:
            notes.append(_PART_NAMES[part])
    return "; ".join(notes)


_PART_NAMES = {
    "config": "benchmark config",
    "args": "arguments",
    "env": "environment",
    "code": "software",
    "hardware": "hardware",
}


def _when(block: Dict[str, Any]) -> str:
    created = block.get("created_unix")
    if not isinstance(created, (int, float)):
        return "at an unknown time"
    return datetime.fromtimestamp(created, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def lookup(cache_dir: Path, key: Key) -> Tuple[Optional[Path], Optional[Dict[str, Any]], str]:
    """``(path, payload, why)``: the usable entry for *key*, or why there is none."""
    path = cache_dir / key.filename
    payload = read_entry(path)
    if payload is not None and payload["cache"].get("parts") == key.parts:
        limit = max_age_hours()
        age_h = (time.time() - float(payload["cache"].get("created_unix") or 0)) / 3600.0
        if limit is not None and age_h > limit:
            return None, None, f"the stored measurement is {age_h:.1f} h old, over {MAX_AGE_ENV}={limit:g}"
        return path, payload, ""

    # Same benchmark config, measured under other conditions: say which.
    neighbours = []
    try:
        for other in cache_dir.glob(f"{key.config_id}-*.json"):
            neighbours.append((other.stat().st_mtime, other))
    except OSError:
        pass
    for _, other in sorted(neighbours, reverse=True):
        stored = read_entry(other)
        if stored is None:
            continue
        diff = _differences(key, stored["cache"])
        if diff:
            return None, None, f"the one from {_when(stored['cache'])} was taken with a different {diff}"
    return None, None, "this benchmark has not been measured here before"


def store(
    cache_dir: Path,
    key: Key,
    results: Dict[Any, Any],
    seconds: float,
    write_artifact: Callable[[str], None],
    load_results: Callable[[str], Dict[Any, Any]],
) -> Tuple[Optional[Path], str]:
    """Keep *results* under *key*; ``(path, "")`` or ``(None, why not)``.

    The entry is the ordinary bench artifact (so ``--load-benchmark`` reads
    it) plus a ``cache`` block.  It is kept only if reading it back gives the
    projection the very data this run is about to use.
    """
    paths = int_keyed_paths(results)
    if paths is None:
        return None, "its results hold keys JSON cannot carry"

    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_dir / key.filename
    staging = os.fspath(_scratch_name(final, ".staging"))
    try:
        write_artifact(staging)
        with open(staging) as fh:
            payload = json.load(fh)
        payload["cache"] = {
            "format": _FORMAT,
            "parts": key.parts,
            "detail": key.detail,
            "int_keyed": paths,
            "created_unix": time.time(),
            "host": socket.gethostname(),
            "bench_seconds": round(float(seconds), 3),
        }
        _atomic_write_json(Path(staging), payload)
        reread = load_results(staging)
        restore_int_keys(reread, paths)
        if not same_data(reread, results):
            return None, "reading it back does not give the same results"
        os.replace(staging, final)
        return final, ""
    finally:
        try:
            os.unlink(staging)
        except OSError:
            pass


def load(path, load_results: Callable[[str], Dict[Any, Any]]) -> Tuple[Dict[Any, Any], Dict[str, Any]]:
    """``(profiling_results, cache block)`` of the entry at *path*, exactly as measured."""
    payload = read_entry(Path(path))
    if payload is None:
        raise ValueError(f"{path} is not a readable bench-cache entry")
    results = load_results(os.fspath(path))
    restore_int_keys(results, payload["cache"].get("int_keyed") or [])
    return results, payload["cache"]


def describe_hit(path: Path, block: Dict[str, Any]) -> List[str]:
    took = block.get("bench_seconds")
    took_note = f"; it took {took:.0f} s" if isinstance(took, (int, float)) else ""
    return [
        f"{TAG} Reusing the layer benchmark measured {_when(block)} on "
        f"{block.get('host') or 'an unknown host'}{took_note}.",
        f"{TAG}   entry: {path}",
        f"{TAG}   measure again with --bench-cache refresh; switch reuse off with --bench-cache off",
    ]


# ---------------------------------------------------------------------------
# One decision per launch
# ---------------------------------------------------------------------------


def _boot_clock() -> Optional[float]:
    try:
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    except (AttributeError, OSError):
        return None


def _process_start() -> Optional[float]:
    """When this process started, on the clock ``_boot_clock`` reads."""
    stat = _read(f"/proc/{os.getpid()}/stat")
    if not stat:
        return None
    try:
        # Fields after the "(comm)" one, which may itself hold spaces: starttime is the 22nd overall.
        return int(stat.rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
    except (IndexError, ValueError, OSError):
        return None


# How many benchmarks this process has reached.  Every rank runs the same code,
# so the count is the same on all of them and tells one benchmark's decision
# from the next one's when a launch runs more than one.
_CALLS = itertools.count()


def _decision_path(call: int) -> Optional[Path]:
    """The file this launch's ranks meet at for its *call*-th benchmark, or ``None`` if they cannot."""
    folder = Path(tempfile.gettempdir()) / f"primus_bench_cache_{os.getuid()}"
    try:
        folder.mkdir(mode=0o700, exist_ok=True)
    except OSError:
        return None
    if not os.access(folder, os.W_OK):
        return None
    launch = "|".join(
        (
            socket.gethostname(),
            os.environ.get("MASTER_ADDR", ""),
            os.environ.get("MASTER_PORT", ""),
            os.environ.get("WORLD_SIZE", "1"),
        )
    )
    return folder / f"decision_{_short(launch)}_{call}.json"


class Session:
    """The cache as one rank of one launch sees it."""

    def __init__(self, cache_mode: str, rank: int, world_size: int, decision_path: Optional[Path]):
        self.mode = cache_mode
        self.rank = rank
        self.world_size = world_size
        self.decision_path = decision_path
        self.cache_dir = directory()

    # -- rank 0 -------------------------------------------------------------

    def publish(self, entry: Optional[Path]) -> None:
        """Tell the other ranks whether to read *entry* or to benchmark (``None``)."""
        if self.world_size <= 1:
            return
        _atomic_write_json(
            self.decision_path,
            {"entry": os.fspath(entry) if entry else None, "boot_s": _boot_clock(), "pid": os.getpid()},
        )

    # -- the other ranks ----------------------------------------------------

    def follow(self, timeout: float = _FOLLOW_TIMEOUT_S) -> Optional[str]:
        """Rank 0's decision for this launch: the entry to read, or ``None`` to benchmark.

        A decision left behind by an earlier launch on the same port was
        written before this process existed, which is how it is told apart.
        """
        started = _process_start()
        deadline = time.monotonic() + timeout
        while True:
            try:
                with open(self.decision_path) as fh:
                    decision = json.load(fh)
                if float(decision["boot_s"]) >= started:
                    return decision["entry"]
            except (OSError, ValueError, KeyError, TypeError):
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"{TAG} rank {self.rank} waited {timeout:.0f} s for rank 0 to say whether this "
                    f"benchmark is read from the cache. Run with --bench-cache off (or {MODE_ENV}=off) "
                    "to benchmark without it."
                )
            time.sleep(0.1)


def open_session(args, rank: int) -> Optional[Session]:
    """A session if this rank can use the cache, else ``None`` (benchmark as if there were none).

    Every rank of a launch must get the same answer, so it rests only on
    what they share: the arguments, the environment and the host.
    """
    call = next(_CALLS)
    cache_mode = mode(args)
    if cache_mode == OFF:
        return None
    world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if world_size <= 1:
        return Session(cache_mode, rank, 1, None)

    why = None
    decision_path = None
    if os.environ.get("LOCAL_WORLD_SIZE") != str(world_size):
        why = "the benchmark's ranks are not all started by one torchrun on one host"
    elif _boot_clock() is None or _process_start() is None:
        why = "this platform cannot tell when a process started"
    else:
        decision_path = _decision_path(call)
        if decision_path is None:
            why = f"{tempfile.gettempdir()} is not writable"
    if why is not None:
        if rank == 0:
            print(f"{TAG} Off for this run: {why}.")
        return None
    return Session(cache_mode, rank, world_size, decision_path)
