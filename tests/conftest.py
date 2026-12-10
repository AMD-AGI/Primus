###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import os
import re
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent

# Each xdist worker gets its own GPU; this runs before pytest_configure below first touches HIP.
_XDIST_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _XDIST_WORKER:
    os.environ["HIP_VISIBLE_DEVICES"] = str(
        int(_XDIST_WORKER[2:]) % int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", 8))
    )

# A module that is not in tests/gpu_requirements.txt and starts processes, opens a process group or
# reaches past one GPU gets the whole node.
_MULTI_PROCESS = re.compile(
    r"torchrun|torch\.distributed\.run|mp\.spawn|multiprocessing|subprocess|MultiProcessTestCase"
    r"|init_process_group|device_count\(\)|cuda:[1-9]|MASTER_PORT"
)


def _warmup_aiter_nondeterministic_mha_bwd() -> None:
    """Load aiter's nondeterministic flash-attention backward kernel before TE.

    aiter and TransformerEngine both statically bundle composable_kernel
    (``ck_tile``). If ``transformer_engine`` is imported before aiter's
    nondeterministic ``mha_bwd`` JIT module is first loaded, that kernel's
    ``.so`` resolves its ck_tile host launch path against TE's (different) CK
    copy and launches with an invalid grid/block config -> at runtime the
    backward dies with::

        HIP Function Failed (.../ck_tile/host/kernel_launch.hpp,110)
        invalid configuration argument

    Triggering one tiny nondeterministic backward here (in the root conftest's
    ``pytest_configure``, before any test module imports TE) loads that kernel
    against aiter's own CK first, after which it stays correct for the rest of
    the session. The deterministic kernel is unaffected, so we only need to warm
    the nondeterministic variant. Best-effort: never let warmup break the suite.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return

        import math

        import primus_turbo.pytorch as pt

        q, k, v = (
            torch.randn(1, 8, 1, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            for _ in range(3)
        )
        out = pt.ops.flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=1.0 / math.sqrt(64),
            causal=False,
            window_size=(-1, -1),
            deterministic=False,
            return_lse=False,
        )
        out.float().sum().backward()
        torch.cuda.synchronize()
    except Exception:
        # Warmup is a best-effort mitigation; if aiter/CUDA is unavailable or
        # the API shifts, fall through silently and let the affected tests
        # surface their own errors.
        pass


def _selection_includes_megatron(config) -> bool:
    """True if the pytest selection could include a backends/megatron suite.

    Covers both the unit (``tests/unit_tests/backends/megatron``) and integration
    (``tests/integration_tests/backends/megatron``) trees: the diffusion
    integration tests run the same aiter attention backward and need the same
    crash mitigations (deepbind hook + warmup).

    Path-level heuristic only (does not inspect -k / -m); the mitigations are
    best-effort, so a conservative path check is sufficient. Fails OPEN: any
    detection error returns True, because a missed mitigation degrades to a hard
    mha_bwd crash, not just a slowdown.

    Uses ``config.args`` (populated post-parse, includes the default rootdir on
    a bare run) rather than ``config.getoption("file_or_dir")`` (empty on a bare
    run) -- do not "simplify" to the latter, it flips the empty-case semantics.
    """
    try:
        base = Path(__file__).resolve().parent
        megatron_dirs = (
            base / "unit_tests" / "backends" / "megatron",
            base / "integration_tests" / "backends" / "megatron",
        )
        args = list(getattr(config, "args", []) or [])
        if not args:
            return True  # whole-suite run (defensive; config.args is never empty)
        for arg in args:
            path = Path(str(arg).split("::", 1)[0]).resolve()
            for megatron_dir in megatron_dirs:
                # arg is the megatron dir, an ancestor of it, or a path inside it
                if (
                    path == megatron_dir
                    or megatron_dir.is_relative_to(path)
                    or path.is_relative_to(megatron_dir)
                ):
                    return True
        return False
    except Exception:
        # Fail open: never let a detection error suppress the crash-prevention mitigations.
        return True


@functools.lru_cache(maxsize=None)
def _listed_gpus():
    needs = {}
    for line in (_TESTS_DIR / "gpu_requirements.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            need, module = line.split()
            needs[module] = 0 if need == "cpu_only" else int(need)
    return needs


@functools.lru_cache(maxsize=None)
def _module_gpus(path):
    try:
        module = Path(path).resolve().relative_to(_TESTS_DIR.parent).as_posix()
    except ValueError:
        module = path
    if module in _listed_gpus():
        return _listed_gpus()[module]
    if module.startswith("tests/trainer/"):
        return 8
    return 8 if _MULTI_PROCESS.search(Path(path).read_text(errors="replace")) else 1


def gpus_needed(item):
    """GPUs a test needs: its gpus(n) or cpu_only marker, else its module's."""
    marker = item.get_closest_marker("gpus")
    if marker:
        return marker.args[0]
    return 0 if item.get_closest_marker("cpu_only") else _module_gpus(str(item.path))


def pytest_addoption(parser):
    parser.addoption(
        "--gpu-lane",
        choices=("single", "multi"),
        default="single" if _XDIST_WORKER else None,
        help="run only the tests that need at most one GPU (single; one GPU per xdist worker) or the rest",
    )
    parser.addoption("--skip-cpu-only", action="store_true", help="leave out the tests that need no GPU")


def pytest_ignore_collect(collection_path, config):
    if config.getoption("--skip-cpu-only") and collection_path.suffix == ".py":
        try:
            module = collection_path.resolve().relative_to(_TESTS_DIR.parent).as_posix()
        except ValueError:
            return None
        if _listed_gpus().get(module) == 0:
            return True
    return None


def pytest_collection_modifyitems(config, items):
    lane, skip_cpu_only = config.getoption("--gpu-lane"), config.getoption("--skip-cpu-only")
    kept, dropped = [], []
    for item in items:
        need = gpus_needed(item)
        if need == 0 and not item.get_closest_marker("cpu_only"):
            item.add_marker(pytest.mark.cpu_only)
        if (skip_cpu_only and need == 0) or (lane and (need <= 1) != (lane == "single")):
            dropped.append(item)
        else:
            kept.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


def _allocated_gpu_bytes():
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return 0
    return sum(
        torch.cuda.memory_stats(d).get("allocated_bytes.all.allocated", 0)
        for d in range(torch.cuda.device_count())
    )


@pytest.fixture(autouse=True)
def _cpu_only_guard(request):
    """Fails a cpu_only test that allocates GPU memory in this process; CI skips them on MI355X."""
    if not request.node.get_closest_marker("cpu_only"):
        yield
        return
    before = _allocated_gpu_bytes()
    yield
    if _allocated_gpu_bytes() > before:
        pytest.fail(
            f"{request.node.nodeid} is cpu_only but allocated GPU memory: see tests/gpu_requirements.txt"
        )


def pytest_configure(config):
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # What belongs in this tier, and what should be deleted instead of demoted
    # into it, is documented in docs/06-developer-guide/testing.md.
    config.addinivalue_line(
        "markers",
        (
            "weekly: extended or not-yet-burned-in E2E coverage. Deselected on "
            "PR/push CI via -m 'not weekly'; run by the weekend scheduled CI run."
        ),
    )
    config.addinivalue_line("markers", "cpu_only: needs no GPU (see tests/gpu_requirements.txt)")
    config.addinivalue_line("markers", "gpus(n): needs n GPUs; 2 or more run in the --gpu-lane multi pass")

    megatron_path = os.environ.get("MEGATRON_PATH")
    if megatron_path is None or not os.path.exists(megatron_path):
        megatron_path = project_root / "third_party" / "Megatron-LM"
    if str(megatron_path) not in sys.path:
        sys.path.append(str(megatron_path))

    # TorchTitan v0.2.2 has PEP-420 namespace subpackages (e.g. torchtitan/tools,
    # no __init__.py) that only import with the source root on sys.path. Insert the
    # submodule at the FRONT so it wins over any stale torchtitan in site-packages.
    torchtitan_path = os.environ.get("TORCHTITAN_PATH")
    if torchtitan_path is None or not os.path.exists(torchtitan_path):
        torchtitan_path = project_root / "third_party" / "torchtitan"
    if str(torchtitan_path) not in sys.path:
        sys.path.insert(0, str(torchtitan_path))

    # Only needed for the megatron suite, so skip for unrelated selections
    # (fail-open: detection errors still run it).
    if _selection_includes_megatron(config):
        # ORDER MATTERS: install the aiter RTLD_DEEPBIND import hook BEFORE the
        # warmup below (or any test) first imports aiter's mha backward
        # extension. The hook wraps importlib.import_module so the pinned
        # aiter::mha_bwd binds its own ck_tile instead of TE's stale vendored
        # libmha (ROCm/aiter#1332); once ``module_fmha_v3_bwd`` is already in
        # sys.modules the hook is a no-op, so the warmup MUST NOT run first or
        # the hd128 backward launches with an invalid grid config and aborts the
        # whole process. Mirrors the production megatron.turbo.aiter_deepbind
        # before_train patch (which has no such ordering hazard).
        from tests.utils import install_aiter_deepbind_hook

        install_aiter_deepbind_hook()
        # Must run before any test module imports transformer_engine. See the
        # helper docstring for the aiter<->TE composable_kernel load-order issue.
        _warmup_aiter_nondeterministic_mha_bwd()
    else:
        print("[conftest] skipping aiter mha_bwd mitigations (no megatron tests selected)")
