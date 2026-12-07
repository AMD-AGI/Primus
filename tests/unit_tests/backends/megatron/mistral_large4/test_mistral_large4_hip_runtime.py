###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The HIP runtime the Mistral Large 4 kernels load through (``hip_runtime.torch_hip_runtime``) with two copies of the
runtime mapped, as on the TP-overlap path: torch's preloaded ``libamdhip64.so.7`` and a second file that hip-python
opens by the bare name ``libamdhip64.so`` through ``LD_LIBRARY_PATH``.

On CPU (a C compiler): stand-in libraries reproduce the layout (a runtime, a byte copy of it found through
``LD_LIBRARY_PATH``, a ``libc10_hip.so`` linked against the first) in a fresh process; the resolver must take the
copy torch's binding is linked against, whatever the map order, and refuse when it cannot tell.

On MI355X: a fresh process maps a second, initialised copy of torch's own runtime, then runs the DSA indexer kernels;
torch's binding's GOT must name torch's runtime (the resolver's check), not the copy.
The setup is checked first and FAILS, never skips, when two runtimes are not mapped with the second listed first (the
condition of the original failure), so this test cannot pass without having exercised it."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from primus.core.utils.gpu_arch import is_gfx950

ML4 = Path(__file__).resolve().parents[5] / "primus/backends/megatron/core/transformer/mistral_large4"
HIP_RUNTIME = ML4 / "hip_runtime.py"
CC = shutil.which("cc") or shutil.which("gcc")

requires_gfx950 = pytest.mark.skipif(
    not (getattr(torch.version, "hip", None) and is_gfx950()), reason="the kernels are gfx950 code objects"
)


def _run(script, env=None, args=()):
    """``script`` in a fresh interpreter (the mappings must not reach this process); returns its JSON report."""
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), **(env or {})},
        timeout=600,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---- CPU: stand-in libraries ---------------------------------------------------------------------------------------

_FAKE_RUNTIME = r"""
static int calls;
int hipModuleLoadData(void **module, const void *image) { (void)image; calls++; *module = &calls; return 0; }
int fake_calls(void) { return calls; }
"""

_FAKE_BINDING = r"""
extern int hipModuleLoadData(void **module, const void *image);
void *c10_anchor(void) { return (void *)&hipModuleLoadData; }
"""

_FOREIGN_BINDING = r"""
int hipModuleLoadData(void **module, const void *image) { (void)module; (void)image; return 0; }
"""


def _cc(src, out, *flags):
    c = out.with_suffix(".c")
    c.write_text(src)
    subprocess.run([CC, "-shared", "-fPIC", "-o", str(out), str(c), *flags], check=True)


@pytest.fixture
def layout(tmp_path):
    """core/: the runtime torch preloads (soname libamdhip64.so.7) and libc10_hip.so linked against it;
    devel/libamdhip64.so: a byte copy of the runtime (another inode), found by its bare name through LD_LIBRARY_PATH;
    foreign/libc10_hip.so: a binding whose hipModuleLoadData is its own, not a runtime's."""
    core, devel, foreign = tmp_path / "core", tmp_path / "devel", tmp_path / "foreign"
    for d in (core, devel, foreign):
        d.mkdir()
    _cc(_FAKE_RUNTIME, core / "libamdhip64.so.7", "-Wl,-soname,libamdhip64.so.7")
    shutil.copyfile(core / "libamdhip64.so.7", devel / "libamdhip64.so")
    _cc(
        _FAKE_BINDING,
        core / "libc10_hip.so",
        "-L" + str(core),
        "-l:libamdhip64.so.7",
        "-Wl,-rpath," + str(core),
        "-Wl,-soname,libc10_hip.so",
    )
    _cc(_FOREIGN_BINDING, foreign / "libc10_hip.so", "-Wl,-soname,libc10_hip.so")
    return tmp_path


_CPU_SCRIPT = """
import ctypes, importlib.util, json, os, sys
root, case = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("hip_runtime", sys.argv[3])
hr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hr)
core = os.path.join(root, "core", "libamdhip64.so.7")
if case != "foreign":
    ctypes.CDLL(core, mode=ctypes.RTLD_GLOBAL)  # torch's preload (rocm_sdk), by path
if case in ("binding", "binding_one", "disagree"):
    ctypes.CDLL(os.path.join(root, "core", "libc10_hip.so"), mode=ctypes.RTLD_GLOBAL)
if case == "foreign":
    ctypes.CDLL(os.path.join(root, "foreign", "libc10_hip.so"), mode=ctypes.RTLD_GLOBAL)
if case in ("binding", "no_binding", "disagree"):
    ctypes.CDLL("libamdhip64.so")  # hip-python's first call: the bare name, found through LD_LIBRARY_PATH
copies = hr.mapped(hr.RUNTIME)
report = {"copies": copies}
if case in ("binding", "binding_one", "disagree"):
    report["bound"] = hr.bound_runtimes(os.path.join(root, "core", "libc10_hip.so"))
if case == "disagree":  # the binding's GOT names the other copy than the lookup finds: the lookup is refused
    hr.bound_runtimes = lambda path: [os.path.join(root, "devel", "libamdhip64.so")]
try:
    hip = hr.torch_hip_runtime("test")
except RuntimeError as e:
    report["error"] = str(e)
else:
    module = ctypes.c_void_p()
    hip.hipModuleLoadData(ctypes.byref(module), None)
    report["runtime_file"] = hip.runtime_file
    report["calls"] = {p: ctypes.CDLL(p).fake_calls() for p in copies}
print(json.dumps(report))
"""


def _cpu(layout, case):
    return _run(
        _CPU_SCRIPT,
        env={"LD_LIBRARY_PATH": str(layout / "devel")},
        args=(str(layout), case, str(HIP_RUNTIME)),
    )


@pytest.mark.skipif(CC is None, reason="no C compiler for the stand-in libraries")
def test_two_runtimes_mapped_the_one_torch_is_bound_to_is_taken(layout):
    r = _cpu(layout, "binding")
    core, devel = str(layout / "core" / "libamdhip64.so.7"), str(layout / "devel" / "libamdhip64.so")
    assert sorted(r["copies"]) == sorted([core, devel]), r  # the situation: two runtime copies mapped
    assert "error" not in r, r
    assert os.path.samefile(r["runtime_file"], core)
    assert r["calls"] == {core: 1, devel: 0}  # the call went to torch's copy, not the other
    # the binding's GOT names the runtime it was bound to, and that is the one taken
    assert len(r["bound"]) == 1 and os.path.samefile(r["bound"][0], core), r


@pytest.mark.skipif(CC is None, reason="no C compiler for the stand-in libraries")
def test_a_lookup_that_disagrees_with_the_bindings_got_is_refused(layout):
    r = _cpu(layout, "disagree")
    assert "but torch's HIP binding" in r.get("error", "") and "is bound to" in r["error"], r


@pytest.mark.skipif(CC is None, reason="no C compiler for the stand-in libraries")
def test_one_runtime_and_a_binding_is_that_runtime(layout):
    r = _cpu(layout, "binding_one")
    core = str(layout / "core" / "libamdhip64.so.7")
    assert r["copies"] == [core] and os.path.samefile(r["runtime_file"], core) and r["calls"] == {core: 1}
    assert len(r["bound"]) == 1 and os.path.samefile(r["bound"][0], core), r


@pytest.mark.skipif(CC is None, reason="no C compiler for the stand-in libraries")
def test_without_torchs_binding_one_runtime_is_taken_and_two_are_refused(layout):
    r = _cpu(layout, "one")
    core = str(layout / "core" / "libamdhip64.so.7")
    assert r["copies"] == [core] and os.path.samefile(r["runtime_file"], core) and r["calls"] == {core: 1}
    r = _cpu(layout, "no_binding")
    assert len(r["copies"]) == 2
    assert "torch's HIP binding is not mapped and 2 HIP runtime copies are" in r.get("error", ""), r


@pytest.mark.skipif(CC is None, reason="no C compiler for the stand-in libraries")
def test_a_binding_whose_function_is_not_the_runtimes_is_refused(layout):
    r = _cpu(layout, "foreign")
    assert "resolved outside the HIP runtime" in r.get("error", ""), r


# ---- MI355X: a second copy of torch's own runtime, then the kernels -------------------------------------------------

_GPU_SCRIPT = """
import ctypes, json, os, shutil, sys
mode, tmp = sys.argv[1], sys.argv[2]
import torch
from primus.backends.megatron.core.transformer.mistral_large4.hip_runtime import RUNTIME, mapped
torch.empty(1, device="cuda")  # torch's runtime mapped and initialised
before = mapped(RUNTIME)
report = {"before": before}
if len(before) != 1:
    print(json.dumps({**report, "setup": "expected torch's one runtime copy before the second, found %d" % len(before)}))
    sys.exit(0)
if mode == "copy":
    # a byte copy of torch's runtime under another name and inode: a second runtime, initialised as hip-python's
    # first call initialises its own
    copy = os.path.join(tmp, "libamdhip64.so")
    second = ctypes.CDLL(copy, mode=ctypes.RTLD_LOCAL)
    dev = ctypes.c_int(-1)
    report["second_rc"] = second.hipGetDevice(ctypes.byref(dev))
else:
    # hip-python, as Primus' TP-overlap path calls it (comm_overlap.py): its first call opens the bare name
    # libamdhip64.so, which LD_LIBRARY_PATH (the copy's directory first) resolves to the copy
    from hip import hip
    hip.hipGetDevice()
after = mapped(RUNTIME)
report["after"] = after
# the runtime torch's HIP binding was bound to, read from the binding's GOT: the check the resolver makes
from primus.backends.megatron.core.transformer.mistral_large4.hip_runtime import BINDINGS, bound_runtimes
report["bound"] = [f for b in BINDINGS for path in mapped(b) for f in bound_runtimes(path)]
if len(after) != 2 or after[0] == before[0]:
    print(json.dumps({**report, "setup": "expected two runtime copies with the second listed first"}))
    sys.exit(0)
SCRIPT_TAIL
print(json.dumps(report))
"""

_K1_TAIL = """
import primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel as dsa
s, seed = 2304, 7
g = torch.Generator(device="cpu").manual_seed(seed)
q = torch.randn(s, 1, 32, 128, generator=g).to(device="cuda", dtype=torch.bfloat16)
k = torch.randn(s, 1, 128, generator=g).to(device="cuda", dtype=torch.bfloat16)
w = (torch.randn(s, 1, 32, generator=g) * (32 ** -0.5) * (128 ** -0.5)).to(device="cuda")
got = dsa.dsa_indexer_topk(q, k, w, 2048)  # None would be the silent fallback to the naive path
torch.cuda.synchronize()
report["k1_ran"] = got is not None and not dsa._FAILED
report["k1_runtime"] = dsa._kernel._runtime_library().runtime_file
if got is not None:
    torch.save(got.cpu(), os.path.join(tmp, "k1.pt"))
"""


def _gpu(tmp_path, mode, tail):
    """The GPU script with ``tail`` run after the setup; the setup's failure is this test's failure."""
    torch_runtime = _run(
        "import json, torch; torch.empty(1, device='cuda'); "
        "from primus.backends.megatron.core.transformer.mistral_large4.hip_runtime import RUNTIME, mapped; "
        "print(json.dumps(mapped(RUNTIME)))"
    )
    assert len(torch_runtime) == 1, torch_runtime
    shutil.copyfile(torch_runtime[0], tmp_path / "libamdhip64.so")
    env = {"LD_LIBRARY_PATH": os.pathsep.join([str(tmp_path), os.environ.get("LD_LIBRARY_PATH", "")])}
    r = _run(_GPU_SCRIPT.replace("SCRIPT_TAIL", tail), env=env, args=(mode, str(tmp_path)))
    assert "setup" not in r, "the two-runtime setup failed (the test must not pass without it): %s" % r
    if mode == "copy":
        assert r["second_rc"] == 0, r
    # torch's binding's GOT names torch's runtime, not the copy listed first: the resolver's check can tell them apart
    assert r["bound"] and all(os.path.samefile(f, r["before"][0]) for f in r["bound"]), r
    assert len(r["after"]) == 2 and r["after"][1] == r["before"][0], r
    return r


@requires_gfx950
@pytest.mark.parametrize("mode", ["copy", "hip-python"])
def test_the_indexer_kernels_run_with_a_second_runtime_mapped(tmp_path, mode):
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        fused_qk_topk_naive,
    )

    from .test_mistral_large4_dsa_indexer_kernel import (
        _inputs,
        _outside_the_tie_rule,
        _rows_are_selections,
    )

    r = _gpu(tmp_path, mode, _K1_TAIL)
    assert r["k1_ran"], r
    assert os.path.samefile(r["k1_runtime"], r["before"][0]), r  # torch's runtime, not the copy listed first
    s = 2304
    got = torch.load(tmp_path / "k1.pt").cuda()
    q, k, w = _inputs(s, "cuda", seed=7)
    with torch.no_grad():
        _, want = fused_qk_topk_naive(
            q.float(), k.float(), w, 2048, mask=torch.full((s, s), float("-inf"), device="cuda").triu_(1)
        )
    differ, outside = _outside_the_tie_rule(q, k, w, want, got)
    assert not outside, f"{len(outside)} rows outside the tie rule (of {len(differ)} that differ)"
    _rows_are_selections(got, s)
