###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The HIP runtime the Mistral Large 4 kernels load through (``hip_runtime.torch_hip_runtime``) with two copies of the
runtime mapped, as on the TP-overlap path: torch's preloaded ``libamdhip64.so.7`` and a second file that hip-python
opens by the bare name ``libamdhip64.so`` through ``LD_LIBRARY_PATH``.

On CPU (a C compiler): stand-in libraries reproduce the layout (a runtime, a byte copy of it found through
``LD_LIBRARY_PATH``, a ``libc10_hip.so`` linked against the first, with lazy and eager imports) in a fresh process.
The resolver must take the runtime the binding's GOT names (also when a lookup through the binding's handle finds
another copy), refuse when two copies are mapped and no import is bound yet, and never raise on a binding it cannot
parse.

On MI355X: a fresh process maps a second, initialised copy of torch's own runtime, then runs the DSA indexer kernels
(and the sparse attention kernels after them); torch's binding's GOT must name torch's runtime (the resolver's check),
not the copy.
The setup is checked first and FAILS, never skips, when two runtimes are not mapped with the second listed first (the
condition of the original failure), so this test cannot pass without having exercised it."""

import importlib.util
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
int hipGetDevice(int *device) { *device = 0; return 0; }
int fake_calls(void) { return calls; }
"""

# torch's binding as the dynamic linker sees it: hip* imports through the PLT (lazy JUMP_SLOT entries, bound at their
# first call, as libc10_hip.so's are), one of them also by address (an eager GLOB_DAT entry)
_FAKE_BINDING = r"""
extern int hipModuleLoadData(void **module, const void *image);
extern int hipGetDevice(int *device);
void *c10_anchor(void) { return (void *)&hipModuleLoadData; }
int c10_get_device(void) { int d = -1; return hipGetDevice(&d); }
"""

# a binding whose hip* imports are all lazy: none bound until it calls them
_LAZY_BINDING = r"""
extern int hipGetDevice(int *device);
int c10_get_device(void) { int d = -1; return hipGetDevice(&d); }
"""

# a second runtime file that defines only hipModuleLoadData (soname libamdhip64.so.9)
_PARTIAL_RUNTIME = r"""
int hipModuleLoadData(void **module, const void *image) { (void)module; (void)image; return 0; }
"""

_FOREIGN_BINDING = r"""
int hipModuleLoadData(void **module, const void *image) { (void)module; (void)image; return 0; }
"""


def _cc(src, out, *flags):
    c = out.with_suffix(".c")
    c.write_text(src)
    subprocess.run([CC, "-shared", "-fPIC", "-o", str(out), str(c), *flags], check=True)


def _linked(core):
    return (
        "-L" + str(core),
        "-l:libamdhip64.so.7",
        "-Wl,-rpath," + str(core),
        "-Wl,-z,lazy",
        "-Wl,-soname,libc10_hip.so",
    )


@pytest.fixture
def layout(tmp_path):
    """core/: the runtime torch preloads (soname libamdhip64.so.7) and libc10_hip.so linked against it;
    devel/libamdhip64.so: a byte copy of the runtime (another inode), found by its bare name through LD_LIBRARY_PATH;
    lazy/libc10_hip.so: a binding whose imports are all lazy; foreign/libc10_hip.so: a binding with no hip* import
    (its hipModuleLoadData is its own); bare/: a runtime whose soname is the bare name, and bare/libc10_hip.so
    linked against it (its imports bound to whichever runtime the global scope offers first);
    broken/libc10_hip.so: a binding cut short (its section headers past the end of the file)."""
    dirs = {
        n: tmp_path / n for n in ("core", "devel", "lazy", "foreign", "bare", "broken", "partial", "second")
    }
    for d in dirs.values():
        d.mkdir()
    core = dirs["core"]
    _cc(_FAKE_RUNTIME, core / "libamdhip64.so.7", "-Wl,-soname,libamdhip64.so.7")
    shutil.copyfile(core / "libamdhip64.so.7", dirs["devel"] / "libamdhip64.so")
    _cc(_FAKE_BINDING, core / "libc10_hip.so", *_linked(core))
    _cc(_LAZY_BINDING, dirs["lazy"] / "libc10_hip.so", *_linked(core))
    _cc(_FOREIGN_BINDING, dirs["foreign"] / "libc10_hip.so", "-Wl,-soname,libc10_hip.so")
    bare = dirs["bare"]
    _cc(_FAKE_RUNTIME, bare / "libamdhip64.so", "-Wl,-soname,libamdhip64.so")
    _cc(
        _FAKE_BINDING,
        bare / "libc10_hip.so",
        "-L" + str(bare),
        "-l:libamdhip64.so",
        "-Wl,-rpath," + str(bare),
        "-Wl,-soname,libc10_hip.so",
    )
    _cc(_PARTIAL_RUNTIME, dirs["partial"] / "libamdhip64.so.9", "-Wl,-soname,libamdhip64.so.9")
    # second/libtorch_hip.so: torch's other binding, linked against the bare-name runtime in bare/
    _cc(
        _FAKE_BINDING,
        dirs["second"] / "libtorch_hip.so",
        "-L" + str(bare),
        "-l:libamdhip64.so",
        "-Wl,-rpath," + str(bare),
        "-Wl,-soname,libtorch_hip.so",
    )
    data = (core / "libc10_hip.so").read_bytes()
    (dirs["broken"] / "libc10_hip.so").write_bytes(data[: len(data) // 2])
    return tmp_path


_CPU_SCRIPT = """
import ctypes, importlib.util, json, os, sys
root, case = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("hip_runtime", sys.argv[3])
hr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hr)
core = os.path.join(root, "core", "libamdhip64.so.7")
if case == "two_bound":  # first in the global scope: the binding's hipModuleLoadData binds here, hipGetDevice to core
    ctypes.CDLL(os.path.join(root, "partial", "libamdhip64.so.9"), mode=ctypes.RTLD_GLOBAL)
if case == "two_bindings":  # each binding loaded locally, so each binds to the runtime it links: two objects
    for b_path in (os.path.join(root, "core", "libc10_hip.so"), os.path.join(root, "second", "libtorch_hip.so")):
        ctypes.CDLL(b_path, mode=ctypes.RTLD_LOCAL).c10_get_device()
elif case != "foreign":
    ctypes.CDLL(core, mode=ctypes.RTLD_GLOBAL)  # torch's preload (rocm_sdk), by path
binding = {"binding": "core", "binding_one": "core", "lazy": "lazy", "lazy_called": "lazy", "foreign": "foreign",
           "interposed": "bare", "replaced": "core", "two_bound": "core", "binding_replaced": "core"}.get(case)
if binding:
    path = os.path.join(root, binding, "libc10_hip.so")
    if case.startswith("lazy"):  # ctypes always binds at load (RTLD_NOW): load it lazily through libc's dlopen
        libc = ctypes.CDLL(None)
        libc.dlopen.restype, libc.dlopen.argtypes = ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_int]
        assert libc.dlopen(path.encode(), os.RTLD_LAZY | os.RTLD_GLOBAL)
    b = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
if case in ("binding", "lazy_called", "interposed", "replaced"):
    b.c10_get_device()  # torch's first device call through the binding: binds that import
if case in ("binding", "no_binding", "lazy", "lazy_called", "replaced", "binding_replaced"):
    ctypes.CDLL("libamdhip64.so")  # hip-python's first call: the bare name, found through LD_LIBRARY_PATH
if case == "binding_replaced":  # torch's binding replaced on disk: its tables there describe another build
    import shutil
    b_path = os.path.join(root, "core", "libc10_hip.so")
    shutil.copyfile(b_path, b_path + ".new")
    os.replace(b_path + ".new", b_path)
if case == "replaced":  # torch's runtime replaced on disk after it was loaded (an in-place upgrade): a new inode
    import shutil
    shutil.copyfile(os.path.join(root, "devel", "libamdhip64.so"), core + ".new")
    os.replace(core + ".new", core)
copies = hr.mapped(hr.RUNTIME)
report = {"copies": copies}
if binding:
    report["bound"] = hr.bound_runtimes(os.path.join(root, binding, "libc10_hip.so"))
    # what a lookup through the binding's handle finds (the resolver before the GOT check)
    report["handle_finds"] = hr._file_of(ctypes.CDLL(os.path.join(root, binding, "libc10_hip.so")).hipModuleLoadData)
try:
    hip = hr.torch_hip_runtime("test")
except RuntimeError as e:
    report["error"] = str(e)
else:
    module = ctypes.c_void_p()
    hip.hipModuleLoadData(ctypes.byref(module), None)
    report["runtime_file"] = hip.runtime_file
    report["copies_after"] = hr.mapped(hr.RUNTIME)
    report["calls"] = {p: ctypes.CDLL(p, mode=os.RTLD_NOLOAD).fake_calls() for p in copies}
print(json.dumps(report))
"""


def _cpu(layout, case, library_path="devel"):
    """The CPU script for ``case``; ``LD_LIBRARY_PATH`` lists ``layout/<library_path>`` (none for ``None``), and lazy
    binding is not overridden (``LD_BIND_NOW`` empty)."""
    return _run(
        _CPU_SCRIPT,
        env={"LD_LIBRARY_PATH": str(layout / library_path) if library_path else "", "LD_BIND_NOW": ""},
        args=(str(layout), case, str(HIP_RUNTIME)),
    )


needs_cc = pytest.mark.skipif(CC is None, reason="no C compiler for the stand-in libraries")


@needs_cc
def test_two_runtimes_mapped_the_one_torchs_binding_is_bound_to_is_taken(layout):
    r = _cpu(layout, "binding")
    core, devel = str(layout / "core" / "libamdhip64.so.7"), str(layout / "devel" / "libamdhip64.so")
    assert sorted(r["copies"]) == sorted([core, devel]), r  # the situation: two runtime copies mapped
    assert "error" not in r, r
    assert len(r["bound"]) == 1 and os.path.samefile(r["bound"][0], core), r  # the binding's GOT names core
    assert os.path.samefile(r["runtime_file"], core)
    assert r["calls"] == {core: 1, devel: 0}  # the call went to torch's copy, not the other


@needs_cc
def test_the_runtime_is_the_one_the_bindings_imports_are_bound_to_not_the_one_its_handle_finds(layout):
    """The binding links the runtime whose soname is the bare name, but torch's runtime was loaded first into the
    global scope, so the dynamic linker bound the binding's imports to torch's: its calls go there. A lookup through
    the binding's handle finds the other copy; the GOT names the one its calls reach."""
    r = _cpu(layout, "interposed", library_path=None)
    core, bare = str(layout / "core" / "libamdhip64.so.7"), str(layout / "bare" / "libamdhip64.so")
    assert sorted(r["copies"]) == sorted([core, bare]), r
    assert os.path.samefile(r["handle_finds"], bare), r  # the handle's lookup: the copy the binding links
    assert len(r["bound"]) == 1 and os.path.samefile(r["bound"][0], core), r  # its calls: torch's copy
    assert os.path.samefile(r["runtime_file"], core) and r["calls"] == {core: 1, bare: 0}, r


@needs_cc
def test_a_runtime_replaced_on_disk_after_loading_is_not_mapped_again(layout):
    """An in-place upgrade gives the path a new inode: the resolver opens only what is mapped (RTLD_NOLOAD), so the
    loaded runtime is used and no third copy is mapped."""
    r = _cpu(layout, "replaced")
    core = str(layout / "core" / "libamdhip64.so.7")
    assert "error" not in r, r
    assert sorted(r["copies_after"]) == sorted(r["copies"]) and len(r["copies"]) == 2, r  # no third copy
    assert r["runtime_file"] == core and r["calls"][core] == 1, r  # the call went to the loaded object


@needs_cc
def test_a_binding_bound_to_two_runtime_objects_is_refused(layout):
    r = _cpu(layout, "two_bound")
    assert len(r["bound"]) == 2, r  # hipModuleLoadData in one runtime file, hipGetDevice in the other
    assert "bound to 2 runtime objects" in r.get("error", ""), r


@needs_cc
def test_two_bindings_bound_to_different_runtime_objects_are_refused(layout):
    r = _cpu(layout, "two_bindings", library_path=None)
    assert len(r["copies"]) == 2, r  # core's and bare's runtime, one through each binding
    assert "bound to 2 runtime objects" in r.get("error", ""), r


@needs_cc
def test_a_binding_replaced_on_disk_names_no_runtime(layout):
    """Its file on disk is another build than the mapped one, so its tables are not read: with two copies mapped
    nothing tells them apart, and the load is refused."""
    r = _cpu(layout, "binding_replaced")
    assert r["bound"] == [] and len(r["copies"]) == 2, r
    assert "names none of them" in r.get("error", ""), r


@needs_cc
def test_a_lazy_binding_names_its_runtime_once_an_import_is_bound(layout):
    core = str(layout / "core" / "libamdhip64.so.7")
    r = _cpu(layout, "lazy")  # no import bound yet, two copies mapped: refused, never guessed
    assert r["bound"] == [] and len(r["copies"]) == 2, r
    assert "names none of them" in r.get("error", ""), r
    r = _cpu(layout, "lazy_called")  # after the binding's first device call
    assert len(r["bound"]) == 1 and os.path.samefile(r["bound"][0], core), r
    assert os.path.samefile(r["runtime_file"], core), r


@needs_cc
def test_one_runtime_and_a_binding_is_that_runtime(layout):
    r = _cpu(layout, "binding_one")
    core = str(layout / "core" / "libamdhip64.so.7")
    assert r["copies"] == [core] and os.path.samefile(r["runtime_file"], core) and r["calls"] == {core: 1}


@needs_cc
def test_without_torchs_binding_one_runtime_is_taken_and_two_are_refused(layout):
    r = _cpu(layout, "one")
    core = str(layout / "core" / "libamdhip64.so.7")
    assert r["copies"] == [core] and os.path.samefile(r["runtime_file"], core) and r["calls"] == {core: 1}
    r = _cpu(layout, "no_binding")
    assert len(r["copies"]) == 2
    assert "names none of them" in r.get("error", "") and "not mapped" in r["error"], r


@needs_cc
def test_a_binding_with_no_hip_import_and_no_runtime_is_refused(layout):
    r = _cpu(layout, "foreign")
    assert r["bound"] == [] and r["copies"] == [], r
    assert "0 HIP runtime copies are mapped" in r.get("error", ""), r


@needs_cc
def test_a_binding_that_cannot_be_parsed_names_no_runtime_and_does_not_raise(layout):
    spec = importlib.util.spec_from_file_location("hip_runtime_parse", HIP_RUNTIME)
    hr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hr)
    assert hr._got_imports(str(layout / "broken" / "libc10_hip.so"), "hip") == []
    assert hr._got_imports(str(layout / "core" / "nothing-here.so"), "hip") == []
    (layout / "core" / "garbage.so").write_bytes(b"\x7fELF\x02\x01" + b"\xff" * 58)
    assert hr._got_imports(str(layout / "core" / "garbage.so"), "hip") == []
    names = [n for n, _ in hr._got_imports(str(layout / "core" / "libc10_hip.so"), "hip")]
    assert sorted(set(names)) == ["hipGetDevice", "hipModuleLoadData"], names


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
    # deterministic: this process's selection on the same inputs is bitwise the other process's
    import primus.backends.megatron.core.transformer.mistral_large4.dsa_indexer_kernel as dsa

    assert torch.equal(dsa.dsa_indexer_topk(q, k, w, 2048), got)


def _maps(monkeypatch, hr, lines):
    import io

    real = open
    monkeypatch.setattr(
        hr,
        "open",
        lambda p, *a, **k: (
            io.StringIO("".join(l + "\n" for l in lines)) if p == "/proc/self/maps" else real(p, *a, **k)
        ),
        raising=False,
    )


def test_a_replaced_runtime_and_a_fresh_copy_at_its_path_are_two_objects(monkeypatch):
    """The old object (``(deleted)``) and a copy loaded since from the same path: listed twice, so the 'one copy
    mapped' rule does not take them for one; segments of one object are listed once."""
    from primus.backends.megatron.core.transformer.mistral_large4 import (
        hip_runtime as hr,
    )

    rt = "/opt/rocm/lib/libamdhip64.so.7"
    _maps(
        monkeypatch,
        hr,
        [
            "7f0000000000-7f0000001000 r--p 00000000 08:01 111 %s (deleted)" % rt,
            "7f0000001000-7f0000002000 r-xp 00001000 08:01 111 %s (deleted)" % rt,
            "7f0000003000-7f0000004000 r--p 00000000 08:01 222 %s" % rt,
            "7f0000004000-7f0000005000 r-xp 00001000 08:01 222 %s" % rt,
        ],
    )
    assert hr.mapped(hr.RUNTIME) == [rt, rt]
    monkeypatch.setattr(hr, "_RESOLVED", [])
    with pytest.raises(hr.RuntimeChoiceError, match="2 HIP runtime copies are mapped"):
        hr._resolve("test")  # no binding mapped: two objects, never the one-copy fallback
    _maps(monkeypatch, hr, ["7f0000000000-7f0000001000 r--p 00000000 08:01 111 %s" % rt])
    assert hr.mapped(hr.RUNTIME) == [rt]


_K2_TAIL = """
import primus.backends.megatron.core.transformer.mistral_large4.dsa_sparse_attention_kernel as k2
s = 2304
g = torch.Generator(device="cpu").manual_seed(s)
q, k, v = [torch.randn(s, 1, 8, 128, generator=g).to(device="cuda", dtype=torch.bfloat16) for _ in range(3)]
g = torch.Generator(device="cpu").manual_seed(s + 1)
scores = torch.rand(s, s, generator=g).masked_fill(torch.ones(s, s, dtype=torch.bool).triu_(1), float("-inf"))
topk = scores.topk(2048, dim=-1).indices[None].cuda()
grad = torch.randn(s, 1, 8 * 128, generator=g).to(device="cuda", dtype=torch.bfloat16)
qg, kg, vg = (t.clone().requires_grad_() for t in (q, k, v))
o = k2.dsa_sparse_attention(qg, kg, vg, k2.index_form(topk, s), 128 ** -0.5)  # None: the silent eager fallback
report["k2_ran"] = o is not None and not k2._FAILED
if o is not None:
    o.backward(grad)
    torch.cuda.synchronize()
    report["k2_ran"] = not k2._FAILED
    torch.save({"q": q.cpu(), "k": k.cpu(), "v": v.cpu(), "topk": topk.cpu(), "grad": grad.cpu(),
                "got": [t.detach().cpu() for t in (o, qg.grad, kg.grad, vg.grad)]}, os.path.join(tmp, "k2.pt"))
"""


@requires_gfx950
@pytest.mark.parametrize("mode", ["copy", "hip-python"])
def test_the_sparse_attention_kernels_run_with_a_second_runtime_mapped(tmp_path, mode):
    """K1 and K2 in one process after the second runtime is mapped, as both run in the model."""
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        sparse_topk_attention,
        topk_keep_mask,
    )

    from .test_mistral_large4_dsa_sparse_attention_kernel import _causal, _err, _fwd_bwd

    r = _gpu(tmp_path, mode, _K1_TAIL + _K2_TAIL)
    assert r["k1_ran"] and r["k2_ran"], r
    saved = torch.load(tmp_path / "k2.pt")
    q, k, v, topk, grad = (saved[n].cuda() for n in ("q", "k", "v", "topk", "grad"))
    s, scale = q.size(0), 128**-0.5
    keep = topk_keep_mask(topk, s, _causal(s, "cuda"))
    ref = _fwd_bwd(
        lambda a, b, c: sparse_topk_attention(a.float(), b.float(), c.float(), keep, scale), q, k, v, grad
    )
    eager = _fwd_bwd(lambda a, b, c: sparse_topk_attention(a, b, c, keep, scale), q, k, v, grad)
    for name, x, e, rf in zip(("o", "dq", "dk", "dv"), saved["got"], eager, ref):
        x = x.cuda().reshape(e.shape)
        assert _err(x, rf.float()) <= 2.0 * _err(e, rf.float()) + 1e-3, name  # the K2 GPU test's rule
