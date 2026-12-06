###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus' Userbuffers path (``transformer_engine_torch.comm_overlap``) copies into its buffers through torch on
torch's current stream and takes stream priorities from torch, not from hip-python: hip-python's first call can map a
second copy of the HIP runtime, in which torch's stream handle and pointers are foreign.

On CPU, in a fresh interpreter with Transformer Engine and Primus-Turbo stubbed: importing the module does not import
``hip``; ``copy_bytes`` copies bytes (bf16 and fp8-sized data, a non-contiguous source in its logical order) and refuses
a size mismatch; the buffer copies of ``CommOverlapBase`` land in the right chunk; the priority range is torch's, per
device. The stream ordering itself is checked on GPUs by ``tests/unit_tests/megatron/cco/test_tp_overlap.py``."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = r"""
import importlib.abc, importlib.util, json, sys, types

class _Auto(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {})
        setattr(self, name, value)
        return value

class _Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    ROOTS = ("transformer_engine", "transformer_engine_torch", "primus_turbo")
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.ROOTS:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        return _Auto(spec.name)
    def exec_module(self, module):
        if module.__name__ == "transformer_engine":
            module.__version__ = "2.17.0"

import torch
import megatron.core.utils as mcu  # before the stubs: Megatron takes the real Transformer Engine or none
from packaging.version import Version
mcu._te_version = Version("2.17.0")
sys.meta_path.insert(0, _Stubs())  # only what is not imported yet (all of it on a host without TE)

hip_before = "hip" in sys.modules
from primus.backends.transformer_engine.transformer_engine_torch import comm_overlap as co
out = {"hip_imported": not hip_before and "hip" in sys.modules}

# copy_bytes
buf = torch.zeros(64, dtype=torch.uint8)
src = torch.randn(4, 8, dtype=torch.bfloat16)
co.copy_bytes(buf.view(torch.bfloat16).view(4, 8), src)
out["bf16"] = torch.equal(buf.view(torch.bfloat16).view(4, 8), src)
t = torch.randn(8, 4, dtype=torch.bfloat16).t()  # non-contiguous
co.copy_bytes(buf.view(torch.bfloat16).view(4, 8), t)
out["strided"] = torch.equal(buf.view(torch.bfloat16).view(4, 8), t)
f8 = torch.randint(0, 255, (64,), dtype=torch.uint8)
co.copy_bytes(buf, f8)
out["bytes"] = torch.equal(buf, f8)
try:
    co.copy_bytes(buf, torch.zeros(10, dtype=torch.bfloat16))
    out["mismatch"] = "no error"
except ValueError as e:
    out["mismatch"] = str(e)
try:
    co.copy_bytes(buf.view(8, 8).t(), f8)
    out["dst_strided"] = "no error"
except ValueError as e:
    out["dst_strided"] = str(e)

# the buffer copies of CommOverlapBase: an AG input lands in this rank's chunk
ub = object.__new__(co.CommOverlapBase)
ub.buf = torch.zeros(4 * 6 * 2, dtype=torch.uint8)
ub.tp_size, ub.rank, ub.buf_dtype, ub.buf_shape = 4, 2, torch.bfloat16, [4, 6]
x = torch.randn(1, 6, dtype=torch.bfloat16)
ub.copy_into_buffer(x, None, local_chunk=True)
whole = ub.get_buffer(local_chunk=False)
out["chunk"] = torch.equal(whole[2:3], x) and not whole[:2].any() and not whole[3:].any()
y = torch.randn(4, 6, dtype=torch.bfloat16)
ub.copy_into_buffer(y, None, local_chunk=False)
out["whole"] = torch.equal(ub.get_buffer(local_chunk=False), y)

# stream priorities: torch's range, per device, cached
calls = []
class _Dev:
    def __init__(self, i): self.i = i
    def __enter__(self): calls.append(("enter", self.i))
    def __exit__(self, *a): return False
torch.cuda.current_device = lambda: 3
torch.cuda.device = _Dev
torch.cuda.Stream.priority_range = staticmethod(lambda: (calls.append("range") or (0, -1)))
out["priority_current"] = list(co.get_stream_priority_range())
out["priority_again"] = list(co.get_stream_priority_range(3))
out["priority_calls"] = [list(c) if isinstance(c, tuple) else c for c in calls]
out["hip_imported_after"] = not hip_before and "hip" in sys.modules
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def report():
    pytest.importorskip("megatron.core")
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_SCRIPT)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_the_ub_path_does_not_import_hip_python(report):
    assert report["hip_imported"] is False and report["hip_imported_after"] is False


def test_copy_bytes_copies_bytes_in_logical_order(report):
    assert report["bf16"] and report["strided"] and report["bytes"]


def test_copy_bytes_refuses_a_size_mismatch_or_a_strided_buffer(report):
    assert "do not match" in report["mismatch"]
    assert "contiguous" in report["dst_strided"]


def test_the_buffer_copies_land_in_the_rank_chunk_or_the_whole_buffer(report):
    assert report["chunk"] and report["whole"]


def test_the_stream_priorities_are_torchs_per_device(report):
    assert report["priority_current"] == [0, -1] and report["priority_again"] == [0, -1]
    assert report["priority_calls"] == [["enter", 3], "range"]  # once for device 3, then cached
