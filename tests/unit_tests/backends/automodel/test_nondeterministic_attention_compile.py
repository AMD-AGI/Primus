###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
GPU test: the non-deterministic attention kernel compiles without a graph break once the install has
parsed PRIMUS_TURBO_ATTN_BACKEND.

WHAT THIS IS DEFENDING:
  Primus-Turbo caches the parse of its backend variables in a class-level dict. When the first
  attention call happens inside a compiled frame, torch.compile tracks the store into that dict and,
  to rebuild it, has to hash the enum-keyed dicts already in it (the GEMM variable's parse). It cannot,
  raises ``TypeError: __hash__ method should return an integer`` and runs the whole frame eagerly, which
  is a silent slowdown of the FLUX recipe. ``warm_backend_cache`` parses the variable at install time.
  The test starts from the state of a real run, a cache that already holds the GEMM variable's parse.

HOW:
  The cache lives in Primus-Turbo, and the test touches only its public API. It gets a fresh cache by
  running in a child process whose environment sets the variables before ``primus_turbo`` is imported,
  rather than clearing the cache from the inside.
"""

import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("primus_turbo")

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]

# The child's body. It reads the GEMM backend first, so the cache holds that parse as it does in a run.
_CHILD = textwrap.dedent(
    """
    import torch
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType

    from primus.backends.automodel.attention import nondeterministic

    GlobalBackendManager.get_gemm_backend(PrecisionType.FP8)
    nondeterministic.warm_backend_cache()
    choice = GlobalBackendManager.get_attn_backend(PrecisionType.BF16_FP16_FP32)
    assert getattr(choice, "backend", choice) == BackendType.AITER, choice

    q, k, v = (
        torch.randn(2, 256, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)
    )
    torch._dynamo.reset()
    compiled = torch.compile(nondeterministic.flash_attn_bf16_nondet, fullgraph=True)
    out = compiled(q, k, v, softmax_scale=128**-0.5)
    out.float().sum().backward()
    assert q.grad is not None
    """
)


def test_the_warmed_kernel_compiles_without_a_graph_break():
    env = dict(
        os.environ,
        PRIMUS_TURBO_ATTN_BACKEND="AITER",
        PRIMUS_TURBO_GEMM_BACKEND="fp8:flydsl,fp4:flydsl",
        PYTHONPATH=os.pathsep.join([str(_REPO_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]),
    )
    result = subprocess.run(
        [sys.executable, "-c", _CHILD], env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
