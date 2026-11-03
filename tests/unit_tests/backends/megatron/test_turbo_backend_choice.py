###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""pinned_backend() and the MXFP4 preshuffle probe across Primus-Turbo versions.

AMD-AGI/Primus-Turbo#447 made GlobalBackendManager.get_gemm_backend() return a
BackendChoice instead of a BackendType. _enable_preshuffle() compared the
result with BackendType.AITER directly, so on such a Turbo it was always False
and every MXFP4 local-spec linear (Flux 12B MXFP4 recipes) refused to build,
even with PRIMUS_TURBO_GEMM_BACKEND=FP4:AITER. The first tests need no GPU;
the last one runs the real probe against the installed Turbo.
"""

import enum
from dataclasses import dataclass
from typing import Optional

import pytest
import torch

from primus.backends.megatron.core.extensions.turbo_backend_choice import pinned_backend


class _BackendType(enum.Enum):  # stand-in for primus_turbo's BackendType
    HIPBLASLT = enum.auto()
    AITER = enum.auto()


@dataclass
class _BackendChoice:  # stand-in for primus_turbo's BackendChoice (Primus-Turbo#447+)
    backend: Optional[_BackendType] = None
    auto_tune: bool = False


def test_nothing_configured():
    assert pinned_backend(None) is None


def test_bare_backend_type_pre_pr447():
    assert pinned_backend(_BackendType.AITER) is _BackendType.AITER


def test_backend_choice_pr447():
    choice = _BackendChoice(backend=_BackendType.AITER)
    assert choice != _BackendType.AITER  # the comparison the probe used to make
    assert pinned_backend(choice) is _BackendType.AITER


def test_per_op_autotune_pins_nothing():
    assert pinned_backend(_BackendChoice(auto_tune=True)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="importing primus_turbo needs a GPU")
@pytest.mark.parametrize(
    "env, auto_tune, expected",
    [
        ("FP4:AITER", None, True),
        ("aiter", None, True),
        ("FP4:AITER", "1", False),
        ("FP4:HIPBLASLT", None, False),
        ("FP4:AUTOTUNE", None, False),
        (None, None, False),
    ],
)
def test_enable_preshuffle_reads_env(monkeypatch, env, auto_tune, expected):
    from primus_turbo.pytorch.core.backend import GlobalBackendManager

    from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
        _enable_preshuffle,
    )

    monkeypatch.setattr(GlobalBackendManager, "_gemm_backend", None)
    monkeypatch.setattr(GlobalBackendManager, "_auto_tune", None)
    for key, value in (("PRIMUS_TURBO_GEMM_BACKEND", env), ("PRIMUS_TURBO_AUTO_TUNE", auto_tune)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    _drop_turbo_env_cache()
    try:
        assert _enable_preshuffle() is expected
    finally:
        monkeypatch.undo()
        _drop_turbo_env_cache()


def _drop_turbo_env_cache():
    """A Primus-Turbo with ``primus_turbo.common.envs`` caches each variable at its first read; drop the two
    this test sets so the next read sees them (older Primus-Turbo reads ``os.environ`` each time)."""
    try:
        from primus_turbo.common import envs
    except ImportError:
        return
    envs.reset_cache("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE")
