###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Which path ``PrimusTurboDeepEPTokenDispatcher`` takes under ``turbo_deepep_fp8_dispatch`` and
``turbo_deepep_fp8_dispatch_bwd``, with the dispatch, permute and combine kernels stubbed: the
dtypes per recipe, and that a combine follows what its own ``token_dispatch`` recorded, not the
FP8 state at combine time."""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import skip_if_no_cuda

skip_if_no_cuda()

from primus_turbo.pytorch.core.low_precision import (  # noqa: E402  isort:skip
    Format,
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)

from primus.backends.megatron.core.extensions import (  # noqa: E402  isort:skip
    primus_turbo as pt_ext,
)
from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402  isort:skip
    PrimusTurboDeepEPTokenDispatcher,
    PrimusTurboLowPrecisionGlobalStateManager,
    PrimusTurboQuantConfig,
)

TENSORWISE = dict(granularity=ScalingGranularity.TENSORWISE)


def _state(monkeypatch, *, turbo_fp8=True, fmt=Format.HYBRID, granularity=ScalingGranularity.TENSORWISE):
    kwargs = {"format": fmt, "granularity": granularity}
    if granularity == ScalingGranularity.BLOCKWISE:
        kwargs["block_size"] = 128
    monkeypatch.setattr(PrimusTurboLowPrecisionGlobalStateManager, "PRIMUS_TURBO_FP8_ENABLED", turbo_fp8)
    monkeypatch.setattr(
        PrimusTurboLowPrecisionGlobalStateManager,
        "PRIMUS_TURBO_QUANT_CONFIG",
        PrimusTurboQuantConfig(**kwargs),
    )


class _EarlyAmax:
    def __init__(self):
        self.calls = []

    def drain(self):
        self.calls.append("drain")

    def take(self, x, group):
        self.calls.append("take")
        return torch.ones(1)


def _dispatcher(dispatch=True, bwd=True):
    """The dispatcher without its constructor (no DeepEP buffers): flags, a stub Turbo dispatcher."""
    calls = []
    dd = SimpleNamespace(
        tp_ep_group=None,
        token_indices="indices",
        tp_expanded_num_experts=8,
        deepep_async_finish=True,
        deepep_allocate_on_comm_stream=True,
        deepep_num_worst_tokens=0,
        handle="handle",
        row_id_map="row_id_map",
        dispatched_indices="dispatched",
        hidden_shape_before_permute=(4, 8),
        num_local_experts=2,
        pad_multiple=0,
        _exec_dispatch=lambda x, p: calls.append("bf16 dispatch") or ("bf16", p),
        _pre_combine=lambda x, **kw: calls.append("bf16 unpermute") or x,
        _exec_combine=lambda x: calls.append("bf16 combine") or x,
    )
    d = PrimusTurboDeepEPTokenDispatcher.__new__(PrimusTurboDeepEPTokenDispatcher)
    d.deepep_dispatcher = dd
    d.turbo_fp8_permute = False
    d.turbo_deepep_fp8_dispatch = dispatch
    d.turbo_deepep_fp8_dispatch_bwd = bwd
    d.turbo_deepep_fp8_early_amax = False
    d._early_amax = _EarlyAmax()
    d._combine_fp8_grad_dtype = None
    return d, calls


@pytest.fixture
def kernels(monkeypatch):
    """Stub the FP8 dispatch, unpermute and combine autograd functions; record their calls."""
    calls = []

    def fp8_dispatch(*args):
        calls.append(("fp8 dispatch", args[4]))
        return "fp8", "indices", "probs", torch.tensor([2, 2]), "handle"

    monkeypatch.setattr(pt_ext._FP8DeepEPDispatch, "apply", staticmethod(fp8_dispatch))
    monkeypatch.setattr(
        pt_ext._FP8GradUnpermute, "apply", staticmethod(lambda x, *a: calls.append(("fp8 unpermute",)) or x)
    )
    monkeypatch.setattr(
        pt_ext._FP8GradDeepEPCombine,
        "apply",
        staticmethod(lambda x, *a: calls.append(("fp8 combine", a[-1])) or x),
    )
    return calls


@pytest.mark.parametrize(
    ("fmt", "bwd", "expected"),
    [
        (Format.HYBRID, True, (float8_e4m3, float8_e5m2)),
        (Format.E4M3, True, (float8_e4m3, float8_e4m3)),
        (Format.HYBRID, False, (float8_e4m3, None)),
    ],
)
def test_dispatch_dtypes_per_recipe(monkeypatch, fmt, bwd, expected):
    _state(monkeypatch, fmt=fmt)
    d, _ = _dispatcher(bwd=bwd)
    assert d._fp8_dispatch_dtypes() == expected


@pytest.mark.parametrize(
    "state",
    [{"turbo_fp8": False}, {"granularity": ScalingGranularity.BLOCKWISE}],
)
def test_no_fp8_gradient_without_an_fp8_dispatch(monkeypatch, state):
    _state(monkeypatch, **state)
    d, _ = _dispatcher()
    assert d._fp8_dispatch_dtypes() == (None, None)


def test_fp8_dispatch_then_fp8_combine(monkeypatch, kernels):
    _state(monkeypatch)
    d, calls = _dispatcher()
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert d.token_dispatch(x, torch.ones(4, 2))[0] == "fp8"
    assert d._early_amax.calls == ["take"]
    assert d._combine_fp8_grad_dtype == float8_e5m2

    # The FP8 state changes before the combine: the combine still follows its dispatch.
    _state(monkeypatch, turbo_fp8=False)
    d.combine_preprocess(x)
    d.token_combine(x)
    assert kernels == [("fp8 dispatch", float8_e4m3), ("fp8 unpermute",), ("fp8 combine", float8_e5m2)]
    assert calls == []
    assert d._combine_fp8_grad_dtype is None
    assert d.deepep_dispatcher.handle is None and d.deepep_dispatcher.row_id_map is None


def test_bf16_dispatch_then_bf16_combine(monkeypatch, kernels):
    _state(monkeypatch, turbo_fp8=False)
    d, calls = _dispatcher()
    d._combine_fp8_grad_dtype = float8_e5m2  # left over from an earlier call
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    d.token_dispatch(x, torch.ones(4, 2))
    assert d._early_amax.calls == ["drain"]
    assert d._combine_fp8_grad_dtype is None

    # The FP8 state changes before the combine: the combine still follows its dispatch.
    _state(monkeypatch)
    d.combine_preprocess(x)
    d.token_combine(x)
    assert kernels == []
    assert calls == ["bf16 dispatch", "bf16 unpermute", "bf16 combine"]


def test_fp8_dispatch_without_bwd_keeps_bf16_combine(monkeypatch, kernels):
    _state(monkeypatch)
    d, calls = _dispatcher(bwd=False)
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    d.token_dispatch(x, torch.ones(4, 2))
    d.combine_preprocess(x)
    d.token_combine(x)
    assert kernels == [("fp8 dispatch", float8_e4m3)]
    assert calls == ["bf16 unpermute", "bf16 combine"]
