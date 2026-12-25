###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Turbo DeepEP dispatcher's row-bounded stage-2 wiring (``turbo_sync_free_moe_row_bounded``):
dispatch_postprocess hands the received-row count to combine_preprocess, a preprocessing issued for
another dispatch is not used, combine_preprocess without a prior row-bounded postprocess is refused,
and the preconditions are named. The row-bounded kernels are stubbed (test_moe_row_bound.py tests them
against Turbo bit for bit), so this runs the dispatcher's own code only."""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires a GPU (Primus-Turbo)", allow_module_level=True)

pytest.importorskip("primus_turbo")

from primus_turbo.pytorch.core.backend import BackendType  # noqa: E402

from primus.backends.megatron.core.extensions import primus_turbo as pt  # noqa: E402
from primus.backends.megatron.core.extensions._triton import (  # noqa: E402
    moe_row_bound as mrb,
)


def _dispatcher(row_bounded=True, backend=BackendType.TURBO, worst_case=True):
    d = object.__new__(pt.PrimusTurboDeepEPTokenDispatcher)
    d.use_row_bounded_moe = row_bounded
    d._permute_preprocessed = None
    d._num_received = None
    d.config = SimpleNamespace(moe_router_dtype="fp32")
    d._fp8_permute_dtypes = lambda: (None, None)
    d.deepep_dispatcher = SimpleNamespace(
        tokens_per_expert=torch.empty(0 if worst_case else 4),
        permute_backend=backend,
        dispatched_indices=torch.zeros(8, 4, dtype=torch.int64),
        num_local_experts=4,
        router_topk=4,
        pad_multiple=16,
    )
    return d


@pytest.fixture
def stubs(monkeypatch):
    calls = {"permute": [], "unpermute": []}

    def permute(hidden, indices, probs, **kw):
        calls["permute"].append(kw)
        bound = torch.tensor([5])
        return hidden.clone(), torch.zeros(8, 9, dtype=torch.int32), torch.ones(4), bound, probs.clone()

    def unpermute(hidden, row_id_map, bound, **kw):
        calls["unpermute"].append(bound)
        return hidden.clone()

    monkeypatch.setattr(mrb, "row_bounded_permute", permute)
    monkeypatch.setattr(mrb, "row_bounded_unpermute", unpermute)
    return calls


def test_the_received_count_goes_from_postprocess_to_combine_once(stubs):
    d = _dispatcher()
    x, probs = torch.randn(8, 16), torch.rand(8, 4)
    d.dispatch_postprocess(x, probs)
    assert stubs["permute"][0]["num_permuted_tokens"] == -1 and stubs["permute"][0]["preprocessed"] is None
    assert d.deepep_dispatcher.tokens_per_expert is None and d._num_received is not None
    d.combine_preprocess(x)
    assert int(stubs["unpermute"][0]) == 5 and d._num_received is None
    with pytest.raises(RuntimeError, match="without a row-bounded dispatch_postprocess"):
        d.combine_preprocess(x)


def test_a_preprocessing_issued_for_another_dispatch_is_not_used(stubs):
    d = _dispatcher()
    d._permute_preprocessed = SimpleNamespace(
        topk_indices=torch.zeros(8, 4, dtype=torch.int64)
    )  # not the same
    d.dispatch_postprocess(torch.randn(8, 16), torch.rand(8, 4))
    assert stubs["permute"][0]["preprocessed"] is None and d._permute_preprocessed is None
    same = SimpleNamespace(topk_indices=d.deepep_dispatcher.dispatched_indices)
    d.deepep_dispatcher.tokens_per_expert = torch.empty(0)
    d._permute_preprocessed = same
    d.dispatch_postprocess(torch.randn(8, 16), torch.rand(8, 4))
    assert stubs["permute"][1]["preprocessed"] is same


@pytest.mark.parametrize(
    "kw, probs_dtype, needs",
    [
        (dict(worst_case=False), torch.float32, "worst-case allocation mode"),
        (dict(backend=None), torch.float32, "permute backend"),
        ({}, torch.float64, "float32 routing probabilities"),
    ],
)
def test_the_preconditions_are_named(stubs, kw, probs_dtype, needs):
    d = _dispatcher(**kw)
    with pytest.raises(ValueError, match=needs):
        d.dispatch_postprocess(torch.randn(8, 16), torch.rand(8, 4, dtype=probs_dtype))


def test_off_keeps_turbos_path(stubs):
    d = _dispatcher(row_bounded=False)
    seen = []
    d.deepep_dispatcher._post_dispatch = lambda h, p: seen.append("post") or (h, torch.ones(4), p)
    d.deepep_dispatcher._pre_combine = lambda h: seen.append("pre") or h
    x = torch.randn(8, 16)
    d.dispatch_postprocess(x, torch.rand(8, 4))
    d.combine_preprocess(x)
    assert seen == ["post", "pre"] and not stubs["permute"] and not stubs["unpermute"]
