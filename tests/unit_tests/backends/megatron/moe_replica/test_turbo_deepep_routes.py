###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Turbo DeepEP dispatcher hands its replica router the logical routes also when Muse Spark's fused top-k
routing has attached the dispatch indices to the routing map; without replication it uses those indices."""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("importing the Primus-Turbo extension needs a GPU", allow_module_level=True)

pytest.importorskip("primus_turbo")

from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402
    PrimusTurboDeepEPTokenDispatcher,
)

TOKENS, E, TOPK, HIDDEN = 3, 4, 2, 8


def _dispatcher(router):
    pre_dispatched = []

    def pre_dispatch(hidden_states, probs, routing_map, token_indices):
        pre_dispatched.append((routing_map, probs, token_indices))
        return hidden_states, probs

    deepep = SimpleNamespace(tp_size=1, capacity_factor=None, _pre_dispatch=pre_dispatch)
    return pre_dispatched, SimpleNamespace(
        deepep_dispatcher=deepep,
        router=router,
        moe_router_force_load_balancing=False,
        moe_router_force_load_balancing_type="uniform",
        config=SimpleNamespace(moe_router_topk=TOPK, num_moe_experts=E),
    )


def _fused_routes():
    probs = torch.rand(TOKENS, E)
    asc = probs.topk(TOPK, dim=-1).indices.sort(dim=-1).values
    routing_map = torch.zeros(TOKENS, E, dtype=torch.bool).scatter(1, asc, True)
    asc_probs = probs.gather(1, asc)
    routing_map._primus_dispatch_topk = (asc, asc, asc_probs, asc_probs, probs)
    return torch.randn(TOKENS, HIDDEN), routing_map, probs


def test_without_replication_the_fused_indices_are_used():
    hidden, routing_map, probs = _fused_routes()
    pre_dispatched, dispatcher = _dispatcher(router=None)
    _, out_probs = PrimusTurboDeepEPTokenDispatcher.dispatch_preprocess(
        dispatcher, hidden, routing_map, probs
    )
    assert pre_dispatched == []
    assert out_probs is routing_map._primus_dispatch_topk[3]
    assert dispatcher.deepep_dispatcher.token_indices is routing_map._primus_dispatch_topk[0]


def test_replication_remaps_the_logical_routes():
    hidden, routing_map, probs = _fused_routes()
    seen = []
    phys = (torch.zeros(TOKENS, 2 * E), torch.zeros(TOKENS, TOPK, dtype=torch.long))

    def routes(hidden_states, rmap, p, token_indices, topk):
        seen.append((rmap, p, token_indices, topk))
        return hidden_states, None, *phys

    pre_dispatched, dispatcher = _dispatcher(router=SimpleNamespace(routes=routes))
    PrimusTurboDeepEPTokenDispatcher.dispatch_preprocess(dispatcher, hidden, routing_map, probs)
    assert len(seen) == 1
    rmap, p, token_indices, topk = seen[0]
    assert rmap is routing_map and p is probs and token_indices is None and topk == TOPK
    assert len(pre_dispatched) == 1
    assert pre_dispatched[0][0] is None
    assert pre_dispatched[0][1] is phys[0] and pre_dispatched[0][2] is phys[1]
