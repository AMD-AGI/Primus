###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Turbo usp attention call counter of the diffusers-backend override (CPU, stand-in Primus-Turbo).

Forward calls, backward runs and fallbacks (``COUNT_KEYS``); also under non-reentrant and reentrant activation checkpointing
(every block's forward twice, its backward once), off by default (no hook registered) and silent while dynamo traces.
"""

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.turbo_stand_in import (  # noqa: E402
    FakeUspFunction,
    Truth,
    orig_kernel,
    parallel_config,
)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    # a refused call goes to torch SDPA (diffusers' native backend, which needs a live Ulysses group): a stand-in takes its place
    monkeypatch.setattr(db, "_native_sdpa", lambda query, key, value, **kwargs: query * 0 + 1)
    db.set_call_counting(False)
    db.reset_call_counts()
    yield
    db.set_call_counting(False)
    db.reset_call_counts()


# ------------------------------------------------------------------------------------------ the counter
def _override(truth_kernel=True):
    """A bare override around the stand-in autograd kernel (no diffusers registry): every call is a CP call."""
    truth = Truth()

    def cpk(q, k, v, softmax_scale=None, causal=False, parallel_config=None):
        return FakeUspFunction.apply(q, k, v, truth)

    fn = db.make_override(
        orig_kernel,
        "flash",
        True,
        kernel=lambda q, k, v, softmax_scale=None, causal=False: q * 3,
        override_name="count_t",
        log_prefix="[t]",
        cp_kernel=cpk,
        cp_unequal_kv=True,
    )
    return fn, truth


def _call(fn, s=4, **kw):
    q = torch.ones(1, s, 2, 8, requires_grad=True)
    k = torch.ones(1, s + 2, 2, 8, requires_grad=True)
    return q, fn(q, k, k.clone(), _parallel_config=parallel_config(2), **kw)


def test_counting_is_off_by_default_and_registers_no_hook():
    fn, truth = _override()
    q, out = _call(fn)
    out.sum().backward()
    assert db.call_counts() == {"usp_fwd": 0, "usp_bwd": 0, "fallback": 0}
    assert not out._backward_hooks and truth.fwd == truth.bwd == 1


def test_counting_counts_forward_backward_and_fallback():
    fn, truth = _override()
    db.set_call_counting(True)
    _, out = _call(fn)
    assert db.call_counts() == {"usp_fwd": 1, "usp_bwd": 0, "fallback": 0}  # the backward has not run
    out.sum().backward()
    assert db.call_counts() == {"usp_fwd": 1, "usp_bwd": 1, "fallback": 0}
    _call(fn, dropout_p=0.1)  # an unsupported call: the fallback
    _call(fn, attn_mask=torch.zeros(1))
    assert db.call_counts() == {"usp_fwd": 1, "usp_bwd": 1, "fallback": 2}
    assert (truth.fwd, truth.bwd) == (1, 1)
    db.reset_call_counts()
    assert db.call_counts() == {"usp_fwd": 0, "usp_bwd": 0, "fallback": 0}


def test_a_forward_without_gradient_counts_no_backward():
    fn, truth = _override()
    db.set_call_counting(True)
    with torch.no_grad():
        _call(fn)
    assert db.call_counts() == {"usp_fwd": 1, "usp_bwd": 0, "fallback": 0} and truth.bwd == 0


@pytest.mark.parametrize("blocks", [1, 3, 8])
def test_full_activation_checkpointing_counts_two_forwards_and_one_backward_per_block(blocks):
    """The recompute runs every block's forward again: 2 x blocks forward calls, blocks backward runs (the G2 shape: 32 -> 64 / 32)."""
    from torch.utils.checkpoint import checkpoint

    fn, truth = _override()
    db.set_call_counting(True)

    def block(x):
        k = torch.cat([x, x[:, :2]], dim=1)  # keys longer than the queries
        return fn(x, k, k, _parallel_config=parallel_config(2)) + x

    x = torch.ones(1, 4, 2, 8, requires_grad=True)
    h = x
    for _ in range(blocks):
        h = checkpoint(block, h, use_reentrant=False)
    h.sum().backward()
    assert db.call_counts() == {"usp_fwd": 2 * blocks, "usp_bwd": blocks, "fallback": 0}
    assert (truth.fwd, truth.bwd) == (
        2 * blocks,
        blocks,
    )  # the counter agrees with what the kernel really did


def test_reentrant_checkpointing_counts_the_same():
    from torch.utils.checkpoint import checkpoint

    fn, truth = _override()
    db.set_call_counting(True)

    def block(x):
        k = torch.cat([x, x[:, :2]], dim=1)
        return fn(x, k, k, _parallel_config=parallel_config(2)) + x

    h = torch.ones(1, 4, 2, 8, requires_grad=True)
    for _ in range(3):
        h = checkpoint(block, h, use_reentrant=True)
    h.sum().backward()
    assert db.call_counts() == {"usp_fwd": 6, "usp_bwd": 3, "fallback": 0} and (truth.fwd, truth.bwd) == (
        6,
        3,
    )


class _Block(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kw):
        return self.fn(x, x, x, **kw)


def _compiled(block):
    return torch.compile(block, backend="eager", fullgraph=True, dynamic=False)


def test_counting_does_nothing_while_dynamo_traces_and_counts_the_eager_call():
    """A compiled call is not counted (CP and compile are refused together; a compiled fallback would otherwise mutate module
    state per graph run). It must neither break the trace nor count twice."""
    import torch._dynamo

    torch._dynamo.reset()
    fn, _ = _override()
    block = _Block(fn)
    db.set_call_counting(True)
    x = torch.zeros(1, 4, 2, 8)
    out = _compiled(block)(x, dropout_p=0.1)  # a fallback inside a compiled block
    torch.testing.assert_close(out, x * 0 + 1)
    assert db.call_counts()["fallback"] == 0
    block(x, dropout_p=0.1)  # the same call, eager
    assert db.call_counts()["fallback"] == 1
    torch._dynamo.reset()


def test_counting_off_costs_the_compiled_block_nothing():
    import torch._dynamo

    torch._dynamo.reset()
    fn, _ = _override()
    x = torch.zeros(1, 4, 2, 8)
    torch.testing.assert_close(_compiled(_Block(fn))(x, dropout_p=0.1), x * 0 + 1)
    assert db.call_counts() == {"usp_fwd": 0, "usp_bwd": 0, "fallback": 0}
    torch._dynamo.reset()
