###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The attention override's once-only log lines inside a compiled block (CPU, ``fullgraph=True``).

A ``logging.Logger`` method is not traceable: when the first attention call of a run happens inside a compiled region
(the processor is called from ``FluxTransformerBlock.forward``), dynamo raised ``Unsupported('logging.Logger method
not supported for non-export cases')``. The messages are now skipped while tracing and logged by the first eager call.
"""

import logging

import pytest

torch = pytest.importorskip("torch")

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)


def _orig(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, window_size=None,
          return_lse=False, _parallel_config=None, **kw):  # fmt: skip
    return query * 0


def _kernel(q, k, v, softmax_scale=None, causal=False):
    return q + 1


class _Block(torch.nn.Module):
    """First (and only) attention call is inside forward, like a transformer block calling its processor."""

    def __init__(self, **kw):
        super().__init__()
        self.attn = db.make_override(
            _orig, "flash", True, kernel=_kernel, override_name="compile_t", log_prefix="[t]", **kw
        )

    def forward(self, x, **attn_kw):
        return self.attn(x, x, x, **attn_kw)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(db, "_announced", set())
    monkeypatch.setattr(db, "_warned", set())
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _compiled(block):
    return torch.compile(block, backend="eager", fullgraph=True, dynamic=False)


def test_first_served_call_inside_a_compiled_block_does_not_trace_the_logger(caplog):
    x = torch.zeros(1, 4, 2, 8)
    with caplog.at_level(logging.INFO, logger=db.logger.name):
        out = _compiled(_Block())(x)
    torch.testing.assert_close(out, x + 1)
    assert not [
        r for r in caplog.records if "first" in r.getMessage()
    ]  # skipped while tracing, not marked seen
    assert db._announced == set()


def test_fallback_warning_inside_a_compiled_block_does_not_trace_the_logger(caplog):
    x = torch.zeros(1, 4, 2, 8)
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        out = _compiled(_Block())(x, dropout_p=0.1)  # an unsupported call: falls back to the original kernel
    torch.testing.assert_close(out, x * 0)
    assert db._warned == set()


def test_the_messages_are_still_logged_once_in_eager(caplog):
    x = torch.zeros(1, 4, 2, 8)
    block = _Block()
    with caplog.at_level(logging.INFO, logger=db.logger.name):
        block(x)
        block(x)
        block(x, dropout_p=0.1)
        block(x, dropout_p=0.1)
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("first call served" in m for m in msgs) == 1
    assert sum("falling back" in m for m in msgs) == 1
    # a compiled run followed by eager: the eager call logs (the compiled trace did not use up the message)
    torch._dynamo.reset()
    db._announced.clear()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=db.logger.name):
        _compiled(_Block())(x)
        _Block()(x)
    assert sum("first call served" in r.getMessage() for r in caplog.records) == 1
