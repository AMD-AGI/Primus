###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The attention override inside a compiled block (CPU, ``fullgraph=True``).

A ``logging.Logger`` method is not traceable: when the first attention call of a run happens inside a compiled region
(the processor is called from ``FluxTransformerBlock.forward``), dynamo raised ``Unsupported('logging.Logger method
not supported for non-export cases')``. A call that dynamo traces therefore logs nothing and marks nothing as seen; the
first eager call logs the once-only message.

It must also leave no state behind that dynamo guards on. A message recorded in a module-level dict while tracing, with
a step callback that empties the dict after every step, made the double block of the Flux A6W4 switch need a ninth
compiled entry, so a ``fullgraph=True`` run died at the recompile limit (8). The tests below count the compiled entries
of a block that calls the override across the registered step callbacks.
"""

import logging

import pytest

torch = pytest.importorskip("torch")

from torch._dynamo.testing import CompileCounter  # noqa: E402

from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.attention import register  # noqa: E402,F401
from primus.backends.diffusion.diffusers.attention import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402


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
        out = _compiled(_Block())(
            x, return_lse=True
        )  # a call only the original kernel serves: falls back to it
    torch.testing.assert_close(out, x * 0)
    assert db._warned == set() and not caplog.records


def test_an_eager_call_after_the_compiled_run_logs_once(caplog):
    x = torch.zeros(1, 4, 2, 8)
    block = _Block()
    _compiled(block)(x, return_lse=True)
    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        block(x, return_lse=True)
        block(x, return_lse=True)
    assert sum("falling back" in r.getMessage() for r in caplog.records) == 1


class _Switched(torch.nn.Module):
    """The attention call, then a branch on a Python flag, like the double block of the A6W4 switch: the precision flip
    is a guard change, so each value of the flag is one compiled entry."""

    def __init__(self):
        super().__init__()
        self.attn = db.make_override(
            _orig, "flash", True, kernel=_kernel, override_name="compile_t", log_prefix="[t]"
        )

    def forward(self, x, flip):
        y = self.attn(x, x, x)
        return y * 2 if flip else y * 3


def _attention_step_callbacks():
    """The step callbacks the attention component registers (found by module, whatever their name)."""
    callbacks = [c for c in extension_points.step_callbacks if type(c).__module__ == turbo.__name__]
    assert callbacks
    return callbacks


def test_a_block_that_calls_the_override_has_one_compiled_entry_per_variant():
    counter = CompileCounter()
    block = torch.compile(_Switched(), backend=counter, fullgraph=True, dynamic=False)
    x = torch.ones(1, 4, 2, 8)
    # the first call, the second one (state a traced call left behind), a new variant, the first variant again
    for flip in (False, False, True, True, False):
        out = block(x, flip)
        torch.testing.assert_close(out, (x + 1) * (2 if flip else 3))
    assert counter.frame_count == 2


def test_compiled_entries_do_not_grow_across_the_step_callbacks(monkeypatch):
    # The MLPerf warm-up compiles both variants before the first step, with no step callback in between; the real
    # steps then run the callbacks after every step. A dict emptied by the callback and read by the compiled block
    # was one more entry for the first post-switch call of the first real step, and one more at every later change.
    # Turbo attention is installed, so the callback has something to say
    monkeypatch.setattr(turbo, "_installed", "flash")
    counter = CompileCounter()
    block = torch.compile(_Switched(), backend=counter, fullgraph=True, dynamic=False)
    x = torch.ones(1, 4, 2, 8)
    for flip in (False, False, True, True):
        block(x, flip)
    warm_up = counter.frame_count
    for step in range(1, 4):
        for callback in _attention_step_callbacks():
            callback.on_step_end(None, step, {})
        block(x, True)
        block(x, False)
        block(x, True)
    assert counter.frame_count == warm_up, "the step callbacks added compiled entries"
    assert warm_up == 2


def test_the_messages_are_still_logged_once_in_eager(caplog):
    x = torch.zeros(1, 4, 2, 8)
    block = _Block()
    with caplog.at_level(logging.INFO, logger=db.logger.name):
        block(x)
        block(x)
        block(x, return_lse=True)
        block(x, return_lse=True)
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
