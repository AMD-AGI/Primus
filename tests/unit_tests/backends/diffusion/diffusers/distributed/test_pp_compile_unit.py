###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under pipeline parallelism, single process: the scope of the stage-metadata dry runs, the refusals that stay
(CUDA-graph modes, ``zbv`` / ``dualpipev``, the slice run, quantized linears) and the pass for ``1f1b``, ``gpipe`` and the interleaved
1F1B, the performance policy's compile default under PP and the graph-count log line. The multi-process cases are
``test_pp_compile_cpu.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    _eager_dry_run,
)

# ---------------------------------------------------------------- the dry-run scope


def _graphs(block, x, scope=None):
    """Call a compiled block, inside ``scope`` when given, and return dynamo's graph count so far."""
    from torch._dynamo.utils import counters

    if scope is None:
        block(x)
    else:
        with scope:
            block(x)
    return counters["stats"]["unique_graphs"]


class _Block(torch.nn.Module):
    """A block of this module's own (dynamo does not compile torch's own ``nn.Linear``: its code is skipped)."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 3)

    def forward(self, x):
        return torch.relu(self.proj(x)) * 2


def _compiled_block():
    """A block compiled in place, as the compile hook does it, and a fresh dynamo state."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    block = _Block()
    block.compile(backend="eager", fullgraph=True)
    return block, torch.randn(2, 3)


def test_the_dry_run_runs_a_compiled_block_eagerly_when_compile_is_on(fresh_options):
    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    block, x = _compiled_block()
    with torch.no_grad():
        assert _graphs(block, x, _eager_dry_run()) == 0  # no no-grad cache entry from the dry run
    assert (
        _graphs(block, x) == 1
    )  # outside the scope the same block compiles (and the scope left nothing behind)


def test_a_run_without_compile_gets_no_scope(fresh_options):
    import contextlib

    fresh_options.load({})
    assert isinstance(_eager_dry_run(), contextlib.nullcontext)
    block, x = (
        _compiled_block()
    )  # a block compiled by hand: only the compile option decides what the dry run does
    assert _graphs(block, x, _eager_dry_run()) == 1
