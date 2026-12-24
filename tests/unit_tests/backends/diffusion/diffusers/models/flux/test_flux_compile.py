###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux per-block compile: the single blocks see stride-stable inputs, so the graph count does not grow with the
number of single blocks (CPU, counting backend; dynamo guards strides the same way as with inductor).

Measured before the fix (tiny Flux, 2 double + 3 single blocks, ``dynamic=False``): 3 graphs per mode (double,
single on contiguous inputs, single on the joint-slice strides) = 9 for train, eval batch 2, eval tail 1; the registered
limit is 6.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers.models.transformers.transformer_flux import (  # noqa: E402
    FluxSingleTransformerBlock,
)

from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 3}


def _model(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


def _step(model, batch_size, train):
    latents, t, cond = tm.flux_batch(batch_size)
    latents.requires_grad_(train)
    if train:
        model.train()
        out = model.predict(latents, t, cond)
        out.square().sum().backward()
        return out.detach()
    model.eval()
    with torch.no_grad():
        return model.predict(latents, t, cond)


def test_single_blocks_do_not_add_graphs_per_mode():
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return gm.forward

    model = _model()
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))
    counts = []
    for bs, train in ((2, True), (2, False), (1, False)):  # train, eval batch 2, eval tail 1
        _step(model, bs, train)
        counts.append(len(graphs))
    # one graph for the double blocks and one for the single blocks per mode: 2 + 2 + 2
    assert counts == [2, 4, 6]
    n = len(graphs)
    _step(model, 2, True)
    _step(model, 1, False)
    assert len(graphs) == n  # nothing compiles again


def test_compile_prep_keeps_values_gradients_and_state_dict():
    torch._dynamo.reset()
    eager, other = _model(), _model()
    keys = list(eager.state_dict())
    out_e = _step(eager, 2, True)
    chook.apply_compile(other, CompileConfig(enable=True, backend="eager", fullgraph=True, dynamic=False))
    assert list(other.state_dict()) == keys
    out_c = _step(other, 2, True)
    torch.testing.assert_close(out_c, out_e, rtol=0, atol=0)
    for (n, p), (_, q) in zip(eager.named_parameters(), other.named_parameters()):
        torch.testing.assert_close(q.grad, p.grad, rtol=1e-6, atol=1e-6, msg=n)


def test_prepare_is_idempotent_and_only_runs_with_compile():
    model = _model()
    assert all(
        type(b) is FluxSingleTransformerBlock for b in model.single_transformer_blocks
    )  # eager: stock blocks
    model.prepare_for_compile()
    model.prepare_for_compile()
    assert all(isinstance(b, FluxSingleTransformerBlock) for b in model.single_transformer_blocks)
    assert all(type(b) is not FluxSingleTransformerBlock for b in model.single_transformer_blocks)
    assert len({type(b) for b in model.single_transformer_blocks}) == 1


@pytest.mark.parametrize("batch_size", [2, 1])
def test_single_block_outputs_are_standard_contiguous(batch_size):
    model = _model()
    model.prepare_for_compile()
    block = model.single_transformer_blocks[0]
    h, e = torch.randn(batch_size, 16, 32), torch.randn(batch_size, 6, 32)
    enc, hid = block(h, e, torch.randn(batch_size, 32))
    # batch stride of a standard contiguous tensor, also for batch size 1 (where is_contiguous() ignores it)
    assert enc.stride() == (6 * 32, 32, 1) and hid.stride() == (16 * 32, 32, 1)
