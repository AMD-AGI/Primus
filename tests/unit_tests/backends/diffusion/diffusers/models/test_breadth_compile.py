###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Per-block ``torch.compile`` of FLUX.2 (Klein config) and Mochi-1 (tiny random models, CPU).

The compile hook compiles each wrap unit on its own (``fullgraph=True``, static shapes). Three checks per model:

* a counting backend: how many graphs a train step, an eval step and an eval tail batch (batch size 1) compile, and that
  a second pass compiles nothing (a graph break would raise with ``fullgraph=True``; a stride or shape change between
  blocks of one class would add graphs). Measured: two graphs per mode, six after the three modes (FLUX.2: its double and
  its single blocks; Mochi-1: its blocks and its last block, which has no context output).
* the eager backend: output, gradients and state-dict keys equal the uncompiled model bit for bit;
* CPU Inductor (skipped without a C++ compiler): the same step within float tolerance, and every parameter gets a
  gradient.
"""

import shutil

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
)
from primus.backends.diffusion.diffusers.models.flux2.model import (  # noqa: E402
    PrimusFlux2Transformer,
)
from primus.backends.diffusion.diffusers.models.mochi.model import (  # noqa: E402
    PrimusMochiTransformer,
)

KLEIN = dict(
    patch_size=1, in_channels=16, num_layers=1, num_single_layers=2, attention_head_dim=16, num_attention_heads=2,
    joint_attention_dim=24, timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
)  # fmt: skip
MOCHI = dict(
    patch_size=2, num_attention_heads=3, attention_head_dim=16, num_layers=2, pooled_projection_dim=48,
    in_channels=12, text_embed_dim=32, time_embed_dim=16,
)  # fmt: skip
MODELS = ("flux2", "mochi")


def _build(name, seed=0):
    torch.manual_seed(seed)
    return PrimusFlux2Transformer(**KLEIN) if name == "flux2" else PrimusMochiTransformer(**MOCHI)


def _batch(name, model, batch_size):
    g = torch.Generator().manual_seed(0)
    if name == "flux2":
        raw = {
            "latents": torch.randn(batch_size, 16, 4, 6, generator=g),
            "prompt_embeds": torch.randn(batch_size, 5, 24, generator=g),
        }
    else:
        raw = {
            "latents": torch.randn(batch_size, 12, 2, 4, 4, generator=g),
            "prompt_embeds": torch.randn(batch_size, 5, 32, generator=g),
        }
    latents, cond = model.conditioning_adapter().adapt(raw)
    return latents, torch.full((latents.shape[0],), 0.4), cond


def _step(name, model, batch_size, train):
    latents, t, cond = _batch(name, model, batch_size)
    if train:
        model.train()
        latents.requires_grad_(True)
        out = model.predict(latents, t, cond)
        out.square().sum().backward()
        return out.detach()
    model.eval()
    with torch.no_grad():
        return model.predict(latents, t, cond)


def _compile(model, backend):
    chook.apply_compile(model, CompileConfig(enable=True, backend=backend, fullgraph=True, dynamic=False))


@pytest.mark.parametrize("name", MODELS)
def test_each_mode_compiles_two_graphs_and_nothing_compiles_again(name):
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return gm.forward

    model = _build(name)
    _compile(model, backend)
    counts = []
    for batch_size, train in ((2, True), (2, False), (1, False)):  # train, eval batch 2, eval tail 1
        _step(name, model, batch_size, train)
        counts.append(len(graphs))
    assert counts == [2, 4, 6]
    _step(name, model, 2, True)
    _step(name, model, 1, False)
    assert len(graphs) == 6  # the second pass hits the caches


@pytest.mark.parametrize("name", MODELS)
def test_the_eager_backend_keeps_values_gradients_and_state_dict_keys(name):
    torch._dynamo.reset()
    plain, compiled = _build(name), _build(name)
    out_plain = _step(name, plain, 2, True)
    _compile(compiled, "eager")
    assert list(compiled.state_dict()) == list(plain.state_dict())
    out_compiled = _step(name, compiled, 2, True)
    torch.testing.assert_close(out_compiled, out_plain, rtol=0, atol=0)
    for (n, p), (_, q) in zip(plain.named_parameters(), compiled.named_parameters()):
        assert q.grad is not None, n
        torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=0, msg=n)


@pytest.mark.skipif(
    shutil.which("g++") is None and shutil.which("c++") is None, reason="Inductor on CPU needs a C++ compiler"
)
@pytest.mark.parametrize("name", MODELS)
def test_cpu_inductor_matches_the_uncompiled_model_and_every_parameter_gets_a_gradient(name):
    torch._dynamo.reset()
    plain, compiled = _build(name), _build(name)
    out_plain = _step(name, plain, 2, True)
    _compile(compiled, "inductor")
    out_compiled = _step(name, compiled, 2, True)
    torch.testing.assert_close(out_compiled, out_plain, rtol=1e-4, atol=1e-5)
    for (n, p), (_, q) in zip(plain.named_parameters(), compiled.named_parameters()):
        assert q.grad is not None, n
        torch.testing.assert_close(q.grad, p.grad, rtol=1e-3, atol=1e-4, msg=n)
