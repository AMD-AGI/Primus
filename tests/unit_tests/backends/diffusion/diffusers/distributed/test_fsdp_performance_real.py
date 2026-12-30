###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``performance`` FSDP defaults on real FSDP2 (one gloo rank, CPU), not on a recording ``fully_shard``: the wrap
units hold their unsharded parameters in bf16 while the root holds fp32 (at one rank torch skips the all-gather and
casts the parameters locally: the dtype of the unsharded parameters is checked, the dtype on the wire is not), the
last unit and the root stay unsharded after the forward, the gradients are finite fp32, and the per-block
``torch.compile`` with ``fullgraph=True`` runs over the FSDP2 units (dynamo traces them with FSDP2's own hooks
skipped). The compile uses the ``eager`` backend: dynamo tracing and the fullgraph check are covered, Inductor code
generation is not."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402
from torch.distributed.device_mesh import init_device_mesh  # noqa: E402
from torch.distributed.fsdp import FSDPModule  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.compile.hook import (  # noqa: E402
    CompileBuildHook,
)
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


@pytest.fixture
def one_rank_group():
    own = not dist.is_initialized()
    if own:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    if own:
        dist.destroy_process_group()


@pytest.fixture
def performance_fsdp_model(one_rank_group, fresh_options, monkeypatch):
    """The tiny Wan (2 blocks), wrapped by the FSDP build hook under the resolved ``performance`` policy."""
    components.load_all()
    fresh_options.load(
        {
            "primus_diffusion_perf": {"policy": "performance"},
            "primus_diffusion_compile": {"backend": "eager"},
        }
    )
    fresh_options.validate()
    pp.validate()
    pp.apply(pp.resolve(pp.Facts(fsdp=True), {}))
    mesh = init_device_mesh("cpu", (1,))
    monkeypatch.setattr(
        fsdp,
        "get_parallel_mesh",
        lambda: SimpleNamespace(fsdp_mesh=mesh, mesh=mesh, dims=SimpleNamespace(cp=1), dp_size=1),
    )
    model = tm.tiny_wan(0)
    hook = fsdp.FsdpBuildHook()
    assert hook.applies(model, None)
    hook.apply(model, SimpleNamespace(autocast_dtype=torch.bfloat16))
    return model


def _forward(model):
    latents, timestep, cond = tm.wan_batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return model.predict(latents, timestep, cond)


def _live_weight(module):
    return next(module.parameters())


def test_the_defaults_wrap_every_unit_and_the_root(performance_fsdp_model):
    model = performance_fsdp_model
    assert isinstance(model, FSDPModule)
    assert all(isinstance(block, FSDPModule) for block in model.blocks)


def test_gathers_are_bf16_for_blocks_and_fp32_for_the_root_and_the_last_unit_stays_unsharded(
    performance_fsdp_model,
):
    model = performance_fsdp_model
    out = _forward(model)
    first, last = model.blocks[0], model.blocks[-1]
    # resharded after the forward: the module holds its fp32 shard (a DTensor)
    assert type(_live_weight(first)).__name__ == "DTensor" and _live_weight(first).dtype == torch.float32
    # not resharded: the gathered parameters, bf16 for a wrap unit
    assert type(_live_weight(last)).__name__ == "Parameter" and _live_weight(last).dtype == torch.bfloat16
    # the root's own parameters (embedders, final norm and projection) are gathered in fp32, and stay gathered
    root_own = next(model.proj_out.parameters())
    assert type(root_own).__name__ == "Parameter" and root_own.dtype == torch.float32
    out.float().pow(2).mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.dtype == torch.float32 for g in grads)
    assert all(torch.isfinite(g.to_local()).all() for g in grads)


def test_per_block_compile_with_fullgraph_runs_over_the_fsdp_units_and_matches_eager(performance_fsdp_model):
    from torch._dynamo.utils import counters

    model = performance_fsdp_model
    eager = _forward(model).detach().clone()
    torch._dynamo.reset()
    counters.clear()
    try:
        CompileBuildHook().apply(model, SimpleNamespace(autocast_dtype=torch.bfloat16))
        compiled = _forward(model)  # fullgraph=True: a graph break would raise here
        compiled.float().pow(2).mean().backward()
        assert counters["stats"]["unique_graphs"] >= 1
        assert not counters["graph_break"]
        torch.testing.assert_close(compiled.detach(), eager, rtol=2e-2, atol=2e-2)
        assert all(torch.isfinite(p.grad.to_local()).all() for p in model.parameters() if p.grad is not None)
    finally:
        torch._dynamo.reset()
