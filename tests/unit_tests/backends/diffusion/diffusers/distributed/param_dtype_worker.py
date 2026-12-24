###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_param_dtype_fsdp_cpu.py`` (gloo, CPU, 2 ranks): ``primus_diffusion_parallel.param_dtype: bfloat16`` on real FSDP2.

* ``flux``: every Flux parameter loads in bf16, so FSDP2 shards them, trains two steps without autocast and keeps the
  parameters, the gradients and the AdamW state in bf16 (also with ``bf16_all_gather: true``, which is then a no-op);
* ``wan``: the Wan class keeps ``scale_shift_table``, the time embedder and ``norm2`` in fp32 inside a bf16 load, which FSDP2 cannot
  shard as one unit: the engine build refuses it, naming the key, before FSDP2 raises its own assertion at the first forward.

The ranks meet on a file (``file://``), so no port is chosen or bound.
"""

import tempfile

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm


def run(rank, world, init_file, case, bf16_all_gather=False):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        {"flux": _flux, "wan": _wan}[case](bf16_all_gather)
    finally:
        dist.destroy_process_group()


def _engine(model, registered_as, stock_cls, bf16_all_gather):
    from primus.backends.diffusion.diffusers import components, options, registry
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"param_dtype": "bfloat16", "bf16_all_gather": bf16_all_gather},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    set_parallel_mesh(build_mesh(resolve_dims(dist.get_world_size()), "cpu"))
    try:
        registry.register_model(stock_cls, name=registered_as)(type(model))
    except Exception:  # already registered in this process
        pass
    # the trainer sets no autocast with bf16 storage (there is nothing to cast)
    cfg = EngineConfig(lr=1e-2, device="cpu", autocast_dtype=None, param_dtype="bfloat16")
    return DiffusersEngine(model, cfg)


def _flux(bf16_all_gather):
    from diffusers import FluxTransformer2DModel
    from torch.distributed.fsdp import FSDPModule

    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    torch.manual_seed(0)
    model = PrimusFluxTransformer(**dict(tm.FLUX_CONFIG, num_attention_heads=2)).to(torch.bfloat16)
    engine = _engine(model, "tiny-flux-param-dtype", FluxTransformer2DModel, bf16_all_gather)
    engine.initialize()
    assert isinstance(engine._base_model(), FSDPModule), "the FSDP hook did not wrap the model"
    params = [p for p in engine.module.parameters() if p.requires_grad]
    assert params and all(p.dtype is torch.bfloat16 for p in params)
    before = [p.to_local().detach().clone() for p in params]
    for step in range(2):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(
            _sample(step * dist.get_world_size() + dist.get_rank(), "cpu", "flux"), _loss
        )
        engine.optimizer_step()
        assert torch.isfinite(torch.as_tensor(out["loss"]).float()), out["loss"]
    assert all(p.dtype is torch.bfloat16 for p in params), "a parameter left bfloat16 during training"
    assert any(not torch.equal(a, p.to_local()) for a, p in zip(before, params)), "no weight changed"
    states = [engine.optimizer.state[p] for p in params]
    assert all(
        st["exp_avg"].dtype is torch.bfloat16 and st["exp_avg_sq"].dtype is torch.bfloat16 for st in states
    )


def _wan(bf16_all_gather):
    from diffusers import WanTransformer3DModel

    with tempfile.TemporaryDirectory() as d:
        tm.tiny_wan().save_pretrained(d)
        model = tm.TinyWan.load({"load_from_pretrained_path": d}, torch_dtype=torch.bfloat16)
    dtypes = {p.dtype for p in model.parameters()}
    assert dtypes == {torch.bfloat16, torch.float32}, f"the fixture no longer mixes dtypes: {dtypes}"
    engine = _engine(model, "tiny-wan-param-dtype", WanTransformer3DModel, bf16_all_gather)
    try:
        engine.initialize()
    except ValueError as exc:
        message = str(exc)
        assert "primus_diffusion_parallel.param_dtype" in message and "FSDP" in message, message
        assert "scale_shift_table" in message or "time_embedder" in message or "norm2" in message, message
        return
    raise AssertionError("a bf16 Wan was sharded with mixed parameter dtypes")
