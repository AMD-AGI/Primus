###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_fused_linear1_cpu.py`` (gloo, CPU, 2 ranks): ``primus_diffusion_flux.fused_linear1`` on FSDP2 and on DDP.

Each single block holds its ``to_qkv`` and ``proj_mlp`` as ONE ``linear1`` parameter and its ``proj_out`` whole. A fake
Primus-Turbo (``fixtures/fake_fp6_turbo.py``: contract-level ``linear_act_fp6`` and the pending form of ``mlp_proj_fp6``) stands in
for the kernels, so what is checked is the wiring on sharded and replicated parameters:

* ``linear1`` is a parameter (a DTensor under FSDP2, a plain tensor under DDP) and the fused op ran;
* the gradients of step 0 equal an unsharded model's with ``fused_single_mlp`` but not ``fused_linear1`` (mean over the two ranks'
  samples), compared under the stock names (the rows of ``linear1`` split back into ``to_q`` / ``to_k`` / ``to_v`` /
  ``proj_mlp``), so the reduce of the one weight and the whole-width contractions are right;
* a second step is finite; under FSDP2 ``save_pretrained`` (every rank calls it) writes the stock names, with ``proj_mlp`` equal to
  the trained rows of ``linear1``, and the result loads in stock diffusers.

The ranks meet on a file (``file://``), so no port is chosen or bound.
"""

import os
import sys

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import _loss
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (
    test_flux_fused_single_linear1 as l1,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (
    test_flux_fused_single_mlp as single,
)


def run(rank, world, init_file, result_dir, sharding):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            _run(rank, world, result_dir, sharding, monkeypatch)
    finally:
        dist.destroy_process_group()


def _sample(index):
    latents, timesteps, conditioning = single.batch(seed=100 + index, b=1)
    target = torch.randn(latents.shape, generator=torch.Generator().manual_seed(500 + index))
    return {
        "noisy_latents": latents,
        "timesteps": timesteps,
        "conditioning": conditioning,
        "target": target,
    }


def _run(rank, world, result_dir, sharding, monkeypatch):
    from diffusers import FluxTransformer2DModel

    from primus.backends.diffusion.diffusers import (
        components,
        models,
        options,
        registry,
    )
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.export.names import clean_name
    from primus.backends.diffusion.diffusers.models.flux import fused_single_mlp
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_qk_norm_rope import (
        RefOp,
    )

    fake = l1.fw.install(monkeypatch)
    sys.modules["primus_turbo.pytorch.ops"].dit_qk_norm_rope = RefOp()

    # the reference: the same weights with fused_single_mlp but not fused_linear1, unsharded, on both ranks' samples
    options.reset_for_tests()
    ref = l1.build(single.flux(seed=11), **single.MXFP6, **l1.BASE)
    for d in range(world):
        sample = _sample(d)
        pred = ref.predict(sample["noisy_latents"], sample["timesteps"], sample["conditioning"])
        (torch.nn.functional.mse_loss(pred.float(), sample["target"]) / world).backward()
    ref_grads = l1.stock_all(ref, {n: p.grad for n, p in ref.named_parameters() if p.grad is not None})
    assert any(n.endswith("single_transformer_blocks.0.proj_mlp.weight") for n in ref_grads)
    fake.reset()
    fused_single_mlp.reset_calls()

    # the run: the model with the key on, built and wrapped by the engine
    options.reset_for_tests()
    options.load(
        {
            **single.MXFP6,
            **l1.ON,
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_parallel": {"sharding": sharding},
        }
    )
    models.load_all(strict=True)
    components.load_all()
    set_parallel_mesh(build_mesh(resolve_dims(world), "cpu"))
    try:
        registry.register_model(FluxTransformer2DModel, name="tiny-flux-linear1-dist")(PrimusFluxTransformer)
    except Exception:  # already registered in this process
        pass
    engine = DiffusersEngine(single.flux(seed=11), EngineConfig(lr=1e-2, device="cpu", autocast_dtype=None))
    engine.initialize()
    names = [n for n, _ in engine.module.named_parameters()]
    assert any(clean_name(n).endswith("single_transformer_blocks.0.linear1.weight") for n in names), names
    assert not any(clean_name(n).endswith("single_transformer_blocks.0.proj_mlp.weight") for n in names)
    sharded = [type(p).__name__ == "DTensor" for _, p in engine.module.named_parameters()]
    assert all(sharded) if sharding == "zero3" else not any(sharded), (sharding, sharded)
    assert engine._is_fsdp() is (sharding == "zero3") and engine._is_ddp() is (sharding == "ddp")

    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(_sample(rank), _loss)
    assert torch.isfinite(torch.as_tensor(out["loss"]).float())
    assert len(fake.LINEAR_ACT_CALLS) >= single.SINGLE and fused_single_mlp.call_count() >= single.SINGLE
    live = {
        n: (p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad)
        for n, p in engine.module.named_parameters()
        if p.grad is not None
    }
    stock = l1.stock_all(engine.module, live)
    assert stock.keys() == ref_grads.keys(), set(stock) ^ set(ref_grads)
    scale = max(float(g.abs().max()) for g in ref_grads.values())
    for name, grad in stock.items():
        err = float((grad - ref_grads[name]).abs().max())
        assert err <= 1e-3 * scale + 1e-7, (name, err, float(ref_grads[name].abs().max()))
    engine.optimizer_step()

    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(_sample(world + rank), _loss)
    engine.optimizer_step()
    assert torch.isfinite(torch.as_tensor(out["loss"]).float()), "the second step is not finite"

    if sharding == "zero3":
        linear1 = {
            clean_name(n): p.full_tensor()
            for n, p in engine.module.named_parameters()
            if clean_name(n) == "single_transformer_blocks.0.linear1.weight"
        }["single_transformer_blocks.0.linear1.weight"]
        path = os.path.join(result_dir, "final")
        engine.save_pretrained(path)  # every rank takes part in the gather
        dist.barrier()
        if rank == 0:
            loaded = FluxTransformer2DModel.from_pretrained(path)
            block = loaded.single_transformer_blocks[0]
            assert not any("linear1" in n for n, _ in loaded.named_parameters())
            assert torch.equal(block.proj_mlp.weight, linear1[l1.QKV :]), "proj_mlp is not the trained rows"
            rows = torch.cat([block.attn.to_q.weight, block.attn.to_k.weight, block.attn.to_v.weight], dim=0)
            assert torch.equal(rows, linear1[: l1.QKV]), "to_q / to_k / to_v are not the trained rows"
        dist.barrier()
    set_parallel_mesh(None)
