###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_fused_single_mlp_fsdp_cpu.py`` (gloo, CPU, 2 ranks): ``primus_diffusion_flux.fused_single_mlp`` on FSDP2.

The single blocks hold ``proj_out`` as two parameters (``proj_out_attn``, ``proj_out_mlp``), which FSDP2 shards like any
other. A fake Primus-Turbo (exact ``gemm_fp6``, ``mlp_proj_fp6`` as the K-split chain on it) stands in for the kernels, so
what is checked is the wiring on sharded parameters:

* the split parameters exist and are DTensors, and the fused op ran;
* the gradients of step 0 equal an unsharded, unfused MXFP6 model's (mean over the two ranks' samples), compared under the
  stock names (the split halves merged back), so the reduce-scatter of the halves and the K split are exact;
* a second step is finite, and ``save_pretrained`` (every rank calls it) writes the stock ``proj_out`` that equals the
  trained halves side by side and loads in stock diffusers.

The ranks meet on a file (``file://``), so no port is chosen or bound.
"""

import os

import pytest
import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import _loss
from tests.unit_tests.backends.diffusion.diffusers.models.flux import (
    test_flux_fused_single_mlp as single,
)


def run(rank, world, init_file, result_dir):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            _run(rank, world, result_dir, monkeypatch)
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


def _run(rank, world, result_dir, monkeypatch):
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

    proj_calls, _ = single.install_fake_ops(monkeypatch)

    # the reference: the stock MXFP6 model (unfused, unsharded) on both ranks' samples, the mean gradient
    options.reset_for_tests()
    ref = single.build(single.flux(seed=11), **single.MXFP6)
    for d in range(world):
        sample = _sample(d)
        pred = ref.predict(sample["noisy_latents"], sample["timesteps"], sample["conditioning"])
        (torch.nn.functional.mse_loss(pred.float(), sample["target"]) / world).backward()
    ref_grads = {clean_name(n): p.grad for n, p in ref.named_parameters() if p.grad is not None}
    assert any(n.endswith("single_transformer_blocks.0.proj_out.weight") for n in ref_grads)
    proj_calls.clear()
    fused_single_mlp.reset_calls()

    # the run: the same model with the key on, built and sharded by the engine
    options.reset_for_tests()
    options.load(
        {**single.MXFP6, **single.ON, "primus_diffusion_attention": {"backend": "sdpa"}},
    )
    models.load_all(strict=True)
    components.load_all()
    set_parallel_mesh(build_mesh(resolve_dims(world), "cpu"))
    try:
        registry.register_model(FluxTransformer2DModel, name="tiny-flux-single-mlp-fsdp")(
            PrimusFluxTransformer
        )
    except Exception:  # already registered in this process
        pass
    engine = DiffusersEngine(single.flux(seed=11), EngineConfig(lr=1e-2, device="cpu", autocast_dtype=None))
    engine.initialize()
    names = [n for n, _ in engine.module.named_parameters()]
    assert any("single_transformer_blocks.0.proj_out_attn.weight" in n for n in names), names
    assert any("single_transformer_blocks.0.proj_out_mlp.weight" in n for n in names)
    assert not any(clean_name(n).endswith("single_transformer_blocks.0.proj_out.weight") for n in names)
    assert all(type(p).__name__ == "DTensor" for n, p in engine.module.named_parameters()), "not sharded"

    engine.optimizer_zero_grad()
    out = engine.forward_backward_batch(_sample(rank), _loss)
    assert torch.isfinite(torch.as_tensor(out["loss"]).float())
    assert proj_calls and fused_single_mlp.call_count() >= single.SINGLE, "the fused op did not run"
    live = {n: p.grad.full_tensor() for n, p in engine.module.named_parameters() if p.grad is not None}
    stock = engine.module.stock_state_dict(live)  # the halves of proj_out merged back under the stock name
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

    halves = {
        clean_name(n): p.full_tensor()
        for n, p in engine.module.named_parameters()
        if "single_transformer_blocks.0.proj_out_" in n and n.endswith("weight")
    }
    path = os.path.join(result_dir, "final")
    engine.save_pretrained(path)  # every rank takes part in the gather
    dist.barrier()
    if rank == 0:
        loaded = FluxTransformer2DModel.from_pretrained(path)
        proj_out = loaded.single_transformer_blocks[0].proj_out.weight
        joined = torch.cat(
            [
                halves["single_transformer_blocks.0.proj_out_attn.weight"],
                halves["single_transformer_blocks.0.proj_out_mlp.weight"],
            ],
            dim=1,
        )
        assert proj_out.shape == (single.DIM, single.DIM + single.MLP), proj_out.shape
        assert torch.equal(proj_out, joined), "the exported proj_out is not the trained halves side by side"
        assert not any("proj_out_attn" in n or "proj_out_mlp" in n for n, _ in loaded.named_parameters())
    dist.barrier()
    set_parallel_mesh(None)
