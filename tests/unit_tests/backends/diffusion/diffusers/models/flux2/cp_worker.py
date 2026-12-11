###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_flux2.py``: one gloo rank of a context-parallel forward/backward on a tiny FLUX.2.

Every rank builds the same seeded model, runs the full
(no-CP) forward/backward as the reference, enables context parallelism on the same instance, and runs again on the same
batch. Results are saved per rank. This file holds no tests."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

#: tiny Klein-like config; 4 heads so Ulysses 2 and 4 divide the head count
CFG = dict(
    patch_size=1, in_channels=16, num_layers=1, num_single_layers=2, attention_head_dim=16, num_attention_heads=4,
    joint_attention_dim=24, timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
)  # fmt: skip
TEXT_LEN = 8  # divisible by 1, 2, 4
GRID = (4, 4)  # 16 image tokens, divisible by 1, 2, 4


def build():
    from primus.backends.diffusion.diffusers.models.flux2.model import (
        PrimusFlux2Transformer,
    )

    torch.manual_seed(0)
    model = PrimusFlux2Transformer(**CFG)
    g = torch.Generator().manual_seed(1)
    raw = {
        "latents": torch.randn(2, CFG["in_channels"], *GRID, generator=g),
        "prompt_embeds": torch.randn(2, TEXT_LEN, CFG["joint_attention_dim"], generator=g),
    }
    latents, cond = model.conditioning_adapter().adapt(raw)
    return model, latents, torch.rand(2, generator=g), cond


def _forward_backward(model, latents, t, cond):
    model.zero_grad(set_to_none=True)
    out = model.predict(latents, t, cond)
    out.square().mean().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.detach().clone(), grads


def run(rank, world, port, out_dir, ulysses):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    # diffusers 0.43 takes ``rank % torch.accelerator.device_count()``: a division by zero on a CPU-only host
    torch.accelerator.device_count = lambda: 1
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        from diffusers.models import attention_dispatch as ad

        from primus.backends.diffusion.diffusers.attention import cp

        model, latents, t, cond = build()
        model.set_attention_backend("native")
        calls = []
        orig = ad._templated_context_parallel_attention

        def counting(*a, **k):
            calls.append(1)
            return orig(*a, **k)

        ad._templated_context_parallel_attention = counting
        ref_out, ref_grads = _forward_backward(model, latents, t, cond)
        n_ref = len(calls)
        cp.enable_context_parallel(model, ulysses, 1)
        cfg = model._parallel_config.context_parallel_config
        out, grads = _forward_backward(model, latents, t, cond)
        for g in grads.values():  # partial gradients per sequence shard: sum them, as the FSDP reduce does
            dist.all_reduce(g)
        torch.save(
            {
                "ref_out": ref_out, "out": out, "ref_grads": ref_grads, "grads": grads,
                "degree": cfg.ulysses_degree * cfg.ring_degree,
                "cp_attention_calls_ref": n_ref, "cp_attention_calls": len(calls) - n_ref,
                "no_grad_keys": sorted(set(ref_grads) ^ set(grads)),
            },
            os.path.join(out_dir, f"flux2_u{ulysses}_{rank}.pt"),
        )  # fmt: skip
    finally:
        dist.destroy_process_group()
