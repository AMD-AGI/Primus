###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_wan_grad.py``: per-parameter gradients of tiny Wan (cross-attention to replicated text, patch
embedding, norms, ``scale_shift_table``, condition embedder) under CP, against the 1-rank gradients.

The loss is the trainer's: ``mse_loss(pred.float(), target.float()).mean()`` of the full-sequence output, so every CP
rank holds the full loss. Two paths: ``plain`` (gradients summed over the CP group by hand) and ``fsdp`` (real
``apply_fsdp``: reduce over ``dp_shard_cp``, divide factor ``dp_size``). ``mode`` is ``fp32`` or ``bf16`` (autocast, as
the engine). This file holds no tests."""

import copy
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

BATCH = 2


def _build(seed=0):
    torch.manual_seed(seed)
    model = tm.TinyWan(**tm.WAN_CONFIG)
    # non-trivial (not zero / one) norm and modulation parameters so that their gradients are not degenerate
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim == 1 and ("norm" in n or "bias" in n):
                p.add_(0.1 * torch.randn_like(p))
    g = torch.Generator().manual_seed(seed + 1)
    latents = torch.randn(BATCH, 4, 2, 4, 4, generator=g)
    t = torch.rand(BATCH, generator=g)
    cond = {"encoder_hidden_states": torch.randn(BATCH, 5, tm.WAN_CONFIG["text_dim"], generator=g)}
    target = torch.randn(BATCH, 4, 2, 4, 4, generator=g)
    return model, latents, t, cond, target


def _loss(model, latents, t, cond, target, mode):
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=(mode == "bf16")):
        pred = model.predict(latents, t, cond)
    return torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="none").mean()


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def run(rank, world, port, out_dir, mode, path, ulysses=2):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    torch.accelerator.device_count = lambda: 1
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=120))
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    try:
        from primus.backends.diffusion.diffusers.attention import cp as cpmod
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )

        model, latents, t, cond, target = _build()
        model.set_attention_backend("native")
        ref = copy.deepcopy(model)
        ref_fp32 = copy.deepcopy(model)
        _loss(ref_fp32, latents, t, cond, target, "fp32").backward()
        _loss(ref, latents, t, cond, target, mode).backward()
        pm = build_mesh(resolve_dims(world, cp=ulysses), "cpu")
        set_parallel_mesh(pm)
        cpmod.enable_context_parallel(model, ulysses, 1)
        if path == "fsdp":
            from torch.distributed.fsdp import FSDPModule

            from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp

            apply_fsdp(model, pm, reshard_after_forward=False)
            for m in model.modules():
                if isinstance(m, FSDPModule):
                    m.set_force_sum_reduction_for_comms(True)
        loss = _loss(model, latents, t, cond, target, mode)
        loss.backward()
        if path == "fsdp":
            grads = {
                n: p.grad.full_tensor().clone() for n, p in model.named_parameters() if p.grad is not None
            }
        else:
            grads = _grads(model)
            for g in grads.values():
                dist.all_reduce(g, group=pm.cp_group)
        torch.save(
            {
                "loss": float(loss.detach()),
                "ref_loss": float(_loss(ref_fp32, latents, t, cond, target, "fp32").detach()),
                "grads": grads,
                "ref_grads": _grads(ref),
                "fp32_grads": _grads(ref_fp32),
            },
            os.path.join(out_dir, f"wangrad_{mode}_{path}_{rank}.pt"),
        )
    finally:
        set_parallel_mesh(None)
        dist.destroy_process_group()
