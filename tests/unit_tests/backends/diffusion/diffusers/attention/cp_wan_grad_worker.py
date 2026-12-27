###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_wan_grad.py``: per-parameter gradients of tiny Wan (cross-attention to replicated text, patch
embedding, norms, ``scale_shift_table``, condition embedder) under CP, against the 1-rank gradients.

The loss is the trainer's: ``mse_loss(pred.float(), target.float()).mean()`` of the full-sequence output, so every CP
rank holds the full loss. ``ulysses`` and ``ring`` give the CP layout (world = ulysses x ring). Ring runs on CPU through
diffusers' ring loop with test-only log-sum-exp stand-ins for the native attention ops (the Turbo kernel does not run
on CPU; attention is the native SDPA-equivalent math). Two paths: ``plain`` (gradients summed over the CP group by hand) and ``fsdp`` (real
``apply_fsdp``: reduce over ``dp_shard_cp``, divide factor ``dp_size``). ``mode`` is ``fp32`` or ``bf16`` (autocast, as
the engine). ``mutant`` (default ``None``) injects a known bug so that ``test_cp_wan_grad.py`` can check that the
comparison fails on it: ``divide`` (wrong FSDP gradient divide factor), ``lse_base2`` (a log2-based log-sum-exp, the
realistic bug of a kernel) or ``lse_layout`` (log-sum-exp returned as ``[B, H, S]``). This file holds no tests."""

import copy
import math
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


def run(rank, world, port, out_dir, mode, path, ulysses=2, ring=1, mutant=None):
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

        if ring > 1:
            # diffusers' ring loop needs the log-sum-exp ops; the stock native ops have none (test-only CPU stand-ins)
            from diffusers.models import attention_dispatch as ad

            from tests.unit_tests.backends.diffusion.diffusers.attention.cp_equivalence_worker import (
                _lse_math_ops,
            )

            forward_op, backward_op = _lse_math_ops()
            if mutant in ("lse_base2", "lse_layout"):
                good_forward = forward_op

                def forward_op(*args, **kw):  # noqa: F811
                    res = good_forward(*args, **kw)
                    if not isinstance(res, tuple):  # no log-sum-exp requested
                        return res
                    out, lse = res
                    return (out, lse / math.log(2)) if mutant == "lse_base2" else (out, lse.permute(0, 2, 1))

            def backward_f32(ctx, grad_out, query=None, key=None, value=None, out=None, lse=None, **kw):
                # under bf16 autocast the saved tensors are bf16 and lse is fp32: do the gradient in fp32
                f32 = [t.float() for t in (grad_out, query, key, value, out, lse)]
                grads = backward_op(ctx, f32[0], *f32[1:5], lse=f32[5], **kw)
                return tuple(g.to(query.dtype) for g in grads)

            ad._native_attention_forward_op, ad._native_attention_backward_op = forward_op, backward_f32
        model, latents, t, cond, target = _build()
        model.set_attention_backend("native")
        ref = copy.deepcopy(model)
        ref_fp32 = copy.deepcopy(model)
        _loss(ref_fp32, latents, t, cond, target, "fp32").backward()
        _loss(ref, latents, t, cond, target, mode).backward()
        pm = build_mesh(resolve_dims(world, cp=ulysses * ring, cp_ring=ring), "cpu")
        set_parallel_mesh(pm)
        cpmod.enable_context_parallel(model, ulysses, ring)
        if path == "fsdp":
            from torch.distributed.fsdp import FSDPModule

            from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp

            apply_fsdp(model, pm, reshard_after_forward=False)
            for m in model.modules():
                if isinstance(m, FSDPModule):
                    m.set_force_sum_reduction_for_comms(True)
                    if mutant == "divide":
                        m.set_gradient_divide_factor(float(world))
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
            os.path.join(out_dir, f"wangrad_{mode}_{path}_u{ulysses}r{ring}{mutant or ''}_{rank}.pt"),
        )
    finally:
        set_parallel_mesh(None)
        dist.destroy_process_group()
