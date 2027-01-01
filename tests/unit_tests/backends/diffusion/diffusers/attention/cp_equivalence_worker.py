###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_cp_equivalence.py``: one gloo rank of a context-parallel forward/backward on a tiny model.

Every rank builds the same seeded model, runs the full (no-CP) forward/backward as the reference, enables context
parallelism on the same instance, and runs again on the same batch. Results are saved per rank for the parent to compare.
This file holds no tests; the parent spawns :func:`run`."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

#: text length 8 (divisible by 4) and a 4x4 token grid (16 tokens, divisible by 4) for both models
TEXT_LEN = 8
#: 4 heads: the Ulysses degree divides the head count (CP4 = 4 ranks)
HEADS = {"num_attention_heads": 4}


#: text lengths and valid-token counts per row of the masked Qwen cases: a padded tail in row 1 (and, for "uneven", a text
#: length that does not divide by 4, which the model pads with mask zeros to the CP degree)
MASKED = {"qwen_mask": (8, (8, 5)), "qwen_mask_uneven": (6, (6, 4))}


def build(kind: str, seed: int = 0, data_seed: int = None):
    """``(model, latents, timestep, conditioning)``; fp32, deterministic, text length divisible by 1, 2, 4 and 8.
    ``data_seed`` (default ``seed``) draws a different batch for the same model weights."""
    g = torch.Generator().manual_seed((seed if data_seed is None else data_seed) + 1)
    torch.manual_seed(seed)
    if kind == "flux":
        from primus.backends.diffusion.diffusers.models.flux.model import (
            PrimusFluxTransformer,
        )

        model = PrimusFluxTransformer(**{**tm.FLUX_CONFIG, **HEADS})
        cond = {
            "encoder_hidden_states": torch.randn(2, TEXT_LEN, 32, generator=g),
            "pooled_projections": torch.randn(2, 16, generator=g),
        }
    elif kind in ("qwen", "qwen_unmasked_uneven"):
        # ``qwen_unmasked_uneven``: every prompt of the batch has the same length (the adapter passes no mask) and that
        # length (6) does not divide by the CP degree 4
        model = tm.TinyQwenImage(**{**tm.QWEN_CONFIG, **HEADS})
        text_len = 6 if kind == "qwen_unmasked_uneven" else TEXT_LEN
        cond = {
            "encoder_hidden_states": torch.randn(
                2, text_len, tm.QWEN_CONFIG["joint_attention_dim"], generator=g
            ),
            "encoder_hidden_states_mask": None,
            "img_shapes": [(1, 4, 4)] * 2,
        }
    elif kind in MASKED:
        text_len, valid = MASKED[kind]
        model = tm.TinyQwenImage(**{**tm.QWEN_CONFIG, **HEADS})
        text = torch.randn(2, text_len, tm.QWEN_CONFIG["joint_attention_dim"], generator=g)
        mask = torch.zeros(2, text_len, dtype=torch.long)
        for row, n in enumerate(valid):
            mask[row, :n] = 1
        text = text * mask.unsqueeze(-1)  # zero-padded text, as ``collate_text`` produces
        cond = {
            "encoder_hidden_states": text,
            "encoder_hidden_states_mask": mask,
            "img_shapes": [(1, 4, 4)] * 2,
        }
    else:
        raise ValueError(kind)
    latents = torch.randn(2, 16, 16, generator=g)
    t = torch.rand(2, generator=g)
    return model, latents, t, cond


def _forward_backward(model, latents, t, cond):
    model.zero_grad(set_to_none=True)
    out = model.predict(latents, t, cond)
    out.square().mean().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.detach().clone(), grads


def _lse_math_ops():
    """Test-only CPU stand-ins for the native backend's forward/backward ops with a log-sum-exp, which diffusers' ring
    loop needs (the stock native ops refuse ``return_lse`` and recompute a local softmax in backward). The forward merges
    through ``lse``; the backward is the flash-attention gradient given the fully reduced ``out`` / ``lse``, so it checks
    diffusers' ring forward AND backward (the loop that was broken up to 0.39) and the Primus models' wiring on CPU.
    """

    def forward_op(
        ctx,
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
        return_lse=False,
        _save_ctx=True,
        _parallel_config=None,
    ):
        assert attn_mask is None and not is_causal and dropout_p == 0.0
        if _save_ctx:
            ctx.save_for_backward(query, key, value)
            ctx.scale = scale
        scale = scale if scale is not None else query.shape[-1] ** -0.5
        s = torch.einsum("bqhd,bkhd->bhqk", query, key) * scale
        lse = torch.logsumexp(s, dim=-1)  # [B, H, Sq]
        out = torch.einsum("bhqk,bkhd->bqhd", torch.exp(s - lse.unsqueeze(-1)), value)
        return (out, lse.permute(0, 2, 1)) if return_lse else out  # lse [B, Sq, H]

    def backward_op(ctx, grad_out, query=None, key=None, value=None, out=None, lse=None, **_):
        scale = ctx.scale if ctx.scale is not None else query.shape[-1] ** -0.5
        s = torch.einsum("bqhd,bkhd->bhqk", query, key) * scale
        p = torch.exp(s - lse.permute(0, 2, 1).unsqueeze(-1))
        dv = torch.einsum("bhqk,bqhd->bkhd", p, grad_out)
        dp = torch.einsum("bqhd,bkhd->bhqk", grad_out, value)
        delta = (grad_out * out).sum(-1).permute(0, 2, 1).unsqueeze(-1)  # [B, H, Sq, 1]
        ds = p * (dp - delta)
        return (
            torch.einsum("bhqk,bkhd->bqhd", ds, key) * scale,
            torch.einsum("bhqk,bqhd->bkhd", ds, query) * scale,
            dv,
        )

    return forward_op, backward_op


def run(rank, world, port, out_dir, kind, ulysses, ring, dp=1):
    """``world = dp * ulysses * ring``: the main mesh is ``(dp, ring, ulysses)`` ; every
    data-parallel rank draws its own batch, and the gradients are summed over its CP group only."""
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(1)
    # diffusers 0.43 takes ``rank % torch.accelerator.device_count()`` for its device, a division by zero on a CPU-only
    # host; the CPU ranks all share "device 0"
    torch.accelerator.device_count = lambda: 1
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        from primus.backends.diffusion.diffusers.attention import cp

        if ring > 1:
            from diffusers.models import attention_dispatch as ad

            ad._native_attention_forward_op, ad._native_attention_backward_op = _lse_math_ops()
        cp_size = ulysses * ring
        dp_rank = rank // cp_size
        model, latents, t, cond = build(kind, data_seed=dp_rank)
        model.set_attention_backend("native")
        from diffusers.models import attention_dispatch as ad

        calls = []
        orig_templated = ad._templated_context_parallel_attention

        def counting(*a, **k):
            calls.append(1)
            return orig_templated(*a, **k)

        ad._templated_context_parallel_attention = counting
        ref_out, ref_grads = _forward_backward(model, latents, t, cond)
        n_ref_calls = len(calls)
        # the CP groups are the ring x ulysses axes of the main mesh (no private CP mesh)
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        pm = build_mesh(resolve_dims(world, cp=cp_size, cp_ring=ring), "cpu")
        set_parallel_mesh(pm)
        assert pm.dp_rank == dp_rank
        cp.enable_context_parallel(model, ulysses, ring)
        degree = cp.active_cp_degree(model)
        out, grads = _forward_backward(model, latents, t, cond)
        # every CP rank holds partial parameter gradients (its sequence shard's share): sum them, as the FSDP reduce does
        for g in grads.values():
            dist.all_reduce(g, group=pm.cp_group)
        torch.save(
            {
                "ref_out": ref_out,
                "out": out,
                "ref_grads": ref_grads,
                "grads": grads,
                "degree": degree,
                "cp_attention_calls_ref": n_ref_calls,
                "cp_attention_calls": len(calls) - n_ref_calls,
                "no_grad_keys": sorted(set(ref_grads) ^ set(grads)),
            },
            os.path.join(out_dir, f"{kind}_{ulysses}x{ring}_dp{dp}_{rank}.pt"),
        )
    finally:
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        set_parallel_mesh(None)
        dist.destroy_process_group()
