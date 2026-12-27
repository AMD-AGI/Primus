###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_nucleus_cp.py`` (gloo / CPU / fp32): Ulysses context parallelism of the real tiny Nucleus-Image model (token-choice
top-2 + shared expert, a video latent with the grid (3, 4, 6) = 72 image tokens, 6 text tokens, 2 heads), run through the real engine
(build hooks: context parallelism, token-choice swap, expert parallelism, FSDP2) and the real ``TokenChoiceCallback`` (aux-loss scale,
gate-bias update), against one process on the same weights with the same samples.

Rungs (the pass criteria are those of the build brief, not loosened):

* ``cp2`` (R2): CP2 on 2 ranks against 1 rank, same sample, forward and backward. Output relative error <= 1e-5, the loss equal,
  every parameter's gradient <= 1e-4 by Frobenius norm, at least half of the gradients non-zero, all finite, the same name set.
* ``cp2_ep2`` / ``dp2_cp2_ep2`` (R3): CP2 x EP2 (world 2, the EP group is the CP group) and DP2 x CP2 x EP2 (world 4) against 1 rank with the
  same global batch and one optimizer step: per-parameter gradients <= 1e-4, the token-choice loads (integer counts after the reduce over
  the data x context group) bitwise equal, the gate bias after ``update_bias`` equal to 1e-6.
* ``mut_*`` (R3-mut): the R3 comparison under a mutant that must fail: (a) the FSDP divide factor dp x cp instead of dp; (b) the gate
  counts not reduced over the context group; (c) the ``pos_embed`` split dropped (RoPE full on every rank); (c2) every rank takes the
  first shard of the RoPE table; (c3) the text split at block 0 alone (the plan of the build brief).
* ``cp2_carry`` (R4): the carry at the stage boundary is ``nucleus_cp_carry_meta`` (full-length text, seen by a torch pre-hook on a block, which
  runs before diffusers' split), and inside the block the text is ``T/cp``.
* ``cp2_ac`` (R5): activation checkpointing on against off under CP2: gradients bitwise equal.

* ``g1*`` (G1, ``--device cuda``, nccl / RCCL): the same comparisons at the nucleus32 width (dim 2048 = 16 x 128, 128 experts of width 1344,
  top-8 + shared, 6 blocks: 0-2 dense, 3-4 MoE, 5 dense; 1,248 image tokens, 64 text tokens, one sample per micro-batch) on 4 GPUs, fp32 without
  TF32: ``g1a_dp2_cp2_ep2`` and ``g1a_cp4_ep4`` against 1 GPU (output <= 1e-5, loss <= 1e-6, every gradient <= 1e-4, loads bitwise, bias <= 1e-6;
  a loads mismatch alone exits 3 and is rerun with ``--seed-bump 1``), ``g1_mut_divide_dp_cp`` (must be killed on every rank) and ``g1b_bf16_flash``
  (bf16 autocast, ``attention.backend: flash``: the CP gradient error against the fp32 reference stays within 2 x the 1-GPU bf16 error).
  The device is a worker argument (``--device``), not an environment switch.
* ``g2b*`` (G2b): the Turbo usp path for queries and keys of different lengths. ``g2blike_standin`` is the host rehearsal on a stand-in Primus-Turbo
  (fp32, gloo; the usp kernel gathers the rank-ordered keys and runs SDPA): the override must serve every attention call with it, the counter must
  read twice the blocks forward and once backward under activation checkpointing, and the gradients must equal the one-rank reference
  (``g1a`` bands). ``g2b_grad`` (``--device cuda``, 4 GPUs, bf16 autocast, real Primus-Turbo with a usp kernel that takes a separate key length) runs
  the Turbo run and the fallback run (the capability check forced to "no": torch SDPA) with the G1b bands against the fp32 reference, the
  Turbo run against the fallback run directly, and the counts of each run. ``*_mut_*``: the usp output doubled, which must be killed.
  ``g2b_grad`` ran on 4 MI355X GPUs, the Turbo run and the fallback run, and passed the bands and the counts. The Turbo
  run needs a Primus-Turbo whose usp kernel takes a separate key length.
  The mutant case ``g2b_mut_usp_out_x2`` has not been run on a GPU.

``main`` runs cases and prints the measured numbers. This file holds no pytest tests."""

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

LR = 1e-3
SEED = 7
GRID = (3, 4, 6)
TOKENS = 72
TEXT = 6
BATCH = 2
AUX = 0.1
BIAS = 0.05
HEADS = 2
ARCH = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=4,
    attention_head_dim=32,
    num_attention_heads=HEADS,
    joint_attention_dim=48,
    axes_dims_rope=(8, 12, 12),
    moe_enabled=True,
    dense_moe_strategy="leave_first_block_dense",
    num_experts=8,
    moe_intermediate_dim=32,
    capacity_factors=2.0,
    use_grouped_mm=False,
)
MOE_LAYERS = 3
IN_CH = 16
TOPK = 2
EXPERT_BACKEND = "loop"
ATTN = "sdpa"
AUTOCAST = None  #: ``torch.bfloat16`` for the bf16 runs (fp32 parameters, bf16 compute)
DEVICE = "cpu"  #: the run device of this process, set by ``run`` from the ``--device`` argument
SEED_BUMP = 0  #: added to ``SEED`` (the data-parallel generators): the rerun after a top-k near-tie

PROFILES = {
    "cpu": {},  # the module defaults above: the tiny model
    # nucleus32 width, 6 blocks (0-2 dense, 3-4 MoE, 5 dense), latent [16, 3, 32, 52] = 1,248 packed image tokens, 64 text tokens
    "g1": dict(
        GRID=(3, 16, 26),
        TOKENS=1248,
        TEXT=64,
        BATCH=1,
        IN_CH=64,
        TOPK=8,
        MOE_LAYERS=2,
        EXPERT_BACKEND="loop",  # grouped_mm needs bf16 / fp16 expert inputs (ep_token_choice.py), so fp32 uses the loop
        ARCH=dict(
            patch_size=2,
            in_channels=64,
            out_channels=16,
            num_layers=6,
            attention_head_dim=128,
            num_attention_heads=16,
            num_experts=128,
            moe_intermediate_dim=1344,
            moe_enabled=True,
            dense_moe_strategy="leave_first_three_and_last_block_dense",
            capacity_factors=8.0,
            use_grouped_mm=False,
        ),
    ),
}
_DEFAULTS = {
    k: globals()[k]
    for k in ("GRID", "TOKENS", "TEXT", "BATCH", "ARCH", "MOE_LAYERS", "IN_CH", "TOPK", "EXPERT_BACKEND")
}


def set_profile(name):
    globals().update(_DEFAULTS)
    globals().update(PROFILES[name])


class LoadsMismatch(AssertionError):
    """The token-choice loads differ (a top-k near-tie on the GPU): the only failure that earns the one rerun with another seed."""


CASES = {
    "cp2": dict(world=2, cp=2, ep=1, M=1, rung="R2"),
    "cp2_ep2": dict(world=2, cp=2, ep=2, M=2, rung="R3"),
    "dp2_cp2_ep2": dict(world=4, cp=2, ep=2, M=2, rung="R3"),
    "cp2_carry": dict(world=2, cp=2, ep=1, M=1, kind="carry", rung="R4"),
    "cp2_ac": dict(world=2, cp=2, ep=2, M=1, kind="ac", rung="R5"),
    # mutants: each must fail the R3 comparison
    "mut_divide_dp_cp": dict(
        world=2, cp=2, ep=2, M=2, mutant="divide_dp_cp", rung="R3-mut", kill=("assertion", "")
    ),
    "mut_gate_no_cp_reduce": dict(
        world=2, cp=2, ep=2, M=2, mutant="gate_no_cp_reduce", rung="R3-mut", kill=("assertion", "")
    ),
    "mut_no_pos_split": dict(
        world=2,
        cp=2,
        ep=2,
        M=2,
        mutant="no_pos_split",
        rung="R3-mut",
        kill=("exception", "must match the size of tensor"),
    ),
    # the text split at block 0 alone (the plan of the build brief): the later blocks see the full text against a split rotary table
    "mut_text_split_block0_only": dict(
        world=2,
        cp=2,
        ep=2,
        M=2,
        mutant="text_block0_only",
        rung="R3-mut",
        kill=("exception", "must match the size of tensor"),
    ),
    "mut_rope_rank0": dict(
        world=2, cp=2, ep=2, M=2, mutant="rope_rank0", rung="R3-mut", kill=("assertion", "")
    ),
    "mut_divide_dp_cp_dp2": dict(
        world=4, cp=2, ep=2, M=2, mutant="divide_dp_cp", rung="R3-mut", kill=("assertion", "")
    ),
    "mut_gate_no_cp_reduce_dp2": dict(
        world=4, cp=2, ep=2, M=2, mutant="gate_no_cp_reduce", rung="R3-mut", kill=("assertion", "")
    ),
    "mut_no_pos_split_dp2": dict(
        world=4,
        cp=2,
        ep=2,
        M=2,
        mutant="no_pos_split",
        rung="R3-mut",
        kill=("exception", "must match the size of tensor"),
    ),
    "mut_rope_rank0_dp2": dict(
        world=4, cp=2, ep=2, M=2, mutant="rope_rank0", rung="R3-mut", kill=("assertion", "")
    ),
    # the G1 code paths on the tiny model (the host runs of what G1 runs on GPUs): output check, activation checkpointing, loads-first order, the bf16 yardstick
    "g1like_dp2_cp2_ep2": dict(world=4, cp=2, ep=2, M=1, rung="G1a", check_out=True, ac=True),
    "g1like_bf16_yardstick": dict(world=4, cp=2, ep=2, M=1, kind="g1b", rung="G1b", ac=True, attn="sdpa"),
    # G1 (--device cuda only; the host-side cases above never see them)
    "g1a_dp2_cp2_ep2": dict(world=4, cp=2, ep=2, M=1, rung="G1a", profile="g1", check_out=True, ac=True),
    "g1a_cp4_ep4": dict(world=4, cp=4, ep=4, M=2, rung="G1a", profile="g1", check_out=True, ac=True),
    "g1_mut_divide_dp_cp": dict(
        world=4,
        cp=2,
        ep=2,
        M=1,
        mutant="divide_dp_cp",
        rung="G1-mut",
        profile="g1",
        ac=True,
        kill=("assertion", ""),
    ),
    "g1b_bf16_flash": dict(world=4, cp=2, ep=2, M=1, kind="g1b", rung="G1b", profile="g1", ac=True),
    # G2b: the Turbo usp path with keys of another length than the queries. Host rehearsal on a stand-in Primus-Turbo, and the GPU gradient check
    "g2blike_standin": dict(world=4, cp=2, ep=2, M=1, kind="g2b", rung="G2b-cpu", ac=True, standin=True),
    "g2blike_mut_standin": dict(
        world=4,
        cp=2,
        ep=2,
        M=1,
        kind="g2b",
        rung="G2b-mut",
        ac=True,
        standin=True,
        mutant="usp_out_x2",
        kill=("assertion", "g2b band"),
    ),
    "g2b_grad": dict(world=4, cp=2, ep=2, M=1, kind="g2b", rung="G2b", profile="g1", ac=True),
    "g2b_mut_usp_out_x2": dict(
        world=4,
        cp=2,
        ep=2,
        M=1,
        kind="g2b",
        rung="G2b-mut",
        profile="g1",
        ac=True,
        mutant="usp_out_x2",
        kill=("assertion", "g2b band"),
    ),
}
# a case that dies of an exception (not of a failed comparison) is reported as such
_ASSERTIONS = (AssertionError,)


def case_world(case):
    return CASES[case]["world"]


# ------------------------------------------------------------------------------------------------ fixtures


def _batch(index):
    g = torch.Generator().manual_seed(1000 + index)
    return {
        "latents": torch.randn(BATCH, TOKENS, IN_CH, generator=g),
        "conditioning": {
            "encoder_hidden_states": torch.randn(
                BATCH, TEXT, ARCH.get("joint_attention_dim", 3584), generator=g
            ),
            "img_shapes": [GRID] * BATCH,
        },
    }


def _index(step, j, d, M, dp):
    return (step * M + j) * dp + d


def _name(n):
    return n.replace("_checkpoint_wrapped_module.", "")


def _full(t):
    return (t.full_tensor() if hasattr(t, "full_tensor") else t).detach().clone()


def _load_options(ep, cp, ac=False, distributed=True):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    parallel = {"sharding": "zero3"}
    if ac:
        parallel["activation_checkpointing"] = True
    options.load(
        {
            "primus_diffusion_parallel": parallel,
            "primus_diffusion_attention": {"backend": ATTN},
            "primus_diffusion_moe": {
                "router": "token_choice",
                "router_dtype": "float32",
                "top_k": TOPK,
                "shared_expert": True,
                "expert_backend": EXPERT_BACKEND,
                "aux_loss_coeff": AUX,
                "bias_update_factor": BIAS,
            },
        }
    )
    if (
        distributed
    ):  # the perf policy as the trainer resolves it (pins sync-free / compile / fold off for token choice)
        facts = policy.Facts(fsdp=True, cp=cp, ep=ep, has_wrap_units=True, moe_router=True, token_choice=True)
        res = policy.resolve(facts, {})
        policy.apply(res)


def _module():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    return PrimusNucleusMoEImageTransformer.load(
        {"arch": dict(ARCH), "seed": 0}
    )  # the same weights on every rank


def _mesh(world, cp, ep):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, cp=cp, ep=ep), DEVICE)


def _engine(pm, ep, cp, ac=False):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    # the unsharded reference runs on every rank of the world: a one-rank layout without a device mesh (the engine wants a layout on
    # several ranks, and no hook wraps it)
    set_parallel_mesh(ParallelMesh(ParallelDims(), None) if pm is None else pm)
    _load_options(ep, cp, ac, distributed=pm is not None)
    eng = DiffusersEngine(
        _module(), EngineConfig(lr=LR, max_grad_norm=1e6, device=DEVICE, autocast_dtype=AUTOCAST)
    )
    eng.initialize()
    _gloo_sum(eng, pm)
    _check_built(eng, pm, ep, cp, ac)
    return eng


def _check_built(eng, pm, ep, cp, ac):
    """The run is what it claims: CP enabled at the degree, the experts expert-parallel DTensors, activation checkpointing on."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers.attention.cp import active_cp_degree
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    if pm is None:
        return
    assert active_cp_degree(eng._base_model()) == cp
    experts = [m for m in eng.module.modules() if isinstance(m, tc.TokenChoiceExperts)]
    assert len(experts) == MOE_LAYERS, (len(experts), MOE_LAYERS)
    assert all(
        m._ep_size == ep for m in experts
    )  # the experts' all-to-all group size (1: replicated, FSDP-sharded)
    assert all(isinstance(m.gate_up_proj, DTensor) for m in experts) or ep == 1
    assert any(isinstance(m, CheckpointWrapper) for m in eng.module.modules()) == bool(ac)


def _gloo_sum(eng, pm):
    """gloo has no PREMUL_SUM, which FSDP2 uses once a divide factor is set (the dense units under CP): force the plain sum, as the expert
    units do themselves (``apply_expert_fsdp``) and the Wan CP gradient worker does for the dense ones."""
    from torch.distributed.fsdp import FSDPModule

    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    if pm is None or pm.dims.cp == 1 or DEVICE != "cpu":  # nccl has PREMUL_SUM
        return
    for m in eng.module.modules():
        if isinstance(m, FSDPModule) and not isinstance(m, tc.TokenChoiceExperts):
            m.set_force_sum_reduction_for_comms(True)


def _t(eng, which="timestep"):
    return torch.tensor([0.3, 0.7][:BATCH]).to(DEVICE)


def _predict(eng):
    b = _batch(0)
    cond = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in b["conditioning"].items()}
    with torch.no_grad(), eng._autocast():  # the engine's own compute dtype: the bf16 runs must not call flash in fp32
        out = eng.module.predict(b["latents"].to(DEVICE), _t(eng), cond).detach().clone()
    if AUTOCAST is not None:
        assert (
            out.dtype == AUTOCAST
        ), out.dtype  # (the final projection runs in the autocast dtype: fp32 means no autocast)
    return out


def _run(eng, pm, M, dp_ranks, dp, steps=1, cb_group=None):
    """The loop's protocol on ``eng``: for each data-parallel rank in ``dp_ranks`` (one: this rank's; all of them: the single-process
    reference), ``M`` micro-batches per step, the aux-loss scale and the gate-bias update through the real ``TokenChoiceCallback``.
    Returns the step-0 gradients (full tensors), the loss of each step, the reduced loads of the last step and the gate biases.
    """
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = FlowMatchingObjective()
    gens = {d: torch.Generator().manual_seed(SEED + SEED_BUMP + d) for d in dp_ranks}
    cb = tc.TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, sync_free=False, grad_accum=M * len(dp_ranks))
    cb.on_train_begin(trainer)
    rec = dict(losses=[], grads=None, loads=None, bias=None, cb=cb)
    scale = 1.0 / (M * len(dp_ranks))
    for step in range(steps):
        eng.optimizer_zero_grad()
        cb.on_step_begin(trainer, step)
        total = 0.0
        for d in dp_ranks:
            for j in range(M):
                ctx = (
                    eng.no_sync()
                    if (len(dp_ranks) == 1 and j < M - 1 and pm is not None)
                    else contextlib.nullcontext()
                )
                with ctx:
                    out = eng.forward_backward_batch(
                        _batch(_index(step, j, d, M, dp)), objective_loss(obj, gens[d]), loss_scale=scale
                    )
                total += float(out["loss"]) * scale
        if step == 0:
            rec["grads"] = {
                _name(n): _full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None
            }
            rec["no_grad"] = sorted(_name(n) for n, p in eng.module.named_parameters() if p.grad is None)
        if cb_group == "mutant_hook":
            pass
        eng.optimizer_step()
        cb.on_optimizer_step(trainer, step)
        rec["losses"].append(total)
    rec.pop("cb")  # it holds the trainer, which holds the engine: the caller frees the engine
    rec["loads"] = None if cb.last_loads is None else cb.last_loads.clone()
    rec["bias"] = {
        _name(n): b.detach().clone() for n, b in eng.module.named_buffers() if "e_score_correction_bias" in n
    }
    return rec


def _reference(M, dp, steps=1):
    eng = _engine(None, 1, 1)
    out = _predict(eng)
    rec = _run(eng, None, M, list(range(dp)), dp, steps)
    rec["out"] = out
    del eng
    _free()
    return rec


def _free():
    import gc

    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ mutants


def _apply_mutant(name, pm, cp):
    """Patches installed before the engine is built (a), at the callback (b), at the plan (c, c2). Returns a function the run calls
    after the callback is started (it needs the gates)."""
    from torch.distributed.fsdp import FSDPModule

    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    if name == "divide_dp_cp":
        orig = FSDPModule.set_gradient_divide_factor

        def divide(self, factor):
            return orig(self, float(factor) * cp)  # dp x cp instead of dp

        FSDPModule.set_gradient_divide_factor = divide
        return lambda: setattr(FSDPModule, "set_gradient_divide_factor", orig)
    if name == "gate_no_cp_reduce":
        orig = tc.reduce_step_stats
        tc.reduce_step_stats = lambda gates, group: orig(
            gates, pm.dp_group
        )  # the counts are not summed over the context group
        return lambda: setattr(tc, "reduce_step_stats", orig)
    if name == "text_block0_only":
        from diffusers.models._modeling_parallel import ContextParallelInput

        orig_plan = M.cp_plan

        def plan(self):
            p = dict(orig_plan(self))
            p.pop("transformer_blocks.*")
            p["transformer_blocks.0"] = dict(
                p["transformer_blocks.0"],
                encoder_hidden_states=ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
            )
            return p

        M.cp_plan = plan
        return lambda: setattr(M, "cp_plan", orig_plan)
    if name in ("no_pos_split", "rope_rank0"):
        orig_plan = M.cp_plan

        def plan(self):
            p = dict(orig_plan(self))
            p.pop("pos_embed")  # RoPE is not split: every rank holds the full table
            return p

        M.cp_plan = plan
        undo = [lambda: setattr(M, "cp_plan", orig_plan)]
        if name == "rope_rank0":
            from diffusers.models.transformers import transformer_nucleusmoe_image as T

            orig_forward = T.NucleusMoEEmbedRope.forward

            def forward(self, *a, **k):
                img, txt = orig_forward(self, *a, **k)
                return (
                    img[: img.shape[0] // cp],
                    txt[: txt.shape[0] // cp],
                )  # every rank takes the first shard

            T.NucleusMoEEmbedRope.forward = forward
            undo.append(lambda: setattr(T.NucleusMoEEmbedRope, "forward", orig_forward))
        return lambda: [u() for u in undo]
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------ comparisons


def _frob(a, b):
    return float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30))


def _flipped(rec, ref):
    """The number of token-choice routing decisions that differ: half the L1 distance of the integer load counts."""
    return int((rec["loads"].double() - ref["loads"].double()).abs().sum().item() // 2)


def _check_loads(rec, ref, measured):
    assert rec["loads"] is not None and ref["loads"] is not None
    measured["loads_equal"] = bool(torch.equal(rec["loads"], ref["loads"]))
    if not measured["loads_equal"]:
        measured["flipped_tokens"] = _flipped(rec, ref)
        raise LoadsMismatch(f"loads differ, {measured['flipped_tokens']} routing decisions flipped")
    assert float(ref["loads"].sum()) > 0


def _check_bias(rec, ref, measured):
    assert set(rec["bias"]) == set(ref["bias"])
    berr = max(float((rec["bias"][n] - ref["bias"][n]).abs().max()) for n in ref["bias"])
    measured["bias_abs_max"] = berr
    assert berr <= 1e-6, berr
    assert float(max(b.abs().max() for b in ref["bias"].values())) > 0  # the bias really moved


def _compare(rec, ref, spec, measured):
    loads = spec.get("rung") in ("R3", "R3-mut", "G1a", "G1-mut", "G2b-cpu")
    first = loads and spec["rung"].startswith(
        "G1"
    )  # on a GPU a flipped top-k near-tie moves the gradients by more than their band
    if first:  # so it is told apart (and rerun once) before them; on the host the gradients are checked first
        _check_loads(rec, ref, measured)
    assert set(rec["grads"]) == set(ref["grads"]), set(rec["grads"]) ^ set(ref["grads"])
    assert rec["no_grad"] == ref["no_grad"], (rec["no_grad"], ref["no_grad"])
    worst, bad = 0.0, []
    for n, g in rec["grads"].items():
        assert torch.isfinite(g).all(), ("non-finite gradient", n)
        e = _frob(g, ref["grads"][n])
        worst = max(worst, e)
        if e > 1e-4:
            bad.append((n, e))
    measured["grad_rel_max"] = worst
    nonzero = sum(1 for g in rec["grads"].values() if float(g.abs().max()) > 0)
    measured["grads_nonzero_frac"] = nonzero / len(rec["grads"])
    measured["n_grads"] = len(rec["grads"])
    assert not bad, bad
    assert nonzero >= 0.5 * len(rec["grads"]), (nonzero, len(rec["grads"]))
    loss_err = abs(rec["losses"][0] - ref["losses"][0]) / abs(ref["losses"][0])
    measured["loss_rel"] = loss_err
    assert loss_err <= 1e-6, (rec["losses"], ref["losses"])
    if loads:
        if not first:
            _check_loads(rec, ref, measured)
        _check_bias(rec, ref, measured)


def _compare_bf16(rec, ref, ref1, measured):
    """G1b: e_cp = rel(CP bf16 grad, fp32 reference grad), e_1 = rel(1-GPU bf16 grad, fp32 reference grad), per parameter. Pass: max e_cp <= 2 max e_1,
    median(e_cp / e_1) <= 1.5, every value finite."""
    names = sorted(ref["grads"])
    assert set(rec["grads"]) == set(ref["grads"]) == set(ref1["grads"])
    e_cp = {n: _frob(rec["grads"][n], ref["grads"][n]) for n in names}
    e_1 = {n: _frob(ref1["grads"][n], ref["grads"][n]) for n in names}
    ratios = sorted(e_cp[n] / max(e_1[n], 1e-30) for n in names)
    measured.update(
        e_cp_max=max(e_cp.values()),
        e_1_max=max(e_1.values()),
        ratio_median=ratios[len(ratios) // 2],
        n_grads=len(names),
    )
    assert all(torch.isfinite(g).all() for g in rec["grads"].values()), "non-finite CP gradient"
    assert all(v == v and v != float("inf") for v in list(e_cp.values()) + list(e_1.values()))
    assert measured["e_cp_max"] <= 2 * measured["e_1_max"], (measured["e_cp_max"], measured["e_1_max"])
    assert measured["ratio_median"] <= 1.5, measured["ratio_median"]


# ------------------------------------------------------------------------------------------------ cases


def _case(rank, world, result_dir, spec, case):
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    kind = spec.get("kind", "equiv")
    cp, ep, M = spec["cp"], spec["ep"], spec["M"]
    measured = {"case": case, "rung": spec["rung"], "world": world}
    pm = _mesh(world, cp, ep)
    dp = pm.dp_size
    if kind == "carry":
        _carry(rank, pm, measured, cp)
    elif kind == "ac":
        _ac(rank, pm, spec, measured)
    elif kind == "g1b":
        _g1b(rank, pm, spec, measured)
    elif kind == "g2b":
        _g2b(rank, pm, spec, measured)
    else:
        ref = _reference(M, dp)
        mutant = spec.get("mutant")
        undo = _apply_mutant(mutant, pm, cp) if mutant else None
        try:
            set_parallel_mesh(pm)
            eng = _engine(pm, ep, cp, spec.get("ac", False))
            measured["expert_backend"] = EXPERT_BACKEND
            out = _predict(eng)
            if spec["rung"] == "R2" or spec.get("check_out"):
                rel = float((out - ref["out"]).abs().max() / ref["out"].abs().max())
                measured["out_rel"] = rel
                assert rel <= 1e-5, rel
            rec = _run(eng, pm, M, [pm.dp_rank], dp)
            if mutant == "no_pos_split":
                pass
            _compare(rec, ref, spec, measured)
            ranks = [None] * world
            dist.all_gather_object(
                ranks, (rec["losses"], rec["loads"].tolist() if rec["loads"] is not None else None)
            )
            assert all(r == ranks[0] for r in ranks)  # the same loss and the same reduced loads on every rank
            del eng
        finally:
            if undo:
                undo()
    if rank == 0:
        with open(os.path.join(result_dir, f"measured_{case}.json"), "w") as f:
            json.dump(measured, f)


def _g1b(rank, pm, spec, measured):
    """G1b: bf16 compute (fp32 parameters under autocast) with ``attention.backend: flash``, CP against the fp32 one-GPU reference, with the
    one-GPU bf16 flash error as the yardstick."""
    global ATTN, AUTOCAST
    cp, ep, M = spec["cp"], spec["ep"], spec["M"]
    dp = pm.dp_size
    ref = _reference(M, dp)  # fp32, sdpa
    ATTN, AUTOCAST = spec.get("attn", "flash"), torch.bfloat16  # (the host variant has no flash kernel: sdpa)
    try:
        ref1 = _reference(M, dp)  # one GPU, bf16, flash
        eng = _engine(pm, ep, cp, spec.get("ac", False))
        rec = _run(eng, pm, M, [pm.dp_rank], dp)
        del eng
    finally:
        ATTN, AUTOCAST = "sdpa", None
    _compare_bf16(rec, ref, ref1, measured)


def _install_standin_turbo():
    """Host rehearsal of the Turbo usp path: fake ``primus_turbo`` modules in ``sys.modules`` whose usp kernel is the Ulysses contract in
    plain torch (the keys and values of every rank, gathered in rank order, against this rank's queries; the gradient of the gather is
    the sum over ranks), a usp helper with the separate key length the capability check looks for, and fp32 and CPU tensors accepted by the
    override (the real kernels take bf16 / fp16 on a device). Returns the undo function."""
    import functools
    import types

    import torch.nn.functional as F

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    class GatherRankOrdered(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, group):
            ctx.group = group
            parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
            dist.all_gather(parts, x.contiguous(), group=group)
            return torch.cat(parts, dim=1)

        @staticmethod
        def backward(ctx, grad):
            grad = grad.contiguous()
            dist.all_reduce(grad, group=ctx.group)  # every rank's queries touched every rank's keys
            return (
                grad.chunk(dist.get_world_size(ctx.group), dim=1)[dist.get_rank(ctx.group)].contiguous(),
                None,
            )

    def sdpa(q, k, v, softmax_scale):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale
        ).transpose(1, 2)

    def flash_attn_func(q, k, v, softmax_scale=None, causal=False, deterministic=False, **kwargs):
        return sdpa(q, k, v, softmax_scale)

    def flash_attn_usp_func(
        q,
        k,
        v,
        softmax_scale=None,
        causal=False,
        deterministic=False,
        ulysses_group=None,
        ring_group=None,
        **kwargs,
    ):
        assert (
            dist.get_world_size(ring_group) == 1
        ), "the stand-in takes a ring group of size 1 (as the real kernel does for q != kv)"
        return sdpa(
            q,
            GatherRankOrdered.apply(k, ulysses_group),
            GatherRankOrdered.apply(v, ulysses_group),
            softmax_scale,
        )

    class Helper:
        def __init__(self, b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv=None):
            pass

    @functools.lru_cache
    def get_attention_cp_a2a_helper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv=None):
        return Helper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv)

    names = (
        "primus_turbo",
        "primus_turbo.pytorch",
        "primus_turbo.pytorch.ops",
        "primus_turbo.pytorch.ops.attention",
        "primus_turbo.pytorch.ops.attention.usp",
        "primus_turbo.pytorch.ops.attention.usp.attention_a2a_helper",
    )
    saved = {n: sys.modules.get(n) for n in names}
    mods = {n: types.ModuleType(n) for n in names}
    mods["primus_turbo.pytorch.ops"].flash_attn_func = flash_attn_func
    mods["primus_turbo.pytorch.ops"].flash_attn_usp_func = flash_attn_usp_func
    helper = mods["primus_turbo.pytorch.ops.attention.usp.attention_a2a_helper"]
    helper.AttentionCPA2AHelper, helper.get_attention_cp_a2a_helper = Helper, get_attention_cp_a2a_helper
    for child, parent in zip(names[1:], names[:-1]):
        setattr(mods[parent], child.rsplit(".", 1)[1], mods[child])
    sys.modules.update(mods)
    orig_dtypes, orig_on_gpu = db._supported_dtypes, db._on_gpu
    db._supported_dtypes = lambda fp8: (torch.float32, torch.bfloat16, torch.float16)
    db._on_gpu = lambda t: True  # the CPU workers stand in for device tensors

    def undo():
        db._supported_dtypes, db._on_gpu = orig_dtypes, orig_on_gpu
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m

    return undo


def _apply_g2b_mutant(name):
    """The mutants of the G2b comparison: the Turbo usp output doubled. Patches the op the override imports at every call."""
    import primus_turbo.pytorch.ops as ops

    assert name == "usp_out_x2", name
    orig = ops.flash_attn_usp_func
    ops.flash_attn_usp_func = lambda *a, **k: 2 * orig(*a, **k)
    return lambda: setattr(ops, "flash_attn_usp_func", orig)


def _g2b_run(pm, spec, path):
    """One run of the G2b comparison: the engine built and one step run with the override installed for ``path`` (``turbo``: the real capability
    check, which must read yes; ``fallback``: the check forced to no, so that keys of another length take the torch SDPA fallback), with the
    attention call counter on.
    Returns the step record and the counts."""
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    cp, ep, M = spec["cp"], spec["ep"], spec["M"]
    real_probe = db.usp_accepts_kv_length
    if path == "fallback":
        db.usp_accepts_kv_length = lambda: False
    elif real_probe() is not True:
        raise AssertionError(
            "g2b capability: the installed Primus-Turbo does not take a separate key length (the overlay is missing?)"
        )
    db.reset_call_counts()
    db.set_call_counting(True)
    try:
        eng = _engine(pm, ep, cp, spec.get("ac", False))
        rec = _run(eng, pm, M, [pm.dp_rank], pm.dp_size)
        counts = db.call_counts()
    finally:
        db.set_call_counting(False)
        db.usp_accepts_kv_length = real_probe
    del eng
    _free()
    return rec, counts


def _check_g2b_counts(paths, spec, measured):
    """Per rank and step: with full activation checkpointing every block's attention runs twice forward (the recompute) and once backward."""
    layers, M = ARCH["num_layers"], spec["M"]
    want = {
        "turbo": {"usp_fwd": 2 * layers * M, "usp_bwd": layers * M, "fallback": 0},
        "fallback": {"usp_fwd": 0, "usp_bwd": 0, "fallback": 2 * layers * M},
    }
    measured["counts"] = {path: counts for path, (_, counts) in paths.items()}
    measured["counts_expected"] = {path: want[path] for path in paths}
    everyone = [None] * dist.get_world_size()
    dist.all_gather_object(everyone, measured["counts"])
    assert all(c == everyone[0] for c in everyone), (
        "g2b served path: the counts differ between ranks",
        everyone,
    )
    for path, (_, counts) in paths.items():
        assert counts == want[path], ("g2b served path", path, counts, want[path])


def _compare_g2b_bf16(paths, ref, ref1, measured):
    """G2b gradient check, GPU. Per parameter e_path = rel(path grad, fp32 reference grad), e_1 = rel(one-GPU bf16 flash grad, fp32 reference grad).
    Pass: for each path, max e_path <= 2 max e_1 and median(e_path / e_1) <= 1.5 (the G1b bands) and every value finite; and the Turbo path
    against the fallback path, d = rel(turbo grad, fallback grad): max d <= 3 max e_1 and median(d / e_1) <= 2 (two independent bf16 errors of
    size e_1 differ by about 1.4 e_1 at the median)."""
    names = sorted(ref["grads"])
    e_1 = {n: _frob(ref1["grads"][n], ref["grads"][n]) for n in names}
    measured.update(e_1_max=max(e_1.values()), n_grads=len(names))
    finite = lambda vals: all(v == v and v != float("inf") for v in vals)  # noqa: E731
    for path, (rec, _) in paths.items():
        assert set(rec["grads"]) == set(ref["grads"]), (path, set(rec["grads"]) ^ set(ref["grads"]))
        assert all(
            torch.isfinite(g).all() for g in rec["grads"].values()
        ), f"g2b band: non-finite {path} gradient"
        e = {n: _frob(rec["grads"][n], ref["grads"][n]) for n in names}
        ratios = sorted(e[n] / max(e_1[n], 1e-30) for n in names)
        measured[f"e_{path}_max"], measured[f"ratio_median_{path}"] = (
            max(e.values()),
            ratios[len(ratios) // 2],
        )
        measured[f"loss_{path}"] = rec["losses"][0]
        assert finite(list(e.values())) and finite(list(e_1.values())), f"g2b band: non-finite error ({path})"
        assert measured[f"e_{path}_max"] <= 2 * measured["e_1_max"], (
            f"g2b band: max e_{path} vs 2 max e_1",
            measured[f"e_{path}_max"],
            measured["e_1_max"],
        )
        assert measured[f"ratio_median_{path}"] <= 1.5, (
            "g2b band: median e / e_1",
            path,
            measured[f"ratio_median_{path}"],
        )
    if "fallback" in paths:
        t, f = paths["turbo"][0], paths["fallback"][0]
        d = {n: _frob(t["grads"][n], f["grads"][n]) for n in names}
        dr = sorted(d[n] / max(e_1[n], 1e-30) for n in names)
        measured.update(
            tf_max=max(d.values()),
            tf_ratio_median=dr[len(dr) // 2],
            flipped_tokens_turbo_vs_fallback=(
                None if t["loads"] is None or f["loads"] is None else _flipped(t, f)
            ),
        )
        assert finite(list(d.values())), "g2b band: non-finite turbo-vs-fallback error"
        assert measured["tf_max"] <= 3 * measured["e_1_max"], (
            "g2b band: max turbo-vs-fallback",
            measured["tf_max"],
            measured["e_1_max"],
        )
        assert measured["tf_ratio_median"] <= 2.0, (
            "g2b band: median turbo-vs-fallback / e_1",
            measured["tf_ratio_median"],
        )


def _g2b(rank, pm, spec, measured):
    """G2b: the Turbo usp path against the fallback path and the fp32 one-rank reference (see the module docstring)."""
    global ATTN, AUTOCAST
    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    standin, mutant = spec.get("standin", False), spec.get("mutant")
    M, dp = spec["M"], pm.dp_size
    ref = _reference(M, dp)  # fp32, sdpa, one rank
    undo = []
    paths = {}
    try:
        if standin:
            undo.append(_install_standin_turbo())
        if mutant:
            undo.append(_apply_g2b_mutant(mutant))
        ATTN, AUTOCAST = "flash", (None if standin else torch.bfloat16)
        # one GPU, bf16, the plain Turbo flash kernel: the yardstick (the stand-in compares in fp32 and needs none)
        ref1 = None if standin else _reference(M, dp)
        # the mutant patches the usp op only, so the fallback path is untouched by it
        for path in ("turbo",) if standin else ("turbo", "fallback"):
            paths[path] = _g2b_run(pm, spec, path)
    finally:
        ATTN, AUTOCAST = "sdpa", None
        db.uninstall_turbo_attention()
        for u in reversed(undo):
            u()
    _check_g2b_counts(paths, spec, measured)
    try:
        if standin:
            _compare(paths["turbo"][0], ref, spec, measured)  # fp32: the G1a bands
        else:
            _compare_g2b_bf16(paths, ref, ref1, measured)
    except LoadsMismatch:
        raise
    except AssertionError as exc:
        if "g2b band" in str(exc):
            raise
        # every failure of the comparison is told by the band it broke
        raise AssertionError(f"g2b band: {exc}") from exc


def _carry(rank, pm, measured, cp):
    """R4: the carry as the stage glue sees it, and as a block computes on it. A torch pre-hook on a block runs before diffusers' split
    hook (that hook wraps ``forward``), so it sees the stage-boundary carry: ``nucleus_cp_carry_meta`` (image ``S/cp``, text full ``T``, ``temb``
    unsplit). Inside the block the text is ``T/cp``: the hidden state at ``pre_attn_norm``, the text at ``encoder_proj``, ``temb`` at
    ``img_mod``. Blocks 1..L-1 only: block 0's inputs are the same, but the first stage builds its carry from the prologue.
    """
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        nucleus_cp_carry_meta,
    )

    eng = _engine(pm, 1, cp)
    base = eng._base_model()
    blocks = list(base.transformer_blocks)
    ks = sorted({1, len(blocks) // 2, len(blocks) - 1})
    boundary, inside = {}, {}

    def grab(store, k, slot):
        def hook(mod, args, kwargs=None):
            t = (args[0] if args else None) if slot != "block" else None
            if slot == "block":
                kwargs = kwargs or {}
                store.setdefault(k, {})["hidden"] = tuple(kwargs["hidden_states"].shape)
                store[k]["text"] = tuple(kwargs["encoder_hidden_states"].shape)
                store[k]["temb"] = tuple(kwargs["temb"].shape)
            elif t is not None and slot not in store.setdefault(k, {}):
                store[k][slot] = tuple(t.shape)

        return hook

    handles = []
    for k in ks:
        b = blocks[k]
        handles.append(b.register_forward_pre_hook(grab(boundary, k, "block"), with_kwargs=True))
        handles.append(b.pre_attn_norm.register_forward_pre_hook(grab(inside, k, "hidden"), with_kwargs=True))
        handles.append(b.encoder_proj.register_forward_pre_hook(grab(inside, k, "text"), with_kwargs=True))
        handles.append(b.img_mod.register_forward_pre_hook(grab(inside, k, "temb"), with_kwargs=True))

    batch = _batch(0)
    cond = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch["conditioning"].items()}
    with torch.no_grad():
        eng.module.predict(batch["latents"].to(DEVICE), _t(eng), cond)
    for h in handles:
        h.remove()
    want = nucleus_cp_carry_meta(base, batch["conditioning"]["img_shapes"], TEXT, cp, torch.float32)
    want_shapes = tuple(shape for shape, _ in want)
    in_block = (want_shapes[0], (BATCH, TEXT // cp, want_shapes[1][2]), want_shapes[2])
    assert want_shapes[1][1] == TEXT  # the boundary carries the full text
    for k in ks:
        got = (boundary[k]["hidden"], boundary[k]["text"], boundary[k]["temb"])
        assert got == want_shapes, ("boundary", k, got, want_shapes)
        got = (inside[k]["hidden"], inside[k]["text"], inside[k]["temb"])
        assert got == in_block, ("in block", k, got, in_block)
    measured["blocks_checked"] = ks
    measured["carry"] = [list(sh) for sh in want_shapes]
    measured["in_block"] = [list(sh) for sh in in_block]


def _ac(rank, pm, spec, measured):
    """R5: the same step with activation checkpointing off and on."""

    cp, ep, M = spec["cp"], spec["ep"], spec["M"]
    recs = []
    for ac in (False, True):
        eng = _engine(pm, ep, cp, ac=ac)
        recs.append(_run(eng, pm, M, [pm.dp_rank], pm.dp_size))
        del eng
    off, on = recs
    assert set(off["grads"]) == set(on["grads"])
    worst, bitwise = 0.0, True
    for n, g in off["grads"].items():
        bitwise &= bool(torch.equal(g, on["grads"][n]))
        worst = max(worst, _frob(on["grads"][n], g))
    measured["grads_bitwise_equal"] = bitwise
    measured["grad_rel_max"] = worst
    assert bitwise or worst <= 1e-6, worst
    assert torch.equal(off["loads"], on["loads"])


def run(rank, world, init_file, case, result_dir, device="cpu", seed_bump=0):
    global DEVICE, SEED_BUMP
    DEVICE, SEED_BUMP = device, seed_bump
    spec = CASES[case]
    set_profile(spec.get("profile", "cpu"))
    if device == "cuda":
        # one device per rank; fp32 without TF32, so a GPU run is held to the same tolerances as the gloo run
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.set_num_threads(8)
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world,
            device_id=torch.device("cuda", rank),
            init_method=f"file://{init_file}",
        )
    else:
        torch.set_num_threads(1)
        torch.accelerator.device_count = (
            lambda: 1
        )  # CPU: diffusers' enable_parallelism picks a device index with it
        dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components, models
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        models.load_all()
        components.load_all()
        try:
            if spec.get("mutant"):
                want_kind, want_text = spec["kill"]
                try:
                    _case(rank, world, result_dir, spec, case)
                except BaseException as exc:  # noqa: BLE001 - the mutant's verdict is whatever killed it
                    kind = "assertion" if isinstance(exc, _ASSERTIONS) else "exception"
                    text = f"{kind}: {type(exc).__name__}: {str(exc)[:300]}"
                    # killed only by the expected failure: a mutant broken by a typo must not pass
                    ok = kind == want_kind and want_text in str(exc)
                    with open(
                        os.path.join(result_dir, f"{'killed' if ok else 'wrongkill'}_{rank}"), "w"
                    ) as f:
                        f.write(text)
                else:
                    open(os.path.join(result_dir, f"survived_{rank}"), "w").close()
            else:
                _case(rank, world, result_dir, spec, case)
        except BaseException as exc:
            import traceback

            if isinstance(exc, LoadsMismatch):
                open(os.path.join(result_dir, f"loads_mismatch_{rank}"), "w").write(str(exc))
            print(
                f"[nucleus_cp] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        if device == "cuda" or not spec.get("mutant"):
            dist.barrier()
    finally:
        if not spec.get("mutant"):
            dist.destroy_process_group()


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, root=None, timeout_s=600, device="cpu", seed_bump=0):
    import torch.multiprocessing as mp

    world = CASES[case]["world"]
    own = root is None
    root = tempfile.mkdtemp() if own else root
    ctx = mp.spawn(
        run, args=(world, _rendezvous_file(), case, root, device, seed_bump), nprocs=world, join=False
    )
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"nucleus cp case {case!r} did not finish in {timeout_s} s")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    return root


GPU_CASES = [c for c in CASES if CASES[c].get("profile") == "g1" and CASES[c].get("kind") != "g2b"]  #: G1
G2B_GPU_CASES = [
    c for c in CASES if CASES[c].get("profile") == "g1" and CASES[c].get("kind") == "g2b"
]  #: G2b
_ON_GPU = GPU_CASES + G2B_GPU_CASES
EXIT_LOADS_MISMATCH = 3  #: only the token-choice loads differ: rerun once with ``--seed-bump 1``


def main(argv=None):
    """``python -m tests.unit_tests.backends.diffusion.diffusers.distributed.nucleus_cp_worker [--device cpu|cuda] [--cases ...]``. Default: every
    host case on gloo. ``--device cuda --cases gpu``: the G1 cases on nccl / RCCL (4 GPUs, fp32 without TF32; a case that needs more GPUs than
    visible is SKIPped). ``--seed-bump N`` adds N to the data seed (the one rerun after a loads mismatch). The device is a worker argument, not
    an environment switch. Exit 0 when every case passed, 3 when the only failure is a loads mismatch, 1 otherwise.
    """
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="case names, or 'gpu' (the G1 cases), or 'g2b' (the G2b GPU cases)",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed-bump", type=int, default=0)
    p.add_argument(
        "--timeout-s", type=int, default=None, help="per case (default 600 s on cpu, 3600 s on cuda)"
    )
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if args.timeout_s is None:
        args.timeout_s = 3600 if args.device == "cuda" else 600
    cases = args.cases
    if cases == ["g2b"]:
        cases = G2B_GPU_CASES
    elif cases is None or cases == ["gpu"]:
        cases = GPU_CASES if args.device == "cuda" else [c for c in CASES if c not in _ON_GPU]
    failed, mismatch = [], []
    for case in cases:
        world = CASES[case]["world"]
        if args.device == "cuda" and torch.cuda.device_count() < world:
            print(f"SKIP {case}: needs {world} GPUs, {torch.cuda.device_count()} visible", flush=True)
            continue
        if args.device == "cpu" and case in _ON_GPU:
            print(f"SKIP {case}: a GPU case (--device cuda)", flush=True)
            continue
        t0 = time.monotonic()
        root = tempfile.mkdtemp() if args.out is None else os.path.join(args.out, case)
        os.makedirs(root, exist_ok=True)
        try:
            spawn_case(case, root, args.timeout_s, args.device, args.seed_bump)
            ok = True
        except BaseException as exc:  # noqa: BLE001
            ok = False
            print(f"FAIL {case}: {exc!r}", flush=True)
        if CASES[case].get("mutant"):
            files = os.listdir(root)
            killed = {f: open(os.path.join(root, f)).read() for f in files if f.startswith("killed_")}
            survived = [f for f in files if f.startswith(("survived_", "wrongkill_"))]
            world = CASES[case]["world"]
            verdict = "KILLED" if len(killed) == world and not survived else "SURVIVED"
            print(f"{verdict} {case} ({time.monotonic() - t0:.1f}s) {killed} {survived}", flush=True)
            ok = verdict == "KILLED"
        else:
            m = {}
            f = os.path.join(root, f"measured_{case}.json")
            if os.path.exists(f):
                m = json.load(open(f))
            if not ok and any(x.startswith("loads_mismatch_") for x in os.listdir(root)):
                mismatch.append(case)
            print(
                f"{'PASS' if ok else 'FAIL'} {case} ({time.monotonic() - t0:.1f}s) {json.dumps(m)}",
                flush=True,
            )
        if not ok:
            failed.append(case)
    print(
        f"NUCLEUS_CP_RESULT device={args.device} seed_bump={args.seed_bump} failed={failed} loads_mismatch={mismatch}",
        flush=True,
    )
    if failed and failed == mismatch:
        return EXIT_LOADS_MISMATCH
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
