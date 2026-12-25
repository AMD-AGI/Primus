###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_pp_cp_cpu.py`` (gloo / CPU / fp32): pipeline parallelism x Ulysses context parallelism of the real tiny Nucleus-Image
MoE (``nucleus_cp_worker.ARCH``: 4 blocks, block 0 dense, token-choice top-2 + shared expert with the aux loss and the gate bias, a video
latent of 72 image tokens, 6 text tokens, 2 heads, 2 samples per micro-batch).

Reference: ``ref_cp2_ep*`` is the plain ``DiffusersEngine`` under CP2 on 2 ranks (``nucleus_cp_worker``'s engine and step loop: the real
build hooks, the real ``TokenChoiceCallback``), one step of ``M`` micro-batches. It writes what it measured to ``<root>/<case>.pt``.

Run: ``pp2_cp2_ep*`` is the same model and the same micro-batches through ``PipelineEngine`` on 4 ranks (pp 2 x cp 2: each stage is a
CP2 group, stage 0 holds blocks 0-1 and stage 1 blocks 2-3, so stage 1 has no ``transformer_blocks.0``), with ``TokenChoiceCallback`` driven
by hand in the order the loop fires it. Pass criteria (the build brief's, not loosened):

* every parameter gradient of the stage, gathered to a full tensor, relative to the reference's (Frobenius) <= 1e-6 (the measurement also
  says how many are bitwise equal), the same name sets (the union over the stages), all finite, at least half non-zero;
* the token-choice loads of every gate of the stage bitwise equal to the reference's, the gate bias after the update <= 1e-6, the loss
  relative <= 1e-6, the global gradient norm relative <= 1e-5 of the reference engine's;
* the stage boundary: the receive buffers of stage 1 and what a block of stage 1 is called with are ``nucleus_cp_carry_meta`` (image
  ``S/cp``, the text at its full length, ``temb`` unsplit); stage 0's block 0 is called with the full image tokens;
* the plan resolves on a stage without block 0: its kept blocks (and ``proj_out`` / ``pos_embed`` where the stage has them) carry the CP hooks;
* ``cp_after_trim``: a stage trimmed *before* context parallelism is enabled (``attention.cp.stage_plan``) gives the output of the build
  hooks' order (CP, then the trim), bitwise;
* ``refuse_mask`` / ``refuse_uneven_text``: the refusals ``predict`` makes under CP (a text mask on one rank only, a text length that does
  not divide) reach every rank of the pipeline together as a ``ValueError`` (no rank is left waiting in a p2p), and the engine runs a clean
  step afterwards (the mask case).

``main`` runs the pairs and prints the measured numbers. This file holds no pytest tests."""

import argparse
import json
import math
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    nucleus_cp_worker as ncw,
)

RTOL_GRAD = 1e-6
RTOL_LOSS = 1e-6
RTOL_NORM = 1e-5
BIAS_ABS = 1e-6
CLIP = 1e6  # no clip: the gradients before the update are what is compared
CASES = {
    "ref_cp2_ep1": dict(world=2, cp=2, ep=1, M=2, kind="ref"),
    "ref_cp2_ep2": dict(world=2, cp=2, ep=2, M=2, kind="ref"),
    "pp2_cp2_ep1": dict(world=4, pp=2, cp=2, ep=1, M=2, kind="pp", ref="ref_cp2_ep1"),
    "pp2_cp2_ep2": dict(world=4, pp=2, cp=2, ep=2, M=2, kind="pp", ref="ref_cp2_ep2"),
    # one micro-batch, GPipe (1F1B needs M >= pp): one backward and one gradient reduce on both sides, so the reduction order is
    # equal and the gradients must match bitwise
    "ref_cp2_ep2_m1": dict(world=2, cp=2, ep=2, M=1, kind="ref"),
    "pp2_cp2_ep2_gpipe_m1": dict(
        world=4, pp=2, cp=2, ep=2, M=1, kind="pp", ref="ref_cp2_ep2_m1", schedule="gpipe", bitwise=True
    ),
    "cp_after_trim": dict(world=2, cp=2, ep=1, kind="after_trim"),
    "refuse_mask": dict(world=4, pp=2, cp=2, ep=1, M=2, kind="refuse", what="mask"),
    "refuse_uneven_text": dict(world=4, pp=2, cp=2, ep=1, M=2, kind="refuse", what="uneven"),
    "refuse_crash": dict(world=4, pp=2, cp=2, ep=1, M=2, kind="refuse", what="crash"),
}
PAIRS = [
    ("ref_cp2_ep1", "pp2_cp2_ep1"),
    ("ref_cp2_ep2", "pp2_cp2_ep2"),
    ("ref_cp2_ep2_m1", "pp2_cp2_ep2_gpipe_m1"),
]
ALONE = ["cp_after_trim", "refuse_mask", "refuse_uneven_text", "refuse_crash"]


def case_world(case):
    return CASES[case]["world"]


# ------------------------------------------------------------------------------------------------ fixtures


def _mesh(world, pp, cp, ep):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    return build_mesh(resolve_dims(world, pp=pp, cp=cp, ep=ep), "cpu")


def _load_pp_options(pp, cp, ep, schedule="1f1b"):
    """The options of ``nucleus_cp_worker`` plus the pipeline section, and the perf policy as the trainer resolves it for pp x cp x ep."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_moe": {
                "router": "token_choice",
                "router_dtype": "float32",
                "top_k": ncw.TOPK,
                "shared_expert": True,
                "expert_backend": ncw.EXPERT_BACKEND,
                "aux_loss_coeff": ncw.AUX,
                "bias_update_factor": ncw.BIAS,
            },
            "primus_diffusion_pp": {"schedule": schedule, "stage_metadata": "static"},
        }
    )
    facts = policy.Facts(
        fsdp=True, cp=cp, pp=pp, ep=ep, has_wrap_units=True, moe_router=True, token_choice=True
    )
    policy.apply(policy.resolve(facts, {}))


def _pp_engine(pm, spec):
    """The pipeline engine as the trainer builds it: build hooks (CP, token-choice swap, EP, the trim, FSDP2), then ``initialize``."""
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig

    set_parallel_mesh(pm)
    _load_pp_options(spec["pp"], spec["cp"], spec["ep"], spec.get("schedule", "1f1b"))
    eng = PipelineEngine(
        ncw._module(), EngineConfig(lr=ncw.LR, max_grad_norm=CLIP, device="cpu", optimizer_impl="auto")
    )
    eng.initialize()
    ncw._gloo_sum(eng, pm)
    return eng


def _gate_names(module):
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    return [ncw._name(n) for n, m in module.named_modules() if isinstance(m, tc.TokenChoiceMoE)]


def _hooks(module):
    reg = getattr(module, "_diffusers_hook", None)
    return set() if reg is None else set(reg.hooks)


def _grad_norm(grads):
    return math.sqrt(sum(float((g.double() ** 2).sum()) for g in grads.values()))


# ------------------------------------------------------------------------------------------------ the reference: PP1 x CP2


def _reference_case(rank, spec, case, root, measured):
    """CP2 on 2 ranks through ``DiffusersEngine``: ``nucleus_cp_worker``'s step, saved for the pipeline run."""
    pm = _mesh(spec["world"], 1, spec["cp"], spec["ep"])
    assert pm.dp_size == 1
    eng = ncw._engine(pm, spec["ep"], spec["cp"])
    norms = []
    orig = eng.optimizer_step

    def step():
        gn = orig()
        norms.append(float(gn))
        return gn

    eng.optimizer_step = step
    rec = ncw._run(eng, pm, spec["M"], [pm.dp_rank], pm.dp_size)
    names = _gate_names(eng.module)
    assert len(names) == ncw.MOE_LAYERS and rec["loads"].shape[0] == len(names)
    out = dict(
        grads={n: g.cpu() for n, g in rec["grads"].items()},
        no_grad=rec["no_grad"],
        loss=rec["losses"][0],
        loads={n: rec["loads"][i].cpu() for i, n in enumerate(names)},
        bias={n: b.cpu() for n, b in rec["bias"].items()},
        norm=norms[0],
        norm_from_grads=_grad_norm(rec["grads"]),
    )
    ranks = [None] * spec["world"]
    dist.all_gather_object(
        ranks, (out["loss"], out["norm"], {n: v.tolist() for n, v in out["loads"].items()})
    )
    assert all(r == ranks[0] for r in ranks)  # the same loss, norm and reduced loads on both CP ranks
    assert sum(float(g.abs().max() > 0) for g in out["grads"].values()) >= 0.5 * len(out["grads"])
    measured.update(
        n_grads=len(out["grads"]),
        loss=out["loss"],
        norm=out["norm"],
        norm_from_grads=out["norm_from_grads"],
        loads_total=float(sum(v.sum() for v in out["loads"].values())),
    )
    if rank == 0:
        torch.save(out, os.path.join(root, f"{case}.pt"))
    del eng
    ncw._free()


# ------------------------------------------------------------------------------------------------ the pipeline run


def _watch_blocks(eng):
    """What the stage is called with, and what each kept block is called with. A torch pre-hook runs before diffusers' split hook, which wraps
    ``forward``, so the block hook sees the stage glue's own call: the carry as it crossed the stage boundary. The hook on the stage module sees the
    tensors the pipeline stage hands it, which for a stage after the first are its receive buffers (and, once, the static-metadata dry run's).
    """
    base = eng._base_model()
    seen, calls = {}, []

    def grab(k):
        def hook(mod, args, kwargs):
            if k not in seen:
                seen[k] = tuple(
                    tuple(kwargs[name].shape) for name in ("hidden_states", "encoder_hidden_states", "temb")
                )

        return hook

    def stage_call(mod, args, kwargs):
        calls.append(tuple(tuple(t.shape) for t in args))

    handles = [
        b.register_forward_pre_hook(grab(int(k)), with_kwargs=True)
        for k, b in base.transformer_blocks.items()
    ]
    handles.append(eng.module.register_forward_pre_hook(stage_call, with_kwargs=True))
    return seen, calls, handles


def _run_pp(eng, pm, M):
    """One step of ``M`` micro-batches through the pipeline engine, ``TokenChoiceCallback`` in the loop's order."""
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(ncw.SEED + ncw.SEED_BUMP + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    cb = tc.TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, sync_free=False, grad_accum=M)
    cb.on_train_begin(trainer)
    names = _gate_names(eng.module)
    assert len(cb._gates) == len(names)
    eng.optimizer_zero_grad()
    cb.on_step_begin(trainer, 0)
    total = 0.0
    for j in range(M):
        out = eng.forward_backward_batch(
            ncw._batch(ncw._index(0, j, pm.dp_rank, M, pm.dp_size)),
            objective_loss(obj, gen),
            loss_scale=1.0 / M,
        )
        total += float(out["loss"]) / M
    rec = dict(
        loss=total,
        grads={
            ncw._name(n): ncw._full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None
        },
        no_grad=sorted(ncw._name(n) for n, p in eng.module.named_parameters() if p.grad is None),
    )
    rec["norm"] = float(eng.optimizer_step())
    cb.on_optimizer_step(trainer, 0)
    rec["loads"] = {n: cb.last_loads[i].clone() for i, n in enumerate(names)} if names else {}
    rec["bias"] = {
        ncw._name(n): b.detach().clone()
        for n, b in eng.module.named_buffers()
        if "e_score_correction_bias" in n
    }
    return rec


def _check_stage(eng, pm, spec, measured):
    """The stage is what the layout says: its blocks, the CP degree, the experts, and the CP hooks on what it kept."""
    from primus.backends.diffusion.diffusers.attention.cp import active_cp_degree
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    base = eng._base_model()
    kept = sorted(int(k) for k in base.transformer_blocks)
    k = pm.pp_rank
    assert kept == [2 * k, 2 * k + 1], (k, kept)
    assert ("0" in base.transformer_blocks) == (
        k == 0
    )  # stage 1 has no block 0: the plan key must not be needed there
    assert active_cp_degree(base) == spec["cp"]
    for i, block in base.transformer_blocks.items():
        hooks = {h for h in _hooks(block) if h.startswith("cp_input---")}
        assert hooks, ("no context-parallel input hook on block", i, _hooks(block))
    assert any(
        h.startswith("cp_input---") for h in _hooks(base.pos_embed)
    )  # the rotary table is split on every stage
    last = k == spec["pp"] - 1
    assert hasattr(base, "proj_out") == last
    if last:
        assert "cp_output---proj_out" in _hooks(base.proj_out)  # the gather of the prediction
    experts = [m for m in base.modules() if isinstance(m, tc.TokenChoiceExperts)]
    assert len(experts) == len([i for i in kept if i >= 1]) and all(m._ep_size == spec["ep"] for m in experts)
    measured["kept_blocks"] = kept


def _check_carry(eng, seen, calls, pm, spec, measured):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        nucleus_cp_carry_meta,
    )

    base = eng._base_model()
    cp, k = spec["cp"], pm.pp_rank
    want = nucleus_cp_carry_meta(
        base, ncw._batch(0)["conditioning"]["img_shapes"], ncw.TEXT, cp, torch.float32
    )
    want_shapes = tuple(shape for shape, _ in want)
    assert want_shapes[1][1] == ncw.TEXT  # the text crosses the boundary at its full length
    for i, got in sorted(seen.items()):
        if (
            i == 0
        ):  # the first block of the first stage is called with the full image tokens: the split is inside its hook
            full = (want_shapes[0][0], ncw.TOKENS, want_shapes[0][2])
            assert got == (full, want_shapes[1], want_shapes[2]), ("block 0", got)
        else:
            assert got == want_shapes, ("block", i, got, want_shapes)
    measured["block_calls"] = {str(i): [list(s) for s in v] for i, v in sorted(seen.items())}
    measured["carry_meta"] = [list(s) for s in want_shapes]
    if k > 0:  # the stage's received inputs: the static dry run, then each micro-batch's receive buffers
        assert len(calls) >= spec["M"], calls
        assert all(c == want_shapes for c in calls), ("stage inputs", calls, want_shapes)
        measured["stage_inputs"] = [list(s) for s in calls[0]]
        measured["stage_calls"] = len(calls)
        stage = getattr(eng._schedule, "_stage", None)
        inputs = getattr(stage, "inputs_meta", None)
        if inputs:  # the static metadata the receive buffers are made from (where this torch keeps it)
            assert tuple(tuple(t.shape) for t in inputs) == want_shapes, ("static inputs", inputs)
            assert tuple(t.dtype for t in inputs) == tuple(dtype for _, dtype in want)
            measured["inputs_meta"] = [list(t.shape) for t in inputs]
        else:
            measured["inputs_meta"] = "not read: this torch's PipelineStage keeps no inputs_meta"


def _compare(rec, ref, pm, spec, measured):
    """The stage's numbers against the reference's (``PASS`` of the build brief)."""
    assert set(rec["grads"]) <= set(ref["grads"]), sorted(set(rec["grads"]) - set(ref["grads"]))
    assert set(rec["no_grad"]) <= set(ref["no_grad"]), sorted(set(rec["no_grad"]) - set(ref["no_grad"]))
    union = [None] * dist.get_world_size()
    dist.all_gather_object(union, (sorted(rec["grads"]), rec["no_grad"]))
    assert set().union(*[set(g) for g, _ in union]) == set(
        ref["grads"]
    )  # the stages together own every parameter
    assert set().union(*[set(n) for _, n in union]) == set(ref["no_grad"])
    worst, bitwise, bad, unequal = 0.0, 0, [], []
    for n, g in rec["grads"].items():
        assert torch.isfinite(g).all(), ("non-finite gradient", n)
        want = ref["grads"][n]
        assert g.shape == want.shape, (n, g.shape, want.shape)
        err = ncw._frob(g, want)
        worst = max(worst, err)
        bitwise += int(torch.equal(g, want))
        if not torch.equal(g, want):
            unequal.append((n, err))
        if err > RTOL_GRAD:
            bad.append((n, err))
    nonzero = sum(1 for g in rec["grads"].values() if float(g.abs().max()) > 0)
    measured.update(
        grad_rel_max=worst,
        grads_bitwise=bitwise,
        n_grads=len(rec["grads"]),
        grads_nonzero=nonzero,
        loss=rec["loss"],
        loss_ref=ref["loss"],
        norm=rec["norm"],
        norm_ref=ref["norm"],
        norm_ref_from_grads=ref["norm_from_grads"],
    )
    assert not bad, bad
    if spec.get("bitwise"):  # the reduction order is equal on both sides: not a tolerance, the same bits
        measured["grads_not_bitwise"] = [n for n, _ in unequal]
        assert not unequal, ("gradients not bitwise equal", unequal)
    assert nonzero >= 0.5 * len(rec["grads"]), (nonzero, len(rec["grads"]))
    loss_err = abs(rec["loss"] - ref["loss"]) / abs(ref["loss"])
    measured["loss_rel"] = loss_err
    assert loss_err <= RTOL_LOSS, (rec["loss"], ref["loss"])
    norm_err = abs(rec["norm"] - ref["norm"]) / abs(ref["norm"])
    measured["norm_rel"] = norm_err
    assert norm_err <= RTOL_NORM, (rec["norm"], ref["norm"])
    for n, loads in rec[
        "loads"
    ].items():  # integer counts after the reduce over the stage's data x context group: bitwise
        assert torch.equal(loads, ref["loads"][n]), (n, loads.tolist(), ref["loads"][n].tolist())
    measured["loads_bitwise"] = len(rec["loads"])
    assert set(rec["bias"]) <= set(ref["bias"])
    berr = max((float((rec["bias"][n] - ref["bias"][n]).abs().max()) for n in rec["bias"]), default=0.0)
    measured["bias_abs_max"] = berr
    assert berr <= BIAS_ABS, berr
    assert float(max(b.abs().max() for b in ref["bias"].values())) > 0  # the bias really moved


def _pp_case(rank, spec, case, root, measured):
    pm = _mesh(spec["world"], spec["pp"], spec["cp"], spec["ep"])
    assert pm.dims.pp == spec["pp"] and pm.dp_size == 1 and pm.dims.cp == spec["cp"]
    assert pm.pp_rank == rank // spec["cp"] and pm.cp_rank == rank % spec["cp"]
    ref = torch.load(os.path.join(root, f"{spec['ref']}.pt"), weights_only=False)
    eng = _pp_engine(pm, spec)
    _check_stage(eng, pm, spec, measured)
    seen, calls, handles = _watch_blocks(eng)
    rec = _run_pp(eng, pm, spec["M"])
    for h in handles:
        h.remove()
    _check_carry(eng, seen, calls, pm, spec, measured)
    _compare(rec, ref, pm, spec, measured)
    del eng
    ncw._free()


# ------------------------------------------------------------------------------------------------ a stage trimmed before CP is enabled


def _after_trim_case(rank, spec, case, root, measured):
    """The build hooks enable context parallelism on the full model and trim it afterwards. ``stage_plan`` is for the other order: a stage
    trimmed first has no block 0, no ``*`` over a ``ModuleList`` and (stage 1 of 2) no prologue to name. Both orders give the same stage.
    """
    from primus.backends.diffusion.diffusers.attention.cp import (
        active_cp_degree,
        enable_context_parallel,
    )
    from primus.backends.diffusion.diffusers.distributed.pp import trim_to_stage
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    cp = spec["cp"]
    pm = _mesh(spec["world"], 1, cp, spec["ep"])
    set_parallel_mesh(pm)
    ncw._load_options(spec["ep"], cp, distributed=False)
    stages = {}
    for order in ("cp_first", "trim_first"):
        model = ncw._module()
        if order == "cp_first":
            enable_context_parallel(model, cp)
            trim_to_stage(model, 1, 2)
        else:
            trim_to_stage(model, 1, 2)
            enable_context_parallel(model, cp)
        assert active_cp_degree(model) == cp and sorted(int(k) for k in model.transformer_blocks) == [2, 3]
        assert "0" not in model.transformer_blocks
        for i, block in model.transformer_blocks.items():
            assert any(h.startswith("cp_input---") for h in _hooks(block)), (order, i, _hooks(block))
        assert any(h.startswith("cp_input---") for h in _hooks(model.pos_embed))
        assert "cp_output---proj_out" in _hooks(model.proj_out)
        stages[order] = model
    inner = ncw.ARCH["num_attention_heads"] * ncw.ARCH["attention_head_dim"]
    g = torch.Generator().manual_seed(11)
    carry = (
        torch.randn(ncw.BATCH, ncw.TOKENS // cp, inner, generator=g),
        torch.randn(ncw.BATCH, ncw.TEXT, ncw.ARCH["joint_attention_dim"], generator=g),
        torch.randn(ncw.BATCH, inner, generator=g),
    )
    outs = {}
    for order, model in stages.items():
        with torch.no_grad():
            outs[order] = model(
                *carry,
                shape=(ncw.BATCH, ncw.TOKENS, ncw.IN_CH),
                img_shapes=[ncw.GRID] * ncw.BATCH,
                encoder_hidden_states_mask=None,
            ).detach()
    a, b = outs["cp_first"], outs["trim_first"]
    measured["out_shape"] = list(a.shape)
    assert (
        a.shape[1] == ncw.TOKENS
    )  # the last stage gathers the prediction: the full sequence on every CP rank
    assert torch.isfinite(a).all() and float(a.abs().max()) > 0
    measured["bitwise_equal"] = bool(torch.equal(a, b))
    measured["max_abs_diff"] = float((a - b).abs().max())
    assert torch.equal(a, b), measured["max_abs_diff"]
    set_parallel_mesh(None)


# ------------------------------------------------------------------------------------------------ the refusals


def _nucleus_model_module():
    from primus.backends.diffusion.diffusers.models.nucleus_image import model

    return model


def _refuse_case(rank, spec, case, root, measured):
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M, what = spec["M"], spec["what"]
    pm = _mesh(spec["world"], spec["pp"], spec["cp"], spec["ep"])
    eng = _pp_engine(pm, spec)
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(ncw.SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    eng.optimizer_zero_grad()
    batches = [ncw._batch(ncw._index(0, j, pm.dp_rank, M, pm.dp_size)) for j in range(M)]
    if what == "mask":
        if rank == 0:  # one rank only: the others must learn of it from the collective agreement
            for b in batches:
                b["conditioning"]["encoder_hidden_states_mask"] = torch.ones(ncw.BATCH, ncw.TEXT)
    elif what == "crash":
        model_mod = _nucleus_model_module()
        stock_check = model_mod.nucleus_pp_check_inputs
        if rank == 0:  # one rank only: its stage-entry check fails with an exception that is no ValueError

            def crash(model, latents, timestep, conditioning):
                raise RuntimeError("check_inputs crashed on rank 0")

            model_mod.nucleus_pp_check_inputs = crash  # ``pp_plan()`` reads the function when it is called
    else:
        for b in batches:  # 5 text tokens do not divide by 2
            cond = b["conditioning"]
            cond["encoder_hidden_states"] = cond["encoder_hidden_states"][:, :5].contiguous()
    raised = None
    try:
        for j in range(M):
            eng.forward_backward_batch(batches[j], objective_loss(obj, gen), loss_scale=1.0 / M)
    except Exception as exc:  # noqa: BLE001 - the case checks the type below
        raised, raised_type = str(exc), type(exc)
    else:
        raised_type = None
    if what == "crash" and rank == 0:
        model_mod.nucleus_pp_check_inputs = stock_check
    assert raised is not None, "the pipeline ran a micro-batch the CP stage entry refuses"
    measured["message"] = raised[:200]
    measured["type"] = raised_type.__name__
    if what == "crash":
        if rank == 0:  # the rank whose check failed keeps its own exception and text
            assert raised_type is RuntimeError and "check_inputs crashed on rank 0" in raised, (
                raised_type,
                raised,
            )
        else:  # told by the agreement, as a ValueError: nobody waits in p2p or the all-reduce
            assert raised_type is ValueError and "another rank saw a micro-batch" in raised, (
                raised_type,
                raised,
            )
    else:
        assert raised_type is ValueError, (raised_type, raised)
    if what == "mask" and rank != 0:
        assert (
            "another rank saw a micro-batch" in raised and "one latent shape" not in raised
        ), raised  # told by the all-reduce, not by its own data, and not as a latent-shape mismatch
    elif what == "mask":
        assert "takes no text mask" in raised, raised
    elif what == "crash":
        pass
    else:
        assert "text_tokens=5" in raised and "not divisible by 2" in raised, raised
    if what in ("mask", "crash"):
        # the engine is usable after the refusal: a clean step runs and gives a finite loss
        eng.optimizer_zero_grad()
        total = 0.0
        for j in range(M):
            out = eng.forward_backward_batch(
                ncw._batch(ncw._index(0, j, pm.dp_rank, M, pm.dp_size)),
                objective_loss(obj, gen),
                loss_scale=1.0 / M,
            )
            total += float(out["loss"]) / M
        measured["loss_after_refusal"] = total
        assert math.isfinite(total) and total > 0
    del eng
    ncw._free()


# ------------------------------------------------------------------------------------------------ process entry


def run(rank, world, init_file, case, root):
    spec = CASES[case]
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
        measured = {"case": case, "rank": rank, "world": world}
        try:
            {
                "ref": _reference_case,
                "pp": _pp_case,
                "after_trim": _after_trim_case,
                "refuse": _refuse_case,
            }[
                spec["kind"]
            ](rank, spec, case, root, measured)
            with open(os.path.join(root, f"measured_{case}_r{rank}.json"), "w") as f:
                json.dump(measured, f)
        except BaseException:
            import traceback

            print(
                f"[ppcp_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)  # fail fast: a rank that raises must not leave its peers waiting in a collective
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, root=None, timeout_s=600):
    """Run one case on its world, joined with a deadline (a deadlocked schedule fails with ``TimeoutError``). Returns ``root``; the
    per-rank numbers are ``<root>/measured_<case>_r<rank>.json``."""
    import torch.multiprocessing as mp

    own = root is None
    root = tempfile.mkdtemp() if own else root
    world = CASES[case]["world"]
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), case, root), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"pp x cp case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    return root


def measured_of(case, root):
    """``{rank: numbers}`` of a finished case."""
    out = {}
    for rank in range(CASES[case]["world"]):
        with open(os.path.join(root, f"measured_{case}_r{rank}.json")) as f:
            out[rank] = json.load(f)
    return out


def main(argv=None):
    """``python -m tests.unit_tests.backends.diffusion.diffusers.distributed.ppcp_worker [--cases a b ...] [--out DIR]``: the reference and
    pipeline pairs, then the stand-alone cases (default: all); prints the measured numbers of every rank. Exit 0 when everything passed.
    """
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--cases", nargs="*", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--timeout-s", type=int, default=600)
    args = p.parse_args(argv)
    wanted = args.cases or [c for pair in PAIRS for c in pair] + ALONE
    root = args.out or tempfile.mkdtemp()
    os.makedirs(root, exist_ok=True)
    needs = {CASES[c]["ref"] for c in wanted if "ref" in CASES[c]}
    order = [c for c in CASES if c in needs] + [
        c for c in wanted if c not in needs
    ]  # a reference runs before its pipeline case
    failed = []
    for case in dict.fromkeys(order):
        t0 = time.monotonic()
        try:
            spawn_case(case, root, args.timeout_s)
            ok = True
        except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
            ok = False
            print(f"FAIL {case}: {exc!r}", flush=True)
        numbers = {}
        try:
            numbers = measured_of(case, root) if ok else {}
        except OSError:
            pass
        print(
            f"{'PASS' if ok else 'FAIL'} {case} ({time.monotonic() - t0:.1f}s) {json.dumps(numbers)}",
            flush=True,
        )
        if not ok:
            failed.append(case)
    print(f"PPCP_RESULT root={root} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
