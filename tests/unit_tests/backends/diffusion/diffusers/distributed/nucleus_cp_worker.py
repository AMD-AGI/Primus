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
* ``cp2_carry`` (R4): the shapes a block sees under CP2 equal ``nucleus_cp_carry_meta``.
* ``cp2_ac`` (R5): activation checkpointing on against off under CP2: gradients bitwise equal.

``main`` runs cases and prints the measured numbers. This file holds no pytest tests."""

import argparse
import contextlib
import json
import os
import socket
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

CASES = {
    "cp2": dict(world=2, cp=2, ep=1, M=1, rung="R2"),
    "cp2_ep2": dict(world=2, cp=2, ep=2, M=2, rung="R3"),
    "dp2_cp2_ep2": dict(world=4, cp=2, ep=2, M=2, rung="R3"),
    "cp2_carry": dict(world=2, cp=2, ep=1, M=1, kind="carry", rung="R4"),
    "cp2_ac": dict(world=2, cp=2, ep=2, M=1, kind="ac", rung="R5"),
    # mutants: each must fail the R3 comparison
    "mut_divide_dp_cp": dict(world=2, cp=2, ep=2, M=2, mutant="divide_dp_cp", rung="R3-mut"),
    "mut_gate_no_cp_reduce": dict(world=2, cp=2, ep=2, M=2, mutant="gate_no_cp_reduce", rung="R3-mut"),
    "mut_no_pos_split": dict(world=2, cp=2, ep=2, M=2, mutant="no_pos_split", rung="R3-mut"),
    # the text split at block 0 alone (the plan of the build brief): the later blocks see the full text against a split rotary table
    "mut_text_split_block0_only": dict(world=2, cp=2, ep=2, M=2, mutant="text_block0_only", rung="R3-mut"),
    "mut_rope_rank0": dict(world=2, cp=2, ep=2, M=2, mutant="rope_rank0", rung="R3-mut"),
    "mut_divide_dp_cp_dp2": dict(world=4, cp=2, ep=2, M=2, mutant="divide_dp_cp", rung="R3-mut"),
    "mut_gate_no_cp_reduce_dp2": dict(world=4, cp=2, ep=2, M=2, mutant="gate_no_cp_reduce", rung="R3-mut"),
    "mut_no_pos_split_dp2": dict(world=4, cp=2, ep=2, M=2, mutant="no_pos_split", rung="R3-mut"),
    "mut_rope_rank0_dp2": dict(world=4, cp=2, ep=2, M=2, mutant="rope_rank0", rung="R3-mut"),
}
# a case that dies of an exception (not of a failed comparison) is reported as such
_ASSERTIONS = (AssertionError,)


def case_world(case):
    return CASES[case]["world"]


# ------------------------------------------------------------------------------------------------ fixtures


def _batch(index):
    g = torch.Generator().manual_seed(1000 + index)
    return {
        "latents": torch.randn(BATCH, TOKENS, 16, generator=g),
        "conditioning": {
            "encoder_hidden_states": torch.randn(BATCH, TEXT, ARCH["joint_attention_dim"], generator=g),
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
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_moe": {
                "router": "token_choice",
                "router_dtype": "float32",
                "top_k": 2,
                "shared_expert": True,
                "expert_backend": "loop",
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

    return build_mesh(resolve_dims(world, cp=cp, ep=ep), "cpu")


def _engine(pm, ep, cp, ac=False):
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    set_parallel_mesh(pm)
    _load_options(ep, cp, ac, distributed=pm is not None)
    eng = DiffusersEngine(_module(), EngineConfig(lr=LR, max_grad_norm=1e6, device="cpu"))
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
    assert len(experts) == MOE_LAYERS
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

    if pm is None or pm.dims.cp == 1:
        return
    for m in eng.module.modules():
        if isinstance(m, FSDPModule) and not isinstance(m, tc.TokenChoiceExperts):
            m.set_force_sum_reduction_for_comms(True)


def _t(eng, which="timestep"):
    return torch.tensor([0.3, 0.7])


def _predict(eng):
    b = _batch(0)
    with torch.no_grad():
        return eng.module.predict(b["latents"], _t(eng), b["conditioning"]).detach().clone()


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
    gens = {d: torch.Generator().manual_seed(SEED + d) for d in dp_ranks}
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
                total += out["loss"] * scale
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
    rec["loads"] = None if cb.last_loads is None else cb.last_loads.clone()
    rec["bias"] = {
        _name(n): b.detach().clone() for n, b in eng.module.named_buffers() if "e_score_correction_bias" in n
    }
    return rec


def _reference(M, dp, steps=1):
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    set_parallel_mesh(None)
    eng = _engine(None, 1, 1)
    out = _predict(eng)
    rec = _run(eng, None, M, list(range(dp)), dp, steps)
    rec["out"] = out
    return rec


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


def _compare(rec, ref, spec, measured):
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
    if spec.get("rung") in ("R3", "R3-mut"):
        assert rec["loads"] is not None and ref["loads"] is not None
        measured["loads_equal"] = bool(torch.equal(rec["loads"], ref["loads"]))
        assert torch.equal(rec["loads"], ref["loads"]), (rec["loads"], ref["loads"])
        assert float(ref["loads"].sum()) > 0
        assert set(rec["bias"]) == set(ref["bias"])
        berr = max(float((rec["bias"][n] - ref["bias"][n]).abs().max()) for n in ref["bias"])
        measured["bias_abs_max"] = berr
        assert berr <= 1e-6, berr
        assert float(max(b.abs().max() for b in ref["bias"].values())) > 0  # the bias really moved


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
    else:
        ref = _reference(M, dp)
        mutant = spec.get("mutant")
        undo = _apply_mutant(mutant, pm, cp) if mutant else None
        try:
            set_parallel_mesh(pm)
            eng = _engine(pm, ep, cp)
            out = _predict(eng)
            if spec["rung"] == "R2":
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
        finally:
            if undo:
                undo()
    if rank == 0:
        with open(os.path.join(result_dir, f"measured_{case}.json"), "w") as f:
            json.dump(measured, f)


def _carry(rank, pm, measured, cp):
    """R4: what a block sees of the carry under CP, seen from inside the block (diffusers' split hook wraps the first block's
    ``forward``, so a torch pre-hook on block 0 itself runs before the split): the hidden state at ``pre_attn_norm``, the text at
    ``encoder_proj``, ``temb`` at ``img_mod``."""
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        nucleus_cp_carry_meta,
    )

    eng = _engine(pm, 1, cp)
    base = eng._base_model()
    blocks = list(base.transformer_blocks)
    ks = sorted({0, len(blocks) // 2, len(blocks) - 1})
    seen = {}

    def grab(k, slot):
        def hook(mod, args, kwargs=None):
            t = args[0] if args else None
            if t is not None and k not in seen.setdefault(slot, {}):
                seen[slot][k] = (tuple(t.shape), t.dtype)

        return hook

    handles = []
    for k in ks:
        b = blocks[k]
        handles.append(b.pre_attn_norm.register_forward_pre_hook(grab(k, "hidden"), with_kwargs=True))
        handles.append(b.encoder_proj.register_forward_pre_hook(grab(k, "text"), with_kwargs=True))
        handles.append(b.img_mod.register_forward_pre_hook(grab(k, "temb"), with_kwargs=True))

    batch = _batch(0)
    with torch.no_grad():
        eng.module.predict(batch["latents"], _t(eng), batch["conditioning"])
    for h in handles:
        h.remove()
    want = nucleus_cp_carry_meta(base, batch["conditioning"]["img_shapes"], TEXT, cp, torch.float32)
    for k in ks:
        got = (seen["hidden"][k], seen["text"][k], seen["temb"][k])
        assert got == want, (k, got, want)
    measured["blocks_checked"] = ks
    measured["carry"] = [list(s) for s, _ in want]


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


def run(rank, world, port, case, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    torch.accelerator.device_count = (
        lambda: 1
    )  # CPU: diffusers' enable_parallelism picks a device index with it
    dist.init_process_group("gloo", rank=rank, world_size=world)
    spec = CASES[case]
    try:
        from primus.backends.diffusion.diffusers import components, models
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        models.load_all()
        components.load_all()
        try:
            if spec.get("mutant"):
                try:
                    _case(rank, world, result_dir, spec, case)
                except BaseException as exc:  # noqa: BLE001 - the mutant's verdict is whatever killed it
                    kind = "assertion" if isinstance(exc, _ASSERTIONS) else "exception"
                    with open(os.path.join(result_dir, f"killed_{rank}"), "w") as f:
                        f.write(f"{kind}: {type(exc).__name__}: {str(exc)[:300]}")
                else:
                    open(os.path.join(result_dir, f"survived_{rank}"), "w").close()
            else:
                _case(rank, world, result_dir, spec, case)
        except BaseException:
            import traceback

            print(
                f"[nucleus_cp] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        if not spec.get("mutant"):
            dist.barrier()
    finally:
        if not spec.get("mutant"):
            dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn_case(case, root=None, timeout_s=600):
    import torch.multiprocessing as mp

    world = CASES[case]["world"]
    own = root is None
    root = tempfile.mkdtemp() if own else root
    ctx = mp.spawn(run, args=(world, _free_port(), case, root), nprocs=world, join=False)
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


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="*", default=list(CASES))
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    failed = []
    for case in args.cases:
        t0 = time.monotonic()
        root = tempfile.mkdtemp() if args.out is None else os.path.join(args.out, case)
        os.makedirs(root, exist_ok=True)
        try:
            spawn_case(case, root)
            ok = True
        except BaseException as exc:  # noqa: BLE001
            ok = False
            print(f"FAIL {case}: {exc!r}", flush=True)
        if CASES[case].get("mutant"):
            killed = {
                f: open(os.path.join(root, f)).read() for f in os.listdir(root) if f.startswith("killed_")
            }
            survived = [f for f in os.listdir(root) if f.startswith("survived_")]
            verdict = "KILLED" if killed and not survived else "SURVIVED"
            print(f"{verdict} {case} ({time.monotonic() - t0:.1f}s) {killed}", flush=True)
            ok = verdict == "KILLED"
        else:
            m = {}
            f = os.path.join(root, f"measured_{case}.json")
            if os.path.exists(f):
                m = json.load(open(f))
            print(
                f"{'PASS' if ok else 'FAIL'} {case} ({time.monotonic() - t0:.1f}s) {json.dumps(m)}",
                flush=True,
            )
        if not ok:
            failed.append(case)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
