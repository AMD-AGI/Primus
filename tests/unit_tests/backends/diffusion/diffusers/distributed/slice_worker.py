###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Slice runner on CPU: a real pipeline of 4 gloo ranks x 2 chunks (8 stages, one block each) of a tiny model against the slice runner
playing each virtual rank ``k`` with ``neighbours: replay``.

Every rank builds its virtual stage twice from the same seeded meta build (``pp.build_virtual_stage``, then the materialisation):
once for the real pipeline (torch's ``ScheduleInterleaved1F1B`` / ``ScheduleZBVZeroBubble`` over a ``PipelineRecorder``) and once
for ``SliceRunner(rank k)`` in a process group of its own. The slice is fed the tensors the real run received. The criteria
(fixed before the build):

* the action order of the slice equals the order in which the real rank ran its actions, and equals torch's ``pipeline_order[k]``;
* the parameter gradients of stage k are bitwise equal (every parameter of the virtual rank, none left without a gradient the real
  run has), and not vacuous (finite, some non-zero);
* the last-stage owner's losses are bitwise equal; for a token-choice MoE the gates' accumulated expert loads (the bias
  statistics) are bitwise equal and non-empty, and so are the aux values;
* the recording survives ``save`` / ``load`` and the YAML form (``neighbours: {mode: replay, path: ...}``);
* controls: ``synthetic`` neighbours run the same action order, are deterministic for a seed (bitwise) and do NOT reproduce the real
  gradients on a rank that receives anything (so the comparison above can fail).
"""

import json
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

SEED = 0
PP, V = 4, 2
LAYERS = PP * V
CASES = {
    "wan_interleaved": dict(model="wan", schedule="interleaved", M=8),
    "wan_zbv": dict(model="wan", schedule="zbv", M=8),
    "wan_zbv_m4": dict(model="wan", schedule="zbv", M=4),  # fewer micro-batches than the pipeline is deep
    "nucleus_tc_interleaved": dict(model="nucleus", tc=True, schedule="interleaved", M=8),
    "nucleus_tc_zbv": dict(model="nucleus", tc=True, schedule="zbv", M=8),
}
WORLD = PP


def _load_options(spec):
    from primus.backends.diffusion.diffusers import options

    sections = {
        "primus_diffusion_parallel": {"sharding": "zero3"},
        "primus_diffusion_attention": {"backend": "sdpa"},
    }
    if spec.get("tc"):
        sections["primus_diffusion_moe"] = {"router": "token_choice", "router_dtype": "float32", "top_k": 2}
    options.load(sections)


def _cls_config(spec):
    if spec["model"] == "nucleus":
        from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
            PrimusNucleusMoEImageTransformer,
        )
        from tests.unit_tests.backends.diffusion.diffusers.distributed import (
            ep_worker as ew,
        )

        return PrimusNucleusMoEImageTransformer, {
            "arch": dict(ew.ARCH, num_layers=spec.get("layers", LAYERS)),
            "seed": SEED,
        }
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    return PrimusWanTransformer, {
        "arch": dict(tm.WAN_CONFIG, num_layers=spec.get("layers", LAYERS)),
        "seed": SEED,
    }


def _to_token_choice(model):
    """What the token-choice build hook does, with the aux loss on (so the aux-loss gradient path and the aux values are exercised)."""
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        set_gate_options,
    )

    model.to_token_choice(top_k=2, shared_expert=True)
    set_gate_options(model, aux_loss_coeff=0.5)


def _build(spec, cfg):
    """The virtual stage of rank ``cfg.rank``: meta build, token-choice swap, trim to the rank's chunks, materialise."""
    from primus.backends.diffusion.diffusers.distributed.pp import build_virtual_stage
    from primus.backends.diffusion.diffusers.models import meta_build as mb

    cls, config = _cls_config(spec)
    model = cls.load(dict(config), torch.float32, meta=True)
    if spec.get("tc"):
        _to_token_choice(model)
    model = build_virtual_stage(model, cfg.pp, cfg.V, cfg.rank, schedule=cfg.placement)
    mb.materialize(model, "cpu")
    return model.train()


def _batch(spec, index):
    if spec["model"] == "wan":
        from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
            tiny_models as tm,
        )

        x0, t, cond = tm.wan_batch(batch_size=1, seed=index)
        return x0, t, cond
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        ep_worker as ew,
    )

    b = ew._batch(index)
    t = torch.rand(1, generator=torch.Generator().manual_seed(500 + index))
    return b["latents"], t, b["conditioning"]


def _inputs(spec, model, cfg, offset=0):
    """The micro-batches of the step; ``offset`` shifts the data index (a data-parallel rank takes other samples)."""
    plan = model.pp_plan()
    arg_mbs, kwarg_mbs = [], []
    for i in range(cfg.microbatches):
        latents, t, cond = _batch(spec, i + offset)
        arg_mbs.append(plan.first_args(model, latents, t, cond) if 0 in cfg.stage_ids() else ())
        extra = dict(plan.stage_kwargs(model, latents, t, cond)) if plan.stage_kwargs is not None else {}
        kwarg_mbs.append({"shape": tuple(latents.shape), **extra})
    return arg_mbs, kwarg_mbs


def loss_fn(output, index):
    """A pure function of ``(output, index)`` like the engine's loss closure."""
    gen = torch.Generator().manual_seed(1000 + int(index))
    target = torch.randn(tuple(output.shape), generator=gen)
    return (output.float() - target).pow(2).mean()


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _gate_stats(model):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceGate,
    )

    out = {}
    for n, m in model.named_modules():
        if isinstance(m, TokenChoiceGate):
            load = None if m._cumulative_load is None else m._cumulative_load.clone()
            aux = None if m.last_aux_loss is None else m.last_aux_loss.clone()
            out[n] = (load, aux)
    return out


def _static_metadata(spec, cfg, chunks, arg_mbs, kwarg_mbs):
    """Per stage the ``input_args`` / ``output_args`` / ``input_grads`` / ``output_grads`` the engine declares (``pp._static_metadata``):
    the shapes of the carry (one signature) and, on the last stage, of the prediction; a non-first stage's carried inputs are declared
    grad-requiring. No stage forward runs under torch's dynamic metadata inference (which would run a forward per stage with autograd
    on), so the gates count the actions of the step only, as in the engine's default path."""
    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        SyntheticNeighbours,
    )

    meta = _carry_meta(spec)
    n = cfg.n_stages
    like = lambda shape, dtype, grad=False: torch.empty(shape, dtype=dtype).requires_grad_(  # noqa: E731
        grad and dtype.is_floating_point
    )
    carry = lambda grad: tuple(like(s, d, grad) for s, d in meta)  # noqa: E731
    out = {}
    for c in chunks:
        first, last = c.stage == 0, c.stage == n - 1
        kw = {}
        if first:
            kw["input_args"] = tuple(like(t.shape, t.dtype) for t in arg_mbs[0])
        else:
            kw["input_args"], kw["input_grads"] = carry(True), carry(False)
        if last:
            feed = SyntheticNeighbours(meta).recv_forward(c.stage, 0)
            with torch.random.fork_rng(), torch.no_grad():
                pred = c(*feed, **kwarg_mbs[0])
            kw["output_args"] = like(pred.shape, pred.dtype)
        else:
            kw["output_args"], kw["output_grads"] = carry(False), carry(False)
        out[c.stage] = kw
    return out


def _real(spec, cfg):
    """The real pipeline step of this rank. Returns grads, losses, gate stats, the executed trace, torch's list and the recording."""
    from torch.distributed.pipelining import (
        PipelineStage,
        ScheduleInterleaved1F1B,
        ScheduleZBVZeroBubble,
    )

    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        PipelineRecorder,
        order_from_actions,
        stage_chunks,
    )

    model = _build(spec, cfg)
    chunks = stage_chunks(model, cfg)
    arg_mbs, kwarg_mbs = _inputs(spec, model, cfg)
    static = _static_metadata(spec, cfg, chunks, arg_mbs, kwarg_mbs)
    stages = [PipelineStage(c, c.stage, cfg.n_stages, torch.device("cpu"), **static[c.stage]) for c in chunks]
    recorder = PipelineRecorder(cfg.pp, cfg.V, cfg.rank, cfg.schedule, cfg.microbatches).attach(stages)
    cls = ScheduleInterleaved1F1B if cfg.schedule == "interleaved" else ScheduleZBVZeroBubble
    sched = cls(stages, cfg.microbatches, loss_fn=loss_fn, scale_grads=True)
    losses = []
    sched.step(
        arg_mbs=arg_mbs,
        kwarg_mbs=kwarg_mbs,
        target_mbs=[torch.tensor(i) for i in range(cfg.microbatches)],
        losses=losses,
    )
    torch_list = order_from_actions(sched.pipeline_order[cfg.rank], cfg.n_stages, cfg.microbatches)
    return dict(
        grads=_grads(model),
        losses=[l.detach().clone() for l in losses],
        stats=_gate_stats(model),
        trace=recorder.trace,
        torch_list=torch_list,
        recording=recorder.recording(),
    )


def _carry_meta(spec):
    """The carry signature from a scratch full model on ``meta`` (what a slice without stage 0 needs for ``synthetic`` neighbours)."""
    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        carry_meta_from_prologue,
    )

    cls, config = _cls_config(spec)
    full = cls.load(dict(config), torch.float32, meta=True)
    if spec.get("tc"):
        _to_token_choice(full)
    plan = full.pp_plan()
    latents, t, cond = _batch(spec, 0)
    on_meta = lambda x: x.to("meta") if isinstance(x, torch.Tensor) else x  # noqa: E731
    cond = {k: on_meta(v) for k, v in cond.items()}
    args = plan.first_args(full, on_meta(latents), on_meta(t), cond)
    extra = dict(plan.stage_kwargs(full, on_meta(latents), on_meta(t), cond)) if plan.stage_kwargs else {}
    return carry_meta_from_prologue(full, args, tuple(latents.shape), extra)


def _slice(spec, cfg, group, **kwargs):
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceRunner

    model = _build(spec, cfg)
    runner = SliceRunner(cfg, model, loss_fn=loss_fn, group=group, **kwargs)
    arg_mbs, kwarg_mbs = _inputs(spec, model, cfg)
    result = runner.step(arg_mbs, kwarg_mbs)
    return dict(grads=_grads(model), result=result, stats=_gate_stats(model), runner=runner, model=model), (
        arg_mbs,
        kwarg_mbs,
    )


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def _case(rank, world, spec, result_dir):
    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        Recording,
        SliceConfig,
    )

    _load_options(spec)
    groups = [dist.new_group([r]) for r in range(world)]  # collective: every rank makes every group
    base = dict(pp=PP, V=V, rank=rank, schedule=spec["schedule"], microbatches=spec["M"])
    cfg = SliceConfig.from_mapping(base)
    real = _real(spec, cfg)
    dist.barrier()

    # replay through the file and the YAML form
    path = os.path.join(result_dir, f"recording_{rank}.pt")
    real["recording"].save(path)
    assert Recording.load(path).forward.keys() == real["recording"].forward.keys()
    ycfg = SliceConfig.from_mapping(dict(base, neighbours={"mode": "replay", "path": path}))
    sl, _ = _slice(spec, ycfg, groups[rank])

    problems = []
    # 1. action order
    if list(sl["result"].trace) != list(real["trace"]):
        problems.append("slice action order != the order the real rank ran")
    if list(real["trace"]) != list(real["torch_list"]):
        problems.append("the real rank's executed order != torch's pipeline_order[k]")
    if list(sl["runner"].order) != list(real["torch_list"]):
        problems.append("slice order list != torch's pipeline_order[k]")
    kinds = {k for k, _, _ in real["trace"]}
    expect = {"F", "I", "W"} if spec["schedule"] == "zbv" else {"F", "B"}
    if kinds != expect:
        problems.append(f"unexpected action types {kinds}, wanted {expect}")
    # 2. gradients bitwise, not vacuous
    if set(sl["grads"]) != set(real["grads"]):
        problems.append(f"gradient name sets differ: {sorted(set(sl['grads']) ^ set(real['grads']))[:4]}")
    unequal = [n for n, g in real["grads"].items() if n in sl["grads"] and not _same(g, sl["grads"][n])]
    if unequal:
        problems.append(f"{len(unequal)} gradients are not bitwise equal, e.g. {unequal[:3]}")
    nonzero = sum(int(bool((g != 0).any())) for g in real["grads"].values())
    finite = all(bool(torch.isfinite(g).all()) for g in real["grads"].values())
    if not (finite and nonzero >= max(1, len(real["grads"]) // 2)):
        problems.append(f"vacuous gradients: finite {finite}, non-zero {nonzero} of {len(real['grads'])}")
    # 3. losses (last-stage owner only)
    owns_last = cfg.n_stages - 1 in cfg.stage_ids()
    if owns_last:
        want = real["losses"]
        got = [sl["result"].losses[i] for i in range(cfg.microbatches)]
        if len(want) != len(got) or not all(_same(a, b) for a, b in zip(want, got)):
            problems.append("last-stage losses differ")
    elif real["losses"]:
        problems.append("a rank without the last stage returned losses")
    # 4. token-choice statistics
    if spec.get("tc"):
        if not real["stats"] or not any(v[0] is not None for v in real["stats"].values()):
            problems.append("no token-choice load statistics on this rank (vacuous)")
        if not any(v[1] is not None for v in real["stats"].values()):
            problems.append("no aux-loss value on this rank (vacuous)")
        for n, (load, aux) in real["stats"].items():
            sload, saux = sl["stats"][n]
            for a, b in ((load, sload), (aux, saux)):
                if (a is None) != (b is None) or (a is not None and not _same(a, b)):
                    problems.append(
                        f"gate statistics differ at {n}: load real {None if load is None else load.tolist()} slice {None if sload is None else sload.tolist()}; aux real {aux} slice {saux}"
                    )
    # 5. controls: synthetic is deterministic, runs the same order, and is not the real gradient
    syn_cfg = SliceConfig.from_mapping(dict(base, neighbours="synthetic"))
    meta = _carry_meta(spec)  # from the scratch model, whichever stages the rank owns
    s1, _ = _slice(spec, syn_cfg, groups[rank], seed=7, carry_meta=meta)
    s2, _ = _slice(spec, syn_cfg, groups[rank], seed=7, carry_meta=meta)
    if list(s1["result"].trace) != list(real["trace"]):
        problems.append("synthetic order differs from the real order")
    if not all(_same(g, s2["grads"][n]) for n, g in s1["grads"].items()):
        problems.append("synthetic neighbours are not deterministic for one seed")
    receives = bool(real["recording"].forward or real["recording"].backward)
    differs = any(not _same(g, s1["grads"][n]) for n, g in real["grads"].items() if n in s1["grads"])
    if receives and not differs:
        problems.append("control failed: synthetic neighbours reproduced the real gradients")

    summary = dict(
        rank=rank,
        case=spec,
        stages=cfg.stage_ids(),
        actions=len(real["trace"]),
        action_types=sorted(kinds),
        params=len(real["grads"]),
        nonzero_grads=nonzero,
        recv_forward=len(real["recording"].forward),
        recv_backward=len(real["recording"].backward),
        gates=len(real["stats"]),
        owns_last=owns_last,
        control_differs=differs,
        problems=problems,
    )
    with open(os.path.join(result_dir, f"result_{rank}.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"[slice_worker] {json.dumps(summary, default=str)}", flush=True)
    if problems:
        raise AssertionError(f"rank {rank}: {problems}")


def run(rank, world, init_file, case, result_dir):
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        try:
            _case(rank, world, CASES[case], result_dir)
        except BaseException:
            import traceback

            print(
                f"[slice_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)  # fail fast: peers must not wait in p2p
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


def spawn_case(case, result_dir, timeout_s=900):
    import torch.multiprocessing as mp

    ctx = mp.spawn(run, args=(WORLD, _rendezvous_file(), case, result_dir), nprocs=WORLD, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"slice case {case!r} did not finish in {timeout_s} s")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
