###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Slice runner with FSDP2 stages on CPU: a real pipeline of ``pp`` x ``shard`` gloo ranks (every pipeline stage an FSDP2 root over a
shard group of ``shard`` ranks) against ``SliceRunner(rank k)`` with FSDP2 chunks, replaying what the real run received.

Every process ``(k, s)`` (pipeline rank ``k``, shard rank ``s``) runs the real pipeline step with torch's own schedule class and
``scale_grads=True``, then the slice of rank ``k`` in a pipeline group of its own, over the same shard group. Shard rank ``s`` takes
other samples than shard rank ``s'`` (so the reduce-scatter sums gradients that differ). Both build the same seeded model; both
shard each chunk with ``slice_runner.shard_chunks`` (``fsdp.apply_fsdp`` on the chunk). The criteria (fixed before the build):

* the local gradient shard of every parameter of stage k is bitwise equal (same name set; finite and at least half non-zero);
* the last-stage owner's losses are bitwise equal; for a token-choice MoE the gates' expert loads and aux values are bitwise equal;
* the action list the slice executed, torch's lowered list for the rank (``pipeline_order_with_comms`` without the pipeline's
  sends and receives; ``pipeline_order`` for ``1f1b``), the list the real rank executed (the schedule runtime's own log for the
  interleaved and V schedules, the stages' calls for ``1f1b``) and the list the runner derives from torch's functions are equal, and
  the list holds the FSDP actions (not vacuous);
* ``reshard_after_forward`` true and false (the V schedule with true is refused instead: torch's input / weight split silently drops weight
  gradients of a unit that resharded after its forward), and every parameter of the rank has a gradient on both sides.

For the ``1f1b`` cases with Wan the engine's own pipeline (``PipelineEngine``, the model as the FSDP2 root of its stage) is a second
reference: the slice fed the engine's micro-batches and the engine's recording gives the engine's gradient shards, losses and
action order bitwise.
"""

import dataclasses
import json
import logging
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import slice_worker as sw

SEED = 7
OFFSET = 100  #: data index offset of one shard rank
COMM_KINDS = ("SEND_F", "RECV_F", "SEND_B", "RECV_B", "WAIT_SEND_F", "WAIT_SEND_B")
CASES = {
    # (a) torch's single-stage 1F1B: the engine's schedule. pp 2 x shard 2
    "a_wan_1f1b": dict(model="wan", schedule="1f1b", pp=2, V=1, shard=2, M=4, engine=True),
    "a_nucleus_tc_1f1b": dict(model="nucleus", tc=True, schedule="1f1b", pp=2, V=1, shard=2, M=4),
    # (b) interleaved, (c) V schedule (zero bubble). pp 2 x V 2 x shard 2
    "b_wan_interleaved": dict(model="wan", schedule="interleaved", pp=2, V=2, shard=2, M=4),
    "b_nucleus_tc_interleaved": dict(
        model="nucleus", tc=True, schedule="interleaved", pp=2, V=2, shard=2, M=4
    ),
    "c_wan_zbv": dict(model="wan", schedule="zbv", pp=2, V=2, shard=2, M=4),
    "c_nucleus_tc_zbv": dict(model="nucleus", tc=True, schedule="zbv", pp=2, V=2, shard=2, M=4),
    # (d) pp 4 x V 2 x shard 2 (8 ranks), token-choice Nucleus
    "d_nucleus_tc_interleaved_pp4": dict(
        model="nucleus", tc=True, schedule="interleaved", pp=4, V=2, shard=2, M=8
    ),
}


def world_of(spec):
    return spec["pp"] * spec["shard"]


def _spec(spec):
    return dict(spec, layers=spec["pp"] * spec["V"])


# ------------------------------------------------------------------------------------------------ helpers


def _local(t):
    return (t.to_local() if hasattr(t, "to_local") else t).detach().clone()


def _grads(named):
    """``{full-model name: local gradient shard}`` of the parameters that have a gradient."""
    return {n: _local(p.grad) for n, p in named if p.grad is not None}


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def _policy(reshard):
    return dict(reshard_after_forward=reshard)


class _ActionLog(logging.Handler):
    """The actions torch's schedule runtime logs (at DEBUG) as it runs them."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.actions = []

    def emit(self, record):
        if "running time_step" in str(record.msg):
            self.actions.append(record.args[1])


def _capture_runtime_actions():
    log = logging.getLogger("torch.distributed.pipelining.schedules")
    handler = _ActionLog()
    state = (log.level, log.propagate)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.addHandler(handler)

    def restore():
        log.removeHandler(handler)
        log.setLevel(state[0])
        log.propagate = state[1]

    return handler, restore


def _static_metadata(spec, cfg, chunks, arg_mbs, kwarg_mbs):
    """The static stage metadata of ``slice_worker`` (the engine's declaration), with the FSDP2 chunks put back to their sharded state
    after the no-grad dry run of the last chunk (as the engine does)."""
    from primus.backends.diffusion.diffusers.distributed.pp import _reshard

    out = sw._static_metadata(spec, cfg, chunks, arg_mbs, kwarg_mbs)
    for c in chunks:
        _reshard(c)
    return out


# ------------------------------------------------------------------------------------------------ the real pipelines


def _real(spec, cfg, pm, reshard, shard_index):
    """The real pipeline step of this rank: every chunk an FSDP2 root, torch's schedule class."""
    from torch.distributed.pipelining import (
        PipelineStage,
        Schedule1F1B,
        ScheduleInterleaved1F1B,
        ScheduleZBVZeroBubble,
    )

    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        PipelineRecorder,
        _one_f_one_b_actions,
        order_from_actions,
        shard_chunks,
        stage_chunks,
    )

    model = sw._build(spec, cfg)
    chunks = stage_chunks(model, cfg)
    shard_chunks(chunks, pm, **_policy(reshard))
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg, OFFSET * shard_index)
    static = _static_metadata(spec, cfg, chunks, arg_mbs, kwarg_mbs)
    device = torch.device("cpu")
    stages = [
        PipelineStage(c, c.stage, cfg.n_stages, device, group=pm.pp_group, **static[c.stage]) for c in chunks
    ]
    recorder = PipelineRecorder(cfg.pp, cfg.V, cfg.rank, cfg.schedule, cfg.microbatches).attach(stages)
    handler, restore = _capture_runtime_actions()
    try:
        if cfg.schedule == "1f1b":
            sched = Schedule1F1B(stages[0], cfg.microbatches, loss_fn=sw.loss_fn, scale_grads=True)
        else:
            cls = ScheduleInterleaved1F1B if cfg.schedule == "interleaved" else ScheduleZBVZeroBubble
            sched = cls(stages, cfg.microbatches, loss_fn=sw.loss_fn, scale_grads=True)
        losses = []
        sched.step(
            arg_mbs=arg_mbs,
            kwarg_mbs=kwarg_mbs,
            target_mbs=[torch.tensor(i) for i in range(cfg.microbatches)],
            losses=losses,
        )
    finally:
        restore()
    n, M = cfg.n_stages, cfg.microbatches
    if cfg.schedule == "1f1b":
        # the single-stage schedule has no action loop: the order it ran is what the stage's calls recorded, and the list to
        # compare to is torch's step order (``Schedule1F1B.pipeline_order`` numbers the last stage's first forward 1)
        torch_list = order_from_actions(_one_f_one_b_actions(cfg.pp, M, cfg.rank), n, M)
        executed = list(recorder.trace)
    else:
        torch_list = order_from_actions(sched.pipeline_order_with_comms[cfg.rank], n, M, skip=COMM_KINDS)
        executed = order_from_actions(handler.actions, n, M, skip=COMM_KINDS)
    return dict(
        grads=_grads((n_, p) for c in chunks for n_, p in c.named_model_parameters()),
        params=[n_ for c in chunks for n_, _ in c.named_model_parameters()],
        losses=[l.detach().clone() for l in losses],
        stats=sw._gate_stats(model),
        executed=executed,
        torch_list=torch_list,
        recording=recorder.recording(),
        data=(arg_mbs, kwarg_mbs, sw.loss_fn),
    )


def _engine(spec, cfg, pm, reshard, shard_index):
    """The engine's own pipeline step (``PipelineEngine``: the whole stage model is the FSDP2 root, torch's ``Schedule1F1B``)."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        PipelineRecorder,
        _one_f_one_b_actions,
        order_from_actions,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    cls, config = sw._cls_config(spec)
    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3", "reshard_after_forward": reshard},
            "primus_diffusion_attention": {"backend": "sdpa"},
            "primus_diffusion_pp": {"schedule": "1f1b", "stage_metadata": "static"},
        }
    )
    set_parallel_mesh(pm)
    eng = PipelineEngine(
        cls.load(dict(config), torch.float32),
        EngineConfig(lr=1e-3, max_grad_norm=1.0, device="cpu", optimizer_impl="torch"),
    )
    eng.initialize()
    M = cfg.microbatches
    recorder = PipelineRecorder(cfg.pp, cfg.V, cfg.rank, cfg.schedule, M)
    build, run = eng._build_schedule, eng._run_schedule
    seen = {}

    def build_schedule(micro, pm_, ranks):
        sched = build(micro, pm_, ranks)
        recorder.attach([sched._stage])
        seen["sched"] = sched
        return sched

    def run_schedule(micros):
        seen["micros"] = list(micros)
        return run(micros)

    eng._build_schedule, eng._run_schedule = build_schedule, run_schedule
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED)
    eng.bind_pipeline(obj, gen, M)
    eng.optimizer_zero_grad()
    for i in range(M):
        x0, _, cond = sw._batch(spec, i + OFFSET * shard_index)
        eng.forward_backward_batch(
            {"latents": x0, "conditioning": cond}, objective_loss(obj, gen), loss_scale=1.0 / M
        )
    micros = seen["micros"]
    first = pm.is_first_stage
    arg_mbs = [eng._first_args(m) for m in micros] if first else [()] * M
    kwarg_mbs = [{"shape": tuple(micros[0].xt.shape), **eng._stage_extra(m)} for m in micros]
    eng._micros = micros  # the loss closure reads the micro-batch of its index
    factor = eng._factor

    def loss_fn(output, index):
        return eng._loss_closure(output, index)

    named = [(n.replace("_checkpoint_wrapped_module.", ""), p) for n, p in eng.module.named_parameters()]
    out = dict(
        grads=_grads(named),
        params=[n for n, _ in named],
        losses=[eng._unscaled[i].clone() for i in range(M)] if pm.is_last_stage else [],
        executed=list(recorder.trace),
        torch_list=order_from_actions(_one_f_one_b_actions(cfg.pp, M, cfg.rank), cfg.n_stages, M),
        recording=recorder.recording(),
        data=(arg_mbs, kwarg_mbs, loss_fn),
        factor=factor,
    )
    return out


# ------------------------------------------------------------------------------------------------ the slice


def _slice(spec, cfg, pm, reshard, group, recording, data):
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceRunner

    model = sw._build(spec, cfg)
    arg_mbs, kwarg_mbs, loss_fn = data
    runner = SliceRunner(
        dataclasses.replace(cfg, neighbours="replay"),
        model,
        loss_fn=loss_fn,
        group=group,
        recording=recording,
        fsdp=dict(pmesh=pm, **_policy(reshard)),
    )
    result = runner.step(arg_mbs, kwarg_mbs)
    return dict(
        grads=_grads(runner.named_parameters()),
        params=[n for n, _ in runner.named_parameters()],
        result=result,
        stats=sw._gate_stats(model),
        runner=runner,
    )


def _declared_grad_free(spec):
    """The prefixes of the parameters the model of ``spec`` declares without a gradient (none for a model that declares nothing)."""
    cls, config = sw._cls_config(spec)
    model = cls.load(dict(config), torch.float32, meta=True)
    return tuple(getattr(model, "grad_free_prefixes", lambda: ())())


def _compare(label, ref, sl, spec, cfg, derived, problems):
    """The criteria of the module docstring; appends to ``problems``."""
    # a hole the real run and the slice share passes the name-set comparison below: every parameter of the rank must have a gradient,
    # except the ones the model declares without one (``grad_free_prefixes``: the Nucleus attention's norm_added_q)
    declared = _declared_grad_free(spec)
    for who, side in (("real", ref), ("slice", sl)):
        lacking = [n for n in side["params"] if n not in side["grads"] and not n.startswith(declared)]
        if lacking:
            problems.append(
                f"{label}: {who}: {len(lacking)} of {len(side['params'])} parameters have no gradient, e.g. {lacking[:3]}"
            )
    if set(sl["grads"]) != set(ref["grads"]):
        problems.append(
            f"{label}: gradient name sets differ: {sorted(set(sl['grads']) ^ set(ref['grads']))[:4]}"
        )
    unequal = [n for n, g in ref["grads"].items() if n in sl["grads"] and not _same(g, sl["grads"][n])]
    if unequal:
        shapes = [n for n in unequal if ref["grads"][n].shape != sl["grads"][n].shape]
        worst = [
            (
                n,
                float((ref["grads"][n].double() - sl["grads"][n].double()).abs().max()),
                float(ref["grads"][n].abs().max()),
            )
            for n in unequal
            if n not in shapes
        ][:3]
        problems.append(
            f"{label}: {len(unequal)} gradient shards are not bitwise equal ({len(shapes)} of another shape, e.g. {shapes[:2]}); "
            f"(name, max abs diff, max abs ref) {worst}"
        )
    nonzero = sum(int(bool((g != 0).any())) for g in ref["grads"].values())
    finite = all(bool(torch.isfinite(g).all()) for g in ref["grads"].values())
    if not (finite and nonzero >= max(1, len(ref["grads"]) // 2)):
        problems.append(
            f"{label}: vacuous gradients: finite {finite}, non-zero {nonzero} of {len(ref['grads'])}"
        )
    owns_last = cfg.n_stages - 1 in cfg.stage_ids()
    if owns_last:
        want = ref["losses"]
        got = [sl["result"].losses[i] for i in range(cfg.microbatches)]
        if len(want) != len(got) or not all(_same(a, b) for a, b in zip(want, got)):
            problems.append(f"{label}: last-stage losses differ")
    elif ref["losses"]:
        problems.append(f"{label}: a rank without the last stage returned losses")
    if "stats" in ref and spec.get("tc"):
        dense_only = cfg.stage_ids() == [
            0
        ]  # one block per stage, block 0 of the Nucleus is dense: no gate on this rank
        if dense_only and ref["stats"]:
            problems.append(f"{label}: a dense-only stage holds gates")
        if not dense_only and not any(v[0] is not None for v in ref["stats"].values()):
            problems.append(f"{label}: no token-choice load statistics on this rank (vacuous)")
        for n, (load, aux) in ref["stats"].items():
            sload, saux = sl["stats"][n]
            for a, b in ((load, sload), (aux, saux)):
                if (a is None) != (b is None) or (a is not None and not _same(a, b)):
                    problems.append(f"{label}: gate statistics differ at {n}")
    executed = list(sl["result"].actions)
    if executed != list(ref["torch_list"]):
        problems.append(f"{label}: slice executed list != torch's lowered list for the rank")
    if list(ref["executed"]) != list(ref["torch_list"]):
        problems.append(f"{label}: the real rank's executed list != torch's lowered list")
    if list(sl["runner"].actions) != list(ref["torch_list"]) or derived != list(ref["torch_list"]):
        problems.append(f"{label}: the list derived from torch's functions != torch's lowered list")


def _case(rank, world, spec, reshard, groups, result_dir):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        FSDP_ACTIONS,
        SliceConfig,
        torch_lowered_actions,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    spec = _spec(spec)
    sw._load_options(spec)
    pm = build_mesh(resolve_dims(world, dp_shard=spec["shard"], pp=spec["pp"]), "cpu")
    set_parallel_mesh(pm)
    k, s = pm.pp_rank, pm.dp_rank
    cfg = SliceConfig.from_mapping(
        dict(pp=spec["pp"], V=spec["V"], rank=k, schedule=spec["schedule"], microbatches=spec["M"])
    )
    derived = torch_lowered_actions(cfg.schedule, cfg.pp, cfg.V, cfg.microbatches, k)
    problems = []

    if cfg.schedule == "zbv" and reshard:
        # torch's input / weight split drops weight gradients for a unit that resharded after its forward (the slice's refusal, and
        # the real pipeline's silent hole): the runner must refuse it, and torch's list is not compared
        from primus.backends.diffusion.diffusers.distributed.slice_runner import (
            SliceRunner,
        )

        try:
            SliceRunner(
                cfg,
                sw._build(spec, cfg),
                loss_fn=sw.loss_fn,
                group=groups[rank],
                fsdp=dict(pmesh=pm, **_policy(reshard)),
            )
        except ValueError as exc:
            if "reshard_after_forward" not in str(exc) or "stage" not in str(exc):
                problems.append(f"the refusal does not name the setting and the stage: {exc}")
        else:
            problems.append("the V schedule with reshard_after_forward true was not refused")
        summary = dict(
            rank=rank,
            pp_rank=k,
            case=spec,
            reshard_after_forward=reshard,
            refused=not problems,
            problems=problems,
        )
        with open(os.path.join(result_dir, f"result_{rank}.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
        print(f"[slice_fsdp_worker] {json.dumps(summary, default=str)}", flush=True)
        if problems:
            raise AssertionError(f"rank {rank}: {problems}")
        return

    real = _real(spec, cfg, pm, reshard, s)
    dist.barrier()
    sl = _slice(spec, cfg, pm, reshard, groups[rank], real["recording"], real["data"])
    _compare("real", real, sl, spec, cfg, derived, problems)
    kinds = {a[0] for a in real["torch_list"]}
    need = set(FSDP_ACTIONS) if cfg.schedule != "1f1b" else {"REDUCE_GRAD", "WAIT_REDUCE_GRAD"}
    if not need <= kinds:  # not vacuous: torch's list holds the FSDP actions
        problems.append(f"the action list lacks {sorted(need - kinds)}: {sorted(kinds)}")
    timed = {a[0] for a, _ in sl["result"].times}
    if not need <= timed:  # the FSDP actions have their own timing records
        problems.append(f"the FSDP actions have no timing records: {sorted(timed)}")

    summary = dict(
        rank=rank,
        pp_rank=k,
        shard_rank=s,
        case=spec,
        reshard_after_forward=reshard,
        stages=cfg.stage_ids(),
        actions=len(real["torch_list"]),
        action_types=sorted(kinds),
        params=len(real["grads"]),
        problems=problems,
    )
    if spec.get("engine"):
        eng = _engine(spec, cfg, pm, reshard, s)
        dist.barrier()
        sl_e = _slice(spec, cfg, pm, reshard, groups[rank], eng["recording"], eng["data"])
        _compare("engine", eng, sl_e, spec, cfg, derived, problems)
        summary["engine_params"] = len(eng["grads"])
    with open(os.path.join(result_dir, f"result_{rank}.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"[slice_fsdp_worker] {json.dumps(summary, default=str)}", flush=True)
    if problems:
        raise AssertionError(f"rank {rank}: {problems}")


def run(rank, world, init_file, case, reshard, result_dir):
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        groups = [dist.new_group([r]) for r in range(world)]  # collective: every rank makes every group
        try:
            _case(rank, world, CASES[case], reshard, groups, result_dir)
        except BaseException:
            import traceback

            print(
                f"[slice_fsdp_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)  # fail fast: peers must not wait in a collective or in p2p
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


def spawn_case(case, reshard, result_dir, timeout_s=1200):
    import torch.multiprocessing as mp

    ctx = mp.spawn(
        run, args=(world_of(CASES[case]), _rendezvous_file(), case, reshard, result_dir),
        nprocs=world_of(CASES[case]), join=False,
    )  # fmt: skip
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"slice FSDP2 case {case!r} did not finish in {timeout_s} s")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
