###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Two chunks per pipeline rank (``primus_diffusion_pp.virtual_stages: 2``, torch's interleaved 1F1B) against the one-chunk engine,
on gloo / CPU / fp32: tiny Wan and tiny token-choice (or expert-choice) Nucleus with expert parallelism, FSDP2 ZeRO-3 (and ZeRO-2 in the ``*_zero2`` cases) over a shard
group of 2, activation checkpointing on and off.

Each case builds a pipeline mesh and runs the same seeded model, data and noise twice in the same processes: first with the engine of
one stage per rank (``PipelineEngine``, ``virtual_stages`` unset), then with two chunks per rank (``VirtualPipelineEngine``, chosen by
``engine_class`` from the options as the trainer does). Both run ``STEPS`` AdamW steps with the clip active. The comparison:

* the loss of step 0 and every parameter's gradient shard of step 0 are **bitwise** equal (a parameter's shard is looked up by the
  full-model name and the shard index, so it does not matter which pipeline rank holds it in either run); the per-micro-batch losses
  of step 0, and for token choice the expert loads of every step and the selection bias after every update, are bitwise equal too;
* the clip norm of every step, the loss of the later steps and the parameters after the last step (per tensor, norm of the difference over
  the norm) are within ``REL`` of the one-chunk
  run's: the two runs group each rank's squared-norm partial sums differently, so the clip coefficient can differ in the last bit;
* the executed action list of every step is torch's lowered list (``pipeline_order_with_comms`` of the rank), and its compute and FSDP
  actions are the list that ``_calculate_single_rank_operations`` + ``_add_unshard_reshard`` + ``_add_reduce_grad`` give for a bare
  schedule object (no stages, no engine).

``wan_pp2_m1`` has no one-chunk reference (torch's 1F1B needs ``M >= pp``): torch's interleaved schedule takes ``M = 1``, which is
compared with the one-process gradient accumulation of ``pp_worker._reference`` instead (``REF_RTOL``).

``python -m ...vpp_worker --device cuda [CASE ...]`` runs the cases on NCCL / RCCL, fp32 with TF32 off, one GPU per rank (a case needs as
many GPUs as its ``world``; one that needs more is skipped and named). ``--cases gpu-smoke`` (the default) is the Wan cases, ``all`` every
case. The Wan cases of the GPU smoke passed on MI355X (the four ``pp`` 2 cases on 4 GPUs, the three ``pp`` 4 cases on 8); the
other cases have not been run on a GPU. The unit tests run it on gloo / CPU only.

The ``*_compile_*`` cases run both engines with ``primus_diffusion_compile`` (``fullgraph: true``; ``compile`` names the backend): the same
comparison, between two compiled runs (each run starts from a fresh dynamo state). Each run also records dynamo's graph count after every
step, its graph breaks and the graph delta of the metadata dry run: the one-chunk and the two-chunk run hold one graph per block class
(both chunks of a rank share one cache), flat over the steps, no break, and the dry run adds none. ``bwd_thread`` runs every backward (and,
with activation checkpointing, the recompute of the blocks) on a fresh thread, as the autograd device thread does on a GPU.
"""

import contextlib
import inspect
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew
from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    pp_compile_worker as pcw,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import pp_worker as pw
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

STEPS = 3
LR = 1e-3
SEED = 7
REL = 1e-6  #: clip norm, later-step loss and final parameters against the one-chunk run
REF_RTOL = 1e-5  #: the one-process reference of the M = 1 case
SPAWN_TIMEOUT_S = 900
TOP_K, AUX, BIAS = 2, 0.5, 0.02

CASES = {
    # tiny Wan, FSDP shard 2: pp 2 (world 4) and pp 4 (world 8), M 8 and the smallest M the one-chunk engine takes (pp)
    "wan_pp2": dict(model="wan", world=4, pp=2, M=8),
    "wan_pp2_ac": dict(model="wan", world=4, pp=2, M=8, ac=True),
    "wan_pp2_m2": dict(model="wan", world=4, pp=2, M=2),
    "wan_pp4": dict(model="wan", world=8, pp=4, M=8, layers=8),
    "wan_pp4_ac": dict(model="wan", world=8, pp=4, M=8, layers=8, ac=True),
    "wan_pp4_m4": dict(model="wan", world=8, pp=4, M=4, layers=8),
    # no clip: the two runs have no summation to regroup, so the losses and parameters of every step are bitwise equal
    "wan_pp4_noclip": dict(model="wan", world=8, pp=4, M=8, layers=8, noclip=True),
    "nuc_tc_pp4_noclip": dict(
        model="nucleus", world=8, pp=4, ep=2, M=8, layers=8, router="token_choice", noclip=True
    ),
    # ZeRO-2 (no reshard after forward, in the chunk roots and the units): the same comparison
    "wan_pp2_zero2": dict(model="wan", world=4, pp=2, M=8, sharding="zero2"),
    "nuc_tc_pp2_zero2": dict(
        model="nucleus", world=4, pp=2, ep=2, M=8, router="token_choice", sharding="zero2"
    ),
    # tiny Nucleus, EP 2 inside the FSDP shard group of 2
    "nuc_tc_pp2": dict(model="nucleus", world=4, pp=2, ep=2, M=8, router="token_choice"),
    "nuc_tc_pp2_ac": dict(model="nucleus", world=4, pp=2, ep=2, M=8, router="token_choice", ac=True),
    "nuc_tc_pp2_m2": dict(model="nucleus", world=4, pp=2, ep=2, M=2, router="token_choice"),
    "nuc_tc_pp4": dict(model="nucleus", world=8, pp=4, ep=2, M=8, layers=8, router="token_choice"),
    "nuc_tc_pp4_ac": dict(
        model="nucleus", world=8, pp=4, ep=2, M=8, layers=8, router="token_choice", ac=True
    ),
    "nuc_ec_pp2": dict(model="nucleus", world=4, pp=2, ep=2, M=8, router="expert_choice"),
    # the smallest M the interleaved schedule takes: no one-chunk reference, compared with the one-process run
    "wan_pp2_m1": dict(model="wan", world=4, pp=2, M=1, single=True),
    # per-block compile in both engines: the same comparison between two compiled runs, and one graph per block class
    "wan_pp2_compile_aot": dict(model="wan", world=4, pp=2, M=8, compile="aot_eager"),
    "wan_pp2_compile_inductor": dict(model="wan", world=4, pp=2, M=8, compile="inductor"),
    "wan_pp4_compile_aot": dict(model="wan", world=8, pp=4, M=8, layers=8, compile="aot_eager"),
    "wan_pp2_compile_noclip": dict(model="wan", world=4, pp=2, M=8, compile="aot_eager", noclip=True),
    # activation checkpointing with every backward on a fresh thread: no recompile
    "wan_pp2_ac_thread_compile_aot": dict(
        model="wan", world=4, pp=2, M=8, compile="aot_eager", ac=True, bwd_thread=True
    ),
    "wan_pp2_ac_thread_compile_inductor": dict(
        model="wan", world=4, pp=2, M=8, compile="inductor", ac=True, bwd_thread=True
    ),
}
_DEVICE = "cpu"  #: set per worker process by ``run`` ("cpu": gloo, "cuda": nccl / RCCL)
#: what ``--device cuda`` runs by default: the Wan cases (pp 2 on 4 GPUs, pp 4 on 8)
GPU_SMOKE = ["wan_pp2", "wan_pp2_ac", "wan_pp2_m2", "wan_pp2_m1", "wan_pp4", "wan_pp4_ac", "wan_pp4_m4"]
_COMPUTE_AND_FSDP = ("F", "B", "UNSHARD", "RESHARD", "REDUCE_GRAD", "WAIT_REDUCE_GRAD")


# ------------------------------------------------------------------------------------------------ harness


def run(rank, world, init_file, case, result_dir, device="cpu"):
    global _DEVICE
    _DEVICE = pw._DEVICE = ew._DEVICE = (
        device  # the references and meshes of the other workers follow the device too
    )
    if device == "cuda":
        torch.cuda.set_device(rank)
        # fp32 means fp32: no TF32 in matmuls or convolutions (the CPU tolerances are the gates)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world,
            device_id=torch.device("cuda", rank),
            init_method=f"file://{init_file}",
        )
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        try:
            _case(rank, world, CASES[case], case, result_dir)
        except BaseException:
            import traceback

            print(
                f"[vpp_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _module(spec):
    layers = spec.get("layers", pw.LAYERS)
    if spec["model"] == "wan":
        torch.manual_seed(0)
        return tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=layers))
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    return PrimusNucleusMoEImageTransformer.load({"arch": dict(ew.ARCH, num_layers=layers), "seed": 0})


def _batch(spec, index):
    return pw._batch(index) if spec["model"] == "wan" else ew._batch(index)


def _clip(spec):
    if spec.get("noclip"):
        return None
    return pw.CLIP if spec["model"] == "wan" else 0.05


def _load_options(spec, virtual):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    pp, ep = spec["pp"], spec.get("ep", 1)
    parallel = {"sharding": spec.get("sharding", "zero3")}
    if spec.get("ac"):
        parallel["activation_checkpointing"] = True
    pp_opts = {"schedule": "1f1b", "stage_metadata": "static"}
    if virtual > 1:
        pp_opts["virtual_stages"] = virtual
    sections = {
        "primus_diffusion_parallel": parallel,
        "primus_diffusion_attention": {"backend": "sdpa"},
        "primus_diffusion_pp": pp_opts,
    }
    if spec.get("compile"):
        sections["primus_diffusion_compile"] = {"enable": True, "backend": spec["compile"], "fullgraph": True}
    nucleus = spec["model"] == "nucleus"
    if nucleus:
        sections["primus_diffusion_moe"] = {
            "router": spec["router"],
            **(
                {
                    "router_dtype": "float32",
                    "top_k": TOP_K,
                    "aux_loss_coeff": AUX,
                    "bias_update_factor": BIAS,
                    "metrics": "brief",
                }
                if spec["router"] == "token_choice"
                else {}
            ),
        }
    options.load(sections)
    res = policy.resolve(
        policy.Facts(
            fsdp=True,
            pp=pp,
            ep=ep,
            has_wrap_units=True,
            moe_router=nucleus,
            token_choice=nucleus and spec["router"] == "token_choice",
        ),
        {},
    )
    policy.apply(res)  # pp > 1: reshard_after_forward false unless the user set it


def _name(n):
    return n.replace("_checkpoint_wrapped_module.", "")


def _local(t):
    return (t.to_local() if hasattr(t, "to_local") else t).detach().clone().cpu()


def _gates(module):
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    return {_name(n): m.gate for n, m in module.named_modules() if isinstance(m, tc.TokenChoiceMoE)}


class _Trace:
    """Records every action torch's pipeline runtime dispatches (``_get_profiler_function_name`` is called once per action of the
    lowered list, right before it runs), one list per ``schedule.step``."""

    def __init__(self):
        import torch.distributed.pipelining.schedules as sched

        self.sched, self.steps, self._orig = sched, [], sched._get_profiler_function_name

    def __enter__(self):
        def traced(action):
            self.steps[-1].append(repr(action))
            return self._orig(action)

        self.sched._get_profiler_function_name = traced
        return self

    def new_step(self):
        self.steps.append([])

    def __exit__(self, *exc):
        self.sched._get_profiler_function_name = self._orig


def _arm(spec, pm, virtual, trace=False):
    """One run: the engine of ``virtual`` chunks per rank, ``STEPS`` steps. Returns this rank's record."""
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.distributed.pp import PpConfig
    from primus.backends.diffusion.diffusers.distributed.pp_virtual import engine_class
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    compiled = bool(spec.get("compile"))
    if compiled:
        pcw._fresh_dynamo()  # each run counts its own graphs
    set_parallel_mesh(pm)
    _load_options(spec, virtual)
    cls = engine_class(PpConfig.from_options())
    eng = cls(
        _module(spec), EngineConfig(lr=LR, max_grad_norm=_clip(spec), device=_DEVICE, optimizer_impl="torch")
    )
    eng.initialize()
    dry = []
    if compiled:
        units = pcw._compiled_units(eng)
        assert units and all(
            getattr(u, "_compiled_call_impl", None) is not None for u in units
        ), "the compile hook did not run"
        real_meta = eng._static_chunk_metadata if virtual > 1 else eng._static_metadata

        def spy(*args, **kwargs):  # the graph delta of the metadata dry run
            before = pcw._graph_state()[0]
            out = real_meta(*args, **kwargs)
            dry.append(pcw._graph_state()[0] - before)
            return out

        setattr(eng, "_static_chunk_metadata" if virtual > 1 else "_static_metadata", spy)
    M, dp = spec["M"], pm.dp_size
    tc = spec["model"] == "nucleus" and spec["router"] == "token_choice"
    gates = _gates(eng.module) if tc else {}
    cb = TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, grad_accum=M, sync_free=False)
    if tc:
        cb.on_train_begin(trainer)
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    rec = dict(loss=[], norm=[], micro0=None, grads0=None, loads=[], bias=[], actions=None, expected=None)
    rec.update(graphs=[], dry=dry, breaks={})
    tracer = _Trace() if trace else None
    bwd = pcw.backward_on_a_worker_thread() if spec.get("bwd_thread") else contextlib.nullcontext()
    try:
        bwd.__enter__()
        if tracer:
            tracer.__enter__()
        for step in range(STEPS):
            if tc:
                cb.on_step_begin(trainer, step)
            eng.optimizer_zero_grad()
            total = 0.0
            for j in range(M):
                if tracer and j == M - 1:
                    tracer.new_step()  # the M-th call runs the schedule
                out = eng.forward_backward_batch(
                    _batch(spec, pw._index(step, j, pm.dp_rank, M, dp)),
                    objective_loss(obj, gen),
                    loss_scale=1.0 / M,
                )
                total += out["loss"] / M
            if step == 0:
                rec["grads0"] = {
                    (_name(n), dist.get_rank() % pm.dims.stage_size): _local(p.grad)
                    for n, p in eng.module.named_parameters()
                    if p.grad is not None
                }
                if pm.is_last_stage:
                    rec["micro0"] = [float(eng._unscaled[i]) for i in range(M)]
            rec["norm"].append(eng.optimizer_step())
            eng.lr_scheduler_step()
            if tc:
                cb.on_optimizer_step(trainer, step + 1)
                cb.on_step_end(trainer, step + 1, {})
                rec["loads"].append(
                    {
                        (n, dist.get_rank() % pm.dims.stage_size): cb.last_loads[i].clone().cpu()
                        for i, n in enumerate(gates)
                    }
                )
                rec["bias"].append(
                    {
                        (n, dist.get_rank() % pm.dims.stage_size): g.e_score_correction_bias.detach()
                        .clone()
                        .cpu()
                        for n, g in gates.items()
                    }
                )
            rec["loss"].append(total)
            if compiled:
                rec["graphs"].append(pcw._graph_state()[0])
    finally:
        if tracer:
            tracer.__exit__(None, None, None)
        bwd.__exit__(None, None, None)
    if compiled:
        rec["breaks"] = pcw._graph_state()[1]
    stage_rank = dist.get_rank() % pm.dims.stage_size
    rec["params"] = {(_name(n), stage_rank): _local(p) for n, p in eng.module.named_parameters()}
    if trace:
        sch = eng._schedule
        rec["actions"] = tracer.steps
        rec["expected"] = [repr(a) for a in sch.pipeline_order_with_comms[pm.pp_rank]]
        rec["bare"] = _bare_list(pm.dims.pp, virtual, M, pm.pp_rank)
    return rec


def _bare_list(pp, virtual, M, rank):
    """The compute and FSDP actions of rank ``rank`` from torch's schedule functions on a bare object: no stages, no engine."""
    from torch.distributed.pipelining.schedules import (
        ScheduleInterleaved1F1B,
        _add_reduce_grad,
        _add_unshard_reshard,
    )

    obj = object.__new__(ScheduleInterleaved1F1B)
    obj._n_microbatches = M
    obj.num_stages = obj._num_stages = pp * virtual
    obj.pp_group_size, obj.n_local_stages = pp, virtual
    rounds = max(1, M // pp)
    obj.number_of_rounds, obj.microbatches_per_round = rounds, M // rounds
    ops = obj._calculate_single_rank_operations(rank)
    # the look-ahead keyword is the signature of a newer torch; the runtime of an older one calls the function without it
    kwargs = (
        {"unshard_lookahead": 3}
        if "unshard_lookahead" in inspect.signature(_add_unshard_reshard).parameters
        else {}
    )
    ops = _add_unshard_reshard(ops, max_active_stages=3, **kwargs)
    ops = _add_reduce_grad(ops, M)
    return [repr(a) for a in ops]


# ------------------------------------------------------------------------------------------------ the comparison


def _merge(recs, key):
    out = {}
    for r in recs:
        out.update(r[key])
    return out


def _rel(a, b):
    """Largest absolute difference over the largest absolute value of ``b``."""
    a, b = a.double(), b.double()
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30) if a.numel() else 0.0


def _rel_l2(a, b):
    """Norm of the difference over the norm of ``b``."""
    a, b = a.double(), b.double()
    return float((a - b).norm()) / max(float(b.norm()), 1e-30) if a.numel() else 0.0


def _compare(v1, v2, tc, noclip=False):
    """The findings of the comparison of two runs, each the list of every rank's record; ``[]`` means they agree as specified."""
    found, stats = [], {}
    # losses and norms are the same on every rank of a run
    for name, recs in (("one-chunk", v1), ("two-chunk", v2)):
        for key in ("loss", "norm"):
            if any(r[key] != recs[0][key] for r in recs):
                found.append(("rank_disagreement", f"{name} {key}", 0.0))
    stats["loss_bitwise"] = [a == b for a, b in zip(v1[0]["loss"], v2[0]["loss"])]
    stats["loss_rel"] = [abs(a - b) / max(abs(b), 1e-30) for a, b in zip(v2[0]["loss"], v1[0]["loss"])]
    stats["norm_rel"] = [abs(a - b) / max(abs(b), 1e-30) for a, b in zip(v2[0]["norm"], v1[0]["norm"])]
    if not stats["loss_bitwise"][0]:
        found.append(("loss", "step 0", stats["loss_rel"][0]))
    for step in range(1, len(stats["loss_rel"])):
        if stats["loss_rel"][step] > REL:
            found.append(("loss", f"step {step}", stats["loss_rel"][step]))
    for step, rel in enumerate(stats["norm_rel"]):
        if rel > REL:
            found.append(("norm", f"step {step}", rel))
    m1 = [r["micro0"] for r in v1 if r["micro0"] is not None]
    m2 = [r["micro0"] for r in v2 if r["micro0"] is not None]
    if not m1 or m1 != m2:
        found.append(("micro_loss", "step 0", 0.0))
    # gradient shards of step 0: bitwise
    g1, g2 = _merge(v1, "grads0"), _merge(v2, "grads0")
    stats["grad_shards"] = len(g1)
    if set(g1) != set(g2):
        found.append(("grad", "names", float(len(set(g1) ^ set(g2)))))
    nonzero, filled = 0, 0
    bad = []
    for key in sorted(set(g1) & set(g2)):
        if not torch.equal(g1[key], g2[key]):
            bad.append((key, _rel(g2[key], g1[key])))
        if g1[key].numel():  # a shard can be empty (a one-row tensor over two shard ranks)
            filled += 1
            nonzero += int(float(g1[key].abs().max()) > 0)
    stats["grad_bitwise_all"] = not bad and set(g1) == set(g2)
    stats["grad_nonzero_fraction"] = nonzero / max(1, filled)
    if bad:
        found.append(("grad", f"{len(bad)} shards, first {bad[0][0]}", max(r for _, r in bad)))
    if not (len(g1) > 0 and stats["grad_nonzero_fraction"] >= 0.5):  # the comparison must not be vacuous
        found.append(("vacuous", "gradients", stats["grad_nonzero_fraction"]))
    # parameters after the last step
    p1, p2 = _merge(v1, "params"), _merge(v2, "params")
    rels = sorted(((_rel(p2[k], p1[k]), k) for k in p1 if k in p2), reverse=True)
    prel = rels[0][0] if rels else float("inf")
    stats["param_rel_max"] = prel
    stats["param_rel_top"] = [[r, f"{k[0]}@{k[1]}"] for r, k in rels[:3]]
    stats["param_rel_l2_max"] = max((_rel_l2(p2[k], p1[k]) for k in p1 if k in p2), default=float("inf"))
    stats["params_bitwise"] = set(p1) == set(p2) and all(torch.equal(p1[k], p2[k]) for k in p1)
    # the gate is the norm of the difference over the norm of each tensor: a max-abs difference over the largest entry is dominated by
    # the small entries of a bias, where Adam (update ~ lr whatever the gradient) turns the last-bit clip coefficient into ~1e-6 of the tensor's max
    if set(p1) != set(p2) or stats["param_rel_l2_max"] > REL:
        found.append(("params", "after the last step", stats["param_rel_l2_max"]))
    if noclip:  # nothing regroups a sum: every loss and every parameter is bitwise equal
        if not all(stats["loss_bitwise"]):
            found.append(("loss", "bitwise without clip", max(stats["loss_rel"])))
        if not stats["params_bitwise"]:
            found.append(("params", "bitwise without clip", prel))
    if tc:
        for step in range(STEPS):
            l1 = {}
            l2 = {}
            for r in v1:
                l1.update(r["loads"][step])
            for r in v2:
                l2.update(r["loads"][step])
            if set(l1) != set(l2) or any(not torch.equal(l1[k], l2[k]) for k in l1):
                found.append(("loads", f"step {step}", 0.0))
            b1, b2 = {}, {}
            for r in v1:
                b1.update(r["bias"][step])
            for r in v2:
                b2.update(r["bias"][step])
            if set(b1) != set(b2) or any(not torch.equal(b1[k], b2[k]) for k in b1):
                found.append(("bias", f"step {step}", 0.0))
        stats["loads_gates"] = len({k[0] for k in l1})
    # compile: one graph per block class (both chunks of a rank share one cache), flat over the steps, no graph break, and the metadata
    # dry run compiles nothing, in the one-chunk and the two-chunk run alike
    for name, recs in (("one-chunk", v1), ("two-chunk", v2)):
        for r in recs:
            if r["graphs"] and r["graphs"] != [pcw.BLOCK_CLASSES] * STEPS:
                found.append(("graphs", f"{name} graphs after each step {r['graphs']}", 0.0))
            if r["breaks"]:
                found.append(("graph_break", f"{name} {r['breaks']}", 0.0))
            if r["graphs"] and r["dry"] != [0]:
                found.append(("dry_run", f"{name} compiled {r['dry']} graph(s)", 0.0))
    stats["graphs"] = v2[0]["graphs"]
    # the action lists
    ok_lowered, ok_bare, n_actions = True, True, 0
    for r in v2:
        steps, expected, bare = r["actions"], r["expected"], r["bare"]
        n_actions = len(expected)
        if len(steps) != STEPS or any(s != expected for s in steps):
            ok_lowered = False
        keep = [a for a in expected if a.lstrip("0123456789").rstrip("0123456789") in _COMPUTE_AND_FSDP]
        if keep != bare:
            ok_bare = False
    stats["actions_equal_lowered_list"], stats["actions_equal_bare_list"], stats["actions_per_step"] = (
        ok_lowered,
        ok_bare,
        n_actions,
    )
    if not ok_lowered:
        found.append(("actions", "executed != pipeline_order_with_comms", 0.0))
    if not ok_bare:
        found.append(("actions", "compute/FSDP actions != bare torch list", 0.0))
    return found, stats


def _case(rank, world, spec, case, result_dir):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    pp, ep = spec["pp"], spec.get("ep", 1)
    pm = build_mesh(resolve_dims(world, pp=pp, ep=ep), _DEVICE)
    assert pm.dims.stage_size == 2 and pm.dp_size == 2, (pm.dims.stage_size, pm.dp_size)
    if spec.get("single"):
        return _single_case(rank, world, spec, case, pm, result_dir)
    gather = lambda rec: _all(rec, world)  # noqa: E731
    v1 = gather(_arm(spec, pm, 1))
    v2 = gather(_arm(spec, pm, 2, trace=True))
    tc = spec["model"] == "nucleus" and spec["router"] == "token_choice"
    found, stats = _compare(v1, v2, tc, noclip=bool(spec.get("noclip")))
    if rank == 0:
        record = dict(
            case=case,
            spec=spec,
            found=[list(f) for f in found],
            **stats,
        )
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f, default=str)
        print("VPP_RESULT " + json.dumps(record, default=str), flush=True)
    assert not found, (case, "two chunks differ from one chunk", found[:8])


def _all(rec, world):
    out = [None] * world
    dist.all_gather_object(out, rec)
    return out


def _single_case(rank, world, spec, case, pm, result_dir):
    """M = 1 (V2 only): the two-chunk run against the one-process gradient accumulation."""
    ref = pw._reference(pm.dp_size, spec["M"], layers=spec.get("layers", pw.LAYERS))
    v2 = _all(_arm(spec, pm, 2, trace=True), world)
    found = []
    for step in range(STEPS):
        a, b = v2[0]["loss"][step], ref["losses"][step]
        if abs(a - b) > REF_RTOL * abs(b):
            found.append(("loss", step, abs(a - b) / abs(b)))
        a, b = v2[0]["norm"][step], ref["norms"][step]
        if abs(a - b) > REF_RTOL * abs(b):
            found.append(("norm", step, abs(a - b) / abs(b)))
    g = _merge(v2, "grads0")
    filled = [
        t for t in g.values() if t.numel()
    ]  # a shard can be empty (a one-row tensor over two shard ranks)
    if not filled or sum(float(t.abs().max()) > 0 for t in filled) < len(filled) / 2:
        found.append(("vacuous", "gradients", 0.0))  # the comparison must not be vacuous
    for r in v2:
        if any(s != r["expected"] for s in r["actions"]):
            found.append(("actions", "executed != lowered", 0.0))
    if rank == 0:
        record = dict(case=case, found=[list(f) for f in found], actions_per_step=len(v2[0]["expected"]))
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f)
        print("VPP_RESULT " + json.dumps(record), flush=True)
    assert not found, (case, found[:6])


# ------------------------------------------------------------------------------------------------ driver


def spawn_case(case, root=None, timeout_s=SPAWN_TIMEOUT_S, device="cpu"):
    """Run one case on its ranks with a deadline (a deadlocked pipeline fails with ``TimeoutError``, it does not hang)."""
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, d, timeout_s, device)
    world = CASES[case]["world"]
    ctx = mp.spawn(run, args=(world, ew._rendezvous_file(), case, root, device), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    path = os.path.join(root, "result.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def main(argv=None):
    """``python -m tests.unit_tests...vpp_worker [--device cuda] [--cases gpu-smoke|all|a,b] [CASE ...]``: the cases on gloo / CPU (default for
    ``--device auto`` without a GPU) or on NCCL / RCCL. The device is a worker argument, not an environment switch. Exit 0 when every
    selected case passed."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("cases", nargs="*", metavar="CASE", help="case names (default: --cases)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument(
        "--cases",
        dest="selection",
        default="gpu-smoke",
        help="gpu-smoke (default), all, or a comma list of case names",
    )
    ap.add_argument("--timeout-s", type=int, default=SPAWN_TIMEOUT_S, help="per case")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.cases:
        names = args.cases
    elif args.selection == "gpu-smoke":
        names = GPU_SMOKE
    else:
        names = sorted(CASES) if args.selection == "all" else args.selection.split(",")
    unknown = [n for n in names if n not in CASES]
    if unknown:
        ap.error(f"unknown case(s) {unknown}; the cases are {sorted(CASES)}")
    failed = []
    for case in names:
        world = CASES[case]["world"]
        if device == "cuda" and torch.cuda.device_count() < world:
            print(f"SKIP {case}: needs {world} GPUs, {torch.cuda.device_count()} visible", flush=True)
            continue
        t0 = time.monotonic()
        try:
            spawn_case(case, timeout_s=args.timeout_s, device=device)
            print(f"PASS {case} ({device}, {world} procs, {time.monotonic() - t0:.0f} s)", flush=True)
        except BaseException as exc:  # noqa: BLE001 - one failing case must not hide the others
            failed.append(case)
            print(f"FAIL {case} ({device}): {type(exc).__name__}: {exc}", flush=True)
    print(f"VPP_SMOKE_RESULT device={device} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
