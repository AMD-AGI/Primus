###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_pp_compile_cpu.py``: per-block ``torch.compile`` under pipeline parallelism (``1f1b`` and ``gpipe``, one chunk per
rank) against the compiled one-process gradient accumulation, on the tiny Wan, gloo CPU, fp32 (``fullgraph: true``, so a graph break raises).

Each case runs the same seeded model, data and noise twice in the same processes: the reference first (``DiffusersEngine`` on the whole model
in one process, compile on: every data-parallel rank's micro-batches with the generators the loop would hold, ``loss / (dp * M)``), then
``PipelineEngine`` (FSDP2 per stage, compile on) through the real build hooks (PP 350, FSDP2 400, compile 500). Both run ``STEPS`` AdamW
steps. The compiled blocks of the two runs are the same graphs on the same inputs (a stage's block inputs are the point-to-point buffers
of the carried tensors, the same values and layout as the one-process run's), so the comparison is **bitwise** where nothing regroups a
sum (``M`` is a power of two: the scale of the loss and the schedule's division by ``M`` are exact):

* the loss of step 0 and every parameter gradient of step 0;
* with ``noclip``, the loss of every step and every parameter after the last step;
* with the clip active (the default; the squared-norm partial sums of the stages regroup the clip coefficient) the clip norm of every step,
  the later-step losses and the parameters after the last step within ``REL`` (the norm of the difference over the norm, per tensor).

A case that sets ``tol`` compares within that relative tolerance of the tensor's scale instead (named in its docstring in
``test_pp_compile_cpu.py`` with the reason): ``pp2_dp2_aot`` has a data-parallel sum that regroups the micro-batch accumulation.

Recompiles are counted with dynamo's own counters (``torch._dynamo.utils.counters``; no environment variable). After step 0 each rank
holds one graph per compiled block class (Wan: 1), the count is flat over the next steps, no graph break is counted, and the metadata dry
run adds none (it runs the blocks eagerly). ``bwd_thread`` runs every backward (and with activation checkpointing the recompute of the
blocks) on a fresh thread: on a GPU the autograd engine runs it on a device thread whose ``contextvars`` context is empty, on CPU it
runs on the calling thread, so without this the thread-dependent state of torch's compile config is not exercised.
"""

import contextlib
import json
import os
import sys
import tempfile
import threading
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import pp_worker as pw
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

STEPS = pw.STEPS
LR, SEED, CLIP, RTOL = pw.LR, pw.SEED, pw.CLIP, pw.RTOL
REL = 1e-6  #: clip norm, later-step loss and parameters after the last step with the clip active (the regrouped clip coefficient)
#: compiled block classes in the tiny Wan: one
BLOCK_CLASSES = 1
SPAWN_TIMEOUT_S = 1800

CASES = {
    # PP x FSDP2 shard 1 (world = pp): M is a power of two, so the one-process and the pipeline run are bitwise comparable
    "pp2_aot": dict(world=2, pp=2, M=2, backend="aot_eager"),
    "pp2_inductor": dict(world=2, pp=2, M=2, backend="inductor"),
    "pp4_aot": dict(world=4, pp=4, M=4, backend="aot_eager"),
    "pp4_inductor": dict(world=4, pp=4, M=4, backend="inductor"),
    "pp2_gpipe_aot": dict(world=2, pp=2, M=2, backend="aot_eager", schedule="gpipe"),
    # no clip: nothing regroups, every loss and every parameter of every step is bitwise equal
    "pp2_noclip_aot": dict(world=2, pp=2, M=2, backend="aot_eager", noclip=True),
    # FSDP2 shard 2 per stage: the data-parallel sum regroups the accumulation, so the existing PP band (RTOL) applies
    "pp2_dp2_aot": dict(world=4, pp=2, dp_shard=2, M=2, backend="aot_eager", policy_defaults=True, tol=RTOL),
    # ``build: meta`` (the PP default under the trainer): the stage is built on meta and allocated by the last hook
    "pp2_meta_aot": dict(world=2, pp=2, M=2, backend="aot_eager", meta=True),
    # activation checkpointing with every backward on a fresh thread: no recompile
    "pp2_ac_thread_aot": dict(world=2, pp=2, M=2, backend="aot_eager", ac=True, bwd_thread=True),
    "pp2_ac_thread_inductor": dict(world=2, pp=2, M=2, backend="inductor", ac=True, bwd_thread=True),
}


# ------------------------------------------------------------------------------------------------ harness


@contextlib.contextmanager
def backward_on_a_worker_thread():
    """Every ``torch.autograd.backward`` (``Tensor.backward`` and torch's pipeline ``stage_backward`` call it) runs on a fresh thread
    (an empty ``contextvars`` context), as the autograd device thread does on a GPU."""
    orig = torch.autograd.backward

    def backward(*args, **kwargs):
        err = []

        def target():
            try:
                orig(*args, **kwargs)
            except BaseException as e:  # re-raised on the calling thread
                err.append(e)

        t = threading.Thread(target=target)
        t.start()
        t.join()
        if err:
            raise err[0]

    torch.autograd.backward = backward
    try:
        yield
    finally:
        torch.autograd.backward = orig


def run(rank, world, init_file, case, result_dir):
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
                f"[pp_compile_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            raise
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _compile_cfg(spec):
    return {"enable": True, "backend": spec["backend"], "fullgraph": True}


def _model(spec, layers=pw.LAYERS):
    """The seeded tiny Wan; ``meta=True`` cases build the stage-trimmable model on ``meta`` (the PP engine's hooks allocate it)."""
    if not spec.get("meta"):
        return pw._module(layers)
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    return PrimusWanTransformer.load(
        {"arch": dict(tm.WAN_CONFIG, num_layers=layers), "seed": 0}, torch.float32, meta=True
    )


def _reference_model(spec):
    """The module of the one-process run: for the meta case the same meta build, materialised whole."""
    model = _model(spec)
    if spec.get("meta"):
        from primus.backends.diffusion.diffusers.models import meta_build as mb

        model = mb.materialize(model, "cpu")
    return model


def _sections(spec):
    parallel = {"sharding": "zero3"}
    if spec.get("ac"):
        parallel["activation_checkpointing"] = True
    return {
        "primus_diffusion_parallel": parallel,
        "primus_diffusion_attention": {"backend": "sdpa"},
        "primus_diffusion_compile": _compile_cfg(spec),
    }


def _clip(spec):
    return None if spec.get("noclip") else CLIP


def _compiled_units(eng):
    units = [getattr(b, "_checkpoint_wrapped_module", b) for b in eng._base_model().fsdp_wrap_units()]
    return units


def _graph_state():
    from torch._dynamo.utils import counters

    return counters["stats"]["unique_graphs"], dict(counters["graph_break"])


def _fresh_dynamo():
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()


def _reference(dp, M, spec):
    """One process, the whole model with the compile hook: every dp rank's micro-batches with the generators the loop would hold."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    _fresh_dynamo()
    # a one-rank layout without a device mesh: the engine wants a layout on several ranks, and no hook wraps it (the reference stays unsharded)
    set_parallel_mesh(ParallelMesh(ParallelDims(), None))
    options.load(_sections(spec))
    eng = DiffusersEngine(
        _reference_model(spec), EngineConfig(lr=LR, max_grad_norm=_clip(spec), device="cpu")
    )
    eng.initialize()
    units = _compiled_units(eng)
    assert units and all(
        getattr(u, "_compiled_call_impl", None) is not None for u in units
    ), "compile hook did not run"
    obj = FlowMatchingObjective()
    gens = [torch.Generator().manual_seed(SEED + d) for d in range(dp)]
    ref = dict(losses=[], norms=[], grads0=None, graphs=[])
    bwd = backward_on_a_worker_thread() if spec.get("bwd_thread") else contextlib.nullcontext()
    with bwd:
        for step in range(STEPS):
            eng.optimizer_zero_grad()
            mean = 0.0
            for d in range(dp):
                for j in range(M):
                    out = eng.forward_backward_batch(
                        pw._batch(pw._index(step, j, d, M, dp)),
                        objective_loss(obj, gens[d]),
                        loss_scale=1.0 / (dp * M),
                    )
                    mean += out["loss"] / (dp * M)
            if step == 0:
                ref["grads0"] = {
                    pw._name(n): p.grad.detach().clone() for n, p in eng.module.named_parameters()
                }
            ref["norms"].append(eng.optimizer_step())
            eng.lr_scheduler_step()
            ref["losses"].append(mean)
            ref["graphs"].append(_graph_state()[0])
    ref["breaks"] = _graph_state()[1]
    ref["params"] = {pw._name(n): p.detach().clone() for n, p in eng.module.named_parameters()}
    return ref


def _pp_engine(pm, spec):
    """``PipelineEngine`` through the real build hooks, with the options of the case (and the PP policy defaults, as the trainer resolves)."""
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig
    from primus.backends.diffusion.diffusers.perf import policy

    _fresh_dynamo()
    set_parallel_mesh(pm)
    sections = _sections(spec)
    sections["primus_diffusion_pp"] = {"schedule": spec.get("schedule", "1f1b"), "stage_metadata": "static"}
    options.load(sections)
    policy.apply(policy.resolve(policy.Facts(fsdp=True, pp=spec["pp"], has_wrap_units=True), {}))
    assert options.flag("primus_diffusion_parallel.reshard_after_forward", True) is False  # the PP default
    assert (
        options.flag("primus_diffusion_compile.enable") is True
    )  # an explicit enable: the policy default stays off
    cfg = EngineConfig(lr=LR, max_grad_norm=_clip(spec), device="cpu", optimizer_impl="torch")
    eng = PipelineEngine(_model(spec), cfg)
    eng.initialize()
    return eng


def _train_pp(eng, pm, spec):
    """The loop's micro-batch protocol on the pipeline engine; the dry run's graph delta and the graph count after every step are kept."""
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    M = spec["M"]
    dry = []
    real = eng._static_metadata

    def spy(*args, **kwargs):
        before = _graph_state()[0]
        out = real(*args, **kwargs)
        dry.append(_graph_state()[0] - before)
        return out

    eng._static_metadata = spy
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    recs, graphs = [], []
    bwd = backward_on_a_worker_thread() if spec.get("bwd_thread") else contextlib.nullcontext()
    with bwd:
        for step in range(STEPS):
            recs.append(pw._one_pp_step(eng, pm, M, step, 0, obj, gen))
            graphs.append(_graph_state()[0])
    return recs, graphs, dry


# ------------------------------------------------------------------------------------------------ the comparison


class _Findings:
    """Collects what differs; ``tol=None`` means bitwise, else the relative tolerance of the tensor's scale."""

    def __init__(self, tol):
        self.tol, self.found, self.inexact = tol, [], []

    def tensor(self, a, b, what, rel=None, reported=False):
        """``a`` against ``b``: bitwise (or within ``tol``); ``rel``: a different tolerance (the clip rule), as the norm of the difference.
        ``reported``: a value that is only reported (the clip norm: the stages' squared-norm partial sums regroup, also without a clip),
        within ``rel`` and not counted among the tensors that differ."""
        if torch.equal(a, b):
            return
        if not reported:
            self.inexact.append(what)
        a, b = a.double(), b.double()
        if rel is not None:
            err = float((a - b).norm()) / max(float(b.norm()), 1e-30)
            ok = err <= rel
        elif self.tol is not None:
            err = float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30)
            ok = err <= self.tol
        else:
            err, ok = float((a - b).abs().max()), False
        if not ok:
            self.found.append((what, err))

    def scalar(self, a, b, what, rel=None, reported=False):
        self.tensor(
            torch.tensor(float(a), dtype=torch.float64),
            torch.tensor(float(b), dtype=torch.float64),
            what,
            rel,
            reported,
        )


def _case(rank, world, spec, case, result_dir):
    pp, M = spec["pp"], spec["M"]
    pm = pw._mesh_for(world, pp, spec.get("dp_shard"))
    ref = _reference(pm.dp_size, M, spec)
    if not spec.get("noclip"):
        assert ref["norms"][0] > CLIP and ref["norms"][-1] > CLIP, ref[
            "norms"
        ]  # the clip is active in every step
    # the reference itself: one graph per block class, flat, no break
    assert ref["graphs"] == [BLOCK_CLASSES] * STEPS and not ref["breaks"], (ref["graphs"], ref["breaks"])

    eng = _pp_engine(pm, spec)
    units = _compiled_units(eng)
    assert units and all(
        getattr(u, "_compiled_call_impl", None) is not None for u in units
    ), "compile hook did not run"
    recs, graphs, dry = _train_pp(eng, pm, spec)
    breaks = _graph_state()[1]

    # graphs: the metadata dry run adds none; one per block class after the first step, flat over the next ones; no graph break
    assert dry == [0], ("the dry run compiled", dry)
    assert graphs == [BLOCK_CLASSES] * STEPS, ("graphs after each step", graphs)
    assert not breaks, breaks

    tol = spec.get("tol")
    found = _Findings(tol)
    # with the clip active the later steps follow an update whose clip coefficient may differ in the last bit (rule REL); without a clip, or
    # under a case tolerance, nothing else relaxes the comparison
    clip_rule = None if (spec.get("noclip") or tol is not None) else REL
    for step, rec in enumerate(recs):
        # step 0 runs on the initial weights
        found.scalar(rec["loss"], ref["losses"][step], ("loss", step), rel=clip_rule if step else None)
        found.scalar(rec["norm"], ref["norms"][step], ("clip norm", step), rel=tol or REL, reported=True)
    grads = recs[0]["grads"]
    assert set(grads) == {pw._name(n) for n, _ in eng.module.named_parameters()}, set(grads)
    for n, g in grads.items():
        found.tensor(g, ref["grads0"][n], ("grad", n))
    nonzero = sum(float(g.abs().max()) > 0 for g in grads.values())
    assert nonzero >= len(grads) / 2, (
        "vacuous gradients",
        nonzero,
        len(grads),
    )  # the comparison is not between zeros
    allowned = [None] * world
    dist.all_gather_object(allowned, list(grads))
    assert sorted({n for o in allowned for n in o}) == sorted(
        ref["grads0"]
    ), "the stages together hold every parameter"
    for n, p in pw._own_params(eng).items():
        found.tensor(p, ref["params"][n], ("param", n), rel=clip_rule)
    assert not found.found, (case, "pipeline differs from the one-process run", found.found[:6])
    if rank == 0:
        record = dict(
            case=case,
            graphs_reference=ref["graphs"],
            graphs_pipeline=graphs,
            dry_run_graphs=dry,
            graph_breaks=breaks,
            not_bitwise=[list(map(str, w)) if isinstance(w, tuple) else [str(w)] for w in found.inexact],
            tol=spec.get("tol"),
        )
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f)
        print("PP_COMPILE_RESULT " + json.dumps(record), flush=True)


# ------------------------------------------------------------------------------------------------ driver


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on its ranks with a deadline (a deadlocked pipeline fails with ``TimeoutError``, it does not hang); the rank-0 record."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as root:
        world = CASES[case]["world"]
        ctx = mp.spawn(run, args=(world, _rendezvous_file(), case, root), nprocs=world, join=False)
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


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(CASES))
    spawn_case(ap.parse_args().case)
