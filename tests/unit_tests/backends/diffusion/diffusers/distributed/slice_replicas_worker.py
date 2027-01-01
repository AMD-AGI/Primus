###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``dp_replicas`` on CPU: the slice runner's end-of-step replicate all-reduce against a real hybrid-sharded (HSDP) pipeline.

Two runs per case (``spawn_case``, the real one first, both into one directory), compared by ``test_slice_replicas_cpu.py``:

* ``real``: a real pipeline of ``pp`` x ``R`` (replicate) x ``S`` (shard) gloo ranks, every stage an FSDP2 root over the HSDP mesh (``R``
  replicas of a shard group of ``S``), torch's own schedule class. Every call of ``dist.all_reduce`` is counted (the process group's
  ranks, elements, dtype); the ones on the replicate group are FSDP2's HSDP all-reduce of the scattered gradients, and each works in
  place on a tensor that backs the sharded ``.grad`` of the stage (the tensor shares its storage with a ``.grad``).
* ``slice``: ``S`` gloo ranks (one replica), ``SliceRunner(rank k, dp_replicas: R)`` with FSDP2 chunks over the shard group, for every
  virtual rank ``k``, two steps, next to the same runner with ``dp_replicas: 1``.

Criteria, per virtual rank ``k`` (fixed before the build):

* the end-of-step all-reduce is the arithmetic: the elements of every all-reduce are, per FSDP2 unit with a parameter that got a
  gradient, the sum over those parameters of ``ceil(dim 0 / S) * (the other dimensions)`` (the padded shard, computed here from the parameters' global shapes
  and not from FSDP2's own bookkeeping), 4 bytes each (the reduce dtype float32), and the scratch it works in is the largest of them;
* the all-reduce moves the bytes the real HSDP replicate all-reduce moves: the slice's ``dist.all_reduce`` calls, counted, are
  one per unit of ``k`` of the arithmetic's size, in each of the two steps, and equal (the sorted sizes and the total bytes) the real rank's
  calls on its replicate group, whose count is not zero; the real step's other all-reduces are torch's one-element int32 flags over the
  pipeline group;
* the slice holds no more than a real HSDP rank, which holds nothing beside the gradients: the bytes of the live tensors after a step (the
  gradients cleared) are the same at ``dp_replicas: R`` as at ``dp_replicas: 1``, and the all-reduce call itself leaves no live tensor;
* the ZBV cases shard with ``reshard_after_forward: false`` (with true, torch's input / weight split of the backward drops weight gradients
  without an error, so the runner refuses it when it is made: a slice of every virtual rank made with true at ``dp_replicas: R`` raises, naming
  the units and before any all-reduce), and for them every parameter's gradient of a slice that replays what the real rank received (``dp_replicas: 1``, the
  real rank's recorded carry and gradients) equals the real HSDP rank's, to float32 rounding (the real replicas read the same samples here, so
  the all-reduce over them leaves the gradient as it is), the same parameters have one, and the losses of the last stage equal;
* the gradients and the losses of ``dp_replicas: R`` equal those of ``dp_replicas: 1`` bit for bit, and ``dp_replicas: 1`` makes no
  all-reduce at all (and not a buffer).
"""

import dataclasses
import gc
import json
import math
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    slice_fsdp_worker as sfw,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import slice_worker as sw

SEED = 7
OFFSET = 100  #: data index offset of one data-parallel rank
CASES = {
    "wan_1f1b_r2s2": dict(model="wan", schedule="1f1b", pp=2, V=1, R=2, S=2, M=4),
    "wan_interleaved_r2s2": dict(model="wan", schedule="interleaved", pp=2, V=2, R=2, S=2, M=4),
    # ZBV: reshard_after_forward false (with true the weight half of torch's I / W split finds the sharded parameters and drops gradients),
    # and the gradients are compared with the real rank's
    "wan_zbv_r4s1": dict(model="wan", schedule="zbv", pp=2, V=2, R=4, S=1, M=4, reshard=False, vs_real=True),
    # (the Nucleus attention's ``norm_added_q.weight`` has no gradient in the real run either: the model declares it, ``grad_free_prefixes``)
    "nucleus_tc_zbv_r2s2": dict(
        model="nucleus",
        tc=True,
        schedule="zbv",
        pp=2,
        V=2,
        R=2,
        S=2,
        M=4,
        reshard=False,
        vs_real=True,
    ),
}


def world_of(case, mode):
    spec = CASES[case]
    return spec["pp"] * spec["R"] * spec["S"] if mode == "real" else spec["S"]


class _AllReduceCount:
    """Counts the calls of ``dist.all_reduce`` while active: ``(ranks of the group, elements, dtype name)`` per call. ``keep``: also holds
    the tensors (so that their storages stay alive and a storage address cannot be reused) and their storage addresses.
    """

    def __init__(self, keep=False):
        self.calls = []
        self.keep = keep
        self.tensors = []

    def __enter__(self):
        self._original = dist.all_reduce
        counter = self

        def counted(tensor, *args, **kwargs):
            group = kwargs.get("group", args[1] if len(args) > 1 else None)
            ranks = tuple(dist.get_process_group_ranks(group)) if group is not None else None
            counter.calls.append((ranks, tensor.numel(), str(tensor.dtype)))
            if counter.keep:
                counter.tensors.append(tensor)
            return counter._original(tensor, *args, **kwargs)

        dist.all_reduce = counted
        return self

    def __exit__(self, *exc):
        dist.all_reduce = self._original


def _storage(tensor):
    return (tensor.to_local() if hasattr(tensor, "to_local") else tensor).untyped_storage().data_ptr()


def _live_bytes():
    """The bytes of the distinct CPU storages that live tensors hold (the CPU has no allocator count like ``torch.cuda.memory_allocated``)."""
    gc.collect()
    storages = {}
    for obj in gc.get_objects():
        if issubclass(type(obj), torch.Tensor) and not obj.is_meta:
            try:
                storage = obj.untyped_storage()
                if storage.nbytes():
                    storages[storage.data_ptr()] = storage.nbytes()
            except (
                Exception
            ):  # a wrapper subclass (DTensor) has no storage of its own (its local tensor is counted); a freed one is invalid
                continue
    return sum(storages.values())


def _arithmetic(runner, S):
    """Per FSDP2 unit of the runner's chunks with a parameter that has a gradient (call it right after a step): ``(elements, bytes)`` of
    the padded gradient shard, from the parameters' global shapes (a unit's own parameters are the ones no nested unit owns).
    """
    from torch.distributed.fsdp import FSDPModule

    sizes = []
    for chunk in runner.chunks.values():
        units = [m for m in chunk.modules() if isinstance(m, FSDPModule)]
        for unit in units:
            nested = {id(p) for u in units if u is not unit for p in u.parameters() if _inside(unit, u)}
            own = [p for p in unit.parameters() if id(p) not in nested and p.grad is not None]
            numel = 0
            for p in own:
                rest = math.prod(p.shape[1:])
                numel += math.ceil(p.shape[0] / S) * rest
            if numel:
                sizes.append((numel, 4 * numel))
    return sizes


def _inside(outer, inner):
    return any(m is inner for m in outer.modules()) and outer is not inner


def _grads(runner):
    return {n: sfw._local(p.grad) for n, p in runner.named_parameters() if p.grad is not None}


# ------------------------------------------------------------------------------------------------ the real HSDP pipeline


def _real_mode(rank, world, spec, result_dir):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceConfig
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    spec = sfw._spec(spec)
    sw._load_options(spec)
    pm = build_mesh(resolve_dims(world, dp_replicate=spec["R"], dp_shard=spec["S"], pp=spec["pp"]), "cpu")
    set_parallel_mesh(pm)
    k = pm.pp_rank
    cfg = SliceConfig.from_mapping(
        dict(pp=spec["pp"], V=spec["V"], rank=k, schedule=spec["schedule"], microbatches=spec["M"])
    )
    rep_ranks = tuple(dist.get_process_group_ranks(pm.mesh["dp_replicate"].get_group()))
    # the storages of the sharded gradients, read where ``_real`` collects the gradients (right after the step)
    grad_storages, collect = set(), sfw._grads

    def spy(named):
        named = list(named)
        grad_storages.update(_storage(p.grad) for _, p in named if p.grad is not None)
        return collect(named)

    sfw._grads = spy
    shard = dist.get_rank(pm.mesh["dp_shard"].get_group())
    try:
        with _AllReduceCount(keep=True) as count:
            # the replicas of a shard index read the same samples (data index = the shard index), so the all-reduce over them leaves a
            # gradient as it is and the slice of one replica can be compared with it
            real = sfw._real(spec, cfg, pm, spec.get("reshard", True), shard)
    finally:
        sfw._grads = collect
    if spec.get("vs_real") and dist.get_rank(pm.mesh["dp_replicate"].get_group()) == 0:
        # what the slice of this virtual rank is compared with: the real rank's gradients and losses, and what it received
        stem = os.path.join(result_dir, f"ref_k{k}_s{shard}")
        torch.save(dict(grads=real["grads"], losses=real["losses"]), stem + ".pt")
        real["recording"].save(stem + ".rec")
    on_replicate = [(n, d) for ranks, n, d in count.calls if ranks == rep_ranks]
    # FSDP2 all-reduces the reduce-scatter output in place, and that output backs the sharded gradients: every replicate all-reduce
    # works on a tensor whose storage a ``.grad`` shares, so real HSDP holds no buffer beside the gradients
    unshared = sum(
        1
        for (ranks, _, _), t in zip(count.calls, count.tensors)
        if ranks == rep_ranks and t.untyped_storage().data_ptr() not in grad_storages
    )
    out = dict(
        rank=rank,
        k=k,
        replicate_ranks=list(rep_ranks),
        sizes=sorted(on_replicate),
        ops=len(on_replicate),
        bytes=sum(n * 4 for n, d in on_replicate),
        other_calls=len(count.calls) - len(on_replicate),
        others=[c for c in count.calls if c[0] != rep_ranks],
        dtypes=sorted({d for _, d in on_replicate}),
        unshared=unshared,
        grad_storages=len(grad_storages),
    )
    return out, []


# ------------------------------------------------------------------------------------------------ the slice


def _arm(spec, cfg, pm, group, meta, dp_replicas, S):
    """One runner (``dp_replicas`` as given), two steps with the gradients cleared in between: what it made and counted."""
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceRunner

    live_before = _live_bytes()
    model = sw._build(spec, cfg)
    cfg = dataclasses.replace(cfg, dp_replicas=dp_replicas)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg, OFFSET * pm.dp_rank)
    steps, reduce_live = [], []
    with _AllReduceCount() as count:
        runner = SliceRunner(
            cfg,
            model,
            loss_fn=sw.loss_fn,
            group=group,
            seed=SEED,
            carry_meta=meta,
            fsdp=dict(pmesh=pm, reshard_after_forward=spec.get("reshard", True)),
        )
        made = len(count.calls)
        if runner._replicate is not None:
            reduce = runner._replicate.reduce

            def measured(payload):  # the live tensors before and after the all-reduce call itself
                before = _live_bytes()
                out = reduce(payload)
                reduce_live.append(_live_bytes() - before)
                return out

            runner._replicate.reduce = measured
        for _ in range(2):
            first = len(count.calls)
            result = runner.step(arg_mbs, kwarg_mbs)
            steps.append(
                dict(
                    calls=[(n, d) for _, n, d in count.calls[first:]],
                    grads=_grads(runner),
                    losses={i: t.clone() for i, t in result.losses.items()},
                    replicate=dict(result.replicate),
                    arith=_arithmetic(runner, S),  # before the gradients are cleared
                )
            )
            for _, p in runner.named_parameters():
                p.grad = None
    held = (
        _live_bytes() - live_before
    )  # what the runner, its model and its two steps hold once the gradients are cleared
    return dict(
        runner=runner,
        steps=steps,
        calls_at_construction=made,
        held=held,
        reduce_live=reduce_live,
    )


def _against_real(spec, cfg, pm, group, result_dir, k, s):
    """The slice of virtual rank ``k`` (``dp_replicas: 1``) fed what the real HSDP rank ``(k, shard s)`` received and the samples it read:
    every parameter of the real rank has a gradient here and the other way round, equal to the real one (float32 rounding of the
    reduce-scatter and all-reduce sums at most: relative L2 error 1e-5), and the last stage's losses are equal. Returns the problems and the number of gradients compared.
    """
    from primus.backends.diffusion.diffusers.distributed.slice_runner import Recording

    stem = os.path.join(result_dir, f"ref_k{k}_s{s}")
    ref = torch.load(stem + ".pt", weights_only=True, map_location="cpu")
    model = sw._build(spec, cfg)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg, sfw.OFFSET * s)
    got = sfw._slice(
        spec,
        cfg,
        pm,
        spec.get("reshard", True),
        group,
        Recording.load(stem + ".rec"),
        (arg_mbs, kwarg_mbs, sw.loss_fn),
    )
    problems = []
    if set(got["grads"]) != set(ref["grads"]):
        problems.append(
            f"k {k}: the parameters with a gradient differ from the real rank's: {sorted(set(got['grads']) ^ set(ref['grads']))[:4]}"
        )
    bad = []
    for name, want in ref["grads"].items():
        have = got["grads"].get(name)
        if have is None:
            continue  # reported with the names above
        if have.shape != want.shape:
            bad.append((name, "shape", tuple(have.shape), tuple(want.shape)))
            continue
        err = (have.double() - want.double()).norm() / want.double().norm().clamp_min(1e-30)
        if not (err <= 1e-5 or (not want.any() and not have.any())):
            bad.append((name, float(err)))
    if bad:
        problems.append(
            f"k {k}: {len(bad)} of {len(ref['grads'])} gradients differ from the real rank's, e.g. {bad[:3]}"
        )
    nonzero = sum(int(bool((g != 0).any())) for g in ref["grads"].values())
    if not ref["grads"] or nonzero < max(1, len(ref["grads"]) // 2):
        problems.append(f"k {k}: vacuous real gradients ({nonzero} of {len(ref['grads'])} non-zero)")
    want_losses = ref["losses"]
    have_losses = [got["result"].losses[i] for i in sorted(got["result"].losses)] if want_losses else []
    if len(have_losses) != len(want_losses) or any(
        not torch.allclose(a, b, rtol=1e-5, atol=0) for a, b in zip(want_losses, have_losses)
    ):
        problems.append(f"k {k}: the last stage's losses differ from the real rank's")
    return problems, len(ref["grads"])


def _refused_with_resharding(spec, cfg, pm, group, meta, R, k):
    """A slice runner of the ZBV schedule made with ``reshard_after_forward: true`` (``dp_replicas: R``) is refused at set-up, naming the
    I / W split and the units that reshard, and nothing is all-reduced. Returns the problems."""
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceRunner

    model = sw._build(spec, cfg)
    with _AllReduceCount() as count:
        try:
            SliceRunner(
                dataclasses.replace(cfg, dp_replicas=R),
                model,
                loss_fn=sw.loss_fn,
                group=group,
                seed=SEED,
                carry_meta=meta,
                fsdp=dict(pmesh=pm, reshard_after_forward=True),
            )
        except ValueError as exc:
            message = str(exc)
        else:
            return [f"k {k}: a ZBV slice with reshard_after_forward: true was not refused at set-up"]
    problems = []
    if "splits each backward into I and W" not in message or "Units that reshard: stage" not in message:
        problems.append(f"k {k}: the refusal of ZBV with resharding is not the I / W one: {message[:200]}")
    if count.calls:
        problems.append(f"k {k}: the refused slice made {len(count.calls)} all-reduces")
    return problems


def _slice_mode(rank, world, spec, result_dir):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceConfig
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    spec = sfw._spec(spec)
    sw._load_options(spec)
    S, R = spec["S"], spec["R"]
    pm = build_mesh(resolve_dims(world, dp_shard=S, pp=1), "cpu")
    set_parallel_mesh(pm)
    one = [dist.new_group([r]) for r in range(world)]  # collective: every rank makes every group
    meta = sw._carry_meta(spec)
    problems, per_k = [], []
    for k in range(spec["pp"]):
        cfg = SliceConfig.from_mapping(
            dict(
                pp=spec["pp"],
                V=spec["V"],
                rank=k,
                schedule=spec["schedule"],
                microbatches=spec["M"],
                neighbours="synthetic",
            )
        )
        if k == 0:
            # a throwaway run: what the process allocates once on its first run (lazy global state) is not any runner's own memory
            _arm(spec, cfg, pm, one[rank], meta, 1, S)
        base = _arm(spec, cfg, pm, one[rank], meta, 1, S)
        rep = _arm(spec, cfg, pm, one[rank], meta, R, S)
        replicate = rep["runner"]._replicate
        if base["runner"]._replicate is not None or any(
            s_["calls"] or s_["replicate"] for s_ in base["steps"]
        ):
            problems.append(f"k {k}: dp_replicas: 1 made a buffer or an all-reduce")
        if base["calls_at_construction"] or rep["calls_at_construction"]:
            problems.append(f"k {k}: the construction made an all-reduce")
        for i, step in enumerate(rep["steps"]):
            arith = step["arith"]
            want_sizes = sorted((n, "torch.float32") for n, _ in arith)
            want_bytes = sum(b_ for _, b_ in arith)
            if not arith:
                problems.append(
                    f"k {k} step {i + 1}: vacuous: no FSDP2 unit with a parameter that has a gradient"
                )
            if sorted(step["calls"]) != want_sizes:
                problems.append(
                    f"k {k} step {i + 1}: all-reduce calls {sorted(step['calls'])} != arithmetic {want_sizes}"
                )
            r = step["replicate"]
            want = (want_bytes, len(arith), len(arith), max((b_ for _, b_ in arith), default=0), 0)
            got = tuple(r.get(key) for key in ("bytes", "ops", "groups", "scratch_bytes", "resident_bytes"))
            if got != want:
                problems.append(f"k {k} step {i + 1}: the result's replicate record {r} != arithmetic {want}")
            if r.get("replicas") != R:
                problems.append(f"k {k} step {i + 1}: replicas {r.get('replicas')} != {R}")
        arith = rep["steps"][-1]["arith"]
        want_sizes = sorted((n, "torch.float32") for n, _ in arith)
        want_bytes = sum(b_ for _, b_ in arith)
        if rep["steps"][0]["arith"] != arith:
            problems.append(f"k {k}: the units with a gradient changed between the steps")
        # no resident buffer: the object keeps no tensor, the all-reduce call leaves no live tensor, and once the gradients are cleared the
        # runner at dp_replicas R holds the bytes of the runner at 1 (a real HSDP rank holds nothing beside the gradients)
        kept = [
            n
            for n, v in vars(replicate).items()
            if isinstance(v, torch.Tensor)
            or (isinstance(v, (list, tuple)) and any(isinstance(x, torch.Tensor) for x in v))
        ]
        if kept:
            problems.append(f"k {k}: the replicate object keeps {kept}")
        if rep["reduce_live"] != [0, 0]:
            problems.append(f"k {k}: the all-reduce call left live tensors: {rep['reduce_live']} bytes")
        if rep["held"] != base["held"] or base["held"] <= 0:
            problems.append(
                f"k {k}: live tensor bytes after the steps: dp_replicas {R} holds {rep['held']}, dp_replicas 1 holds {base['held']}"
            )
        for i, (a, b) in enumerate(zip(base["steps"], rep["steps"])):
            if set(a["grads"]) != set(b["grads"]):
                problems.append(f"k {k} step {i + 1}: gradient names differ from dp_replicas: 1")
            unequal = [n for n, g in a["grads"].items() if n in b["grads"] and not sw._same(g, b["grads"][n])]
            if unequal:
                problems.append(
                    f"k {k} step {i + 1}: {len(unequal)} gradients differ from dp_replicas: 1, e.g. {unequal[:2]}"
                )
            if sorted(a["losses"]) != sorted(b["losses"]) or any(
                not sw._same(a["losses"][j], b["losses"][j]) for j in a["losses"]
            ):
                problems.append(f"k {k} step {i + 1}: losses differ from dp_replicas: 1")
            nonzero = sum(int(bool((g != 0).any())) for g in a["grads"].values())
            if not a["grads"] or nonzero < max(1, len(a["grads"]) // 2):
                problems.append(
                    f"k {k} step {i + 1}: vacuous gradients ({nonzero} of {len(a['grads'])} non-zero)"
                )
        compared = None
        if spec.get("vs_real"):
            found, compared = _against_real(spec, cfg, pm, one[rank], result_dir, k, rank)
            problems.extend(found)
        resharding_refused = None
        if spec["schedule"] == "zbv":
            found = _refused_with_resharding(spec, cfg, pm, one[rank], meta, R, k)
            problems.extend(found)
            resharding_refused = not found
        # the trainable parameters of the rank's chunks, and the ones of them that got no gradient
        trainable = [
            n for c in rep["runner"].chunks.values() for n, p in c.named_model_parameters() if p.requires_grad
        ]
        chunk_params = len(trainable)
        without_grad = sorted(set(trainable) - set(rep["steps"][-1]["grads"]))
        per_k.append(
            dict(
                rank=rank,
                k=k,
                params=chunk_params,
                compared_with_real=compared,
                resharding_refused=resharding_refused,
                without_grad=without_grad,
                with_grad=len(rep["steps"][-1]["grads"]),
                arith_sizes=want_sizes,
                arith_ops=len(arith),
                arith_bytes=want_bytes,
                scratch_bytes=[s_["replicate"].get("scratch_bytes") for s_ in rep["steps"]],
                resident_bytes=[s_["replicate"].get("resident_bytes") for s_ in rep["steps"]],
                held=[rep["held"], base["held"]],
                reduce_live=rep["reduce_live"],
                counted_ops=[len(s["calls"]) for s in rep["steps"]],
                counted_bytes=[sum(n * 4 for n, _ in s["calls"]) for s in rep["steps"]],
                counted_sizes=sorted(rep["steps"][0]["calls"]),
                seconds=[s["replicate"].get("seconds") for s in rep["steps"]],
            )
        )
    return dict(rank=rank, per_k=per_k), problems


# ------------------------------------------------------------------------------------------------ driver


def run(rank, world, init_file, mode, case, result_dir):
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        try:
            body = _real_mode if mode == "real" else _slice_mode
            out, problems = body(rank, world, dict(CASES[case]), result_dir)
            out["problems"] = problems
            with open(os.path.join(result_dir, f"{mode}_{rank}.json"), "w") as f:
                json.dump(out, f, indent=1, default=str)
            print(f"[slice_replicas_worker] {mode} {json.dumps(out, default=str)}", flush=True)
            if problems:
                raise AssertionError(f"rank {rank}: {problems}")
        except BaseException:
            import traceback

            print(
                f"[slice_replicas_worker] {mode} rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)  # fail fast: peers must not wait in a collective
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


def spawn_case(mode, case, result_dir, timeout_s=1200):
    import torch.multiprocessing as mp

    world = world_of(case, mode)
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), mode, case, result_dir), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"dp_replicas case {case!r} ({mode}) did not finish in {timeout_s} s")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


def load(result_dir, mode):
    out = []
    for name in sorted(os.listdir(result_dir)):
        if name.startswith(mode + "_") and name.endswith(".json"):
            with open(os.path.join(result_dir, name)) as f:
                out.append(json.load(f))
    return out
