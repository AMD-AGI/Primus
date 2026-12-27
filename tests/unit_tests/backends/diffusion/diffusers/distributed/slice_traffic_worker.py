###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``neighbours: traffic`` on CPU: the slice runner with real point-to-point traffic between the two ranks of a pair (gloo).

* ``real_*`` cases: a real pipeline of ``pp`` gloo ranks (torch's own schedule class over a ``PipelineRecorder``, which logs every
  send and receive the stage makes: its dtype, shape and count per action) and, for every virtual rank ``k``, the slice with
  ``neighbours: traffic`` on a pair of two ranks (pairs ``(0, 1)``, ``(2, 3)`` of the world: both ranks of a pair play the same ``k``).
  Criteria, per ``k`` and per rank:

  * the messages the slice sent and received per action (``SliceResult.p2p``) equal the real rank ``k``'s recorded ones: the same
    actions, the same number of tensors, the same dtypes and shapes (so the same bytes);
  * the bytes the rank moved are the real rank's: the pair rank 0 sends what the real rank sends and receives what it receives, the
    pair rank 1 plays the other side, so the two directions are swapped;
  * the parameter gradients, the losses, the token-choice statistics and the action order are bitwise equal to ``synthetic`` with the
    same seed (the traffic carries no numerics);
  * the traffic is not vacuous: tensors were moved.
* ``unit_pair`` (world 2, plain tensors): the exchange itself. The data crosses the pair in the direction of each message (the real role's
  sends arrive at the other rank, the other rank's sends at the real role), a missing gradient is not sent, the two ranks' logs are equal,
  the bytes moved are mirrored, and ``finish`` waits for the sends and starts a new log.
* ``sweep_*`` cases (world 2, no real pipeline): for ``p`` in {2, 4}, M in {8, 16, 32}, interleaved, ZBV and 1f1b, every virtual rank
  runs one step with traffic without a deadlock (the test times out otherwise), and its messages are the ones of torch's lowered
  action list for that rank (``SEND_F`` / ``RECV_F`` / ``SEND_B`` / ``RECV_B``), each with the carry's tensors.
"""

import json
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import slice_worker as sw

SEED = 7


def _real_case(model, schedule, pp, V, M, tc=False):
    spec = dict(model=model, schedule=schedule, M=M, layers=pp * V, pp=pp, V=V, world=pp)
    if tc:
        spec["tc"] = True
    return spec


def _sweep_case(schedule, pp, M):
    V = 1 if schedule == "1f1b" else 2
    return dict(model="wan", schedule=schedule, M=M, layers=pp * V, pp=pp, V=V, world=2, sweep=True)


CASES = {
    "unit_pair": dict(world=2, unit=True),
    "real_wan_interleaved_p4": _real_case("wan", "interleaved", 4, 2, 8),
    "real_wan_zbv_p4": _real_case("wan", "zbv", 4, 2, 8),
    "real_wan_1f1b_p4": _real_case("wan", "1f1b", 4, 1, 8),
    "real_wan_1f1b_p2": _real_case("wan", "1f1b", 2, 1, 4),
    "real_wan_zbv_p2": _real_case("wan", "zbv", 2, 2, 8),
    "real_nucleus_tc_zbv_p4": _real_case("nucleus", "zbv", 4, 2, 8, tc=True),
}
for _schedule in ("interleaved", "zbv", "1f1b"):
    for _pp in (2, 4):
        for _M in (8, 16, 32):
            CASES[f"sweep_{_schedule}_p{_pp}_m{_M}"] = _sweep_case(_schedule, _pp, _M)


def _real(spec, cfg):
    """The real pipeline step of this rank with the recorder attached (torch's schedule class for ``cfg.schedule``)."""
    from torch.distributed.pipelining import (
        PipelineStage,
        Schedule1F1B,
        ScheduleInterleaved1F1B,
        ScheduleZBVZeroBubble,
    )

    from primus.backends.diffusion.diffusers.distributed.slice_runner import (
        PipelineRecorder,
        stage_chunks,
    )

    model = sw._build(spec, cfg)
    chunks = stage_chunks(model, cfg)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    static = sw._static_metadata(spec, cfg, chunks, arg_mbs, kwarg_mbs)
    stages = [PipelineStage(c, c.stage, cfg.n_stages, torch.device("cpu"), **static[c.stage]) for c in chunks]
    recorder = PipelineRecorder(cfg.pp, cfg.V, cfg.rank, cfg.schedule, cfg.microbatches).attach(stages)
    if cfg.schedule == "1f1b":
        sched = Schedule1F1B(stages[0], cfg.microbatches, loss_fn=sw.loss_fn, scale_grads=True)
    else:
        cls = ScheduleInterleaved1F1B if cfg.schedule == "interleaved" else ScheduleZBVZeroBubble
        sched = cls(stages, cfg.microbatches, loss_fn=sw.loss_fn, scale_grads=True)
    sched.step(
        arg_mbs=arg_mbs,
        kwarg_mbs=kwarg_mbs,
        target_mbs=[torch.tensor(i) for i in range(cfg.microbatches)],
        losses=[],
    )
    return dict(p2p=dict(recorder.p2p), trace=list(recorder.trace))


def _expected_from_torch(schedule, pp, V, M, k, meta):
    """The messages torch's lowered action list of rank ``k`` has (one per ``SEND_*`` / ``RECV_*`` action), each with the carry's tensors."""
    from primus.backends.diffusion.diffusers.distributed import slice_runner as sr

    names = {
        "SEND_F": ("send", "F"),
        "RECV_F": ("recv", "F"),
        "SEND_B": ("send", "B"),
        "RECV_B": ("recv", "B"),
    }
    sig = tuple((dtype, tuple(shape)) for shape, dtype in meta)
    out = {}
    for a in sr._comm_lists(schedule, pp, V, M)[k]:
        kind = a.computation_type.value
        if kind in names:
            out[(names[kind][0], names[kind][1], a.stage_index, a.microbatch_index)] = sig
    return out


def _compare(spec, rank, k, tr, syn, real_log, problems):
    sl, ref = tr["result"], syn["result"]
    got = sl.p2p
    from primus.backends.diffusion.diffusers.distributed.slice_runner import p2p_bytes

    if real_log is not None:
        if got != real_log:
            missing = sorted(set(real_log) - set(got))[:3]
            extra = sorted(set(got) - set(real_log))[:3]
            differ = [x for x in real_log if x in got and got[x] != real_log[x]][:3]
            problems.append(
                f"k {k}: the slice's messages differ from the real pipeline's: missing {missing} extra {extra} differ {differ}"
            )
        moved = tr["runner"].neighbours.moved
        want = p2p_bytes(real_log)
        flip = {"send": "recv", "recv": "send"}
        mirror = rank % 2 == 1
        for direction in ("send", "recv"):
            real_dir = flip[direction] if mirror else direction
            if moved[direction] != want[real_dir]:
                problems.append(
                    f"k {k}: moved {direction} {moved[direction]} != real {real_dir} {want[real_dir]}"
                )
        if want["send"][0] == 0 and want["recv"][0] == 0:
            problems.append(f"k {k}: vacuous: the real rank sends and receives nothing")
    if list(sl.trace) != list(ref.trace):
        problems.append(f"k {k}: action order differs from synthetic")
    if set(tr["grads"]) != set(syn["grads"]):
        problems.append(f"k {k}: gradient names differ from synthetic")
    unequal = [n for n, g in syn["grads"].items() if n in tr["grads"] and not sw._same(g, tr["grads"][n])]
    if unequal:
        problems.append(f"k {k}: {len(unequal)} gradients differ from synthetic, e.g. {unequal[:2]}")
    if sorted(sl.losses) != sorted(ref.losses) or any(
        not sw._same(sl.losses[i], ref.losses[i]) for i in ref.losses
    ):
        problems.append(f"k {k}: losses differ from synthetic")
    for n, (load, aux) in syn["stats"].items():
        tload, taux = tr["stats"][n]
        for a, b in ((load, tload), (aux, taux)):
            if (a is None) != (b is None) or (a is not None and not sw._same(a, b)):
                problems.append(f"k {k}: gate statistics differ from synthetic at {n}")
    nonzero = sum(int(bool((g != 0).any())) for g in syn["grads"].values())
    if not syn["grads"] or nonzero < max(1, len(syn["grads"]) // 2):
        problems.append(f"k {k}: vacuous gradients ({nonzero} of {len(syn['grads'])} non-zero)")


def _case(rank, world, spec, result_dir):
    from primus.backends.diffusion.diffusers.distributed.slice_runner import SliceConfig

    sw._load_options(spec)
    pp, V, M = spec["pp"], spec["V"], spec["M"]
    one = [dist.new_group([r]) for r in range(world)]  # collective: every rank makes every group
    pairs = [dist.new_group([a, a + 1]) for a in range(0, world, 2)]
    pair = pairs[rank // 2]
    base = dict(pp=pp, V=V, rank=rank, schedule=spec["schedule"], microbatches=M)
    meta = sw._carry_meta(spec)
    real_logs = [None] * pp
    if not spec.get("sweep"):
        real = _real(spec, SliceConfig.from_mapping(base))
        gathered = [None] * world
        dist.all_gather_object(gathered, real["p2p"])
        real_logs = gathered
        dist.barrier()
    problems, summary = [], []
    for k in range(pp):
        cfg_k = dict(base, rank=k)
        syn_cfg = SliceConfig.from_mapping(dict(cfg_k, neighbours="synthetic"))
        tr_cfg = SliceConfig.from_mapping(dict(cfg_k, neighbours="traffic"))
        syn, _ = sw._slice(spec, syn_cfg, one[rank], seed=SEED, carry_meta=meta)
        t0 = time.perf_counter()
        tr, _ = sw._slice(spec, tr_cfg, one[rank], seed=SEED, carry_meta=meta, traffic_group=pair)
        took = time.perf_counter() - t0
        if spec.get("sweep"):
            want = _expected_from_torch(spec["schedule"], pp, V, M, k, meta)
            if tr["result"].p2p != want:
                problems.append(
                    f"k {k}: messages differ from torch's lowered list: missing {sorted(set(want) - set(tr['result'].p2p))[:3]}, "
                    f"extra {sorted(set(tr['result'].p2p) - set(want))[:3]}"
                )
            if not want:
                problems.append(f"k {k}: torch's list has no messages (vacuous)")
            _compare(spec, rank, k, tr, syn, None, problems)
        else:
            _compare(spec, rank, k, tr, syn, real_logs[k], problems)
        summary.append(dict(k=k, messages=len(tr["result"].p2p), seconds=round(took, 3)))
    out = dict(rank=rank, case=spec, summary=summary, problems=problems)
    with open(os.path.join(result_dir, f"result_{rank}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"[slice_traffic_worker] {json.dumps(out, default=str)}", flush=True)
    if problems:
        raise AssertionError(f"rank {rank}: {problems}")


def _unit_case(rank, world, result_dir):
    from primus.backends.diffusion.diffusers.distributed import slice_runner as sr

    pair = dist.new_group([0, 1])
    meta = [((2, 3), torch.float32), ((4,), torch.int64)]
    nb = sr.TrafficNeighbours(meta, seed=3, device="cpu", group=pair)
    syn = sr.SyntheticNeighbours(meta, seed=3)
    assert nb.mirror == (rank == 1)
    received = []
    original = dist.irecv

    def spy(buf, *args, **kwargs):
        work = original(buf, *args, **kwargs)
        received.append(buf)
        return work

    dist.irecv = spy

    def values(of_rank):
        """What rank ``of_rank`` sends at the send points: different on the two ranks so that the direction shows."""
        outs = (torch.full((2, 3), 10.0 + 1000 * of_rank), torch.arange(4) + 1000 * of_rank)
        grads = (torch.full((2, 3), -5.0 - 1000 * of_rank), None)
        return outs, grads

    outs, grads = values(rank)
    try:
        c1 = nb.recv_forward(1, 0)  # event A: a receive of the real role
        nb.send_forward(1, 0, outs)
        assert not received[2:], "a send is queued, not posted, until post_sends"
        nb.post_sends()  # event B: a send of the real role
        nb.send_backward(1, 0, grads)
        nb.post_sends()  # event C: a send of the real role with a missing gradient
        c2 = nb.recv_backward(1, 0)  # event D: a receive of the real role
        log = nb.finish()
    finally:
        dist.irecv = original
    problems = []
    f = syn.recv_forward(1, 0)
    b = syn.recv_backward(1, 0)
    if not all(torch.equal(x, y) for x, y in zip(c1 + c2, f + b)):
        problems.append("the carry is not the synthetic one")
    sig2 = tuple((d, tuple(sh)) for sh, d in meta)
    want_log = {
        ("recv", "F", 1, 0): sig2,
        ("send", "F", 1, 0): sig2,
        ("send", "B", 1, 0): ((torch.float32, (2, 3)),),
        ("recv", "B", 1, 0): sig2,
    }
    if log != want_log or nb.log != {}:
        problems.append(f"log {log} (after finish {nb.log})")
    sent_by_real, sent_by_real_grads = values(0)
    if (
        rank == 0
    ):  # the real role: receives at A and D (what the other rank sends: its synthetic carry), sends at B and C
        want = list(f) + list(b)
        if len(received) != 4 or not all(torch.equal(x, y) for x, y in zip(received, want)):
            problems.append("rank 0 did not receive the other rank's carry at A and D")
        if nb.moved != {"send": [3, 24 + 32 + 24], "recv": [4, 2 * (24 + 32)]}:
            problems.append(f"rank 0 moved {nb.moved}")
    else:  # the other side: receives the real role's sends at B and C, sends its carry at A and D
        want = [sent_by_real[0], sent_by_real[1], sent_by_real_grads[0]]
        if len(received) != 3 or not all(torch.equal(x, y) for x, y in zip(received, want)):
            problems.append("rank 1 did not receive the real role's sends at B and C")
        if nb.moved != {"send": [4, 2 * (24 + 32)], "recv": [3, 24 + 32 + 24]}:
            problems.append(f"rank 1 moved {nb.moved}")
    if sr.p2p_bytes(log) != {"send": [3, 24 + 32 + 24], "recv": [4, 2 * (24 + 32)]}:
        problems.append(f"p2p_bytes {sr.p2p_bytes(log)}")
    with open(os.path.join(result_dir, f"result_{rank}.json"), "w") as fh:
        json.dump(dict(rank=rank, problems=problems), fh)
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
            if CASES[case].get("unit"):
                _unit_case(rank, world, result_dir)
            else:
                _case(rank, world, CASES[case], result_dir)
        except BaseException:
            import traceback

            print(
                f"[slice_traffic_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)  # fail fast: the peer must not wait in p2p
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


def spawn_case(case, result_dir, timeout_s=600):
    import torch.multiprocessing as mp

    world = CASES[case]["world"]
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), case, result_dir), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"traffic case {case!r} did not finish in {timeout_s} s (a deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
