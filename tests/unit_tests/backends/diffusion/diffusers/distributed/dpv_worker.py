###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Zero-bubble V (``schedule: zbv``) and DualPipeV (``schedule: dualpipev``, ``overlap: sequential`` and ``threaded``) against the
one-chunk 1F1B engine, on gloo / CPU / fp32: tiny Wan and tiny token-choice or expert-choice Nucleus with expert parallelism, FSDP2
ZeRO-3 over a shard group of 2, activation checkpointing off, ``expert_backend: loop``.

Each case builds a pipeline mesh and runs the same seeded model, data and noise in the same processes once per variant: ``v1`` (the engine
of one stage per rank with ``schedule: 1f1b``), ``zbv``, ``seq`` (DualPipeV, torch's sequential ``OVERLAP_F_B``), ``thr`` (DualPipeV
with the threaded callback, whose expert-parallel all-to-alls are asynchronous and waited for at the next hook point) and ``thrz`` (``thr``
with the deferred completion of every asynchronous collective: its result is poison until its ``wait()``). Every variant runs ``STEPS`` AdamW steps with the clip active (the ``noclip`` cases run none). The pass rule,
line by line:

1. the executed actions of every rank equal torch's lowered list for the schedule: the action sequence torch dispatched (FSDP actions
   included) and, per action, the stage calls made (``forward_one_chunk`` / ``backward_one_chunk`` / ``backward_weight_one_chunk`` of the
   expected stage and micro-batch; the two sub-actions of an ``OVERLAP_F_B`` as a set, they run on two threads in the threaded variant);
   and each stage's weight gradients land in micro-batch order (from the action list, so a torch change fails loudly); and no send's
   payload changes between the send and its wait (the transport may read it at any time in between; this check wraps torch's
   ``_PendingSendTracker``, which torch 2.15 introduced, so on an older torch it does not run and the rest of the line still does; on torch 2.15
   or later a missing tracker fails the run with the torch version, it never skips the check);
2. every parameter of every chunk of every rank has a ``.grad`` after every step in every variant (``v1`` included; a missing one is a
   failure, not a difference of name sets) unless no forward of the plain model reaches it, and the non-empty gradient shards of step 0
   are non-zero; and against ``v1``: the loss of step 0, the micro-batch losses, every parameter-gradient shard of step 0, the token-choice loads, the
   aux values and the selection bias after every step are **bitwise** equal; the clip norm, the later-step losses and the parameters
   after the last step are within ``REL`` (the two layouts group each rank's squared-norm partial sums differently);
3. ``thr`` and ``thrz`` against ``seq``: everything above, of every step, plus the clip norms and the parameters, bitwise (same layout,
   same grouping); ``zbv`` against ``seq`` is reported and not part of the pass rule. The asynchronous all-to-alls are
   judged by these lines, plus ``_overlap_findings``: ``zbv`` and ``seq`` (no coordinator) issue no collective with ``async_op`` and record
   none in flight; ``thr`` and ``thrz`` issue every all-to-all (count exchange included) with ``async_op``, and per thread every
   in-flight record is followed by exactly one hook point and then by the wait for it. ``thrz`` shows that no tensor is read before its
   wait (a read sees the poison, so the run could not equal ``seq``);
4. the forced interleave (``*_force`` cases): ``PATTERNS`` seeded patterns of test-only delays at random hook points of either thread
   (injected by the worker's own hook wrappers, ``_Instrument``), each EP rank logs its expert-parallel collectives (op, shapes, splits, thread, phase). PASS iff the logs
   of the EP peers agree (the same ops, phases and threads in the same order, equal shapes for the equal-split ops, and the split
   sizes of every all-to-all match between peers: what a rank sends to a peer is what the peer receives from it) and equal the
   undelayed threaded run's log of the same rank, every value is bitwise equal to ``seq`` (also in ``LAZY_PATTERNS`` + 1 runs with
   the deferred completion: undelayed and with the first delay patterns), nothing hangs (the spawn deadline), the log
   shows the threads alternating at every MoE pair (per coordinated ``OVERLAP_F_B`` action at least ``4 m`` runs of one thread, ``m`` the
   coordinated layers: a run is a stretch of collectives of one thread) and the autocast state inside every forward sub-action is the schedule thread's (the cases run under bf16
   autocast, so the state is not the default one);
5. the refused configurations (``*_reshard_*`` cases, the engine's refusal of resharded chunks switched off by ``_refusal_off``):
   ``reshard_after_forward: true`` and ``reshard_root_after_forward: true`` leave the stage's parameters sharded when torch's I / W split
   reads them, so the weight half runs on sharded parameters. The case passes iff the gradient comparison against ``v1`` FAILS for
   sequential DualPipeV, where the presence check of line 2 passes (every parameter has a ``.grad``, a wrong one): the comparison is
   what catches the problem.

6. the ``*_compile_*`` cases run every variant, the one-chunk reference included, with ``primus_diffusion_compile`` (each run starts from a
   fresh dynamo state; ``compile`` names the backend, ``primus_test_counting_aot`` is ``aot_eager`` with a counting backward compiler) and
   add: the same lines 1 to 3 between compiled runs (the V schedules build the deferred-weight-gradient stage under compile, so every backward
   is one full backward and a compiled block's backward node runs once); each rank holds the same number of dynamo graphs in every variant,
   flat over the steps (Wan: one per rank; Nucleus: the MoE blocks' two graphs around the eager layer, plus the dense block on pipeline
   rank 0), the metadata dry run adds none, and the graph breaks are the disabled MoE layer alone; no 2x: with the counting backend each
   compiled backward graph runs ``blocks x M`` times per step in every variant (torch's input / weight split would run it twice); the
   threaded variants' first step is sequential (no ``OVERLAP_F_B`` callback in step 0, one per overlapped action afterwards), and ``thr``
   equals ``seq`` bitwise at every step.

The result is one ``DPV_RESULT`` JSON line (rank 0) and the process exit code (an unmet condition raises).
"""

import contextlib
import json
import os
import random
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew
from tests.unit_tests.backends.diffusion.diffusers.distributed import (
    pp_compile_worker as pcw,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import pp_worker as pw
from tests.unit_tests.backends.diffusion.diffusers.distributed import vpp_worker as vw

STEPS = 3
LR = vw.LR
SEED = vw.SEED
REL = vw.REL  #: clip norm, later-step losses and final parameters against the one-chunk run
PATTERNS = 20  #: seeded delay patterns of the forced-interleave cases
LAZY_PATTERNS = (
    4  #: of them, the first delay patterns once more with the deferred completion of every collective
)
SPAWN_TIMEOUT_S = 1500
TOP_K, AUX, BIAS = vw.TOP_K, vw.AUX, vw.BIAS

#: variant -> (schedule, virtual_stages, overlap)
VARIANTS = {
    "v1": ("1f1b", 1, None),
    "zbv": ("zbv", 2, None),
    "seq": ("dualpipev", 2, "sequential"),
    "thr": ("dualpipev", 2, "threaded"),
    "thrz": (
        "dualpipev",
        2,
        "threaded",
    ),  # ``thr`` with deferred completion of every asynchronous collective (see _DeferredWork)
}

CASES = {
    # tiny Wan, FSDP shard 2: pp 2 (world 4) and pp 4 (world 8); M = 2 pp and 8
    "wan_pp2_m4": dict(model="wan", world=4, pp=2, M=4),
    "wan_pp2_m8": dict(model="wan", world=4, pp=2, M=8),
    "wan_pp4_m8": dict(model="wan", world=8, pp=4, M=8, layers=8),
    "wan_pp2_noclip": dict(model="wan", world=4, pp=2, M=8, noclip=True),
    # token choice with a MoE block on every stage and no clip: steps 1 and 2 are bitwise too (the clip regroup is the only difference)
    "nuc_tc_pp2_noclip": dict(
        model="nucleus", world=4, pp=2, ep=2, M=8, layers=8, router="token_choice", noclip=True
    ),
    # ZBV takes every micro-batch count (DualPipeV needs 2 pp): fewer micro-batches than 2 pp, ``v1`` and ``zbv`` only
    "wan_pp2_zbv_m2": dict(model="wan", world=4, pp=2, M=2, zbv_only=True),
    # test-only, the refused configurations (the engine's refusal is switched off in the worker): FSDP2 reshards the parameters after the
    # forward, which torch's input / weight backward split does not expect (it reads the stage's parameters before FSDP2 re-gathers
    # them). ``refused``: ``v1`` against ``zbv`` and sequential DualPipeV; ``units``: ``reshard_after_forward: true``, ``root``: only
    # ``reshard_root_after_forward: true``
    "wan_pp2_reshard_units": dict(model="wan", world=4, pp=2, M=4, reshard="units", refused=True),
    "wan_pp2_reshard_root": dict(model="wan", world=4, pp=2, M=4, reshard="root", refused=True),
    # tiny Nucleus, EP 2 inside the shard group of 2. 8 blocks: block 0 is dense, a MoE block on every one of the 4 stages (2 blocks each)
    "nuc_tc_pp2_m4": dict(model="nucleus", world=4, pp=2, ep=2, M=4, layers=8, router="token_choice"),
    "nuc_tc_pp2_m8": dict(model="nucleus", world=4, pp=2, ep=2, M=8, layers=8, router="token_choice"),
    "nuc_ec_pp2_m4": dict(model="nucleus", world=4, pp=2, ep=2, M=4, layers=8, router="expert_choice"),
    "nuc_ec_pp2_m8": dict(model="nucleus", world=4, pp=2, ep=2, M=8, layers=8, router="expert_choice"),
    # 4 blocks: stage 0 is the dense block alone (a dense-only stage: rank 0's overlapped pairs have nothing to coordinate)
    "nuc_tc_pp2_dense": dict(model="nucleus", world=4, pp=2, ep=2, M=8, router="token_choice"),
    "nuc_ec_pp2_dense": dict(model="nucleus", world=4, pp=2, ep=2, M=8, router="expert_choice"),
    # forced interleave: bf16 autocast, ``seq`` then the undelayed ``thr`` then PATTERNS delay patterns of ``thr``
    "nuc_tc_pp2_force": dict(
        model="nucleus", world=4, pp=2, ep=2, M=8, layers=8, router="token_choice", force=True
    ),
    "nuc_ec_pp2_force": dict(
        model="nucleus", world=4, pp=2, ep=2, M=8, layers=8, router="expert_choice", force=True
    ),
    # the deferred expert weight gradients: ``expert_backend: grouped_mm`` (a stand-in of Turbo's grouped_gemm with its wgrad_sink contract, fake_turbo_wgrad) in every
    # variant, ``defer_wgrad: true`` in the V variants (zbv, sequential and threaded DualPipeV), the one-chunk 1F1B without deferral as the
    # reference, bf16 autocast (the grouped GEMM takes bf16): the expert gradients are computed in the W step
    "nuc_tc_pp2_defer": dict(
        model="nucleus", world=4, pp=2, ep=2, M=4, layers=8, router="token_choice", defer=True
    ),
    # per-block compile in every variant (the one-chunk reference too): the V schedules build the deferred-weight-gradient stage, and the
    # first step of the threaded DualPipeV runs sequentially (every compile on the schedule thread)
    "wan_pp2_m4_compile_aot": dict(model="wan", world=4, pp=2, M=4, compile="aot_eager"),
    "wan_pp2_m4_compile_inductor": dict(model="wan", world=4, pp=2, M=4, compile="inductor"),
    "wan_pp4_m8_compile_aot": dict(model="wan", world=8, pp=4, M=8, layers=8, compile="aot_eager"),
    # the counting backward compiler: each compiled backward graph runs blocks x M times per step in every variant
    "wan_pp2_m4_compile_count": dict(
        model="wan", world=4, pp=2, M=4, compile="primus_test_counting_aot", count_bw=True
    ),
    "nuc_tc_pp2_m4_compile_aot": dict(
        model="nucleus", world=4, pp=2, ep=2, M=4, layers=8, router="token_choice", compile="aot_eager"
    ),
    "nuc_ec_pp2_m4_compile_aot": dict(
        model="nucleus", world=4, pp=2, ep=2, M=4, layers=8, router="expert_choice", compile="aot_eager"
    ),
    "nuc_tc_pp2_m4_compile_inductor": dict(
        model="nucleus", world=4, pp=2, ep=2, M=4, layers=8, router="token_choice", compile="inductor"
    ),
    # the deferred expert weight gradients under compile: the grouped GEMM and its sink stay in the eager MoE layer, pushed == ran
    "nuc_tc_pp2_defer_compile_aot": dict(
        model="nucleus",
        world=4,
        pp=2,
        ep=2,
        M=4,
        layers=8,
        router="token_choice",
        defer=True,
        compile="primus_test_counting_aot",
        count_bw=True,
    ),
    # forced interleave of the two threads with compile: 5 seeded delay patterns (and 2 with the deferred completion), bf16 autocast
    "nuc_tc_pp2_force_compile": dict(
        model="nucleus",
        world=4,
        pp=2,
        ep=2,
        M=8,
        layers=8,
        router="token_choice",
        force=True,
        compile="aot_eager",
        patterns=5,
        lazy=2,
    ),
}
_DEVICE = "cpu"
_BACKWARD = None  # the backward thread's name (set in run)


# ------------------------------------------------------------------------------------------------ harness


def run(rank, world, init_file, case, result_dir, device="cpu"):
    # one intra-op thread: with the default count the threaded and the sequential run differ in the last bits
    # (CPU reduction order), and the test compares them bitwise
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        if CASES[case].get("defer"):
            from tests.unit_tests.backends.diffusion.diffusers.distributed import (
                fake_turbo_wgrad,
            )

            fake_turbo_wgrad.install_permanently()  # Turbo does not import on the CPU: the stand-in is where the wrapper imports it from
        try:
            _case(rank, world, CASES[case], case, result_dir)
        except BaseException:
            import traceback

            print(
                f"[dpv_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _load_options(spec, mode):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    schedule, virtual, overlap = VARIANTS[mode]
    pp, ep = spec["pp"], spec.get("ep", 1)
    pp_opts = {"schedule": schedule, "stage_metadata": "static"}
    if virtual > 1:
        pp_opts["virtual_stages"] = virtual
    if overlap is not None:
        pp_opts["overlap"] = overlap
    # the one-chunk reference computes the weight gradients where autograd does
    if spec.get("defer") and mode != "v1":
        pp_opts["defer_wgrad"] = True
    parallel = {"sharding": "zero3"}
    if spec.get("reshard") == "units":  # test-only: an explicit true, which the policy leaves alone
        parallel["reshard_after_forward"] = True
    elif spec.get("reshard") == "root":
        parallel["reshard_root_after_forward"] = True
    sections = {
        "primus_diffusion_parallel": parallel,
        "primus_diffusion_attention": {"backend": "sdpa"},
        "primus_diffusion_pp": pp_opts,
    }
    if spec.get("compile"):
        # Wan: an explicit fullgraph true (a graph break raises); Nucleus: unset, the MoE mode takes false
        sections["primus_diffusion_compile"] = {
            "enable": True,
            "backend": spec["compile"],
            **({"fullgraph": True} if spec["model"] == "wan" else {}),
        }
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
                    "expert_backend": "grouped_mm" if spec.get("defer") else "loop",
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


class _DeferredWork:
    """Test-only stand-in for the ``Work`` of an ``async_op=True`` collective whose result is **not there until ``wait()``**: the
    exchange itself has been done (synchronously, into ``stage``, so every rank keeps issuing in the same order), ``output`` holds a
    poison value (NaN, or -7 for an integer tensor) and ``wait()`` copies the result in. A tensor that is read before its wait is
    read as poison, so it cannot be bitwise equal to the sequential run: this is the check that no tensor is read before its wait.
    """

    def __init__(self, output, stage):
        self.output, self.stage, self.done = output, stage, False
        output.fill_(float("nan") if output.is_floating_point() else -7)

    def wait(self, *args, **kwargs):
        if not self.done:
            self.output.copy_(self.stage)
            self.done = True
        return True


def _tracker_expected() -> bool:
    """Whether this torch has ``_PendingSendTracker`` (introduced by torch 2.15; the release tuple, so ``2.15.0a0`` counts)."""
    from packaging.version import Version

    return Version(torch.__version__).release >= (2, 15)


class _Instrument:
    """Test-only instrumentation of one variant: the actions torch dispatches and the stage calls each makes (per rank, per step), the EP
    collectives with the thread that issued them, the coordinator's enable / overlap boundaries, and the autocast state of every
    forward. ``perturb`` is an optional ``(role, hook, index) -> None`` delay function: the hook wrappers below call it, while an action
    is coordinated, before the barrier of every hook of either thread (``index`` the ordinal of the hook on its thread in the action).
    """

    def __init__(self, perturb=None, lazy=False):
        import torch.distributed.pipelining.schedules as sched
        from torch.distributed.pipelining import stage as stage_mod

        from primus.backends.diffusion.diffusers.distributed import pp_overlap

        self.sched, self.stage_cls, self.po, self.coord = (
            sched,
            stage_mod._PipelineStageBase,
            pp_overlap,
            pp_overlap.COORDINATOR,
        )
        self.steps, self.log, self.autocast = [], [], []
        #: the schedule step (0-based) of every ``OVERLAP_F_B`` callback call: with compile the first step runs the pairs sequentially
        self.callback_steps = []
        #: per thread, in program order: ``(thread id, "H", hook)`` a hook point returned (its barrier passed), ``(id, "I", n)`` an
        #: asynchronous collective was recorded as in flight, ``(id, "W", n)`` the thread waited for its ``n`` in-flight collectives
        self.trace = []
        self.phase = {"forward": None, "backward": None}
        self._lock = threading.Lock()
        self._perturb = perturb
        self._seen = {"forward": 0, "backward": 0}  #: hooks passed per thread role since the last ``enable``
        self._lazy = lazy  #: every asynchronous collective completes at its ``wait()`` (``_DeferredWork``)
        self._saved = {}
        #: ``(step, send)`` of every send whose payload changed between the send and its wait; the payloads as sent, per send
        self.payload_writes, self._sent = [], {}

    # -- thread role
    @staticmethod
    def role():
        return "backward" if threading.current_thread().name == _BACKWARD else "forward"

    def new_step(self):
        self.steps.append([])

    def _emit(self, entry):
        with self._lock:
            self.log.append(entry)

    def _trace(self, kind, detail):
        with self._lock:
            self.trace.append((threading.get_ident(), kind, detail))

    def __enter__(self):
        sched, cls, po, coord = self.sched, self.stage_cls, self.po, self.coord
        # torch 2.15 added the tracker; on an older torch the payload check does not run, from 2.15 on a missing tracker
        # (renamed or moved) is a failure: a check that skips itself on the torch it is meant for would pass for nothing
        tracker = getattr(sched, "_PendingSendTracker", None)
        if tracker is None and _tracker_expected():
            raise RuntimeError(
                f"torch {torch.__version__} has no torch.distributed.pipelining.schedules._PendingSendTracker, which torch 2.15 "
                "introduced and the payload check of this worker wraps: update the worker to the tracker's new name or place"
            )
        self._saved = dict(
            name=sched._get_profiler_function_name,
            fwd=cls.forward_one_chunk,
            bwd=cls.backward_one_chunk,
            wgt=cls.backward_weight_one_chunk,
            a2a=dist.all_to_all_single,
            cb=po.overlap_callback,
            enable=coord.enable,
            fwd_hook=coord.forward_hook,
            bwd_hook=coord.backward_hook,
            submit=coord.submit,
            wait_pending=coord.wait_pending,
            send=getattr(tracker, "register", None),
            send_wait=getattr(tracker, "wait", None),
        )
        me, saved = self, self._saved

        def traced_name(action):
            me.steps[-1].append([repr(action), []])
            return saved["name"](action)

        def record(kind, stage, mb):
            with me._lock:
                if me.steps and me.steps[-1]:
                    me.steps[-1][-1][1].append((kind, stage, mb))
                if kind == "F":
                    me.autocast.append(
                        (
                            me.role(),
                            bool(torch.is_autocast_enabled("cpu")),
                            str(torch.get_autocast_dtype("cpu")),
                        )
                    )

        def forward_one_chunk(stage, fwd_chunk_id, *args, **kwargs):
            record("F", stage.stage_index, fwd_chunk_id)
            return saved["fwd"](stage, fwd_chunk_id, *args, **kwargs)

        def backward_one_chunk(stage, bwd_chunk_id, *args, **kwargs):
            full = kwargs.get("full_backward", args[1] if len(args) > 1 else True)
            record("B" if full else "I", stage.stage_index, bwd_chunk_id)
            return saved["bwd"](stage, bwd_chunk_id, *args, **kwargs)

        def backward_weight_one_chunk(stage, bwd_chunk_id, *args, **kwargs):
            record("W", stage.stage_index, bwd_chunk_id)
            return saved["wgt"](stage, bwd_chunk_id, *args, **kwargs)

        cls.forward_one_chunk = forward_one_chunk
        cls.backward_one_chunk = backward_one_chunk
        cls.backward_weight_one_chunk = backward_weight_one_chunk
        sched._get_profiler_function_name = traced_name

        def send(tracker, key, ops, *args, **kwargs):
            with me._lock:
                me._sent[(id(tracker), key)] = [op.tensor.detach().clone() for op in ops]
            return saved["send"](tracker, key, ops, *args, **kwargs)

        def same_bits(a, b):  # bitwise, so a payload with a NaN equals its own copy
            return torch.equal(a.detach().reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))

        def send_wait(tracker, key):
            pending = tracker._pending.get(key)
            with me._lock:
                sent = me._sent.pop((id(tracker), key), None)
                if pending is not None and sent is not None:
                    if not all(same_bits(op.tensor, t) for op, t in zip(pending.ops, sent)):
                        me.payload_writes.append(
                            (len(me.steps) - 1, "%s %s %s" % (key[0].name, key[1], key[2]))
                        )
            return saved["send_wait"](tracker, key)

        if tracker is not None:
            tracker.register = send
            tracker.wait = send_wait

        def a2a(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
            me._emit(
                (
                    "a2a",
                    tuple(input.shape),
                    tuple(output.shape),
                    tuple(input_split_sizes or ()),
                    tuple(output_split_sizes or ()),
                    me.role(),
                    me.phase[me.role()],
                    bool(async_op),
                    bool(coord.installed),
                )
            )
            if async_op and me._lazy:
                stage = torch.empty_like(output)
                saved["a2a"](
                    stage,
                    input,
                    output_split_sizes=output_split_sizes,
                    input_split_sizes=input_split_sizes,
                    group=group,
                    async_op=False,
                )
                return _DeferredWork(output, stage)
            return saved["a2a"](
                output,
                input,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=group,
                async_op=async_op,
            )

        dist.all_to_all_single = a2a

        def callback(action, ctx):
            me.callback_steps.append(len(me.steps) - 1)
            me._emit(("begin", repr(action)))
            me.phase = {"forward": None, "backward": None}
            try:
                return saved["cb"](action, ctx)
            finally:
                me._emit(("end", repr(action)))

        po.overlap_callback = callback

        def enable(num_layers):
            me._emit(("enable", int(num_layers)))
            me._seen = {"forward": 0, "backward": 0}
            return saved["enable"](num_layers)

        coord.enable = enable

        # the phase of a collective is the last hook its thread passed, whether or not the coordinator is enabled at that moment
        # (a thread's hooks and collectives are in program order; the coordinator's own seam is called only while it coordinates, and
        # the end of the coordination of an unbalanced pair is a race against the other thread's next hook)
        def forward_hook(hook):
            me.phase[me.role()] = hook
            me._delay("forward", hook)
            try:
                return saved["fwd_hook"](hook)
            finally:
                me._trace("H", hook)

        def backward_hook(hook):
            me.phase[me.role()] = hook
            me._delay("backward", hook)
            try:
                return saved["bwd_hook"](hook)
            finally:
                me._trace("H", hook)

        def submit(work, *keep):
            saved["submit"](work, *keep)
            me._trace("I", len(coord.pending()))

        def wait_pending():
            n = len(coord.pending())
            saved["wait_pending"]()
            if n:
                me._trace("W", n)

        coord.forward_hook = forward_hook
        coord.backward_hook = backward_hook
        coord.submit = submit
        coord.wait_pending = wait_pending
        return self

    def _delay(self, role, hook):
        """The seeded delay of the hook ``hook`` of thread ``role``, before its barrier (only while an action is coordinated)."""
        if self._perturb is None or not self.coord.enabled:
            return
        with self._lock:
            index = self._seen[role]
            self._seen[role] = index + 1
        self._perturb(role, hook, index)

    def __exit__(self, *exc):
        sched, cls, po, coord, saved = self.sched, self.stage_cls, self.po, self.coord, self._saved
        sched._get_profiler_function_name = saved["name"]
        cls.forward_one_chunk, cls.backward_one_chunk, cls.backward_weight_one_chunk = (
            saved["fwd"],
            saved["bwd"],
            saved["wgt"],
        )
        dist.all_to_all_single = saved["a2a"]
        po.overlap_callback = saved["cb"]
        tracker = getattr(sched, "_PendingSendTracker", None)
        if tracker is not None:
            tracker.register, tracker.wait = saved["send"], saved["send_wait"]
        for name in ("enable", "forward_hook", "backward_hook", "submit", "wait_pending"):
            coord.__dict__.pop(name, None)


def _delay_pattern(index, rank):
    """The ``index``-th seeded delay pattern of global rank ``rank``: ``perturb(role, hook, i)`` sleeps at random hook points. The
    patterns differ by which thread is slowed (the forward thread, the backward thread, both, a heavy tail) and by the seed, which
    includes the rank, so the EP peers see different relative speed."""
    rngs = {
        r: random.Random(index * 7919 + rank * 104729 + (13 if r == "forward" else 29))
        for r in ("forward", "backward")
    }
    kind = index % 4

    def perturb(role, hook, i):
        rng = rngs[role]
        slow = {0: role == "forward", 1: role == "backward", 2: True, 3: True}[kind]
        if slow and rng.random() < 0.6:
            delay = rng.random() * (0.05 if kind == 3 and rng.random() < 0.2 else 0.012)
            time.sleep(delay)

    return perturb


def _coverage(eng, stage):
    """After a step: per chunk of this rank ``(stage, parameters with a ``.grad``, parameters, parameters whose gradient shard is not
    all zero, parameters whose gradient shard is not empty)``. The one-chunk engine has one group (``stage``, its pipeline rank).
    """
    from primus.backends.diffusion.diffusers.distributed.slice_engine import CHUNKS_ATTR

    chunks = getattr(eng.module, CHUNKS_ATTR, None)
    groups = (
        [(c.stage, list(c.parameters())) for c in chunks]
        if chunks
        else [(stage, list(eng.module.parameters()))]
    )
    names = {id(p): vw._name(n) for n, p in eng.module.named_parameters()}
    out = []
    for st, params in groups:
        grads = [vw._local(p.grad) for p in params if p.grad is not None]
        filled = [g for g in grads if g.numel()]
        lacking = [
            f"{names.get(id(p), '?')}{'' if p.requires_grad else ' (requires_grad False)'}"
            for p in params
            if p.grad is None
        ]
        out.append(
            (
                st,
                len(grads),
                len(params),
                sum(1 for g in filled if float(g.abs().max()) > 0),
                len(filled),
                lacking,
            )
        )
    return out


def _unused_parameters(spec, pm):
    """Names of the parameters no forward of the model reaches: ``.grad`` is ``None`` after a plain, unpipelined forward and backward
    of the same model on the first micro-batch (the diffusers Nucleus attention builds a ``norm_added_q`` that its processor never
    applies). No engine can give such a parameter a gradient; every other parameter must have one."""
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    module = vw._module(spec)
    batch = vw._batch(spec, pw._index(0, 0, 0, spec["M"], pm.dp_size))
    result = FlowMatchingObjective().compute_loss(
        module, batch, generator=torch.Generator().manual_seed(SEED)
    )
    result.loss.backward()
    return {vw._name(n) for n, p in module.named_parameters() if p.grad is None}


def _coverage_findings(label, recs, unused):
    """Every parameter of every chunk of every rank has a ``.grad`` after every step unless it is one no forward reaches (a missing
    one is a failure, whatever the other run did), and at step 0 every non-empty gradient shard is non-zero (the tiny models have no
    zero-initialised weight)."""
    found = []
    for rank, r in enumerate(recs):
        for step, groups in enumerate(r["coverage"]):
            for st, with_grad, total, nonzero, filled, lacking in groups:
                names = {x.split(" ")[0] for x in lacking}
                if with_grad + len(lacking) != total or not names <= unused:
                    found.append(
                        (
                            "grad_missing",
                            f"{label} rank {rank} step {step} stage {st}: {with_grad}/{total} parameters have a .grad, "
                            f"lacking {sorted(names - unused)[:6]}",
                            1.0,
                        )
                    )
                elif step == 0 and nonzero != filled:
                    found.append(
                        (
                            "grad_zero",
                            f"{label} rank {rank} step 0 stage {st}: {nonzero}/{filled} non-empty gradient shards are non-zero",
                            1.0,
                        )
                    )
    return found


def _coverage_stats(recs):
    """``[[stage, parameters with a grad, parameters, parameters no forward reaches]]`` per rank, from step 0 (the table's evidence)."""
    return [[[st, wg, tot, len(lack)] for st, wg, tot, _, _, lack in r["coverage"][0]] for r in recs]


_BW_RUNS = [0]  #: executions of a compiled backward graph in this process (the counting backend)
_BW_LOCK = threading.Lock()  #: the schedule thread and the backward thread both run backward graphs


def _register_counting_backend():
    """Test-only dynamo backend ``primus_test_counting_aot``: ``aot_eager`` whose backward compiler counts every execution of a compiled
    backward graph (``_BW_RUNS``)."""
    from torch._dynamo.backends.common import aot_autograd
    from torch._dynamo.backends.registry import list_backends, register_backend

    if "primus_test_counting_aot" in list_backends(None):
        return  # once per process (a backend name registers once)

    def bw_compiler(gm, example_inputs):
        fn = gm.forward

        def run(*args):
            with _BW_LOCK:
                _BW_RUNS[0] += 1
            return fn(*args)

        return run

    register_backend(
        compiler_fn=aot_autograd(fw_compiler=lambda gm, example_inputs: gm.forward, bw_compiler=bw_compiler),
        name="primus_test_counting_aot",
    )


def _arm(spec, pm, mode, instrument=None, autocast=False):
    """One run: the engine of ``mode`` (a ``VARIANTS`` key), ``STEPS`` steps. Returns this rank's record."""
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
        if spec.get("count_bw"):
            _register_counting_backend()
    set_parallel_mesh(pm)
    _load_options(spec, mode)
    cls = engine_class(PpConfig.from_options())
    eng = cls(
        vw._module(spec),
        EngineConfig(
            lr=LR,
            max_grad_norm=vw._clip(spec),
            device=_DEVICE,
            optimizer_impl="torch",
            autocast_dtype=torch.bfloat16 if autocast else None,
        ),
    )
    eng.initialize()
    dry = []
    if compiled:
        units = pcw._compiled_units(eng)
        assert units and all(
            getattr(u, "_compiled_call_impl", None) is not None for u in units
        ), "the compile hook did not run"
        name = "_static_chunk_metadata" if VARIANTS[mode][1] > 1 else "_static_metadata"
        real_meta = getattr(eng, name)

        def spy(*args, **kwargs):  # the graph delta of the metadata dry run
            before = pcw._graph_state()[0]
            out = real_meta(*args, **kwargs)
            dry.append(pcw._graph_state()[0] - before)
            return out

        setattr(eng, name, spy)
    M, dp = spec["M"], pm.dp_size
    tc = spec["model"] == "nucleus" and spec["router"] == "token_choice"
    gates = vw._gates(eng.module) if tc else {}
    cb = TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, grad_accum=M, sync_free=False)
    if tc:
        cb.on_train_begin(trainer)
    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    stage_rank = dist.get_rank() % pm.dims.stage_size
    holds_loss = pm.pp_rank == eng._loss_pp_rank(pm)
    rec = dict(loss=[], norm=[], micro=[], grads=[], loads=[], bias=[], aux=[], coverage=[], mode=mode)
    rec.update(pp_rank=pm.pp_rank, graphs=[], breaks=[], bw=[], dry=dry)
    for step in range(STEPS):
        bw_before = _BW_RUNS[0]
        if tc:
            cb.on_step_begin(trainer, step)
        eng.optimizer_zero_grad()
        total = 0.0
        for j in range(M):
            if instrument is not None and j == M - 1:
                instrument.new_step()  # the M-th call runs the schedule
            out = eng.forward_backward_batch(
                vw._batch(spec, pw._index(step, j, pm.dp_rank, M, dp)),
                objective_loss(obj, gen),
                loss_scale=1.0 / M,
            )
            total += out["loss"] / M
        rec["coverage"].append(_coverage(eng, pm.pp_rank))
        rec["grads"].append(
            {
                (vw._name(n), stage_rank): vw._local(p.grad)
                for n, p in eng.module.named_parameters()
                if p.grad is not None
            }
        )
        rec["micro"].append([float(eng._unscaled[i]) for i in range(M)] if holds_loss else None)
        if tc:  # the aux statistics of the step's micro-batches, before the callback takes (clears) them
            rec["aux"].append(
                {
                    (n, stage_rank): (
                        None if g._aux_sum is None else g._aux_sum.detach().clone(),
                        g._aux_n,
                        None if g.last_aux_loss is None else g.last_aux_loss.detach().clone(),
                    )
                    for n, g in gates.items()
                }
            )
        rec["norm"].append(eng.optimizer_step())
        eng.lr_scheduler_step()
        if tc:
            cb.on_optimizer_step(trainer, step + 1)
            cb.on_step_end(trainer, step + 1, {})
            rec["loads"].append({(n, stage_rank): cb.last_loads[i].clone() for i, n in enumerate(gates)})
            rec["bias"].append(
                {(n, stage_rank): g.e_score_correction_bias.detach().clone() for n, g in gates.items()}
            )
        rec["loss"].append(total)
        if compiled:
            state = pcw._graph_state()
            rec["graphs"].append(state[0])
            rec["breaks"].append(dict(state[1]))
            rec["bw"].append(_BW_RUNS[0] - bw_before)
    rec["params"] = {(vw._name(n), stage_rank): vw._local(p) for n, p in eng.module.named_parameters()}
    stores = getattr(eng, "_wgrad_stores", None)
    rec["wgrad"] = (
        None
        if stores is None
        else [(st.label, st.pushed, st.ran, st.discarded, dict(st.checks)) for st in stores]
    )
    if instrument is not None:
        sch = eng._schedule
        rec["steps"] = instrument.steps
        rec["payload_writes"] = list(instrument.payload_writes)
        rec["expected"] = [repr(a) for a in sch.pipeline_order_with_comms[pm.pp_rank]]
        rec["a2a"] = list(instrument.log)
        rec["trace"] = list(instrument.trace)
        rec["autocast"] = list(instrument.autocast)
        rec["schedule_class"] = type(sch).__name__
        rec["threaded_registered"] = bool(sch._comp_type_to_function_map)
        rec["callback_steps"] = list(instrument.callback_steps)
    return rec


# ------------------------------------------------------------------------------------------------ the pass rule


def _action_calls(action):
    """From a torch ``_Action``: its compute calls."""
    from torch.distributed.pipelining.schedules import OVERLAP_F_B

    subs = action.sub_actions if action.computation_type == OVERLAP_F_B else (action,)
    kinds = {"FORWARD": "F", "FULL_BACKWARD": "B", "BACKWARD_INPUT": "I", "BACKWARD_WEIGHT": "W"}
    out = []
    for a in subs:
        kind = kinds.get(a.computation_type.name)
        if kind is not None:
            out.append((kind, a.stage_index, a.microbatch_index))
    return out


def dw_order_violations(calls_in_order):
    """Stages whose weight gradients (the full backward ``B`` and the weight half ``W``) do not land in micro-batch order, from a
    flat list of ``(kind, stage, microbatch)``; ``{}`` when each stage's dW sequence is the micro-batches in increasing order.
    """
    seq = {}
    for kind, stage, mb in calls_in_order:
        if kind in ("B", "W"):
            seq.setdefault(stage, []).append(mb)
    return {s: o for s, o in seq.items() if o != sorted(o) or len(set(o)) != len(o)}


def _actions_findings(v, spec, M, rank_pp):
    """Pass line 1 for one rank's record ``v`` (a variant with the instrument): the dispatched actions and the calls per action."""
    from torch.distributed.pipelining.schedules import _Action

    found = []
    expected_text = v["expected"]
    actions = [_Action.from_str(t) for t in expected_text]
    if len(v["steps"]) != STEPS:
        found.append(("actions", f"{len(v['steps'])} steps recorded", 0.0))
    for si, step in enumerate(v["steps"]):
        if [a for a, _ in step] != expected_text:
            found.append(("actions", f"step {si}: dispatched != lowered list", 0.0))
            continue
        for (text, calls), action in zip(step, actions):
            want = sorted(_action_calls(action))
            if sorted(tuple(c) for c in calls) != want:
                found.append(
                    ("actions", f"step {si}: {text} made {sorted(map(tuple, calls))}, expected {want}", 0.0)
                )
                break
    flat = [c for a in actions for c in _action_calls(a)]
    bad = dw_order_violations(flat)
    if bad:
        found.append(("dw_order", f"lowered list: {bad}", 0.0))
    if v["payload_writes"]:
        found.append(
            ("payload", f"written while the send was in flight (step, send): {v['payload_writes'][:3]}", 0.0)
        )
    return found


def _equal(a, b):
    return a.shape == b.shape and torch.equal(a, b)


def _bitwise_dicts(d1, d2):
    return set(d1) == set(d2) and all(_equal(d1[k], d2[k]) for k in d1)


def _aux_equal(a1, a2):
    if set(a1) != set(a2):
        return False
    for k in a1:
        (s1, n1, l1), (s2, n2, l2) = a1[k], a2[k]
        if n1 != n2 or (s1 is None) != (s2 is None) or (l1 is None) != (l2 is None):
            return False
        if s1 is not None and not _equal(s1, s2):
            return False
        if l1 is not None and not _equal(l1, l2):
            return False
    return True


def _aux_rel(a1, a2):
    """Largest relative difference of the aux statistics of two steps (``inf`` when the counts or the gates differ)."""
    if set(a1) != set(a2):
        return float("inf")
    worst = 0.0
    for k in a1:
        (s1, n1, l1), (s2, n2, l2) = a1[k], a2[k]
        if n1 != n2 or (s1 is None) != (s2 is None) or (l1 is None) != (l2 is None):
            return float("inf")
        for x, y in ((s1, s2), (l1, l2)):
            if x is not None:
                worst = max(worst, vw._rel(y, x))
    return worst


def _merge_steps(recs, key):
    """Per step, the union over ranks of the per-rank dicts ``rec[key][step]``."""
    out = []
    for step in range(len(recs[0][key])):
        d = {}
        for r in recs:
            d.update(r[key][step])
        out.append(d)
    return out


def _micro(recs):
    """Per step, the micro-batch losses of the ranks that hold the loss (one list per data-parallel rank, in rank order)."""
    return [
        [r["micro"][step] for r in recs if r["micro"][step] is not None]
        for step in range(len(recs[0]["micro"]))
    ]


def _compare(a, b, tc, noclip, strict):
    """The findings of variant ``b`` against reference variant ``a`` (each: every rank's record). ``strict``: everything bitwise (``thr`` against
    ``seq``); otherwise the pass line 2 against the one-chunk run. Returns ``(found, stats)``."""
    found, stats = [], {}
    for name, recs in (("a", a), ("b", b)):
        for key in ("loss", "norm"):
            if any(r[key] != recs[0][key] for r in recs):
                found.append(("rank_disagreement", f"{name} {key}", 0.0))
    la, lb = a[0]["loss"], b[0]["loss"]
    stats["loss_bitwise"] = [x == y for x, y in zip(la, lb)]
    stats["loss_rel"] = [abs(y - x) / max(abs(x), 1e-30) for x, y in zip(la, lb)]
    stats["norm_bitwise"] = [x == y for x, y in zip(a[0]["norm"], b[0]["norm"])]
    stats["norm_rel"] = [abs(y - x) / max(abs(x), 1e-30) for x, y in zip(a[0]["norm"], b[0]["norm"])]
    ma, mb = _micro(a), _micro(b)
    stats["micro_bitwise"] = [bool(x) and x == y for x, y in zip(ma, mb)]
    ga, gb = _merge_steps(a, "grads"), _merge_steps(b, "grads")
    steps = range(STEPS) if strict else range(1)
    stats["grad_shards"] = len(ga[0])
    stats["grad_bitwise"] = [_bitwise_dicts(ga[s], gb[s]) for s in range(STEPS)]
    filled = [t for t in ga[0].values() if t.numel()]
    stats["grad_nonzero_fraction"] = sum(float(t.abs().max()) > 0 for t in filled) / max(1, len(filled))
    for s in steps:
        if not stats["micro_bitwise"][s]:
            found.append(("micro_loss", f"step {s}", 0.0))
        if not stats["grad_bitwise"][s]:
            bad = [k for k in ga[s] if k in gb[s] and not _equal(ga[s][k], gb[s][k])]
            found.append(
                (
                    "grad",
                    f"step {s}: {len(bad)} shards (+{len(set(ga[s]) ^ set(gb[s]))} names) first {bad[:1]}",
                    1.0,
                )
            )
    if not (len(ga[0]) > 0 and stats["grad_nonzero_fraction"] >= 0.5):
        found.append(("vacuous", "gradients", stats["grad_nonzero_fraction"]))
    pa, pb = vw._merge(a, "params"), vw._merge(b, "params")
    stats["params_bitwise"] = _bitwise_dicts(pa, pb)
    stats["param_rel_l2_max"] = max((vw._rel_l2(pb[k], pa[k]) for k in pa if k in pb), default=float("inf"))
    if set(pa) != set(pb):
        found.append(("params", "names", 1.0))
    if strict:
        if not all(stats["loss_bitwise"]):
            found.append(("loss", "bitwise, every step", max(stats["loss_rel"])))
        if not all(stats["norm_bitwise"]):
            found.append(("norm", "bitwise, every step", max(stats["norm_rel"])))
        if not stats["params_bitwise"]:
            found.append(("params", "bitwise", stats["param_rel_l2_max"]))
    else:
        if not stats["loss_bitwise"][0]:
            found.append(("loss", "step 0 bitwise", stats["loss_rel"][0]))
        for s in range(1, STEPS):
            if stats["loss_rel"][s] > REL:
                found.append(("loss", f"step {s}", stats["loss_rel"][s]))
        for s, rel in enumerate(stats["norm_rel"]):
            if rel > REL:
                found.append(("norm", f"step {s}", rel))
        if stats["param_rel_l2_max"] > REL:
            found.append(("params", "after the last step", stats["param_rel_l2_max"]))
        if noclip:  # nothing regroups a sum: every loss and parameter is bitwise
            if not all(stats["loss_bitwise"]) or not stats["params_bitwise"]:
                found.append(("noclip", "loss / params not bitwise", max(stats["loss_rel"])))
    if tc:
        for key, label in (("loads", "loads"), ("bias", "bias")):
            ka, kb = _merge_steps(a, key), _merge_steps(b, key)
            for s in range(STEPS):
                if not _bitwise_dicts(ka[s], kb[s]):
                    found.append((label, f"step {s}", 0.0))
        aa, ab = _merge_steps(a, "aux"), _merge_steps(b, "aux")
        stats["aux_bitwise"] = [_aux_equal(aa[s], ab[s]) for s in range(STEPS)]
        stats["aux_rel"] = [_aux_rel(aa[s], ab[s]) for s in range(STEPS)]
        for s in range(STEPS):
            # the aux values are continuous outputs of the model: bitwise where the parameters are (step 0, or the same layout), and within REL
            # of the one-chunk run later (the clip regrouping moves the parameters by ~1e-7)
            if (strict or s == 0) and not stats["aux_bitwise"][s]:
                found.append(("aux", f"step {s}", stats["aux_rel"][s]))
            elif stats["aux_rel"][s] > REL:
                found.append(("aux", f"step {s}", stats["aux_rel"][s]))
        stats["gates"] = len({k[0] for k in ka[0]})
    return found, stats


# ------------------------------------------------------------------------------------------------ EP collective logs


def _ep_peers(recs, pm_dims):
    """``{pp_rank: [records of the ranks of that stage, in shard order]}`` (the EP peers of a stage: its ranks)."""
    out = {}
    stage = pm_dims.stage_size
    for rank, r in enumerate(recs):
        out.setdefault(rank // stage, []).append(r)
    return out


def _a2a_entries(rec):
    return [e for e in rec["a2a"] if e[0] == "a2a"]


def _log_findings(recs, pm_dims):
    """Pass line 4 on one variant's logs: the EP peers' logs agree (see the module docstring)."""
    found = []
    for pp_rank, peers in _ep_peers(recs, pm_dims).items():
        logs = [_a2a_entries(r) for r in peers]
        if len({len(x) for x in logs}) != 1:
            found.append(("ep_log", f"pp rank {pp_rank}: lengths {[len(x) for x in logs]}", 0.0))
            continue
        n = len(peers)
        for i, entries in enumerate(zip(*logs)):
            ops = {(e[5], e[6]) for e in entries}  # thread and phase
            if len(ops) != 1:
                found.append(
                    ("ep_log", f"pp rank {pp_rank}: collective {i} differs in thread / phase {ops}", 0.0)
                )
                break
            equal_split = all(not e[3] and not e[4] for e in entries)
            if equal_split:
                if len({(e[1], e[2]) for e in entries}) != 1:
                    found.append(
                        ("ep_log", f"pp rank {pp_rank}: collective {i} equal-split shapes differ", 0.0)
                    )
                    break
            else:
                # what peer r sends to peer j is what peer j receives from r
                if any(entries[r][3][j] != entries[j][4][r] for r in range(n) for j in range(n)):
                    found.append(
                        (
                            "ep_log",
                            f"pp rank {pp_rank}: collective {i} split sizes do not match between peers",
                            0.0,
                        )
                    )
                    break
    return found


def _alternation(rec):
    """Per coordinated ``OVERLAP_F_B`` action of one rank: ``(layers m, runs of one thread, expected 4 m)``; the actions with
    ``m == 0`` are returned with their (zero) runs."""
    out, i, log = [], 0, rec["a2a"]
    while i < len(log):
        if log[i][0] == "begin":
            m, roles, i = 0, [], i + 1
            while log[i][0] != "end":
                if log[i][0] == "enable":
                    m = log[i][1]
                elif log[i][0] == "a2a":
                    roles.append(log[i][5])
                i += 1
            runs = sum(1 for k, r in enumerate(roles) if k == 0 or r != roles[k - 1])
            out.append((m, runs))
        i += 1
    return out


def _alternation_findings(recs):
    found, coordinated = [], 0
    for rank, r in enumerate(recs):
        for m, runs in _alternation(r):
            if m > 0:
                coordinated += 1
                if (
                    runs < 4 * m
                ):  # an unbalanced pair adds runs of the stage that has more layers after the coordination ended
                    found.append(
                        (
                            "alternation",
                            f"rank {rank}: m {m}, {runs} runs of one thread, expected at least {4 * m}",
                            0.0,
                        )
                    )
    if coordinated == 0:
        found.append(("vacuous", "no coordinated OVERLAP_F_B action in the log", 0.0))
    return found


def _autocast_findings(rec, expect_on):
    found = []
    states = rec["autocast"]
    if not states:
        return [("vacuous", "no forward recorded", 0.0)]
    want = (True, str(torch.bfloat16)) if expect_on else (False, str(torch.float32))
    bad = [s for s in states if s[0] != "forward" or (s[1], s[2]) != want]
    if bad:
        found.append(
            (
                "autocast",
                f"{len(bad)} forward sub-actions off the schedule thread / autocast state, e.g. {bad[0]}",
                0.0,
            )
        )
    return found


def _overlap_findings(rec, expect_async, ep):
    """The asynchronous all-to-alls of one run on one rank.

    Without the coordinator (``expect_async`` false: ``zbv``, ``seq``) the default path is unchanged: no collective was issued with
    ``async_op`` and none was recorded as in flight. Under the coordinator (``thr``, ``thrz``, the forced patterns): every all-to-all
    issued while the coordinator is installed (the schedule step; the static-metadata dry run before it is not), the count exchange
    included, was issued with ``async_op``, and none issued outside it; and per thread every in-flight record is followed by exactly one hook
    point that returned (its barrier passed) and then by the wait for it, so each wait sits after the next hook, never before it and
    never later than it. With ``ep`` the run must have recorded some (not vacuous). ``thrz`` adds that no tensor is read before its
    wait (a read would see the poison of ``_DeferredWork``: the run would differ from ``seq``)."""
    found = []
    entries = _a2a_entries(rec)
    flags = [e[7] for e in entries]
    kinds = [k for _, k, _ in rec["trace"]]
    if not expect_async:
        if any(flags):
            found.append(
                (
                    "async_default",
                    f"{sum(flags)} of {len(flags)} collectives async without the coordinator",
                    0.0,
                )
            )
        if "I" in kinds or "W" in kinds:
            found.append(("async_default", "an in-flight record without the coordinator", 0.0))
        return found
    # the static-metadata dry run is a forward outside the installed step: it keeps the synchronous path
    bad = [e for e in entries if e[7] != e[8]]
    if bad:
        found.append(
            (
                "async_mismatch",
                f"{len(bad)} of {len(entries)} collectives whose async_op differs from the coordinator being installed, e.g. {bad[0]}",
                0.0,
            )
        )
    by_thread = {}
    for tid, kind, detail in rec["trace"]:
        by_thread.setdefault(tid, []).append((kind, detail))
    issued = waited = 0
    for events in by_thread.values():
        for i, (kind, detail) in enumerate(events):
            after = events[i + 1 : i + 3]
            if kind == "I":
                issued += 1
                if detail != 1 or [k for k, _ in after] != ["H", "W"] or after[1][1] != 1:
                    found.append(
                        (
                            "wait_placement",
                            f"an in-flight record without one hook and its wait: {events[i : i + 3]}",
                            0.0,
                        )
                    )
                    break
            elif kind == "W":
                waited += 1
                if i < 2 or events[i - 1][0] != "H" or events[i - 2][0] != "I":
                    found.append(
                        (
                            "wait_placement",
                            f"a wait not directly after a hook after a record: {events[max(0, i - 2) : i + 1]}",
                            0.0,
                        )
                    )
                    break
    if issued != waited:
        found.append(("wait_placement", f"{issued} in-flight records, {waited} waits", 0.0))
    if ep and not (issued and any(e[8] for e in entries)):
        found.append(("vacuous", "no asynchronous all-to-all recorded", 0.0))
    return found


# ------------------------------------------------------------------------------------------------ the cases


def _modes(spec):
    """The variants of a case. With compile the zero-bubble V runs only with ``defer`` (setup refuses it without), and the
    deferred-completion variant is left to the forced-interleave case."""
    if not spec.get("compile"):
        return ("v1", "zbv", "seq", "thr", "thrz")
    return ("v1", "zbv", "seq", "thr") if spec.get("defer") else ("v1", "seq", "thr")


def _bw_per_micro_batch(spec, pp_rank):
    """Compiled backward graphs one micro-batch runs through on a rank (the counting backend): a Wan block is one graph; a tiny Nucleus
    MoE block is two (before and after the eager layer), the dense block 0 (on pipeline rank 0) one."""
    per_rank = spec.get("layers", pw.LAYERS) // spec["pp"]
    if spec["model"] == "wan":
        return per_rank
    return 2 * per_rank - (1 if pp_rank == 0 else 0)


def _compile_findings(label, rank_recs, spec):
    """The compile lines of the module docstring (item 6) for one variant's records (every rank): the dynamo graph count is the
    block classes' (Wan one; Nucleus the MoE block's two, plus the dense block on pipeline rank 0) after the first step and flat over the
    steps, the metadata dry run adds none, the graph breaks are the disabled MoE layer alone (none for Wan) and none are added after the
    first step, and with the counting backend each compiled backward graph runs once per micro-batch (no 2x of torch's input / weight
    split)."""
    found, nucleus = [], spec["model"] == "nucleus"
    for rank, r in enumerate(rank_recs):
        want = (2 + (1 if r["pp_rank"] == 0 else 0)) if nucleus else 1
        if r["graphs"] != [want] * STEPS:
            found.append(
                (
                    f"{label}:graphs",
                    f"rank {rank}: after each step {r['graphs']}, expected {[want] * STEPS}",
                    0.0,
                )
            )
        if r["dry"] != [0]:
            found.append(
                (f"{label}:dry_run", f"rank {rank}: the metadata dry run compiled {r['dry']} graph(s)", 0.0)
            )
        last = r["breaks"][-1]
        reasons = list(last)
        if nucleus:
            if len(reasons) != 1 or "torch.compiler.disable" not in reasons[0] or last[reasons[0]] != 1:
                found.append(
                    (
                        f"{label}:breaks",
                        f"rank {rank}: expected the disabled MoE layer alone, once: {last}",
                        0.0,
                    )
                )
        elif last:
            found.append((f"{label}:breaks", f"rank {rank}: a graph break in a fullgraph model: {last}", 0.0))
        if any(b != r["breaks"][0] for b in r["breaks"]):
            found.append(
                (f"{label}:breaks", f"rank {rank}: a graph break appeared after the first step", 0.0)
            )
        if spec.get("count_bw"):
            want_bw = [_bw_per_micro_batch(spec, r["pp_rank"]) * spec["M"]] * STEPS
            if r["bw"] != want_bw:
                found.append(
                    (
                        f"{label}:no_2x",
                        f"rank {rank}: compiled backward runs per step {r['bw']}, expected {want_bw}",
                        0.0,
                    )
                )
    return found


def _callback_findings(label, rank_recs, spec, threaded):
    """The ``OVERLAP_F_B`` callback calls per schedule step of a variant with the instrument: none for ``zbv`` and sequential DualPipeV; for
    the threaded variants one per overlapped action and step, except that with compile the first step is sequential (none in step 0).
    """
    from torch.distributed.pipelining.schedules import OVERLAP_F_B, _Action

    found = []
    for rank, r in enumerate(rank_recs):
        n = sum(1 for t in r["expected"] if _Action.from_str(t).computation_type == OVERLAP_F_B)
        if not threaded:
            want = []
        else:
            first = 1 if spec.get("compile") else 0
            want = [step for step in range(first, STEPS) for _ in range(n)]
            if n == 0:
                found.append(
                    (f"{label}:callbacks", f"rank {rank}: no overlapped action in the schedule", 0.0)
                )
        if sorted(r["callback_steps"]) != want:
            found.append(
                (
                    f"{label}:callbacks",
                    f"rank {rank}: callback calls by step {sorted(r['callback_steps'])}, expected {want}",
                    0.0,
                )
            )
    return found


def _all(rec, world):
    out = [None] * world
    dist.all_gather_object(out, rec)
    return out


def _case(rank, world, spec, case, result_dir):
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )

    global _BACKWARD
    from primus.backends.diffusion.diffusers.distributed import pp_overlap

    _BACKWARD = pp_overlap.BACKWARD_THREAD_NAME
    pp, ep = spec["pp"], spec.get("ep", 1)
    pm = build_mesh(resolve_dims(world, pp=pp, ep=ep), _DEVICE)
    assert pm.dims.stage_size == 2 and pm.dp_size == 2, (pm.dims.stage_size, pm.dp_size)
    tc = spec["model"] == "nucleus" and spec["router"] == "token_choice"
    if spec.get("force"):
        return _force_case(rank, world, spec, case, pm, tc, result_dir)
    if spec.get("refused"):
        return _refused_case(rank, world, spec, case, pm, tc, result_dir)
    if spec.get("zbv_only"):
        return _zbv_case(rank, world, spec, case, pm, tc, result_dir)
    noclip = bool(spec.get("noclip"))
    compiled = bool(spec.get("compile"))
    modes = _modes(spec)
    v_modes = tuple(m for m in modes if m != "v1")
    recs = {}
    for mode in modes:
        instrument = _Instrument(lazy=mode == "thrz") if mode != "v1" else None
        with instrument if instrument is not None else contextlib.nullcontext():
            recs[mode] = _all(_arm(spec, pm, mode, instrument, autocast=bool(spec.get("defer"))), world)
    found, stats = [], {}
    # 0. every parameter of every chunk got a gradient, in every variant (also the one-chunk reference)
    unused = _unused_parameters(spec, pm)
    for mode in modes:
        found += [(f"{mode}:{x[0]}", x[1], x[2]) for x in _coverage_findings(mode, recs[mode], unused)]
    stats["grad_coverage"] = {mode: _coverage_stats(recs[mode]) for mode in modes}
    stats["unused_parameters"] = sorted(unused)
    # 0b. the deferred weight gradients are really pushed, run and accounted for (no deferral in the one-chunk reference)
    found += _defer_findings(recs, spec)
    stats["wgrad"] = {
        mode: [r["wgrad"] for r in recs[mode]] for mode in recs if spec.get("defer") and mode != "v1"
    }
    # 0c. compile: graph counts, breaks, no 2x, the callbacks of the sequential first step
    if compiled:
        for mode in modes:
            found += _compile_findings(mode, recs[mode], spec)
        stats["compile"] = {
            mode: dict(graphs=[r["graphs"] for r in recs[mode]], bw=[r["bw"] for r in recs[mode]])
            for mode in modes
        }
    for mode in v_modes:
        found += _callback_findings(mode, recs[mode], spec, threaded=mode in ("thr", "thrz"))
    stats["callback_steps"] = {mode: [r["callback_steps"] for r in recs[mode]] for mode in v_modes}
    # 1. the executed actions
    for mode in v_modes:
        for r in recs[mode]:
            for f in _actions_findings(r, spec, spec["M"], pm.pp_rank):
                found.append((f"{mode}:{f[0]}", f[1], f[2]))
    for mode, cls_name in (
        ("zbv", "ScheduleZBVZeroBubble"),
        ("seq", "ScheduleDualPipeV"),
        ("thr", "ScheduleDualPipeV"),
        ("thrz", "ScheduleDualPipeV"),
    ):
        if mode in recs and any(r["schedule_class"] != cls_name for r in recs[mode]):
            found.append((f"{mode}:schedule_class", f"not {cls_name}", 0.0))
    threaded_recs = [r for m in ("thr", "thrz") if m in recs for r in recs[m]]
    if any(r["threaded_registered"] for m in ("seq", "zbv") if m in recs for r in recs[m]) or not all(
        r["threaded_registered"] for r in threaded_recs
    ):
        found.append(("overlap", "the OVERLAP_F_B callback is registered in the wrong variant", 0.0))
    # 2. every V variant against the one-chunk 1F1B
    for mode in v_modes:
        if mode == "thrz":
            continue
        f, st = _compare(recs["v1"], recs[mode], tc, noclip, strict=False)
        found += [(f"{mode}_vs_v1:{x[0]}", x[1], x[2]) for x in f]
        stats[f"{mode}_vs_v1"] = {k: v for k, v in st.items() if k != "gates"}
        if "gates" in st:
            stats["gates"] = st["gates"]
    # 3. threaded against sequential, bitwise (``thr``: the asynchronous all-to-alls; ``thrz``: the same with deferred completion)
    for mode in ("thr", "thrz"):
        if mode not in recs:
            continue
        f, st = _compare(recs["seq"], recs[mode], tc, noclip, strict=True)
        found += [(f"{mode}_vs_seq:{x[0]}", x[1], x[2]) for x in f]
        stats[f"{mode}_vs_seq"] = {k: v for k, v in st.items() if k != "gates"}
    # 3b. the asynchronous all-to-alls: the default path issues no asynchronous collective; under the coordinator every collective is asynchronous and
    # each wait sits after the next hook point (with compile the first step of the threaded variants has no coordinator)
    ep_on = spec.get("ep", 1) > 1
    for mode in v_modes:
        for r in recs[mode]:
            found += [
                (f"{mode}:{x[0]}", x[1], x[2]) for x in _overlap_findings(r, mode in ("thr", "thrz"), ep_on)
            ]
    stats["async_collectives"] = {
        mode: [sum(1 for e in r["a2a"] if e[0] == "a2a" and e[7]) for r in recs[mode]] for mode in v_modes
    }
    stats["in_flight_records"] = {
        mode: [sum(1 for t in r["trace"] if t[1] == "I") for r in recs[mode]]
        for mode in ("thr", "thrz")
        if mode in recs
    }
    # informational: ZBV against sequential DualPipeV (the same layout)
    if "zbv" in recs:
        f, st = _compare(recs["seq"], recs["zbv"], tc, noclip, strict=True)
        stats["zbv_vs_seq_bitwise"] = not f
    # which overlapped actions the threaded variant coordinated
    stats["coordinated"] = [[m, runs] for r in recs["thr"] for m, runs in _alternation(r)]
    stats["actions_per_step"] = {m: len(recs[m][0]["expected"]) for m in ("zbv", "seq", "thr") if m in recs}
    if rank == 0:
        record = dict(case=case, spec=spec, found=[list(f) for f in found], **stats)
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f, default=str)
        print("DPV_RESULT " + json.dumps(record, default=str), flush=True)
    assert not found, (case, "V schedules differ from the one-chunk 1F1B or from each other", found[:8])


def _defer_findings(recs, spec):
    """``defer_wgrad``: every V variant of a ``defer`` case built a store per chunk, every task pushed (two per grouped GEMM layer and
    micro-batch) was run and none discarded (``pushed == ran + discarded`` with ``discarded == 0``), the store's check passed at every
    REDUCE_GRAD (one per stage and step) and at the end of every schedule, and the reference variant has none; no case without ``defer``
    has any."""
    found = []
    for mode, rank_recs in recs.items():
        # non-vacuous: every expert parameter has a gradient other than zero (summed over the expert-parallel ranks)
        if spec.get("defer"):
            live = {}
            for r in rank_recs:
                for (name, _), g in r["grads"][0].items():
                    if "gate_up_proj" in name or "down_proj" in name:
                        live[name] = live.get(name, False) or (g.numel() > 0 and float(g.abs().max()) > 0)
            if not live or not all(live.values()):
                found.append(
                    (f"{mode}:wgrad", f"expert gradients missing or all zero: {sorted(live)[:3]}", 0.0)
                )
        for r in rank_recs:
            stores = r["wgrad"]
            if not spec.get("defer") or mode == "v1":
                if spec.get("compile") and mode != "v1":
                    # compile builds the deferred-weight-gradient stage for every V schedule: the stores exist, hold nothing, and the
                    # checks at REDUCE_GRAD and the end of the schedule ran every step
                    if not stores or any(
                        (pushed, ran, discarded) != (0, 0, 0)
                        or checks.get("REDUCE_GRAD", 0) != STEPS
                        or checks.get("the end of the schedule", 0) != STEPS
                        for _, pushed, ran, discarded, checks in stores
                    ):
                        found.append((f"{mode}:wgrad", f"compile without defer_wgrad: stores {stores}", 0.0))
                elif stores is not None:
                    found.append((f"{mode}:wgrad", "a store exists where defer_wgrad is off", 0.0))
                continue
            if not stores:
                found.append((f"{mode}:wgrad", "defer_wgrad did not reach the engine (no store)", 0.0))
                continue
            for label, pushed, ran, discarded, checks in stores:
                if pushed == 0 or pushed != ran + discarded or discarded or pushed % (2 * spec["M"] * STEPS):
                    found.append(
                        (
                            f"{mode}:wgrad",
                            f"{label}: {pushed} tasks pushed, {ran} run, {discarded} discarded",
                            0.0,
                        )
                    )
                if checks.get("REDUCE_GRAD", 0) != STEPS or checks.get("the end of the schedule", 0) != STEPS:
                    found.append((f"{mode}:wgrad", f"{label}: store checks {checks}", 0.0))
    return found


def _zbv_case(rank, world, spec, case, pm, tc, result_dir):
    """``zbv`` with fewer micro-batches than ``2 pp`` (``v1`` and ``zbv`` only: DualPipeV takes none of these counts): pass lines 1 and 2."""
    noclip = bool(spec.get("noclip"))
    recs = {}
    for mode in ("v1", "zbv"):
        instrument = _Instrument() if mode != "v1" else None
        with instrument if instrument is not None else contextlib.nullcontext():
            recs[mode] = _all(_arm(spec, pm, mode, instrument), world)
    found, stats = [], {}
    unused = _unused_parameters(spec, pm)
    for mode in recs:
        found += [(f"{mode}:{x[0]}", x[1], x[2]) for x in _coverage_findings(mode, recs[mode], unused)]
    stats["grad_coverage"] = {mode: _coverage_stats(recs[mode]) for mode in recs}
    stats["unused_parameters"] = sorted(unused)
    for r in recs["zbv"]:
        for f in _actions_findings(r, spec, spec["M"], pm.pp_rank):
            found.append((f"zbv:{f[0]}", f[1], f[2]))
    if any(r["schedule_class"] != "ScheduleZBVZeroBubble" for r in recs["zbv"]):
        found.append(("zbv:schedule_class", "not ScheduleZBVZeroBubble", 0.0))
    f, st = _compare(recs["v1"], recs["zbv"], tc, noclip, strict=False)
    found += [(f"zbv_vs_v1:{x[0]}", x[1], x[2]) for x in f]
    stats["zbv_vs_v1"] = {k: v for k, v in st.items() if k != "gates"}
    stats["actions_per_step"] = {"zbv": len(recs["zbv"][0]["expected"])}
    stats["coordinated"] = []
    if rank == 0:
        record = dict(case=case, spec=spec, found=[list(f) for f in found], **stats)
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f, default=str)
        print("DPV_RESULT " + json.dumps(record, default=str), flush=True)
    assert not found, (case, "zbv differs from the one-chunk 1F1B", found[:8])


@contextlib.contextmanager
def _refusal_off():
    """Test-only: the engine's refusal of resharded chunks switched off, so that the comparison runs on a refused configuration."""
    from primus.backends.diffusion.diffusers.distributed import pp_virtual

    real = pp_virtual.refuse_resharded_v_chunks
    pp_virtual.refuse_resharded_v_chunks = lambda schedule: None
    try:
        yield
    finally:
        pp_virtual.refuse_resharded_v_chunks = real


def _refused_case(rank, world, spec, case, pm, tc, result_dir):
    """The gradient comparison against the one-chunk run on a configuration the engine refuses (it is switched off here): per variant
    the comparison's findings, the presence check's findings and the gradients' relative error per parameter group.
    """
    recs = {}
    with _refusal_off():
        for mode in ("v1", "zbv", "seq"):
            recs[mode] = _all(_arm(spec, pm, mode, None), world)
    unused = _unused_parameters(spec, pm)
    out, ga = {}, _merge_steps(recs["v1"], "grads")[0]
    found = []
    for mode in ("zbv", "seq"):
        diff, _ = _compare(recs["v1"], recs[mode], tc, False, strict=False)
        gb = _merge_steps(recs[mode], "grads")[0]
        rel = {k: vw._rel_l2(gb[k], ga[k]) for k in ga if k in gb}
        out[mode] = dict(
            compare=[f[0] for f in diff],
            presence=[f[0] for f in _coverage_findings(mode, recs[mode], unused)],
            grad_names_only_in_one=len(set(ga) ^ set(gb)),
            rel_wrong=sorted(k[0] for k, v in rel.items() if v > 1e-5),
            rel_max=max(rel.values(), default=float("nan")),
            rel_blocks_max=max(
                (v for k, v in rel.items() if k[0].startswith("blocks.")), default=float("nan")
            ),
            rel_other_max=max(
                (v for k, v in rel.items() if not k[0].startswith("blocks.")), default=float("nan")
            ),
        )
    # the point of the case: the comparison catches what the presence check does not
    if "grad" not in out["seq"]["compare"]:
        found.append(
            ("refused", "the gradient comparison did not fail on the resharded sequential DualPipeV run", 0.0)
        )
    if rank == 0:
        record = dict(case=case, spec=spec, refused=out, found=[list(f) for f in found])
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f, default=str)
        print("DPV_RESULT " + json.dumps(record, default=str), flush=True)
    assert not found, (case, found)


def _threaded_findings(label, rec, seq, base_logs, spec, pm, tc, unused):
    """What every threaded run of a forced case must satisfy: everything bitwise equal to ``seq``, a gradient on every parameter, the EP
    peers' logs agree and equal the undelayed run's log of the same rank, the threads alternate, the forward sub-actions run under the
    schedule thread's autocast state, the executed actions are torch's, and the asynchronous all-to-alls are waited for at the next hook.
    """
    found = []
    f, _ = _compare(seq, rec, tc, False, strict=True)
    found += [(f"{label}:" + x[0], x[1], x[2]) for x in f]
    found += [(f"{label}:" + x[0], x[1], x[2]) for x in _coverage_findings(label, rec, unused)]
    if spec.get("compile"):
        found += _compile_findings(label, rec, spec)
    found += _callback_findings(label, rec, spec, threaded=True)
    found += [(f"{label}:" + x[0], x[1], x[2]) for x in _log_findings(rec, pm.dims)]
    found += [(f"{label}:" + x[0], x[1], x[2]) for x in _alternation_findings(rec)]
    for r in rec:
        found += [(f"{label}:" + x[0], x[1], x[2]) for x in _autocast_findings(r, True)]
        found += [(f"{label}:" + x[0], x[1], x[2]) for x in _actions_findings(r, spec, spec["M"], pm.pp_rank)]
        found += [(f"{label}:" + x[0], x[1], x[2]) for x in _overlap_findings(r, True, True)]
    for rr, (b, r) in enumerate(zip(base_logs, rec)):
        if b != _a2a_entries(r):
            found.append((f"{label}:ep_log", f"rank {rr}: log differs from the undelayed run's", 0.0))
    return found


def _force_case(rank, world, spec, case, pm, tc, result_dir):
    """Pass line 4: ``seq``, the undelayed ``thr`` and ``PATTERNS`` delayed ``thr`` runs under bf16 autocast; then the same with the
    deferred completion of every asynchronous collective (``thrz``): undelayed and ``LAZY_PATTERNS`` delayed.
    """
    noclip = False
    found, stats = [], {}
    with _Instrument() as ins:
        seq = _all(_arm(spec, pm, "seq", ins, autocast=True), world)
    with _Instrument() as ins:
        base = _all(_arm(spec, pm, "thr", ins, autocast=True), world)
    f, _ = _compare(seq, base, tc, noclip, strict=True)
    found += [("thr0_vs_seq:" + x[0], x[1], x[2]) for x in f]
    unused = _unused_parameters(spec, pm)
    found += [("seq:" + x[0], x[1], x[2]) for x in _coverage_findings("seq", seq, unused)]
    found += [("thr0:" + x[0], x[1], x[2]) for x in _coverage_findings("thr0", base, unused)]
    stats["grad_coverage"] = {"seq": _coverage_stats(seq), "thr0": _coverage_stats(base)}
    if spec.get("compile"):
        for label, recs_ in (("seq", seq), ("thr0", base)):
            found += _compile_findings(label, recs_, spec)
    found += _callback_findings("seq", seq, spec, threaded=False)
    found += _callback_findings("thr0", base, spec, threaded=True)
    for r in seq:
        found += [("seq:" + x[0], x[1], x[2]) for x in _overlap_findings(r, False, True)]
    for r in base:
        found += [("thr0:" + x[0], x[1], x[2]) for x in _actions_findings(r, spec, spec["M"], pm.pp_rank)]
        found += [("thr0:" + x[0], x[1], x[2]) for x in _autocast_findings(r, True)]
        found += [("thr0:" + x[0], x[1], x[2]) for x in _overlap_findings(r, True, True)]
    found += [("thr0:" + x[0], x[1], x[2]) for x in _log_findings(base, pm.dims)]
    found += [("thr0:" + x[0], x[1], x[2]) for x in _alternation_findings(base)]
    base_logs = [_a2a_entries(r) for r in base]
    stats["collectives_per_rank"] = [len(x) for x in base_logs]
    stats["async_collectives_per_rank"] = [sum(1 for e in x if e[7]) for x in base_logs]
    stats["in_flight_records_per_rank"] = [sum(1 for t in r["trace"] if t[1] == "I") for r in base]
    stats["coordinated"] = [[m, runs] for r in base for m, runs in _alternation(r)]
    n_diff = 0
    for pattern in range(spec.get("patterns", PATTERNS)):
        with _Instrument(_delay_pattern(pattern, dist.get_rank())) as ins:
            rec = _all(_arm(spec, pm, "thr", ins, autocast=True), world)
        found += _threaded_findings(f"pattern{pattern}", rec, seq, base_logs, spec, pm, tc, unused)
        n_diff += 1
    stats["patterns"] = n_diff
    lazy = 0
    for pattern in [None] + list(range(spec.get("lazy", LAZY_PATTERNS))):
        label = "thrz0" if pattern is None else f"lazy{pattern}"
        perturb = None if pattern is None else _delay_pattern(pattern, dist.get_rank())
        with _Instrument(perturb, lazy=True) as ins:
            rec = _all(_arm(spec, pm, "thrz", ins, autocast=True), world)
        found += _threaded_findings(label, rec, seq, base_logs, spec, pm, tc, unused)
        lazy += 1
    stats["deferred_completion_runs"] = lazy
    if rank == 0:
        record = dict(case=case, spec=spec, found=[list(f) for f in found], **stats)
        with open(os.path.join(result_dir, "result.json"), "w") as f:
            json.dump(record, f, default=str)
        print("DPV_RESULT " + json.dumps(record, default=str), flush=True)
    assert not found, (case, "forced interleave", found[:8])


# ------------------------------------------------------------------------------------------------ driver


def spawn_case(case, root=None, timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on its ranks with a deadline (a deadlocked pipeline fails with ``TimeoutError``, it does not hang)."""
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, d, timeout_s)
    world = CASES[case]["world"]
    ctx = mp.spawn(run, args=(world, ew._rendezvous_file(), case, root, "cpu"), nprocs=world, join=False)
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
