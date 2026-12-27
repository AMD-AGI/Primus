###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_pp.virtual``: the slice runner, one virtual pipeline rank on a world of one stage.

A real pipeline of ``pp`` ranks x ``V`` chunks needs ``pp`` nodes. The slice runner runs the chunks of **one** virtual rank
``k`` with the real stage modules and the real schedule order of torch, and stands in for the neighbours: what rank ``k``
receives is made up (``synthetic``) or replayed from a recording of a real pipeline (``replay``), and what it sends is dropped.
What one node does in the pipeline (per-chunk F / I / W work, memory, the MoE routing and its statistics) is then measured on
one node.

YAML (``primus_diffusion_pp.virtual``, no environment variables)::

    primus_diffusion_pp:
      virtual:
        pp: 4                    # pipeline ranks of the emulated pipeline
        V: 2                     # chunks per rank
        rank: 1                  # the virtual rank this process plays
        schedule: interleaved    # interleaved (chunk c is stage c * pp + rank) | zbv (V placement, V == 2) | 1f1b (V == 1)
        microbatches: 8
        neighbours: synthetic    # synthetic | replay | traffic (synthetic + real p2p between a pair); replay may be {mode: replay, path: <file>}
        timing: free             # free | replay (the idle gaps of the real pipeline before each receive)
        cp: 1                    # context-parallel degree of the emulated pipeline (the carry between stages is CP-local)
        dp_replicas: 1           # R > 1: the end-of-step replicate all-reduce of hybrid sharding at R, through a scratch (FSDP2 chunks)

* **Build.** :func:`pp.build_virtual_stage` keeps only the chunks of virtual rank ``k`` of a meta-built model (the prologue
  only if ``k`` owns stage 0, the epilogue only if it owns the last stage); the seeded init gives every parameter the value it has
  in the full model. :func:`stage_chunks` wraps each stage's blocks as a module that runs the model's own ``pp_plan().forward``.
* **Schedule.** The action list of rank ``k`` is torch's own for ``(pp, V, M)`` (``ScheduleInterleaved1F1B``,
  ``ScheduleZBVZeroBubble``, ``Schedule1F1B``), with the compute actions F, I, W and B (full backward) and the lowering torch
  adds for FSDP2 (``UNSHARD`` / ``RESHARD`` before and after the stages' compute, ``REDUCE_GRAD`` / ``WAIT_REDUCE_GRAD`` after the
  last backward of a stage; ``Schedule1F1B`` has no ``UNSHARD`` / ``RESHARD``: FSDP's own hooks gather and release). The stages are
  torch ``PipelineStage`` objects with static metadata; the runner calls their ``forward_one_chunk`` / ``backward_one_chunk`` /
  ``backward_weight_one_chunk`` in the order of the list, and hands a stage its received activations and gradients through
  ``set_local_fwd_input`` / ``set_local_bwd_input``, the calls torch itself uses between two stages of one rank. Two chunks of
  one rank (the V turn) are connected directly, as in torch. An action type the runner does not handle raises.
* **FSDP2.** ``fsdp={"pmesh": ..., <apply_fsdp options>}`` makes every chunk its own FSDP2 root (:func:`shard_chunks`, which calls
  :func:`fsdp.apply_fsdp` on the chunk: the model's wrap units, the same mixed-precision and reshard policy). The actions
  then run as torch's schedule runtime runs them: ``UNSHARD`` starts the asynchronous all-gather of every FSDP unit of the stage,
  the compute action waits for it, ``RESHARD`` releases the stage, ``REDUCE_GRAD`` starts the stage's gradient reduction
  (``start_gradient_reduction``) and ``WAIT_REDUCE_GRAD`` finishes it and divides the gradients by ``M`` (``scale_grads``).
  With FSDP2 read a stage's parameters and gradients from :meth:`SliceRunner.named_parameters` (the sharded parameters). A bare
  ``nn.Parameter`` of the model (an epilogue table) is replaced by its shard on the chunk only, so the runner points the model's
  attribute at the chunk's parameter after the sharding and at the end of every step: at rest ``model.named_parameters()`` and
  ``SliceRunner.named_parameters()`` are the same objects. A caller that shards the chunks itself (the trainer's build hooks, which
  run before the optimizer exists) passes them as ``chunks=``.
* **Neighbours.** ``synthetic``: a seeded carry of the exact shape and dtype for every RECV_F and a seeded gradient for every
  RECV_B (the per-micro-batch side inputs are the ``kwarg_mbs`` the caller passes, as for a real stage). ``replay``: the tensors a
  :class:`PipelineRecorder` took from a real run of the same layout. ``traffic``: ``synthetic`` plus the real point-to-point traffic of the
  pipeline between the two ranks of a pair of the slice's world (:class:`TrafficNeighbours`, ``traffic_group=``): every send and receive
  the real rank makes is made, with the same dtypes, shapes and count, on a communicator of the pair's own; the stage computes on the
  synthetic carry, so the values equal ``synthetic``'s.
* **Loss and aux.** The rank that owns the last stage computes the real loss (the caller's ``loss_fn(output, index)``, the
  closure the engine uses); every other rank seeds its backward from the received gradient. The MoE aux loss and the
  token-choice routing statistics come from the real modules and stay stage-local.
* **Timing.** ``free``: no waits, the actions run one after another (the idle gaps of the real pipeline are not injected, so an action
  that waits for a neighbour in the real run starts at once here); the time of every action is recorded, **without** its receive
  (the made-up or replayed tensors are produced before the timer starts). On a CUDA device a replayed receive is an asynchronous
  copy on the current stream from page-locked host memory (:meth:`Recording.pin_memory`; an unpinned source is refused): the host
  does not wait for the stream and the next action is issued ahead of the GPU, as after the real stage's receive, which is a stream
  wait. A blocking copy from pageable memory would leave the GPU idle and the host behind at the start of the next action, which
  would then take longer than in the real run. The FSDP actions have their own records (``UNSHARD``, ``RESHARD``, ``REDUCE_GRAD``,
  ``WAIT_REDUCE_GRAD``), and the wait for a stage's all-gather that precedes a compute action is its own record
  (``UNSHARD_WAIT``), so the exposed all-gather and reduce-scatter time is visible apart from the compute. On a CUDA device the
  times are CUDA events on the current stream (no synchronisation between actions, so work can overlap across actions; one
  synchronisation at the end of the step); on the CPU they are ``perf_counter`` differences. How to read the FSDP records on CUDA:
  the ``UNSHARD`` and ``REDUCE_GRAD`` records are the **issue** cost (the all-gather or reduce-scatter is enqueued on its stream, not
  finished); how long the communication is exposed is in ``UNSHARD_WAIT`` and ``WAIT_REDUCE_GRAD``. With ``reshard_after_forward``
  true, and for ``1f1b`` (its list has no ``UNSHARD`` / ``RESHARD``: FSDP's own hooks gather and release), the gathers run inside
  the F and B records, which then include their exposed all-gather time. ``replay``: the idle gap of the real pipeline is waited before
  every action that receives (:func:`simulate_schedule` gives it from torch's action lists of all ranks and the cost of every action; the
  runner's first steps after ``warmup_steps`` measure the costs, :class:`ReplayTiming` gives them). The gap is before the receive and outside the action's
  record; on a CUDA device it is a busy wait on the current stream (:class:`DeviceWaiter`, torch's sleep op calibrated once per run: the
  real stage spins in its receive, so a host sleep would not idle the stream), on the CPU a host sleep (:class:`HostWaiter`). It changes
  no value.
* **Data-parallel replicas.** ``dp_replicas: R`` with R > 1 stands for the other R - 1 replicas of hybrid sharding (HSDP), which one
  slice does not have: FSDP2 reduce-scatters the gradient of every parameter group over the shard group and then all-reduces the
  scattered gradient over the replicate group, **in place** on the reduce-scatter output (the group's padded shard, ``padded_sharded_param_size``
  of the parameters that got a gradient, in the reduce dtype). That output backs the sharded ``.grad`` (each ``.grad`` is a view of it when
  the reduce dtype is the gradient's dtype), so HSDP holds no buffer beyond the gradients: at the same shard size a real HSDP rank holds
  what the slice holds at ``dp_replicas: 1``. At the end of every step the slice therefore makes **no resident buffer**: it all-reduces one
  buffer per such parameter group over ``replicate_group`` (default: the default group, the slice's world), one after the other through one
  scratch tensor of the largest group's bytes that is allocated inside the call and freed at its end (:class:`ReplicateBuffers`), so the same
  number of operations and bytes cross the links and the memory after the step equals the one of ``dp_replicas: 1``. The gradients are
  untouched and equal ``dp_replicas: 1`` bit for bit. The payload does not depend on R (a ring over R ranks moves ``2 (R - 1) / R`` of it per
  rank; the emulation's ring is over the slice's world: the projection adds that difference). Two cases are refused, because the slice would
  report less than a real rank holds or counts: a group whose reduce dtype is not its gradient's dtype (real HSDP keeps the reduce-dtype output
  until the backward ends; ``reduce_dtype: bfloat16`` with float32 master parameters), and a chunk that ran a backward, has trainable
  parameters and got no gradient in any of its groups (its replicate all-reduce would be left out of the counts). The chunks must be FSDP2
  roots.

Requirements: the carry between stages has one shape and dtype signature (every boundary of a block stack that keeps the hidden
shape does; checked at the first forward of every stage). With ``cp > 1`` it is the **CP-local** signature. Two ways to get it:

* the model's context-parallel plan is applied to ``model`` (``enable_context_parallel``, before the model is trimmed to its chunks, as the
  trainer's build hooks do; a model with ``Capabilities.pp_cp``): the chunks run under the plan's hooks, so what stage 0 returns already is
  the CP-local carry and its signature is read from that output; ``cfg.cp`` must equal the degree the plan was applied at;
* no hooks on the model (``cp_split_dims``, one entry per carried tensor, or a callable ``(signature, cp) -> signature``): the sequence axes the
  plan splits are divided by ``cp`` in the signature of the full-sequence prologue output. The stage then computes on whatever it is fed, with
  no CP split of its own: this only gives the carry its CP-local shape (a model-free check of the signature).

A process group must be initialised (``PipelineStage`` reads its rank and size; pass a one-rank ``group`` when
the world is larger than one). Kernels are not part of this module.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import torch
from torch import nn

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.pp import (
    SECTION,
    _block_lists,
    virtual_stage_ids,
)
from primus.backends.diffusion.diffusers.models.meta_build import name_seed

_LOG = logging.getLogger(__name__)

VIRTUAL_KEY = "virtual"
options.declare(SECTION, VIRTUAL_KEY)

#: schedule name -> stage placement of ``pp.virtual_stage_ids``
SCHEDULES = {"interleaved": "looped", "zbv": "v", "1f1b": "looped"}
NEIGHBOURS = ("synthetic", "replay", "traffic")
TIMINGS = ("free", "replay")
_FIELDS = ("pp", "V", "rank", "schedule", "microbatches", "neighbours", "timing", "cp", "dp_replicas")
_REQUIRED = ("pp", "V", "rank", "microbatches")

#: (``F`` | ``I`` | ``W`` | ``B``, stage index, micro-batch index), or (an FSDP action, stage index, ``None``)
Action = Tuple[str, int, Optional[int]]
COMPUTE_ACTIONS = ("F", "I", "W", "B")
FSDP_ACTIONS = ("UNSHARD", "RESHARD", "REDUCE_GRAD", "WAIT_REDUCE_GRAD")
Carry = Tuple[torch.Tensor, ...]


# --------------------------------------------------------------------------------------------- configuration


def _int(where: str, value: Any, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be an integer >= {low}, got {value!r}")
    if value < low:
        raise ValueError(f"{where} must be >= {low}, got {value}")
    return value


@dataclass(frozen=True)
class SliceConfig:
    pp: int
    V: int
    rank: int
    microbatches: int
    schedule: str = "interleaved"
    neighbours: str = "synthetic"
    timing: str = "free"
    cp: int = 1
    dp_replicas: int = 1
    replay_path: Optional[str] = None  #: the recording of ``neighbours: replay``

    @classmethod
    def from_mapping(cls, raw: Any) -> "SliceConfig":
        where = f"{SECTION}.{VIRTUAL_KEY}"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{where} must be a mapping with the keys {list(_FIELDS)}, got {raw!r}")
        unknown = sorted(set(raw) - set(_FIELDS))
        if unknown:
            raise ValueError(f"{where} has unknown keys {unknown}; the keys are {list(_FIELDS)}")
        missing = [k for k in _REQUIRED if raw.get(k) is None]
        if missing:
            raise ValueError(f"{where} needs {missing}")
        pp = _int(f"{where}.pp", raw["pp"], 2)
        virtual = _int(f"{where}.V", raw["V"], 1)
        rank = _int(f"{where}.rank", raw["rank"], 0)
        if rank >= pp:
            raise ValueError(f"{where}.rank must be in [0, pp {pp}), got {rank}")
        micro = _int(f"{where}.microbatches", raw["microbatches"], 1)
        schedule = str(raw.get("schedule") or "interleaved").strip().lower()
        if schedule not in SCHEDULES:
            raise ValueError(f"{where}.schedule must be one of {sorted(SCHEDULES)}, got {schedule!r}")
        if schedule == "zbv" and virtual != 2:
            raise ValueError(f"{where}.schedule zbv has exactly 2 chunks per rank (V: 2), got V {virtual}")
        if schedule == "1f1b" and virtual != 1:
            raise ValueError(f"{where}.schedule 1f1b has one chunk per rank (V: 1), got V {virtual}")
        if schedule == "1f1b" and micro < pp:
            raise ValueError(
                f"{where}.schedule 1f1b needs microbatches >= pp (torch's Schedule1F1B refuses fewer), got microbatches "
                f"{micro} for pp {pp}"
            )
        timing = str(raw.get("timing") or "free").strip().lower()
        if timing not in TIMINGS:
            raise ValueError(f"{where}.timing must be one of {TIMINGS}, got {timing!r}")
        neighbours, path = raw.get("neighbours") or "synthetic", None
        if isinstance(neighbours, Mapping):
            extra = sorted(set(neighbours) - {"mode", "path"})
            if extra or "mode" not in neighbours:
                raise ValueError(
                    f"{where}.neighbours as a mapping takes mode and path, got {dict(neighbours)!r}"
                )
            neighbours, path = neighbours["mode"], neighbours.get("path")
        neighbours = str(neighbours).strip().lower()
        if neighbours not in NEIGHBOURS:
            raise ValueError(f"{where}.neighbours must be one of {NEIGHBOURS}, got {neighbours!r}")
        if path is not None and neighbours != "replay":
            raise ValueError(f"{where}.neighbours.path is only for mode replay")
        cp = _int(f"{where}.cp", 1 if raw.get("cp") is None else raw["cp"], 1)
        dp = _int(f"{where}.dp_replicas", 1 if raw.get("dp_replicas") is None else raw["dp_replicas"], 1)
        return cls(
            pp,
            virtual,
            rank,
            micro,
            schedule,
            neighbours,
            timing,
            cp,
            dp,
            None if path is None else str(path),
        )

    @classmethod
    def from_options(cls) -> Optional["SliceConfig"]:
        """The ``primus_diffusion_pp.virtual`` section, or ``None`` when it is not set."""
        raw = options.get(f"{SECTION}.{VIRTUAL_KEY}")
        return None if raw is None else cls.from_mapping(raw)

    @property
    def placement(self) -> str:
        return SCHEDULES[self.schedule]

    @property
    def n_stages(self) -> int:
        return self.pp * self.V

    def stage_ids(self) -> List[int]:
        return virtual_stage_ids(self.pp, self.V, self.rank, self.placement)


# --------------------------------------------------------------------------------------------- torch's action order


#: What the slice runner and the pipeline recorder call or patch on torch's private ``torch.distributed.pipelining``, with the
#: parameters they pass (in the order of the call). :func:`require_torch_pipelining` checks them at setup.
_STAGE_MEMBERS = {
    "__init__": (
        "submodule",
        "stage_index",
        "num_stages",
        "device",
        "input_args",
        "output_args",
        "output_grads",
        "input_grads",
        "group",
    ),
    "_prepare_forward_infra": ("num_microbatches", "args", "kwargs", "has_backward"),
    "_prepare_backward_infra": ("num_microbatches",),
    "_retrieve_recv_activations": ("fwd_chunk_id",),
    "_retrieve_recv_grads": ("bwd_chunk_id",),
    "set_local_fwd_input": ("prev_stage_outputs", "mb_index"),
    "set_local_bwd_input": ("next_stage_bwd_outputs", "mb_index"),
    "get_local_bwd_output": ("mb_index",),
    "forward_one_chunk": ("fwd_chunk_id", "args", "kwargs"),
    "backward_one_chunk": ("bwd_chunk_id", "loss", "full_backward", "last_backward"),
    "backward_weight_one_chunk": ("bwd_chunk_id", "last_backward"),
    "clear_runtime_states": (),
    "start_gradient_reduction": (),
    "wait_for_gradient_reduction": ("grad_scale_factor",),
}
_SCHEDULE_MEMBERS = {
    "_add_reduce_grad": ("actions", "n_microbatches"),
    "_add_unshard_reshard": ("compute_actions", "max_active_stages", "unshard_lookahead"),
    "_add_send_recv": ("compute_actions", "stage_to_rank", "num_stages"),
    "_add_wait_send": ("comm_actions",),
}
_COMPUTATION_TYPES = (
    "FORWARD",
    "BACKWARD_INPUT",
    "BACKWARD_WEIGHT",
    "FULL_BACKWARD",
    "UNSHARD",
    "RESHARD",
    "REDUCE_GRAD",
    "WAIT_REDUCE_GRAD",
    "SEND_F",
    "RECV_F",
    "SEND_B",
    "RECV_B",
    "WAIT_SEND_F",
    "WAIT_SEND_B",
)


def _signature_problem(owner: str, fn: Any, names: Sequence[str]) -> Optional[str]:
    """What is wrong with ``fn`` for a caller that passes ``names`` in this order (``None``: nothing)."""
    if fn is None:
        return f"{owner} is missing"
    try:
        params = [p for p in inspect.signature(fn).parameters if p != "self"]
    except (TypeError, ValueError):
        return f"{owner} has no readable signature"
    at = 0
    for name in names:
        if name not in params[at:]:
            return f"{owner}({', '.join(params)}) has no '{name}' where the runner passes it"
        at += params[at:].index(name) + 1
    return None


def torch_pipelining_problems() -> Optional[str]:
    """What is missing in this torch's ``torch.distributed.pipelining`` for the slice runner and the pipeline recorder, as the message
    :func:`require_torch_pipelining` raises (``None``: nothing). It does not raise, so a caller that only wants to know (a test that
    skips on a torch the runner refuses) can ask."""
    problems: List[str] = []
    try:
        from torch.distributed.pipelining import (
            PipelineStage,
            Schedule1F1B,
            ScheduleInterleaved1F1B,
            ScheduleZBVZeroBubble,
            _utils,
            schedules,
        )
    except ImportError as exc:
        return (
            f"torch {torch.__version__} has no torch.distributed.pipelining the slice runner can use: {exc}"
        )
    if not hasattr(getattr(_utils, "InferenceMode", None), "STATIC"):
        problems.append("pipelining._utils.InferenceMode.STATIC is missing")
    for name, names in _STAGE_MEMBERS.items():
        problem = _signature_problem(f"PipelineStage.{name}", getattr(PipelineStage, name, None), names)
        if problem:
            problems.append(problem)
    for name, names in _SCHEDULE_MEMBERS.items():
        problem = _signature_problem(f"pipelining.schedules.{name}", getattr(schedules, name, None), names)
        if problem:
            problems.append(problem)
    problem = _signature_problem(
        "pipelining.schedules._Action",
        getattr(schedules, "_Action", None),
        ("stage_index", "computation_type", "microbatch_index"),
    )
    if problem:
        problems.append(problem)
    kinds = getattr(schedules, "_ComputationType", None)
    problems += [
        f"pipelining.schedules._ComputationType.{name} is missing"
        for name in _COMPUTATION_TYPES
        if not hasattr(kinds, name)
    ]
    for cls in (ScheduleInterleaved1F1B, ScheduleZBVZeroBubble):
        problem = _signature_problem(
            f"{cls.__name__}._calculate_single_rank_operations",
            getattr(cls, "_calculate_single_rank_operations", None),
            ("rank",),
        )
        if problem:
            problems.append(problem)
    if not isinstance(Schedule1F1B, type):
        problems.append("pipelining.Schedule1F1B is missing")
    if problems:
        return (
            f"torch {torch.__version__} does not provide what the slice runner uses of torch.distributed.pipelining: "
            + "; ".join(problems)
        )
    return None


def require_torch_pipelining() -> None:
    """Refuse a torch whose ``torch.distributed.pipelining`` lacks a member the slice runner and the pipeline recorder use, or has it
    with other parameters, with every such member named. They are private to torch, so a torch bump can rename or reshape one; most of
    them would fail at the first step, but a recorder that patches a renamed receive would not notice. The slice tests (``-k slice``
    in ``tests/unit_tests/backends/diffusion/diffusers/distributed``) are what to run on a torch bump."""
    message = torch_pipelining_problems()
    if message is not None:
        raise NotImplementedError(message)


def _bare_schedule(schedule: str, pp: int, V: int, microbatches: int):
    """A schedule object of torch for ``(pp, V, M)`` without stages. The classes build their per-rank list from the group size and
    the micro-batch count only; the object carries the few attributes those functions read."""
    from torch.distributed.pipelining import (
        Schedule1F1B,
        ScheduleInterleaved1F1B,
        ScheduleZBVZeroBubble,
    )

    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {sorted(SCHEDULES)}, got {schedule!r}")
    cls = {"interleaved": ScheduleInterleaved1F1B, "zbv": ScheduleZBVZeroBubble, "1f1b": Schedule1F1B}[
        schedule
    ]
    obj = object.__new__(cls)
    obj._n_microbatches = microbatches
    obj.num_stages = obj._num_stages = pp * V
    if schedule == "1f1b":
        if V != 1:
            raise ValueError(f"1f1b has one chunk per rank, got V {V}")
        if microbatches < pp:
            raise ValueError(
                f"1f1b needs microbatches >= pp (torch's Schedule1F1B refuses fewer), got {microbatches} for {pp}"
            )
        return obj
    obj.pp_group_size = pp
    obj.n_local_stages = V
    if schedule == "interleaved":
        rounds = max(1, microbatches // pp)
        if microbatches % rounds != 0:
            raise ValueError(
                f"interleaved needs microbatches to be a multiple of its rounds ({rounds}), got {microbatches}"
            )
        obj.number_of_rounds, obj.microbatches_per_round = rounds, microbatches // rounds
    return obj


def _one_f_one_b_actions(pp: int, microbatches: int, rank: int) -> list:
    """The compute order of torch's ``Schedule1F1B._step_microbatches`` for stage ``rank`` of ``pp``, followed by the gradient
    reduction torch's ``_add_reduce_grad`` places after the last backward. The order is the one the step runs: ``min(M, pp - rank)``
    warm-up forwards, then a backward and a forward per micro-batch, then the remaining backwards. (The class's own
    ``pipeline_order`` is a model of it that numbers the last stage's first forward 1 instead of 0, so it is not read.)
    """
    from torch.distributed.pipelining.schedules import (
        _Action,
        _add_reduce_grad,
        _ComputationType,
    )

    warmup = min(microbatches, pp - rank)
    ops = [_Action(rank, _ComputationType.FORWARD, mb) for mb in range(warmup)]
    fwd, bwd = warmup, 0
    while True:
        ops.append(_Action(rank, _ComputationType.FULL_BACKWARD, bwd))
        bwd += 1
        if fwd == microbatches:
            break
        ops.append(_Action(rank, _ComputationType.FORWARD, fwd))
        fwd += 1
    ops += [_Action(rank, _ComputationType.FULL_BACKWARD, mb) for mb in range(bwd, microbatches)]
    return _add_reduce_grad(ops, microbatches)


def torch_lowered_actions(
    schedule: str, pp: int, V: int, microbatches: int, rank: int, max_active_stages: int = 3
) -> List[Action]:
    """Rank ``rank``'s action list as torch runs it with FSDP2 stages, without the pipeline's sends and receives (the neighbours are
    not part of a slice): the compute actions, torch's ``UNSHARD`` / ``RESHARD`` placement (``_add_unshard_reshard``; the
    interleaved and V schedules) and ``REDUCE_GRAD`` / ``WAIT_REDUCE_GRAD`` after the last backward of each stage
    (``_add_reduce_grad``; also the ``1f1b`` list). ``max_active_stages`` is torch's default (3), with the full look-ahead.
    A torch that :func:`require_torch_pipelining` refuses raises its ``NotImplementedError`` here, not a ``TypeError`` of torch.
    """
    require_torch_pipelining()  # the helpers below read torch's private lowering; a torch without it is refused by name here too
    obj = _bare_schedule(schedule, pp, V, microbatches)
    try:
        if schedule == "1f1b":
            ops = _one_f_one_b_actions(pp, microbatches, rank)
        else:
            from torch.distributed.pipelining.schedules import (
                _add_reduce_grad,
                _add_unshard_reshard,
            )

            ops = obj._calculate_single_rank_operations(rank)
            ops = _add_unshard_reshard(
                ops, max_active_stages=max_active_stages, unshard_lookahead=max_active_stages
            )
            ops = _add_reduce_grad(ops, microbatches)
    except (AttributeError, ImportError) as exc:  # a torch without this schedule or with another constructor
        raise NotImplementedError(
            f"torch {torch.__version__} does not provide the {schedule} action list this runner reads: {exc}"
        ) from exc
    return order_from_actions(ops, pp * V, microbatches)


def torch_pipeline_order(schedule: str, pp: int, V: int, microbatches: int, rank: int) -> List[Action]:
    """Rank ``rank``'s compute actions from torch's own schedule class for ``(pp, V, M)``, as ``(type, stage, microbatch)``
    with the types ``F``, ``I`` (backward input), ``W`` (backward weight) and ``B`` (full backward); the bubbles and the FSDP
    actions of :func:`torch_lowered_actions` are left out."""
    return compute_actions(torch_lowered_actions(schedule, pp, V, microbatches, rank))


def compute_actions(actions: Sequence[Action]) -> List[Action]:
    """The compute actions (F, I, W, B) of an action list, in order."""
    return [a for a in actions if a[0] in COMPUTE_ACTIONS]


def order_from_actions(
    actions: Sequence[Any], n_stages: int, microbatches: int, skip: Sequence[str] = ()
) -> List[Action]:
    """Normalise torch ``_Action`` objects (or a real schedule's ``pipeline_order[rank]``) to ``(type, stage, mb)`` and check the
    list: bubbles dropped, every index in range, each compute (stage, micro-batch) once per type. The FSDP actions are kept (their
    micro-batch is ``None``). Any other action type raises, unless its name is in ``skip`` (a caller that holds a list with
    the pipeline's send and receive actions names them to have them dropped)."""
    out: List[Action] = []
    seen = set()
    for a in actions:
        if a is None:
            continue
        kind = getattr(a.computation_type, "value", a.computation_type)
        if kind in skip:
            continue
        if kind in FSDP_ACTIONS:
            if not 0 <= a.stage_index < n_stages:
                raise ValueError(f"action {a} is outside {n_stages} stages")
            out.append((kind, a.stage_index, None))
            continue
        if kind not in COMPUTE_ACTIONS:
            raise ValueError(
                f"action {a} of type {kind} is not supported by the slice runner "
                f"(it runs {COMPUTE_ACTIONS + FSDP_ACTIONS})"
            )
        if not (0 <= a.stage_index < n_stages and a.microbatch_index is not None):
            raise ValueError(f"action {a} is outside {n_stages} stages")
        if a.microbatch_index >= microbatches:
            raise ValueError(
                f"torch's {kind} action {a} needs micro-batch {a.microbatch_index} but microbatches is {microbatches}: "
                "this schedule needs more micro-batches for this (pp, V)"
            )
        key = (kind, a.stage_index, a.microbatch_index)
        if key in seen:
            raise ValueError(f"action {key} listed twice")
        seen.add(key)
        out.append(key)
    return out


# --------------------------------------------------------------------------------------------- the schedule simulator


#: ``(kind, stage)`` -> seconds of one micro-batch's action (``F``, ``I``, ``W`` or ``B``)
Costs = Mapping[Tuple[str, int], float]


@dataclass(frozen=True)
class SimAction:
    """One simulated action: when it starts and ends, and how long the rank idled before it (``gap``: since the rank's previous action
    ended, or since the step began for its first action)."""

    action: Action
    start: float
    end: float
    gap: float


@dataclass
class Simulation:
    """The result of :func:`simulate_schedule`: per rank the simulated compute actions in the order the rank runs them."""

    schedule: str
    pp: int
    V: int
    microbatches: int
    ranks: Dict[int, List[SimAction]]
    makespan: float

    def busy(self, rank: int) -> float:
        return sum(a.end - a.start for a in self.ranks[rank])

    def idle(self, rank: int) -> float:
        """The time the rank is not computing between the step's start and its end (the slowest rank's last action)."""
        return self.makespan - self.busy(rank)

    def idle_fraction(self, rank: int) -> float:
        return self.idle(rank) / self.makespan if self.makespan > 0 else 0.0

    def gaps(self, rank: int) -> Dict[Action, float]:
        """The idle time before each action of the rank that waits for a neighbour (only those; the others start at once)."""
        return {a.action: a.gap for a in self.ranks[rank] if a.gap > 0.0}


def receives(action: Action, n_stages: int, stage_rank: Mapping[int, int]) -> bool:
    """Whether the action's input comes from another rank: the forward of a stage whose previous stage is on another rank, the
    backward (``I`` or ``B``) of a stage whose next stage is. ``W`` and the FSDP actions receive nothing."""
    kind, s, _ = action
    if kind == "F":
        return s > 0 and stage_rank[s - 1] != stage_rank[s]
    if kind in ("I", "B"):
        return s < n_stages - 1 and stage_rank[s + 1] != stage_rank[s]
    return False


def stage_ranks(pp: int, V: int, schedule: str) -> Dict[int, int]:
    """Stage index -> pipeline rank for the schedule's placement."""
    placement = SCHEDULES[schedule]
    return {s: r for r in range(pp) for s in virtual_stage_ids(pp, V, r, placement)}


def _comm_lists(schedule: str, pp: int, V: int, microbatches: int) -> Dict[int, list]:
    """Torch's per-rank action lists of ``(pp, V, M)`` with the pipeline's sends and receives, as its runtime lowers them
    (``_add_send_recv``, ``_add_wait_send``): the compute actions of :func:`torch_pipeline_order` with ``SEND_F`` / ``SEND_B`` after
    the compute that makes them, ``RECV_F`` / ``RECV_B`` before the compute that needs them and ``WAIT_SEND_F`` / ``WAIT_SEND_B``.
    """
    require_torch_pipelining()  # a torch without the lowering passes is refused by name, not by an ImportError of torch
    rank_of = stage_ranks(pp, V, schedule)
    _bare_schedule(schedule, pp, V, microbatches)  # the refusals of the schedule (M against pp)
    try:
        from torch.distributed.pipelining.schedules import (
            _add_send_recv,
            _add_wait_send,
            _ComputationType,
        )

        if schedule == "1f1b":
            keep = (_ComputationType.FORWARD, _ComputationType.FULL_BACKWARD)
            compute = {
                r: [a for a in _one_f_one_b_actions(pp, microbatches, r) if a.computation_type in keep]
                for r in range(pp)
            }
        else:
            obj = _bare_schedule(schedule, pp, V, microbatches)
            compute = {
                r: [a for a in obj._calculate_single_rank_operations(r) if a is not None] for r in range(pp)
            }
        return _add_wait_send(_add_send_recv(compute, lambda s: rank_of[s], pp * V))
    except (AttributeError, ImportError) as exc:  # a torch without these lowering passes
        raise NotImplementedError(
            f"torch {torch.__version__} does not provide the lowered {schedule} action list the simulator reads: {exc}"
        ) from exc


def simulate_schedule(
    schedule: str,
    pp: int,
    V: int,
    microbatches: int,
    costs: Optional[Callable[[str, int], float]] = None,
    p2p: float = 0.0,
    jitter: float = 0.0,
    seed: int = 0,
    lockstep: bool = False,
) -> Simulation:
    """Run torch's per-rank action lists of ``(pp, V, M)`` against each other, each action with its cost. A rank runs its actions one at
    a time in list order; an action starts when the rank is free and its input exists.

    Default (the one ``timing: replay`` uses): a send takes no rank time and the data is there ``p2p`` seconds after the sending
    compute ended (the receive is not a blocking step: the real stage posts it ahead and waits for it only where the data is used); a
    stage whose previous (next) stage is on the same rank takes the local hand-over at once (the V turn). The only idle time is before a
    compute action that receives (:func:`receives`): the forward of a stage whose previous stage is on another rank, the ``I`` or
    ``B`` of a stage whose next stage is. ``costs(kind, stage)`` is the time of one action (``F``, ``I``, ``W``, ``B``). ``jitter`` > 0
    multiplies each action's cost by ``exp(N(0, jitter))`` drawn from a generator seeded by ``(seed, action)``: the same inputs give the
    same simulation on any host.

    ``lockstep=True`` is torch's own simulator's model (``_simulate_comms_compute``): every action of the lowered list, the sends,
    receives and send waits included, is one unit step, a receive waits for the matching send to have started and a send wait for the
    matching receive to have started; ``costs`` and ``p2p`` are not read. The start step of every action then equals the step torch's
    simulator puts it at (tested), which is what ties this engine to torch's.

    Raises ``ValueError`` on a deadlock (an action whose input never comes), and the ``NotImplementedError`` of
    :func:`require_torch_pipelining` on a torch that lacks the lowering this reads.
    """
    require_torch_pipelining()  # reads the send and receive kinds first: refuse a torch without them by name
    from torch.distributed.pipelining.schedules import _ComputationType as CT

    if jitter < 0.0:
        raise ValueError(f"jitter must be >= 0, got {jitter}")
    if costs is None and not lockstep:
        raise ValueError("simulate_schedule needs costs (or lockstep=True)")
    n = pp * V
    rank_of = stage_ranks(pp, V, schedule)
    comm_types = (CT.RECV_F, CT.RECV_B, CT.WAIT_SEND_F, CT.WAIT_SEND_B)
    lists = {
        r: [a for a in acts if lockstep or a.computation_type not in comm_types]
        for r, acts in _comm_lists(schedule, pp, V, microbatches).items()
    }
    kind_of = {
        CT.FORWARD: "F",
        CT.BACKWARD_INPUT: "I",
        CT.BACKWARD_WEIGHT: "W",
        CT.FULL_BACKWARD: "B",
    }

    def duration(a: Any) -> float:
        kind = kind_of.get(a.computation_type)
        if lockstep:
            return 1.0
        if kind is None:  # a send: no rank time
            return 0.0
        d = float(costs(kind, a.stage_index))
        if d < 0.0:
            raise ValueError(f"the cost of {kind} of stage {a.stage_index} is negative ({d})")
        if jitter > 0.0:
            gen = torch.Generator().manual_seed(
                name_seed(int(seed), f"jitter:{kind}:{a.stage_index}:{a.microbatch_index}")
            )
            d *= float(torch.exp(jitter * torch.randn(1, generator=gen, dtype=torch.float64)))
        return d

    start: Dict[Tuple[Any, int, int], float] = {}
    end: Dict[Tuple[Any, int, int], float] = {}

    def key(t: Any, s: int, mb: int) -> Tuple[Any, int, int]:
        return (t, s, mb)

    def backward_done(s: int, mb: int) -> Optional[Tuple[Any, int, int]]:
        for t in (CT.BACKWARD_INPUT, CT.FULL_BACKWARD):
            if key(t, s, mb) in end:
                return key(t, s, mb)
        return None

    def ready_time(r: int, a: Any) -> Optional[float]:
        """When the input of ``a`` is there; ``None`` while a producer has not run yet."""
        t, s, mb = a.computation_type, a.stage_index, a.microbatch_index
        deps: List[Tuple[Tuple[Any, int, int], bool, float]] = (
            []
        )  # (producer, its start (else end) counts, latency)
        if t == CT.FORWARD and s > 0:
            if rank_of[s - 1] == r:
                deps.append((key(CT.FORWARD, s - 1, mb), False, 0.0))
            elif lockstep:
                deps.append((key(CT.RECV_F, s, mb), False, 0.0))
            else:
                deps.append((key(CT.SEND_F, s - 1, mb), False, p2p))
        elif t in (CT.BACKWARD_INPUT, CT.FULL_BACKWARD) and s < n - 1:
            if rank_of[s + 1] == r:
                nxt = backward_done(s + 1, mb)
                if nxt is None:
                    return None
                deps.append((nxt, False, 0.0))
            elif lockstep:
                deps.append((key(CT.RECV_B, s, mb), False, 0.0))
            else:
                deps.append((key(CT.SEND_B, s + 1, mb), False, p2p))
        elif t == CT.SEND_F:
            deps.append((key(CT.FORWARD, s, mb), False, 0.0))
        elif t == CT.SEND_B:
            own = backward_done(s, mb)
            if own is None:
                return None
            deps.append((own, False, 0.0))
        elif t == CT.RECV_F:
            deps.append((key(CT.SEND_F, s - 1, mb), True, 0.0))
        elif t == CT.RECV_B:
            deps.append((key(CT.SEND_B, s + 1, mb), True, 0.0))
        elif t == CT.WAIT_SEND_F:
            deps += [(key(CT.SEND_F, s, mb), False, 0.0), (key(CT.RECV_F, s + 1, mb), True, 0.0)]
        elif t == CT.WAIT_SEND_B:
            deps += [(key(CT.SEND_B, s, mb), False, 0.0), (key(CT.RECV_B, s - 1, mb), True, 0.0)]
        elif t not in (CT.BACKWARD_WEIGHT, CT.FORWARD, CT.BACKWARD_INPUT, CT.FULL_BACKWARD):
            raise ValueError(f"the simulator does not handle the action {a}")
        out = 0.0
        for producer, use_start, latency in deps:
            table = start if use_start else end
            if producer not in table:
                return None
            out = max(out, table[producer] + latency)
        return out

    pos = {r: 0 for r in range(pp)}
    free = {r: 0.0 for r in range(pp)}
    out_actions: Dict[int, List[SimAction]] = {r: [] for r in range(pp)}
    remaining = sum(len(v) for v in lists.values())
    while remaining:
        progressed = False
        for r in range(pp):
            while pos[r] < len(lists[r]):
                a = lists[r][pos[r]]
                ready = ready_time(r, a)
                if ready is None:
                    break
                begin = max(free[r], ready)
                finish = begin + duration(a)
                k = key(a.computation_type, a.stage_index, a.microbatch_index)
                start[k], end[k] = begin, finish
                kind = kind_of.get(a.computation_type, a.computation_type.value)
                compute = a.computation_type in kind_of
                if compute or lockstep:
                    if (
                        not lockstep
                        and begin > free[r]
                        and not receives((kind, a.stage_index, None), n, rank_of)
                    ):
                        raise AssertionError(
                            f"{a} waits {begin - free[r]} s on rank {r} but receives nothing"
                        )
                    out_actions[r].append(
                        SimAction((kind, a.stage_index, a.microbatch_index), begin, finish, begin - free[r])
                    )
                free[r] = finish
                pos[r] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            stuck = {r: lists[r][pos[r]] for r in range(pp) if pos[r] < len(lists[r])}
            raise ValueError(f"the schedule does not progress: next actions {stuck}")
    return Simulation(schedule, pp, V, microbatches, out_actions, max(free.values()))


def cost_table(times: Sequence[Tuple[Action, float]], n_stages: int) -> Dict[Tuple[str, int], float]:
    """The cost of one micro-batch's ``F``, ``I``, ``W`` and ``B`` per stage from a step's ``(action, seconds)`` records (a
    ``SliceResult.times`` of a ``timing: free`` step): the median over the micro-batches. A kind of a stage the records do not hold
    (another rank's stage) gets the mean of the stages that have it: the slice measures one rank, and without a measurement of the
    others it assumes they cost the same on average. Pass the measured costs of every stage as ``costs=`` to say otherwise.
    """
    import statistics

    by_key: Dict[Tuple[str, int], List[float]] = {}
    for (kind, s, _), sec in times:
        if kind in COMPUTE_ACTIONS:
            by_key.setdefault((kind, s), []).append(float(sec))
    table = {k: statistics.median(v) for k, v in by_key.items()}
    for kind in {k for k, _ in table}:
        mean = sum(v for (k, _), v in table.items() if k == kind) / sum(1 for k, _ in table if k == kind)
        for s in range(n_stages):
            table.setdefault((kind, s), mean)
    return table


# --------------------------------------------------------------------------------------------- chunks


class StageChunk(nn.Module):
    """One pipeline stage of the virtual rank: the model's own stage forward (``pp_plan().forward``) over this stage's blocks. The
    slice runner's chunk and the chunk of the pipeline engine with two chunks per rank (``pp_virtual``) are this class.

    It registers only this stage's blocks (and the prologue / epilogue modules if the stage is the first / last), so
    ``parameters()`` is exactly the stage's; the parameters are the model's own objects, so a gradient lands on the model.
    The model is not registered (it would pull in the other chunk).

    ``block_names`` are the full-model names of the blocks (``transformer_blocks.3``), for :meth:`model_name`. A bare ``nn.Parameter``
    of the model (an epilogue table) is registered here as ``_own_<name>``; once the chunk is an FSDP2 root the chunk's copy is the
    sharded (and, in the forward, the gathered) parameter, so :meth:`bind_parameters` points the model's attribute at it: after the
    sharding and at the end of every step (at rest, ``model.named_parameters()`` and the chunk's parameters are the same objects), and
    in the forward (the gathered one).
    """

    def __init__(
        self,
        model: nn.Module,
        stage: int,
        blocks: Sequence[nn.Module],
        first: bool,
        last: bool,
        block_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        object.__setattr__(self, "_model", model)
        self.stage, self.first, self.last = stage, first, last
        self.blocks = nn.ModuleList(blocks)
        self.block_names = (
            tuple(block_names)
            if block_names is not None
            else tuple(f"blocks.{i}" for i in range(len(blocks)))
        )
        self._bare: Dict[str, str] = {}
        plan = model.pp_plan()
        for name in list(plan.prologue if first else ()) + list(plan.epilogue if last else ()):
            value = getattr(model, name)
            if isinstance(value, nn.Parameter):
                self.register_parameter(f"_own_{name}", value)
                self._bare[name] = f"_own_{name}"
            else:
                self.add_module(f"_own_{name}", value)

    def bind_parameters(self) -> None:
        """Point the model's bare parameters (an epilogue table) at this chunk's own entries, which are the sharded parameters at
        rest and the gathered ones inside a forward once the chunk is an FSDP2 root. Without it the model keeps the parameter
        object it had before the sharding, which no longer takes part in the step: an optimizer, a clip, a checkpoint or a
        memory count that reads ``model.named_parameters()`` would see a stale tensor."""
        for name, own in self._bare.items():
            self._model._parameters[name] = self._parameters[own]

    def forward(self, *carry, shape, **extra):
        model = self._model
        self.bind_parameters()  # the stage forward reads the gathered parameter
        return model.pp_plan().forward(model, list(self.blocks), carry, shape, self.first, self.last, **extra)

    def fsdp_wrap_units(self):
        """The model's FSDP wrap units that are blocks of this chunk (``fsdp.apply_fsdp`` asks the module it wraps)."""
        mine = {id(b) for b in self.blocks}
        return [u for u in self._model.fsdp_wrap_units() if id(u) in mine]

    def model_name(self, name: str) -> str:
        """The full-model name of one of this chunk's parameter names."""
        name = name.replace("_checkpoint_wrapped_module.", "")
        if name.startswith("_own_"):
            return name[len("_own_") :]
        if name.startswith("blocks."):
            index, _, rest = name[len("blocks.") :].partition(".")
            return f"{self.block_names[int(index)]}.{rest}" if rest else self.block_names[int(index)]
        return name

    def named_model_parameters(self):
        """``(full-model name, parameter)`` of this stage (the sharded parameters when the chunk is an FSDP2 root)."""
        for n, p in self.named_parameters():
            yield self.model_name(n), p


def stage_chunks(model: nn.Module, cfg: SliceConfig) -> List[StageChunk]:
    """The chunk modules of virtual rank ``cfg.rank``, in the order of ``cfg.stage_ids()``. ``model`` is the result of
    :func:`pp.build_virtual_stage` for the same ``(pp, V, rank, placement)`` (materialised or on meta)."""
    return chunks_of_stages(model, cfg.stage_ids(), cfg.n_stages)


def chunks_of_stages(
    model: nn.Module, stages: Sequence[int], n_stages: int, needs: str = "the slice"
) -> List[StageChunk]:
    """The chunk modules of the ``stages`` (of ``n_stages``) that ``model`` keeps, in the order of ``stages``. ``model`` is the result
    of :func:`pp.build_virtual_stage` for those stages. One function for the slice (:func:`stage_chunks`) and for the pipeline engine
    with two chunks per rank (``pp_virtual.build_virtual_rank``, ``needs="this rank"``)."""
    if getattr(model, "pp_stages", None) != tuple(sorted(stages)):
        raise ValueError(
            f"the model keeps the stages {getattr(model, 'pp_stages', None)}, {needs} needs {sorted(stages)}: "
            "build it with pp.build_virtual_stage for the same pp, V, rank and schedule"
        )
    plan = model.pp_plan()
    layout = model.pp_layout
    flat = [
        (f"{name}.{key}", blk) for name in _block_lists(plan) for key, blk in getattr(model, name).items()
    ]
    owned = sorted(g for s in stages for g in layout[s])
    if len(flat) != len(owned):
        raise ValueError(
            f"the model holds {len(flat)} blocks, the layout of stages {list(stages)} owns {len(owned)}"
        )
    by_global = dict(zip(owned, flat))
    return [
        StageChunk(
            model,
            s,
            [by_global[g][1] for g in layout[s]],
            s == 0,
            s == n_stages - 1,
            [by_global[g][0] for g in layout[s]],
        )
        for s in stages
    ]


def chunk_named_parameters(chunks: Sequence[StageChunk]):
    """``(full-model name, parameter)`` of the stages in ``chunks`` (:meth:`SliceRunner.named_parameters`)."""
    for chunk in chunks:
        yield from chunk.named_model_parameters()


def _refuse_unwired_mesh(pmesh: Any) -> None:
    """The chunks are sharded with ``fsdp.apply_fsdp`` over ``pmesh.fsdp_mesh`` only. Expert parallelism (the experts' own shard
    mesh and divide factor), tensor parallelism, hybrid sharding and context parallelism are not wired into it yet, and each would
    shard or reduce wrongly without an error."""
    dims = pmesh.dims
    unwired = []
    if getattr(pmesh, "ep_mesh", None) is not None:
        unwired.append("expert parallelism (ep_size > 1)")
    if dims.tp > 1:
        unwired.append(f"tensor parallelism (tp {dims.tp})")
    if dims.dp_replicate > 1:
        unwired.append(f"hybrid sharding (dp_replicate {dims.dp_replicate})")
    if dims.cp > 1:
        unwired.append(f"context parallelism (cp {dims.cp})")
    if unwired:
        raise NotImplementedError(
            "the slice runner shards the chunks over the data-parallel shard group only; not supported yet with "
            + ", ".join(unwired)
        )


def _refuse_split_backward_with_resharding(chunks: Sequence[StageChunk], actions: Sequence[Action]) -> None:
    """The zero-bubble V runs each backward as ``I`` (the input half) and ``W`` (the weight half). Torch's ``stage_backward_input``
    reads the stage's parameters before FSDP2's pre-backward hook gathers them again, so a unit that resharded after its forward
    still holds its sharded parameters then; their gradient accumulators are not in the autograd graph (it holds the gathered ones),
    torch builds no weight-gradient group for them and ``W`` does nothing, without an error. Measured on the CPU (PP2 x V2, tiny Wan,
    reshard true against false): the loss stage ended with no gradient at all, the other stages with a gradient on every parameter
    but a relative L2 error of 0.53 and 0.78. The real pipeline loses them too, so the slice would replay the hole and time a step
    without that work: refuse the combination. A unit counts when it reshards after its forward at set-up: the wrap units
    (``reshard_after_forward`` unless ``no_reshard_units`` keeps them gathered) and the chunk's root (``reshard_root_after_forward``,
    unset: ``reshard_after_forward``). Both routes land here: ``fsdp=`` (the runner shards) and ``chunks=`` (already sharded).
    """
    if not any(kind == "I" for kind, _, _ in actions):
        return
    from torch.distributed.fsdp import FSDPModule

    units = []
    for chunk in chunks:
        for name, module in chunk.named_modules():
            if isinstance(module, FSDPModule):
                group = getattr(module._get_fsdp_state(), "_fsdp_param_group", None)
                if group is not None and getattr(group, "_reshard_after_forward", False):
                    units.append(f"stage {chunk.stage} {name or 'root'}")
    if units:
        raise ValueError(
            "the schedule splits each backward into I and W, which torch's FSDP2 stage cannot do for a unit that reshards after its "
            "forward (the weight half finds no parameters to differentiate and the gradients silently go missing). Units that "
            f"reshard: {', '.join(units[:6])}{' ...' if len(units) > 6 else ''}. Set primus_diffusion_parallel.reshard_after_forward: "
            "false (the default of a pipeline run), and leave primus_diffusion_parallel.reshard_root_after_forward unset or false; "
            "primus_diffusion_parallel.no_reshard_units keeps single wrap units gathered instead"
        )


def shard_chunks(chunks: Sequence[StageChunk], pmesh: Any, **policy: Any) -> List[StageChunk]:
    """Make every chunk its own FSDP2 root (the virtual-pipeline pattern: one root per stage), with the engine's wrap units and
    policy: ``fsdp.apply_fsdp(chunk, pmesh, **policy)`` (``autocast_dtype``, ``reshard_after_forward``, ``bf16_all_gather``,
    ``reduce_dtype``, ``reshard_root_after_forward``, ``no_reshard_units``). ``pmesh`` is the parallel mesh whose ``fsdp_mesh``
    the parameters are sharded over. Returns the chunks."""
    from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp

    for chunk in chunks:
        apply_fsdp(chunk, pmesh, **policy)
        chunk.bind_parameters()  # the model's bare parameters are the chunk's shards from here on
    return list(chunks)


def cp_local_signature(
    signature: Sequence[Tuple[Tuple[int, ...], torch.dtype]],
    cp: int,
    split_dims: Any = None,
) -> Tuple[Tuple[Tuple[int, ...], torch.dtype], ...]:
    """The carry signature one rank of a context-parallel group holds: the axis ``split_dims[i]`` of tensor ``i`` is divided by
    ``cp`` (``None``: that tensor is not split, e.g. the timestep embedding). The model's context-parallel plan decides which
    tensors and axes are split (Nucleus and Wan: only the image tokens, axis 1; the Nucleus text is split again inside every block, so it travels between
    stages at its full length), so with ``cp > 1``
    the caller passes them; there is no guess. ``cp == 1`` returns the signature unchanged.

    ``split_dims`` may also be a callable ``(signature, cp) -> signature``: the single hook point for a model that provides its own
    CP-local carry function (it is called only for ``cp > 1`` and replaces the axis rule)."""
    signature = tuple((tuple(shape), dtype) for shape, dtype in signature)
    if cp == 1:
        return signature
    if callable(split_dims):
        return tuple((tuple(shape), dtype) for shape, dtype in split_dims(signature, cp))
    if split_dims is None:
        raise ValueError(
            f"cp {cp}: the carry is the CP-local shape, so cp_split_dims (the sequence axis of each carried tensor the "
            "model's context-parallel plan splits, None for the others) is needed"
        )
    if len(split_dims) != len(signature):
        raise ValueError(f"cp_split_dims has {len(split_dims)} entries for {len(signature)} carried tensors")
    out = []
    for i, ((shape, dtype), dim) in enumerate(zip(signature, split_dims)):
        if dim is not None:
            if not -len(shape) <= dim < len(shape):
                raise ValueError(f"carried tensor {i} has shape {shape}: no axis {dim} to split")
            if shape[dim % len(shape)] % cp:
                raise ValueError(
                    f"carried tensor {i} has {shape[dim % len(shape)]} entries on axis {dim}, which does not divide over cp {cp}"
                )
            dim %= len(shape)
            shape = shape[:dim] + (shape[dim] // cp,) + shape[dim + 1 :]
        out.append((shape, dtype))
    return tuple(out)


def carry_meta_from_prologue(
    model: nn.Module,
    first_args: Sequence[torch.Tensor],
    shape: Sequence[int],
    extra: Optional[Mapping[str, Any]] = None,
    cp: int = 1,
    cp_split_dims: Any = None,
) -> Tuple[Tuple[Tuple[int, ...], torch.dtype], ...]:
    """The ``(shape, dtype)`` of each tensor stage 0 hands to stage 1, from a model that still has its prologue (a full model on
    ``meta`` built for this purpose, or the stage-0 owner's own model) and the first stage's inputs (``first_args``, on ``meta`` or real;
    full sequence). The stage forward runs with no blocks: the carry is what the prologue makes, and with ``cp > 1`` the CP-local
    signature of it (:func:`cp_local_signature`). A slice of a rank without stage 0 passes this as ``carry_meta``.
    """
    plan = model.pp_plan()
    with torch.no_grad():
        out = plan.forward(model, [], tuple(first_args), tuple(shape), True, False, **dict(extra or {}))
    return cp_local_signature(_signature(tuple(out)), cp, cp_split_dims)


# --------------------------------------------------------------------------------------------- neighbours


def _signature(
    tensors: Sequence[Optional[torch.Tensor]],
) -> Tuple[Optional[Tuple[Tuple[int, ...], torch.dtype]], ...]:
    """``(shape, dtype)`` per tensor; ``None`` for an absent (``None``) gradient slot."""
    return tuple(None if t is None else (tuple(t.shape), t.dtype) for t in tensors)


@dataclass
class Recording:
    """What a real pipeline delivered to one rank: the carry each non-first stage received from a stage of another rank and the
    gradient each non-last stage received from a stage of another rank, per micro-batch. Saved with ``torch.save`` (tensors only).
    """

    pp: int
    V: int
    rank: int
    schedule: str
    microbatches: int
    forward: Dict[Tuple[int, int], Carry] = field(default_factory=dict)  #: (stage, mb) -> activations
    backward: Dict[Tuple[int, int], Carry] = field(default_factory=dict)  #: (stage, mb) -> gradients
    #: the squared global gradient norm of the recorded step (the real pipeline's all-reduced value), which a replaying slice clips
    #: with; ``None`` when the recording does not carry it
    grad_norm_sq: Optional[float] = None
    #: the (1-based) step of the real run the recording is of, and the data-parallel size, expert-parallel size and context-parallel size
    #: it was taken at; ``None`` when not recorded (an older file, or a recorder used directly): a replaying trainer compares what is set
    step: Optional[int] = None
    dp_size: Optional[int] = None
    ep: Optional[int] = None
    cp: Optional[int] = None

    def snapshot(self, cpu: bool = False) -> "Recording":
        """A copy that later steps of the recorder do not change. ``cpu``: the tensors are host copies (the recorder's own can then be
        dropped)."""

        def host(table):
            return {k: tuple(None if t is None else t.detach().cpu() for t in v) for k, v in table.items()}

        return Recording(
            self.pp,
            self.V,
            self.rank,
            self.schedule,
            self.microbatches,
            host(self.forward) if cpu else dict(self.forward),
            host(self.backward) if cpu else dict(self.backward),
            self.grad_norm_sq,
            self.step,
            self.dp_size,
            self.ep,
            self.cp,
        )

    def pin_memory(self) -> "Recording":
        """Put the host tensors in page-locked memory, in place, and return ``self`` (a tensor that is pinned already stays). A copy
        from pinned memory to a CUDA device is an asynchronous DMA on the current stream; from pageable memory it blocks the host
        until the stream has drained (:class:`ReplayNeighbours` refuses it). A tensor is replaced right after its copy is made, so the
        host holds one more tensor than the recording, not a second recording."""

        def pin(table):
            for key in list(table):
                table[key] = tuple(
                    None if t is None else (t if t.is_pinned() else t.pin_memory()) for t in table[key]
                )

        pin(self.forward)
        pin(self.backward)
        return self

    def save(self, path: str) -> None:
        def pack(table):
            return {
                f"{s}/{m}": tuple(None if t is None else t.detach().cpu() for t in v)
                for (s, m), v in table.items()
            }

        torch.save(
            {
                "layout": [self.pp, self.V, self.rank, self.schedule, self.microbatches],
                "forward": pack(self.forward),
                "backward": pack(self.backward),
                "grad_norm_sq": self.grad_norm_sq,
                "step": self.step,
                "data_layout": {"dp_size": self.dp_size, "ep": self.ep, "cp": self.cp},
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "Recording":
        blob = torch.load(path, weights_only=True, map_location="cpu")

        def unpack(table):
            return {tuple(int(i) for i in k.split("/")): tuple(v) for k, v in table.items()}

        pp, virtual, rank, schedule, micro = blob["layout"]
        return cls(
            pp,
            virtual,
            rank,
            schedule,
            micro,
            unpack(blob["forward"]),
            unpack(blob["backward"]),
            blob.get("grad_norm_sq"),
            blob.get("step"),
            (blob.get("data_layout") or {}).get("dp_size"),
            (blob.get("data_layout") or {}).get("ep"),
            (blob.get("data_layout") or {}).get("cp"),
        )

    def carry_meta(self) -> Optional[Tuple[Tuple[Tuple[int, ...], torch.dtype], ...]]:
        """The one signature of every recorded activation and gradient (``None`` when nothing was recorded)."""
        sigs = {_signature(v) for v in list(self.forward.values()) + list(self.backward.values())}
        if not sigs:
            return None
        # a ``None`` gradient slot says nothing about its tensor: the other records decide it
        width = {len(sig) for sig in sigs}
        slots = [{sig[i] for sig in sigs if sig[i] is not None} for i in range(min(width))]
        if len(width) > 1 or any(len(slot) != 1 for slot in slots):
            raise ValueError(
                f"the recording holds {len(sigs)} different carry signatures; the slice runner needs one (the same "
                "shapes at every stage boundary)"
            )
        return tuple(next(iter(slot)) for slot in slots)


class Neighbours:
    """What stands in for the other pipeline ranks. SENDs are dropped by default."""

    def recv_forward(self, stage: int, mb: int) -> Carry:  # pragma: no cover - interface
        raise NotImplementedError

    def recv_backward(self, stage: int, mb: int) -> Carry:  # pragma: no cover - interface
        raise NotImplementedError

    def send_forward(self, stage: int, mb: int, outputs: Carry) -> None:
        return None

    def send_backward(self, stage: int, mb: int, grads: Sequence[Optional[torch.Tensor]]) -> None:
        return None


class SyntheticNeighbours(Neighbours):
    """A seeded carry (and gradient) of the exact shape and dtype for every receive. Floating tensors are ``N(0, 1)`` drawn on the
    CPU from a generator seeded by ``(seed, kind, stage, micro-batch)`` (the same values on any device); other dtypes are zeros.
    """

    def __init__(self, carry_meta, seed: int = 0, device: Any = "cpu"):
        self.meta = tuple(carry_meta)
        self.seed = int(seed)
        self.device = torch.device(device)

    def _make(self, kind: str, stage: int, mb: int) -> Carry:
        out = []
        for i, (shape, dtype) in enumerate(self.meta):
            if dtype.is_floating_point:
                gen = torch.Generator().manual_seed(name_seed(self.seed, f"{kind}:{stage}:{mb}:{i}"))
                t = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
            else:
                t = torch.zeros(shape, dtype=dtype)
            out.append(t.to(self.device))
        return tuple(out)

    def recv_forward(self, stage: int, mb: int) -> Carry:
        return self._make("F", stage, mb)

    def recv_backward(self, stage: int, mb: int) -> Carry:
        return self._make("B", stage, mb)


class ReplayNeighbours(Neighbours):
    """The tensors of a :class:`Recording`, by (stage, micro-batch). On the CPU a receive is a copy of the recorded tensor. On a CUDA
    device it is a ``non_blocking`` copy of the recorded tensor, which must be in pinned host memory (:meth:`Recording.pin_memory`; a
    pageable source is refused): an asynchronous DMA ordered on the current stream, no CPU copy and no wait of the host for the stream.
    Each receive gets its own new device tensor of the recorded size, as the real stage's receive buffer does.
    """

    def __init__(self, recording: Recording, device: Any = "cpu"):
        self.recording = recording
        self.device = torch.device(device)

    def _get(self, table, kind: str, stage: int, mb: int) -> Carry:
        try:
            tensors = table[(stage, mb)]
        except KeyError:
            raise KeyError(
                f"the recording of virtual rank {self.recording.rank} has no {kind} tensors for stage {stage}, "
                f"micro-batch {mb}: record the real pipeline with the same pp, V, schedule and microbatches"
            ) from None
        if self.device.type != "cuda":
            return tuple(None if t is None else t.detach().clone().to(self.device) for t in tensors)
        for t in tensors:  # every source is checked before the first copy is issued
            if t is not None and not t.is_pinned():
                raise ValueError(
                    f"the recorded {kind} tensor of stage {stage}, micro-batch {mb} is in pageable host memory: a copy from it to "
                    f"{self.device} blocks the host until the stream has drained and leaves the GPU idle at the start of the next "
                    "action, which the real stage's receive does not. Pin the recording first (Recording.pin_memory(); the "
                    "trainer's slice run does it when it reads the file)"
                )
        return tuple(None if t is None else t.detach().to(self.device, non_blocking=True) for t in tensors)

    def recv_forward(self, stage: int, mb: int) -> Carry:
        return self._get(self.recording.forward, "forward", stage, mb)

    def recv_backward(self, stage: int, mb: int) -> Carry:
        return self._get(self.recording.backward, "backward", stage, mb)


class TrafficNeighbours(SyntheticNeighbours):
    """:class:`SyntheticNeighbours` plus the real point-to-point traffic of the pipeline between the two ranks of a pair of the slice's
    world (``neighbours: traffic``). What the stage computes on is the synthetic carry (values and shapes exactly as ``synthetic``:
    the traffic carries no numerics); next to it every send and receive the real pipeline's rank makes is made for real, with the same
    tensors' dtype, shape and count, on ``group`` (a communicator of its own, the pair's): the real pipeline sends the stage's output
    (activations forward, the input gradients backward, a missing gradient is not sent) and receives into buffers of the carry's
    signature.

    The pair is symmetric: both ranks run the same stage and the same schedule, so they reach the same send and receive points together.
    The rank with pair rank 0 plays the real pipeline's rank (it sends at the send points and receives at the receive points); pair rank 1
    plays the neighbour's side of each message (it receives what the other sends and sends what the other receives). Every message has
    a sender and a receiver at the same point of both schedules, in the same order, so the two ranks' operation sequences complement
    each other and cannot deadlock. A rank sends at the points where the real one sends and receives where it receives (or the
    reverse), so a rank moves as many bytes as the real rank does; its received data is scratch and is dropped.

    A receive is done in :meth:`recv_forward` / :meth:`recv_backward` (before the action's timer starts, as the carry's own receive is);
    a send is queued by :meth:`send_forward` / :meth:`send_backward` and posted by :meth:`post_sends`, which the runner calls after the
    action's record is closed (the real pipeline's sends are separate actions, outside the stage's forward and backward). :meth:`finish`
    waits for every send at the end of the step. ``log`` is the step's ``(direction, kind, stage, micro-batch) -> ((dtype, shape), ...)``
    of the messages of the real role, the same key and value :class:`PipelineRecorder` writes in ``p2p`` for a real pipeline.

    The receive of the made-up carry is the synthetic one (a CPU draw and a blocking copy): while that stays, traffic is for checking the
    traffic and not for timing a stage on a GPU.
    """

    def __init__(self, carry_meta, seed: int = 0, device: Any = "cpu", group: Any = None):
        super().__init__(carry_meta, seed, device)
        import torch.distributed as dist

        if group is None:
            raise ValueError("neighbours: traffic needs the pair's process group (two ranks)")
        if dist.get_world_size(group) != 2:
            raise ValueError(
                f"neighbours: traffic runs between the two ranks of a pair, its process group has {dist.get_world_size(group)}"
            )
        self.group = group
        me = dist.get_rank(group)
        self.mirror = me == 1  #: plays the neighbour's side of every message
        self.peer = dist.get_global_rank(group, 1 - me)
        self._tagged = dist.get_backend(group) == "gloo"  # NCCL / RCCL match by order and ignore the tag
        self.log: Dict[Tuple[str, str, int, int], Tuple[Tuple[torch.dtype, Tuple[int, ...]], ...]] = {}
        #: operations and bytes this rank moved since it was made: ``{"send": [ops, bytes], "recv": [ops, bytes]}``
        self.moved: Dict[str, List[int]] = {"send": [0, 0], "recv": [0, 0]}
        self._outbox: List[Tuple[str, int, int, Sequence[Optional[torch.Tensor]]]] = []
        self._pending: List[Any] = []
        self._index = 0

    def _message(self, direction: str, kind: str, stage: int, mb: int, tensors) -> None:
        """One message of the real role (``direction`` ``send`` or ``recv``): this rank sends it when its role is the sender's."""
        import torch.distributed as dist

        tensors = [t for t in tensors if t is not None]
        self.log[(direction, kind, stage, mb)] = tuple((t.dtype, tuple(t.shape)) for t in tensors)
        sending = (direction == "send") != self.mirror
        waits = []
        for t in tensors:
            tag = self._index if self._tagged else 0
            self._index += 1
            nbytes = t.numel() * t.element_size()
            if sending:
                self._pending.append(
                    dist.isend(t.detach().contiguous(), self.peer, group=self.group, tag=tag)
                )
                self.moved["send"][0] += 1
                self.moved["send"][1] += nbytes
            else:
                scratch = torch.empty_like(t.detach())
                waits.append((dist.irecv(scratch, self.peer, group=self.group, tag=tag), scratch))
                self.moved["recv"][0] += 1
                self.moved["recv"][1] += nbytes
        for work, _ in waits:
            work.wait()  # the data is there before the action that uses the receive (a stream wait on a GPU)

    def recv_forward(self, stage: int, mb: int) -> Carry:
        carry = super().recv_forward(stage, mb)
        self._message("recv", "F", stage, mb, carry)
        return carry

    def recv_backward(self, stage: int, mb: int) -> Carry:
        carry = super().recv_backward(stage, mb)
        self._message("recv", "B", stage, mb, carry)
        return carry

    def send_forward(self, stage: int, mb: int, outputs: Carry) -> None:
        self._outbox.append(("F", stage, mb, outputs))

    def send_backward(self, stage: int, mb: int, grads: Sequence[Optional[torch.Tensor]]) -> None:
        self._outbox.append(("B", stage, mb, grads))

    def post_sends(self) -> None:
        """Post the sends the action that has just ended queued."""
        outbox, self._outbox = self._outbox, []
        for kind, stage, mb, tensors in outbox:
            self._message("send", kind, stage, mb, tensors)

    def finish(self) -> Dict[Tuple[str, str, int, int], Tuple[Tuple[torch.dtype, Tuple[int, ...]], ...]]:
        """Wait for every send of the step; return the step's message log and start a new one."""
        self.post_sends()
        for work in self._pending:
            work.wait()
        self._pending, self._index = [], 0
        log, self.log = self.log, {}
        return log


def p2p_bytes(log) -> Dict[str, List[int]]:
    """``{"send": [messages' tensors, bytes], "recv": [...]}`` of a message log (:attr:`TrafficNeighbours.log`,
    :attr:`PipelineRecorder.p2p`, :attr:`SliceResult.p2p`)."""
    out = {"send": [0, 0], "recv": [0, 0]}
    for (direction, _, _, _), sig in log.items():
        for dtype, shape in sig:
            n = 1
            for d in shape:
                n *= d
            out[direction][0] += 1
            out[direction][1] += n * torch.empty((), dtype=dtype).element_size()
    return out


# --------------------------------------------------------------------------------------------- recorder


class PipelineRecorder:
    """Attach to the real ``PipelineStage`` objects of one rank of a real pipeline to record (1) what the rank received from stages
    of other ranks (activations and gradients, taken where the stage retrieves them) and (2) the order in which it ran
    its compute actions and, for FSDP2 stages, the start and end of each gradient reduction. ``recording()`` is what :class:`ReplayNeighbours` replays; ``trace`` is what the slice's action order is
    compared to. The wrappers change no value."""

    def __init__(self, pp: int, V: int, rank: int, schedule: str, microbatches: int):
        require_torch_pipelining()
        self.rec = Recording(pp, V, rank, schedule, microbatches)
        self.trace: List[Action] = []
        #: the point-to-point messages the stage made, ``(direction, kind, stage, micro-batch) -> ((dtype, shape), ...)``: ``direction``
        #: ``send`` or ``recv``, ``kind`` ``F`` (activations) or ``B`` (gradients), one entry per tensor of the message (a step's
        #: entries replace the previous step's); what ``neighbours: traffic`` is compared to (:attr:`TrafficNeighbours.log`)
        self.p2p: Dict[Tuple[str, str, int, int], Tuple[Tuple[torch.dtype, Tuple[int, ...]], ...]] = {}
        #: while False the wrappers keep the trace but copy no tensor (a trainer records the steps after its warm-up)
        self.active = True

    def attach(self, stages: Sequence[Any]) -> "PipelineRecorder":
        local = {s.stage_index for s in stages}
        for st in stages:
            self._wrap(st, local)
        return self

    def recording(self) -> Recording:
        return self.rec

    def _wrap(self, st: Any, local) -> None:
        idx = st.stage_index
        trace, rec = self.trace, self.rec
        fwd, bwd, wgt = st.forward_one_chunk, st.backward_one_chunk, st.backward_weight_one_chunk
        acts, grads = st._retrieve_recv_activations, st._retrieve_recv_grads

        def forward_one_chunk(chunk_id, *args, **kwargs):
            trace.append(("F", idx, int(chunk_id)))
            return fwd(chunk_id, *args, **kwargs)

        def backward_one_chunk(chunk_id, loss=None, full_backward=True, last_backward=False):
            trace.append(("B" if full_backward else "I", idx, int(chunk_id)))
            return bwd(chunk_id, loss=loss, full_backward=full_backward, last_backward=last_backward)

        def backward_weight_one_chunk(chunk_id, last_backward=False):
            trace.append(("W", idx, int(chunk_id)))
            return wgt(chunk_id, last_backward=last_backward)

        def retrieve_activations(chunk_id):
            out = acts(chunk_id)
            if self.active and idx - 1 not in local:
                rec.forward[(idx, int(chunk_id))] = tuple(t.detach().clone() for t in out)
            return out

        def retrieve_grads(chunk_id):
            out = grads(chunk_id)
            if self.active and idx + 1 not in local:
                rec.backward[(idx, int(chunk_id))] = tuple(
                    None if t is None else t.detach().clone() for t in out
                )
            return out

        # the FSDP2 gradient reduction (only FSDP2 stages call these): where a stage starts and ends it
        start = getattr(st, "start_gradient_reduction", None)
        wait = getattr(st, "wait_for_gradient_reduction", None)

        def start_gradient_reduction():
            trace.append(("REDUCE_GRAD", idx, None))
            return start()

        def wait_for_gradient_reduction(grad_scale_factor):
            trace.append(("WAIT_REDUCE_GRAD", idx, None))
            return wait(grad_scale_factor)

        # the stage's point-to-point operations (only the cross-rank messages reach them): what the stage sends and receives per action
        p2p = self.p2p

        def log_ops(direction, kind, fn):
            def ops_of(chunk_id, *args, **kwargs):
                ops = fn(chunk_id, *args, **kwargs)
                if ops:
                    p2p[(direction, kind, idx, int(chunk_id))] = tuple(
                        (op.tensor.dtype, tuple(op.tensor.shape)) for op in ops
                    )
                return ops

            return ops_of

        for name, direction, kind in (
            ("get_fwd_recv_ops", "recv", "F"),
            ("get_fwd_send_ops", "send", "F"),
            ("get_bwd_recv_ops", "recv", "B"),
            ("get_bwd_send_ops", "send", "B"),
        ):
            if hasattr(st, name):
                setattr(st, name, log_ops(direction, kind, getattr(st, name)))

        st.forward_one_chunk = forward_one_chunk
        st.backward_one_chunk = backward_one_chunk
        st.backward_weight_one_chunk = backward_weight_one_chunk
        if start is not None and wait is not None:
            st.start_gradient_reduction = start_gradient_reduction
            st.wait_for_gradient_reduction = wait_for_gradient_reduction
        st._retrieve_recv_activations = retrieve_activations
        st._retrieve_recv_grads = retrieve_grads


# --------------------------------------------------------------------------------------------- the runner


class ActionTimer:
    """Per-action times. On a CUDA device: a start and an end event on the current stream around each action (no synchronisation
    between actions, so actions can overlap), resolved with one synchronisation by :meth:`seconds`. Otherwise ``clock`` (default
    ``time.perf_counter``) differences. ``event`` is the CUDA event class (replaceable in tests)."""

    def __init__(
        self, device: Any = "cpu", clock: Callable[[], float] = time.perf_counter, event: Any = None
    ):
        self.cuda = torch.device(device).type == "cuda"
        self.clock = clock
        self.event = event if event is not None else (lambda: torch.cuda.Event(enable_timing=True))
        self._open: Any = None
        self._done: List[Tuple[Action, Any, Any]] = []

    def start(self) -> None:
        if self.cuda:
            ev = self.event()
            ev.record()
            self._open = ev
        else:
            self._open = self.clock()

    def stop(self, action: Action) -> None:
        if self.cuda:
            ev = self.event()
            ev.record()
            self._done.append((action, self._open, ev))
        else:
            self._done.append((action, self._open, self.clock()))
        self._open = None

    def seconds(self) -> List[Tuple[Action, float]]:
        if self.cuda and self._done:
            self._done[-1][2].synchronize()
            return [(a, t0.elapsed_time(t1) / 1000.0) for a, t0, t1 in self._done]
        return [(a, t1 - t0) for a, t0, t1 in self._done]


class HostWaiter:
    """The idle gap on the CPU: a host sleep. ``sleep`` and ``clock`` are replaceable (a fake clock in tests)."""

    def __init__(
        self, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.perf_counter
    ):
        self.sleep, self.clock = sleep, clock

    def prepare(self) -> None:
        return None

    def wait(self, seconds: float) -> None:
        if seconds > 0.0:
            self.sleep(seconds)


class DeviceWaiter:
    """The idle gap on a CUDA device: a busy wait on the current stream, so the GPU is idle for the gap as it is in the real pipeline
    while the real stage spins in the receive. The host does not sleep (it would only delay the issue of the next action, not idle the
    stream), no kernel of ours is involved and the stream is not blocked on an event: the wait is torch's own sleep op
    (``torch.cuda._sleep(cycles)``, a spin of the given number of device clock cycles), calibrated once per run to cycles per second
    with CUDA events (:meth:`prepare`). ``sleep_op`` and ``event`` are replaceable (fakes in tests).

    :meth:`measure` enqueues a wait and returns the time the stream spent on it, for a GPU screen to check the calibration against the
    gap it asked for (the runner's own record of every gap is in ``SliceResult.gaps``).
    """

    def __init__(
        self, device: Any = "cuda", sleep_op: Optional[Callable[[int], None]] = None, event: Any = None
    ):
        self.device = torch.device(device)
        self._sleep_op = sleep_op if sleep_op is not None else torch.cuda._sleep
        self._event = event if event is not None else (lambda: torch.cuda.Event(enable_timing=True))
        self.cycles_per_second: Optional[float] = None

    def _time(self, cycles: int) -> float:
        start, stop = self._event(), self._event()
        start.record()
        self._sleep_op(int(cycles))
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / 1000.0

    def prepare(self, target: float = 0.02, repeats: int = 3) -> float:
        """Calibrate (once): grow the spin until it takes ``target`` seconds, then the median cycles per second of ``repeats`` runs."""
        if self.cycles_per_second is not None:
            return self.cycles_per_second
        import statistics

        cycles = 1_000_000
        self._time(cycles)  # the first launch pays for the module load
        for _ in range(12):
            took = self._time(cycles)
            if took >= target:
                break
            cycles = int(cycles * max(2.0, 1.2 * target / max(took, 1e-6)))
        rate = statistics.median(cycles / max(self._time(cycles), 1e-9) for _ in range(repeats))
        if not rate > 0.0:
            raise RuntimeError(f"the device sleep calibration gave {rate} cycles per second")
        self.cycles_per_second = rate
        return rate

    def wait(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        if self.cycles_per_second is None:
            self.prepare()
        self._sleep_op(int(round(seconds * self.cycles_per_second)))

    def measure(self, seconds: float) -> float:
        """Enqueue a wait of ``seconds`` and return the time (s) the stream spent on it (one synchronisation)."""
        start, stop = self._event(), self._event()
        start.record()
        self.wait(seconds)
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / 1000.0


@dataclass(frozen=True)
class ReplayTiming:
    """What ``timing: replay`` simulates the pipeline with (:func:`simulate_schedule`). ``costs``: the time of one micro-batch's ``F``, ``I``,
    ``W`` or ``B`` of every stage, as a mapping ``(kind, stage) -> seconds`` or a callable ``(kind, stage) -> seconds``; ``None`` measures
    them in the ``calibration_steps`` steps that follow the first ``warmup_steps`` (all of them run without gaps): :func:`cost_table` of the
    pooled records of the calibration steps, a stage the rank does not run costing what the rank's chunks cost on average. The warm-up
    steps are not measured: on a GPU the first step carries lazy initialisation, first launches and tuning, which the real run's records
    skip as well (``record_warmup_steps``; the trainer passes that value). ``p2p``: the seconds a message takes between two ranks.
    ``jitter`` and ``seed``: a seeded spread of the action costs (0: none)."""

    costs: Any = None
    p2p: float = 0.0
    jitter: float = 0.0
    seed: int = 0
    calibration_steps: int = 1
    warmup_steps: int = 0


def _fsdp_param_groups(module: Any) -> List[Any]:
    """The FSDP2 parameter groups of the unit ``module`` (``fully_shard`` makes one per unit and mesh; torch versions keep them as a
    list or as one attribute)."""
    state = module._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:
        one = getattr(state, "_fsdp_param_group", None)
        groups = [] if one is None else [one]
    return [g for g in groups if g is not None]


def _reduce_dtype_of(group: Any, fp: Any) -> torch.dtype:
    """The dtype FSDP2 reduces ``group``'s gradient in: the policy's own (``group._reduce_dtype``); with none, the dtype the gradient has
    after the backward, which is the gather's compute dtype (``param_dtype``) or else the parameter's own dtype (``orig_dtype``).
    """
    return getattr(group, "_reduce_dtype", None) or fp.param_dtype or fp.orig_dtype


def _group_entry(label: str, group: Any) -> Optional[Tuple[str, int, torch.dtype]]:
    """``(label, elements, dtype)`` of the replicate all-reduce of one FSDP2 parameter group, or ``None`` when none of its parameters got a
    gradient (such a group does not reduce). Refuses a group that reduces in another dtype than its gradient has.
    """
    params = [fp for fp in group.fsdp_params if fp.sharded_param.grad is not None]
    if not params:
        return None
    dtype = _reduce_dtype_of(group, params[0])
    grad_dtype = params[0].sharded_param.grad.dtype
    if dtype != grad_dtype:
        raise ValueError(
            f"dp_replicas > 1: the FSDP2 parameter group {label} reduces in {dtype} but its gradient is {grad_dtype}. A real hybrid-sharded "
            f"rank then keeps the {dtype} output of the reduce-scatter until the end of the backward, next to the gradient (a gradient of the "
            "reduce dtype is a view of that output and holds nothing extra), and the slice holds no such buffer, so it would report less memory "
            "than a real rank. Use primus_diffusion_parallel.reduce_dtype: float32 with float32 parameters, or dp_replicas: 1"
        )
    return label, sum(fp.padded_sharded_param_size.numel() for fp in params), dtype


def _refuse_chunk_without_gradient(
    chunk: Any, entries: int, backward_stages: Optional[Collection[int]]
) -> None:
    """A chunk that has trainable parameters and ran a backward in the step but has no parameter group with a gradient would leave its
    replicate all-reduce out of the payload: refused, with the stage in the message."""
    if backward_stages is None or entries or chunk.stage not in backward_stages:
        return
    if any(p.requires_grad for p in chunk.parameters()):
        raise ValueError(
            f"dp_replicas > 1: stage {chunk.stage} has trainable parameters and ran a backward in this step, but none of its FSDP2 parameter "
            "groups got a gradient (the step lost the gradients of this stage; for example the zero-bubble V schedule drops the weight "
            "gradients of a unit that resharded after its forward), so the replicate all-reduce of this stage would be left out of the counts"
        )


def replicate_payload(
    chunks: Sequence[nn.Module], backward_stages: Optional[Collection[int]] = None
) -> List[Tuple[str, int, torch.dtype]]:
    """``(label, elements, dtype)`` of the all-reduce the replicate group of hybrid sharding runs, one per FSDP2 parameter group of the
    chunks that has a parameter with a gradient: the group's gradient after the reduce-scatter, i.e. the padded shard of each such parameter
    (``FSDPParam.padded_sharded_param_size``) in the group's reduce dtype (:func:`_reduce_dtype_of`). Call it after the step's gradient
    reduction (the sharded parameters' ``.grad`` are what FSDP2 reduced; a parameter without one is not reduced). Every chunk must be an
    FSDP2 root. ``backward_stages``: the stages that ran a backward in the step; a chunk of those with trainable parameters and no group with
    a gradient is refused (``None``: the step has not run, no such check)."""
    from torch.distributed.fsdp import FSDPModule

    out: List[Tuple[str, int, torch.dtype]] = []
    seen = set()
    for chunk in chunks:
        if not isinstance(chunk, FSDPModule):
            raise ValueError(
                "dp_replicas > 1 emulates the all-reduce of hybrid sharding over the gradient shards of FSDP2: every chunk must be an "
                "FSDP2 root (pass fsdp= or sharded chunks=)"
            )
        found = 0
        for name, module in chunk.named_modules():
            if not isinstance(module, FSDPModule):
                continue
            for group in _fsdp_param_groups(module):
                if id(group) in seen:
                    continue
                seen.add(id(group))
                entry = _group_entry(f"stage{getattr(chunk, 'stage', '?')}.{name or 'root'}", group)
                if entry is not None:
                    out.append(entry)
                    found += 1
        _refuse_chunk_without_gradient(chunk, found, backward_stages)
    return out


class ReplicateBuffers:
    """The data-parallel replicas of ``dp_replicas: R`` (see the module docstring). :meth:`reduce` takes a payload (:func:`replicate_payload`)
    and all-reduces one buffer per entry over ``group``, one after the other (each waited before the next), through **one scratch tensor** of
    the largest entry's bytes that it allocates (zero-filled) and frees inside the call. Nothing is held between steps: a real hybrid-sharded
    rank all-reduces the reduce-scatter output in place, and that output is the gradient, so it holds no extra buffer. ``moved`` counts the
    all-reduce operations and payload bytes issued since the object was made."""

    def __init__(
        self,
        replicas: int,
        group: Any = None,
        device: Any = "cpu",
        clock: Callable[[], float] = time.perf_counter,
        event: Any = None,
    ):
        import torch.distributed as dist

        if replicas < 2:
            raise ValueError(f"ReplicateBuffers stands for dp_replicas >= 2, got {replicas}")
        if not (dist.is_available() and dist.is_initialized()):
            raise ValueError(
                "dp_replicas > 1 runs an all-reduce over the slice's data-parallel group: initialise torch.distributed first"
            )
        self.replicas = replicas
        self.group = group if group is not None else dist.group.WORLD
        self.device = torch.device(device)
        self._clock, self._event = clock, event
        self.moved: Dict[str, int] = {"ops": 0, "bytes": 0}

    def reduce(self, payload: Sequence[Tuple[str, int, torch.dtype]]) -> Dict[str, Any]:
        """All-reduce the buffers of ``payload``. Returns ``replicas``, ``groups`` (the buffers, one all-reduce each), ``ops`` and ``bytes``
        (payload of this call), ``scratch_bytes`` (the transient peak: the scratch, freed before the call returns), ``resident_bytes`` (what
        the call leaves allocated: 0 by construction, and on a CUDA device the allocator's own count of it) and ``seconds`` (``perf_counter``
        on the CPU, CUDA events on a device)."""
        import torch.distributed as dist

        entries = [(n, d) for _, n, d in payload if n > 0]
        scratch_bytes = max((n * d.itemsize for n, d in entries), default=0)
        cuda = self.device.type == "cuda"
        before = torch.cuda.memory_allocated(self.device) if cuda else None
        timer = ActionTimer(self.device, self._clock, self._event)
        action: Action = ("DP_ALL_REDUCE", -1, None)
        moved = 0
        scratch = torch.zeros(scratch_bytes, dtype=torch.uint8, device=self.device)
        timer.start()
        for n, d in entries:
            buffer = scratch[: n * d.itemsize].view(d)
            dist.all_reduce(buffer, group=self.group, async_op=True).wait()
            moved += n * d.itemsize
            del buffer
        timer.stop(action)
        del scratch
        self.moved["ops"] += len(entries)
        self.moved["bytes"] += moved
        resident = torch.cuda.memory_allocated(self.device) - before if cuda else 0
        return dict(
            replicas=self.replicas,
            groups=len(entries),
            ops=len(entries),
            bytes=moved,
            scratch_bytes=scratch_bytes,
            resident_bytes=resident,
            seconds=timer.seconds()[0][1],
        )


@dataclass
class SliceResult:
    #: micro-batch -> loss as ``loss_fn`` returned it (detached); only on the last-stage owner
    losses: Dict[int, torch.Tensor]
    trace: List[Action]  #: the compute actions in the order they ran
    #: seconds per record without a compute action's receive (``timing: free``)
    times: List[Tuple[Action, float]]
    #: every action in the order it ran (compute and FSDP)
    actions: List[Action] = field(default_factory=list)
    #: ``timing: replay``: ``(action, seconds asked for, seconds the wait took)`` for each idle gap inserted before a receive (empty for
    #: ``timing: free`` and for the warm-up and calibration steps of ``timing: replay``, which run without gaps)
    gaps: List[Tuple[Action, float, float]] = field(default_factory=list)
    #: whether the step ran with the idle gaps of the simulator
    replayed: bool = False
    #: ``neighbours: traffic``: the step's messages, ``(direction, kind, stage, micro-batch) -> ((dtype, shape), ...)`` (the key and value
    #: of :attr:`PipelineRecorder.p2p`); empty for the other neighbours
    p2p: Dict[Tuple[str, str, int, int], Tuple[Tuple[torch.dtype, Tuple[int, ...]], ...]] = field(
        default_factory=dict
    )
    #: ``dp_replicas > 1``: what the end-of-step all-reduce did (:meth:`ReplicateBuffers.reduce`); empty for ``dp_replicas: 1``
    replicate: Dict[str, Any] = field(default_factory=dict)


class SliceRunner:
    """One virtual pipeline rank. See the module docstring.

    ``model`` is the output of :func:`pp.build_virtual_stage` (materialised). ``loss_fn(output, index)`` is the loss of the last
    stage as a pure function of the stage output and the micro-batch index. ``group`` is a process group of this process only
    (default: the default group, which must then have one rank). ``recording`` is the replayed :class:`Recording` for
    ``neighbours: replay`` (else loaded from ``cfg.replay_path``). ``fsdp`` (``{"pmesh": <parallel mesh>, **apply_fsdp options}``)
    makes each chunk an FSDP2 root over ``pmesh.fsdp_mesh`` (:func:`shard_chunks`); ``model`` itself must not be FSDP2-wrapped.
    ``chunks`` (instead of ``fsdp``) are the chunks of ``model`` the caller has already made and sharded, with the same policy the
    real stage gets (the trainer's build hooks): the mesh checks of ``fsdp=`` are then the caller's. ``replay`` (:class:`ReplayTiming`) and
    ``waiter`` (:class:`HostWaiter` / :class:`DeviceWaiter`, chosen by the device when not given) are for ``timing: replay``.
    ``traffic_group`` (a process group of the two ranks of a pair) is for ``neighbours: traffic``. ``replicate_group`` (default: the default
    group) is the group the all-reduce of ``dp_replicas > 1`` runs over.
    """

    def __init__(
        self,
        cfg: SliceConfig,
        model: nn.Module,
        loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        device: Any = "cpu",
        group: Any = None,
        recording: Optional[Recording] = None,
        carry_meta: Optional[Sequence[Tuple[Tuple[int, ...], torch.dtype]]] = None,
        seed: int = 0,
        cp_split_dims: Any = None,
        fsdp: Optional[Mapping[str, Any]] = None,
        chunks: Optional[Sequence[StageChunk]] = None,
        replay: Optional[ReplayTiming] = None,
        waiter: Any = None,
        traffic_group: Any = None,
        replicate_group: Any = None,
    ):
        require_torch_pipelining()
        if cfg.timing != "replay" and (replay is not None or waiter is not None):
            raise ValueError("replay= and waiter= are for timing: replay")
        if cfg.neighbours == "traffic" and traffic_group is None:
            raise ValueError(
                "neighbours: traffic needs traffic_group=, the process group of the two ranks of the pair that exchange the "
                "pipeline's messages (a communicator of its own)"
            )
        if cfg.neighbours != "traffic" and traffic_group is not None:
            raise ValueError("traffic_group= is for neighbours: traffic")
        self.traffic_group = traffic_group
        if cfg.dp_replicas == 1 and replicate_group is not None:
            raise ValueError("replicate_group= is for dp_replicas > 1")
        from primus.backends.diffusion.diffusers.attention.cp import active_cp_degree

        applied = active_cp_degree(
            model
        )  # the degree the model's context-parallel plan was applied at (1: no hooks)
        if applied > 1 and applied != cfg.cp:
            raise ValueError(
                f"the model's context-parallel plan is applied at degree {applied}, the slice's cp is {cfg.cp}: the slice plays "
                "one stage of a pipeline with the same context-parallel degree"
            )
        #: the chunks run under the plan's hooks: a stage's output is the CP-local carry itself (no signature rule is applied to it)
        self._cp_hooked = cfg.cp > 1 and applied == cfg.cp
        if (
            cfg.cp > 1
            and not self._cp_hooked
            and cp_split_dims is None
            and carry_meta is None
            and recording is None
        ):
            cp_local_signature((), cfg.cp, None)  # raises: the signature of the dry run needs the split axes
        from torch.distributed.fsdp import FSDPModule

        if chunks is not None and fsdp is not None:
            raise ValueError(
                "pass either fsdp= (the runner shards the chunks) or chunks= (already made and sharded), not both"
            )
        if chunks is None and any(isinstance(m, FSDPModule) for m in model.modules()):
            raise NotImplementedError(
                "the slice runner shards the chunks itself: pass fsdp={'pmesh': ...} and an unwrapped model "
                "(a model with FSDP2 units or a wrapped root is not supported), or pass the sharded chunks= "
                "of the same model"
            )
        if fsdp is not None:
            if "pmesh" not in fsdp:
                raise ValueError("fsdp needs the parallel mesh: fsdp={'pmesh': ..., <apply_fsdp options>}")
            _refuse_unwired_mesh(fsdp["pmesh"])
        self.cfg, self.model, self.loss_fn = cfg, model, loss_fn
        self.device = torch.device(device)
        self.group = group
        self.seed = seed
        self.stage_ids = cfg.stage_ids()
        #: torch's action list of this rank (compute and FSDP actions) and its compute actions
        self.actions = torch_lowered_actions(cfg.schedule, cfg.pp, cfg.V, cfg.microbatches, cfg.rank)
        self.order = compute_actions(self.actions)
        #: the schedule places UNSHARD / RESHARD itself (not ``1f1b``, where FSDP's own hooks gather and release)
        self._explicit_unshard = cfg.schedule != "1f1b"
        self.replay: Optional[ReplayTiming] = None
        self.simulation: Optional[Simulation] = (
            None  #: the simulator's run behind the gaps of ``timing: replay``
        )
        self._plan: Optional[Dict[Action, float]] = (
            None  #: the idle gap before each receiving action (None: still measuring the costs)
        )
        self._calibration: List[Tuple[Action, float]] = []
        #: steps of ``ReplayTiming.warmup_steps`` that have run (their records are dropped)
        self._warmed_steps = 0
        self._calibrated_steps = 0
        if cfg.timing == "replay":
            self._init_replay(replay if replay is not None else ReplayTiming(), waiter)
        self._recording = recording
        if cfg.neighbours == "replay" and recording is None:
            if cfg.replay_path is None:
                raise ValueError(
                    "neighbours: replay needs the recording: pass recording= or set neighbours: {mode: replay, path: ...}"
                )
            self._recording = Recording.load(cfg.replay_path)
            if self.device.type == "cuda":
                self._recording.pin_memory()
        if self._recording is not None:
            self._check_recording(self._recording)
        self.fsdp = None if fsdp is None else dict(fsdp)
        if chunks is None:
            chunks = stage_chunks(model, cfg)
            if self.fsdp is not None:
                shard_chunks(chunks, self.fsdp.pop("pmesh"), **self.fsdp)
        else:
            chunks = list(chunks)
            if sorted(c.stage for c in chunks) != sorted(self.stage_ids):
                raise ValueError(
                    f"chunks= holds the stages {sorted(c.stage for c in chunks)}, the slice of rank {cfg.rank} needs "
                    f"{sorted(self.stage_ids)}"
                )
        for chunk in chunks:
            chunk.bind_parameters()
        self.chunks = {c.stage: c for c in chunks}
        _refuse_split_backward_with_resharding(chunks, self.actions)
        #: the end-of-step replicate all-reduce of ``dp_replicas > 1`` (None for ``dp_replicas: 1``)
        self._replicate: Optional[ReplicateBuffers] = None
        if cfg.dp_replicas > 1:
            replicate_payload(self.chunks.values())  # refuses a chunk that is not an FSDP2 root, at set-up
            self._replicate = ReplicateBuffers(cfg.dp_replicas, replicate_group, self.device)
        self._carry_meta = None if carry_meta is None else tuple(carry_meta)
        self.cp_split_dims = (
            cp_split_dims if cp_split_dims is None or callable(cp_split_dims) else tuple(cp_split_dims)
        )
        self.stages: Dict[int, Any] = {}
        self.neighbours: Optional[Neighbours] = None

    def _check_recording(self, r: Recording) -> None:
        cfg = self.cfg
        if (r.pp, r.V, r.rank, r.schedule, r.microbatches) != (
            cfg.pp,
            cfg.V,
            cfg.rank,
            cfg.schedule,
            cfg.microbatches,
        ):
            raise ValueError(
                f"the recording is of (pp {r.pp}, V {r.V}, rank {r.rank}, {r.schedule}, M {r.microbatches}), "
                f"the slice is (pp {cfg.pp}, V {cfg.V}, rank {cfg.rank}, {cfg.schedule}, M {cfg.microbatches})"
            )

    # ------------------------------------------------------------------ timing: replay
    def _init_replay(self, replay: ReplayTiming, waiter: Any) -> None:
        if replay.p2p < 0.0 or replay.jitter < 0.0:
            raise ValueError(
                f"ReplayTiming p2p and jitter must be >= 0, got {replay.p2p} and {replay.jitter}"
            )
        if replay.calibration_steps < 1:
            raise ValueError(f"ReplayTiming calibration_steps must be >= 1, got {replay.calibration_steps}")
        if replay.warmup_steps < 0:
            raise ValueError(f"ReplayTiming warmup_steps must be >= 0, got {replay.warmup_steps}")
        self.replay = replay
        self._waiter = (
            waiter
            if waiter is not None
            else (DeviceWaiter(self.device) if self.device.type == "cuda" else HostWaiter())
        )
        if replay.costs is not None:
            self._build_plan(replay.costs)

    def _build_plan(self, costs: Any) -> None:
        """The simulator's run for the costs and the idle gap it puts before each receiving action of this rank."""
        cfg, replay = self.cfg, self.replay
        if callable(costs):
            cost = costs
        else:
            table = dict(costs)

            def cost(kind: str, stage: int) -> float:
                try:
                    return float(table[(kind, stage)])
                except KeyError:
                    raise ValueError(
                        f"timing: replay has no cost for the action {kind} of stage {stage}: the costs need every (kind, stage) "
                        f"of the schedule ({sorted({k for k, _, _ in torch_pipeline_order(cfg.schedule, cfg.pp, cfg.V, cfg.microbatches, 0)})} "
                        f"for each of the {cfg.n_stages} stages)"
                    ) from None

        self.simulation = simulate_schedule(
            cfg.schedule,
            cfg.pp,
            cfg.V,
            cfg.microbatches,
            cost,
            p2p=replay.p2p,
            jitter=replay.jitter,
            seed=replay.seed,
        )
        self._plan = self.simulation.gaps(cfg.rank)

    def _after_step_replay(self, times: List[Tuple[Action, float]]) -> None:
        """A step of ``timing: replay`` that has no costs yet is dropped while it is one of the first ``warmup_steps``, and otherwise adds its
        records to the calibration; after ``calibration_steps`` calibration steps the costs are the medians and the gaps start with the
        next step."""
        if self._plan is not None:
            return
        if self._warmed_steps < self.replay.warmup_steps:
            self._warmed_steps += 1
            return
        self._calibration.extend(times)
        self._calibrated_steps += 1
        if self._calibrated_steps >= self.replay.calibration_steps:
            self._build_plan(cost_table(self._calibration, self.cfg.n_stages))
            self._calibration = []

    def use_recording(self, recording: Recording) -> None:
        """Replay ``recording`` from the next step on (``neighbours: replay``; a trainer takes the recording of each step of the real
        run). It must be of this slice's layout and carry the same shapes the stages were made for."""
        if self.cfg.neighbours != "replay":
            raise ValueError("use_recording needs neighbours: replay")
        self._check_recording(recording)
        if self._carry_meta is not None and recording.carry_meta() != self._carry_meta:
            raise ValueError(
                f"the recording carries {recording.carry_meta()}, the stages were made for {self._carry_meta}"
            )
        self._recording = recording
        if isinstance(self.neighbours, ReplayNeighbours):
            self.neighbours.recording = recording

    # ------------------------------------------------------------------ set-up (first step)
    def _setup(self, arg_mbs: Sequence[Any], kwarg_mbs: Sequence[Dict[str, Any]]) -> None:
        cfg = self.cfg
        owns_first, owns_last = 0 in self.chunks, cfg.n_stages - 1 in self.chunks
        meta = self._carry_meta
        if meta is None and self._recording is not None:
            meta = self._recording.carry_meta()
        with self._quiet():
            if meta is None and owns_first:
                with torch.no_grad():
                    out = self.chunks[0](*arg_mbs[0], **kwarg_mbs[0])
                if (
                    self._cp_hooked
                ):  # the chunk's own output is what is carried between ranks: the CP-local shard
                    meta = _signature(tuple(out))
                else:  # the dry run is the full-sequence prologue; what is carried between ranks is the CP-local shard
                    meta = cp_local_signature(_signature(tuple(out)), cfg.cp, self.cp_split_dims)
        if meta is None:
            raise ValueError(
                f"the slice of rank {cfg.rank} does not own stage 0 and has no recording: pass carry_meta= (the "
                "(shape, dtype) of each tensor a stage hands to the next one, e.g. from the first stage of a meta model)"
            )
        self._carry_meta = meta
        if cfg.neighbours == "synthetic":
            self.neighbours = SyntheticNeighbours(meta, self.seed, self.device)
        elif cfg.neighbours == "replay":
            self.neighbours = ReplayNeighbours(self._recording, self.device)
        elif cfg.neighbours == "traffic":
            self.neighbours = TrafficNeighbours(meta, self.seed, self.device, self.traffic_group)
        out_meta = None
        if owns_last:
            # the prediction's shape: one no-grad forward of the last chunk on a made-up carry (values do not matter)
            last = cfg.n_stages - 1
            feed = SyntheticNeighbours(meta, self.seed, self.device).recv_forward(last, 0)
            with self._quiet(), torch.no_grad():
                out_meta = self.chunks[last](*feed, **kwarg_mbs[0])
        self._reshard_all()  # the no-grad dry runs gathered the FSDP2 units: back to the sharded state, as the engine does
        self._make_stages(arg_mbs, kwarg_mbs, out_meta)

    def _reshard_all(self) -> None:
        from torch.distributed.fsdp import FSDPModule

        for chunk in self.chunks.values():
            for m in chunk.modules():
                if isinstance(m, FSDPModule):
                    m.reshard()

    def named_parameters(self):
        """``(full-model name, parameter)`` of every chunk of the rank: what an optimizer, a gradient clip, a checkpoint and a memory
        count read. With FSDP2 these are the sharded parameters (and their ``.grad`` the local gradient shard). At rest (after the
        set-up and after every step) ``model.named_parameters()`` yields the same objects (:meth:`StageChunk.bind_parameters`).
        """
        return chunk_named_parameters(self.chunks.values())

    @contextlib.contextmanager
    def _quiet(self):
        """Dry runs must not move the training RNG."""
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            yield

    def _make_stages(self, arg_mbs, kwarg_mbs, last_out) -> None:
        from torch.distributed.pipelining import PipelineStage
        from torch.distributed.pipelining._utils import InferenceMode

        cfg, M = self.cfg, self.cfg.microbatches

        def like(shape, dtype, grad=False):
            return torch.empty(shape, dtype=dtype, device=self.device).requires_grad_(
                grad and dtype.is_floating_point
            )

        def carry(grad):
            return tuple(like(s, d, grad) for s, d in self._carry_meta)

        n = cfg.n_stages
        for s in self.stage_ids:
            first, last = s == 0, s == n - 1
            kw: Dict[str, Any] = {}
            if first:
                kw["input_args"] = tuple(like(t.shape, t.dtype) for t in arg_mbs[0])
            else:
                kw["input_args"] = carry(True)
                kw["input_grads"] = carry(False)
            if last:
                kw["output_args"] = like(last_out.shape, last_out.dtype)
            else:
                kw["output_args"] = carry(False)
                kw["output_grads"] = carry(False)
            stage = PipelineStage(self.chunks[s], s, n, self.device, group=self.group, **kw)
            stage._inference_mode = InferenceMode.STATIC
            stage.has_backward = True
            stage._prepare_forward_infra(M, None, {}, has_backward=True)
            stage._prepare_backward_infra(M)
            self.stages[s] = stage

    # ------------------------------------------------------------------ the step
    def step(self, arg_mbs: Sequence[Any], kwarg_mbs: Sequence[Dict[str, Any]]) -> SliceResult:
        """Run the rank's action list once. ``arg_mbs[mb]`` is the first stage's positional input (only read if the rank owns stage 0),
        ``kwarg_mbs[mb]`` the keyword inputs every stage gets (the latent ``shape`` and the plan's ``stage_kwargs``). Gradients are
        accumulated into the parameters and divided by ``M`` after the last backward of each stage (torch's ``scale_grads``): by
        ``REDUCE_GRAD`` for a stage without FSDP2, by ``WAIT_REDUCE_GRAD`` for an FSDP2 stage."""
        from torch.distributed.fsdp import FSDPModule

        cfg, M = self.cfg, self.cfg.microbatches
        if len(kwarg_mbs) != M or (0 in self.chunks and len(arg_mbs) != M):
            raise ValueError(
                f"the step needs {M} micro-batches, got {len(arg_mbs)} inputs and {len(kwarg_mbs)} keyword sets"
            )
        if self.loss_fn is None and cfg.n_stages - 1 in self.chunks:
            raise ValueError("this rank owns the last stage: pass loss_fn")
        if not self.stages:
            self._setup(arg_mbs, kwarg_mbs)
            if self.replay is not None:
                self._waiter.prepare()  # a device's sleep calibration, once, before any timed step
        for stage in self.stages.values():
            stage.clear_runtime_states()  # torch's schedule does this at the start of every step: no state of the last one stays
        n = cfg.n_stages
        nb = self.neighbours
        losses: Dict[int, torch.Tensor] = {}
        pending: Dict[int, torch.Tensor] = {}
        counter: Dict[int, int] = {}
        trace: List[Action] = []
        executed: List[Action] = []
        timer = ActionTimer(self.device)
        traffic = cfg.neighbours == "traffic"
        # ``timing: replay``: the idle gap before each receiving action (None while the costs are measured: that step runs without gaps)
        gaps = self._plan
        gap_timer = None if gaps is None else ActionTimer(self.device, **self._gap_clock())
        asked: List[Tuple[Action, float]] = []
        # the state torch's schedule runtime keeps for FSDP2 stages
        unshard_ops: Dict[int, List[Any]] = {}
        unsharded: set = set()
        finalized: set = set()
        for action in self.actions:
            kind, s, mb = action
            stage = self.stages[s]
            uses_fsdp = isinstance(stage.submod, FSDPModule)
            first, last = s == 0, s == n - 1
            if kind in FSDP_ACTIONS:
                # a stage without FSDP2 has no record (its REDUCE_GRAD is the scale by M, as it always was)
                if uses_fsdp:
                    timer.start()
                if kind == "UNSHARD":
                    if uses_fsdp:
                        if s in unsharded:
                            raise AssertionError(f"already unsharded stage {s}")
                        if s in unshard_ops:
                            raise AssertionError(f"unsharding of stage {s} is already in progress")
                        unshard_ops[s] = [
                            m.unshard(async_op=True)
                            for m in stage.submod.modules()
                            if isinstance(m, FSDPModule)
                        ]
                elif kind == "RESHARD":
                    if uses_fsdp:
                        if s in finalized:
                            finalized.remove(s)
                        else:
                            if s not in unsharded:
                                raise AssertionError(f"resharding stage {s} without unsharding it")
                            if s in unshard_ops:
                                raise AssertionError(f"resharding stage {s} before its unshard finished")
                            for m in stage.submod.modules():
                                if isinstance(m, FSDPModule):
                                    m.reshard()
                            unsharded.remove(s)
                elif kind == "REDUCE_GRAD":
                    if uses_fsdp:
                        stage.start_gradient_reduction()
                        unsharded.discard(s)
                        finalized.add(s)
                    else:
                        stage.perform_reduce_grad(M)  # torch's scale_grads=True: divided by M once
                else:  # WAIT_REDUCE_GRAD
                    if uses_fsdp:
                        stage.wait_for_gradient_reduction(M)
                if uses_fsdp:
                    timer.stop(action)
                executed.append(action)
                continue
            if kind not in COMPUTE_ACTIONS:
                raise NotImplementedError(f"the slice runner does not run the action {action}")
            # the receive (made-up draw and host-to-device copy, or the replayed carry) is not part of the action's time; a replayed carry on a
            # CUDA device is an asynchronous copy from pinned memory, so the host goes on to issue the action without waiting for the stream
            if gaps is not None and action in gaps:
                # the real stage waits in its receive for the neighbour: the stream is idle for the gap (a host sleep on the CPU)
                gap_timer.start()
                self._waiter.wait(gaps[action])
                gap_timer.stop(action)
                asked.append((action, gaps[action]))
            received = None
            if kind == "F" and not first and s - 1 not in self.stages:
                received = nb.recv_forward(s, mb)
            elif kind in ("B", "I") and not last and s + 1 not in self.stages:
                received = nb.recv_backward(s, mb)
            if uses_fsdp and self._explicit_unshard:
                # the stage must be gathered: wait for its all-gather (an exposed all-gather is its own record)
                if s in unshard_ops:
                    timer.start()
                    for op in unshard_ops.pop(s):
                        op.wait()
                    unsharded.add(s)
                    timer.stop(("UNSHARD_WAIT", s, None))
                if s not in unsharded:
                    raise AssertionError(f"computing {action} on the sharded stage {s}")
            timer.start()
            if kind == "F":
                if received is not None:
                    stage.set_local_fwd_input(received, mb)
                out = stage.forward_one_chunk(mb, tuple(arg_mbs[mb]) if first else (), kwarg_mbs[mb])
                if last:
                    loss = self.loss_fn(out, torch.tensor(mb))
                    pending[mb] = loss
                    losses[mb] = loss.detach()
                else:
                    outs = tuple(out)
                    if _signature(outs) != self._carry_meta:
                        raise ValueError(
                            f"stage {s} produced {_signature(outs)} but the slice assumes {self._carry_meta} at every stage "
                            "boundary (one carry signature; pass carry_meta per stage is not supported yet)"
                        )
                    if s + 1 in self.stages:
                        self.stages[s + 1].set_local_fwd_input(outs, mb)
                    else:
                        nb.send_forward(s, mb, outs)
            elif kind in ("B", "I"):
                if received is not None:
                    stage.set_local_bwd_input(received, mb)
                full = kind == "B"
                if full:
                    counter[s] = counter.get(s, 0) + 1
                stage.backward_one_chunk(
                    mb,
                    loss=pending.pop(mb) if last else None,
                    full_backward=full,
                    last_backward=full and counter[s] == M,
                )
                if not first:
                    grads = stage.get_local_bwd_output(mb)
                    if s - 1 in self.stages:
                        self.stages[s - 1].set_local_bwd_input(grads, mb)
                    else:
                        nb.send_backward(s, mb, grads)
            else:  # W
                counter[s] = counter.get(s, 0) + 1
                stage.backward_weight_one_chunk(mb, last_backward=counter[s] == M)
            timer.stop(action)
            if traffic:
                nb.post_sends()  # the real pipeline's sends are actions of their own, outside the stage's call and its record
            trace.append(action)
            executed.append(action)
        if unshard_ops:
            raise AssertionError(f"unused unshard operations of stages {sorted(unshard_ops)}")
        p2p = nb.finish() if traffic else {}  # every send of the step has been received by the pair
        self._reshard_all()  # at rest: every FSDP2 unit sharded (a no-op when the schedule already released it)
        for chunk in self.chunks.values():
            chunk.bind_parameters()
        replicate = {}
        if self._replicate is not None:
            backward_stages = {sid for kind, sid, _ in trace if kind in ("B", "I", "W")}
            replicate = self._replicate.reduce(replicate_payload(self.chunks.values(), backward_stages))
        times = timer.seconds()
        if self.replay is None:
            return SliceResult(losses, trace, times, executed, p2p=p2p, replicate=replicate)
        measured = gap_timer.seconds() if gap_timer is not None else []
        self._after_step_replay(times)
        return SliceResult(
            losses,
            trace,
            times,
            executed,
            [(a, want, got) for (a, want), (_, got) in zip(asked, measured)],
            gap_timer is not None,
            p2p,
            replicate,
        )

    def _gap_clock(self) -> Dict[str, Any]:
        """The clock the gap records use: the waiter's own on the CPU (a fake one in tests), CUDA events on a device."""
        clock = getattr(self._waiter, "clock", None)
        return {"clock": clock} if clock is not None and self.device.type != "cuda" else {}
