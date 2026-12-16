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
        neighbours: synthetic    # synthetic | replay | traffic; replay may be {mode: replay, path: <file>}
        timing: free             # free | replay
        cp: 1                    # context-parallel degree of the emulated pipeline (the carry between stages is CP-local)
        dp_replicas: 1           # only 1 is supported: the replica emulation is not built yet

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
  :class:`PipelineRecorder` took from a real run of the same layout. ``traffic`` (real p2p between GPU pairs) is not supported yet
  and raises ``NotImplementedError``.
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
  the F and B records, which then include their exposed all-gather time. ``replay`` (idle gaps from a simulator) raises
  ``NotImplementedError`` (not supported yet).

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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


# --------------------------------------------------------------------------------------------- chunks


class StageChunk(nn.Module):
    """One pipeline stage of the virtual rank: the model's own stage forward (``pp_plan().forward``) over this stage's blocks.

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
    stages = cfg.stage_ids()
    if getattr(model, "pp_stages", None) != tuple(sorted(stages)):
        raise ValueError(
            f"the model keeps the stages {getattr(model, 'pp_stages', None)}, the slice needs {sorted(stages)}: "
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
            f"the model holds {len(flat)} blocks, the layout of stages {stages} owns {len(owned)}"
        )
    by_global = dict(zip(owned, flat))
    n = cfg.n_stages
    return [
        StageChunk(
            model,
            s,
            [by_global[g][1] for g in layout[s]],
            s == 0,
            s == n - 1,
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


class TrafficNeighbours(Neighbours):
    """Synthetic neighbours plus real p2p of the same bytes between GPU pairs. Not supported yet."""

    def __init__(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "neighbours: traffic (a real isend / irecv of the schedule's bytes between GPU pairs on a separate "
            "communicator) is not supported yet; use synthetic or replay"
        )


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


@dataclass
class SliceResult:
    #: micro-batch -> loss as ``loss_fn`` returned it (detached); only on the last-stage owner
    losses: Dict[int, torch.Tensor]
    trace: List[Action]  #: the compute actions in the order they ran
    #: seconds per record without a compute action's receive (``timing: free``)
    times: List[Tuple[Action, float]]
    #: every action in the order it ran (compute and FSDP)
    actions: List[Action] = field(default_factory=list)


class SliceRunner:
    """One virtual pipeline rank. See the module docstring.

    ``model`` is the output of :func:`pp.build_virtual_stage` (materialised). ``loss_fn(output, index)`` is the loss of the last
    stage as a pure function of the stage output and the micro-batch index. ``group`` is a process group of this process only
    (default: the default group, which must then have one rank). ``recording`` is the replayed :class:`Recording` for
    ``neighbours: replay`` (else loaded from ``cfg.replay_path``). ``fsdp`` (``{"pmesh": <parallel mesh>, **apply_fsdp options}``)
    makes each chunk an FSDP2 root over ``pmesh.fsdp_mesh`` (:func:`shard_chunks`); ``model`` itself must not be FSDP2-wrapped.
    ``chunks`` (instead of ``fsdp``) are the chunks of ``model`` the caller has already made and sharded, with the same policy the
    real stage gets (the trainer's build hooks): the mesh checks of ``fsdp=`` are then the caller's.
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
    ):
        require_torch_pipelining()
        if cfg.timing != "free":
            raise NotImplementedError(
                f"{SECTION}.{VIRTUAL_KEY}.timing: {cfg.timing} (idle gaps from the schedule simulator) is not "
                "supported yet; use timing: free"
            )
        if cfg.neighbours == "traffic":
            TrafficNeighbours()
        if cfg.dp_replicas > 1:
            raise NotImplementedError(
                f"{SECTION}.{VIRTUAL_KEY}.dp_replicas: {cfg.dp_replicas} (the replicate buffers and the end-of-step all-reduce) "
                "is not supported yet; use dp_replicas: 1, otherwise the data-parallel memory and traffic would be silently left out"
            )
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
            trace.append(action)
            executed.append(action)
        if unshard_ops:
            raise AssertionError(f"unused unshard operations of stages {sorted(unshard_ops)}")
        self._reshard_all()  # at rest: every FSDP2 unit sharded (a no-op when the schedule already released it)
        for chunk in self.chunks.values():
            chunk.bind_parameters()
        return SliceResult(losses, trace, timer.seconds(), executed)
