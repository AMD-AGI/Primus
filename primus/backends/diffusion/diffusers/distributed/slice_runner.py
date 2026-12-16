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
        schedule: interleaved    # interleaved (chunk c is stage c * pp + rank) | zbv (V placement, V == 2)
        microbatches: 8
        neighbours: synthetic    # synthetic | replay | traffic; replay may be {mode: replay, path: <file>}
        timing: free             # free | replay
        dp_replicas: 1           # validated; the replica emulation is a follow-up

* **Build.** :func:`pp.build_virtual_stage` keeps only the chunks of virtual rank ``k`` of a meta-built model (the prologue
  only if ``k`` owns stage 0, the epilogue only if it owns the last stage); the seeded init gives every parameter the value it has
  in the full model. :func:`stage_chunks` wraps each stage's blocks as a module that runs the model's own ``pp_plan().forward``.
* **Schedule.** The action list of rank ``k`` is torch's own ``pipeline_order[k]`` for ``(pp, V, M)`` (``ScheduleInterleaved1F1B``,
  ``ScheduleZBVZeroBubble``), with the actions F, I, W and FULL_BACKWARD. The stages are torch ``PipelineStage`` objects with
  static metadata; the runner calls their ``forward_one_chunk`` / ``backward_one_chunk`` / ``backward_weight_one_chunk`` in the
  order of the list, and hands a stage its received activations and gradients through ``set_local_fwd_input`` /
  ``set_local_bwd_input``, the calls torch itself uses between two stages of one rank. Two chunks of one rank (the V turn) are
  connected directly, as in torch.
* **Neighbours.** ``synthetic``: a seeded carry of the exact shape and dtype for every RECV_F and a seeded gradient for every
  RECV_B (the per-micro-batch side inputs are the ``kwarg_mbs`` the caller passes, as for a real stage). ``replay``: the tensors a
  :class:`PipelineRecorder` took from a real run of the same layout. ``traffic`` (real p2p between GPU pairs) is a GPU step and
  raises ``NotImplementedError`` for now.
* **Loss and aux.** The rank that owns the last stage computes the real loss (the caller's ``loss_fn(output, index)``, the
  closure the engine uses); every other rank seeds its backward from the received gradient. The MoE aux loss and the
  token-choice routing statistics come from the real modules and stay stage-local.
* **Timing.** ``free``: no waits; the wall time of every action is recorded. ``replay`` (idle gaps from a simulator) raises
  ``NotImplementedError`` for now.

Requirements: the carry between stages has one shape and dtype signature (every boundary of a block stack that keeps the hidden
shape does; checked at the first forward of every stage), FSDP2-wrapped stages are not driven yet (a GPU step: unshard / reshard /
reduce actions), and a process group must be initialised (``PipelineStage`` reads its rank and size; pass a one-rank ``group`` when
the world is larger than one). Kernels are not part of this module.
"""

from __future__ import annotations

import contextlib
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
SCHEDULES = {"interleaved": "looped", "zbv": "v"}
NEIGHBOURS = ("synthetic", "replay", "traffic")
TIMINGS = ("free", "replay")
_FIELDS = ("pp", "V", "rank", "schedule", "microbatches", "neighbours", "timing", "dp_replicas")
_REQUIRED = ("pp", "V", "rank", "microbatches")

Action = Tuple[str, int, int]  #: (``F`` | ``I`` | ``W`` | ``B``, stage index, micro-batch index)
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
        dp = _int(f"{where}.dp_replicas", 1 if raw.get("dp_replicas") is None else raw["dp_replicas"], 1)
        return cls(
            pp, virtual, rank, micro, schedule, neighbours, timing, dp, None if path is None else str(path)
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


def torch_pipeline_order(schedule: str, pp: int, V: int, microbatches: int, rank: int) -> List[Action]:
    """Rank ``rank``'s compute actions from torch's own schedule class for ``(pp, V, M)``, as ``(type, stage, microbatch)``
    with the types ``F``, ``I`` (backward input), ``W`` (backward weight) and ``B`` (full backward); the bubbles are dropped.

    The class builds this list in ``__init__`` for every rank from the group size and the micro-batch count only. The
    schedule object needs real stages (a process group of ``pp`` ranks), so the per-rank function is called on a bare instance
    carrying the few attributes it reads."""
    from torch.distributed.pipelining import (
        ScheduleInterleaved1F1B,
        ScheduleZBVZeroBubble,
    )

    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {sorted(SCHEDULES)}, got {schedule!r}")
    cls = ScheduleInterleaved1F1B if schedule == "interleaved" else ScheduleZBVZeroBubble
    obj = object.__new__(cls)
    obj.pp_group_size = pp
    obj._n_microbatches = microbatches
    obj.n_local_stages = V
    obj.num_stages = obj._num_stages = pp * V
    if schedule == "interleaved":
        rounds = max(1, microbatches // pp)
        if microbatches % rounds != 0:
            raise ValueError(
                f"interleaved needs microbatches to be a multiple of its rounds ({rounds}), got {microbatches}"
            )
        obj.number_of_rounds, obj.microbatches_per_round = rounds, microbatches // rounds
    try:
        ops = obj._calculate_single_rank_operations(rank)
    except AttributeError as exc:  # a torch without this schedule or with another constructor
        raise NotImplementedError(
            f"torch {torch.__version__} does not provide the {schedule} action list this runner reads: {exc}"
        ) from exc
    return order_from_actions(ops, pp * V, microbatches)


def order_from_actions(actions: Sequence[Any], n_stages: int, microbatches: int) -> List[Action]:
    """Normalise torch ``_Action`` objects (or a real schedule's ``pipeline_order[rank]``) to ``(type, stage, mb)`` and check the
    list: bubbles dropped, every index in range, each (stage, micro-batch) once per type."""
    out: List[Action] = []
    seen = set()
    for a in actions:
        if a is None:
            continue
        kind = getattr(a.computation_type, "value", a.computation_type)
        if kind not in ("F", "I", "W", "B"):
            continue  # communication / FSDP actions of a schedule with comms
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
    The model is not registered (it would pull in the other chunk)."""

    def __init__(self, model: nn.Module, stage: int, blocks: Sequence[nn.Module], first: bool, last: bool):
        super().__init__()
        object.__setattr__(self, "_model", model)
        self.stage, self.first, self.last = stage, first, last
        self.blocks = nn.ModuleList(blocks)
        plan = model.pp_plan()
        for name in list(plan.prologue if first else ()) + list(plan.epilogue if last else ()):
            value = getattr(model, name)
            if isinstance(value, nn.Parameter):
                self.register_parameter(f"_own_{name}", value)
            else:
                self.add_module(f"_own_{name}", value)

    def forward(self, *carry, shape, **extra):
        model = self._model
        return model.pp_plan().forward(model, list(self.blocks), carry, shape, self.first, self.last, **extra)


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
    flat = [(int(key), blk) for name in _block_lists(plan) for key, blk in getattr(model, name).items()]
    owned = sorted(g for s in stages for g in layout[s])
    if len(flat) != len(owned):
        raise ValueError(
            f"the model holds {len(flat)} blocks, the layout of stages {stages} owns {len(owned)}"
        )
    by_global = dict(zip(owned, (blk for _, blk in flat)))
    n = cfg.n_stages
    return [StageChunk(model, s, [by_global[g] for g in layout[s]], s == 0, s == n - 1) for s in stages]


def carry_meta_from_prologue(
    model: nn.Module,
    first_args: Sequence[torch.Tensor],
    shape: Sequence[int],
    extra: Optional[Mapping[str, Any]] = None,
) -> Tuple[Tuple[Tuple[int, ...], torch.dtype], ...]:
    """The ``(shape, dtype)`` of each tensor stage 0 hands to stage 1, from a model that still has its prologue (a full model on
    ``meta`` built for this purpose, or the stage-0 owner's own model) and the first stage's inputs (``first_args``, on ``meta`` or real).
    The stage forward runs with no blocks: the carry is what the prologue makes. A slice of a rank without stage 0 passes this as
    ``carry_meta``."""
    plan = model.pp_plan()
    with torch.no_grad():
        out = plan.forward(model, [], tuple(first_args), tuple(shape), True, False, **dict(extra or {}))
    return _signature(tuple(out))


# --------------------------------------------------------------------------------------------- neighbours


def _signature(tensors: Sequence[torch.Tensor]) -> Tuple[Tuple[Tuple[int, ...], torch.dtype], ...]:
    return tuple((tuple(t.shape), t.dtype) for t in tensors)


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

    def save(self, path: str) -> None:
        pack = lambda d: {
            f"{s}/{m}": tuple(t.detach().cpu() for t in v) for (s, m), v in d.items()
        }  # noqa: E731
        torch.save(
            {
                "layout": [self.pp, self.V, self.rank, self.schedule, self.microbatches],
                "forward": pack(self.forward),
                "backward": pack(self.backward),
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "Recording":
        blob = torch.load(path, weights_only=True, map_location="cpu")
        unpack = lambda d: {tuple(int(i) for i in k.split("/")): tuple(v) for k, v in d.items()}  # noqa: E731
        pp, virtual, rank, schedule, micro = blob["layout"]
        return cls(pp, virtual, rank, schedule, micro, unpack(blob["forward"]), unpack(blob["backward"]))

    def carry_meta(self) -> Optional[Tuple[Tuple[Tuple[int, ...], torch.dtype], ...]]:
        """The one signature of every recorded activation and gradient (``None`` when nothing was recorded)."""
        sigs = {_signature(v) for v in list(self.forward.values()) + list(self.backward.values())}
        if len(sigs) > 1:
            raise ValueError(
                f"the recording holds {len(sigs)} different carry signatures; the slice runner needs one (the same "
                "shapes at every stage boundary)"
            )
        return next(iter(sigs), None)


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
    """The tensors of a :class:`Recording`, by (stage, micro-batch)."""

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
        return tuple(t.detach().clone().to(self.device) for t in tensors)

    def recv_forward(self, stage: int, mb: int) -> Carry:
        return self._get(self.recording.forward, "forward", stage, mb)

    def recv_backward(self, stage: int, mb: int) -> Carry:
        return self._get(self.recording.backward, "backward", stage, mb)


class TrafficNeighbours(Neighbours):
    """Synthetic neighbours plus real p2p of the same bytes between GPU pairs. A GPU step, not built yet."""

    def __init__(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "neighbours: traffic (a real isend / irecv of the schedule's bytes between GPU pairs on a separate "
            "communicator) is the GPU step of the slice runner and is not built yet; use synthetic or replay"
        )


# --------------------------------------------------------------------------------------------- recorder


class PipelineRecorder:
    """Attach to the real ``PipelineStage`` objects of one rank of a real pipeline to record (1) what the rank received from stages
    of other ranks (activations and gradients, taken where the stage retrieves them) and (2) the order in which it ran
    its actions. ``recording()`` is what :class:`ReplayNeighbours` replays; ``trace`` is what the slice's action order is
    compared to. The wrappers change no value."""

    def __init__(self, pp: int, V: int, rank: int, schedule: str, microbatches: int):
        self.rec = Recording(pp, V, rank, schedule, microbatches)
        self.trace: List[Action] = []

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
            if idx - 1 not in local:
                rec.forward[(idx, int(chunk_id))] = tuple(t.detach().clone() for t in out)
            return out

        def retrieve_grads(chunk_id):
            out = grads(chunk_id)
            if idx + 1 not in local:
                rec.backward[(idx, int(chunk_id))] = tuple(t.detach().clone() for t in out if t is not None)
            return out

        st.forward_one_chunk = forward_one_chunk
        st.backward_one_chunk = backward_one_chunk
        st.backward_weight_one_chunk = backward_weight_one_chunk
        st._retrieve_recv_activations = retrieve_activations
        st._retrieve_recv_grads = retrieve_grads


# --------------------------------------------------------------------------------------------- the runner


@dataclass
class SliceResult:
    losses: Dict[
        int, torch.Tensor
    ]  #: micro-batch -> loss as ``loss_fn`` returned it (detached); only on the last-stage owner
    trace: List[Action]  #: the actions in the order they ran
    times: List[Tuple[Action, float]]  #: wall seconds per action (``timing: free``)


class SliceRunner:
    """One virtual pipeline rank. See the module docstring.

    ``model`` is the output of :func:`pp.build_virtual_stage` (materialised). ``loss_fn(output, index)`` is the loss of the last
    stage as a pure function of the stage output and the micro-batch index. ``group`` is a process group of this process only
    (default: the default group, which must then have one rank). ``recording`` is the replayed :class:`Recording` for
    ``neighbours: replay`` (else loaded from ``cfg.replay_path``)."""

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
    ):
        if cfg.timing != "free":
            raise NotImplementedError(
                f"{SECTION}.{VIRTUAL_KEY}.timing: {cfg.timing} (idle gaps from the schedule simulator) is a GPU step "
                "and is not built yet; use timing: free"
            )
        if cfg.neighbours == "traffic":
            TrafficNeighbours()
        if cfg.dp_replicas > 1:
            _LOG.warning(
                "slice runner: dp_replicas %d is validated but not emulated yet (the replicate buffers and the end-of-step "
                "all-reduce are a follow-up); the step runs as dp_replicas 1",
                cfg.dp_replicas,
            )
        from torch.distributed.fsdp import FSDPModule

        if any(isinstance(m, FSDPModule) for m in model.modules()):
            raise NotImplementedError(
                "the slice runner does not drive FSDP2-wrapped stages yet (unshard / reshard / reduce-grad actions are a GPU step)"
            )
        self.cfg, self.model, self.loss_fn = cfg, model, loss_fn
        self.device = torch.device(device)
        self.group = group
        self.seed = seed
        self.stage_ids = cfg.stage_ids()
        self.order = torch_pipeline_order(cfg.schedule, cfg.pp, cfg.V, cfg.microbatches, cfg.rank)
        self._recording = recording
        if cfg.neighbours == "replay" and recording is None:
            if cfg.replay_path is None:
                raise ValueError(
                    "neighbours: replay needs the recording: pass recording= or set neighbours: {mode: replay, path: ...}"
                )
            self._recording = Recording.load(cfg.replay_path)
        if self._recording is not None:
            r = self._recording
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
        self.chunks = {c.stage: c for c in stage_chunks(model, cfg)}
        self._carry_meta = None if carry_meta is None else tuple(carry_meta)
        self.stages: Dict[int, Any] = {}
        self.neighbours: Optional[Neighbours] = None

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
                meta = _signature(tuple(out))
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
        if (
            owns_last
        ):  # the prediction's shape: one no-grad forward of the last chunk on a made-up carry (values do not matter)
            last = cfg.n_stages - 1
            feed = SyntheticNeighbours(meta, self.seed, self.device).recv_forward(last, 0)
            with self._quiet(), torch.no_grad():
                out_meta = self.chunks[last](*feed, **kwarg_mbs[0])
        self._make_stages(arg_mbs, kwarg_mbs, out_meta)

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
        like = lambda shape, dtype, grad=False: torch.empty(  # noqa: E731
            shape, dtype=dtype, device=self.device
        ).requires_grad_(grad and dtype.is_floating_point)
        carry = lambda grad: tuple(like(s, d, grad) for s, d in self._carry_meta)  # noqa: E731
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
        accumulated into ``model``'s parameters and divided by ``M`` at the end (torch's ``scale_grads``)."""
        cfg, M = self.cfg, self.cfg.microbatches
        if len(kwarg_mbs) != M or (0 in self.chunks and len(arg_mbs) != M):
            raise ValueError(
                f"the step needs {M} micro-batches, got {len(arg_mbs)} inputs and {len(kwarg_mbs)} keyword sets"
            )
        if self.loss_fn is None and cfg.n_stages - 1 in self.chunks:
            raise ValueError("this rank owns the last stage: pass loss_fn")
        if not self.stages:
            self._setup(arg_mbs, kwarg_mbs)
        n = cfg.n_stages
        nb = self.neighbours
        losses: Dict[int, torch.Tensor] = {}
        pending: Dict[int, torch.Tensor] = {}
        counter: Dict[int, int] = {}
        trace: List[Action] = []
        times: List[Tuple[Action, float]] = []
        sync = (lambda: torch.cuda.synchronize(self.device)) if self.device.type == "cuda" else (lambda: None)
        for action in self.order:
            kind, s, mb = action
            stage = self.stages[s]
            first, last = s == 0, s == n - 1
            sync()
            t0 = time.perf_counter()
            if kind == "F":
                if not first and s - 1 not in self.stages:
                    stage.set_local_fwd_input(nb.recv_forward(s, mb), mb)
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
                if not last and s + 1 not in self.stages:
                    stage.set_local_bwd_input(nb.recv_backward(s, mb), mb)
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
            sync()
            times.append((action, time.perf_counter() - t0))
            trace.append(action)
        for s in self.stage_ids:
            self.stages[s].perform_reduce_grad(
                M
            )  # torch's scale_grads=True: the gradients are divided by M once
        return SliceResult(losses, trace, times)
