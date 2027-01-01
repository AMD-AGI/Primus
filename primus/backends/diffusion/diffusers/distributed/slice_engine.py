###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer's slice run: ``primus_diffusion_pp.virtual`` makes the trainer play one rank of a larger pipeline on a world of one stage.

A real pipeline of ``pp`` ranks needs ``pp`` times the GPUs. With ``primus_diffusion_pp.virtual`` set (and ``parallelism.pp_size: 1``)
the same trainer runs the stage of one pipeline rank ``k`` (``virtual.rank``) on the ``data x expert`` ranks that stage has in the real
run: the model is built on ``meta``, trimmed to the stage with :func:`pp.build_virtual_stage` (the same layout as the real run,
``PpConfig``), the stage's chunk is the FSDP2 root (:func:`fsdp.apply_fsdp` through :func:`fsdp.fsdp_kwargs`, after the experts' own
FSDP unit, in the order of the engine's hooks) and :class:`SliceEngine` steps it with :class:`slice_runner.SliceRunner`, which feeds it
what the neighbours would have sent (``neighbours: synthetic`` or a recording of the real run, ``replay``).

What stays the real run's: the optimizer, the loss closure, the first-stage inputs and the per-micro-batch stage inputs, the autocast, the
aux-loss scale, the token-choice bias update (over the stage's data group), the data stream and the objective's random draws of the data
index of the rank (rank ``(k, s)`` of the slice reads what rank ``(k, s)`` of the real run reads). What it does not do: the pipeline's
point-to-point traffic, the loss broadcast over the pipeline group (a slice that does not own the last stage reports no loss: ``nan``)
and the gradient-norm all-reduce over it (``replay``: the recorded global norm of the real step; ``synthetic``: the local norm).
``replay`` takes one recording per step: step ``n`` of the slice replays the tensors and the global norm of step ``n`` of the real run
(``record_pipeline`` there, ``{step}`` in both paths), so every step it has a recording for equals the real stage's; a step without a
recording is an error.

``timing: replay`` adds the idle gaps of the real pipeline before the stage's receives (:mod:`slice_runner`): the first
``record_warmup_steps`` steps (default 1, the real run's own warm-up) run without gaps and are not measured, the next step runs without
gaps and measures the per-action costs, and the steps after it wait the simulator's gap before each receive. The gaps change no value.

``neighbours: traffic`` is ``synthetic`` plus the real point-to-point traffic of the pipeline's messages between the ranks of a pair
(ranks ``2j`` and ``2j + 1`` of the slice's world, a communicator of its own): the same bytes, dtypes and counts the real rank sends and
receives, and the same values as ``synthetic``.

``dp_replicas: R`` (R > 1) stands for the other replicas of hybrid sharding: at the end of every step the slice all-reduces what FSDP2's
replicate all-reduce works on (the padded gradient shard of every parameter group, in the reduce dtype) over the stage's world, one group
after the other through a scratch tensor that it frees at once, so it holds nothing between steps (real HSDP all-reduces the gradients in
place); no gradient changes (:class:`slice_runner.ReplicateBuffers`).

Supported (everything else is refused at setup with a message): ``V: 1``, ``schedule: 1f1b``, ``neighbours: replay``, ``synthetic`` or
``traffic`` (``synthetic`` and ``traffic`` only for the rank that owns stage 0; ``traffic`` needs an even world), ``timing: free`` or ``replay``, no tensor parallelism, no hybrid sharding
(``parallelism.dp_replicate``; ``dp_replicas`` is its emulation), activation checkpointing off or full, expert parallelism off or token-choice, context parallelism for a model that declares
``Capabilities.pp_cp`` (``virtual.cp`` equal to ``parallelism.sp_size``: the slice runs on the CP ranks the stage has in the real run, its
stage forward runs under the CP plan's hooks, and a replayed recording is per CP rank: ``{cp_rank}`` in the path; with ``cp > 1`` only
``neighbours: replay`` or ``synthetic``, ``timing: free`` and ``dp_replicas: 1``).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.ddp import (
    FSDP_SHARDINGS,
    sharding_from_options,
)
from primus.backends.diffusion.diffusers.distributed.fsdp import (
    FSDP_HOOK_ORDER,
    SKIP_LAST_KEY,
    apply_fsdp,
    check_uniform_param_dtype,
    fsdp_kwargs,
    skip_last_blocks_from_options,
)
from primus.backends.diffusion.diffusers.distributed.pp import (
    PP_HOOK_ORDER,
    SECTION,
    PipelineEngine,
    PpConfig,
    _log_rank_0,
    _refuse_unsupported_runs,
    build_virtual_stage,
)
from primus.backends.diffusion.diffusers.distributed.slice_runner import (
    VIRTUAL_KEY,
    Recording,
    ReplayTiming,
    SliceConfig,
    SliceRunner,
    chunk_named_parameters,
    stage_chunks,
)
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh
from primus.backends.diffusion.diffusers.engine.engine import DiffusersEngine

_LOG = logging.getLogger(__name__)

CHUNKS_ATTR = "_primus_slice_chunks"  #: the model's chunks (made by the slice build hook or, for two chunks per rank, ``pp_virtual``'s; sharded by the shard hook)
SHARD_HOOK_ORDER = FSDP_HOOK_ORDER
#: the flat-bucket shardings, by name: ``sharding: zero1_flat`` exists once the flat-bucket sharding is merged, and the check
#: that uses this is inert before (as ``flat_buckets.refuse_model_parallel`` reads the parallelism keys by name)
_FLAT_SHARDINGS = ("zero1_flat",)


def slice_config() -> Optional[SliceConfig]:
    """The slice section of the options, or ``None`` when the run is not a slice run."""
    return SliceConfig.from_options() if options.explicit(f"{SECTION}.{VIRTUAL_KEY}") else None


# --------------------------------------------------------------------------------------------- refusals


def validate_slice(
    pp: int,
    sharding: str,
    cp: int,
    tp: int,
    lora: bool,
    quantized: bool,
    grad_accum: int,
    objective: str = "flow_matching",
    data_source: str = "",
    dp_replicate: int = 1,
    ep: int = 1,
    checkpoints: bool = False,
    pp_cp: bool = False,
) -> None:
    """The refusals of a slice run, at setup (``primus_diffusion_pp.virtual`` is set). The runs a pipeline stage cannot do are refused
    alike (:func:`pp._refuse_unsupported_runs`); what the slice does not wire yet is refused here, each with its own message. ``pp_cp``:
    the model's ``Capabilities.pp_cp`` (context parallelism is accepted for it).
    """
    where = f"{SECTION}.{VIRTUAL_KEY}"
    cfg = SliceConfig.from_options()  # a bad section fails here, with its key
    if pp != 1:
        raise ValueError(
            f"{where} needs parallelism.pp_size: 1 (the slice plays one pipeline rank on a world of one stage), got {pp}"
        )

    def refuse(what: str) -> None:
        raise ValueError(f"{where}: {what} is not supported yet")

    if cfg.V != 1:
        refuse(f"V: {cfg.V} (more than one chunk per rank)")
    if cfg.schedule != "1f1b":
        refuse(f"schedule: {cfg.schedule} (the trainer runs the 1f1b schedule)")
    if cfg.neighbours == "replay":
        if cfg.replay_path is None:
            raise ValueError(
                f"{where}.neighbours: replay needs the recording: neighbours: {{mode: replay, path: ...}}"
            )
        if "{step}" not in cfg.replay_path:
            raise ValueError(
                f"{where}.neighbours.path {cfg.replay_path!r} needs {{step}}: the slice replays the recording of the real run's "
                "own step at every step (the real run's record_pipeline path has it too)"
            )
    if cfg.neighbours in ("synthetic", "traffic") and cfg.rank != 0:
        refuse(
            f"neighbours: {cfg.neighbours} for rank {cfg.rank} (it needs the carry shapes of a recording; use neighbours: replay)"
        )
    if cfg.cp != 1 or cp > 1:
        if not pp_cp:
            refuse(f"context parallelism (virtual cp {cfg.cp}, parallelism.sp_size {cp})")
        if cfg.cp != cp:
            raise ValueError(
                f"{where}.cp ({cfg.cp}) must equal parallelism.sp_size ({cp}): the slice runs on the context-parallel ranks its stage "
                "has in the real pipeline, so both name that degree"
            )
        # traffic, replayed idle gaps and emulated replicas are validated without context parallelism
        if cfg.neighbours == "traffic":
            refuse(f"neighbours: traffic with context parallelism (virtual cp {cfg.cp})")
        if cfg.timing != "free":
            refuse(f"timing: {cfg.timing} with context parallelism (virtual cp {cfg.cp})")
        if cfg.dp_replicas != 1:
            refuse(f"dp_replicas: {cfg.dp_replicas} with context parallelism (virtual cp {cfg.cp})")
    if tp > 1:
        refuse(f"tensor parallelism (parallelism.tp_size {tp})")
    if dp_replicate > 1:
        refuse(f"hybrid sharding (parallelism.dp_replicate {dp_replicate})")
    if checkpoints:
        refuse("a checkpoint or export (training.save_steps, training.output_dir with checkpoint.final_save)")
    checkpointed = options.flag("primus_diffusion_parallel.activation_checkpointing", False)
    if checkpointed and skip_last_blocks_from_options():
        refuse(
            f"{SKIP_LAST_KEY} (a slice is validated with activation checkpointing off or on for every block)"
        )
    _refuse_unsupported_runs(where, sharding, quantized, lora, objective, data_source)
    if (
        sharding in _FLAT_SHARDINGS
    ):  # a real pipeline refuses it too (``flat_buckets.refuse_model_parallel``, ``pp_size > 1``)
        raise ValueError(
            f"{where} is refused with primus_diffusion_parallel.sharding: {sharding}: the flat buckets and the sharded optimizer "
            "are not tested with pipeline parallelism, and a slice plays one rank of a pipeline (use zero2 / zero3)"
        )
    if ep > 1:
        from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

        router = EpConfig.from_options().router
        if router != "token_choice":
            refuse(
                f"expert parallelism with primus_diffusion_moe.router: {router} (token_choice is supported)"
            )
    if grad_accum != cfg.microbatches:
        raise ValueError(
            f"{where}.microbatches ({cfg.microbatches}) must equal training.gradient_accumulation_steps ({grad_accum}): "
            "the micro-batches of an accumulation are the pipeline micro-batches"
        )
    from primus.backends.diffusion.diffusers.distributed.action_record import (
        RecordConfig,
    )

    record = RecordConfig.from_options()
    if record.pipeline is not None:
        raise ValueError(
            f"{SECTION}.record_pipeline records a real pipeline; a slice run replays one (set it on the real run, "
            f"and {where}.neighbours: {{mode: replay, path: ...}} here)"
        )


# --------------------------------------------------------------------------------------------- build hooks


class SliceBuildHook:
    """Order 350 (the pipeline hook's): keep the chunks of the virtual rank (``pp.build_virtual_stage``, the layout ``PpConfig`` gives
    the real pipeline) and make their :class:`slice_runner.StageChunk` modules. Activation checkpointing (300) has run on the whole model
    by now, so the chunks hold the checkpointed blocks; the expert-parallel layers (271-275) are in place."""

    name = "pipeline_slice"
    order = PP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        return slice_config() is not None

    def apply(self, model: Any, config: Any) -> Any:
        cfg = slice_config()
        pm = get_parallel_mesh()
        ep = pm.dims.ep_fold_size if pm is not None and pm.dims.ep > 1 else None
        shard = pm.dims.dp_shard if pm is not None else 1
        model = build_virtual_stage(
            model,
            cfg.pp,
            cfg.V,
            cfg.rank,
            cfg=PpConfig.from_options(),
            schedule=cfg.placement,
            shard=shard,
            expert_shard=ep,
        )
        setattr(model, CHUNKS_ATTR, stage_chunks(model, cfg))
        if pm is None or pm.rank == 0:
            for line in model.pp_layout_report:
                _log_rank_0(line)
        return model


class SliceShardBuildHook:
    """Order 400 (the FSDP hook's): every chunk is an FSDP2 root over the data-parallel shard group, with the policy the engine's FSDP hook
    gives its stage (:func:`fsdp.fsdp_kwargs`). The experts' own unit (order 390, :func:`ep.apply_expert_fsdp`) was applied to the
    stage's model before, as in the engine; the chunk's FSDP2 root leaves a nested unit's parameters to it. It shards the chunks of any
    model that has them: the slice's and the pipeline engine's with two chunks per rank (``pp_virtual.build_virtual_rank``).
    """

    name = "pipeline_slice_fsdp"
    order = SHARD_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        pm = get_parallel_mesh()
        return (
            getattr(model, CHUNKS_ATTR, None) is not None
            and sharding_from_options() in FSDP_SHARDINGS
            and pm is not None
            and pm.mesh is not None
        )

    def apply(self, model: Any, config: Any) -> Any:
        pm = get_parallel_mesh()
        for chunk in getattr(model, CHUNKS_ATTR):
            check_uniform_param_dtype(
                chunk
            )  # as the engine's FSDP hook does: a clear error before FSDP2's own
            apply_fsdp(chunk, pm, **fsdp_kwargs(chunk, config))
            chunk.bind_parameters()  # the model's bare parameters become the chunk's shards before the weights are allocated
        return model


# --------------------------------------------------------------------------------------------- the engine


def _pair_group():
    """The process group of this rank's pair: ranks ``2j`` and ``2j + 1`` of the world (collective: every rank makes every pair's group)."""
    import torch.distributed as dist

    world = dist.get_world_size()
    if world % 2:
        raise ValueError(
            f"{SECTION}.{VIRTUAL_KEY}.neighbours: traffic pairs the ranks of the slice's world (2j with 2j + 1), which needs an "
            f"even number of ranks, got {world}"
        )
    mine = None
    for first in range(0, world, 2):
        group = dist.new_group([first, first + 1])
        if dist.get_rank() in (first, first + 1):
            mine = group
    return mine


def _cp_size(pm: Any) -> int:
    """The context-parallel degree of the parallel mesh ``pm`` (1 without CP)."""
    return int(getattr(getattr(pm, "dims", None), "cp", 1) or 1)


def _one_rank_group():
    """A process group of this process only (collective: every rank makes every group)."""
    import torch.distributed as dist

    mine = None
    for r in range(dist.get_world_size()):
        group = dist.new_group([r])
        if r == dist.get_rank():
            mine = group
    return mine


class SliceEngine(PipelineEngine):
    """``PipelineEngine`` for a slice run: the loop, the loss closure, the first-stage and per-micro-batch inputs, the autocast, the aux
    scale and the optimizer step are the pipeline engine's; the schedule is :class:`slice_runner.SliceRunner` over the stage's chunks, with
    no pipeline communication. See the module docstring."""

    _gap_note_logged = False  #: ``timing: replay``: the first replayed step has been said in the log
    _replicate_note_logged = (
        False  #: ``dp_replicas > 1``: the first step's all-reduce has been said in the log
    )

    def __init__(self, model, config=None, extension_points=None, sampler=None):
        super().__init__(model, config, extension_points, sampler)
        cfg = slice_config()
        if cfg is None:
            raise RuntimeError(f"SliceEngine needs {SECTION}.{VIRTUAL_KEY}")
        self.slice_config: SliceConfig = cfg
        self._runner: Optional[SliceRunner] = None
        self._norm_note_logged = False
        self._slice_step = 0  #: steps run so far (1-based inside ``_run_schedule``): the step of the recording a replay takes
        self._replay_path: Optional[str] = None  #: the replay path of this rank, ``{step}`` still open

    # ------------------------------------------------------------------ build
    def initialize(self) -> None:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            raise ValueError(
                f"{SECTION}.{VIRTUAL_KEY} needs an initialised process group (the stage's torch pipeline objects read the rank and "
                "size): a single-process slice run is not supported yet; launch it with at least 2 ranks"
            )
        DiffusersEngine.initialize(self)  # not the pipeline engine's: that one wants pp_size > 1
        chunks = getattr(self.module, CHUNKS_ATTR, None)
        if chunks is None or getattr(self.module, "pp_stages", None) is None:
            raise RuntimeError("the slice build hook did not run (distributed.register must be imported)")
        known = {id(p) for p in self.module.parameters()}
        stage = {id(p) for _, p in chunk_named_parameters(chunks)}
        if known != stage:
            raise RuntimeError(
                f"the stage model holds {len(known - stage)} parameters that are not a chunk's and the chunks hold {len(stage - known)} "
                "that are not the model's: the optimizer, the clip and the checkpoint would not see the parameters the step updates"
            )
        self.fold_grad_clip = False  # the clip below is explicit

    def _trainable_parameters(self) -> list:
        chunks = getattr(self.module, CHUNKS_ATTR, None)
        if chunks is None:
            return super()._trainable_parameters()
        return [p for _, p in chunk_named_parameters(chunks) if p.requires_grad]

    def _is_fsdp(self) -> bool:
        from torch.distributed.fsdp import FSDPModule

        chunks = getattr(self.module, CHUNKS_ATTR, None) or []
        return bool(chunks) and all(isinstance(c, FSDPModule) for c in chunks)

    @property
    def owns_last_stage(self) -> bool:
        cfg = self.slice_config
        return cfg.n_stages - 1 in cfg.stage_ids()

    def _make_records(self) -> Any:
        from primus.backends.diffusion.diffusers.distributed.action_record import (
            EngineRecords,
            RecordConfig,
        )

        cfg = RecordConfig.from_options()
        if not cfg.enabled:
            return None
        s = self.slice_config
        return EngineRecords(
            cfg,
            self._pmesh(),
            s.rank,
            s.pp,
            self._microbatches,
            self.config.device,
            "slice",
            s.schedule,
            ranks_over_pp=1,
        )

    # ------------------------------------------------------------------ the replayed recording
    def _recording_for(self, step: int) -> Recording:
        """The real run's recording of ``step`` (``neighbours: replay``): a slice step replays the recording of the real step with the
        same number, tensors and global gradient norm. The file is read here, in the caller's thread, before the step's actions start
        (:meth:`_run_schedule` calls this ahead of the schedule): a read in a second thread during the step would slow the host thread
        that issues the timed actions, and the real stage has no such thread."""
        cfg, pm = self.slice_config, self._pmesh()
        if self._replay_path is None:
            from primus.backends.diffusion.diffusers.distributed.action_record import (
                resolve_path,
            )

            self._replay_path = resolve_path(
                cfg.replay_path,
                f"{VIRTUAL_KEY}.neighbours.path",
                cfg.rank,
                pm.dp_rank,
                1,
                pm.dp_size,
                keep=("step",),
                cp_rank=pm.cp_rank if _cp_size(pm) > 1 else 0,
                cp_size=_cp_size(pm),
            )
            _log_rank_0(
                f"slice run (neighbours: replay): step n replays the boundary tensors and the global gradient norm of step n of the "
                f"real run ({self._replay_path}); a step without a recording is an error"
            )
        return self._read_recording(step)

    def _read_recording(self, step: int) -> Recording:
        path = self._replay_path.format(step=step)
        if not os.path.exists(path):
            raise ValueError(
                f"no recording for step {step}: {path} does not exist. A slice step replays the recording of the real run's step "
                f"with the same number; the real run writes the steps after {SECTION}.record_warmup_steps (default 1; 0 records "
                "step 1 as well), and a slice run of N steps needs N recordings"
            )
        recording = Recording.load(path)
        if torch.device(self.config.device).type == "cuda":
            # page-locked, so that a replayed receive is an asynchronous copy (ReplayNeighbours refuses a pageable source): pinned here,
            # in the read before the step's actions, not in them
            recording.pin_memory()
        if recording.step is not None and recording.step != step:
            raise ValueError(f"{path} is the recording of step {recording.step}; step {step} was asked for")
        pm = self._pmesh()
        for what, mine, theirs in (
            ("data-parallel size", pm.dp_size, recording.dp_size),
            ("expert-parallel size", int(pm.dims.ep), recording.ep),
            # a file without the field predates PP x CP, which was refused: it was recorded without context parallelism
            ("context-parallel size", _cp_size(pm), 1 if recording.cp is None else recording.cp),
        ):
            if theirs is not None and theirs != mine:
                raise ValueError(
                    f"{path} was recorded at {what} {theirs}, this run has {mine}: the replay would feed another data layout"
                )
        return recording

    # ------------------------------------------------------------------ the step
    def _build_runner(self, recording: Optional[Recording]) -> SliceRunner:
        cfg = self.slice_config
        replay = None
        if cfg.timing == "replay":
            from primus.backends.diffusion.diffusers.distributed.action_record import (
                RecordConfig,
            )

            # the costs are measured after the real run's own warm-up: step 1 of a GPU run carries lazy initialisation and first launches
            replay = ReplayTiming(warmup_steps=RecordConfig.from_options().warmup_steps)
        return SliceRunner(
            cfg,
            self.module,
            loss_fn=self._loss_closure,
            device=self.config.device,
            group=_one_rank_group(),
            recording=recording,
            chunks=getattr(self.module, CHUNKS_ATTR),
            replay=replay,
            traffic_group=_pair_group() if cfg.neighbours == "traffic" else None,
        )

    def _run_schedule(self, micros) -> Dict[str, Any]:
        M = len(micros)
        cfg = self.slice_config
        if M != cfg.microbatches:
            raise ValueError(
                f"the loop ran {M} micro-batches per step, {SECTION}.{VIRTUAL_KEY}.microbatches is {cfg.microbatches}"
            )
        self._micros, self._mb_metrics, self.loss_calls, self._unscaled = micros, {}, 0, {}
        self._factor = micros[-1].loss_scale * M
        if abs(self._factor - 1.0) < 1e-12:
            self._factor = 1.0
        if self._records is not None:
            self._records.begin_step()
        self._slice_step += 1
        try:
            recording = self._recording_for(self._slice_step) if cfg.neighbours == "replay" else None
            if self._runner is None:
                self._runner = self._build_runner(recording)
            elif recording is not None:
                self._runner.use_recording(recording)
            shape = tuple(micros[0].xt.shape)
            first = 0 in self._runner.chunks
            arg_mbs = [self._first_args(m) for m in micros] if first else [()] * M
            kwarg_mbs = [{"shape": shape, **self._stage_extra(m)} for m in micros]
            with self._autocast():
                result = self._runner.step(arg_mbs, kwarg_mbs)
            if cfg.timing == "replay" and result.replayed and not self._gap_note_logged:
                self._gap_note_logged = True
                _log_rank_0(
                    f"slice run (timing: replay): {len(result.gaps)} idle gaps of {sum(g for _, g, _ in result.gaps):.4f} s in total "
                    "before this stage's receives, from the simulator and the action costs of the step after the warm-up"
                )
            if cfg.dp_replicas > 1 and not self._replicate_note_logged:
                self._replicate_note_logged = True
                rep = result.replicate
                _log_rank_0(
                    f"slice run (dp_replicas: {cfg.dp_replicas}): the end of every step all-reduces {rep['groups']} replicate buffers of "
                    f"{rep['bytes']} bytes in total over this stage's world, through a scratch of {rep['scratch_bytes']} bytes that is freed "
                    "after each step (nothing is held between steps; no gradient changes)"
                )
            if self._records is not None:
                self._records.end_schedule(result.times)
            if not self.owns_last_stage:
                return {"loss": float("nan"), "metrics": {}}  # no loss on this stage: not 0
            losses = [float(self._unscaled[i]) for i in range(M)]  # unscaled (see ``_loss_closure``)
            metrics = {k: float(v) for k, v in self._mb_metrics.get(M - 1, {}).items()}
        finally:
            self._micros = []
        return {"loss": self._dp_sum(losses), "metrics": metrics}

    # ------------------------------------------------------------------ gradient norm
    def _global_norm_sq(self, sq: torch.Tensor) -> torch.Tensor:
        """The squared global gradient norm the clip uses: ``replay`` takes the real run's recorded value (the stage's own norm is one
        part of it); ``synthetic`` has no other stage, so the stage's local norm (said once)."""
        runner = self._runner
        if self.slice_config.neighbours == "replay":
            recording = None if runner is None else runner._recording
            if recording is None or recording.grad_norm_sq is None:
                raise ValueError(
                    "the recording holds no global gradient norm: record the real pipeline with "
                    f"{SECTION}.record_pipeline (a recording of an older version has none)"
                )
            return torch.tensor(recording.grad_norm_sq, dtype=torch.float32, device=sq.device)
        if not self._norm_note_logged:
            self._norm_note_logged = True
            _log_rank_0(
                f"slice run (neighbours: {self.slice_config.neighbours}): the gradient clip uses this stage's local gradient norm; the "
                "real pipeline's global norm is not available (neighbours: replay clips with the recorded one)"
            )
        return sq
