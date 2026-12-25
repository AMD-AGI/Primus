###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_pp.virtual_stages: 2``: the pipeline engine with two model chunks per rank, run by torch's interleaved 1F1B,
zero-bubble V (``schedule: zbv``) or DualPipeV (``schedule: dualpipev``).

A pipeline of ``pp_size`` ranks with ``virtual_stages: 2`` has ``2 * pp_size`` stages. With ``schedule: 1f1b`` rank ``r`` holds stages
``r`` and ``r + pp_size`` (the looped placement: stage ``s`` lives on rank ``s % pp_size``), so every stage's neighbours are on the
adjacent rank (rank ``pp_size - 1`` hands over to rank 0 for the second lap). With ``schedule: zbv`` or ``dualpipev`` the placement is the
V: rank ``r`` holds stages ``r`` and ``2 * pp_size - 1 - r``, the stages go down the ranks and back up, the last rank holds two adjacent
stages (it hands one to the other without a send) and rank 0 holds the first **and the last** stage, so the loss, and the broadcast of
the step's losses, are on rank 0 (``_loss_pp_rank``). The layout is the one of ``pp_layout.resolve_layout`` for ``2 * pp_size`` stages;
the keys that fix or weigh a stage (``split``, ``first_stage_blocks``, ``last_stage_blocks``, ``balance: cost``) are not supported yet
with two chunks per rank.

What is the same as the one-stage engine (``pp.PipelineEngine``, which this subclass extends): the micro-batch buffering, the noise
and loss replay, the loss closure, the autocast, the aux-loss scale, the global gradient norm and clip, and the stage forward of the
model's ``pp_plan()`` (every chunk is that forward over its own blocks). What differs:

* the model keeps the blocks of both chunks (``pp.build_virtual_stage``) and :class:`slice_runner.StageChunk` modules, one per stage
  (the slice runner's chunk class, built by :func:`build_virtual_rank`); each chunk is its own FSDP2 root (``fsdp.apply_fsdp`` with
  the policy of ``fsdp.fsdp_kwargs``, applied by the slice's ``slice_engine.SliceShardBuildHook``, which shards the chunks of any
  model that has them), which torch's runtime needs to unshard, reshard and reduce one stage at a time;
* the schedule is ``ScheduleInterleaved1F1B``, ``ScheduleZBVZeroBubble`` or ``ScheduleDualPipeV`` over one ``PipelineStage`` per chunk,
  with torch's own defaults for the FSDP look-ahead and the reduce-grad placement; the executed action list is torch's lowered list.
  ZBV and DualPipeV split the backward of some micro-batches into an input half (``I``) and a weight half (``W``); each stage's weight
  gradients still land in micro-batch order, so the accumulated gradients equal the one-chunk 1F1B's bit for bit (tests assert that order
  from the action list first). DualPipeV's ``OVERLAP_F_B`` action runs its forward and backward one after the other
  (``primus_diffusion_pp.overlap: sequential``, torch's own execution) or on two threads that meet at the expert-parallel all-to-alls
  (``overlap: threaded``, ``pp_overlap.py``);
* the static stage metadata is made by one no-grad dry run that follows the stages in order across the ranks (the stage-to-rank map of
  the placement; two adjacent stages of one rank pass the activation directly).

Supported: Wan and token-choice or expert-choice Nucleus with ``sharding: zero2 / zero3``, plain activation checkpointing (interleaved
1F1B), expert parallelism, ``stage_metadata: static`` and ``schedule: 1f1b / zbv / dualpipev``. Refused at setup, each with its message:
more than two chunks per rank, ``schedule: zbv`` or ``dualpipev`` without ``virtual_stages: 2``, ``schedule: gpipe``,
``stage_metadata: dynamic``, the layout keys above, a number of micro-batches that torch's interleaved schedule does not take (a multiple
of ``max(1, M // pp_size)`` is needed) or, for DualPipeV, fewer than ``2 * pp_size``, hybrid sharding (``dp_replicate``), a checkpoint or
export (the chunks are not the model's FSDP root, so the model's state-dict paths do not apply yet), the recording keys
(``record_pipeline``, ``record_actions``, ``record_warmup_steps``: the schedule built here does not attach the recorder) and an
explicit ``primus_diffusion_parallel.no_reshard_units`` (it would apply to each chunk, not to the model) and resuming from a checkpoint
(``checkpoint.resume`` on and a complete ``step_N`` in ``training.output_dir``; the engine's ``load_checkpoint`` raises
``NotImplementedError`` as the backstop). ZBV and DualPipeV also refuse
activation checkpointing, ``primus_diffusion_moe.expert_backend: grouped_mm`` (the grouped GEMM's backward computes the input and the
weight gradient in one call, so the I / W split would run it twice; ``primus_diffusion_pp.defer_wgrad: true`` accepts it and computes the
experts' weight gradient in the W step, see ``wgrad_store.py``, and is refused without ``grouped_mm``) and ``reshard_after_forward: true`` or
``reshard_root_after_forward: true`` in every ``overlap`` mode (torch's I / W split reads a stage's parameters before FSDP2 re-gathers
them, so the weight half of a resharded unit, or of a chunk root, which each chunk is, runs on sharded parameters and the gradients are
lost or wrong; a value the perf policy resolved is refused when the engine builds the schedule).
Compile works with all three schedules. The interleaved 1F1B (``schedule: 1f1b``) runs one full backward per micro-batch, so a
compiled block's backward runs once, and the chunks share one compile cache per block class. ``zbv`` and ``dualpipev`` would run a
compiled block's backward node twice with torch's input / weight backward split, so with compile their stages are always built with the
deferred-weight-gradient stage of ``wgrad_store.py`` (the store is empty without ``defer_wgrad``): every backward is one full backward and
the W action runs only the deferred tasks. ``zbv`` with compile needs ``defer_wgrad: true`` (without it every W step would be empty and the
zero-bubble V would keep its bubbles: refused at setup); ``dualpipev`` needs nothing, the overlap is its gain. A compiled
``overlap: threaded`` DualPipeV runs its first schedule step with the sequential ``OVERLAP_F_B`` so every compile (dynamo on the first
forward, AOTAutograd on the first backward) runs while nothing else runs; the threaded overlap applies from step 2. A recompile after step 1
compiles while the other thread runs: not validated. Context and tensor
parallelism, quantization, LoRA and the other refusals of ``pp.validate_pp`` hold as they do for one stage per rank.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.pp import (
    SECTION,
    V_SCHEDULES,
    PipelineEngine,
    PpConfig,
    _eager_dry_run,
    _meta_of,
    _recv_objects,
    _reshard,
    _send_objects,
    build_virtual_stage,
    require_fsdp_root,
    virtual_stage_ids,
)
from primus.backends.diffusion.diffusers.distributed.slice_engine import CHUNKS_ATTR
from primus.backends.diffusion.diffusers.distributed.slice_runner import (
    StageChunk,
    chunk_named_parameters,
    chunks_of_stages,
)
from primus.backends.diffusion.diffusers.engine.engine import DiffusersEngine

NO_RESHARD_KEY = "primus_diffusion_parallel.no_reshard_units"
RESHARD_KEY = "primus_diffusion_parallel.reshard_after_forward"
ROOT_KEY = "primus_diffusion_parallel.reshard_root_after_forward"  #: unset: the root follows ``reshard_after_forward``
AC_KEY = "primus_diffusion_parallel.activation_checkpointing"
EXPERT_BACKEND_KEY = "primus_diffusion_moe.expert_backend"
PLACEMENT = "looped"  #: stage ``s`` lives on rank ``s % pp_size`` (torch's default stage-to-rank mapping): ``schedule: 1f1b``
V_PLACEMENT = "v"  #: stages ``r`` and ``2 * pp_size - 1 - r`` on rank ``r`` (torch's ``style="v"``): ``schedule: zbv / dualpipev``
#: the layout keys that fix or weigh a stage: not supported yet with two chunks per rank
FIXED_LAYOUT_KEYS = ("split", "first_stage_blocks", "last_stage_blocks", "prologue_cost", "epilogue_cost")


def compile_enabled() -> bool:
    """Per-block compile is on for this run (``primus_diffusion_compile.enable``, as resolved)."""
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    return CompileConfig.from_options().enable


# --------------------------------------------------------------------------------------------- placement


def placement(schedule: str) -> str:
    """The stage placement of a schedule: the V for ``zbv`` and ``dualpipev``, the looped one for the interleaved ``1f1b``."""
    return V_PLACEMENT if schedule in V_SCHEDULES else PLACEMENT


def stage_rank(stage: int, pp: int, place: str) -> int:
    """The pipeline rank that holds ``stage`` of the ``2 * pp`` stages (torch's ``generate_stage_to_rank_mapping``)."""
    if not 0 <= stage < 2 * pp:
        raise ValueError(f"stage {stage} does not exist in a pipeline of {pp} ranks x 2 chunks")
    if place == PLACEMENT:
        return stage % pp
    if place == V_PLACEMENT:
        return stage if stage < pp else 2 * pp - 1 - stage
    raise ValueError(f"virtual stage placement must be {PLACEMENT!r} or {V_PLACEMENT!r}, got {place!r}")


# --------------------------------------------------------------------------------------------- refusals


def interleaved_rounds(pp: int, microbatches: int) -> int:
    """The number of rounds torch's ``ScheduleInterleaved1F1B`` cuts ``microbatches`` into: ``max(1, M // pp)``."""
    return max(1, microbatches // pp)


def interleaved_accepts(pp: int, microbatches: int) -> bool:
    """Torch's rule for the micro-batch count of the interleaved 1F1B schedule: a multiple of its number of rounds."""
    return microbatches >= 1 and microbatches % interleaved_rounds(pp, microbatches) == 0


def dualpipev_accepts(pp: int, microbatches: int) -> bool:
    """Torch's rule for the micro-batch count of ``ScheduleDualPipeV``: at least as many micro-batches as stages (``2 * pp``)."""
    return microbatches >= 2 * pp


def validate_virtual(
    pp: int,
    cfg: PpConfig,
    grad_accum: int,
    dp_replicate: int = 1,
    checkpoints: bool = False,
    resume_from: Optional[str] = None,
) -> None:
    """The refusals of two chunks per rank (``virtual_stages > 1`` or a V schedule), at setup (``pp > 1``; the refusals every pipeline
    has are ``pp.validate_pp``'s). ``resume_from`` is the complete checkpoint the loop would resume from (the newest ``step_N`` of
    ``training.output_dir`` while ``checkpoint.resume`` is on; every rank sees the same directory, as the resume needs), else ``None``.
    """
    v_schedule = cfg.schedule in V_SCHEDULES
    if cfg.virtual_stages <= 1 and not v_schedule:
        return
    where = f"{SECTION}.virtual_stages: {cfg.virtual_stages}"

    def refuse(what: str) -> None:
        raise ValueError(f"{where} is not supported yet with {what}")

    if v_schedule and cfg.virtual_stages != 2:
        raise ValueError(
            f"{SECTION}.schedule: {cfg.schedule} needs {SECTION}.virtual_stages: 2 (the V placement has exactly two chunks per rank), "
            f"got {cfg.virtual_stages}"
        )
    if cfg.schedule == "gpipe":
        refuse(
            f"{SECTION}.schedule: {cfg.schedule} (virtual_stages: 2 runs torch's interleaved 1F1B, zero-bubble V or DualPipeV; "
            f"set {SECTION}.schedule: 1f1b, zbv or dualpipev)"
        )
    if cfg.stage_metadata != "static":
        refuse(f"{SECTION}.stage_metadata: {cfg.stage_metadata} (use static)")
    keys = [k for k in FIXED_LAYOUT_KEYS if getattr(cfg, k) is not None]
    if cfg.balance != "even":
        keys.append("balance")
    if keys:
        refuse(
            f"{SECTION}.{', '.join(keys)} (the blocks are spread evenly over the {pp * cfg.virtual_stages} stages)"
        )
    if dp_replicate > 1:
        refuse(f"hybrid sharding (parallelism.dp_replicate {dp_replicate})")
    from primus.backends.diffusion.diffusers.distributed.action_record import (
        RecordConfig,
    )

    record = RecordConfig.from_options()
    record_keys = [
        key
        for key, on in (
            ("record_pipeline", record.pipeline is not None),
            ("record_actions", record.actions is not None),
            ("record_warmup_steps", options.explicit(f"{SECTION}.record_warmup_steps")),
        )
        if on
    ]
    # the interleaved schedule built here does not attach the recorder (_build_schedule); the one-chunk engine's does
    if record_keys:
        refuse(
            f"{SECTION}.{', '.join(record_keys)} (the pipeline and action recordings are not wired for two chunks per rank yet)"
        )
    if options.explicit(NO_RESHARD_KEY):
        refuse(
            f"{NO_RESHARD_KEY} (the unit indices would apply to each chunk's own units, not to the model's; "
            "leave it unset: the perf policy's default keeps each chunk's last unit)"
        )
    if checkpoints:
        refuse(
            "a checkpoint or export (training.save_steps, checkpoint.final_save with training.output_dir, "
            "primus_diffusion_export)"
        )
    if resume_from:
        refuse(
            f"resuming from a checkpoint ({resume_from} is complete and checkpoint.resume is on; set checkpoint.resume: false "
            "or use an empty training.output_dir)"
        )
    if v_schedule:
        _validate_v_schedule(pp, cfg, grad_accum)
    elif not interleaved_accepts(pp, grad_accum):
        rounds = interleaved_rounds(pp, grad_accum)
        valid = [m for m in range(1, grad_accum + 2 * pp + 1) if interleaved_accepts(pp, m)]
        below = [m for m in valid if m < grad_accum]
        above = [m for m in valid if m > grad_accum]
        near = ", ".join(str(m) for m in (below[-1:] + above[:1]))
        raise ValueError(
            f"{where} with parallelism.pp_size: {pp} runs torch's interleaved 1F1B, which needs "
            f"training.gradient_accumulation_steps (the micro-batches) to be a multiple of its number of rounds "
            f"max(1, M // pp_size): got M = {grad_accum}, {rounds} rounds; use {near} (the nearest values it takes)"
        )


def _validate_v_schedule(pp: int, cfg: PpConfig, grad_accum: int) -> None:
    """What ``schedule: zbv`` and ``schedule: dualpipev`` refuse beyond the other two-chunk schedules."""
    what = f"{SECTION}.schedule: {cfg.schedule}"
    if options.flag(AC_KEY, False):
        raise ValueError(
            f"{what} is refused with {AC_KEY}: true (TorchTitan refuses expert parallelism with DualPipeV and activation "
            "checkpointing; the zero-bubble V is held to the same rule in this version): leave activation checkpointing off"
        )
    if cfg.schedule == "zbv" and not cfg.defer_wgrad and compile_enabled():
        from primus.backends.diffusion.diffusers.compile.config import (
            SECTION as COMPILE,
        )

        raise ValueError(
            f"{what} is refused with {COMPILE}.enable: true without {SECTION}.defer_wgrad: true: a compiled block's backward is "
            "one autograd node that torch's input / weight split cannot divide, so every weight gradient is computed in the input "
            "step and the W steps would be empty (the zero-bubble V would keep its bubbles). Use schedule: dualpipev or "
            "schedule: 1f1b with virtual_stages: 2, or leave compile off"
        )
    grouped = options.string(EXPERT_BACKEND_KEY, "").lower() == "grouped_mm"
    if grouped and not cfg.defer_wgrad:
        raise ValueError(
            f"{what} is refused with {EXPERT_BACKEND_KEY}: grouped_mm: the grouped GEMM's backward computes the input and the "
            "weight gradient in one call, so torch's input / weight backward split would run it twice (use expert_backend: loop, "
            f"or {SECTION}.defer_wgrad: true, which computes the experts' weight gradient in the W step)"
        )
    if cfg.defer_wgrad and not grouped:
        raise ValueError(
            f"{SECTION}.defer_wgrad: true defers the weight gradient of the grouped GEMM experts and needs {EXPERT_BACKEND_KEY}: "
            "grouped_mm (the loop and batched backends have nothing to defer)"
        )
    if cfg.defer_wgrad:
        from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
            require_wgrad_sink,
        )

        require_wgrad_sink()  # a Turbo without wgrad_sink would fail in the first expert forward, not at setup
    if cfg.schedule == "dualpipev" and not dualpipev_accepts(pp, grad_accum):
        raise ValueError(
            f"{what} with parallelism.pp_size: {pp} needs training.gradient_accumulation_steps (the micro-batches) >= "
            f"{2 * pp} (torch's DualPipeV takes at least as many micro-batches as stages), got M = {grad_accum}"
        )
    key = _resharded_key(explicit_only=True)
    if key:
        raise ValueError(_resharded(what, key))


def _resharded(what: str, key: str) -> str:
    return (
        f"{what} is refused with {key}: true: torch's input / weight backward split reads a stage's parameters before FSDP2 "
        f"re-gathers them, so the weight half finds them still sharded and their gradients are lost or wrong (use {key}: false, "
        "the pipeline default)"
    )


def _resharded_key(explicit_only: bool) -> Optional[str]:
    """The key that makes FSDP2 reshard a chunk's parameters after the forward, or ``None``. ``explicit_only``: what the config sets
    (setup; a blank value is unset); otherwise the values the FSDP policy will apply, a perf policy's resolved ones included.
    ``zero2`` never reshards after the forward, unit or root; an unset root value follows the unit value, which is checked on its own.
    """
    from primus.backends.diffusion.diffusers.distributed.ddp import (
        sharding_from_options,
    )

    if sharding_from_options() == "zero2":
        return None
    for key, default in ((RESHARD_KEY, True), (ROOT_KEY, None)):
        if explicit_only and not options.explicit(key):
            continue
        if options.flag(key, False if explicit_only else default):
            return key
    return None


def refuse_resharded_v_chunks(schedule: str) -> None:
    """The engine-time half of the refusal of ``reshard_after_forward: true`` and ``reshard_root_after_forward: true`` for
    ``zbv`` and ``dualpipev``: setup sees only an explicit true, a value the perf policy resolved to true is refused here.
    """
    key = _resharded_key(explicit_only=False)
    if key:
        raise ValueError(_resharded(f"{SECTION}.schedule: {schedule}", key))


# --------------------------------------------------------------------------------------------- chunks
# The chunk module is the slice runner's ``StageChunk``, its FSDP2 roots are made by ``slice_engine.SliceShardBuildHook`` and the
# "model keeps chunks" predicate is ``fsdp.is_slice_stage``: one of each for both engines.


def build_virtual_rank(model: Any, pm: Any, cfg: PpConfig) -> Any:
    """The pipeline build hook's work for ``virtual_stages > 1``: trim the model to the blocks of both chunks of this rank (no stage
    forward is installed) and make the chunk modules."""
    ep = pm.dims.ep_fold_size if pm.dims.ep > 1 else None
    model = build_virtual_stage(
        model,
        pm.dims.pp,
        cfg.virtual_stages,
        pm.pp_rank,
        cfg=cfg,
        schedule=placement(cfg.schedule),
        shard=pm.dims.dp_shard,
        expert_shard=ep,
    )
    stages = virtual_stage_ids(pm.dims.pp, cfg.virtual_stages, pm.pp_rank, placement(cfg.schedule))
    setattr(model, CHUNKS_ATTR, chunks_of_stages(model, stages, pm.dims.pp * cfg.virtual_stages, "this rank"))
    return model


# --------------------------------------------------------------------------------------------- the I / W split's sends


def _storage(t: torch.Tensor) -> int:
    return (t.to_local() if hasattr(t, "to_local") else t).untyped_storage().data_ptr()


def unshare_sent_input_grads(stage: Any, chunk_id: int) -> int:
    """After the input half (``I``) of a backward: give the ``SEND_B`` of ``chunk_id`` its own copy of every input gradient that shares
    storage with a gradient the stage keeps for the weight half (``W``). Returns the number of copies.

    The runtime retires a ``SEND_B`` only at its ``WAIT_SEND_B`` (in torch's lowered V lists, at the end of the step), and the transport
    may read the payload at any time before that. Torch's weight half sets ``weight.grad = dw`` without a copy, and the later weight
    halves and full backwards of the stage add into that tensor in place. Where autograd passed one gradient unchanged to both a stage
    input and a weight (Wan's ``scale_shift_table + temb.float()`` in a stage of one block, with one sample per micro-batch in fp32),
    the payload is that tensor: the next micro-batch rewrites a send still in flight, and the previous stage receives a different
    gradient depending on when the transport reads it.
    """
    if stage.is_first:  # no input gradient to send
        return 0
    # a KeyError here means torch moved the state of the input half: this copy would no longer happen
    param_groups, grads = stage.backward_state[chunk_id][1], stage.bwd_cache.get(chunk_id)
    if not param_groups or not grads:
        return 0
    kept = {
        _storage(g)
        for group in param_groups
        for grad_inputs in group.get("grads") or ()
        for g in grad_inputs or ()
        if isinstance(g, torch.Tensor)
    }
    copies = [isinstance(g, torch.Tensor) and _storage(g) in kept for g in grads]
    if any(copies):
        stage.bwd_cache[chunk_id] = tuple(g.clone() if c else g for g, c in zip(grads, copies))
    return sum(copies)


_V_STAGE_CLASS = None


def v_stage_class() -> type:
    """``PipelineStage`` for ``zbv`` and ``dualpipev`` without the deferred-weight-gradient stage: every input half of a backward
    hands its ``SEND_B`` a payload that the weight half cannot write (:func:`unshare_sent_input_grads`)."""
    global _V_STAGE_CLASS
    if _V_STAGE_CLASS is None:
        from torch.distributed.pipelining import PipelineStage

        class VStage(PipelineStage):
            def backward_one_chunk(
                self,
                bwd_chunk_id: int,
                loss: Any = None,
                full_backward: bool = True,
                last_backward: bool = False,
            ):
                out = super().backward_one_chunk(
                    bwd_chunk_id, loss=loss, full_backward=full_backward, last_backward=last_backward
                )
                if not full_backward:
                    unshare_sent_input_grads(self, bwd_chunk_id)
                return out

        _V_STAGE_CLASS = VStage
    return _V_STAGE_CLASS


# --------------------------------------------------------------------------------------------- the engine


class VirtualPipelineEngine(PipelineEngine):
    """``PipelineEngine`` for ``virtual_stages: 2``: the chunks of this rank run under torch's ``ScheduleInterleaved1F1B``,
    ``ScheduleZBVZeroBubble`` or ``ScheduleDualPipeV``. See the module docstring."""

    _overlap_registered = False  #: the threaded ``OVERLAP_F_B`` callback is registered on the schedule

    @property
    def _placement(self) -> str:
        return placement(self.pp_config.schedule)

    # ------------------------------------------------------------------ build
    def initialize(self) -> None:
        pm = self._pmesh()
        if pm is None or pm.dims.pp < 2:
            raise RuntimeError("VirtualPipelineEngine needs a parallel mesh with pp_size > 1")
        DiffusersEngine.initialize(
            self
        )  # not the one-stage engine's: that one wants a stage forward on the model
        chunks = getattr(self.module, CHUNKS_ATTR, None)
        if chunks is None or getattr(self.module, "pp_stages", None) is None:
            raise RuntimeError(
                "the pipeline build hook did not build the chunks (distributed.register must be imported)"
            )
        known = {id(p) for p in self.module.parameters()}
        stage = {id(p) for _, p in chunk_named_parameters(chunks)}
        if known != stage:
            raise RuntimeError(
                f"the stage model holds {len(known - stage)} parameters that are not a chunk's and the chunks hold {len(stage - known)} "
                "that are not the model's: the optimizer and the clip would not see the parameters the step updates"
            )
        self.fold_grad_clip = False  # the global clip is explicit

    @property
    def chunks(self) -> List[StageChunk]:
        return getattr(self.module, CHUNKS_ATTR)

    # ------------------------------------------------------------------ where the loss is
    def _loss_pp_rank(self, pm) -> int:
        """The rank of the last stage: ``pp - 1`` of the looped placement, rank 0 of the V placement."""
        return stage_rank(2 * pm.dims.pp - 1, pm.dims.pp, self._placement)

    def is_mp_src_rank_with_outputs(self) -> bool:
        pm = self._pmesh()
        if pm is None or self._placement == PLACEMENT:
            return super().is_mp_src_rank_with_outputs()
        # the V puts the last stage, hence the loss, on the first pipeline rank: the rank that holds the step's outputs is the one that
        # is the model-parallel source (the first stage's CP / TP source rank)
        return pm.dims.is_mp_src(pm.rank)

    def _is_fsdp(self) -> bool:
        from torch.distributed.fsdp import FSDPModule

        chunks = getattr(self.module, CHUNKS_ATTR, None) or []
        return bool(chunks) and all(isinstance(c, FSDPModule) for c in chunks)

    # ------------------------------------------------------------------ the step
    def _run_schedule(self, micros) -> Dict[str, Any]:
        if self._schedule is not None:
            self._register_overlap(
                self._schedule
            )  # a compiled run's second step: the threaded overlap starts here
        try:
            result = super()._run_schedule(micros)
            for store in getattr(self, "_wgrad_stores", ()):
                store.assert_all_run("the end of the schedule")
            return result
        except BaseException:
            for store in getattr(self, "_wgrad_stores", ()):
                store.discard()  # a failed step: nothing pending is accumulated
            raise
        finally:
            for chunk in self.chunks:  # at rest the model's bare parameters are the shards again
                chunk.bind_parameters()

    def _schedule_class(self):
        from torch.distributed.pipelining import (
            ScheduleDualPipeV,
            ScheduleInterleaved1F1B,
            ScheduleZBVZeroBubble,
        )

        return {
            "1f1b": ScheduleInterleaved1F1B,
            "zbv": ScheduleZBVZeroBubble,
            "dualpipev": ScheduleDualPipeV,
        }[self.pp_config.schedule]

    def _threaded(self) -> bool:
        """The DualPipeV step runs its ``OVERLAP_F_B`` actions on two threads (``primus_diffusion_pp.overlap: threaded``)."""
        return self.pp_config.schedule == "dualpipev" and self.pp_config.overlap == "threaded"

    def _first_step_sequential(self) -> bool:
        """The first schedule step of a compiled threaded DualPipeV runs its ``OVERLAP_F_B`` actions one after the other, as
        ``overlap: sequential`` does. Dynamo compiles a block on its first forward and AOTAutograd compiles its backward lazily, on the
        first backward, and neither compile is made safe for a second thread running the other half of an overlapped pair (the lazy
        backward compile takes no lock). Every compile therefore runs while nothing else runs (on a GPU the lazy backward compile runs inside
        the autograd engine's device thread while the schedule thread waits in ``backward()``); the threaded overlap applies from step 2. A
        recompile after step 1 (a rise in the graph count that rank 0 logs) compiles while the other thread runs: not validated.
        """
        return self._threaded() and self._schedule_steps == 0 and compile_enabled()

    def _register_overlap(self, schedule) -> None:
        """Register the threaded ``OVERLAP_F_B`` callback (once), except while the first compiled step must run sequentially."""
        if self._overlap_registered or not self._threaded() or self._first_step_sequential():
            return
        from torch.distributed.pipelining.schedules import OVERLAP_F_B

        from primus.backends.diffusion.diffusers.distributed.pp_overlap import (
            overlap_callback,
        )

        schedule.register_custom_function(OVERLAP_F_B, overlap_callback)
        self._overlap_registered = True

    def _build_schedule(self, micro, pm, ranks):
        from torch.distributed.pipelining import PipelineStage

        if self.pp_config.stage_metadata != "static":
            raise ValueError(
                f"{SECTION}.stage_metadata: {self.pp_config.stage_metadata} is not supported yet with virtual_stages"
            )
        if self.pp_config.schedule in V_SCHEDULES:
            refuse_resharded_v_chunks(self.pp_config.schedule)
        for chunk in self.chunks:
            require_fsdp_root(chunk)
        device = torch.device(self.config.device)
        n = pm.dims.pp * self.pp_config.virtual_stages
        meta = self._static_chunk_metadata(micro, pm, ranks, device, n)
        if self.pp_config.defer_wgrad or (self.pp_config.schedule in V_SCHEDULES and compile_enabled()):
            # the experts' weight gradient is computed in the W step: one store per chunk, the stage takes its tasks (``wgrad_store.py``).
            # With compile the stage is built for every V schedule, with or without deferred experts: its ``dw_builder`` makes every
            # backward one full backward (a compiled block's backward node runs once) and the store of a run without grouped_mm is empty
            from primus.backends.diffusion.diffusers.distributed.wgrad_store import (
                attach_wgrad_store,
                wgrad_stage_class,
            )

            stage_cls = wgrad_stage_class()
            self._wgrad_stores = [attach_wgrad_store(c, f"stage {c.stage}") for c in self.chunks]
            stages = [
                stage_cls(c, c.stage, n, device, group=pm.pp_group, store=store, **meta[c.stage])
                for c, store in zip(self.chunks, self._wgrad_stores)
            ]
        else:
            # zbv / dualpipev split a backward into I and W: their stages copy an input gradient the W half could write
            stage_cls = v_stage_class() if self.pp_config.schedule in V_SCHEDULES else PipelineStage
            stages = [
                stage_cls(c, c.stage, n, device, group=pm.pp_group, **meta[c.stage]) for c in self.chunks
            ]
        # torch's own defaults for the FSDP look-ahead (max_active_stages 3), the reduce-grad placement and the send budget
        schedule = self._schedule_class()(
            stages, self._microbatches, loss_fn=self._loss_closure, scale_grads=True
        )
        self._register_overlap(schedule)
        return schedule

    def _schedule_scope(self):
        """The threaded overlap's hooks are in the graph for the duration of the schedule step only (not in a compiled run's first,
        sequential step)."""
        if not self._threaded() or self._first_step_sequential():
            return super()._schedule_scope()
        from primus.backends.diffusion.diffusers.distributed.pp_overlap import (
            COORDINATOR,
            warn_if_stream_priority_ignored,
        )

        warn_if_stream_priority_ignored()  # once per process: the overlap only overlaps where the HIP runtime honours stream priorities
        return COORDINATOR.install()

    def _static_chunk_metadata(self, micro, pm, ranks, device, n_stages: int) -> Dict[int, Dict[str, Any]]:
        """``input_args`` / ``output_args`` / ``input_grads`` / ``output_grads`` of each chunk of this rank, from one no-grad dry run of
        the real chunks under the engine's autocast. The run follows the stages in order: stage ``s`` receives the output tuple of stage
        ``s - 1`` (shapes and dtypes first, then the tensors) from the rank that holds it, runs, and sends its own output on; where the
        placement puts stage ``s - 1`` (or ``s + 1``) on this very rank (the V's turn at the last rank) the tuple is handed over without a
        send. Every rank walks the stages in the same order and takes part only in its own, so the chain cannot deadlock. With compile on
        the blocks run eagerly in the dry run (:func:`pp._eager_dry_run`).
        """
        dist = torch.distributed
        k, p = pm.pp_rank, pm.dims.pp
        place = self._placement
        by_stage = {c.stage: c for c in self.chunks}
        shape = tuple(micro.xt.shape)
        like = lambda t, grad=False: torch.empty(  # noqa: E731
            t.shape, dtype=t.dtype, device=device
        ).requires_grad_(grad)
        out_meta: Dict[int, Dict[str, Any]] = {}
        handed: Optional[tuple] = None  # the output of the previous stage when it ran on this rank
        for s in range(n_stages):
            if stage_rank(s, p, place) != k:
                continue
            chunk = by_stage[s]
            with torch.no_grad(), self._autocast(), _eager_dry_run():
                if s == 0:
                    carry = self._first_args(micro)
                elif stage_rank(s - 1, p, place) == k:
                    carry = handed
                else:
                    src = ranks[stage_rank(s - 1, p, place)]
                    (metas,) = _recv_objects(src, pm.pp_group)
                    carry = tuple(torch.empty(sh, dtype=dt, device=device) for sh, dt in metas)
                    for t in carry:
                        dist.recv(t, src=src, group=pm.pp_group)
                out = chunk(*carry, shape=shape, **self._stage_extra(micro))
                if s < n_stages - 1:
                    outs = tuple(out)
                    dst = stage_rank(s + 1, p, place)
                    if dst == k:
                        handed = outs
                    else:
                        _send_objects([[_meta_of(t) for t in outs]], ranks[dst], pm.pp_group)
                        for t in outs:
                            dist.send(t.contiguous(), dst=ranks[dst], group=pm.pp_group)
            _reshard(chunk)
            kw: Dict[str, Any] = {
                "input_args": tuple(like(t, grad=s > 0) for t in carry),
                "output_args": tuple(like(t) for t in out) if s < n_stages - 1 else like(out),
            }
            if s > 0:
                kw["input_grads"] = tuple(like(t) for t in carry)
            if s < n_stages - 1:
                kw["output_grads"] = tuple(like(t) for t in out)
            out_meta[s] = kw
        return out_meta

    # ------------------------------------------------------------------ not covered
    def _unsupported(self, what: str):
        raise NotImplementedError(f"{what} is not supported yet with {SECTION}.virtual_stages: 2")

    def save_checkpoint(self, *args: Any, **kwargs: Any) -> None:
        self._unsupported("a checkpoint")

    def load_checkpoint(self, local_path: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._unsupported("resuming from a checkpoint")

    def get_per_tensor_param(self, *args: Any, **kwargs: Any):
        self._unsupported("exporting the weights")

    def save_pretrained(self, path: str, dtype=None) -> None:
        self._unsupported("exporting the weights")


def engine_class(cfg: PpConfig):
    """The pipeline engine class of a configuration."""
    return VirtualPipelineEngine if cfg.virtual_stages > 1 else PipelineEngine
