###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_pp.virtual_stages: 2``: the pipeline engine with two model chunks per rank, run by torch's interleaved 1F1B.

A pipeline of ``pp_size`` ranks with ``virtual_stages: 2`` has ``2 * pp_size`` stages. Rank ``r`` holds stages ``r`` and ``r +
pp_size`` (the looped placement: stage ``s`` lives on rank ``s % pp_size``), so every stage's neighbours are on the adjacent rank
(rank ``pp_size - 1`` hands over to rank 0 for the second lap). The layout is the one of ``pp_layout.resolve_layout`` for
``2 * pp_size`` stages; the keys that fix or weigh a stage (``split``, ``first_stage_blocks``, ``last_stage_blocks``, ``balance:
cost``) are not supported yet with two chunks per rank.

What is the same as the one-stage engine (``pp.PipelineEngine``, which this subclass extends): the micro-batch buffering, the noise
and loss replay, the loss closure, the autocast, the aux-loss scale, the global gradient norm and clip, and the stage forward of the
model's ``pp_plan()`` (every chunk is that forward over its own blocks). What differs:

* the model keeps the blocks of both chunks (``pp.build_virtual_stage``) and :class:`slice_runner.StageChunk` modules, one per stage
  (the slice runner's chunk class, built by :func:`build_virtual_rank`); each chunk is its own FSDP2 root (``fsdp.apply_fsdp`` with
  the policy of ``fsdp.fsdp_kwargs``, applied by the slice's ``slice_engine.SliceShardBuildHook``, which shards the chunks of any
  model that has them), which torch's runtime needs to unshard, reshard and reduce one stage at a time;
* the schedule is ``ScheduleInterleaved1F1B`` over one ``PipelineStage`` per chunk, with torch's own defaults for the FSDP
  look-ahead and the reduce-grad placement; the executed action list is torch's lowered list;
* the static stage metadata is made by one no-grad dry run that follows the stages in order across the ranks.

Supported: Wan and token-choice or expert-choice Nucleus with ``sharding: zero2 / zero3``, plain activation checkpointing, expert
parallelism, ``stage_metadata: static`` and ``schedule: 1f1b``. Refused at setup, each with its message: more than two chunks per rank,
``schedule: gpipe``, ``stage_metadata: dynamic``, the layout keys above, a number of micro-batches that torch's interleaved
schedule does not take (a multiple of ``max(1, M // pp_size)`` is needed), hybrid sharding (``dp_replicate``), a checkpoint or
export (the chunks are not the model's FSDP root, so the model's state-dict paths do not apply yet), the recording keys
(``record_pipeline``, ``record_actions``, ``record_warmup_steps``: the schedule built here does not attach the recorder) and an
explicit ``primus_diffusion_parallel.no_reshard_units`` (it would apply to each chunk, not to the model) and resuming from a checkpoint
(``checkpoint.resume`` on and a complete ``step_N`` in ``training.output_dir``; the engine's ``load_checkpoint`` raises
``NotImplementedError`` as the backstop).
Context and tensor parallelism, compile, quantization, LoRA and the other refusals of ``pp.validate_pp`` hold as they do for
one stage per rank.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.pp import (
    SECTION,
    PipelineEngine,
    PpConfig,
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
PLACEMENT = "looped"  #: stage ``s`` lives on rank ``s % pp_size`` (torch's default stage-to-rank mapping)
#: the layout keys that fix or weigh a stage: not supported yet with two chunks per rank
FIXED_LAYOUT_KEYS = ("split", "first_stage_blocks", "last_stage_blocks", "prologue_cost", "epilogue_cost")


# --------------------------------------------------------------------------------------------- refusals


def interleaved_rounds(pp: int, microbatches: int) -> int:
    """The number of rounds torch's ``ScheduleInterleaved1F1B`` cuts ``microbatches`` into: ``max(1, M // pp)``."""
    return max(1, microbatches // pp)


def interleaved_accepts(pp: int, microbatches: int) -> bool:
    """Torch's rule for the micro-batch count of the interleaved 1F1B schedule: a multiple of its number of rounds."""
    return microbatches >= 1 and microbatches % interleaved_rounds(pp, microbatches) == 0


def validate_virtual(
    pp: int,
    cfg: PpConfig,
    grad_accum: int,
    dp_replicate: int = 1,
    checkpoints: bool = False,
    resume_from: Optional[str] = None,
) -> None:
    """The refusals of ``virtual_stages > 1``, at setup (``pp > 1``; the refusals every pipeline has are ``pp.validate_pp``'s).
    ``resume_from`` is the complete checkpoint the loop would resume from (the newest ``step_N`` of ``training.output_dir`` while
    ``checkpoint.resume`` is on; every rank sees the same directory, as the resume needs), else ``None``."""
    if cfg.virtual_stages <= 1:
        return
    where = f"{SECTION}.virtual_stages: {cfg.virtual_stages}"

    def refuse(what: str) -> None:
        raise ValueError(f"{where} is not supported yet with {what}")

    if cfg.schedule != "1f1b":
        refuse(
            f"{SECTION}.schedule: {cfg.schedule} (virtual_stages: 2 runs torch's interleaved 1F1B; set {SECTION}.schedule: 1f1b)"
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
    if not interleaved_accepts(pp, grad_accum):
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
        schedule=PLACEMENT,
        shard=pm.dims.dp_shard,
        expert_shard=ep,
    )
    stages = virtual_stage_ids(pm.dims.pp, cfg.virtual_stages, pm.pp_rank, PLACEMENT)
    setattr(model, CHUNKS_ATTR, chunks_of_stages(model, stages, pm.dims.pp * cfg.virtual_stages, "this rank"))
    return model


# --------------------------------------------------------------------------------------------- the engine


class VirtualPipelineEngine(PipelineEngine):
    """``PipelineEngine`` for ``virtual_stages: 2``: the chunks of this rank run under torch's ``ScheduleInterleaved1F1B``. See the module
    docstring."""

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

    def _is_fsdp(self) -> bool:
        from torch.distributed.fsdp import FSDPModule

        chunks = getattr(self.module, CHUNKS_ATTR, None) or []
        return bool(chunks) and all(isinstance(c, FSDPModule) for c in chunks)

    # ------------------------------------------------------------------ the step
    def _run_schedule(self, micros) -> Dict[str, Any]:
        try:
            return super()._run_schedule(micros)
        finally:
            for chunk in self.chunks:  # at rest the model's bare parameters are the shards again
                chunk.bind_parameters()

    def _build_schedule(self, micro, pm, ranks):
        from torch.distributed.pipelining import PipelineStage, ScheduleInterleaved1F1B

        if self.pp_config.stage_metadata != "static":
            raise ValueError(
                f"{SECTION}.stage_metadata: {self.pp_config.stage_metadata} is not supported yet with virtual_stages"
            )
        for chunk in self.chunks:
            require_fsdp_root(chunk)
        device = torch.device(self.config.device)
        n = pm.dims.pp * self.pp_config.virtual_stages
        meta = self._static_chunk_metadata(micro, pm, ranks, device, n)
        stages = [
            PipelineStage(c, c.stage, n, device, group=pm.pp_group, **meta[c.stage]) for c in self.chunks
        ]
        # torch's own defaults for the FSDP look-ahead (max_active_stages 3), the reduce-grad placement and the send budget
        return ScheduleInterleaved1F1B(
            stages, self._microbatches, loss_fn=self._loss_closure, scale_grads=True
        )

    def _static_chunk_metadata(self, micro, pm, ranks, device, n_stages: int) -> Dict[int, Dict[str, Any]]:
        """``input_args`` / ``output_args`` / ``input_grads`` / ``output_grads`` of each chunk of this rank, from one no-grad dry run of
        the real chunks under the engine's autocast. The run follows the stages in order: stage ``s`` receives the output tuple of stage
        ``s - 1`` (shapes and dtypes first, then the tensors) from the rank that holds it, runs, and sends its own output on. Every rank
        walks the stages in the same order and takes part only in its own, so the chain cannot deadlock."""
        dist = torch.distributed
        k, p = pm.pp_rank, pm.dims.pp
        by_stage = {c.stage: c for c in self.chunks}
        shape = tuple(micro.xt.shape)
        like = lambda t, grad=False: torch.empty(  # noqa: E731
            t.shape, dtype=t.dtype, device=device
        ).requires_grad_(grad)
        out_meta: Dict[int, Dict[str, Any]] = {}
        for s in range(n_stages):
            if s % p != k:
                continue
            chunk = by_stage[s]
            with torch.no_grad(), self._autocast():
                if s == 0:
                    carry = self._first_args(micro)
                else:
                    src = ranks[(s - 1) % p]
                    (metas,) = _recv_objects(src, pm.pp_group)
                    carry = tuple(torch.empty(sh, dtype=dt, device=device) for sh, dt in metas)
                    for t in carry:
                        dist.recv(t, src=src, group=pm.pp_group)
                out = chunk(*carry, shape=shape, **self._stage_extra(micro))
                if s < n_stages - 1:
                    outs = tuple(out)
                    dst = ranks[(s + 1) % p]
                    _send_objects([[_meta_of(t) for t in outs]], dst, pm.pp_group)
                    for t in outs:
                        dist.send(t.contiguous(), dst=dst, group=pm.pp_group)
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
