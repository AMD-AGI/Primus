###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``parallelism.pp_size``: pipeline parallelism with ``torch.distributed.pipelining``, one stage per PP rank.

The model is cut between its repeated blocks. A stage keeps the **same module object and the same parameter names** as
the full model: the blocks of other stages are dropped (``blocks`` becomes an ``nn.ModuleDict`` keyed by the original
index), the first stage keeps the embedders, the last stage the output norm and projection. Checkpoints (DCP, by name),
export and ``engine.module`` hooks keep working. Only the stage ``forward`` is replaced, by the model's own
``pp_plan().forward`` (for Wan: ``models/wan/model.py::wan_stage_forward``, the non-block glue around the stage's
blocks; no block code is copied, and a test compares the composed stages with the stock forward bit for bit).

Pieces (one file; ``pp_size == 1`` imports none of it):

* ``PpBuildHook`` (order 350: after activation checkpointing 300, before FSDP 400) trims the model to its stage; FSDP2
  then wraps the stage as its root, which is what ``PipelineStage`` expects. Which blocks a stage gets is
  ``pp_layout.resolve_layout`` (``split`` / ``first_stage_blocks`` / ``last_stage_blocks`` / ``balance``; the default is
  the even rule), and rank 0 logs the layout with parameters, FLOP share and a memory projection per stage.
* ``PipelineEngine`` (the trainer builds it instead of ``DiffusersEngine``) buffers the loop's gradient-accumulation
  micro-batches (``M = training.gradient_accumulation_steps``) and runs the schedule on the last one, so ``loop.py`` is
  untouched. Noise, sigma and the loss are replayed, not recomputed differently: every PP rank pre-draws each
  micro-batch's noise from the loop generator (the same draws as the one-process run), stage 0 feeds ``xt``, and the last
  stage's loss closure replays ``objective.compute_loss`` on a fresh generator set to the saved state, with the stage
  output as the prediction. The closure is a pure function of ``(output, index)``.
* Static stage metadata (shapes and dtypes of the carried tensors, and of their gradients) comes from one no-grad dry run
  of the real stages under the engine's autocast at the first step; ``stage_metadata: dynamic`` leaves it to torch.
* The gradient norm is global: the squared local norm (``grad_norm_sq_by_mesh``) is all-reduced over the PP group.
* ``get_per_tensor_param`` yields every stage's tensors on global rank 0 (point to point), so the unchanged
  ``write_export`` writes one file; ``save_pretrained`` gathers the same way.

Compile (``primus_diffusion_compile``) works with ``schedule: 1f1b`` and ``gpipe`` and with the interleaved 1F1B (``virtual_stages: 2``).
The stage forward calls the same block modules as the stock forward, so the per-block compile (hook order 500, after FSDP2) is in place
on each stage's blocks, and these schedules run one full backward per micro-batch. The metadata dry run runs the blocks eagerly
(:func:`_eager_dry_run`). The performance policy turns the compile default on under PP for ``schedule: 1f1b`` and for ``dualpipev`` with
``defer_wgrad`` (``perf.policy.COMPILE_PP_DEFAULT_ON``, ``COMPILE_PP_DEFAULT_SCHEDULES``); the other schedules compile with an explicit
``primus_diffusion_compile.enable: true``. Compile is refused with a CUDA-graph mode (``reduce-overhead``, ``max-autotune``) or
``backend: cudagraphs``, with ``stage_metadata: dynamic`` (torch would compile the blocks inside the metadata exchange), with
``schedule: zbv`` without ``defer_wgrad`` and in the slice run.

Refusals (``validate_pp``, at setup, one test per pair): a model without ``Capabilities.pp``, context parallelism (unless the model
declares ``Capabilities.pp_cp``: its stage entry runs under the CP plan's hooks and the carry between stages is CP-local), tensor
parallelism, the compile refusals above, quantization, LoRA, ``ddp`` / ``zero1`` sharding, the ``dpo`` objective, in-loop
validation sampling, explicit sync-free / folded clip, ``keep_*`` selective AC, ``gradient_accumulation_steps <
pp_size`` with ``1f1b``, ``data.source: online`` (every stage would run the encoders), ``primus_diffusion_data.drop_last:
false`` (a short last batch changes the stage metadata), conflicting or bad layout keys (``check_layout_keys``: ``split``
with ``first_stage_blocks`` / ``last_stage_blocks`` / ``balance`` / ``prologue_cost`` / ``epilogue_cost``, ``prologue_cost`` /
``epilogue_cost`` without ``balance: cost``, ``virtual_stages`` other than 1 or 2; two chunks per rank have refusals of their own,
see ``pp_virtual.py``, which also runs ``schedule: zbv`` and ``schedule: dualpipev``: both need ``virtual_stages: 2``) and any layout
key without ``pp_size > 1``. At
build / run time: fewer blocks than stages, a layout that needs the block count (a ``split`` that does not sum to it, a stage
left without a block), ``balance: cost`` on blocks whose FLOPs the default count cannot see (expert weights) without a
model ``pp_block_costs``, an RL sampler, a data source whose index lists more than one latent shape
(``check_single_shape``, at setup on every rank), and, as a second check, a world-wide agreement before each schedule step that
every rank saw the same latent shape (so no rank raises alone and leaves the others waiting in p2p). The stage metadata is
fixed at the first step: the requirement is one latent shape per run.

Memory note (arithmetic only, not measured on a GPU): with ``reshard_after_forward: false`` a stage stays gathered, and
because gradient sync waits for the last micro-batch FSDP2 also holds the **unsharded fp32 accumulated gradients** of the
whole stage from the first backward to the end-of-step reduce (``bf16_all_gather`` halves only the gathered parameters).
On top of the sharded state (parameters, AdamW moments, gradient shards) come the AC-saved block inputs of the
micro-batches in flight (1F1B: ``pp - stage`` of them; GPipe: all ``M``), one-block recompute and buffers. Activation
checkpointing is therefore expected to be needed for the 14B model under PP; prefer 1F1B over GPipe. Per-GPU memory is
higher than FSDP over the same GPUs and pipeline parallelism is not expected to win step time on one node (pipeline
bubble ``(p-1)/(m+p-1)``).
"""

from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.distributed.pp_layout import (
    BALANCE,
    check_costs_visible,
    check_layout_keys,
    collect_stats,
    layout_report,
    resolve_layout,
)
from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh
from primus.backends.diffusion.diffusers.engine.engine import (
    PP_LAYOUT_KEY,
    DiffusersEngine,
    _mesh_groups,
    _record_stock_class_name,
    _to_device,
)

_LOG = logging.getLogger(__name__)

PP_HOOK_ORDER = 350
SECTION = "primus_diffusion_pp"
options.declare(
    SECTION,
    "schedule",  # "1f1b" (default) | "gpipe" | "zbv" | "dualpipev" (the last two need virtual_stages: 2, see pp_virtual.py)
    "split",  # blocks per stage, e.g. [15, 15]; unset: as even as possible, the remainder on the middle stages
    "stage_metadata",  # "static" (default: shapes from a no-grad dry run) | "dynamic" (torch infers them at the first step)
    "virtual_stages",  # model chunks per rank: 1 (default) or 2 (torch's interleaved 1F1B, zbv or dualpipev, see pp_virtual.py)
    "overlap",  # schedule: dualpipev only. "sequential" (default: torch's own OVERLAP_F_B, forward then backward) | "threaded" (a forward and a backward thread, see pp_overlap.py)
    "defer_wgrad",  # false (default) | true: zbv / dualpipev with expert_backend: grouped_mm: the experts' weight gradient is computed in the W step (see wgrad_store.py)
    "first_stage_blocks",  # blocks on stage 0 (the rest is balanced over the other stages)
    "last_stage_blocks",  # blocks on the last stage
    "balance",  # "even" (default) | "cost" (balance the forward FLOPs of the stages)
    "prologue_cost",  # "auto" (default) | block-equivalents the first stage's embedders weigh in balance: cost
    "epilogue_cost",  # "auto" (default) | block-equivalents the last stage's output layers weigh in balance: cost
    "build",  # "auto" (default) | "meta" | "full": how the model is built (meta: only the stage's blocks are allocated)
    "record_actions",  # path of the per-action record of every step after the warm-up (action_record.py); unset: off
    "record_warmup_steps",  # steps <= this are not written to the per-action record (default 1)
    "record_pipeline",  # real pipeline: path (with {step}) of the replay recording of every step after the warm-up (what the rank received, the global gradient norm)
)
#: the stage split and the layout keys: they only mean something with ``parallelism.pp_size > 1`` and are refused without
#: it (``schedule`` and ``stage_metadata`` are ignored without PP)
LAYOUT_KEYS = (
    "split",
    "virtual_stages",
    "overlap",
    "defer_wgrad",
    "first_stage_blocks",
    "last_stage_blocks",
    "balance",
    "prologue_cost",
    "epilogue_cost",
)
BUILDS = ("auto", "meta", "full")
RECORD_KEYS = ("record_actions", "record_warmup_steps", "record_pipeline")

SCHEDULES = ("1f1b", "gpipe", "zbv", "dualpipev")
#: the schedules over the V placement (two chunks per rank: stages ``r`` and ``2 * pp - 1 - r``), run by ``pp_virtual.VirtualPipelineEngine``
V_SCHEDULES = ("zbv", "dualpipev")
STAGE_METADATA = ("static", "dynamic")
OVERLAPS = ("sequential", "threaded")


def pp_degree(parallelism) -> int:
    value = parallelism.get("pp_size", 1)
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"parallelism.pp_size must be an integer >= 1 (1 = no pipeline parallelism), got {value!r}"
        )
    if value < 1:
        raise ValueError(f"parallelism.pp_size must be >= 1 (1 = no pipeline parallelism), got {value!r}")
    return value


@dataclass(frozen=True)
class PpConfig:
    schedule: str = "1f1b"
    split: Optional[Tuple[int, ...]] = None
    stage_metadata: str = "static"
    virtual_stages: int = 1
    first_stage_blocks: Optional[int] = None
    last_stage_blocks: Optional[int] = None
    balance: str = "even"
    prologue_cost: Optional[float] = None  #: None = auto (the cost model's own prologue weight)
    epilogue_cost: Optional[float] = None
    overlap: str = (
        "sequential"  #: ``dualpipev``'s OVERLAP_F_B: torch's sequential run or the threaded callback (``pp_overlap.py``)
    )
    defer_wgrad: bool = (
        False  #: the grouped GEMM experts' weight gradients are computed in the W step (``wgrad_store.py``)
    )

    @classmethod
    def from_options(cls) -> "PpConfig":
        schedule = options.string(f"{SECTION}.schedule", "1f1b").lower()
        if schedule not in SCHEDULES:
            raise ValueError(f"{SECTION}.schedule must be one of {SCHEDULES}, got {schedule!r}")
        meta = options.string(f"{SECTION}.stage_metadata", "static").lower()
        if meta not in STAGE_METADATA:
            raise ValueError(f"{SECTION}.stage_metadata must be one of {STAGE_METADATA}, got {meta!r}")
        raw = options.get(f"{SECTION}.split")
        split = None
        if raw is not None and raw != "" and raw != []:
            items = raw.split(",") if isinstance(raw, str) else list(raw)
            try:
                split = tuple(int(str(i).strip()) for i in items)
            except ValueError as exc:
                raise ValueError(f"{SECTION}.split must be a list of block counts, got {raw!r}") from exc
            if any(i < 1 for i in split):
                raise ValueError(f"{SECTION}.split entries must be >= 1, got {list(split)}")
        balance = options.string(f"{SECTION}.balance", "even").lower()
        if balance not in BALANCE:
            raise ValueError(f"{SECTION}.balance must be one of {BALANCE}, got {balance!r}")
        costs = []
        for key in ("prologue_cost", "epilogue_cost"):
            raw_cost = options.get(f"{SECTION}.{key}")
            if raw_cost is None or (isinstance(raw_cost, str) and raw_cost.strip().lower() in ("", "auto")):
                costs.append(None)
                continue
            costs.append(options.number(f"{SECTION}.{key}", None))
            if costs[-1] is None or costs[-1] < 0 or costs[-1] != costs[-1] or costs[-1] == float("inf"):
                raise ValueError(f"{SECTION}.{key} must be 'auto' or a number >= 0, got {raw_cost!r}")
        ints = {}
        for key, low in (("virtual_stages", 1), ("first_stage_blocks", 1), ("last_stage_blocks", 1)):
            ints[key] = options.integer(f"{SECTION}.{key}", None)
            if ints[key] is not None and ints[key] < low:
                raise ValueError(f"{SECTION}.{key} must be >= {low}, got {ints[key]}")
        overlap = options.string(f"{SECTION}.overlap", "sequential").lower()
        if overlap not in OVERLAPS:
            raise ValueError(f"{SECTION}.overlap must be one of {OVERLAPS}, got {overlap!r}")
        defer_wgrad = options.flag(f"{SECTION}.defer_wgrad", False)
        return cls(
            schedule,
            split,
            meta,
            1 if ints["virtual_stages"] is None else ints["virtual_stages"],
            ints["first_stage_blocks"],
            ints["last_stage_blocks"],
            balance,
            costs[0],
            costs[1],
            overlap,
            defer_wgrad,
        )


def build_mode() -> str:
    """``primus_diffusion_pp.build``: ``auto`` (default: build on the meta device when the model and checkpoint allow it,
    otherwise in full with a warning), ``meta`` (meta or refuse) or ``full`` (the whole model on every rank, then the trim).
    """
    mode = options.string(f"{SECTION}.build", "auto").lower()
    if mode not in BUILDS:
        raise ValueError(f"{SECTION}.build must be one of {BUILDS}, got {mode!r}")
    return mode


def _log_rank_0(message: str) -> None:
    """Setup log line (rank 0; never fails the run). Goes through the Primus rank-0 logger when it is available, else
    through this module's logger; never both (a line would print twice)."""
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail the build
        _LOG.info(message)


# --------------------------------------------------------------------------------------------- refusals


def _refuse_meta_at_pp1(sharding: str, cp: int, tp: int, lora: bool, quantized: bool) -> None:
    """``build: meta`` without pipeline parallelism (the parity opt-in) is validated for FSDP2 sharding of the plain model only."""
    where = f"{SECTION}.build: meta (parallelism.pp_size: 1)"
    why = {
        "sharding: " + sharding: sharding
        in ("ddp", "zero1"),  # the DDP wrapper hides the module the build marks
        "context parallelism (parallelism.sp_size %d)" % cp: cp > 1,
        "tensor parallelism (parallelism.tp_size %d)" % tp: tp > 1,
        "LoRA (primus_diffusion_lora.rank > 0): the adapter modules are renamed and their init is not the seeded one": lora,
        "a low-precision linear or attention backend": quantized,
    }
    for reason, hit in why.items():
        if hit:
            raise ValueError(f"{where} is refused with {reason}: not validated (use build: auto or full)")
    from primus.backends.diffusion.diffusers.compile.config import SECTION as COMPILE
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    if CompileConfig.from_options().enable:
        raise ValueError(
            f"{where} is refused with {COMPILE}.enable: true: not validated (use build: auto or full)"
        )


def _refuse_unsupported_runs(
    where: str,
    sharding: str,
    quantized: bool,
    lora: bool,
    objective: str,
    data_source: str,
    allow_compile: bool = False,
) -> None:
    """The refusals a pipeline stage and a slice share (``where`` names the key that asks for the stage). ``allow_compile``: a
    pipeline stage compiles (a CUDA-graph mode still refuses); the slice run does not."""
    if sharding in ("ddp", "zero1"):
        raise ValueError(
            f"{where} is refused with primus_diffusion_parallel.sharding: {sharding}: every pipeline stage is an "
            "FSDP2 root (use zero2 / zero3)"
        )
    if quantized:
        raise ValueError(
            f"{where} is refused with a low-precision linear or attention backend (primus_diffusion_precision / "
            "primus_diffusion_attention.backend: fp8): not validated under a stage forward"
        )
    if lora:
        raise ValueError(f"{where} is refused with LoRA (primus_diffusion_lora.rank > 0): not validated")
    if objective == "dpo":
        raise ValueError(f"{where} is refused with the dpo objective (several forwards before one backward)")
    from primus.backends.diffusion.diffusers.compile.config import (
        CUDAGRAPH_BACKEND,
        CUDAGRAPH_MODES,
    )
    from primus.backends.diffusion.diffusers.compile.config import SECTION as COMPILE
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    compile_cfg = CompileConfig.from_options()
    if compile_cfg.enable and not allow_compile:
        raise ValueError(
            f"{where} is refused with {COMPILE}.enable: true: per-block compile was gated on the stock forward "
            "only (leave compile off; the performance default is pinned off in the slice run)"
        )
    if compile_cfg.enable and compile_cfg.mode in CUDAGRAPH_MODES:
        raise ValueError(
            f"{COMPILE}.mode: {compile_cfg.mode} is refused with parallelism.pp_size > 1: CUDA-graph replays reuse an output "
            "pool, and the pipeline still holds the outputs of earlier micro-batches when the next one replays "
            "(use mode: default or max-autotune-no-cudagraphs)"
        )
    if compile_cfg.enable and compile_cfg.backend == CUDAGRAPH_BACKEND:
        raise ValueError(
            f"{COMPILE}.backend: {compile_cfg.backend} is refused with parallelism.pp_size > 1: CUDA-graph replays reuse an output "
            "pool, and the pipeline still holds the outputs of earlier micro-batches when the next one replays "
            "(use backend: inductor with mode: default or max-autotune-no-cudagraphs)"
        )
    if (options.integer("primus_diffusion_validation.every_n_steps", 0) or 0) > 0:
        raise ValueError(
            f"{where} is refused with in-loop validation sampling (primus_diffusion_validation.every_n_steps): "
            "sampling runs the whole model on one rank"
        )
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    keep_attention, keep_ffn_up = selective_ac.keep_options()
    allowed = "plain AC and activation_checkpointing_skip_last_blocks, counted over all blocks, are allowed"
    if keep_attention:
        raise ValueError(
            f"{where} is refused with keep_self_attention_outputs: the selective-AC rule keeps each self-attention "
            f"forward's output by op identity and is not validated under a stage forward ({allowed})"
        )
    if keep_ffn_up:
        raise ValueError(
            f"{where} is refused with keep_ffn_up_outputs: the selective-AC rule keeps the FFN up-projection's GEMM "
            f"output and is not validated under a stage forward ({allowed})"
        )
    if data_source == "online":
        raise ValueError(
            f"{where} is refused with data.source: online: every pipeline stage would load the batch and run the "
            "VAE and text encoder (pp times the work, resident on every stage); encode the data first and use a "
            "latents source"
        )
    from primus.backends.diffusion.diffusers.data.config import DataConfig

    if not DataConfig.from_options().drop_last:
        raise ValueError(
            f"{where} is refused with primus_diffusion_data.drop_last: false: a short last batch changes the shape "
            "the stage metadata was fixed on, and a rank that raises alone leaves its pipeline peers waiting"
        )


def validate_pp(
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
    resume_from: Optional[str] = None,
    pp_cp: bool = False,
) -> None:
    """The refusals of the module docstring, at setup. Does nothing for ``pp == 1`` without a slice. (The capability check is the
    registry's: ``Capabilities.pp``; ``pp_cp`` is the model's ``Capabilities.pp_cp``, the one thing that lets ``cp > 1`` through.)
    ``primus_diffusion_pp.virtual`` (the slice run) has its own, :func:`slice_engine.validate_slice`.
    ``resume_from``: the complete checkpoint the run would resume from, if any (two chunks per rank cannot resume).
    """
    if options.explicit(f"{SECTION}.virtual"):
        from primus.backends.diffusion.diffusers.distributed.slice_engine import (
            validate_slice,
        )

        validate_slice(
            pp,
            sharding,
            cp,
            tp,
            lora,
            quantized,
            grad_accum,
            objective,
            data_source,
            dp_replicate,
            ep,
            checkpoints,
            pp_cp,
        )
        return
    if pp <= 1:
        set_keys = [k for k in LAYOUT_KEYS if options.explicit(f"{SECTION}.{k}")]
        if set_keys:
            raise ValueError(
                f"{SECTION}.{', '.join(set_keys)} set without pipeline parallelism: they need parallelism.pp_size > 1"
            )
        record_keys = [k for k in RECORD_KEYS if options.explicit(f"{SECTION}.{k}")]
        if record_keys:
            raise ValueError(
                f"{SECTION}.{', '.join(record_keys)} set without pipeline parallelism: they need parallelism.pp_size > 1 "
                f"(or {SECTION}.virtual for a slice run)"
            )
        if options.explicit(f"{SECTION}.build") and build_mode() == "meta":
            _refuse_meta_at_pp1(sharding, cp, tp, lora, quantized)
        return
    where = f"parallelism.pp_size: {pp}"
    cfg = PpConfig.from_options()
    build_mode()  # a bad value fails at setup
    from primus.backends.diffusion.diffusers.distributed.action_record import (
        RecordConfig,
    )

    record = RecordConfig.from_options()  # a bad record key fails at setup
    if record.pipeline is not None and record.actions is not None:
        raise ValueError(
            f"{SECTION}.record_pipeline and {SECTION}.record_actions in one run: the recording copies the received tensors "
            "inside the timed forward and backward calls, so the times would not be the run's own; record twice (the replay "
            "recording in one run, the per-action times in another)"
        )
    if record.pipeline is not None and cfg.schedule != "1f1b":
        raise ValueError(
            f"{SECTION}.record_pipeline records a {SECTION}.schedule: 1f1b pipeline (what a slice with the 1f1b schedule "
            f"replays), got {cfg.schedule}"
        )
    # the layout conflicts that need no block count fail here, before the model is built
    check_layout_keys(cfg, explicit_balance=options.explicit(f"{SECTION}.balance"))
    from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

    if cfg.stage_metadata == "dynamic" and EpConfig.from_options().router == "token_choice":
        from torch.distributed.pipelining import PipelineStage

        if not hasattr(PipelineStage, "register_forward_context"):
            # decided from the options and the torch build alone, on every rank: a check on the stages that hold gates would
            # raise on those ranks only and leave their pipeline peers waiting
            raise ValueError(
                f"{where} with {SECTION}.stage_metadata: dynamic and primus_diffusion_moe.router: token_choice needs torch's "
                f"PipelineStage.register_forward_context (torch {torch.__version__} has none): without it the token-choice "
                f"gates would count torch's metadata probe as a training step (use {SECTION}.stage_metadata: static)"
            )
    if options.explicit(f"{SECTION}.overlap") and cfg.schedule != "dualpipev":
        raise ValueError(
            f"{SECTION}.overlap is the OVERLAP_F_B of {SECTION}.schedule: dualpipev (the other schedules have no overlapped "
            f"forward and backward), got schedule {cfg.schedule}"
        )
    if cfg.defer_wgrad and cfg.schedule not in V_SCHEDULES:
        raise ValueError(
            f"{SECTION}.defer_wgrad: true needs {SECTION}.schedule: zbv or dualpipev (the schedules with a stage backward that "
            f"computes the weight gradient apart from the input gradient), got schedule {cfg.schedule}"
        )
    if cp > 1 and not pp_cp:
        raise ValueError(
            f"{where} is refused with context parallelism (parallelism.sp_size {cp}): diffusers' CP plan hooks the "
            "stock forward by module name and keyword, which this model's stage forward has not been checked against "
            "(a model that declares Capabilities.pp_cp has; PP x CP is not supported for the others yet)"
        )
    if cp > 1 and cfg.stage_metadata == "dynamic" and EpConfig.from_options().router == "token_choice":
        raise ValueError(
            f"{where} is refused with context parallelism (parallelism.sp_size {cp}), {SECTION}.stage_metadata: dynamic and "
            "primus_diffusion_moe.router: token_choice: the PP x CP runs are tested with the static stage metadata only, "
            "and the token-choice gates' handling of torch's metadata probe under the CP plan's hooks is not "
            f"(use {SECTION}.stage_metadata: static)"
        )
    if tp > 1:
        raise ValueError(
            f"{where} is refused with tensor parallelism (parallelism.tp_size {tp}): not validated (PP x TP is a "
            "follow-up once a 4-process test passes)"
        )
    _refuse_unsupported_runs(where, sharding, quantized, lora, objective, data_source, allow_compile=True)
    if cfg.stage_metadata == "dynamic":
        from primus.backends.diffusion.diffusers.compile.config import (
            SECTION as COMPILE,
        )
        from primus.backends.diffusion.diffusers.compile.config import CompileConfig

        if CompileConfig.from_options().enable:
            raise ValueError(
                f"{SECTION}.stage_metadata: dynamic is refused with {COMPILE}.enable: true: torch infers dynamic metadata "
                "by running the compiled stage forward and backward at the first step, which is not validated (use "
                "stage_metadata: static, the default, whose dry run runs the blocks eagerly)"
            )
    if grad_accum < 1:
        raise ValueError(f"{where}: training.gradient_accumulation_steps must be >= 1")
    if cfg.virtual_stages > 1 or cfg.schedule in V_SCHEDULES:
        from primus.backends.diffusion.diffusers.distributed.pp_virtual import (
            validate_virtual,
        )

        validate_virtual(pp, cfg, grad_accum, dp_replicate, checkpoints, resume_from)
    elif cfg.schedule == "1f1b" and grad_accum < pp:
        raise ValueError(
            f"{where} with schedule 1f1b needs training.gradient_accumulation_steps >= pp_size (the micro-batches of "
            f"the accumulation are the pipeline micro-batches): got {grad_accum}; raise "
            f"gradient_accumulation_steps or set {SECTION}.schedule: gpipe"
        )


def check_single_shape(source: Any) -> None:
    """Refuse, at setup and on every rank alike, a data source whose index lists more than one latent shape: the stage
    metadata is fixed at the first step. Sources without a shape table (synthetic, callables) are covered by the
    world-wide agreement in ``PipelineEngine``."""
    table = getattr(getattr(source, "index", None), "table", None)
    shapes = sorted({tuple(s) for s in table}) if table else []
    if len(shapes) > 1:
        raise ValueError(
            f"parallelism.pp_size > 1 needs exactly one latent shape per run (the stage metadata is fixed at the "
            f"first step), but the data index lists {len(shapes)}: {shapes[:4]}{' ...' if len(shapes) > 4 else ''}; "
            "use a dataset (or a directory subset) with a single height x width x frames"
        )


# --------------------------------------------------------------------------------------------- stage layout


def split_blocks(n_blocks: int, pp: int, split: Optional[Sequence[int]] = None) -> List[List[int]]:
    """Contiguous block indices of each stage for the default rule (or an explicit ``split``): as even as possible, the
    remainder to the middle stages first (stage 0 also carries the embedders, the last stage the output projection),
    then to stage 0, then the last. ``resolve_layout`` is the general form."""
    return resolve_layout(n_blocks, pp, PpConfig(split=None if split is None else tuple(split)))


def _block_lists(plan: Any) -> Tuple[str, ...]:
    """The names of the block lists of a plan: ``PpPlan.blocks`` is one name, or a tuple of names for a model with
    several repeated-block lists that run one after the other (Flux: ``transformer_blocks``, then
    ``single_transformer_blocks``). The stage's blocks reach ``forward`` as one flat list in that order."""
    names = (plan.blocks,) if isinstance(plan.blocks, str) else tuple(plan.blocks)
    if not names or len(set(names)) != len(names):
        raise ValueError(f"pp_plan().blocks must name one or more distinct block lists, got {plan.blocks!r}")
    return names


def trim_to_stage(
    model: Any,
    pp_rank: int,
    pp: int,
    split: Optional[Sequence[int]] = None,
    cfg: Optional[PpConfig] = None,
    shard: int = 1,
    reshard_after_forward: bool = False,
    expert_shard: Optional[int] = None,
) -> Any:
    """Drop what stage ``pp_rank`` does not own and install the stage forward. Same module object, same names.

    The layout is ``resolve_layout`` of ``cfg`` (default: ``PpConfig(split=split)``, i.e. the even rule or an explicit
    ``split``); ``balance: cost`` takes the block costs from the full model, before it is trimmed. ``model.pp_layout`` is
    the layout, ``model.pp_layout_report`` the setup report lines (``shard`` is the FSDP shard degree they project
    memory with; ``reshard_after_forward`` is the resolved FSDP setting, which decides whether the report counts the gathered
    copies; ``expert_shard`` is the expert-parallel size that divides the expert weights, default ``shard``).
    Works on a model built on the ``meta`` device (nothing is allocated before the trim)."""
    return trim_to_stages(
        model, (pp_rank,), pp, split, cfg, shard, reshard_after_forward, expert_shard, install_forward=True
    )


# ``virtual_stage_ids`` / ``build_virtual_stage``: the build half of the slice run (``slice_runner.py``, ``slice_engine.py``: a world
# of one stage that runs only the chunks of one virtual rank), tested against the full model's weights.
def virtual_stage_ids(pp: int, virtual: int, rank: int, schedule: str = "looped") -> List[int]:
    """The stages (of ``pp * virtual``) the virtual rank ``rank`` of a ``pp``-rank pipeline holds: ``looped`` (the
    interleaved schedules: chunk ``c`` is stage ``c * pp + rank``) or ``v`` (the V-shaped zero-bubble placement: stages
    ``rank`` and ``2 * pp - 1 - rank``, two chunks)."""
    if pp < 1 or virtual < 1 or not 0 <= rank < pp:
        raise ValueError(f"virtual rank {rank} of a pipeline of {pp} ranks x {virtual} chunks does not exist")
    if schedule == "looped":
        return [c * pp + rank for c in range(virtual)]
    if schedule == "v":
        if virtual != 2:
            raise ValueError(f"the V placement has exactly 2 chunks per rank, got virtual_stages {virtual}")
        return [rank, 2 * pp - 1 - rank]
    raise ValueError(f"virtual stage placement must be 'looped' or 'v', got {schedule!r}")


def build_virtual_stage(
    model: Any,
    pp: int,
    virtual: int,
    rank: int,
    cfg: Optional[PpConfig] = None,
    schedule: str = "looped",
    shard: int = 1,
    expert_shard: Optional[int] = None,
) -> Any:
    """Keep only the chunks of virtual rank ``rank`` of a ``pp`` x ``virtual`` layout, on a world of one stage (the slice
    runner's build): the prologue only if the rank owns stage 0, the epilogue only if it owns the last stage; the blocks
    keep their full-model names. ``model`` is normally built on ``meta`` (then materialised, with the seeded init the weights
    equal the full model's). No stage forward is installed (the runner drives the chunks)."""
    return trim_to_stages(
        model,
        virtual_stage_ids(pp, virtual, rank, schedule),
        pp * virtual,
        None,
        cfg,
        shard,
        False,
        expert_shard,
        install_forward=False,
    )


def trim_to_stages(
    model: Any,
    stages: Sequence[int],
    n_stages: int,
    split: Optional[Sequence[int]] = None,
    cfg: Optional[PpConfig] = None,
    shard: int = 1,
    reshard_after_forward: bool = False,
    expert_shard: Optional[int] = None,
    install_forward: bool = True,
) -> Any:
    """:func:`trim_to_stage` for a rank that holds several stages of the ``n_stages``-stage layout (virtual stages)."""
    plan = model.pp_plan() if hasattr(model, "pp_plan") else None
    if plan is None:
        raise ValueError(
            f"{type(model).__name__} has no pp_plan(): it cannot run with parallelism.pp_size > 1"
        )
    if getattr(model, "pp_stage", None) is not None or getattr(model, "pp_stages", None) is not None:
        raise ValueError("the model is already a pipeline stage")
    stages = sorted(set(stages))
    if not stages or stages[0] < 0 or stages[-1] >= n_stages:
        raise ValueError(f"stages {stages} are not in a layout of {n_stages} stages")
    names = _block_lists(plan)
    lists = [getattr(model, n, None) for n in names]
    for name, blocks in zip(names, lists):
        if not isinstance(blocks, torch.nn.ModuleList):
            raise ValueError(f"pp_plan().blocks {name!r} must name an nn.ModuleList of the model")
    missing = [n for n in list(plan.prologue) + list(plan.epilogue) if not hasattr(model, n)]
    if missing:
        raise ValueError(f"pp_plan() names {missing}, which {type(model).__name__} does not have")
    # the stage layout is over the concatenation of the lists (Flux: the double blocks, then the single blocks); each list
    # keeps the stage's share under the original index *within that list*, so every parameter name is unchanged
    if cfg is None:
        cfg = PpConfig(split=None if split is None else tuple(split))
    n_blocks = sum(len(b) for b in lists)
    stats = None
    try:  # the costs of ``balance: cost`` and the setup report; a failure only costs the report
        stats = collect_stats(model, plan, [b for blocks in lists for b in blocks])
    except Exception:
        if cfg.balance == "cost":
            raise
        _LOG.debug("pipeline layout report: block statistics unavailable", exc_info=True)
    if cfg.balance == "cost" and stats is not None:
        check_costs_visible(stats)
    layout = resolve_layout(n_blocks, n_stages, cfg, None if stats is None else stats.costs)
    report = (
        layout_report(layout, stats, cfg, shard, cfg.schedule, reshard_after_forward, expert_shard)
        if stats is not None
        else []
    )
    first, last = stages[0] == 0, stages[-1] == n_stages - 1
    owned = sorted(g for k in stages for g in layout[k])
    # the whole-model FLOPs for the throughput metrics: the trimmed stage counts only its own layers, so count on a meta copy of the full model
    full_flops = None
    if hasattr(type(model), "from_config") and hasattr(model, "config"):
        with torch.device("meta"):
            full_flops = type(model).from_config(model.config).flops_per_sample
    offset = 0
    for name, blocks in zip(names, lists):
        kept = {str(g - offset): blocks[g - offset] for g in owned if offset <= g < offset + len(blocks)}
        setattr(model, name, torch.nn.ModuleDict(kept))
        offset += len(blocks)
    for name in plan.prologue if not first else ():
        delattr(model, name)
    for name in plan.epilogue if not last else ():
        delattr(model, name)
    if install_forward:
        pp_rank = stages[0]

        def stage_forward(*carry, shape, **extra):
            stage_blocks = [b for n in names for b in getattr(model, n).values()]
            return plan.forward(model, stage_blocks, carry, shape, first, last, **extra)

        model.forward = stage_forward
        model.pp_stage = (pp_rank, n_stages)
    else:
        model.pp_stages = tuple(stages)
    model.pp_layout = layout
    model.pp_layout_report = report
    if full_flops is not None:
        model.flops_per_sample = full_flops
    return model


def pipeline_identity_line(pp: int, cfg: PpConfig, world: Optional[int] = None) -> str:
    """The setup log line that names the pipeline setup: one line, the same format for one and for two chunks per rank."""
    schedule = {
        "zbv": "zero-bubble V",
        "dualpipev": f"DualPipeV, overlap {cfg.overlap}",
    }.get(
        cfg.schedule,
        "interleaved 1f1b" if cfg.virtual_stages > 1 and cfg.schedule == "1f1b" else cfg.schedule,
    )
    if cfg.defer_wgrad:
        schedule += ", expert weight gradients in the W step"
    world_part = "" if world is None else f" world {world}"
    return (
        f"pipeline identity: pp_size {pp} virtual_stages {cfg.virtual_stages} stages {pp * cfg.virtual_stages} "
        f"schedule {cfg.schedule} ({schedule}){world_part}"
    )


class PpBuildHook:
    name = "pipeline_parallel"
    order = PP_HOOK_ORDER

    def applies(self, model: Any, config: Any) -> bool:
        pm = get_parallel_mesh()
        return pm is not None and pm.dims.pp > 1

    def apply(self, model: Any, config: Any) -> Any:
        pm = get_parallel_mesh()
        cfg = PpConfig.from_options()
        from primus.backends.diffusion.diffusers.distributed.fsdp import (
            sharding_from_options,
        )

        reshard = sharding_from_options() != "zero2" and options.flag(
            "primus_diffusion_parallel.reshard_after_forward", True
        )
        # expert weights are sharded over the expert-parallel size x ep_shard (= the expert fold), not over dp_shard alone
        ep = pm.dims.ep_fold_size if pm.dims.ep > 1 else None
        if (
            cfg.virtual_stages > 1
        ):  # two chunks per rank: the chunks are made here and sharded by the slice's shard hook
            from primus.backends.diffusion.diffusers.distributed.pp_virtual import (
                build_virtual_rank,
            )

            model = build_virtual_rank(model, pm, cfg)
        else:
            model = trim_to_stage(
                model,
                pm.pp_rank,
                pm.dims.pp,
                cfg=cfg,
                shard=pm.dims.dp_shard,
                reshard_after_forward=reshard,
                expert_shard=ep,
            )
        if pm.rank == 0:
            _log_rank_0(pipeline_identity_line(pm.dims.pp, cfg, torch.distributed.get_world_size()))
            for line in model.pp_layout_report:
                _log_rank_0(line)
        return model


# --------------------------------------------------------------------------------------------- the engine


class _ReplayModel:
    """Stands in for the model in ``objective.compute_loss`` on the last stage: ``predict`` returns the pipeline output.

    The replay is only valid when the objective calls ``predict`` exactly once, on the pre-drawn ``xt``: ``check``
    (called after ``compute_loss``) refuses anything else instead of returning a silently wrong loss."""

    def __init__(self, output: torch.Tensor, xt: Optional[torch.Tensor] = None):
        self.output = output
        self.xt = xt
        self.calls = 0

    def predict(self, latents, timestep, conditioning, guidance=None):
        self.calls += 1
        if self.xt is not None and (latents.shape != self.xt.shape or not torch.equal(latents, self.xt)):
            raise RuntimeError(
                "pipeline replay: the objective called predict() on latents that are not the pre-drawn xt the "
                "first stage was fed; the replayed loss would belong to another input"
            )
        return self.output

    def check(self) -> None:
        if self.calls != 1:
            raise RuntimeError(
                f"pipeline replay: the objective called predict() {self.calls} times; exactly one forward per "
                "micro-batch is supported (the stage output is replayed once)"
            )


@dataclass
class _Micro:
    batch: Dict[str, Any]
    state: torch.Tensor  #: the loop generator's state before this micro-batch's noise draw
    xt: torch.Tensor
    sigma: torch.Tensor
    loss_scale: float


def _meta_of(t: torch.Tensor) -> Tuple[Tuple[int, ...], torch.dtype]:
    return tuple(t.shape), t.dtype


class PipelineEngine(DiffusersEngine):
    """``DiffusersEngine`` for one pipeline stage per rank. See the module docstring."""

    #: each stage's optimizer has its own parameter list: DCP keys the param-group entries by parameter name, not by group index
    _flatten_optim_state = True
    #: schedule steps run so far, and dynamo's graph count after the first one (the compile log line of step 2)
    _schedule_steps = 0
    _graphs_after_step_1: Optional[int] = None

    def __init__(self, model, config=None, extension_points=None, sampler=None):
        if sampler is not None:
            raise ValueError(
                "pipeline parallelism is refused with an RL sampler (it needs whole-model forwards)"
            )
        super().__init__(model, config, extension_points, sampler)
        self.pp_config = PpConfig.from_options()
        self._objective: Any = None
        self._generator: Optional[torch.Generator] = None
        self._microbatches = 0
        self._buffer: List[_Micro] = []
        self._micros: List[_Micro] = (
            []
        )  #: the micro-batches of the schedule step in flight (read by the loss closure)
        self._factor = 1.0
        self._mb_metrics: Dict[int, Dict[str, Any]] = {}
        self._schedule = None
        self._signature = None
        self._shape_error: Optional[str] = (
            None  #: a latent-shape mismatch or a refused input seen on this rank, raised collectively
        )
        self._shape_error_is_input = (
            False  #: the error is the model's input refusal, not a latent-shape mismatch
        )
        self._input_exc: Optional[BaseException] = (
            None  #: the exception ``check_inputs`` raised here when it is not a ``ValueError`` (re-raised on this rank)
        )
        self._unscaled: Dict[int, torch.Tensor] = {}  #: each micro-batch's loss as the objective returned it
        self.loss_calls = (
            0  #: loss-closure calls of the latest step (tests: dynamic metadata adds one at the first)
        )
        #: the squared global gradient norm the latest ``optimizer_step`` clipped with (a device scalar; the replay recording keeps it)
        self.last_grad_norm_sq: Optional[torch.Tensor] = None
        #: the per-action record and the replay recording (``primus_diffusion_pp.record_*``), ``None`` while no key is set
        self._records: Any = None

    # ------------------------------------------------------------------ wiring
    def bind_pipeline(self, objective: Any, generator: torch.Generator, microbatches: int) -> None:
        """The objective, the loop's noise generator and ``M`` (the gradient-accumulation micro-batches). The trainer
        calls this once the loop exists."""
        if not hasattr(objective, "noise_batch"):
            raise ValueError(
                f"{type(objective).__name__} has no noise_batch(): pipeline parallelism replays the noise on the "
                "last stage and needs a flow-matching objective"
            )
        if microbatches < 1:
            raise ValueError("microbatches must be >= 1")
        self._objective, self._generator, self._microbatches = objective, generator, int(microbatches)
        self._records = self._make_records()

    def _make_records(self) -> Any:
        """The record keys' state (``None`` while none is set); a real pipeline of ``pp`` ranks."""
        from primus.backends.diffusion.diffusers.distributed.action_record import (
            engine_records,
        )

        pm = self._pmesh()
        return engine_records(
            self, pm, pm.pp_rank, pm.dims.pp, self._microbatches, "engine", schedule=self.pp_config.schedule
        )

    def initialize(self) -> None:
        pm = self._pmesh()
        if pm is None or pm.dims.pp < 2:
            raise RuntimeError("PipelineEngine needs a parallel mesh with pp_size > 1")
        super().initialize()  # runs the build hooks, among them the PP hook that trims the model to this stage
        if getattr(self.module, "pp_stage", None) is None:
            raise RuntimeError("the PP build hook did not run (distributed.register must be imported)")
        self.fold_grad_clip = False  # the global clip below is explicit

    def sync_free_blockers(self) -> list:
        return ["pipeline parallelism: the loss lives on the last stage and the step is not sync-free"] + (
            super().sync_free_blockers()
        )

    # ------------------------------------------------------------------ small rank facts
    def _pp(self):
        pm = self._pmesh()
        ranks = torch.distributed.get_process_group_ranks(pm.pp_group)
        return pm, ranks

    def no_sync(self):
        return contextlib.nullcontext()  # the schedule handles the FSDP reduce itself

    def aux_loss_scale(self, grad_accum: int) -> float:
        """The router aux-loss scale under the schedule: ``loss_scale x M``, the factor ``_loss_closure`` puts on every micro-batch's main
        loss (``loss_scale`` = ``1 / grad_accum``; 1 when ``M == grad_accum``). The schedule (``scale_grads=True``) divides every
        gradient by ``M`` after the last backward, aux-loss gradients included, so the net weight is ``loss_scale``, as for the main
        loss. ``1 / grad_accum`` here would divide by ``M`` twice."""
        return max(1, self._microbatches) / max(1, int(grad_accum))

    def is_mp_src_rank_with_outputs(self) -> bool:
        pm = self._pmesh()
        return pm is None or pm.dims.is_loss_holder(pm.rank)

    def _loss_pp_rank(self, pm) -> int:
        """The pipeline rank that holds the last stage, hence the loss: the last rank (rank ``pp - 1`` of the looped placement; the
        V placement puts the last stage on rank 0, see ``pp_virtual``)."""
        return pm.dims.pp - 1

    def _schedule_scope(self):
        """What the schedule step runs inside (besides the autocast): nothing here; the threaded DualPipeV overlap installs its hooks."""
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def _flat_optim_state(self) -> Iterator[None]:
        """Run the base save / load with the optimizer state keyed by parameter name.

        The base engine keys the param-group entries by group index (``optim.param_groups.0.betas``), one key on every
        rank. Under PP each stage owns a different parameter list under that same key, so DCP keeps one rank's entries
        and a stage loses its hyperparameters (``KeyError: 'betas'``). Flattening keys them by parameter name. ``engine.py``
        stays untouched: the option is forced on the ``get_state_dict`` / ``set_state_dict`` the base methods import at
        call time. A checkpoint written this way resumes under the same pipeline layout (a PP to PP1 topology change is
        not supported: the other layout keys its groups by index).
        """
        import dataclasses

        import torch.distributed.checkpoint.state_dict as sd

        orig_get, orig_set = sd.get_state_dict, sd.set_state_dict

        def _flat(opts):
            return dataclasses.replace(opts or sd.StateDictOptions(), flatten_optimizer_state_dict=True)

        def get_state_dict(model, optimizers, *, submodules=None, options=None):
            return orig_get(model, optimizers, submodules=submodules, options=_flat(options))

        def set_state_dict(model, optimizers, *, model_state_dict, optim_state_dict, options=None):
            return orig_set(
                model,
                optimizers,
                model_state_dict=model_state_dict,
                optim_state_dict=optim_state_dict,
                options=_flat(options),
            )

        sd.get_state_dict, sd.set_state_dict = get_state_dict, set_state_dict
        try:
            yield
        finally:
            sd.get_state_dict, sd.set_state_dict = orig_get, orig_set

    def pp_layout_record(self) -> Dict[str, Any]:
        """The pipeline layout a checkpoint written now belongs to (stored in ``trainer_state.pt``)."""
        pm = self._pmesh()
        record = {
            "pp": pm.dims.pp,
            "split": [list(ids) for ids in getattr(self._base_model(), "pp_layout", [])],
            "schedule": self.pp_config.schedule,
            "stage_size": pm.dims.stage_size,
        }
        if (
            self.pp_config.balance != "even"
        ):  # informational: the resolved split above is what a resume is checked on
            record["balance"] = self.pp_config.balance
        return record

    def save_checkpoint(self, *args: Any, **kwargs: Any) -> None:
        kwargs["extra_state"] = {**(kwargs.get("extra_state") or {}), PP_LAYOUT_KEY: self.pp_layout_record()}
        with self._flat_optim_state():
            return super().save_checkpoint(*args, **kwargs)

    def load_checkpoint(self, local_path: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        self._check_checkpoint_layout(local_path)
        with self._flat_optim_state():
            return super().load_checkpoint(local_path, *args, **kwargs)

    def _refuse_pipeline_checkpoint(self, local_path: str, meta: Dict[str, Any]) -> None:
        """A pipeline run loads a pipeline checkpoint: its layout is checked by :meth:`_check_checkpoint_layout`."""

    def _check_checkpoint_layout(self, local_path: str) -> None:
        """A PP checkpoint resumes under the same layout only (stage-local names; the optimizer groups are per stage):
        refuse another pipeline size, block split or schedule-independent layout with a readable message, before DCP
        fails on a key."""
        meta_path = os.path.join(local_path, "trainer_state.pt")
        if not os.path.exists(meta_path):
            return  # the base load reports the incomplete checkpoint
        saved = (torch.load(meta_path, weights_only=False).get("extra") or {}).get(PP_LAYOUT_KEY)
        now = self.pp_layout_record()
        if saved is None:
            raise ValueError(
                f"{local_path} was not written by a pipeline run (no {PP_LAYOUT_KEY!r} record), but this run has "
                f"parallelism.pp_size {now['pp']}: a checkpoint resumes only under the layout that wrote it "
                "(topology change is not supported)"
            )
        diff = {k: (saved.get(k), now[k]) for k in ("pp", "split", "stage_size") if saved.get(k) != now[k]}
        if diff:
            raise ValueError(
                f"{local_path} was written with another pipeline layout and cannot be resumed here: "
                + "; ".join(f"{k}: checkpoint {a} vs this run {b}" for k, (a, b) in diff.items())
                + " (a PP checkpoint resumes only under the same pp_size, block split and data-parallel size)"
            )

    def optimizer_zero_grad(self) -> None:
        self._buffer.clear()  # a step that starts, ends early (data exhausted) or is dropped leaves no half accumulation
        self._shape_error = None
        self._shape_error_is_input = False
        self._input_exc = None
        super().optimizer_zero_grad()

    # ------------------------------------------------------------------ the step
    def forward_backward_batch(self, batch, loss_function=None, forward_only=False, loss_scale=1.0):
        """Buffers the micro-batch; the ``M``-th call runs the pipeline schedule over all of them. The first ``M - 1``
        calls return a zero loss, the last returns the sum of the micro-batch losses (the loop divides by ``M``).
        """
        if forward_only:
            raise NotImplementedError("pipeline parallelism has no forward-only pass")
        if self._objective is None:
            raise RuntimeError(
                "PipelineEngine.bind_pipeline(objective, generator, microbatches) was not called"
            )
        batch = _to_device(batch, self.config.device, self._dtype())
        state = self._generator.get_state()
        # the pre-draw: every PP rank advances the loop generator exactly as the one-process run does
        xt, sigma, _ = self._objective.noise_batch(batch, self._generator)
        micro = _Micro(batch, state, xt, sigma, loss_scale)
        self._check_signature(micro)
        self._buffer.append(micro)
        if len(self._buffer) < self._microbatches:
            return {"loss": 0.0, "metrics": {}}
        micros, self._buffer = self._buffer, []
        self._agree_on_shapes()
        return self._run_schedule(micros)

    def _first_args(self, micro: _Micro) -> tuple:
        plan = self.module.pp_plan()
        return plan.first_args(self.module, micro.xt, micro.sigma, micro.batch["conditioning"])

    def _stage_extra(self, micro: _Micro) -> Dict[str, Any]:
        """The plan's per-micro-batch stage inputs (``PpPlan.stage_kwargs``), computed on every stage from its own copy of the
        micro-batch; ``{}`` when the plan sets none."""
        plan = self.module.pp_plan()
        if plan.stage_kwargs is None:
            return {}
        return dict(plan.stage_kwargs(self.module, micro.xt, micro.sigma, micro.batch["conditioning"]))

    def _check_signature(self, micro: _Micro) -> None:
        args = self._first_args(micro)
        sig = tuple(_meta_of(a) for a in args)
        if self._signature is None:
            self._signature = sig
        elif sig != self._signature and self._shape_error is None:
            # not raised here: the other data-parallel indices would go on into the schedule and wait for this rank
            self._shape_error = (
                "pipeline parallelism needs one latent shape per run (the stage metadata is fixed at the first step): a micro-batch "
                f"has {sig}, the first had {self._signature}; use a dataset with a single latent shape "
                "(data.bucketing: none does not help: it only stops the grouping)"
            )
        check = getattr(self.module.pp_plan(), "check_inputs", None)
        if check is not None and self._shape_error is None:
            try:  # deferred like the shape: a rank-local raise would leave the pipeline peers waiting in p2p
                check(self.module, micro.xt, micro.sigma, micro.batch["conditioning"])
            except Exception as exc:
                # any failure is agreed on, not only the ValueError the check is meant to raise
                self._shape_error = str(exc) or type(exc).__name__
                self._shape_error_is_input = True
                self._input_exc = None if isinstance(exc, ValueError) else exc

    def _agree_on_shapes(self) -> None:
        """Before the schedule runs: every rank of the world learns whether any rank saw another latent shape or an input the
        stage entry refuses, and all raise together (a rank-local raise would leave the other ranks waiting in p2p or a
        collective until the timeout). The rank that saw it raises its own message; a latent-shape mismatch raises the same
        latent-shape message on every other rank (the check is the same on all of them), an input refusal a message
        that says the refusal is on another rank.
        """
        mine = self._shape_error is not None
        flags = torch.tensor(
            [
                1.0 if mine and not self._shape_error_is_input else 0.0,
                1.0 if mine and self._shape_error_is_input else 0.0,
            ],
            device=self.config.device,
        )
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
        if float(flags.max()) > 0:
            if self._shape_error is not None:
                message = self._shape_error
            elif float(flags[0]) > 0:
                message = "pipeline parallelism needs one latent shape per run: another rank saw a micro-batch with a different latent shape"
            else:
                message = (
                    "pipeline parallelism: another rank saw a micro-batch the stage entry refuses under the parallel layout "
                    "or fails on; its message is on that rank"
                )
            exc = self._input_exc if mine else None
            self._shape_error = None
            self._shape_error_is_input = False
            self._input_exc = None
            self._buffer.clear()
            if exc is not None:
                raise exc  # the rank whose check failed with another exception than ValueError keeps that exception
            raise ValueError(message)

    def _loss_closure(self, output: torch.Tensor, index) -> torch.Tensor:
        """The last stage's loss: a pure function of ``(output, index)``. ``index`` is the target the schedule hands over
        (an index tensor), so extra or repeated calls (dynamic metadata inference) cannot shift anything."""
        self.loss_calls += 1
        i = int(index)
        micro = self._micros[i]
        gen = torch.Generator(device=self._generator.device)
        gen.set_state(micro.state)
        replay = _ReplayModel(output, micro.xt)
        res = self._objective.compute_loss(replay, micro.batch, generator=gen)
        replay.check()
        self._mb_metrics[i] = res.metrics
        self._unscaled[i] = (
            res.loss.detach()
        )  # reported as the objective returned it, whatever ``_factor`` is
        return res.loss * self._factor if self._factor != 1.0 else res.loss

    def _run_schedule(self, micros: List[_Micro]) -> Dict[str, Any]:
        pm, ranks = self._pp()
        M = len(micros)
        first, last = pm.is_first_stage, pm.pp_rank == self._loss_pp_rank(pm)
        self._micros, self._mb_metrics, self.loss_calls, self._unscaled = micros, {}, 0, {}
        self._factor = micros[-1].loss_scale * M
        if abs(self._factor - 1.0) < 1e-12:
            self._factor = 1.0
        if self._records is not None:
            self._records.begin_step()
        try:
            if self._schedule is None:
                self._schedule = self._build_schedule(micros[0], pm, ranks)
            shape = tuple(micros[0].xt.shape)
            arg_mbs = [self._first_args(m) for m in micros] if first else [()] * M
            kwarg_mbs = [{"shape": shape, **self._stage_extra(m)} for m in micros]
            target_mbs = [torch.tensor(i) for i in range(M)]
            losses: List[torch.Tensor] = []
            with self._autocast(), self._schedule_scope():
                self._schedule.step(
                    arg_mbs=arg_mbs, kwarg_mbs=kwarg_mbs, target_mbs=target_mbs, losses=losses
                )
            if self._records is not None:
                self._records.end_schedule()
            payload = None
            if last:
                payload = {
                    "losses": [
                        float(self._unscaled[i]) for i in range(M)
                    ],  # unscaled (see ``_loss_closure``)
                    "metrics": {k: float(v) for k, v in self._mb_metrics.get(M - 1, {}).items()},
                }
            box = [payload]
            torch.distributed.broadcast_object_list(box, src=ranks[self._loss_pp_rank(pm)], group=pm.pp_group)
            payload = box[0]
        finally:
            self._micros = []
        self._note_compile_graphs(pm)
        return {"loss": self._dp_sum(payload["losses"]), "metrics": payload["metrics"]}

    def _note_compile_graphs(self, pm) -> None:
        """With compile on, rank 0 logs once, after schedule step 2, the dynamo graph count of its process after step 1 and step 2 and its
        graph-break count. Expected: no change from step 1 to step 2 (a rise is a recompile). A dense block class is one graph with no
        break; a model with MoE layers has more graphs, all created in step 1: a MoE block is two graphs around one break (its eager MoE
        layer), and each block kind (dense or MoE) and, under GPU bf16 autocast with the stock Nucleus MoE layer
        (``primus_diffusion_moe.output_dtype: stock``, which returns fp32), each dtype of a block's input is an entry of its own in the cache of
        the block class (see the pipeline-parallel guide).
        """
        self._schedule_steps += 1
        if self._schedule_steps > 2:
            return
        from primus.backends.diffusion.diffusers.compile.config import CompileConfig

        if not CompileConfig.from_options().enable:
            return
        from torch._dynamo.utils import counters

        graphs = counters["stats"]["unique_graphs"]
        if self._schedule_steps == 1:
            self._graphs_after_step_1 = graphs
        elif pm.rank == 0:
            from primus.backends.diffusion.diffusers.compile.hook import (
                warn_unexpected_graph_breaks,
            )

            breaks = sum(counters["graph_break"].values())
            warn_unexpected_graph_breaks()  # once: this branch runs only after schedule step 2
            _log_rank_0(
                f"compile under pipeline parallelism (rank 0): {self._graphs_after_step_1} dynamo graph(s) after step 1, "
                f"{graphs} after step 2, {breaks} graph break(s); expected: no change from step 1 (a rise is a recompile); "
                "a dense block class is one graph with no break, a MoE block two graphs around one break (its eager MoE layer), "
                "and each block kind of one class is an entry of its own (with the stock Nucleus MoE output dtype under GPU bf16 autocast, also each input "
                "dtype; see the pipeline-parallel guide)"
            )

    def _dp_sum(self, losses: List[float]) -> float:
        """The sum over micro-batches of each micro-batch's data-parallel mean loss (the loop divides by ``M``)."""
        pm = self._pmesh()
        v = torch.tensor(losses, dtype=torch.float32, device=self.config.device)
        if pm.dp_size > 1:
            torch.distributed.all_reduce(v, group=pm.dp_group)
            v = v / pm.dp_size
        return float(sum(v.tolist()))

    # ------------------------------------------------------------------ stage metadata and the schedule
    def _build_schedule(self, micro: _Micro, pm, ranks):
        from torch.distributed.pipelining import (
            PipelineStage,
            Schedule1F1B,
            ScheduleGPipe,
        )

        require_fsdp_root(self.module)
        device = torch.device(self.config.device)
        kw: Dict[str, Any] = {}
        if self.pp_config.stage_metadata == "static":
            kw = self._static_metadata(micro, pm, ranks, device)
        stage = PipelineStage(self.module, pm.pp_rank, pm.dims.pp, device, group=pm.pp_group, **kw)
        if self.pp_config.stage_metadata == "dynamic":
            self._skip_gate_counting_in_metadata_probe(stage)
        cls = {"gpipe": ScheduleGPipe, "1f1b": Schedule1F1B}[self.pp_config.schedule]
        schedule = cls(stage, self._microbatches, loss_fn=self._loss_closure, scale_grads=True)
        if self._records is not None:
            self._records.attach(stage, schedule)
        return schedule

    def _skip_gate_counting_in_metadata_probe(self, stage) -> None:
        """Torch's dynamic metadata probe runs the stage forward on made-up inputs with autograd on, which a token-choice gate would
        count as a micro-batch of the step: mark it, so the gates skip it (``ep_token_choice.metadata_inference``).
        """
        from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
            TokenChoiceGate,
            metadata_inference,
        )

        register = getattr(stage, "register_forward_context", None)
        if register is None:
            if any(isinstance(m, TokenChoiceGate) for m in self.module.modules()):
                raise RuntimeError(
                    f"{SECTION}.stage_metadata: dynamic with a token-choice router needs torch's "
                    f"PipelineStage.register_forward_context (torch {torch.__version__} has none): use stage_metadata: static"
                )
            return

        @contextlib.contextmanager
        def context(info):
            if not hasattr(info, "is_metadata_inference"):
                # a torch that renamed the flag would otherwise leave the probe counted with no sign of it
                raise RuntimeError(
                    "torch's PipelineStage forward context info has no is_metadata_inference: the token-choice gates cannot "
                    f"tell the dynamic metadata probe from a training forward (torch {torch.__version__}); "
                    f"use {SECTION}.stage_metadata: static"
                )
            if info.is_metadata_inference:
                with metadata_inference():
                    yield
            else:
                yield

        register(context)

    def _static_metadata(self, micro: _Micro, pm, ranks, device) -> Dict[str, Any]:
        """``input_args`` / ``output_args`` / ``input_grads`` / ``output_grads`` of this stage, from one no-grad dry run of
        the real stages under the engine's autocast: stage 0 runs on the first micro-batch and sends its output tuple
        (shapes and dtypes first, then the tensors) to stage 1, and so on. Torch 2.14 takes the gradient metadata of a
        static stage from the user, and a non-first stage's carried inputs must be declared grad-requiring. With compile on the
        blocks run eagerly in the dry run (:func:`_eager_dry_run`).
        """
        dist = torch.distributed
        k, n = pm.pp_rank, pm.dims.pp
        shape = tuple(micro.xt.shape)
        with torch.no_grad(), self._autocast(), _eager_dry_run():
            if k == 0:
                carry = self._first_args(micro)
            else:
                (metas,) = _recv_objects(ranks[k - 1], pm.pp_group)
                carry = tuple(torch.empty(s, dtype=d, device=device) for s, d in metas)
                for t in carry:
                    dist.recv(t, src=ranks[k - 1], group=pm.pp_group)
            out = self.module(*carry, shape=shape, **self._stage_extra(micro))
            if k < n - 1:
                outs = tuple(out)
                _send_objects([[_meta_of(t) for t in outs]], ranks[k + 1], pm.pp_group)
                for t in outs:
                    dist.send(t.contiguous(), dst=ranks[k + 1], group=pm.pp_group)
        _reshard(self.module)
        like = lambda t, grad=False: torch.empty(  # noqa: E731
            t.shape, dtype=t.dtype, device=device
        ).requires_grad_(grad)
        kw: Dict[str, Any] = {
            "input_args": tuple(like(t, grad=k > 0) for t in carry),
            "output_args": tuple(like(t) for t in out) if k < n - 1 else like(out),
        }
        if k > 0:
            kw["input_grads"] = tuple(like(t) for t in carry)
        if k < n - 1:
            kw["output_grads"] = tuple(like(t) for t in out)
        return kw

    # ------------------------------------------------------------------ gradient norm and the update
    def optimizer_step(self) -> float:
        """The step with a **global** gradient norm: each stage's squared local norm is summed over the PP group."""
        self._pmesh()
        params = [p for g in self.optimizer.param_groups for p in g["params"]]
        max_norm = self.config.max_grad_norm if self.config.max_grad_norm is not None else float("inf")
        groups = _mesh_groups(params)
        sq = (
            self.grad_norm_sq_by_mesh(params)
            if groups
            else torch.zeros((), dtype=torch.float32, device=self.config.device)
        )
        sq = self._global_norm_sq(sq)
        self.last_grad_norm_sq = sq.detach()
        total = sq.sqrt()
        for group in groups.values():
            torch.nn.utils.clip_grads_with_norm_(list(group), max_norm, total)
        gn = float(total)
        self._skipped = not (gn == gn and gn != float("inf"))
        if self._skipped and not self.config.skip_nonfinite_grad:
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"non-finite gradient norm ({gn}) at step {self.global_step}: this run does not skip such steps"
            )
        if self._skipped:  # every rank sees the same global norm, so every stage drops the step together
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_steps += 1
        else:
            self.optimizer.step()
            self.global_step += 1
        if self._records is not None:
            self._records.end_step(self.last_grad_norm_sq)
        return gn

    def _global_norm_sq(self, sq: torch.Tensor) -> torch.Tensor:
        """The squared gradient norm of the whole model from this stage's local one: summed over the pipeline group."""
        torch.distributed.all_reduce(sq, group=self._pmesh().pp_group)
        return sq

    # ------------------------------------------------------------------ not covered
    def infer_batch(self, batch, loss_function=None, reduce_loss=True):
        raise NotImplementedError(
            "pipeline parallelism has no whole-model inference (no validation sampling)"
        )

    def compute_log_probs(self, trajectory, conditioning, **kwargs):
        raise NotImplementedError("pipeline parallelism does not support RL (compute_log_probs)")

    def sample(self, noise, conditioning, **kwargs):
        raise NotImplementedError("pipeline parallelism does not support sampling")

    def sample_with(self, sampler, noise, conditioning, predict=None, **kwargs):
        raise NotImplementedError("pipeline parallelism does not support sampling")

    def add_frozen_role(self, name, module=None):
        raise NotImplementedError("pipeline parallelism does not support frozen roles")

    # ------------------------------------------------------------------ export
    def get_per_tensor_param(
        self,
        lora_only=None,
        dtype=None,
        to_cpu=None,
        rank0_only=None,
        base_sync_done=True,
        layered_summon=False,
        **kwargs,
    ):
        """Every stage's tensors, one at a time, on global rank 0 only: stage 0 gathers inside its FSDP group, the other
        stages gather inside theirs and the stage's first rank sends each tensor point to point to rank 0. A collective
        within each stage: every rank must iterate the generator. RL weight sync (``rank0_only=False``) is refused.
        """
        from primus.backends.diffusion.diffusers.export.config import ExportConfig

        cfg = ExportConfig.from_options()
        dtype = dtype if dtype is not None else cfg.torch_dtype()
        to_cpu = cfg.to_cpu if to_cpu is None else to_cpu
        rank0_only = cfg.rank0_only if rank0_only is None else rank0_only
        if not rank0_only:
            raise NotImplementedError(
                "pipeline parallelism yields the exported tensors on global rank 0 only (rank0_only=True); weight "
                "sync to every rank (RL) is not supported"
            )
        if lora_only:
            raise NotImplementedError("pipeline parallelism does not support LoRA")
        return self._stage_tensors(dtype, to_cpu), None

    def _stage_tensors(self, dtype, to_cpu) -> Iterator[Tuple[str, torch.Tensor]]:
        from primus.backends.diffusion.diffusers.export.exporter import export_tensors

        dist = torch.distributed
        pm, ranks = self._pp()
        mine = pm.pp_rank
        rank = dist.get_rank()
        leader = pm.dims.stage_size * mine  # the first rank of this stage (replica 0, shard 0)
        for stage in range(pm.dims.pp):
            stage_leader = pm.dims.stage_size * stage
            if stage == mine and stage == 0:
                yield from export_tensors(self.module, dtype=dtype, to_cpu=to_cpu, rank0_only=True)
            elif stage == mine:
                # gathered inside this stage; the stage leader hands each tensor to rank 0
                for name, tensor in export_tensors(self.module, dtype=dtype, to_cpu=False, rank0_only=False):
                    if rank == leader:
                        _send_objects([(name, _meta_of(tensor))], 0, None)
                        dist.send(tensor.contiguous(), dst=0)
                if rank == leader:
                    _send_objects([None], 0, None)
            elif rank == 0:
                while True:
                    (item,) = _recv_objects(stage_leader, None)
                    if item is None:
                        break
                    name, (shp, dt) = item
                    buf = torch.empty(shp, dtype=dt, device=self.config.device)
                    dist.recv(buf, src=stage_leader)
                    yield name, (buf.cpu() if to_cpu else buf)

    def save_pretrained(self, path: str, dtype=None) -> None:
        """Diffusers-format weights of the whole model, written by rank 0 from the gathered stages. Every rank calls it
        (the stage gathers are collectives); ``config.json`` names the stock diffusers class."""
        if dtype is None:
            from primus.backends.diffusion.diffusers.export.config import ExportConfig

            dtype = ExportConfig.from_options().torch_dtype()
        dist = torch.distributed
        weights = dict(self._stage_tensors(dtype, True))
        error = None
        if dist.get_rank() == 0:
            try:
                os.makedirs(path, exist_ok=True)
                base = self._base_model()
                with torch.device("meta"):
                    plain = type(base).from_config(base.config)
                copy_settings = getattr(base, "copy_runtime_settings", None)
                if copy_settings is not None:
                    copy_settings(plain)
                plain.load_state_dict(weights, assign=True)
                plain.save_pretrained(path)
                # config.json names the stock diffusers class, as in the engine's save
                _record_stock_class_name(path, base)
            except BaseException as exc:  # noqa: BLE001 - re-raised after the barrier
                error = exc
        del weights
        dist.barrier()
        if error is not None:
            raise error


# --------------------------------------------------------------------------------------------- p2p helpers


def _send_objects(objs: list, dst: int, group) -> None:
    torch.distributed.send_object_list(objs, dst=dst, group=group)


def _recv_objects(src: int, group) -> list:
    box = [None]
    torch.distributed.recv_object_list(box, src=src, group=group)
    return box


def require_fsdp_root(module: torch.nn.Module) -> None:
    """The stage module must be the FSDP2 root: torch's ``PipelineStage`` only then defers the gradient reduce to the end
    of the step. Otherwise FSDP's own hooks reduce after every micro-batch (still correct, M times the traffic), and
    nothing would notice."""
    from torch.distributed.fsdp import FSDPModule

    if not isinstance(module, FSDPModule):
        raise RuntimeError(
            f"pipeline stage module {type(module).__name__} is not an FSDPModule: the pipeline schedule needs the "
            "stage to be the FSDP2 root (primus_diffusion_parallel.sharding zero2/zero3); a wrapper around it would "
            "make FSDP reduce every micro-batch"
        )


def _eager_dry_run() -> contextlib.AbstractContextManager:
    """The scope of a stage-metadata dry run (``_static_metadata``, ``pp_virtual._static_chunk_metadata``). The dry run needs the shapes
    and dtypes of the carried tensors only, so with per-block compile on it runs the blocks eagerly (``torch.compiler.set_stance``
    ``"force_eager"``): no no-grad cache entry per block class, and the stages do not compile one after the other (stage ``k`` waits
    for stage ``k - 1``'s output) inside the collective timeout. A run without compile gets no scope: its path is unchanged.

    Call it only as a ``with`` item: torch's ``set_stance`` takes effect when it is constructed (not when it is entered), and the stance is
    process-global, so a scope built and not entered would leave the process eager.
    """
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    if not CompileConfig.from_options().enable:
        return contextlib.nullcontext()
    return torch.compiler.set_stance("force_eager")


def _reshard(module: torch.nn.Module) -> None:
    """After a no-grad dry run forward: put every FSDP unit back to its sharded state (as torch does after its own
    metadata inference)."""
    from torch.distributed.fsdp import FSDPModule

    for m in module.modules():
        if isinstance(m, FSDPModule):
            m.reshard()
