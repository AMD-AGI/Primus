###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The MLPerf run as a step callback plus a step guard (``register.py`` registers both).

Event order (rank 0 writes the log; every rank validates the configuration, evaluates and takes part in the collectives):

``on_train_begin``  header events, disclosure keys, ``INIT_START`` -> warm-up (undone) -> barrier ->
                    ``INIT_STOP``, ``RUN_START``, ``BLOCK_START``
every ``ceil(eval_interval_samples / global batch)`` steps (``on_step_end``):
                    ``BLOCK_STOP``, ``EVAL_START``, validation, ``EVAL_ACCURACY``, ``EVAL_STOP``; then either
                    ``BLOCK_START`` or, at loss <= target, the time-to-train events and ``RUN_STOP`` (success) and the
                    guard answers ``"stop"`` at the next step, which ends the loop (that step's gradients are dropped)
``on_train_end``    ``RUN_STOP`` (aborted) when the target was not reached
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Callable, Optional

import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.mlperf import evaluation
from primus.backends.diffusion.diffusers.mlperf import logging as mllog_utils
from primus.backends.diffusion.diffusers.mlperf.config import MlperfConfig
from primus.backends.diffusion.diffusers.protocols import BaseStepCallback

_LOG = logging.getLogger(__name__)


def _rank() -> int:
    return (
        torch.distributed.get_rank()
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else 0
    )


def _barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _optimizer_problems(betas, eps, weight_decay, max_grad_norm) -> list:
    """What the closed-division checker would reject in the optimizer settings, each message naming its YAML key."""
    return [
        msg
        for ok, msg in (
            (tuple(betas) == (0.9, 0.95), f"optimizer.betas {tuple(betas)} != (0.9, 0.95)"),
            (eps == 1e-8, f"optimizer.eps {eps} != 1e-08"),
            (weight_decay == 0.1, f"optimizer.weight_decay {weight_decay} != 0.1"),
            (max_grad_norm == 1.0, f"optimizer.max_grad_norm {max_grad_norm} != 1.0"),
        )
        if not ok
    ]


def _start_problems(model_config: Any, training_seed: Any, lora_rank: Any) -> list:
    """Where the run starts that the reference does not: the reference trains the full weights of a FLUX.1-schnell model
    it initializes itself (the torchtitan init, drawn from the run seed), so the closed division refuses stock weights,
    the stock diffusers init, another variant (``dev``), any ``arch`` (even one whose values equal the schnell shape), LoRA, and a weight
    seed that is not the seed the log states. Each message names its YAML key.
    """
    config = model_config if isinstance(model_config, dict) else {}
    problems = []
    if config.get("load_from_pretrained_path"):
        problems.append(
            f"model.config.load_from_pretrained_path {config['load_from_pretrained_path']!r} starts from stock "
            "weights, the reference starts from its own random init"
        )
    if config.get("init", "torchtitan") != "torchtitan":
        problems.append(f"model.config.init {config.get('init')!r} != 'torchtitan' (the reference's init)")
    variant = config.get("variant", "schnell")
    if variant != "schnell":
        problems.append(
            f"model.config.variant {variant!r} != 'schnell' (the reference is the FLUX.1-schnell shape)"
        )
    if config.get("arch"):
        problems.append(
            f"model.config.arch {sorted(config['arch'])} is set: the reference trains the FLUX.1-schnell shape as it "
            "is, leave arch unset"
        )
    if int(lora_rank or 0) > 0:
        problems.append(
            f"primus_diffusion_lora.rank {lora_rank} trains an adapter, the reference trains the full weights"
        )
    seed = config.get("seed")
    if seed is not None and int(seed) != int(training_seed or 0):
        problems.append(
            f"model.config.seed {seed} != training.seed {int(training_seed or 0)} (the log states training.seed; "
            "leave model.config.seed unset to draw the weights from it)"
        )
    return problems


def _base_seed(trainer: Any) -> int:
    """``training.seed``, as the training data source stores it (``dropout_seed``: the trainer passes ``training.seed``
    to every source); the loop's own seed is ``training.seed + dp_rank`` and is not used."""
    return int(trainer.data.dropout_seed)


def parallelism_degrees():
    """``(tensor, context)`` parallel degrees of the run's mesh for the MLPerf disclosure; ``(1, 1)`` without a mesh."""
    from primus.backends.diffusion.diffusers.distributed.state import get_parallel_mesh

    pmesh = get_parallel_mesh()
    return (pmesh.dims.tp, pmesh.dims.cp) if pmesh is not None else (1, 1)


class MLPerfCallback(BaseStepCallback):
    priority = 60  #: after resilience (50), before metrics (100): the metrics see ``eval_loss``

    def __init__(
        self,
        logger_factory: Optional[Callable[[MlperfConfig, Any], mllog_utils.MLLog]] = None,
        eval_source_factory: Optional[Callable[[Any], Any]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``logger_factory(cfg, trainer)`` and ``eval_source_factory(trainer)`` are the seams of the tests; the defaults
        open mllog (imported lazily) and build the registered ``flux_precomputed_eval`` source."""
        self._logger_factory = logger_factory or self._open_logger
        self._eval_source_factory = eval_source_factory or self._build_eval_source
        self._clock = clock
        self._reset()

    def _reset(self) -> None:
        self.cfg: Optional[MlperfConfig] = None
        self.active = False
        self.stop_requested = False  #: read by the stop guard
        self.run_success = False
        self.eval_source: Any = None
        self.log: Optional[mllog_utils.MLLog] = None
        self.eval_count = 0
        self.eval_losses: list = []
        self._block_open = False
        self._run_stopped = False
        self._t0 = 0.0

    # ------------------------------------------------------------------------------------------ defaults
    @staticmethod
    def _open_logger(cfg: MlperfConfig, trainer: Any) -> mllog_utils.MLLog:
        mllog, constants = mllog_utils.import_mllog()  # on every rank: a missing package fails everywhere
        if _rank() != 0:
            return mllog_utils.MLLog(_NullLogger(), constants)
        return mllog_utils.open_logger(MLPerfCallback._log_path(cfg, trainer.output_dir), mllog, constants)

    @staticmethod
    def _log_path(cfg: MlperfConfig, output_dir: Optional[str]) -> str:
        """The mllog file, from ``output_file`` or the default under ``training.output_dir``. It must be named. With
        ``log_exists: refuse`` (the default) it must also not hold a log already: mllog appends, so a relaunch that
        starts at step 0 would add a second header and ``RUN_START`` to the first run's log, and the checker rejects a
        log with two. Every rank checks at setup, so that in a run of several nodes every rank refuses with this
        message (setup runs before the process group exists; a refusal on rank 0 alone would stop only the ranks on
        its node and leave the others to fail at their first collective, naming no cause). ``on_train_begin`` waits at
        a barrier before rank 0 opens the file, so no rank can look at it after rank 0 has written the header.
        ``log_exists: append`` skips the check and the barrier, for a launcher that records the file's size before
        each trial and cuts the trial's part out afterwards."""
        path = cfg.output_file or (f"{output_dir}/mlperf_compliance.log" if output_dir else None)
        if not path:
            raise ValueError(
                "MLPerf mode needs primus_diffusion_mlperf.output_file (or training.output_dir for the default "
                "<output_dir>/mlperf_compliance.log)"
            )
        if cfg.log_exists == "refuse" and os.path.exists(path) and os.path.getsize(path) > 0:
            raise ValueError(
                f"the MLPerf log {path} already holds a log: a second run would append its header and RUN_START to "
                "it, and the checker rejects a log with two. Remove the file, or set "
                "primus_diffusion_mlperf.output_file to a new path (the default <output_dir>/mlperf_compliance.log "
                "follows training.output_dir). primus_diffusion_mlperf.log_exists: append lets the run append, for "
                "a launcher that cuts each trial's part out of the file by its size before the trial"
            )
        return path

    @staticmethod
    def _build_eval_source(trainer: Any) -> Any:
        from primus.backends.diffusion.diffusers.trainer.data_source import (
            build_data_source,
        )

        engine = trainer.engine
        return build_data_source(
            "flux_precomputed_eval",
            model=engine.module,
            config={
                "dp_rank": engine.get_data_parallel_rank(),
                "dp_size": engine.get_data_parallel_size(),
                "training_seed": _base_seed(trainer),
            },
        )

    # ------------------------------------------------------------------------------------------ setup
    def on_setup(self, trainer: Any) -> None:
        """Early validation (``DiffusersTrainer.setup``): a bad ``primus_diffusion_mlperf`` section, the wrong objective,
        ignored objective options, and everything else that needs only the options (a resume, the closed-division
        optimizer settings and start, the log file, the ``mlperf_logging`` package) fail before the model is built, not after the
        model build, the checkpoint restore and the data."""
        cfg = MlperfConfig.from_options()  # validates the section (stray keys, required keys, ranges)
        if not cfg.enable:
            return
        if getattr(trainer, "objective_name", None) != "flux_mlperf":
            raise ValueError(
                "primus_diffusion_mlperf.enable needs primus_diffusion_objective.name: flux_mlperf "
                f"(the objective is {getattr(trainer, 'objective_name', None)!r})"
            )
        cfg.check_objective_options()
        # as _precisions does at train begin, but before the model is built
        mllog_utils.check_understood(options.loaded_sections())
        self._check_reduce_dtype()
        from primus.backends.diffusion.diffusers.resilience.config import (
            ResilienceConfig,
        )

        if ResilienceConfig.from_options().spike_factor:
            raise ValueError(
                "MLPerf mode does not allow the loss-spike guard (primus_diffusion_resilience.spike_factor > 0, any "
                "spike_action): a skip leaves samples_count ahead of the updates applied (and a NaN loss would be "
                "skipped instead of raising), a rollback reloads a checkpoint and re-evaluates at an earlier "
                "samples_count. Leave spike_factor unset"
            )
        self._check_setup_run(trainer, cfg)

    def _check_setup_run(self, trainer: Any, cfg: MlperfConfig) -> None:
        """What ``on_train_begin`` would refuse after the model build and the checkpoint restore, but that the YAML sections
        already decide (the trainer holds no model, engine or data yet). ``on_train_begin`` repeats the checks that read
        the built engine."""
        sections = trainer.backend_args.sections
        output_dir = (sections.get("training") or {}).get("output_dir")
        if self._logger_factory is MLPerfCallback._open_logger:  # the default logger needs the package
            mllog_utils.import_mllog()  # on every rank: a missing package fails everywhere
        self._log_path(cfg, output_dir)
        self._check_no_slice_run()
        if bool((sections.get("checkpoint") or {}).get("resume", True)) and output_dir:
            from primus.backends.diffusion.diffusers.resilience.retention import (
                unsettled_resaves,
            )
            from primus.backends.diffusion.diffusers.trainer.loop import (
                latest_checkpoint,
            )

            latest = latest_checkpoint(output_dir)
            # a complete re-save that a crash left unswapped is one too: the loop settles it and restores it
            pending = unsettled_resaves(output_dir)
            if not latest and pending:
                latest = pending[-1][1]
            if latest:
                raise ValueError(
                    f"MLPerf mode does not resume: checkpoint.resume is on (the default) and {output_dir} holds the "
                    f"complete checkpoint {latest}, which the loop would restore, so the log would claim a fresh run "
                    "with a nonzero samples_count. Set checkpoint.resume: false and start from an empty "
                    "training.output_dir"
                )
        if cfg.submission_division == "closed":
            from primus.backends.diffusion.diffusers.engine import EngineConfig

            ec = EngineConfig.from_sections(
                sections
            )  # what the trainer builds the engine and its optimizer from
            problems = _optimizer_problems(ec.betas, ec.eps, ec.weight_decay, ec.max_grad_norm)
            if problems:
                raise ValueError(
                    "closed division: the compliance checker would reject this run: " + "; ".join(problems)
                )
            problems = _start_problems(
                (getattr(trainer.backend_args, "model", None) or {}).get("config"),
                (sections.get("training") or {}).get("seed", 0),
                options.integer("primus_diffusion_lora.rank", 0),
            )
            if problems:
                raise ValueError(
                    "closed division: the run does not start as the reference does: " + "; ".join(problems)
                )

    @staticmethod
    def _check_no_slice_run() -> None:
        """Refuse a slice run (``primus_diffusion_pp.virtual``): it plays one rank of a pipeline with ``parallelism.pp_size: 1``, so the
        mesh check of :meth:`_check_run` does not see the pipeline, and the log would disclose ``pipeline_parallelism`` 1 for it. The
        key is read by name: the slice run may not be merged, and without it nothing is refused here."""
        if not options.explicit("primus_diffusion_pp.virtual"):
            return
        from primus.backends.diffusion.diffusers.distributed.slice_engine import (
            slice_config,
        )

        raise ValueError(
            f"MLPerf mode does not support pipeline parallelism (a slice run of a pipeline of {slice_config().pp}: "
            "primus_diffusion_pp.virtual): the log discloses pipeline_parallelism 1 and the gradient accounting is the "
            "data-parallel one; run with pp_size: 1 and without primus_diffusion_pp.virtual"
        )

    # ------------------------------------------------------------------------------------------ wiring checks
    def _check_wiring(self, trainer: Any, cfg: MlperfConfig) -> None:
        from primus.backends.diffusion.diffusers.models.flux.objective import (
            FluxMLPerfObjective,
        )

        if not isinstance(trainer.objective, FluxMLPerfObjective):
            raise ValueError(
                "primus_diffusion_mlperf.enable needs primus_diffusion_objective.name: flux_mlperf "
                f"(the objective is {type(trainer.objective).__name__})"
            )
        if getattr(trainer.objective, "dtype", torch.bfloat16) != torch.bfloat16:
            raise ValueError(
                "MLPerf mode draws sigma / t (and the latents' noise) in bfloat16 as native does; the objective dtype is "
                f"{trainer.objective.dtype} (there is no sigma_dtype option)"
            )
        data = trainer.data
        if not (getattr(data, "split", None) == "train" and getattr(data, "contiguous", False)):
            raise ValueError("MLPerf mode needs data.source: flux_precomputed with sharding: contiguous")
        n = len(data.reader)
        if n != cfg.train_samples:
            raise ValueError(f"MLPerf training set must have {cfg.train_samples:,} samples, found {n:,}")
        if not data.flux.mlperf_counts:
            raise ValueError(
                "MLPerf mode needs the sample counts asserted (primus_diffusion_data.mlperf_counts)"
            )

    @staticmethod
    def _check_reduce_dtype() -> None:
        """Refuse a gradient ``reduce_dtype`` other than float32 together with ``sharding: ddp`` / ``zero1``. The disclosure
        takes the gradient reduce dtype from ``reduce_dtype`` only where FSDP2 reduces (``_precisions``) and says fp32 for the
        replicated shardings, whatever the key is. Whether the key does anything there depends on the DDP hook: a
        gradient-compression hook on the DDP all-reduce would reduce in bfloat16 and still be disclosed as fp32. The refusal
        holds either way. Use ``zero2`` / ``zero3`` for a bf16 reduce, or leave the key unset."""
        from primus.backends.diffusion.diffusers.distributed import ddp as ddp_options
        from primus.backends.diffusion.diffusers.distributed import fsdp as fsdp_options

        sharding = ddp_options.sharding_from_options()
        reduce_dtype = fsdp_options.reduce_dtype_from_options()
        if sharding in ddp_options.REPLICATED and reduce_dtype != "float32":
            raise ValueError(
                f"MLPerf mode: primus_diffusion_parallel.reduce_dtype={reduce_dtype} with sharding: {sharding}. "
                "The precision disclosure takes the gradient reduce dtype from reduce_dtype only where FSDP2 reduces and says "
                "fp32 for the replicated shardings, so it would not describe a bfloat16 reduce. Leave reduce_dtype unset, or "
                "use sharding: zero2 / zero3"
            )

    def _precisions(self, trainer: Any) -> dict:
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )
        from primus.backends.diffusion.diffusers.distributed import fsdp as fsdp_options
        from primus.backends.diffusion.diffusers.quantization.precision import Precision

        mllog_utils.check_understood(options.loaded_sections())
        self._check_reduce_dtype()
        param_dtype = str(next(trainer.engine.module.parameters()).dtype).replace("torch.", "")
        fsdp = bool(trainer.engine._is_fsdp())
        # zero1_flat: bf16 buckets, a bf16 reduce-scatter and the planes gather
        flat = bool(trainer.engine._is_flat())
        if flat:
            reduce_dtype = "bfloat16"
        else:
            reduce_dtype = fsdp_options.reduce_dtype_from_options() if fsdp else "float32"
        precision = Precision.from_options()
        return mllog_utils.derived_precisions(
            precision.linear,
            attention_turbo.installed_backend(),
            # blocks or all: the lowest gather dtype is bf16. The bf16 gather only happens when FSDP was built: at one
            # rank the mode stays in the options but is inert (nothing is gathered), so the fp32 params are the comm dtype.
            fsdp_options.bf16_gather_mode_from_options() != "off" and fsdp,
            param_dtype,
            precision.mxfp6_backward,
            precision.mxfp6_fprop_weight,
            # the pre-quantized gather and the reduce dtype take effect under FSDP2 and under zero1_flat; inert without either
            # (one rank). zero1_flat always reduce-scatters its bf16 buckets (it refuses any other explicit reduce_dtype), so
            # it discloses bfloat16 with the key unset too. The reduce dtype is refused with ``ddp`` / ``zero1``
            # (``_check_reduce_dtype``).
            mxfp6_prequant_gather=precision.mxfp6_prequant_gather and (fsdp or flat),
            reduce_dtype=reduce_dtype,
        )

    def _check_run(self, trainer: Any, cfg: MlperfConfig) -> None:
        """Refuse what makes the log non-compliant: a resumed or rolled-back run, a non-bf16 compute dtype and, in the
        closed division, settings the 6.1.0 checker rejects (a failed full run is expensive). (The loss-spike guard, whose skip and rollback
        would also break the accounting, is refused at setup, see ``on_setup``, which also refuses a resume, the
        optimizer settings and the log file from the options; this is the check of the built engine and loop, and of
        the evaluation cadence, which needs the data batch size and the mesh.)
        """
        engine = trainer.engine
        if trainer.step > 0:
            raise ValueError(
                f"MLPerf mode does not resume: the loop restored a checkpoint (step {trainer.step}) and the log would "
                "claim a fresh run with a nonzero samples_count; set checkpoint.resume: false and start from an empty "
                "output_dir"
            )
        from primus.backends.diffusion.diffusers.distributed.state import (
            get_parallel_mesh,
        )

        pmesh = get_parallel_mesh()
        tp = int(pmesh.dims.tp) if pmesh is not None else 1
        if tp > 1:
            raise ValueError(
                f"MLPerf mode does not support tensor parallelism (parallelism.tp_size {tp}): tensor parallelism is "
                "experimental and the warm-up gradient clip is not mesh-aware; run with tp_size: 1"
            )
        pp = int(pmesh.dims.pp) if pmesh is not None else 1
        if pp > 1:
            raise ValueError(
                f"MLPerf mode does not support pipeline parallelism (parallelism.pp_size {pp}): the log discloses "
                "pipeline_parallelism 1 and the gradient accounting is the data-parallel one; run with pp_size: 1"
            )
        ep = int(pmesh.dims.ep) if pmesh is not None else 1
        if ep > 1:
            raise ValueError(
                f"MLPerf mode does not support expert parallelism (parallelism.ep_size {ep}): the log discloses "
                "expert_parallelism 1; run with ep_size: 1"
            )
        if engine.config.autocast_dtype != torch.bfloat16:
            raise ValueError(
                "MLPerf mode samples the latents and t in bfloat16 (native recipe); the engine autocast dtype is "
                f"{engine.config.autocast_dtype}, run with bfloat16 compute"
            )
        if cfg.submission_division == "closed":
            group = engine.optimizer.param_groups[0]
            freq = math.ceil(cfg.eval_interval_samples / self._gbs())
            want = math.ceil(262_144 / self._gbs())
            problems = _optimizer_problems(
                group["betas"], group["eps"], group["weight_decay"], engine.config.max_grad_norm
            )
            if freq != want:
                problems.append(
                    f"primus_diffusion_mlperf.eval_interval_samples {cfg.eval_interval_samples} gives an evaluation "
                    f"every {freq} steps, the rule is ceil(262144 / global batch {self._gbs()}) = {want}"
                )
            if problems:
                raise ValueError(
                    "closed division: the compliance checker would reject this run: " + "; ".join(problems)
                )

    # ------------------------------------------------------------------------------------------ events
    def _gbs(self) -> int:
        return self.mbs * self.grad_accum * self.dp_size

    def _samples(self, step: int) -> int:
        return step * self._gbs()

    def _header(self, trainer: Any) -> None:
        cfg, log, c = self.cfg, self.log, self.log.c
        engine = trainer.engine
        group = engine.optimizer.param_groups[0]
        ev = log.event
        ev(c.CACHE_CLEAR, cfg.clear_caches)
        ev(c.SUBMISSION_BENCHMARK, "flux1")
        ev(c.SUBMISSION_DIVISION, cfg.submission_division)
        ev(c.SUBMISSION_ORG, cfg.submission_org)
        ev(c.SUBMISSION_PLATFORM, cfg.submission_platform)
        if hasattr(c, "SUBMISSION_POC_NAME"):
            ev(c.SUBMISSION_POC_NAME, cfg.submission_poc_name)
        if hasattr(c, "SUBMISSION_POC_EMAIL"):
            ev(c.SUBMISSION_POC_EMAIL, cfg.submission_poc_email)
        ev(c.SUBMISSION_STATUS, cfg.submission_status)
        ev(c.TRAIN_SAMPLES, cfg.train_samples)
        ev(c.EVAL_SAMPLES, cfg.eval_total_samples)
        ev("target_accuracy", cfg.target_eval_loss)
        ev(c.SEED, _base_seed(trainer))
        ev(c.GLOBAL_BATCH_SIZE, self._gbs())
        ev(c.GRADIENT_ACCUMULATION_STEPS, self.grad_accum)
        ev(c.OPT_NAME, c.ADAMW)
        ev(c.OPT_LR_WARMUP_STEPS, self._applied_warmup_steps(engine))
        ev(c.OPT_ADAMW_BETA_1, group["betas"][0])
        ev(c.OPT_ADAMW_BETA_2, group["betas"][1])
        ev(c.OPT_ADAMW_EPSILON, group["eps"])
        ev(c.OPT_ADAMW_WEIGHT_DECAY, group["weight_decay"])
        ev(c.OPT_BASE_LR, float(engine.config.lr))
        ev(c.OPT_GRADIENT_CLIP_NORM, engine.config.max_grad_norm)
        ev("evaluation_frequency", self.eval_freq_steps * self._gbs())
        for key, value in self.disclosure.items():
            ev(key, value)
        log.start(c.INIT_START)

    @staticmethod
    def _applied_warmup_steps(engine: Any) -> int:
        """The warm-up the learning-rate schedule applies, which is what the header declares: ``warmup_steps`` counts
        only with the ``linear_warmup`` schedule; the constant schedule applies none, whatever the key holds.
        """
        config = engine.config
        return int(config.warmup_steps) if config.lr_scheduler == "linear_warmup" else 0

    def _block_start(self, step: int) -> None:
        if self.log is None or self._block_open:
            return
        c = self.log.c
        self.log.start(c.BLOCK_START, "training_step", {c.SAMPLES_COUNT: self._samples(step)})
        self._block_open = True

    def _block_stop(self, step: int) -> None:
        if self.log is None or not self._block_open:
            return
        c = self.log.c
        self.log.end(c.BLOCK_STOP, "training_step", {c.SAMPLES_COUNT: self._samples(step)})
        self._block_open = False

    def _run_stop(self, step: int, success: bool) -> None:
        if self._run_stopped:
            return
        self._run_stopped = True
        if self.log is None:
            return
        self._block_stop(step)
        c = self.log.c
        self.log.end(
            c.RUN_STOP,
            metadata={c.SAMPLES_COUNT: self._samples(step), c.STATUS: c.SUCCESS if success else c.ABORTED},
        )

    # ------------------------------------------------------------------------------------------ callback API
    def on_train_begin(self, trainer: Any) -> None:
        self._close()
        self._reset()
        cfg = MlperfConfig.from_options()
        if not cfg.enable:
            return
        self._check_wiring(trainer, cfg)
        engine = trainer.engine
        self.cfg, self.active = cfg, True
        self.grad_accum = trainer.grad_accum
        self.dp_size = engine.get_data_parallel_size()
        self.mbs = int(trainer.data.cfg.batch_size)
        self.eval_freq_steps = max(1, math.ceil(cfg.eval_interval_samples / self._gbs()))
        self._check_run(trainer, cfg)
        tp_degree, cp_degree = parallelism_degrees()
        self.disclosure = mllog_utils.disclosure(
            precisions=self._precisions(trainer),
            tensor_parallelism=tp_degree,
            pipeline_parallelism=1,
            context_parallelism=cp_degree,
            expert_parallelism=1,
            micro_batch_size=self.mbs,
            config_filename=cfg.config_filename,
        )
        if cfg.log_exists == "refuse":
            _barrier()  # every rank has passed its setup check before rank 0 opens the log and writes the header
        self.log = self._logger_factory(cfg, trainer)
        if _rank() == 0:
            self._header(trainer)
        self.eval_source = self._eval_source_factory(trainer)
        evaluation.warmup(
            engine,
            trainer.objective,
            train_batch_size=self.mbs,
            eval_batch_size=int(self.eval_source.cfg.batch_size),
            train_steps=cfg.warmup_train_steps,
            val_steps=cfg.warmup_val_steps,
            eval_tail=self.eval_source.tail_batch_size(),
            text_len=cfg.warmup_text_len,
            latent_size=cfg.warmup_latent_size,
            precompile=trainer.precompile_scope,  # the FP8 forward of fprop_switch_step compiles here, not at the switch
            after_train_step=trainer.warmup_step_end,
        )
        _barrier()
        self._t0 = self._clock()
        if _rank() == 0:
            c = self.log.c
            self.log.end(c.INIT_STOP)
            self.log.start(c.RUN_START)
        self._block_start(trainer.step)
        # last, after every check that can raise: a silently skipped non-finite step would leave the logged samples_count
        # ahead of the updates applied, so the engine raises instead. Restored in ``_close`` (end, abort, next run)
        self._flag_engine, self._prev_skip = engine, engine.config.skip_nonfinite_grad
        engine.config.skip_nonfinite_grad = False

    def on_step_end(self, trainer: Any, step: int, metrics: dict) -> None:
        if not self.active or self._run_stopped or step % self.eval_freq_steps:
            return
        flush = getattr(trainer, "flush_lagged_metrics", None)
        if flush is not None:
            # sync-free loop: a blocking boundary; a non-finite step of the run, this step included, raises here, before
            # the eval (so no EVAL_ACCURACY / RUN_STOP is logged after a non-finite step)
            flush(include_current=True)
        c = self.log.c if self.log is not None else None
        if _rank() == 0:
            self._block_stop(step)
            self.log.event(c.EVAL_START, metadata={c.SAMPLES_COUNT: self._samples(step)})
        with trainer.busy(), trainer.eval_scope():  # a long validation is not a stalled step; it leaves no scale state behind
            loss = evaluation.evaluate(
                trainer.engine,
                trainer.objective,
                self.eval_source,
                expected_samples=self.cfg.eval_total_samples,
                generator=evaluation.eval_generator(
                    _base_seed(trainer), trainer.engine.get_data_parallel_rank(), self.eval_count
                ),
                after_batch=getattr(trainer, "eval_batch_end", None),
            )
        self.eval_count += 1
        self.eval_losses.append((step, loss))
        metrics["eval_loss"] = loss
        samples = self._samples(step)
        if _rank() == 0:
            self.log.event(c.EVAL_ACCURACY, loss, {c.SAMPLES_COUNT: samples})
            self.log.end(c.EVAL_STOP, loss, {c.SAMPLES_COUNT: samples})
            _LOG.info(
                "mlperf_validation step=%d loss=%.6f target=%.6f", step, loss, self.cfg.target_eval_loss
            )
        if loss <= self.cfg.target_eval_loss:
            elapsed = self._clock() - self._t0
            self.run_success = True
            if _rank() == 0:
                self.log.event("time_metrics/time_to_converge(s)", elapsed)
                self.log.event("time_to_train_minutes", elapsed / 60.0)
                self.log.event("throughput_samples_per_second", samples / elapsed, {"samples_count": samples})
            self._run_stop(step, True)
            self.stop_requested = True  # the guard ends the loop at the next step
        elif _rank() == 0:
            self._block_start(step)

    def on_train_end(self, trainer: Any) -> None:
        if self.active:
            self._run_stop(trainer.step, self.run_success)
        self._close()

    def on_train_abort(self, trainer: Any) -> None:
        self._close()  # no events and no collectives on an error path

    def _close(self) -> None:
        eng, self._flag_engine = getattr(self, "_flag_engine", None), None
        if eng is not None:
            eng.config.skip_nonfinite_grad = self._prev_skip
        src, self.eval_source = getattr(self, "eval_source", None), None
        if src is not None and hasattr(src, "close"):
            src.close()


class _NullLogger:
    """Ranks other than 0 take part in every step but write no log."""

    def start(self, **_):
        pass

    end = event = start


class MLPerfStopGuard:
    """Answers ``"stop"`` once the callback saw the target reached (``check_step`` ends the loop cleanly)."""

    needs_loss = False  #: decides from the callback's flag: the sync-free loop asks it before the update

    def __init__(self, callback: MLPerfCallback) -> None:
        self._cb = callback

    def check(self, trainer: Any, step: int, loss: float) -> Optional[str]:
        return "stop" if self._cb.stop_requested else None
