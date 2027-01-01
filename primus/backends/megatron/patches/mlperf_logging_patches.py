###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MLPerf Logging Patches (written for Flux; also the Muse Spark Open image-QA SFT).

Installs MLPerf-compliant logging into Megatron's training loop by wrapping:
  - training_log: emit INIT_STOP, RUN_START, tracked_stats, train_loss
  - evaluate_and_print_results: emit EVAL events, convergence check
  - print_rank_last / get_tensorboard_writer / get_wandb_writer: suppress

Uses mlperf_logging.mllog library for structured event output.

A run of a benchmark with a compliance ruleset (``flux1``) states claims its log is judged on: who
submitted it, how it was configured, at what precision it ran. They come from config keys
(``mlperf_submission_*``, ``mlperf_lowest_numerical_precision_in_*``, ``mlperf_config_filename``,
``mlperf_cache_cleared``, the result file) with no defaults, and the run refuses to start while one is
missing, on every rank, instead of logging a value the run did not choose. It also refuses a precision
claim that a switch of the same config contradicts (``bfloat16`` attention with an fp8 attention switch
on). The patch raises before anything is logged, but the patch runner only logs an exception of a patch
and goes on, so the refusal that stops the run is ``validate_mlperf_mode`` in the argument validation.

The benchmark name is ``mlperf_benchmark`` (default ``flux1``). The quality target is
``target_val_loss`` (an eval loss, lower is better) unless ``mlperf_target_accuracy`` is set:
then ``eval_accuracy`` is ``args._eval_accuracy``, which an evaluation patch sets (the image-QA
generation eval, ``image_qa_eval_patches.py``), and the run converges when it reaches the target
(higher is better).
"""

import logging
import os
import sys
import time
from dataclasses import dataclass

from primus.backends.megatron.patches.training_log import training_log_args
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

logger = logging.getLogger(__name__)

# Benchmarks whose compliance ruleset this logger is written to satisfy. A run of one of them states
# claims that the log is judged on, so they come from config keys with no defaults. Other benchmark
# names (the image-QA recipe) keep the identity they have always logged.
_COMPLIANCE_BENCHMARKS = frozenset({"flux1"})

# What lowest_numerical_precision_in_{linear,attn,comm} accept (training_6.1.0/common.yaml). The
# checker rejects anything else, so a value outside the set is a mistake in the recipe and is refused
# at startup instead of after the run.
_PRECISION_VALUES = frozenset(
    {
        "fp64",
        "fp32",
        "tf32",
        "fp16",
        "fp8",
        "mxfp6",
        "nvfp4",
        "mxfp4",
        "bfloat16",
        "Graphcore FLOAT 16.16",
        "int8",
        "uint8",
        "int4",
        "uint4",
    }
)

# The values above that mean nothing runs below 16 bits. The others (fp8, mxfp6, mxfp4, nvfp4, int8, ...)
# are narrower.
_WIDE_PRECISIONS = frozenset({"fp64", "fp32", "tf32", "fp16", "bfloat16", "Graphcore FLOAT 16.16"})

# MLLOG key -> the config key that supplies it
_PRECISION_KEYS = {
    "lowest_numerical_precision_in_linear": "mlperf_lowest_numerical_precision_in_linear",
    "lowest_numerical_precision_in_attn": "mlperf_lowest_numerical_precision_in_attn",
    "lowest_numerical_precision_in_comm": "mlperf_lowest_numerical_precision_in_comm",
}
# Only the closed division: the 6.1 open Flux ruleset requires an averaged_validation_loss record, which
# this logger does not write, so an open-division log would be rejected by the checker after the run.
_SUBMISSION_DIVISIONS = ("closed",)
_SUBMISSION_STATUSES = ("onprem", "cloud", "research")

# Frames from mllogger.event() back to the FluxMLPerfLogger method that called it, so every record
# reports the method that logged it and not the _event helper they all pass through.
_MLLOG_STACK_OFFSET = 2


def _is_rank_zero() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _last_rank() -> int:
    import torch.distributed as dist

    return dist.get_world_size() - 1


@dataclass(frozen=True)
class SubmissionClaims:
    """What a compliance-benchmark log states about the submission and how the run was set up."""

    org: str
    division: str
    platform: str
    status: str
    cache_cleared: bool
    config_filename: str
    output_file: str
    precisions: dict  # MLLOG key -> value


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _precision_contradictions(args, precisions: dict) -> list:
    """The precision claims that a switch in the same config contradicts, each as a sentence.

    A claim is a literal in the recipe, so a derived recipe that changes a switch keeps claiming what the
    original ran at. For each of the three parts the table below lists the switches that put it below 16
    bits. A wide claim (``bfloat16``, ``fp32``, ...) with one of them on is refused, and so is ``fp8``
    with none of them on. With ``fp4`` set the claim must be the format that runs: ``mxfp4`` on the local
    spec, which never reads ``fp4_recipe``, and the ``fp4_recipe`` format otherwise (a recipe that is not
    one of the allowed values is not compared). Nothing else is checked: a claim no listed switch backs
    (``mxfp6``, ``int8``, ``mxfp4`` or ``nvfp4`` without ``fp4``) and the choice between wide values
    (``bfloat16`` or ``fp32``, which no single switch decides) pass as they are, so a path this table
    does not know is not refused.
    Claims outside the allowed set are left to the caller, which reports them.
    """

    def on(key):
        return bool(getattr(args, key, None))

    fp8_run, fp4_run = on("fp8"), on("fp4")
    local_spec = _text(getattr(args, "transformer_impl", None)) == "local"
    # The local spec runs MXFP4 for any fp4 value and ignores fp4_recipe, whose Megatron default (nvfp4)
    # reaches the namespace; the transformer_engine spec runs the fp4_recipe format
    fp4_format = "mxfp4" if local_spec else _text(getattr(args, "fp4_recipe", None))
    # The local spec builds PrimusTurboLocalAttention, which runs fp8 on this flag alone; the
    # transformer_engine spec only routes attention through Turbo when use_turbo_attention is on
    turbo_fp8_attention = on("enable_turbo_attention_float8") and (local_spec or on("use_turbo_attention"))
    # MLLOG key -> (what the switches are, fp8-class switches, fp4-class switches); switch -> is on
    rows = {
        "lowest_numerical_precision_in_linear": (
            "a low-precision linear path",
            {"fp8": fp8_run},
            {"fp4": fp4_run},
        ),
        "lowest_numerical_precision_in_attn": (
            "a switch that selects fp8 attention",
            {
                "fp8_dot_product_attention": on("fp8_dot_product_attention"),
                "fp8_multi_head_attention": on("fp8_multi_head_attention"),
                "enable_turbo_attention_float8 (local spec or use_turbo_attention)": turbo_fp8_attention,
            },
            {},
        ),
        # the patch reads these before validate_args and validate_mlperf_mode after it (FSDP2 can reset them)
        "lowest_numerical_precision_in_comm": (
            "a low-precision parameter gather",
            {"fp8_param_gather (with fp8)": on("fp8_param_gather") and fp8_run},
            {"fp4_param_gather (with fp4)": on("fp4_param_gather") and fp4_run},
        ),
    }

    problems = []
    for mllog_key, (path, fp8_switches, fp4_switches) in rows.items():
        claim = precisions.get(mllog_key)
        if claim not in _PRECISION_VALUES:
            continue
        config_key = _PRECISION_KEYS[mllog_key]
        switches = {**fp8_switches, **fp4_switches}
        active = [name for name, is_on in switches.items() if is_on]
        fp4_active = [name for name, is_on in fp4_switches.items() if is_on]
        if active and claim in _WIDE_PRECISIONS:
            problems.append(f"{config_key}={claim!r} but {', '.join(active)} is on ({path})")
        elif fp4_active and fp4_format in _PRECISION_VALUES and claim != fp4_format:
            runs = "and the local spec runs mxfp4" if local_spec else f"with fp4_recipe={fp4_format!r}"
            problems.append(
                f"{config_key}={claim!r} but {', '.join(fp4_active)} is on {runs} "
                "(the lowest precision is that format)"
            )
        elif not active and claim == "fp8":
            problems.append(f"{config_key}={claim!r} but none of {', '.join(switches)} is on")
    return problems


def resolve_submission_claims(args, benchmark: str):
    """The claims the log of ``benchmark`` makes, or None for a benchmark without a compliance ruleset.

    None of the required keys has a default: a claim the config does not state is a claim the log must
    not make, because a default is how a wrong one gets submitted without anyone noticing.
    ``mlperf_submission_status`` is not required; the module config defaults it to ``onprem``, and an
    empty value is read as ``onprem`` here. Every missing or invalid key is reported at once, and every
    rank calls this, so no rank starts training while another is about to refuse.
    """
    if benchmark not in _COMPLIANCE_BENCHMARKS:
        return None

    missing, invalid = [], []

    def required(key):
        value = _text(getattr(args, key, None))
        if not value:
            missing.append(key)
        return value

    org = required("mlperf_submission_org")
    platform = required("mlperf_submission_platform")
    config_filename = required("mlperf_config_filename")

    division = required("mlperf_submission_division")
    if division and division not in _SUBMISSION_DIVISIONS:
        invalid.append(
            f"mlperf_submission_division={division!r} (closed only: the 6.1 open Flux ruleset requires "
            "averaged_validation_loss, which this logger does not write)"
        )

    # "onprem" is how the submission is hosted, not a measurement of this run; the other two values
    # are for cloud and research submissions.
    status = _text(getattr(args, "mlperf_submission_status", None)) or "onprem"
    if status not in _SUBMISSION_STATUSES:
        invalid.append(f"mlperf_submission_status={status!r} (one of: {', '.join(_SUBMISSION_STATUSES)})")

    cache_cleared = getattr(args, "mlperf_cache_cleared", None)
    if isinstance(cache_cleared, str) and cache_cleared.strip().lower() in ("true", "false"):
        cache_cleared = cache_cleared.strip().lower() == "true"
    if not isinstance(cache_cleared, bool):
        if _text(cache_cleared):
            invalid.append(f"mlperf_cache_cleared={cache_cleared!r} (true or false)")
        else:
            missing.append("mlperf_cache_cleared")

    # The result file is the artifact the checker reads. MLLOG_OUTPUT_FILE is the variable the native
    # Flux launcher (examples/mlperf/flux1) uses for it.
    output_file = _text(getattr(args, "mlperf_output_file", None)) or _text(
        os.environ.get("MLLOG_OUTPUT_FILE")
    )
    if not output_file:
        missing.append("mlperf_output_file (or the MLLOG_OUTPUT_FILE environment variable)")

    precisions = {}
    for mllog_key, config_key in _PRECISION_KEYS.items():
        value = required(config_key)
        if value and value not in _PRECISION_VALUES:
            invalid.append(f"{config_key}={value!r} (one of: {', '.join(sorted(_PRECISION_VALUES))})")
        precisions[mllog_key] = value
    invalid.extend(_precision_contradictions(args, precisions))

    # The log also states values it reads from the training keys: a key that is empty is not made up
    # (an evaluation frequency of 0, a clip norm of 1.0), and a warmup that lr_warmup_iters does not
    # hold would be logged as 0 steps.
    if not getattr(args, "eval_interval", None):
        missing.append("eval_interval")
    if getattr(args, "clip_grad", None) is None:
        missing.append("clip_grad")
    if getattr(args, "lr_warmup_fraction", None) or getattr(args, "lr_warmup_samples", 0):
        invalid.append(
            "lr_warmup_fraction / lr_warmup_samples (opt_learning_rate_warmup_steps is logged from "
            "lr_warmup_iters; state the warmup there)"
        )

    if missing or invalid:
        problems = []
        if missing:
            problems.append("missing: " + ", ".join(missing))
        if invalid:
            problems.append("invalid: " + "; ".join(invalid))
        raise RuntimeError(
            f"mlperf_mode with mlperf_benchmark={benchmark!r} logs claims the compliance checker judges "
            "(submitter, precision, configuration, how the run was started) and none has a default. "
            + ". ".join(problems)
            + "."
        )

    return SubmissionClaims(
        org=org,
        division=division,
        platform=platform,
        status=status,
        cache_cleared=cache_cleared,
        config_filename=config_filename,
        output_file=output_file,
        precisions=precisions,
    )


def mlperf_benchmark_name(args) -> str:
    """The benchmark a ``mlperf_mode`` run logs: ``mlperf_benchmark``, ``flux1`` when unset."""
    return str(getattr(args, "mlperf_benchmark", None) or "flux1")


def mlperf_logging_installed() -> bool:
    """Whether ``patch_mlperf_logging`` ran to its end: it sets the marker as its last step."""
    import megatron.training.training as megatron_training

    return bool(getattr(megatron_training, "_primus_mlperf_logging_installed", False))


def _mlperf_logging_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return args is not None and getattr(args, "mlperf_mode", False)


class ThroughputTimer:
    """Wall-clock throughput tracker with eval pause/resume."""

    def __init__(self, gbs: int):
        self.gbs = gbs
        self.training_start_time: float | None = None
        self.eval_cumulative_secs: float = 0.0
        self._eval_enter_time: float | None = None
        self.consumed_samples: int = 0

    def mark_training_start(self):
        if self.training_start_time is None:
            self.training_start_time = time.time()

    def update_samples(self, iteration: int):
        self.consumed_samples = iteration * self.gbs

    def pause_for_eval(self):
        self._eval_enter_time = time.time()

    def resume_after_eval(self):
        if self._eval_enter_time is not None:
            self.eval_cumulative_secs += time.time() - self._eval_enter_time
            self._eval_enter_time = None

    def compute_throughput(self):
        if self.training_start_time is None:
            return 0.0
        wall = time.time() - self.training_start_time
        training_secs = wall - self.eval_cumulative_secs
        if training_secs <= 0:
            return 0.0
        return self.consumed_samples / training_secs

    def compute_combined_throughput(self):
        if self.training_start_time is None:
            return 0.0
        wall = time.time() - self.training_start_time
        if wall <= 0:
            return 0.0
        return self.consumed_samples / wall


def _data_parallel_size(args) -> int:
    """Data-parallel ranks: ``args.data_parallel_size`` when Megatron set it, else the world size
    over TP x PP x CP (the module config, before Megatron's arguments exist)."""
    dp = getattr(args, "data_parallel_size", None)
    if dp:
        return int(dp)
    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    model = 1
    for key in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"):
        model *= int(getattr(args, key, 1) or 1)
    return max(world // model, 1)


class FluxMLPerfLogger:
    """MLPerf logger using mlperf_logging.mllog directly."""

    def __init__(
        self,
        global_batch_size: int,
        micro_batch_size: int,
        target_val_loss: float = 0.586,
        log_every_n_steps: int = 10,
        benchmark: str = "flux1",
        target_accuracy=None,
        claims: "SubmissionClaims | None" = None,
    ):
        from mlperf_logging import mllog

        self.claims = claims
        output_file = claims.output_file if claims is not None else os.environ.get("MLLOG_OUTPUT_FILE")
        if output_file and _is_rank_zero():
            # the MLPerf log file the recipes collect (stdout keeps the :::MLLOG lines too)
            os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
            mllog.config(filename=output_file, default_stack_offset=_MLLOG_STACK_OFFSET)
        self._mllogger = mllog.get_mllogger()
        self._constants = mllog.constants
        self.gbs = global_batch_size
        self.mbs = micro_batch_size
        self.target_val_loss = target_val_loss
        self.benchmark = benchmark
        self.target_accuracy = target_accuracy
        self.log_every_n_steps = log_every_n_steps
        self.timer = ThroughputTimer(global_batch_size)
        self._converged = False
        self._run_stopped = False

        self.profiler = os.getenv("PROFILER", "")
        self.profiler_warmup_steps = int(os.getenv("PROF_WARMUP_STEPS", "0"))
        self.profiler_active_steps = int(os.getenv("PROF_ACTIVE_STEPS", "0"))
        self.rpd = None
        self.rpd_running = False

        if self.profiler == "rpd":
            try:
                from rpdTracerControl import rpdTracerControl

                rpdTracerControl.setFilename("trace.rpd", append=True)
                self.rpd = rpdTracerControl()
                logger.info("RPD profiler initialized")
            except ImportError:
                logger.warning("rpdTracerControl not available")

    def _event(self, key, value=None, metadata=None):
        self._mllogger.event(key=key, value=value, metadata=metadata)

    def _start(self, key, value=None, metadata=None):
        self._mllogger.start(key=key, value=value, metadata=metadata)

    def _end(self, key, value=None, metadata=None):
        self._mllogger.end(key=key, value=value, metadata=metadata)

    def log_init(self, seed: int):
        if _is_rank_zero():
            claims = self.claims
            if claims is not None:
                # what the launcher did before the run; a run that did not clear the caches must not
                # claim a cold start
                self._event(key="cache_clear", value=claims.cache_cleared)
            self._start(key=self._constants.INIT_START)
            self._event(key=self._constants.SUBMISSION_BENCHMARK, value=self.benchmark)
            self._event(
                key=self._constants.SUBMISSION_ORG,
                value=claims.org if claims else os.environ.get("MLLOG_SUBMISSION_ORG", "AMD"),
            )
            self._event(
                key=self._constants.SUBMISSION_DIVISION,
                value=claims.division if claims else os.environ.get("MLLOG_SUBMISSION_DIVISION", "closed"),
            )
            self._event(
                key=self._constants.SUBMISSION_PLATFORM,
                value=claims.platform if claims else os.environ.get("MLLOG_SUBMISSION_PLATFORM", "MI355X"),
            )
            self._event(key=self._constants.SUBMISSION_STATUS, value=claims.status if claims else "onprem")
            self._event(
                key="target_accuracy",
                value=self.target_val_loss if self.target_accuracy is None else self.target_accuracy,
            )
            self._event(key=self._constants.SEED, value=seed)

    def log_hyperparams(self, args):
        if not _is_rank_zero():
            return
        self._event(key=self._constants.GLOBAL_BATCH_SIZE, value=self.gbs)
        if self.claims is not None:
            self._log_disclosures(args)
        # the training set's and the evaluation's sample counts (mlperf_train_samples /
        # mlperf_eval_samples; an iteration-based run has no train_samples)
        train_samples = getattr(args, "mlperf_train_samples", None) or getattr(args, "train_samples", None)
        self._event(
            key=self._constants.TRAIN_SAMPLES,
            value=int(train_samples) if train_samples else 1099776,
        )
        eval_samples = getattr(args, "mlperf_eval_samples", None) or getattr(args, "eval_samples", None)
        self._event(
            key=self._constants.EVAL_SAMPLES,
            value=int(eval_samples) if eval_samples else 29696,
        )
        if self.claims is not None:
            # how often evaluation runs, in samples (a literal: no mlperf_logging release has a constant)
            self._event(
                key="evaluation_frequency",
                value=int(args.eval_interval) * self.gbs,
            )
        gas = max(self.gbs // (self.mbs * _data_parallel_size(args)), 1)
        self._event(key=self._constants.GRADIENT_ACCUMULATION_STEPS, value=gas)
        self._event(key=self._constants.OPT_NAME, value="adamw")
        self._event(
            key=self._constants.OPT_BASE_LR,
            value=getattr(args, "lr", 2e-4),
        )
        self._event(
            key="opt_adamw_beta_1",
            value=getattr(args, "adam_beta1", 0.9),
        )
        self._event(
            key="opt_adamw_beta_2",
            value=getattr(args, "adam_beta2", 0.95),
        )
        self._event(
            key="opt_adamw_epsilon",
            value=getattr(args, "adam_eps", 1e-8),
        )
        self._event(
            key="opt_adamw_weight_decay",
            value=getattr(args, "weight_decay", 0.1),
        )
        if self.claims is not None:
            self._event(key="opt_learning_rate_warmup_steps", value=getattr(args, "lr_warmup_iters", 0))
            self._event(key="opt_gradient_clip_norm", value=args.clip_grad)

    def _log_disclosures(self, args):
        """The v6.1 disclosure keys: precision, parallelism, micro-batch size, configuration."""
        claims = self.claims
        for key, value in claims.precisions.items():
            self._event(key=key, value=value)
        for key, config_key in (
            ("tensor_parallelism", "tensor_model_parallel_size"),
            ("pipeline_parallelism", "pipeline_model_parallel_size"),
            ("context_parallelism", "context_parallel_size"),
            ("expert_parallelism", "expert_model_parallel_size"),
        ):
            self._event(key=key, value=int(getattr(args, config_key, 1) or 1))
        self._event(key="micro_batch_size", value=self.mbs)
        # names the configuration a reviewer has to be able to find in the submission's code
        self._event(key="config_filename", value=claims.config_filename)

    def log_init_stop_run_start(self):
        # the throughput clock starts with the run, on every rank (with pipeline parallelism rank 0,
        # which logs, never sees a loss: on_train_batch_end alone would never start it)
        self.timer.mark_training_start()
        if _is_rank_zero():
            self._end(key=self._constants.INIT_STOP)
            self._start(key=self._constants.RUN_START)
            self._start(key=self._constants.EPOCH_START, metadata={"epoch_num": 0})
            self.log_block_start(0)

    def log_block_start(self, global_step: int):
        # v6.1 keys block and evaluation records on samples_count; Flux is sample-based and has one epoch
        if _is_rank_zero():
            self._start(
                key=self._constants.BLOCK_START,
                metadata={"samples_count": global_step * self.gbs},
            )

    def on_train_batch_end(self, global_step: int, loss: float, lr: float):
        self.timer.mark_training_start()
        self.timer.update_samples(global_step)

        self._handle_profiler(global_step)

        if not _is_rank_zero():
            return
        if global_step % self.log_every_n_steps == 0:
            self._event(
                key="tracked_stats",
                value={"train_loss": loss},
                metadata={
                    "samples_count": global_step * self.gbs,
                    "lr": lr,
                    "step": global_step,
                },
            )

    def on_validation_start(self, global_step: int):
        self.timer.update_samples(global_step)
        self.timer.pause_for_eval()

        if _is_rank_zero():
            if global_step > 0:
                throughput = self.timer.compute_throughput()
                self._event(
                    key="throughput",
                    value=throughput,
                    metadata={
                        "samples_count": global_step * self.gbs,
                        "step": global_step,
                    },
                )
            self._end(
                key=self._constants.BLOCK_STOP,
                metadata={"samples_count": global_step * self.gbs},
            )
            self._start(
                key=self._constants.EVAL_START,
                metadata={"samples_count": global_step * self.gbs},
            )

    def on_validation_end(self, global_step: int, val_loss: float):
        self.timer.resume_after_eval()

        if _is_rank_zero():
            self._event(
                key=self._constants.EVAL_ACCURACY,
                value=val_loss,
                metadata={
                    "samples_count": global_step * self.gbs,
                    "step": global_step,
                },
            )
            self._end(key=self._constants.EVAL_STOP, metadata={"samples_count": global_step * self.gbs})
            combined_throughput = self.timer.compute_combined_throughput()
            self._event(
                key="combined_throughput",
                value=combined_throughput,
                metadata={
                    "samples_count": global_step * self.gbs,
                    "step": global_step,
                },
            )

    def _handle_profiler(self, global_step: int):
        if self.profiler != "rpd":
            return
        if self.rpd and not self.rpd_running and global_step >= self.profiler_warmup_steps:
            logger.info("Starting RPD profiler")
            self.rpd.start()
            self.rpd.rangePush("python", "Training", "")
            self.rpd_running = True
        if self.rpd_running and global_step > self.profiler_warmup_steps + self.profiler_active_steps:
            logger.info("Stopping RPD profiler")
            self.rpd.rangePop()
            self.rpd.stop()
            self.rpd = None
            self.rpd_running = False

    @property
    def converged(self):
        return self._converged

    @property
    def run_stopped(self):
        """Whether run_stop has been emitted, however the run ended.

        Distinct from ``converged``, which is only the success path. Anything
        guarding against records past the end of the run wants this one.
        """
        return self._run_stopped

    def log_run_stop(self, success: bool, global_step: int):
        # run_stop is EXACTLY_ONE: a converged run that also reaches the end-of-training path must not
        # emit a second, contradictory record
        if self._run_stopped:
            return
        self._run_stopped = True
        if success:
            self._converged = True
        if _is_rank_zero():
            status = "success" if success else "aborted"
            self._end(
                key=self._constants.RUN_STOP,
                value=status,
                metadata={
                    "samples_count": global_step * self.gbs,
                    "step": global_step,
                    "status": status,
                },
            )

    def teardown(self):
        if self.rpd_running and self.rpd:
            self.rpd.rangePop()
            self.rpd.stop()
            self.rpd = None
            self.rpd_running = False


def _extract_val_loss(loss_dict):
    """Extract scalar validation loss from captured total_loss_dict."""
    if not loss_dict or not isinstance(loss_dict, dict):
        return None
    for key in ("loss", "lm loss"):
        if key in loss_dict:
            val = loss_dict[key]
            return val.item() if hasattr(val, "item") else float(val)
    if loss_dict:
        val = next(iter(loss_dict.values()))
        return val.item() if hasattr(val, "item") else float(val)
    return None


@register_patch(
    "megatron.training.mlperf_logging",
    backend="megatron",
    phase="before_train",
    description="Install MLPerf logging wrappers for Flux training",
    condition=_mlperf_logging_enabled,
    priority=15,
)
def patch_mlperf_logging(ctx: PatchContext):
    """Install MLPerf logging: suppress Megatron output, wrap training_log and eval."""
    import megatron.training.training as megatron_training

    if getattr(megatron_training, "_primus_mlperf_logging_installed", False):
        return

    args = get_args(ctx)
    seed = getattr(args, "seed", 42)
    gbs = getattr(args, "global_batch_size", 512)
    mbs = getattr(args, "micro_batch_size", 64)
    target_val_loss = getattr(args, "target_val_loss", 0.586)
    log_interval = getattr(args, "log_interval", 10)
    target_accuracy = getattr(args, "mlperf_target_accuracy", None)
    target_accuracy = None if target_accuracy is None else float(target_accuracy)
    benchmark = mlperf_benchmark_name(args)
    # The loss is on rank 0, except that pipeline parallelism keeps it on the last stage: the progress
    # line is printed where the loss is, by the last rank in that case.
    pipeline_size = int(getattr(args, "pipeline_model_parallel_size", 1) or 1)

    # On every rank, before anything is logged: a run that cannot state its claims must not start
    # training on the ranks that happen not to log. The patch runner only logs a patch's exception, so
    # this keeps the log empty and validate_mlperf_mode (rocm_arg_validation), which runs in Megatron's
    # validate_args, is what stops the run.
    claims = resolve_submission_claims(args, benchmark)

    mlperf_logger = FluxMLPerfLogger(
        global_batch_size=gbs,
        micro_batch_size=mbs,
        target_val_loss=target_val_loss,
        log_every_n_steps=log_interval,
        benchmark=benchmark,
        target_accuracy=target_accuracy,
        claims=claims,
    )

    mlperf_logger.log_init(seed=seed)
    mlperf_logger.log_hyperparams(args)

    # Reachable from the after_train phase, which closes out a run that ends without converging.
    megatron_training._primus_mlperf_logger = mlperf_logger

    # --- Suppress Megatron's built-in logging ---
    megatron_training.print_rank_last = lambda *a, **k: None

    for writer_fn in ("get_tensorboard_writer", "get_wandb_writer"):
        if hasattr(megatron_training, writer_fn):
            setattr(megatron_training, writer_fn, lambda: None)

    # --- Wrap training_log ---
    _orig_training_log = megatron_training.training_log
    _first_training_log_call = [True]

    def _start_run():
        if _first_training_log_call[0]:
            _first_training_log_call[0] = False
            mlperf_logger.log_init_stop_run_start()

    # Runs at the first training_log call even when light_log_sync_events writes the call a step later.
    training_log_args.CALL_TIME_HOOKS.append(_start_run)

    def _mlperf_training_log(*args_tl, **kwargs_tl):
        _start_run()

        result = _orig_training_log(*args_tl, **kwargs_tl)

        try:
            loss_dict = args_tl[0] if len(args_tl) > 0 else kwargs_tl.get("loss_dict", {})
            learning_rate = args_tl[2] if len(args_tl) > 2 else kwargs_tl.get("learning_rate", 0.0)
            # Upstream Megatron: training_log(loss_dict, total_loss_dict, learning_rate, iteration, ...)
            iteration = args_tl[3] if len(args_tl) > 3 else kwargs_tl.get("iteration", 0)
            mlperf_logger.timer.update_samples(iteration)  # every rank, with or without a loss here

            if loss_dict:
                loss_val = next(iter(loss_dict.values()))
                # The loss is read only where it is logged (tracked_stats on rank 0, the progress line on
                # rank 0 or the last rank, every log_interval steps); reading it on every step and rank
                # would stall the host on a device sync each time.
                rank = int(os.environ.get("RANK", "0"))
                progress_rank = 0 if pipeline_size == 1 else _last_rank()
                log_step = iteration % log_interval == 0 and rank in (0, progress_rank)
                if log_step and hasattr(loss_val, "item"):
                    loss_val = loss_val.item()
                mlperf_logger.on_train_batch_end(iteration, loss_val, learning_rate)

                if log_step and rank == progress_rank:
                    lr_str = f"{learning_rate:.2e}" if learning_rate else "N/A"
                    sys.stdout.write(
                        f"step {iteration} | loss: {loss_val:.4f} | lr: {lr_str}"
                        f" | samples: {iteration * gbs}\n"
                    )
                    sys.stdout.flush()
        except Exception as e:
            logger.debug("MLPerf training_log hook: %s", e)

        return result

    _mlperf_training_log._primus_mlperf_logging_wrapper = True
    megatron_training.training_log = _mlperf_training_log

    # --- Wrap evaluate_and_print_results ---
    _orig_eval = megatron_training.evaluate_and_print_results
    _evaluated = set()
    # Megatron evaluates again after the loop when the last step was an eval step. Other
    # benchmarks skip those calls: one eval_accuracy per step, nothing after run_stop. Flux
    # keeps its behaviour (every call evaluates until run_stop); after run_stop the guard below
    # returns without evaluating, whatever the call site.
    _skip_repeats = mlperf_logger.benchmark != "flux1"

    def _mlperf_evaluate_and_print_results(*eval_args, **eval_kwargs):
        # evaluate_and_print_results(prefix, fwd, data, model, iteration[4], ...)
        iteration = eval_kwargs.get("iteration", eval_args[4] if len(eval_args) > 4 else 0)
        if _skip_repeats:
            if iteration in _evaluated or mlperf_logger.converged:
                return None
            _evaluated.add(iteration)

        # The run is over and run_stop is EXACTLY_ONE, so an evaluation reaching
        # here is outside the measured region and contributes nothing to the
        # submission. Clearing do_valid keeps pretrain's post-loop validation
        # from calling at all; this guard covers every other call after
        # run_stop (the test-set evaluation, an aborted run, a failed
        # clearing), so "no evaluation after run_stop" holds structurally
        # rather than by call ordering. Neither the evaluation nor its records
        # happen; Megatron's callers (train() in the loop, pretrain() after it)
        # ignore the return value.
        if mlperf_logger.run_stopped:
            log_rank_0(f"[MLPerf] run_stop already logged; skipping the evaluation at step {iteration}")
            return None

        mlperf_logger.on_validation_start(iteration)

        # Temporarily wrap whatever `evaluate` is at call time (e.g.
        # primus_evaluate installed by the evaluate patch) so we can
        # capture the total_loss_dict it returns.  This avoids relying
        # on a persistent hook that later patches can overwrite.
        _loss_capture = {}
        _current_eval = megatron_training.evaluate

        def _capture_wrapper(*a, **kw):
            res = _current_eval(*a, **kw)
            td = res[0] if isinstance(res, tuple) else res
            if isinstance(td, dict):
                _loss_capture.update(td)
            return res

        megatron_training.evaluate = _capture_wrapper
        try:
            import gc

            result = _orig_eval(*eval_args, **eval_kwargs)
            gc.collect()
        finally:
            megatron_training.evaluate = _current_eval

        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

        if target_accuracy is not None:
            # an accuracy target: the evaluation patch inside this wrapper set it, the same on
            # every rank (it reduces over the data-parallel group itself)
            from megatron.training import get_args as megatron_get_args

            accuracy = getattr(megatron_get_args(), "_eval_accuracy", None)
            if accuracy is None:
                raise RuntimeError(
                    "mlperf_target_accuracy is set but no evaluation patch set args._eval_accuracy "
                    "(image_qa: set sft_eval_generation: true)"
                )
            mlperf_logger.on_validation_end(iteration, float(accuracy))
            log_rank_0(
                f"[MLPerf] eval_accuracy at step {iteration}: {accuracy:.6f} (target: {target_accuracy:.6f})"
            )
            if accuracy >= target_accuracy:
                log_rank_0(
                    f"[MLPerf] Convergence reached! accuracy={accuracy:.6f} >= target={target_accuracy:.6f}"
                )
                mlperf_logger.log_run_stop(success=True, global_step=iteration)
                megatron_get_args().train_iters = iteration
            elif iteration >= int(megatron_get_args().train_iters):
                # the last step without the target: the run ends here
                log_rank_0(f"[MLPerf] train_iters reached without the target (accuracy={accuracy:.6f})")
                mlperf_logger.log_run_stop(success=False, global_step=iteration)
            else:
                mlperf_logger.log_block_start(iteration)
            return result

        # the image-QA eval's teacher-forced loss over its fixed rows when it ran (already the
        # same on every rank); else Megatron's validation loss
        from megatron.training import get_args as _margs

        tf_loss = getattr(_margs(), "_eval_val_loss", None)
        val_loss = tf_loss if tf_loss is not None else _extract_val_loss(_loss_capture)
        if val_loss is not None:
            # Megatron's `evaluate()` (training.py:3178-3180) divides the
            # per-rank accumulated loss locally and does NOT all-reduce
            # across the data-parallel group — the result is intended for
            # `print_rank_last` / TensorBoard which only read on a single
            # rank.  We must reduce here so every rank evaluates the same
            # global validation loss against `target_val_loss`; otherwise
            # ranks can disagree on the early-stop branch and the
            # divergent `args.train_iters` mutation below desyncs
            # collective ordering at the next training step, producing a
            # NCCL watchdog deadlock (observed on FLUX 12B MLPerf at
            # step 2560 when val_loss landed near target).
            import torch
            import torch.distributed as dist

            if dist.is_initialized() and tf_loss is None:
                try:
                    from megatron.core import parallel_state as mpu

                    dp_group = mpu.get_data_parallel_group()
                except Exception:
                    dp_group = None
                _vl = torch.tensor(val_loss, dtype=torch.float64, device="cuda")
                dist.all_reduce(_vl, op=dist.ReduceOp.AVG, group=dp_group)
                val_loss = _vl.item()

            mlperf_logger.on_validation_end(iteration, val_loss)
            log_rank_0(
                f"[MLPerf] Validation loss at step {iteration}: {val_loss:.6f} "
                f"(target: {target_val_loss:.6f})"
            )

            if val_loss <= target_val_loss:
                log_rank_0(
                    f"[MLPerf] Convergence reached! val_loss={val_loss:.6f} "
                    f"<= target={target_val_loss:.6f}"
                )
                mlperf_logger.log_run_stop(success=True, global_step=iteration)
                try:
                    from megatron.training import get_args as megatron_get_args

                    megatron_args = megatron_get_args()
                    megatron_args.train_iters = iteration
                    # Breaking the loop returns into pretrain(), which runs one
                    # more validation whenever do_valid is set. That evaluation
                    # is past run_stop, which is EXACTLY_ONE: one of the two early
                    # returns at the top of the wrapper would skip it, and clearing
                    # do_valid saves the call.
                    megatron_args.do_valid = False
                except Exception:
                    logger.warning("Could not set args.train_iters/do_valid for early stop")
            elif iteration >= int(_margs().train_iters):
                # the last step without the target: the run ends here, as in the accuracy branch, so
                # the log does not end on a block that is still open
                log_rank_0(f"[MLPerf] train_iters reached without the target (val_loss={val_loss:.6f})")
                mlperf_logger.log_run_stop(success=False, global_step=iteration)
            else:
                mlperf_logger.log_block_start(iteration)
        else:
            logger.warning("Could not extract validation loss from evaluate result")
            if iteration >= int(_margs().train_iters):
                mlperf_logger.log_run_stop(success=False, global_step=iteration)
            else:
                # Training carries on, so the block on_validation_start closed has to be reopened on
                # this path too, or the steps that follow run outside any block.
                mlperf_logger.log_block_start(iteration)

        return result

    _mlperf_evaluate_and_print_results._primus_mlperf_eval_wrapper = True
    megatron_training.evaluate_and_print_results = _mlperf_evaluate_and_print_results

    megatron_training._primus_mlperf_logging_installed = True

    log_rank_0(
        f"[Patch:mlperf_logging] Installed MLPerf logging (gbs={gbs}, "
        f"target_val_loss={target_val_loss}, target_accuracy={target_accuracy}, log_interval={log_interval})"
    )


@register_patch(
    "megatron.training.mlperf_run_stop",
    backend="megatron",
    phase="after_train",
    description="Close out a run that ended without reaching the quality target",
    condition=_mlperf_logging_enabled,
    priority=15,
)
def patch_mlperf_terminal_run_stop(ctx: PatchContext):
    """Emit run_stop for a run that exhausted its step budget.

    Convergence and the evaluation at the last step emit run_stop, so a run whose last step is not
    evaluated (validation off) would leave a log with run_start and no run_stop. The ruleset requires
    exactly one, and a run that missed the target is still evidence: it belongs in the comparison as a
    run that did not make it, not as an unparseable file. ``log_run_stop`` is once-only, so a run that
    already stopped falls through here. A run that raised, or that Megatron ends with sys.exit
    (exit_interval, exit_duration_in_mins, exit_signal_handler, phase_transition_iterations, the rerun
    state machine), never reaches this phase and so logs no run_stop.
    """
    import megatron.training.training as megatron_training

    mlperf_logger = getattr(megatron_training, "_primus_mlperf_logger", None)
    if mlperf_logger is None or mlperf_logger.run_stopped:
        return

    # The steps that ran: Megatron adds a step's samples as it completes, so the consumed samples over
    # the global batch size is the last step. args.curr_iteration is not: it is the 0-based index of
    # the step that was about to run, one short when the loop ends.
    consumed_samples = mlperf_logger.timer.consumed_samples
    try:
        from megatron.training import get_args as megatron_get_args

        consumed_samples = int(megatron_get_args().consumed_train_samples)
    except Exception:
        logger.warning(
            "Could not read consumed_train_samples for the terminal run_stop; using the logger's own count"
        )
    iteration = consumed_samples // mlperf_logger.gbs

    mlperf_logger.log_run_stop(success=False, global_step=iteration)
    log_rank_0(f"[Patch:mlperf_run_stop] Run ended without converging at iteration {iteration}")
