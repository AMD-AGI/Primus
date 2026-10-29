###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
How many samples an evaluation reads, and checks that it reads them all.

The evaluation batch shape itself (``eval_global_batch_size``,
``eval_micro_batch_size`` and the microbatch count) comes from
``eval_batch``, shared by the dataloader providers and the evaluation loop.
This module adds what the shape alone does not settle: ``eval_budget_samples``
(sizing an evaluation in samples), the data-parallel width before Megatron
has computed it, and the validation worker count, because worker count is
what actually decides how many samples an evaluation reads. Energon splits
the *data* across ``dp_size * num_workers`` workers but splits the *batch
quota* across ``num_workers`` alone, and those two divisions only agree when
each worker's slice is a whole number of full batches. When they disagree,
short-quota workers silently leave the tail of their slice unread and the
evaluation reports the count it intended rather than the count it achieved.
"""

from typing import Optional

from primus.backends.megatron.training.eval_batch import (
    get_eval_global_batch_size,
    get_eval_micro_batch_size,
)

__all__ = [
    "DEFAULT_VAL_NUM_WORKERS",
    "EvalCoverageError",
    "assert_eval_budget_samples_applied",
    "assert_val_worker_divisibility",
    "get_data_parallel_size",
    "get_val_num_workers",
    "resolve_eval_iters",
]

# Energon clamps the worker count to at least one when sharding samples
# (sharder.py, ``max(1, worker_config.num_workers)``) and short-circuits the
# quota split entirely when ``num_workers <= 1`` (limit_dataset.py). At 0 or 1
# each rank therefore holds a single contiguous slice and takes the whole
# quota from it, so coverage is exact whenever the per-rank slice divides into
# whole microbatches. That makes 0 the only default that cannot silently
# under-read, which matters more for a metric that gates convergence than the
# speed of a loader that runs a few dozen times per job.
DEFAULT_VAL_NUM_WORKERS = 0


class EvalCoverageError(ValueError):
    """Raised when an evaluation would not measure what it reports."""


def get_data_parallel_size(args) -> int:
    """Data-parallel width, usable before Megatron has computed it.

    Megatron only sets ``data_parallel_size`` while initialising process
    groups, but the evaluation budget has to be resolved earlier than that --
    in the ``build_args`` phase, so the Energon provider and the evaluator
    both see the corrected ``eval_iters``. Reading the attribute directly
    there raises ``AttributeError``, which the patch runner logs and swallows,
    leaving ``eval_iters`` at 0; the job then runs to completion having
    evaluated nothing. So derive the value the same way Megatron does instead:
    ``world_size / (tp x pp x cp x gtp)``, where the GTP weight-remat axis is
    ``gtp_weight_remat_size`` once Megatron has resolved it, and before that
    ``tensor_parallel_num_weight_shards / tp``.
    """
    dp_size = getattr(args, "data_parallel_size", None)
    if dp_size:
        return dp_size

    # The argument builder fills world_size in from the launcher's environment, so it is
    # there by the build_args phase.
    world_size = getattr(args, "world_size", None)
    if not world_size:
        raise EvalCoverageError(
            "Cannot size the evaluation: neither data_parallel_size nor world_size is "
            "set on the arguments to derive it from."
        )

    divisor = _gtp_weight_remat_size(args)
    for name in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
    ):
        divisor *= getattr(args, name, 1) or 1

    if world_size % divisor != 0:
        raise EvalCoverageError(
            f"world_size ({world_size}) is not divisible by "
            f"tensor x pipeline x context parallel x gtp_weight_remat size ({divisor}), so "
            f"data_parallel_size cannot be derived."
        )
    return world_size // divisor


def _gtp_weight_remat_size(args) -> int:
    """The GTP weight-remat degree, as Megatron derives it in ``validate_args``."""
    gtp = getattr(args, "gtp_weight_remat_size", None)
    if gtp:
        return gtp
    shards = getattr(args, "tensor_parallel_num_weight_shards", None)
    if shards:
        return shards // (getattr(args, "tensor_model_parallel_size", 1) or 1)
    return 1


def get_val_num_workers(args) -> int:
    """Dataloader worker count to use for validation.

    Falls back to ``DEFAULT_VAL_NUM_WORKERS`` rather than to the training
    ``num_workers``: sharing the training value is exactly what produces the
    silent under-read this module exists to prevent.
    """
    val_num_workers = getattr(args, "val_num_workers", None)
    if val_num_workers is None:
        return DEFAULT_VAL_NUM_WORKERS
    if val_num_workers < 0:
        raise EvalCoverageError(f"val_num_workers must be >= 0, got {val_num_workers}.")
    return val_num_workers


def assert_val_worker_divisibility(args, eval_budget_samples: int) -> None:
    """Fail loudly when the configured shape cannot read every eval sample.

    Coverage is exact when each global worker's slice is a whole number of
    full microbatches, i.e. when::

        eval_budget_samples % (dp_size * max(1, val_num_workers) * micro_batch_size) == 0

    The ``max(1, ...)`` mirrors Energon's own clamping, and is also what keeps
    this from dividing by zero at the default worker count of 0.
    """
    dp_size = get_data_parallel_size(args)
    micro_batch_size = get_eval_micro_batch_size(args)
    val_num_workers = get_val_num_workers(args)

    divisor = dp_size * max(1, val_num_workers) * micro_batch_size
    remainder = eval_budget_samples % divisor
    if remainder == 0:
        return

    per_global_worker = eval_budget_samples // (dp_size * max(1, val_num_workers))
    suggestions = [
        w
        for w in range(0, min(64, eval_budget_samples) + 1)
        if eval_budget_samples % (dp_size * max(1, w) * micro_batch_size) == 0
    ]
    raise EvalCoverageError(
        f"Validation would silently read fewer than {eval_budget_samples} samples.\n"
        f"  eval_budget_samples = {eval_budget_samples}\n"
        f"  data_parallel_size  = {dp_size}\n"
        f"  micro_batch_size    = {micro_batch_size}\n"
        f"  val_num_workers     = {val_num_workers}\n"
        f"Energon shards samples across dp_size x max(1, val_num_workers) = "
        f"{dp_size * max(1, val_num_workers)} global workers, giving "
        f"{per_global_worker} samples each, which is not a whole number of "
        f"{micro_batch_size}-sample batches ({remainder} sample(s) over). Workers "
        f"whose batch quota is short leave the tail of their slice unread, so the "
        f"reported sample count would exceed the count actually evaluated.\n"
        f"Valid val_num_workers for this shape: {suggestions}"
    )


def assert_eval_budget_samples_applied(args) -> None:
    """Refuse to evaluate a different number of samples than ``eval_budget_samples`` asks for.

    ``eval_iters`` is derived from ``eval_budget_samples`` by a ``build_args`` patch,
    and the patch runner logs a failing patch and carries on. ``eval_iters``
    then keeps its configured value (32 from trainer_base.yaml, or 0) and the
    run evaluates some other number of samples, or none, while the recipe
    plainly asked for a specific count. Called where the evaluation is built,
    where an exception does stop the run.
    """
    eval_budget_samples = getattr(args, "eval_budget_samples", None)
    if eval_budget_samples is None:
        return
    eval_iters = getattr(args, "eval_iters", 0) or 0
    covered = eval_iters * get_eval_global_batch_size(args)
    if covered != eval_budget_samples:
        raise EvalCoverageError(
            f"eval_budget_samples={eval_budget_samples} is configured but eval_iters={eval_iters} x "
            f"eval_global_batch_size={get_eval_global_batch_size(args)} covers {covered}. "
            f"The megatron.args.eval_budget_samples patch that derives eval_iters did not take "
            f"effect; look for its failure in the build_args phase of the log."
        )


def resolve_eval_iters(args) -> Optional[int]:
    """Derive ``eval_iters`` from ``eval_budget_samples`` when the latter is set.

    ``eval_budget_samples`` says what the evaluation is meant to measure -- coverage
    of a dataset -- whereas ``eval_iters`` only means that at one particular
    global batch size. Returns the derived value, or None when ``eval_budget_samples``
    is unset and ``eval_iters`` should be left alone.
    """
    eval_budget_samples = getattr(args, "eval_budget_samples", None)
    if eval_budget_samples is None:
        return None

    if eval_budget_samples <= 0:
        raise EvalCoverageError(f"eval_budget_samples must be positive, got {eval_budget_samples}.")

    global_batch_size = get_eval_global_batch_size(args)
    if eval_budget_samples % global_batch_size != 0:
        raise EvalCoverageError(
            f"eval_budget_samples ({eval_budget_samples}) is not divisible by eval_global_batch_size "
            f"({global_batch_size}), so evaluation cannot cover it in whole global "
            f"batches. Either adjust eval_global_batch_size or accept a different "
            f"eval_budget_samples; {global_batch_size * (eval_budget_samples // global_batch_size)} "
            f"and {global_batch_size * (eval_budget_samples // global_batch_size + 1)} are "
            f"the nearest reachable counts."
        )

    derived = eval_budget_samples // global_batch_size

    # eval_budget_samples deliberately wins over eval_iters rather than conflicting
    # with it. There is no way to tell an eval_iters a recipe chose from one it
    # inherited: trainer_base.yaml always supplies a value, and Megatron's
    # parser defaults it besides, so treating a mismatch as an error would
    # reject every recipe that opts into eval_budget_samples at all.
    assert_val_worker_divisibility(args, eval_budget_samples)
    return derived
