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
(sizing an evaluation in samples) and the validation worker count, because
worker count is what actually decides how many samples an evaluation reads.
Energon splits the *data* across ``dp_size * num_workers`` workers but splits
the *batch quota* across ``num_workers`` alone, and those two divisions only
agree when each worker's quota is a whole number of batches. When they disagree,
short-quota workers silently leave the tail of their slice unread and the
evaluation reports the count it intended rather than the count it achieved.
The quota is what the check below works from: each rank's evaluation reads
``eval_iters x microbatches per iteration`` batches, and ``val_num_workers``
must divide that.
"""

from typing import Optional

from primus.backends.megatron.training.eval_batch import (
    get_eval_global_batch_size,
    get_eval_num_microbatches,
)

__all__ = [
    "DEFAULT_VAL_NUM_WORKERS",
    "EvalCoverageError",
    "assert_eval_budget_samples_applied",
    "assert_mlperf_timestep_source",
    "assert_val_worker_divisibility",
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


def assert_val_worker_divisibility(args) -> None:
    """Fail loudly when a validation worker would get a partial microbatch quota.

    Each data-parallel rank reads ``eval_iters x microbatches per iteration``
    batches per evaluation, and Energon splits that quota across the rank's
    workers. Every worker reads what is left of its slice once its quota is
    spent, so coverage is exact only when each worker gets a whole number of
    microbatches, i.e. when::

        (eval_iters * get_eval_num_microbatches(args)) % max(1, val_num_workers) == 0

    ``get_eval_num_microbatches`` already divides out the data-parallel and the
    GTP weight-remat widths, so the quota is per rank whatever the layout. It
    reads ``data_parallel_size``, which Megatron sets while initialising process
    groups, so this runs where that is available (the dataloader provider), not
    in the ``build_args`` phase.

    The ``max(1, ...)`` mirrors Energon's own clamping, and is also what keeps
    this from dividing by zero at the default worker count of 0.
    """
    eval_iters = getattr(args, "eval_iters", 0) or 0
    microbatches = get_eval_num_microbatches(args)
    val_num_workers = get_val_num_workers(args)

    quota = eval_iters * microbatches
    remainder = quota % max(1, val_num_workers)
    if remainder == 0:
        return

    suggestions = [w for w in range(0, min(64, quota) + 1) if quota % max(1, w) == 0]
    raise EvalCoverageError(
        f"Validation would silently read fewer than {eval_iters * get_eval_global_batch_size(args)} "
        f"samples.\n"
        f"  eval_iters            = {eval_iters}\n"
        f"  microbatches per rank = {microbatches} per iteration\n"
        f"  batches per rank      = {quota}\n"
        f"  val_num_workers       = {val_num_workers}\n"
        f"Energon splits each rank's {quota} batches across its {val_num_workers} workers, which "
        f"is not a whole number of batches each ({remainder} over). Workers whose batch quota is "
        f"short leave the tail of their slice unread, so the reported sample count would exceed "
        f"the count actually evaluated.\n"
        f"Valid val_num_workers for this shape: {suggestions}"
    )


def assert_mlperf_timestep_source(args) -> None:
    """Refuse injected validation timesteps in an MLPerf run.

    ``resolve_validation_timesteps`` takes the dataset's ``timestep`` column
    whenever the batch carries one, so a split ingested with that column is
    evaluated correctly under either source setting. One combination is left
    unsafe: shards ingested without the column, read under
    ``eval_timestep_source='equidistant'``. There the positional fallback
    injects ``t = index % 8``, which does not reproduce the pairing of image
    to timestep the published split defines, and the run reports a val_loss
    indistinguishable in the logs from a correct one.

    The MLPerf recipes set ``dataset`` and close that cell for themselves, but
    ``trainer_base.yaml`` defaults to ``equidistant`` for the diffusion recipes
    that have no annotated split, so the protection would otherwise rest on
    every future submission recipe remembering to override it. A submission
    has no legitimate use for injected timesteps, so make the combination
    unreachable rather than merely avoidable.

    Runs with ``mlperf_mode`` off are left alone. Called where the validation
    loaders are built, ahead of the handler there that turns a construction
    failure into "evaluation disabled"; ``eval_timestep_source`` is also a
    Primus-only key, which reaches ``args`` only after the ``build_args`` phase
    has run, so a ``build_args`` patch could not read it.
    """
    if not getattr(args, "mlperf_mode", False):
        return

    # Imported here to keep this module free of the diffusion forward step, which
    # pulls in torch and the Flux model utilities; the evaluation budget is also
    # resolved from a build_args patch.
    from primus.backends.megatron.training.diffusion.forward_step import (
        DATASET_TIMESTEPS,
    )

    source = getattr(args, "eval_timestep_source", None)
    if source == DATASET_TIMESTEPS:
        return

    raise EvalCoverageError(
        f"mlperf_mode is set but eval_timestep_source is {source!r}, which lets "
        f"validation fall back to injecting t = index % 8 when the shards carry "
        f"no per-sample 'timestep' column. That reproduces neither the timesteps "
        f"nor the image-to-timestep pairing of the published val split, and it "
        f"fails silently: the loss it reports looks exactly like a correct one. "
        f"Set eval_timestep_source: {DATASET_TIMESTEPS} in the recipe, and point "
        f"the run at a val split ingested with the timestep column "
        f"(primus/configs/data/megatron/diffusion/preprocessing/mlperf_flux1_val.yaml) "
        f"so the requirement is met rather than merely asserted."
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
    if eval_budget_samples > 0 and covered == eval_budget_samples:
        return

    # The derivation says why it cannot be applied when the budget itself is the
    # problem (not positive, not whole global batches); name that. Only a budget
    # that derives cleanly leaves a patch that did not run as the cause.
    resolve_eval_iters(args)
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
    return derived
