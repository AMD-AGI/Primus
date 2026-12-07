###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Reset Megatron's logging window after a first iteration that is also a log step.

Megatron's ``training_log`` prints the first iteration of every run (fresh or
resumed) but does not reset its accumulators then (``should_reset = not
is_first_iteration``): the loss sums in ``total_loss_dict``, the iteration
counters and the ``interval-time`` timer keep running, so that the first
regular log line still covers a full ``log_interval``.

When the first iteration is itself a regular log step (always the case with
``log_interval: 1``, Primus's default) the next line averages two iterations:
the logged loss and time of the second iteration of every run are the mean of
iterations 1 and 2 -- and after a resume from iteration N, of N+1 and N+2 --
even though training itself is unaffected.

This patch passes ``is_first_iteration=False`` to ``training_log`` when the
first iteration falls on a log step, so it is treated as the regular log step
it is. The only other use of the flag in ``training_log`` is to skip the
TensorBoard / WandB ``iteration-time`` scalar on the first iteration: that
value includes start-up (compilation, allocator warm-up), so writing it would
put a spike at the start of every dashboard. The patch keeps that skip: for
the call it changes, the writers ``training_log`` fetches drop the
``iteration-time`` scalar and pass everything else through. First iterations
that are not log steps keep Megatron's behaviour.
"""

import contextlib
import inspect

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.training.training_log_first_iteration_reset"


def _training_log_signature(
    loss_dict,
    total_loss_dict,
    learning_rate,
    iteration,
    loss_scale,
    report_memory_flag,
    skipped_iter,
    grad_norm,
    params_norm,
    num_zeros_in_grad,
    max_attention_logit,
    pg_collection=None,
    is_first_iteration=False,
    seqlen_squared_sum_in_batch=None,
    total_real_tokens_in_batch=None,
):
    """Megatron's ``training_log`` signature (core_v0.19); a test pins it against the Megatron source."""


_TRAINING_LOG_SIGNATURE = inspect.signature(_training_log_signature)


def _bind_training_log_args(args, kwargs):
    """``inspect.BoundArguments`` for a training_log call, or None if the call does not fit the signature."""
    try:
        bound = _TRAINING_LOG_SIGNATURE.bind(*args, **kwargs)
    except TypeError:
        return None
    if not isinstance(bound.arguments.get("iteration"), int):
        return None
    return bound


# The scalar Megatron skips on the first iteration (it includes start-up time).
_FIRST_ITERATION_SKIPPED_SCALAR = "iteration-time"


class _TensorBoardWithoutIterationTime:
    """A TensorBoard writer that drops the ``iteration-time`` scalar and passes everything else through."""

    def __init__(self, writer):
        self._writer = writer

    def add_scalar(self, tag, *args, **kwargs):
        if tag != _FIRST_ITERATION_SKIPPED_SCALAR:
            return self._writer.add_scalar(tag, *args, **kwargs)
        return None

    def __getattr__(self, name):
        return getattr(self._writer, name)


class _WandbWithoutIterationTime:
    """A WandB writer that drops the ``iteration-time`` key from ``log`` and passes everything else through."""

    def __init__(self, writer):
        self._writer = writer

    def log(self, data, *args, **kwargs):
        if isinstance(data, dict) and _FIRST_ITERATION_SKIPPED_SCALAR in data:
            data = {k: v for k, v in data.items() if k != _FIRST_ITERATION_SKIPPED_SCALAR}
            if not data:
                return None
        return self._writer.log(data, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._writer, name)


@contextlib.contextmanager
def _without_iteration_time(module):
    """While active, ``module``'s ``get_tensorboard_writer`` / ``get_wandb_writer`` return writers that drop
    the ``iteration-time`` scalar, as Megatron does on the first iteration."""
    saved = {}
    for name, proxy in (
        ("get_tensorboard_writer", _TensorBoardWithoutIterationTime),
        ("get_wandb_writer", _WandbWithoutIterationTime),
    ):
        getter = getattr(module, name, None)
        if getter is None:
            continue
        saved[name] = getter

        def filtered(getter=getter, proxy=proxy):
            writer = getter()
            return None if writer is None else proxy(writer)

        setattr(module, name, filtered)
    try:
        yield
    finally:
        for name, getter in saved.items():
            setattr(module, name, getter)


def wrap_training_log(training_log, get_megatron_args, writer_module=None):
    """Return ``training_log`` with the first-iteration reset applied.

    ``writer_module``: the module whose ``get_tensorboard_writer`` / ``get_wandb_writer`` ``training_log``
    calls (``megatron.training.training``). For a first iteration the wrapper turns into a regular log step,
    those writers drop the ``iteration-time`` scalar, so the start-up time stays off the dashboards.
    """

    def primus_training_log(*args, **kwargs):
        # Another wrapper may replay the call with every parameter positional (``BoundArguments.args``), so
        # read and set ``is_first_iteration`` by name, not through ``kwargs``.
        bound = _bind_training_log_args(args, kwargs)
        if bound is not None and bound.arguments.get("is_first_iteration", False):
            iteration = bound.arguments["iteration"]
            log_interval = getattr(get_megatron_args(), "log_interval", None)
            if log_interval and iteration % log_interval == 0:
                bound.arguments["is_first_iteration"] = False
                if writer_module is None:
                    return training_log(*bound.args, **bound.kwargs)
                with _without_iteration_time(writer_module):
                    return training_log(*bound.args, **bound.kwargs)
        return training_log(*args, **kwargs)

    return primus_training_log


@register_patch(
    "megatron.training_log.first_iteration_reset",
    backend="megatron",
    phase="before_train",
    description=(
        "Reset training_log's loss / timer window when the first iteration of a run is a log step, "
        "so the second logged iteration is not averaged with the first (the first iteration's "
        "iteration-time scalar stays off TensorBoard / WandB, as in Megatron)"
    ),
)
def patch_training_log_first_iteration_reset(ctx: PatchContext):
    try:
        import megatron.training.training as megatron_training  # type: ignore
    except ImportError as e:
        log_rank_0(f"[Patch:megatron.training_log.first_iteration_reset][SKIP] Import failed: {e}")
        return

    from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched

    if is_patched(megatron_training, _PATCH_KEY):
        return
    megatron_training.training_log = wrap_training_log(
        megatron_training.training_log, megatron_training.get_args, megatron_training
    )
    mark_patched(megatron_training, _PATCH_KEY)
    log_rank_0(
        "[Patch:megatron.training_log.first_iteration_reset] training_log resets its window "
        "when the first iteration is a log step (its iteration-time scalar is still not written)"
    )
