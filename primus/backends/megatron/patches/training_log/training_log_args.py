###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Bind the arguments of a ``megatron.training.training.training_log`` call by name.

``train()`` passes most of ``training_log``'s arguments positionally, and the Primus wrappers around it take
``*args, **kwargs``, so a wrapper that needs one argument (``iteration``, ``loss_dict``, ...) binds the call
against this signature. ``tests/unit_tests/backends/megatron/test_light_log_sync_patches.py`` checks that it
matches Megatron's.
"""

import inspect

# Zero-argument callables that must run when train() calls training_log, even when light_log_sync_events
# writes the call one step later (e.g. MLPerf's INIT_STOP / RUN_START, which open the timed region). A wrapper
# that registers one also calls it itself; the hook must be idempotent.
CALL_TIME_HOOKS = []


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
    """Megatron's ``training_log`` signature (core_v0.19)."""


TRAINING_LOG_SIGNATURE = inspect.signature(_training_log_signature)


def bind_training_log_args(args, kwargs):
    """``inspect.BoundArguments`` for a training_log call, or None if the call does not fit the signature."""
    try:
        bound = TRAINING_LOG_SIGNATURE.bind(*args, **kwargs)
    except TypeError:
        return None
    if not isinstance(bound.arguments.get("iteration"), int):
        return None
    return bound
