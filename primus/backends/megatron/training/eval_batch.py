###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The batch shape evaluation runs at.

Megatron's ``eval_global_batch_size`` and ``eval_micro_batch_size`` let
evaluation use a different batch shape from training: a validation split the
training global batch does not divide can still be read exactly, and a
forward-only pass can afford a wider microbatch. Both default to the training
values. Every Primus path that sizes or reads the validation set takes the
shape from here, so the loader and the evaluation loop agree on it.
"""

from contextlib import contextmanager


def get_eval_micro_batch_size(args) -> int:
    """Microbatch size for evaluation; the training ``micro_batch_size`` unless overridden."""
    size = getattr(args, "eval_micro_batch_size", None)
    return args.micro_batch_size if size is None else size


def get_eval_global_batch_size(args) -> int:
    """Samples per evaluation iteration; the training ``global_batch_size`` unless overridden."""
    size = getattr(args, "eval_global_batch_size", None)
    return args.global_batch_size if size is None else size


def get_eval_num_microbatches(args) -> int:
    """Microbatches each data-parallel rank runs per evaluation iteration.

    As Megatron's ``evaluate``: the global batch floor-divides by the microbatch
    size x data-parallel size x GTP weight-remat size (every GTP peer reads its
    own microbatch). Megatron checks divisibility at startup.
    """
    gtp_size = getattr(args, "gtp_weight_remat_size", None) or 1
    breadth = get_eval_micro_batch_size(args) * args.data_parallel_size * gtp_size
    return get_eval_global_batch_size(args) // breadth


@contextmanager
def eval_micro_batch_size_scope(args):
    """Run the body with ``args.micro_batch_size`` set to the evaluation microbatch size.

    Megatron's ``pretrain_gpt.get_batch`` passes ``args.micro_batch_size`` to
    ``get_batch_on_this_tp_rank``: tensor-parallel ranks other than 0 size their
    receive buffers from it, while rank 0 broadcasts tensors of the size the data
    iterator yields. When evaluation uses its own microbatch size the two must agree,
    or the broadcast hangs. The training value is restored on exit, including on error.
    No-op when ``eval_micro_batch_size`` is unset or equals the training value.
    """
    training_size = args.micro_batch_size
    args.micro_batch_size = get_eval_micro_batch_size(args)
    try:
        yield
    finally:
        args.micro_batch_size = training_size
