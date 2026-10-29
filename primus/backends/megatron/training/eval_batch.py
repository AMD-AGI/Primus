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


def get_eval_micro_batch_size(args) -> int:
    """Microbatch size for evaluation; the training ``micro_batch_size`` unless overridden."""
    return getattr(args, "eval_micro_batch_size", None) or args.micro_batch_size


def get_eval_global_batch_size(args) -> int:
    """Samples per evaluation iteration; the training ``global_batch_size`` unless overridden."""
    return getattr(args, "eval_global_batch_size", None) or args.global_batch_size


def get_eval_num_microbatches(args) -> int:
    """Microbatches each data-parallel rank runs per evaluation iteration.

    As in Megatron's ``evaluate``: every GTP weight-remat peer reads its own
    microbatch, so that axis counts towards the sample breadth too.
    """
    micro_batch_size = get_eval_micro_batch_size(args)
    global_batch_size = get_eval_global_batch_size(args)
    gtp_size = getattr(args, "gtp_weight_remat_size", None) or 1
    breadth = micro_batch_size * args.data_parallel_size * gtp_size
    if global_batch_size % breadth != 0:
        raise ValueError(
            f"eval global batch size ({global_batch_size}) must be divisible by eval micro batch "
            f"size ({micro_batch_size}) x data-parallel size ({args.data_parallel_size}) x "
            f"gtp_weight_remat_size ({gtp_size})"
        )
    return global_batch_size // breadth
