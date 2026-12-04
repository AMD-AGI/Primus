###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_fp8_param_gather``: all-gather the expert weights as the FP8 bytes the kernels read.

Off by default; when the option is off nothing here is installed and training
takes today's path. See ``core/distributed/expert_fp8_gather.py`` for what it does and the
five conditions its bit identity rests on.

``expert_fp8_param_gather_check: N`` (tests only): for the first N optimizer steps the
BFloat16 gather and today's quantize also run, and the two caches are compared byte for byte
on every rank; a difference raises.
"""

import os

from primus.core.patches import PatchContext, get_param, register_patch
from primus.core.utils.module_utils import log_rank_0


def validate_expert_fp8_gather(args):
    """Refuse configurations in which something else reads the whole BFloat16 expert weights
    during training, or in which the gather is not Megatron's native bucket-group gather."""
    if not getattr(args, "expert_fp8_param_gather", False):
        if getattr(args, "expert_fp8_param_gather_check", 0):
            raise ValueError("expert_fp8_param_gather_check needs expert_fp8_param_gather.")
        return
    recipe = getattr(args, "fp8_recipe", None)
    problems = [
        text
        for bad, text in (
            (not getattr(args, "num_experts", None), "a model with experts"),
            (not getattr(args, "use_distributed_optimizer", False), "the distributed optimizer"),
            (not getattr(args, "overlap_param_gather", False), "overlap_param_gather"),
            (
                getattr(args, "overlap_param_gather_with_optimizer_step", False),
                "no overlap_param_gather_with_optimizer_step",
            ),
            (getattr(args, "num_distributed_optimizer_instances", 1) != 1, "one optimizer instance"),
            (
                any(
                    getattr(args, name, False)
                    for name in (
                        "use_megatron_fsdp",
                        "use_torch_fsdp2",
                        "fp8_param_gather",
                        "fp4_param_gather",
                    )
                ),
                "no FSDP and no Transformer Engine fp8/fp4 parameter gather",
            ),
            (
                getattr(args, "use_precision_aware_optimizer", False),
                "no precision-aware optimizer (its copy-back was not read)",
            ),
            (
                not (
                    getattr(args, "enable_primus_turbo", False)
                    and getattr(args, "use_turbo_grouped_gemm", False)
                ),
                "Primus-Turbo grouped expert weights",
            ),
            (
                getattr(args, "fp8", None) is None or getattr(recipe, "value", recipe) != "tensorwise",
                "tensorwise FP8",
            ),
            (
                getattr(args, "log_params_norm", False),
                "no log_params_norm (it reads parameters between forced gathers)",
            ),
            (getattr(args, "weight_deosc", False), "no weight_deosc (it reads the weights and the cache)"),
            (getattr(args, "pp_warmup", False), "no pp_warmup (it runs forwards outside the step)"),
            (
                os.getenv("MEGATRON_PARAM_GATHER_BACKEND", "").strip() != ""
                or os.getenv("ENABLE_SDMA_ALLGATHER", "0") == "1",
                "the native all-gather (no copy-engine parameter gather backend)",
            ),
        )
        if bad
    ]
    if problems:
        raise ValueError("expert_fp8_param_gather requires: " + "; ".join(problems) + ".")
    check = getattr(args, "expert_fp8_param_gather_check", 0)
    if type(check) is not int or check < 0:
        raise ValueError("expert_fp8_param_gather_check must be a non-negative integer.")


@register_patch(
    "megatron.ddp.expert_fp8_param_gather",
    backend="megatron",
    phase="before_train",
    # After megatron.ddp.post_param_sync_fast_path and the other DDP patches (default 50):
    # this one wraps whatever start_param_sync / _post_param_sync is installed then.
    priority=90,
    condition=lambda ctx: bool(get_param(ctx, "expert_fp8_param_gather", False)),
    description="All-gather expert weights as FP8 bytes quantized per shard with the group's maximum",
)
def patch_expert_fp8_gather(ctx: PatchContext):
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    from primus.backends.megatron.core.distributed import expert_fp8_gather as impl
    from primus.backends.megatron.core.extensions import primus_turbo as ext

    group_cls = pgb._ParamAndGradBucketGroup
    if getattr(group_cls.start_param_sync, "_primus_expert_fp8_gather", False):
        return
    args = _args_of(ctx)
    validate_expert_fp8_gather(args)
    if ext.PrimusTurboQuantizedTensor is None:
        raise ValueError("expert_fp8_param_gather requires a Primus-Turbo build with QuantizedTensor.")

    impl.STATE.enabled = True
    impl.STATE.check_steps = int(get_param(ctx, "expert_fp8_param_gather_check", 0) or 0)

    group_cls.start_param_sync = impl.make_start_param_sync(group_cls.start_param_sync)
    group_cls._post_param_sync = impl.make_post_param_sync(group_cls._post_param_sync)
    DistributedOptimizer.step_with_ready_grads = impl.make_step_with_ready_grads(
        DistributedOptimizer.step_with_ready_grads
    )
    ext.PrimusTurboGroupedLinear.prepare_weights = impl.make_prepare_weights(
        ext.PrimusTurboGroupedLinear.prepare_weights
    )
    ext._maybe_create_quantized_weight_buffers = impl.make_create_quantized_weight_buffers(
        ext._maybe_create_quantized_weight_buffers, ext
    )
    log_rank_0("Enabled expert FP8 parameter gather: " f"self-check steps={impl.STATE.check_steps}")


def _args_of(ctx: PatchContext):
    from primus.core.patches import get_args

    return get_args(ctx)
