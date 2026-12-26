###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_fp8_param_gather``: all-gather the expert weights as the FP8 bytes the kernels read.

Off by default; when the option is off nothing here is installed and training takes the
default path. See ``core/distributed/expert_fp8_gather.py`` for what it does and the five
conditions its bit identity rests on.

``expert_fp8_param_gather_check: N`` (tests only): for the first N steps whose expert gather is
the 8-bit one, the BFloat16 gather and the whole-tensor quantize also run, and the two caches
are compared byte for byte on every rank; a difference raises.

``expert_fp8_gather_release_u8`` (needs ``expert_fp8_param_gather``): free each expert bucket
group's uint8 buffer once the step's first micro-batch has built the group's caches from it, and
allocate it again before the next optimizer step's quantize; the arithmetic is unchanged.
"""

import os
import sys

from primus.core.patches import PatchContext, get_args, get_param, register_patch
from primus.core.utils.cuda_graph_scope import graphs_attention_only
from primus.core.utils.module_utils import error_rank_0, log_rank_0

_PATCH_KEY = "megatron.ddp.expert_fp8_param_gather"
_IMPL = "primus.backends.megatron.core.distributed.expert_fp8_gather"
_OPTIONS = ("expert_fp8_param_gather", "expert_fp8_param_gather_check", "expert_fp8_gather_release_u8")


def _installed_and_on() -> bool:
    impl = sys.modules.get(_IMPL)
    return impl is not None and bool(impl.STATE.enabled)


def _needs_patch(ctx: PatchContext) -> bool:
    """Run when the option, its check option or its release option is set (the side options
    without the option are refused, not ignored), or when an earlier training of this process
    left the 8-bit gather on (it is then switched off)."""
    return any(get_param(ctx, name, None) for name in _OPTIONS) or _installed_and_on()


def validate_expert_fp8_gather(args):
    """Refuse configurations in which something else reads the whole BFloat16 expert weights
    during training, or in which the gather is not Megatron's native bucket-group gather."""
    if type(getattr(args, "expert_fp8_gather_release_u8", False)) is not bool:
        raise ValueError("expert_fp8_gather_release_u8 must be true or false.")
    if not getattr(args, "expert_fp8_param_gather", False):
        if getattr(args, "expert_fp8_param_gather_check", 0):
            raise ValueError("expert_fp8_param_gather_check needs expert_fp8_param_gather.")
        if getattr(args, "expert_fp8_gather_release_u8", False):
            raise ValueError("expert_fp8_gather_release_u8 needs expert_fp8_param_gather.")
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
                not graphs_attention_only(args),
                "no CUDA graphs, or local graphs of attention only (the expert path's cache code runs eagerly)",
            ),
            (
                getattr(args, "first_last_layers_bf16", False),
                "no first_last_layers_bf16 (an expert layer run in BFloat16 reads the whole BFloat16 weights)",
            ),
            (
                # nccl, disabled or unset select the native all-gather; rccl_sdma is the copy engine
                os.getenv("MEGATRON_PARAM_GATHER_BACKEND", "").strip().lower() == "rccl_sdma"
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
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    # After megatron.ddp.post_param_sync_fast_path and the other DDP patches (default 50):
    # this one wraps whatever start_param_sync / _post_param_sync is installed then.
    priority=90,
    condition=_needs_patch,
    description="All-gather expert weights as FP8 bytes quantized per shard with the group's maximum",
)
def patch_expert_fp8_gather(ctx: PatchContext):
    # ``run_patches`` logs an exception raised by a patch and goes on (the runtime calls it
    # without stop_on_error), so a refused configuration would train anyway, without the option
    # or with what an earlier training of this process left installed. A refusal must stop the
    # run: like mla_rope_qk_norm_patches and qk_clip_hybrid_patches, escalate to ``SystemExit``,
    # a ``BaseException`` that ``run_patches`` does not catch. The same validation also runs
    # from ``validate_args_on_rocm``, where an exception propagates by itself.
    try:
        _install_expert_fp8_gather(ctx)
    except Exception as exc:
        if _IMPL in sys.modules:
            sys.modules[_IMPL].STATE.reset(enabled=False)
        error_rank_0(f"[Patch:{_PATCH_KEY}] FATAL: {exc}")
        raise SystemExit(f"[{_PATCH_KEY}] {exc}") from exc


def _install_expert_fp8_gather(ctx: PatchContext):
    args = get_args(ctx)
    # Always, before anything else: also on a second training in one process, and for the check
    # or the release option set without the option.
    validate_expert_fp8_gather(args)
    if not getattr(args, "expert_fp8_param_gather", False):
        # Off in this training but installed by an earlier one of this process: the wrappers
        # stay and pass straight through.
        if _IMPL in sys.modules:
            sys.modules[_IMPL].STATE.reset(enabled=False)
        return

    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    from primus.backends.megatron.core.distributed import expert_fp8_gather as impl
    from primus.backends.megatron.core.extensions import primus_turbo as ext

    if ext.PrimusTurboQuantizedTensor is None:
        raise ValueError("expert_fp8_param_gather requires a Primus-Turbo build with QuantizedTensor.")

    # A new training starts clean: no bucket group or module of an earlier model.
    impl.STATE.reset(
        enabled=True,
        check_steps=int(get_param(ctx, "expert_fp8_param_gather_check", 0) or 0),
        release_u8=bool(get_param(ctx, "expert_fp8_gather_release_u8", False)),
    )
    group_cls = pgb._ParamAndGradBucketGroup
    if not getattr(group_cls.start_param_sync, "_primus_expert_fp8_gather", False):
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
    log_rank_0(
        f"Enabled expert FP8 parameter gather: self-check steps={impl.STATE.check_steps} "
        f"release_u8={impl.STATE.release_u8}"
    )
