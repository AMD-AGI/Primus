###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ROCm-specific Megatron argument validation.

``validate_args_on_rocm`` is invoked by the ``megatron.validate_args`` patch
after Megatron's own ``validate_args`` runs. It enforces ROCm/Primus-Turbo
constraints (deterministic-mode env vars, Turbo FP8/FP4 recipes, sync-free MoE
auto-config, DeepEP restrictions, ...).
"""

import importlib.util
import os
import sys

import torch

from primus.core.utils import logger
from primus.core.utils.module_utils import warning_rank_0

# Environment variables read by the PyTorch caching allocator.
ALLOC_CONF_ENVS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")


def is_last_rank():
    return torch.distributed.get_rank() == (torch.distributed.get_world_size() - 1)


def print_rank_last(msg):
    """If distributed is initialized, print only on last rank."""
    log_func = logger.info_with_caller

    caller_frame = sys._getframe(1)
    function_name = caller_frame.f_code.co_name
    module_name = caller_frame.f_globals["__name__"].split(".")[-1]
    line = caller_frame.f_lineno

    if torch.distributed.is_initialized():
        if is_last_rank():
            log_func(msg, module_name, function_name, line)
    else:
        log_func(msg, module_name, function_name, line)


def _get_sync_free_moe_options(args) -> dict:
    stage = args.turbo_sync_free_moe_stage

    if stage > 3 or stage < 0:
        raise ValueError("turbo_sync_free_moe_stage only support [0-3]")

    sync_free_moe = {
        1: {
            "moe_use_fused_router_with_aux_score": True,
            "moe_permute_fusion": True,
            "moe_router_padding_for_quantization": True if args.fp8 or args.fp4 else False,
        },
        2: {
            "moe_use_fused_router_with_aux_score": True,
            "use_turbo_deepep": True,
            "moe_permute_fusion": True,
            "use_turbo_grouped_gemm": True,
            "moe_router_padding_for_quantization": True if args.fp8 or args.fp4 else False,
        },
        3: {
            "moe_use_fused_router_with_aux_score": True,
            "use_turbo_deepep": True,
            "moe_permute_fusion": True,
            "use_turbo_grouped_gemm": True,
            "moe_router_padding_for_quantization": True if args.fp8 or args.fp4 else False,
            "use_turbo_fused_act_with_probs": True,
        },
    }

    return sync_free_moe[stage]


# FSDP2 custom optimizer selection flags. Each one monkeypatches
# get_megatron_optimizer at the same priority (50), so at most one may be set.
_FSDP2_OPTIMIZER_FLAGS = (
    "use_fsdp2_fp32_param_optimizer",
    "use_fsdp2_bf16_master_weight_optimizer",
)


def validate_fsdp2_optimizer_exclusivity(args) -> None:
    """Ensure at most one FSDP2 custom optimizer flag is enabled.

    Enabling more than one would silently let whichever optimizer patch applies
    last win the monkeypatch, so raise ValueError to fail loudly at
    arg-validation time (before training starts).
    """
    enabled = [flag for flag in _FSDP2_OPTIMIZER_FLAGS if getattr(args, flag, False)]
    if len(enabled) > 1:
        raise ValueError(
            "Conflicting FSDP2 optimizer selection: at most one of "
            f"{list(_FSDP2_OPTIMIZER_FLAGS)} may be enabled, but got {enabled}. "
            "Enable exactly one."
        )


def validate_cross_entropy_exclusivity(args) -> None:
    """Reject Turbo cross entropy together with the deferred TE cross entropy.

    Both replace Megatron's ``te_parallel_cross_entropy``, and patch failures are only
    logged, so the check has to stop the run here rather than in either patch.
    """
    if getattr(args, "deferred_cross_entropy", False) and getattr(args, "use_turbo_cross_entropy", False):
        raise ValueError(
            "deferred_cross_entropy and use_turbo_cross_entropy are mutually exclusive; enable at most one."
        )


def validate_turbo_grouped_gemm_without_padding(args) -> None:
    """Validate the no-padding PrimusTurbo grouped-GEMM path."""
    option = "turbo_grouped_gemm_without_padding"
    if not getattr(args, option, False):
        return
    if not getattr(args, "enable_primus_turbo", False) or not getattr(args, "use_turbo_grouped_gemm", False):
        raise ValueError(f"{option}=True requires enable_primus_turbo=True and use_turbo_grouped_gemm=True.")
    if getattr(args, "moe_router_padding_for_quantization", False):
        raise ValueError(f"{option}=True requires moe_router_padding_for_quantization=False.")


def validate_eval_micro_batch_size(args) -> None:
    """Reject an evaluation microbatch size that init-time buffers cannot follow.

    Evaluation swaps ``args.micro_batch_size`` to ``eval_micro_batch_size`` (so the
    tensor-parallel batch broadcast agrees), but buffers sized from the training
    microbatch at init are not rebuilt: Turbo sync-free MoE stages 2 and 3, TP
    communication overlap and per-layer CUDA graphs.
    """
    eval_size = getattr(args, "eval_micro_batch_size", None)
    if eval_size is None or eval_size == args.micro_batch_size:
        return
    conflicts = []
    if (getattr(args, "turbo_sync_free_moe_stage", 0) or 0) >= 2:
        conflicts.append("turbo_sync_free_moe_stage >= 2")
    if getattr(args, "tp_comm_overlap", False):
        conflicts.append("tp_comm_overlap=True")
    if getattr(args, "cuda_graph_impl", "none") in ("local", "transformer_engine"):
        conflicts.append(f"cuda_graph_impl={args.cuda_graph_impl}")
    if conflicts:
        raise ValueError(
            f"eval_micro_batch_size={eval_size} differs from micro_batch_size={args.micro_batch_size}, "
            f"which is incompatible with {', '.join(conflicts)}: their buffers are sized from the "
            "training microbatch at init. Set eval_micro_batch_size to null (or equal to "
            "micro_batch_size), or turn the option off."
        )


def _primus_turbo_installed() -> bool:
    return importlib.util.find_spec("primus_turbo") is not None


def _has_moe_layers(args) -> bool:
    if not getattr(args, "num_experts", None):
        return False
    # Pattern strings are already lists here: the build_args moe_layer_freq patch evaluates them.
    freq = getattr(args, "moe_layer_freq", 1)
    if isinstance(freq, int):
        return freq > 0
    return any(freq)


def validate_turbo_grouped_gemm_with_muon(args) -> None:
    """Muon orthogonalizes only 2-D weights and hands the rest to its scalar optimizer.

    PrimusTurboGroupedLinear trains each expert linear as one 3-D ``weights`` tensor, so
    under Muon every routed expert would silently train with Adam (and ``dist_muon``
    rejects the resulting expert-parallel Adam groups).
    """
    optimizer = str(getattr(args, "optimizer", ""))
    if "muon" not in optimizer:
        return
    turbo_grouped_experts = (
        getattr(args, "enable_primus_turbo", False)
        and getattr(args, "use_turbo_grouped_gemm", False)
        and getattr(args, "moe_grouped_gemm", False)
        and _has_moe_layers(args)
        # Without primus_turbo, the spec provider patch is skipped and the experts are TE's.
        and _primus_turbo_installed()
    )
    if turbo_grouped_experts:
        advice = "Set use_turbo_grouped_gemm=false"
        if (getattr(args, "turbo_sync_free_moe_stage", 0) or 0) >= 2:
            advice += " and turbo_sync_free_moe_stage below 2 (stages 2 and 3 require Turbo grouped GEMM)"
        raise ValueError(
            f"optimizer={optimizer} is incompatible with use_turbo_grouped_gemm=True: Turbo's stacked "
            "3-D expert weights are not orthogonalized by Muon and would train with "
            f"{getattr(args, 'muon_scalar_optimizer', 'adam')} instead. {advice}."
        )


def validate_turbo_fp8_permute(args) -> None:
    """The FP8 permute handoff only has one consumer: the fused grouped MLP behind Turbo DeepEP."""
    option = "turbo_fp8_permute"
    if not getattr(args, option, False):
        return
    for required in ("enable_primus_turbo", "use_turbo_deepep", "turbo_fused_grouped_gemm"):
        if not getattr(args, required, False):
            raise ValueError(f"{option}=True requires {required}=True.")
    recompute_modules = getattr(args, "recompute_modules", None) or []
    if getattr(args, "recompute_granularity", None) == "selective" and "moe_act" in recompute_modules:
        raise ValueError(f"{option}=True does not support recompute of moe_act.")


def validate_turbo_sync_free_moe_row_bounded(args) -> None:
    """``turbo_sync_free_moe_row_bounded`` applies at ``turbo_sync_free_moe_stage`` 2, in the Turbo DeepEP
    dispatcher (DeepEP's worst-case allocation comes with stage 2; the float32 routing probabilities with
    ``use_turbo_deepep``). Without it, ``turbo_fused_permute_cast`` (and the delayed-scale permute cast) has
    nothing to fuse into: say so at startup rather than silently keeping Turbo's chain."""
    stage = getattr(args, "turbo_sync_free_moe_stage", 0) or 0
    if getattr(args, "turbo_sync_free_moe_row_bounded", False):
        if stage != 2:
            raise ValueError(
                f"turbo_sync_free_moe_row_bounded=True applies only at turbo_sync_free_moe_stage 2, not {stage}."
            )
        if not getattr(args, "use_turbo_deepep", False):
            raise ValueError("turbo_sync_free_moe_row_bounded=True requires use_turbo_deepep=True.")
    elif getattr(args, "turbo_fused_permute_cast", False):
        warning_rank_0(
            "turbo_fused_permute_cast=True has no effect without turbo_sync_free_moe_row_bounded=True at "
            "turbo_sync_free_moe_stage 2: the permute keeps Turbo's cast-then-permute chain."
        )


def validate_turbo_attention_backend(args) -> None:
    """``turbo_attention_backend: xattention`` is served by PrimusTurboAttention itself: without the Turbo
    attention the run would train with another attention and say nothing. It is one backend for the whole
    run, with the precision ``enable_turbo_attention_float8`` selects, so it has no per-precision form.

    ``use_xattention`` and ``xattention_precision`` selected xAttention while this backend was in review.
    They are no longer read, and a run that still passes them would train on another attention."""
    for removed in ("use_xattention", "xattention_precision"):
        if getattr(args, removed, None) is not None:
            raise ValueError(
                f"{removed} has been removed; set turbo_attention_backend=xattention, with "
                "enable_turbo_attention_float8=true for fp8 and false for bf16."
            )
    backend = str(getattr(args, "turbo_attention_backend", None) or "default").strip().lower()
    if "xattention" not in backend:
        return
    if backend != "xattention":
        raise ValueError(
            f"turbo_attention_backend={backend}: xattention cannot be combined with other backends; "
            "set turbo_attention_backend=xattention."
        )
    for required in ("enable_primus_turbo", "use_turbo_attention"):
        if not getattr(args, required, False):
            raise ValueError(f"turbo_attention_backend=xattention requires {required}=True.")


def validate_mxfp8_on_gfx1250(args) -> None:
    """MXFP8 on gfx1250 runs through Primus-Turbo only: TransformerEngine's MXFP8 recipe does not run there, so
    Primus keeps its autocast off (``fp8_utils.get_fp8_context``). Refuses the cases that are wrong from the
    start: an FP8 format other than E4M3 (the only one Primus-Turbo's gfx1250 MXFP8 GEMMs take), no Primus-Turbo
    GEMM switched on (nothing would quantize), ``--fp8-param-gather`` (TransformerEngine would build MXFP8
    primary weights; here the parameters stay BF16), and a Primus-Turbo without the gfx1250 MXFP8 GEMMs (its
    MXFP8 GEMM would fall back to a backend that is wrong there). A run in which only some modules quantize
    passes; ``get_fp8_context`` says once which ones do."""
    if not (getattr(args, "fp8", None) and getattr(args, "fp8_recipe", None) == "mxfp8"):
        return
    from primus.backends.megatron.patches.turbo.utils import turbo_quantizes_mxfp8
    from primus.core.utils.gpu_arch import is_gfx1250

    if not is_gfx1250():
        return
    if args.fp8 != "e4m3":
        raise ValueError(
            f"fp8_recipe=mxfp8 on gfx1250 needs fp8='e4m3', the format Primus-Turbo's MXFP8 GEMMs take there; "
            f"got fp8={args.fp8!r}."
        )
    if not turbo_quantizes_mxfp8(args):
        raise ValueError(
            "fp8_recipe=mxfp8 on gfx1250 quantizes only in Primus-Turbo's GEMMs: set enable_primus_turbo=True "
            "with use_turbo_gemm=True and/or use_turbo_grouped_gemm=True, or train without fp8."
        )
    if getattr(args, "fp8_param_gather", False):
        raise ValueError(
            "fp8_recipe=mxfp8 on gfx1250 does not take --fp8-param-gather: Primus-Turbo quantizes inside its "
            "GEMMs and the parameters stay BF16; TransformerEngine's MXFP8 primary weights do not run there."
        )
    try:
        from primus_turbo.pytorch.ops import mx_wgrad_accum_supported  # noqa: F401
    except ImportError:
        raise ValueError(
            "fp8_recipe=mxfp8 on gfx1250 needs a Primus-Turbo with the gfx1250 MXFP8 GEMMs; the installed one "
            "has none (no primus_turbo.pytorch.ops.mx_wgrad_accum_supported)."
        ) from None


def expandable_segments_requested() -> bool:
    """Return True if any allocator config env var sets ``expandable_segments:True``."""
    for env in ALLOC_CONF_ENVS:
        for item in os.environ.get(env, "").split(","):
            key, _, value = item.partition(":")
            if key.strip() == "expandable_segments" and value.strip() == "True":
                return True
    return False


def warn_turbo_grouped_gemm_without_expandable_segments(args) -> None:
    """Recommend expandable segments when PrimusTurbo grouped GEMM is enabled.

    PrimusTurboGroupedLinear stores all experts of a layer in a single weight, so the
    optimizer's fp32 grad/state buffers become few, very large blocks. Without
    expandable segments the caching allocator cannot fit them into the fragmented
    free pool and keeps reserving new segments, inflating peak reserved memory.
    """
    if not getattr(args, "use_turbo_grouped_gemm", False) or expandable_segments_requested():
        return
    warning_rank_0(
        "use_turbo_grouped_gemm=True without expandable segments: the per-layer stacked expert "
        "weights produce large optimizer buffers that fragment the caching allocator and increase "
        "peak reserved memory. Set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True to reduce "
        "memory fragmentation."
    )


def validate_args_on_rocm(args):
    if getattr(args, "early_expert_param_gather", False) or getattr(
        args, "pipeline_forward_prefix_layers", 0
    ):
        from primus.backends.megatron.patches.parallelism.forward_prefix_patches import (
            validate_pipeline_prefetch,
        )

        validate_pipeline_prefetch(args)

    # The two options' refusals, from here as well as from their patches: an exception raised
    # here stops the run by itself, whatever the patch runner does with one raised in a patch.
    if any(
        getattr(args, name, None)
        for name in (
            "defer_output_wgrad_compute",
            "defer_output_wgrad_check",
            "defer_output_wgrad_microbatches",
        )
    ):
        from primus.backends.megatron.patches.parallelism.output_wgrad_deferral_patches import (
            validate_output_wgrad_deferral,
        )

        validate_output_wgrad_deferral(args)
    if getattr(args, "combined_1f1b_head_prefix_layers", 0) or getattr(
        args, "combined_1f1b_tail_defer_wgrad", False
    ):
        from primus.backends.megatron.patches.parallelism.combined_1f1b_edges_patches import (
            validate_combined_1f1b_edges,
        )

        validate_combined_1f1b_edges(args)
    if getattr(args, "turbo_fused_grouped_gemm_delay_wgrad", False):
        from primus.backends.megatron.patches.moe_patches.deferred_expert_wgrad_patches import (
            validate_turbo_fused_grouped_gemm_delay_wgrad,
        )

        validate_turbo_fused_grouped_gemm_delay_wgrad(args)
    if any(
        getattr(args, name, False)
        for name in (
            "turbo_fp8_output_layer",
            "turbo_fp8_output_layer_fwd_only",
            "turbo_fp8_output_layer_bwd_rowwise",
            "turbo_fp8_output_layer_ce_fused_topout",
        )
    ):
        from primus.backends.megatron.patches.turbo.fp8_output_layer_patches import (
            validate_turbo_fp8_output_layer,
        )

        validate_turbo_fp8_output_layer(args)
    if any(
        getattr(args, name, None)
        for name in (
            "expert_fp8_param_gather",
            "expert_fp8_param_gather_check",
            "expert_fp8_gather_release_u8",
        )
    ):
        from primus.backends.megatron.patches.parallelism.expert_fp8_gather_patches import (
            validate_expert_fp8_gather,
        )

        validate_expert_fp8_gather(args)
    if getattr(args, "expert_grad_reduce_fp8", None):
        from primus.backends.megatron.patches.parallelism.expert_grad_reduce_fp8_patches import (
            validate_expert_grad_reduce_fp8,
        )

        validate_expert_grad_reduce_fp8(args)
    if getattr(args, "turbo_fp8_delayed_scaling", False):
        from primus.backends.megatron.patches.turbo.fp8_delayed_scaling_patches import (
            validate_turbo_fp8_delayed_scaling,
        )

        validate_turbo_fp8_delayed_scaling(args)

    # Primus-Turbo auto-tuning
    use_turbo_autotune = getattr(args, "use_turbo_autotune", False)
    if use_turbo_autotune:
        # NOTE: Set PRIMUS_TURBO_AUTO_TUNE to 1 to enable turbo auto-tuning.
        os.environ["PRIMUS_TURBO_AUTO_TUNE"] = "1"

    # Deterministic mode
    if args.deterministic_mode:
        # NOTE: Some environment variables affect deterministic mode on ROCm. Need to do extra check.
        NON_DETERMINISTIC_ENVS = {
            "TORCH_COMPILE_DISABLE": "1",
            "ROCBLAS_DEFAULT_ATOMICS_MODE": "0",
            "PRIMUS_TURBO_AUTO_TUNE": "0",
            "PRIMUS_DETERMINISTIC": "1",
        }
        # NOTE: Some version triton compile exist potential racing condition issue.
        for env, value in NON_DETERMINISTIC_ENVS.items():
            assert (
                os.environ.get(env, None) == value
            ), f"{env} must be set to {value} in deterministic mode but got {os.environ.get(env, None)} instead."

        # Set fill_uninitialized_memory to False to avoid calling extra fill kernel in deterministic mode.
        torch.utils.deterministic.fill_uninitialized_memory = False

    assert not getattr(
        args, "use_turbo_parallel_linear", False
    ), "use_turbo_parallel_linear has been removed; please use use_turbo_gemm instead."

    validate_fsdp2_optimizer_exclusivity(args)
    validate_cross_entropy_exclusivity(args)
    validate_eval_micro_batch_size(args)

    use_turbo_gemm = getattr(args, "use_turbo_gemm", False)
    # Turbo FP8 linear check
    if args.fp8 and use_turbo_gemm:
        support_fp8_recipe = ["tensorwise", "blockwise", "mxfp8"]
        assert (
            args.fp8_recipe in support_fp8_recipe
        ), f"{args.fp8_recipe} recipe is not support when enable `use_turbo_gemm`."

    # Turbo FP4 linear check
    if args.fp4 and use_turbo_gemm:
        support_fp4_recipe = ["mxfp4"]
        assert (
            args.fp4_recipe in support_fp4_recipe
        ), f"{args.fp4_recipe} recipe is not support when enable `use_turbo_gemm`."

    # Turbo FP4 autocast check: PrimusTurboLinear quantizes only under the Turbo
    # autocast, which the TE-native path never enters. Local specs quantize
    # in-module rather than off that state, so they are exempt.
    if (
        args.fp4
        and use_turbo_gemm
        and getattr(args, "fp4_use_native_te_autocast", False)
        and getattr(args, "transformer_impl", "transformer_engine") != "local"
    ):
        raise ValueError(
            "fp4_use_native_te_autocast=True is incompatible with use_turbo_gemm=True. "
            "Native TE FP4 autocast does not set the Primus-Turbo FP4 state that "
            "PrimusTurboLinear reads, so Turbo GEMM linears would silently run BF16 "
            "instead of FP4. Set use_turbo_gemm=false to use native TE MXFP4 linears, "
            "or set fp4_use_native_te_autocast=false to use the Primus-Turbo FP4 path."
        )

    # NOTE: mxfp8 environment variable must be set to 1 to enable mxfp8 recipe on ROCm.
    if args.fp8_recipe == "mxfp8":
        assert (
            os.getenv("NVTE_ROCM_ENABLE_MXFP8", "0") == "1"
        ), "Please set `NVTE_ROCM_ENABLE_MXFP8=1` to enable `mxfp8` recipe."

    # dump pp data
    if args.dump_pp_data and args.pipeline_model_parallel_size == 1:
        args.dump_pp_data = False
        print_rank_last(f"Disable args.dump_pp_data since args.pipeline_model_parallel_size=1")

    # PrimusTurboGroupedMLP no longer depends on legacy GroupedMLP; the two
    # flags are mutually exclusive when turbo is enabled.
    assert not getattr(
        args, "use_turbo_grouped_mlp", False
    ), "use_turbo_grouped_mlp has been removed; please use use_turbo_grouped_gemm instead."
    use_turbo_grouped_gemm = getattr(args, "use_turbo_grouped_gemm", False)
    if use_turbo_grouped_gemm:
        if getattr(args, "moe_use_legacy_grouped_gemm", False):
            raise ValueError(
                "use_turbo_grouped_gemm=True is incompatible with moe_use_legacy_grouped_gemm=True. "
                "please set moe_use_legacy_grouped_gemm=False."
            )

    # sync-free MoE
    if args.turbo_sync_free_moe_stage > 0:
        assert args.enable_primus_turbo, "Please set `enable_primus_turbo=True` to enable sync-free MoE."

        if args.turbo_sync_free_moe_stage > 1 and not use_turbo_grouped_gemm:
            raise ValueError(
                "Sync-Free MoE stage 2 or 3 require PrimusTurboGroupedLinear, please set `use_turbo_grouped_gemm=True`"
            )
        options = _get_sync_free_moe_options(args)
        print_rank_last(
            f"========== Enable Sync-Free MoE Stage {args.turbo_sync_free_moe_stage} (Auto-Enabled Options) =========="
        )
        for flag, value in options.items():
            dots = "." * (73 - len(flag) - len(str(value)))
            print_rank_last(f"{flag}{dots}{value}")
            setattr(args, flag, value)
        print_rank_last(
            f"========== Enable Sync-Free MoE Stage {args.turbo_sync_free_moe_stage} (Auto-Enabled Options) =========="
        )

    validate_turbo_grouped_gemm_without_padding(args)
    validate_turbo_grouped_gemm_with_muon(args)
    validate_turbo_fp8_permute(args)
    validate_turbo_sync_free_moe_row_bounded(args)
    validate_turbo_attention_backend(args)
    # After sync-free MoE, which may auto-enable use_turbo_grouped_gemm.
    warn_turbo_grouped_gemm_without_expandable_segments(args)
    validate_mxfp8_on_gfx1250(args)

    # turbo deepep
    if args.use_turbo_deepep:
        assert (
            not args.moe_shared_expert_overlap
        ), "DeepEP not support moe_shared_expert_overlap, please set `moe_shared_expert_overlap=False`."
        assert (
            args.moe_router_dtype == "fp32"
        ), "DeepEP only supports float32 probs, please set `moe_router_dtype=fp32`"
        if (
            args.expert_model_parallel_size >= 16
            and os.getenv("PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND", "TURBO") == "TURBO"
        ):
            # Turbo DeepEP is not supported for CUs > 32 when using internode dispatch/combine.
            assert args.turbo_deepep_num_cu <= 32, "Set `turbo_deepep_num_cu<=32` when using ep_size >= 16."
