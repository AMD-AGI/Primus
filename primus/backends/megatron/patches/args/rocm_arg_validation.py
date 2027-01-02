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

from primus.backends.megatron.core.models.muse_spark.layer_freq import moe_layer_pattern
from primus.backends.megatron.core.transformer.moe.replica.planner import (
    PlanPolicy,
    check_policy,
)
from primus.backends.megatron.core.transformer.moe.replica.routing import (
    replica_dispatcher,
)
from primus.core.utils import logger
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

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
    microbatch at init are not rebuilt: Turbo sync-free MoE stages 2 and 3, the Turbo DeepEP
    worst-case receive buffers, TP communication overlap and per-layer CUDA graphs.
    """
    eval_size = getattr(args, "eval_micro_batch_size", None)
    if eval_size is None or eval_size == args.micro_batch_size:
        return
    conflicts = []
    if (getattr(args, "turbo_sync_free_moe_stage", 0) or 0) >= 2:
        conflicts.append("turbo_sync_free_moe_stage >= 2")
    if getattr(args, "turbo_deepep_worst_case_recv", False):
        conflicts.append("turbo_deepep_worst_case_recv=True")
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


def _lr_warmup_configured(args) -> bool:
    """Whether Megatron's scheduler gets a non-empty warmup from the run's settings.

    ``get_optimizer_param_scheduler`` sets ``lr_warmup_steps`` to ``lr_warmup_fraction`` times the
    decay length when the fraction is not null, whatever the other two say; otherwise to
    ``lr_warmup_iters`` times the global batch size (iteration-based training) or to
    ``lr_warmup_samples`` (sample-based training). Megatron's own argument validation, which runs
    before this one, requires the setting of the other mode to be zero, so a run has a warmup
    exactly when the fraction is positive or, with a null fraction, one of the two is. The patched
    branch is taken only for ``lr_warmup_steps > 0``, and Megatron does not reject a negative
    setting, which gives a negative ``lr_warmup_steps``: as inert as zero, so it counts as none.
    """
    fraction = getattr(args, "lr_warmup_fraction", None)
    if fraction is not None:
        return fraction > 0
    return (getattr(args, "lr_warmup_iters", 0) or 0) > 0 or (getattr(args, "lr_warmup_samples", 0) or 0) > 0


def _patch_not_installed_causes(patch_id: str) -> str:
    """The two ways a key's patch can be missing when the validators run, for the refusal text.

    The patch failed (``run_patches`` only logs that), or it never ran because the ``PRIMUS_PATCHES``
    allow-list keeps ``megatron.validate_args`` but leaves the patch out: nothing is logged as a
    failure then, and the ``enabled_ids=`` of the ``[Patch] Executing patches`` line shows the list.
    """
    return (
        "It failed (patch failures are only logged: look for its failure in the log) or it did not run "
        f"(PRIMUS_PATCHES is an allow-list: check that it lists {patch_id}, see enabled_ids= in the "
        "'[Patch] Executing patches' line)."
    )


def validate_reference_lr_warmup(args) -> None:
    """Refuse the settings ``reference_lr_warmup`` does not reproduce the reference under.

    The patch (``lr_schedule_patches``) installs ``peak * (step + 1) / warmup_steps``, which is
    the MLPerf Flux reference's warmup only for a fixed batch size and a warmup that starts at
    zero, and it only replaces the scheduler's warmup branch, which a run with no warmup never
    enters. Patch failures are only logged, so the checks have to stop the run here rather than in
    the patch: a refusal raised there leaves the run training on a schedule the recipe did not ask
    for. For the same reason it also refuses a run whose ``get_lr`` is not the patch's, which is
    what a failed install of the patch looks like.
    """
    if not getattr(args, "reference_lr_warmup", False):
        return
    if getattr(args, "nemo_aligned_lr_warmup", False):
        raise ValueError(
            "reference_lr_warmup and nemo_aligned_lr_warmup are mutually exclusive: they are two "
            "different warmup formulas. Set only one."
        )
    if getattr(args, "rampup_batch_size", None):
        raise ValueError(
            "reference_lr_warmup does not support rampup_batch_size: the warmup factor assumes the "
            "scheduler advances by the full global batch size every step, and the reference has no "
            "batch-size ramp-up. Set rampup_batch_size to null."
        )
    lr_warmup_init = getattr(args, "lr_warmup_init", 0.0)
    if lr_warmup_init:
        raise ValueError(
            f"reference_lr_warmup needs lr_warmup_init: 0.0 (got {lr_warmup_init}): the reference "
            "warmup scales the peak lr from zero."
        )
    if not _lr_warmup_configured(args):
        raise ValueError(
            "reference_lr_warmup needs a warmup: none of lr_warmup_iters, lr_warmup_samples and "
            "lr_warmup_fraction is positive (0 or null), so the scheduler has no warmup and the "
            "patched warmup branch would never run. Set lr_warmup_iters (or lr_warmup_samples or "
            "lr_warmup_fraction), or set reference_lr_warmup to false."
        )
    # The patches are installed (phase before_train) before Megatron's validate_args runs, but a
    # patch that fails to install is only logged: the run would go on with the stock warmup.
    from primus.backends.megatron.patches.lr_schedule_patches import (
        reference_lr_warmup_installed,
    )

    if not reference_lr_warmup_installed():
        raise RuntimeError(
            "reference_lr_warmup is set, but OptimizerParamScheduler.get_lr is not the reference warmup: "
            "the patch megatron.lr_schedule.reference_warmup did not install. "
            f"{_patch_not_installed_causes('megatron.lr_schedule.reference_warmup')} In both cases the run "
            "would train on Megatron's stock warmup and the key would silently do nothing. Fix that, or "
            "set reference_lr_warmup to false."
        )


def validate_nemo_aligned_lr_warmup(args) -> None:
    """Refuse ``nemo_aligned_lr_warmup`` when its patch did not install.

    The patch (``lr_schedule_patches``) replaces ``OptimizerParamScheduler.get_lr``, and patch
    failures are only logged (the runtime does not stop on them), so if a Megatron change makes the
    patch body fail, the run would train on Megatron's stock warmup and the key would silently do
    nothing. The patches of phase ``before_train`` are installed before the wrapped ``validate_args``
    calls this, and a raise here stops the run. Setting it together with ``reference_lr_warmup`` is
    refused by ``validate_reference_lr_warmup``, which runs first.
    """
    if not getattr(args, "nemo_aligned_lr_warmup", False):
        return
    from primus.backends.megatron.patches.lr_schedule_patches import (
        nemo_aligned_lr_warmup_installed,
    )

    if not nemo_aligned_lr_warmup_installed():
        raise RuntimeError(
            "nemo_aligned_lr_warmup is set, but OptimizerParamScheduler.get_lr is not the NeMo-aligned "
            "warmup: the patch megatron.lr_schedule.nemo_aligned did not install. "
            f"{_patch_not_installed_causes('megatron.lr_schedule.nemo_aligned')} In both cases the run "
            "would train on Megatron's stock warmup and the key would silently do nothing. Fix that, or "
            "set nemo_aligned_lr_warmup to false."
        )


def validate_reference_weight_decay(args) -> None:
    """Refuse ``reference_weight_decay`` when its patch did not install.

    The patch wraps ``get_standard_config_overrides``, and its guard against being a no-op lives in
    that wrapper. Patch failures are only logged (the runtime does not stop on them), so if a Megatron
    change makes the patch body fail, the run would train with the stock ``wd_mult = 0`` skip for
    biases and 1-D parameters and the guard would never run. The patches of phase ``before_train``
    are installed before the wrapped ``validate_args`` calls this, and a raise here stops the run.
    """
    if not getattr(args, "reference_weight_decay", False):
        return
    from primus.backends.megatron.patches.reference_weight_decay_patches import (
        bindings_without_wrapper,
    )

    missing = bindings_without_wrapper()
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        raise RuntimeError(
            f"reference_weight_decay is set, but {' and '.join(missing)} {verb} not the reference "
            "weight-decay wrapper: the patch megatron.optimizer.reference_weight_decay did not install. "
            f"{_patch_not_installed_causes('megatron.optimizer.reference_weight_decay')} In both cases the "
            "run would keep Megatron's skip of weight decay on biases and 1-D parameters, and the "
            "wrapper's guard against that would never run: the key would silently do nothing. Fix that, "
            "or set reference_weight_decay to false."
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


def validate_turbo_deepep_worst_case_recv(args) -> None:
    """The worst-case DeepEP receive buffers leave the per-expert token counts on the device, which
    only the Turbo grouped GEMM experts read."""
    option = "turbo_deepep_worst_case_recv"
    if not getattr(args, option, False):
        return
    for required in ("enable_primus_turbo", "use_turbo_deepep", "use_turbo_grouped_gemm"):
        if not getattr(args, required, False):
            raise ValueError(f"{option}=True requires {required}=True.")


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


def validate_turbo_mega_moe_balance(args) -> None:
    """Primus-Turbo's in-kernel expert balance (``turbo_mega_moe_balance``) runs in the BF16 fused MegaMoE op
    on gfx1250 only, which has no expert bias."""
    if not getattr(args, "turbo_mega_moe_balance", False):
        return
    from primus.core.utils.gpu_arch import is_gfx1250

    option = "turbo_mega_moe_balance"
    if not getattr(args, "use_turbo_mega_moe", False):
        raise ValueError(f"{option} requires use_turbo_mega_moe=True.")
    if (getattr(args, "turbo_mega_moe_precision", "bf16") or "bf16") != "bf16":
        raise ValueError(f"{option} requires turbo_mega_moe_precision=bf16.")
    if getattr(args, "add_bias_linear", False):
        raise ValueError(f"{option} does not support add_bias_linear (the fused op has no bias).")
    # Without these MegaMoE does not replace the MoE layer (mega_moe_patches), so the option would do nothing.
    if not getattr(args, "enable_primus_turbo", False):
        raise ValueError(f"{option} requires enable_primus_turbo=True.")
    if not getattr(args, "bf16", False):
        raise ValueError(f"{option} requires bf16=True.")
    ep_size = int(getattr(args, "expert_model_parallel_size", 1))
    if not 1 < ep_size <= 8:
        raise ValueError(f"{option} requires 1 < expert_model_parallel_size <= 8, got {ep_size}.")
    if getattr(args, "model_type", None) == "deepseek_v4":
        raise ValueError(f"{option} is not supported for deepseek_v4: its MoE builds its own experts.")
    if int(getattr(args, "tensor_model_parallel_size", 1)) != 1:
        raise ValueError(f"{option} requires tensor_model_parallel_size=1 (MegaMoE is EP-only).")
    # Each layer counts the step's training forwards and gathers on the get_num_microbatches()-th: features
    # that replay a captured forward, split off the weight gradient or run a rank-local micro-batch count
    # would gather on the wrong micro-batch, or after the gradient reduction.
    if (getattr(args, "cuda_graph_impl", "none") or "none") != "none" or getattr(
        args, "enable_cuda_graph", False
    ):
        raise ValueError(f"{option} does not support CUDA graphs.")
    if getattr(args, "delay_wgrad_compute", False):
        raise ValueError(f"{option} does not support delay_wgrad_compute.")
    if getattr(args, "patch_zero_bubble", False) or getattr(args, "patch_primus_pipeline", False):
        raise ValueError(f"{option} does not support patch_zero_bubble or patch_primus_pipeline.")
    if getattr(args, "enable_odc_lb_mini", False):
        raise ValueError(f"{option} does not support enable_odc_lb_mini (a rank-local micro-batch count).")
    slots = getattr(args, "turbo_mega_moe_balance_slots", 4)
    max_lend = getattr(args, "turbo_mega_moe_balance_max_lend", 8)
    if slots < 1 or max_lend < 0:
        raise ValueError(
            "turbo_mega_moe_balance_slots must be >= 1 and turbo_mega_moe_balance_max_lend >= 0, "
            f"got {slots} and {max_lend}."
        )
    if not is_gfx1250():
        raise ValueError(f"{option} needs a gfx1250 GPU.")


def _bf16_grouped_gemm_backend(value) -> str:
    """The backend ``turbo_grouped_gemm_backend`` picks for BF16, in Primus-Turbo's format (``triton``, or
    ``bf16:triton,fp8:ck`` / ``other:...`` per precision; BF16, FP16 and FP32 share one entry), lower case;
    ``default`` when none applies."""
    value = str(value or "default").strip().lower()
    if ":" not in value:
        return value
    pairs = dict(p.split(":", 1) for p in (s.strip() for s in value.split(",")) if p)
    for key in ("bf16", "fp16", "fp32", "other"):
        if key in pairs:
            return pairs[key].strip()
    return "default"


def _num_moe_layers(args) -> int:
    """MoE layers as Megatron builds them: the shared ``moe_layer_pattern`` (int, list or pattern string) over
    ``num_layers``, plus ``mtp_num_layers`` when the last layer is MoE."""
    pattern = moe_layer_pattern(getattr(args, "moe_layer_freq", None), getattr(args, "num_layers", 0) or 0)
    mtp = getattr(args, "mtp_num_layers", None) or 0
    return sum(1 for x in pattern if x) + (mtp if pattern and pattern[-1] else 0)


def moe_replica_slot_bytes(args) -> int:
    """Memory the replica slots take on every rank: per MoE layer, ``moe_replica_slots`` copies of one expert's
    fc1 and fc2 weights (``params_dtype``) plus their gradients (the owners' ``main_grad`` dtype: fp32 with
    ``accumulate_allreduce_grads_in_fp32``, else ``params_dtype``)."""
    hidden = getattr(args, "hidden_size", 0) or 0
    ffn = getattr(args, "moe_ffn_hidden_size", None) or getattr(args, "ffn_hidden_size", 0) or 0
    fc1 = (2 if getattr(args, "swiglu", False) else 1) * ffn * hidden
    weight_bytes = 4 if str(getattr(args, "params_dtype", "")).endswith("float32") else 2
    grad_bytes = 4 if getattr(args, "accumulate_allreduce_grads_in_fp32", False) else weight_bytes
    slots = getattr(args, "moe_replica_slots", 4)
    return _num_moe_layers(args) * slots * (fc1 + ffn * hidden) * (weight_bytes + grad_bytes)


def _log_moe_replica_memory(args, option: str) -> None:
    # runs before Megatron sets the device, so no CUDA call here: slots that do not fit fail with an
    # out-of-memory error when the MoE layers allocate them
    need = moe_replica_slot_bytes(args)
    if need:
        where = (
            "per GPU"
            if getattr(args, "pipeline_model_parallel_size", 1) == 1
            else "summed over the pipeline stages (each GPU holds its stage's layers)"
        )
        log_rank_0(
            f"{option}: the replica slots take {need / 2**30:.1f} GiB {where} ({_num_moe_layers(args)} MoE "
            f"layers x {getattr(args, 'moe_replica_slots', 4)} slots x one expert's weights and gradients)"
        )


def _cuda_graphs_enabled(args) -> bool:
    return bool(
        getattr(args, "enable_cuda_graph", False)
        or getattr(args, "external_cuda_graph", False)
        or getattr(args, "cuda_graph_impl", None) not in (None, "none")
    )


# patch_primus_pipeline schedules verified end to end with replication
_MOE_REPLICA_PRIMUS_PIPELINES = ("1f1b", "1f1b-interleaved", "zero-bubble", "zbv-formatted")


def validate_moe_replica(args) -> None:
    """Dynamic expert replication (``moe_replica_planner``): BF16 Turbo grouped GEMM, TP 1, with the Turbo DeepEP
    or Megatron's alltoall token dispatcher.

    The replicas live in the dispatcher (``PrimusTurboDeepEPTokenDispatcher`` or
    ``PrimusReplicaAlltoAllTokenDispatcher``) and ``PrimusTurboGroupedLinear``; a combination they do not handle
    would silently run without replicas or lose replica gradients, so it is rejected here.
    """
    planner = getattr(args, "moe_replica_planner", None)
    if not planner:
        return
    option = f"moe_replica_planner={planner}"
    if planner not in ("ultraep", "moonep"):
        raise ValueError(f"moe_replica_planner must be ultraep or moonep, got {planner!r}.")
    placement = getattr(args, "moe_replica_placement", "per_step")
    if placement not in ("per_step", "per_microbatch"):
        raise ValueError(f"moe_replica_placement must be per_step or per_microbatch, got {placement!r}.")
    slots = getattr(args, "moe_replica_slots", 4)
    min_rows = getattr(args, "moe_replica_min_rows", 1024)
    min_gain = getattr(args, "moe_replica_min_gain", 0.1)
    cost = getattr(args, "moe_replica_cost", 0)
    cross_node_cost = getattr(args, "moe_replica_cross_node_cost", None)
    block = getattr(args, "moe_replica_block", 1)
    replan_above = getattr(args, "moe_replica_replan_above", 0.0)
    log_interval = getattr(args, "moe_replica_log_interval", 0)
    for name, value, ok, want in (
        ("moe_replica_slots", slots, slots >= 1, ">= 1"),
        ("moe_replica_min_rows", min_rows, min_rows >= 0, ">= 0"),
        ("moe_replica_min_gain", min_gain, 0 <= min_gain < 1, "in [0, 1)"),
        ("moe_replica_cost", cost, cost >= 0, ">= 0"),
        (
            "moe_replica_cross_node_cost",
            cross_node_cost,
            cross_node_cost is None or cross_node_cost >= 0,
            ">= 0 or null",
        ),
        ("moe_replica_block", block, block >= 1, ">= 1"),
        ("moe_replica_replan_above", replan_above, replan_above == 0 or replan_above >= 1, "0 or >= 1"),
        ("moe_replica_log_interval", log_interval, log_interval >= 0, ">= 0"),
    ):
        if not ok:
            raise ValueError(f"{name} must be {want}, got {value}.")
    if replan_above > 0 and placement != "per_microbatch":
        raise ValueError("moe_replica_replan_above > 0 requires moe_replica_placement=per_microbatch.")
    # the scope and the combinations of planner and node arguments: the planner's rules, as when the layers are built
    check_policy(
        PlanPolicy(
            planner=planner,
            scope=getattr(args, "moe_replica_scope", "ep"),
            replica_cost=cost,
            cross_node_cost=cross_node_cost,
        )
    )

    for required in ("enable_primus_turbo", "use_turbo_grouped_gemm", "moe_grouped_gemm"):
        if not getattr(args, required, False):
            raise ValueError(f"{option} requires {required}=True.")
    dispatcher = replica_dispatcher(args)
    if dispatcher is None:
        raise ValueError(f"{option} requires use_turbo_deepep=True or moe_token_dispatcher_type=alltoall.")
    if dispatcher == "alltoall":
        for name, why in (
            ("overlap_moe_expert_parallel_comm", "verified with the Turbo DeepEP dispatcher only"),
            ("moe_shared_expert_overlap", "verified with the Turbo DeepEP dispatcher only"),
            ("moe_router_padding_for_quantization", "it pads the routes of the logical experts"),
        ):
            if getattr(args, name, False):
                raise ValueError(
                    f"{option} with moe_token_dispatcher_type=alltoall does not support {name} ({why})."
                )
    ep = getattr(args, "expert_model_parallel_size", 1)
    if ep <= 1:
        raise ValueError(f"{option} requires expert_model_parallel_size > 1.")
    num_experts = getattr(args, "num_experts", None) or 0
    if planner == "moonep" and slots < num_experts // ep:
        raise ValueError(
            f"moe_replica_planner=moonep requires moe_replica_slots >= num_experts / "
            f"expert_model_parallel_size = {num_experts // ep}, got {slots}."
        )
    backend = getattr(args, "turbo_grouped_gemm_backend", "default")
    if _bf16_grouped_gemm_backend(backend) not in ("default", "triton"):
        raise ValueError(
            f"{option} runs the experts and their replicas in one Triton grouped GEMM; "
            f"turbo_grouped_gemm_backend={backend} picks another BF16 backend, use default or triton for BF16."
        )

    tp = getattr(args, "tensor_model_parallel_size", 1)
    etp = getattr(args, "expert_tensor_parallel_size", None) or tp
    for name, value in (
        ("tensor_model_parallel_size", tp),
        ("expert_tensor_parallel_size", etp),
    ):
        if value != 1:
            raise ValueError(f"{option} requires {name}=1, got {value}.")
    unsupported = {
        "use_turbo_mega_moe": "MegaMoE replaces the DeepEP dispatcher",
        "muse_spark_mega_moe": "the Muse Spark MoE layer then runs Primus-Turbo's Mega MoE in place of the dispatcher",
        "turbo_fused_grouped_gemm": "replicas run on the BF16 grouped GEMM only",
        "fp8": "replicas run on the BF16 grouped GEMM only",
        "fp4": "replicas run on the BF16 grouped GEMM only",
        "delay_wgrad_compute": "the replica gradients are returned with the weight gradients",
        "use_megatron_fsdp": "the replica gradients go into the owners' DDP main_grad",
        "use_torch_fsdp2": "the replica gradients go into the owners' DDP main_grad",
        "use_deprecated_20241209_moe_layer": "the replicas attach to Megatron's MoELayer",
        "moe_token_dedup": "token deduplication replaces the alltoall dispatcher that holds the replicas",
        "moe_expert_placement": "the replicas assume each rank owns a contiguous block of experts",
        "moe_router_grad_merge": "its input-gradient join is not tested with the replicas' end of step on the "
        "dispatcher input",
        "patch_zero_bubble": "Primus's zero-bubble runtime is not verified with the replicas (it did not run on the "
        "pinned Megatron when tested); use patch_primus_pipeline",
    }
    for name, why in unsupported.items():
        if getattr(args, name, None):
            raise ValueError(f"{option} does not support {name} ({why}).")
    algorithm = getattr(args, "pp_algorithm", None)
    if getattr(args, "patch_primus_pipeline", False) and algorithm not in _MOE_REPLICA_PRIMUS_PIPELINES:
        raise ValueError(
            f"{option} is verified with the patch_primus_pipeline schedules "
            f"{', '.join(_MOE_REPLICA_PRIMUS_PIPELINES)}, got pp_algorithm={algorithm}."
        )
    ep_overlap = getattr(args, "overlap_moe_expert_parallel_comm", False)
    if getattr(args, "patch_primus_pipeline", False) and ep_overlap:
        raise ValueError(
            f"{option} is not verified with the patch_primus_pipeline schedules and overlap_moe_expert_parallel_comm "
            "together (their combined forward-backward steps); the EP communication overlap is verified with "
            "Megatron's own schedules."
        )
    if (getattr(args, "mlp_chunks_for_training", None) or 1) > 1:
        raise ValueError(
            f"{option} does not support mlp_chunks_for_training > 1 "
            "(the replica scheduler counts one MoE call per micro-batch)."
        )
    if getattr(args, "num_microbatches_with_partial_activation_checkpoints", None) is not None:
        raise ValueError(
            f"{option} does not support num_microbatches_with_partial_activation_checkpoints (a recompute replays "
            "the routes of its forward, which a micro-batch that is not recomputed would take)."
        )
    if getattr(args, "moe_expert_capacity_factor", None) is not None:
        raise ValueError(f"{option} does not support token dropping (moe_expert_capacity_factor).")
    if (
        getattr(args, "moe_router_force_load_balancing", False)
        and getattr(args, "moe_router_force_load_balancing_type", "uniform") == "even"
    ):
        raise ValueError(f"{option} does not support moe_router_force_load_balancing_type=even.")
    if _cuda_graphs_enabled(args):
        raise ValueError(
            f"{option} does not support CUDA graphs: planning reads the routed counts on the host."
        )
    # DDP paths the megatron.moe.replica_ddp patch does not cover
    if (getattr(args, "gtp_weight_remat_size", None) or 1) > 1:
        raise ValueError(
            f"{option} does not support tensor_parallel_num_weight_shards > 1 (its weights take another DDP hook "
            "path, where the replica gradients would miss the gradient reduction)."
        )
    if (getattr(args, "num_distributed_optimizer_instances", None) or 1) > 1:
        raise ValueError(
            f"{option} does not support num_distributed_optimizer_instances > 1 (the gradient reduction then runs on "
            "a separate communication stream, which the replica DDP patch is not tested with)."
        )
    if getattr(args, "overlap_param_gather", False) and not getattr(args, "use_distributed_optimizer", False):
        raise ValueError(
            f"{option} supports overlap_param_gather only with the distributed optimizer "
            "(use_distributed_optimizer=True): the layer-wise optimizers' parameter sync copies parameters per layer "
            "and is not tested with the replicas' weight push."
        )
    _log_moe_replica_memory(args, option)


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
    validate_reference_lr_warmup(args)
    validate_nemo_aligned_lr_warmup(args)
    validate_reference_weight_decay(args)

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
    validate_turbo_deepep_worst_case_recv(args)
    validate_turbo_attention_backend(args)
    # After sync-free MoE, which may auto-enable use_turbo_grouped_gemm.
    warn_turbo_grouped_gemm_without_expandable_segments(args)
    validate_mxfp8_on_gfx1250(args)
    validate_turbo_mega_moe_balance(args)
    validate_moe_replica(args)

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
