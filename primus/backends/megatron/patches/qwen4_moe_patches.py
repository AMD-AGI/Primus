###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4-MoE (``model_type: qwen4_moe``) runtime patches.

1. ``megatron.qwen4_moe.pp_tensor_shape``: the decoder block carries its ``hc_count``
   hyper-connection streams across PP boundaries folded into the sequence axis
   (``[hc_count * s, b, h]``), so the PP wire shape is scaled as for GLM-5.3.

2. ``megatron.qwen4_moe.hf_load``: ``qwen4_hf_load_path`` (yaml) / ``PRIMUS_QWEN4_HF_LOAD``
   (env) loads a HuggingFace checkpoint online after the model is built. With
   ``qwen4_logprob_eval_input`` / ``PRIMUS_QWEN4_LOGPROB_EVAL_INPUT`` it builds the model
   without DDP / optimizer, loads the checkpoint, writes per-token log-probabilities of a
   jsonl of token sequences to ``qwen4_logprob_eval_output`` and exits (the GLM-5.3 format:
   in ``{"id", "tokens"}``, out ``{"id", "logprobs"}``).

3. ``megatron.qwen4_moe.te_gemm_workspace``: the GLM-5.3 hipBLASLt workspace enlargement.
"""

from __future__ import annotations

import os
import sys

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0


def _is_qwen4_moe(ctx: PatchContext) -> bool:
    return getattr(get_args(ctx), "model_type", None) == "qwen4_moe"


def _opt(args, name: str, env: str):
    return getattr(args, name, None) or os.environ.get(env) or None


@register_patch(
    "megatron.qwen4_moe.pp_tensor_shape",
    backend="megatron",
    phase="before_train",
    description="Qwen4-MoE: fold the hc_count hyper-connection streams into the PP wire sequence axis.",
    condition=lambda ctx: _is_qwen4_moe(ctx)
    and int(getattr(get_args(ctx), "pipeline_model_parallel_size", 1) or 1) > 1,
)
def patch_qwen4_moe_pp_tensor_shape(ctx: PatchContext):
    import megatron.core.pipeline_parallel.schedules as schedules_module

    from primus.backends.megatron.patches.kimi_k3_pp_shape_patches import (
        _make_k3_get_tensor_shapes,
        _make_k3_interleaved_schedule,
    )

    args = get_args(ctx)
    seq_mult = int(getattr(args, "hc_count", 4) or 4)
    for flag in ("patch_zero_bubble", "patch_primus_pipeline"):
        if getattr(args, flag, False):
            raise NotImplementedError(f"Qwen4-MoE with pipeline parallelism does not support {flag}=True.")
    schedules_module.get_tensor_shapes = _make_k3_get_tensor_shapes(schedules_module.get_tensor_shapes, seq_mult)
    schedules_module.forward_backward_pipelining_with_interleaving = _make_k3_interleaved_schedule(
        schedules_module.forward_backward_pipelining_with_interleaving, seq_mult
    )
    log_rank_0(f"[Patch:megatron.qwen4_moe.pp_tensor_shape] PP wire seq_len * hc_count = {seq_mult}")


@register_patch(
    "megatron.qwen4_moe.hf_load",
    backend="megatron",
    phase="before_train",
    description="Qwen4-MoE: online HF checkpoint load and the forward-only logprob eval mode.",
    condition=lambda ctx: _is_qwen4_moe(ctx)
    and bool(
        _opt(get_args(ctx), "qwen4_hf_load_path", "PRIMUS_QWEN4_HF_LOAD")
        or _opt(get_args(ctx), "qwen4_logprob_eval_input", "PRIMUS_QWEN4_LOGPROB_EVAL_INPUT")
    ),
)
def patch_qwen4_moe_hf_load(ctx: PatchContext):
    import megatron.training.training as training_module

    from primus.backends.megatron.patches.glm5_next_patches import _run_logprob_eval

    args = get_args(ctx)
    hf_path = _opt(args, "qwen4_hf_load_path", "PRIMUS_QWEN4_HF_LOAD")
    eval_in = _opt(args, "qwen4_logprob_eval_input", "PRIMUS_QWEN4_LOGPROB_EVAL_INPUT")
    eval_out = (
        _opt(args, "qwen4_logprob_eval_output", "PRIMUS_QWEN4_LOGPROB_EVAL_OUTPUT") or "qwen4_logprobs.jsonl"
    )
    original = training_module.setup_model_and_optimizer

    def _load(model):
        from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_hf_loader import (
            load_qwen4_moe_hf_checkpoint,
        )

        assert hf_path, "qwen4_hf_load_path / PRIMUS_QWEN4_HF_LOAD is required"
        n = load_qwen4_moe_hf_checkpoint(model, hf_path)
        log_rank_0(f"[Qwen4-MoE] loaded {n} tensors from HF checkpoint {hf_path}")

    def setup_model_and_optimizer(model_type, model_provider_func=None, *a, **kw):
        if eval_in:
            import torch.distributed as dist

            model = training_module.get_model(
                model_provider_func=model_provider_func, model_type=model_type, wrap_with_ddp=False
            )
            _load(model)
            _run_logprob_eval(model, eval_in, eval_out)
            log_rank_0(f"[Qwen4-MoE] logprob eval written to {eval_out}; exiting.")
            dist.barrier()
            dist.destroy_process_group()
            sys.exit(0)
        model, optimizer, scheduler = original(model_type, model_provider_func, *a, **kw)
        if hf_path and int(getattr(training_module.get_args(), "iteration", 0) or 0) == 0:
            _load(model)
            if optimizer is not None and hasattr(optimizer, "reload_model_params"):
                optimizer.reload_model_params()
        return model, optimizer, scheduler

    training_module.setup_model_and_optimizer = setup_model_and_optimizer
    log_rank_0(f"[Patch:megatron.qwen4_moe.hf_load] hf={hf_path} eval_in={eval_in} eval_out={eval_out}")


@register_patch(
    "megatron.qwen4_moe.te_gemm_workspace",
    backend="megatron",
    phase="before_train",
    description="Qwen4-MoE: enlarge the TE hipBLASLt GEMM workspace.",
    condition=_is_qwen4_moe,
)
def patch_qwen4_moe_te_gemm_workspace(ctx: PatchContext):
    from primus.backends.megatron.patches.glm5_next_patches import patch_glm5_next_te_gemm_workspace

    patch_glm5_next_te_gemm_workspace(ctx)
