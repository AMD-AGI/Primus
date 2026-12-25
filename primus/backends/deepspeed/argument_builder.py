###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus params -> DeepSpeed backend args.

The DeepSpeed backend trains Hugging Face ``transformers`` causal-LM models with
the DeepSpeed engine (ZeRO stage 0-3). Training hyper-parameters deliberately
reuse the Megatron names (``lr``, ``min_lr``, ``lr_warmup_iters``,
``micro_batch_size``, ``global_batch_size``, ``clip_grad`` ...) so an experiment
YAML can be moved between the two backends with minimal edits.

``build_deepspeed_args`` is pure (no torch / deepspeed import) so it can be unit
tested on CPU. It returns a flat ``SimpleNamespace`` holding every param plus:

  * ``ds_config``                   -- the dict passed to ``deepspeed.initialize``
  * ``data_parallel_size``          -- world_size (pure data parallel)
  * ``gradient_accumulation_steps`` -- gbs // (mbs * dp)

Expert parallelism uses DeepSpeed AutoEP (``autoep_enabled`` +
``expert_parallel_size``): MoE blocks of supported HF models are swapped for
EP layers inside ``deepspeed.initialize``; no model code changes.

Anything under ``deepspeed_config`` in the YAML is deep-merged over the
generated ``ds_config`` last, so any DeepSpeed option is reachable without a
new Primus key.
"""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from typing import Any, Dict, Optional

from primus.core.config.merge_utils import deep_merge
from primus.core.utils.yaml_utils import nested_namespace_to_dict

VALID_ZERO_STAGES = (0, 1, 2, 3)
VALID_OPTIMIZER_IMPLS = ("deepspeed", "torch")
VALID_LR_DECAY_STYLES = ("constant", "linear", "cosine")
VALID_OFFLOAD_DEVICES = (None, "none", "cpu", "nvme")


def _to_dict(params: Any) -> Dict[str, Any]:
    if params is None:
        return {}
    if isinstance(params, dict):
        return copy.deepcopy(params)
    return nested_namespace_to_dict(params)


def _world_size(world_size: Optional[int]) -> int:
    if world_size is not None:
        return int(world_size)
    return int(os.environ.get("WORLD_SIZE", "1"))


def _offload_section(device: Optional[str], pin_memory: bool) -> Optional[Dict[str, Any]]:
    if device in (None, "none"):
        return None
    return {"device": device, "pin_memory": bool(pin_memory)}


def build_ds_config(p: Dict[str, Any], dp: int, gas: int) -> Dict[str, Any]:
    """Generate the DeepSpeed config dict from (already defaulted) params."""
    stage = int(p["zero_stage"])

    zero: Dict[str, Any] = {"stage": stage}
    if stage > 0:
        zero.update(
            {
                "overlap_comm": bool(p.get("zero_overlap_comm", True)),
                "contiguous_gradients": bool(p.get("zero_contiguous_gradients", True)),
                "reduce_scatter": True,
                "reduce_bucket_size": int(p.get("zero_reduce_bucket_size", int(5e8))),
                "allgather_bucket_size": int(p.get("zero_allgather_bucket_size", int(5e8))),
            }
        )
    if stage == 3:
        zero.update(
            {
                "stage3_prefetch_bucket_size": int(p.get("zero_stage3_prefetch_bucket_size", int(5e8))),
                "stage3_param_persistence_threshold": int(
                    p.get("zero_stage3_param_persistence_threshold", int(1e6))
                ),
                "stage3_max_live_parameters": int(p.get("zero_stage3_max_live_parameters", int(1e9))),
                "stage3_gather_16bit_weights_on_model_save": True,
            }
        )
        off_param = _offload_section(p.get("zero_offload_param"), p.get("zero_offload_pin_memory", True))
        if off_param:
            zero["offload_param"] = off_param
    if stage > 0:
        off_opt = _offload_section(p.get("zero_offload_optimizer"), p.get("zero_offload_pin_memory", True))
        if off_opt:
            zero["offload_optimizer"] = off_opt

    ds: Dict[str, Any] = {
        "train_batch_size": int(p["global_batch_size"]),
        "train_micro_batch_size_per_gpu": int(p["micro_batch_size"]),
        "gradient_accumulation_steps": gas,
        "gradient_clipping": float(p.get("clip_grad") or 0.0),
        "zero_optimization": zero,
        "bf16": {"enabled": bool(p.get("bf16", True))},
        "fp16": {"enabled": bool(p.get("fp16", False))},
        # Primus prints its own Megatron-style iteration lines.
        "steps_per_print": 2**31 - 1,
        "wall_clock_breakdown": False,
    }
    if p.get("optimizer_impl", "deepspeed") == "deepspeed":
        # DeepSpeed picks FusedAdam (JIT-built op) for type AdamW on GPU, or
        # DeepSpeedCPUAdam when the optimizer is offloaded.
        ds["optimizer"] = {
            "type": "AdamW",
            "params": {
                "lr": float(p["lr"]),
                "betas": [float(p["adam_beta1"]), float(p["adam_beta2"])],
                "eps": float(p["adam_eps"]),
                "weight_decay": float(p["weight_decay"]),
            },
        }
    else:
        # A client torch optimizer under ZeRO is allowed but flagged "untested".
        ds["zero_allow_untested_optimizer"] = True

    if p.get("autoep_enabled", False):
        # DeepSpeed AutoEP: during deepspeed.initialize() the HF MoE blocks are
        # replaced by AutoEPMoELayer (grouped-GEMM experts + AllToAll dispatch),
        # experts sharded over EP groups of size autoep_size. preset_model None
        # lets DeepSpeed auto-detect the preset from config.model_type.
        ep: Dict[str, Any] = {"enabled": True, "autoep_size": int(p.get("expert_parallel_size", 1))}
        if p.get("autoep_preset"):
            ep["preset_model"] = p["autoep_preset"]
        ds["expert_parallel"] = ep
        if p.get("autoep_compile_non_moe", False):
            ds["compile"] = {"autoep_non_moe": True}

    user = p.get("deepspeed_config") or {}
    if user:
        ds = deep_merge(ds, _to_dict(user))
    return ds


def _as_bool(value: Any, key: str) -> bool:
    """Booleans may arrive as strings from ${ENV:default} substitution."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in ("true", "1", "yes", "on"):
        return True
    if isinstance(value, str) and value.strip().lower() in ("false", "0", "no", "off", ""):
        return False
    if isinstance(value, int):
        return bool(value)
    raise ValueError(f"[deepspeed] {key} must be a boolean, got {value!r}")


def _validate_autoep(p: Dict[str, Any], dp: int, stage: int) -> None:
    ep = p.get("expert_parallel_size", 1)
    ep = 1 if ep is None else int(ep)
    p["expert_parallel_size"] = ep
    p["autoep_enabled"] = _as_bool(p.get("autoep_enabled", False), "autoep_enabled")
    p["autoep_compile_non_moe"] = _as_bool(p.get("autoep_compile_non_moe", False), "autoep_compile_non_moe")
    p["autoep_turbo_deepep"] = _as_bool(p.get("autoep_turbo_deepep", False), "autoep_turbo_deepep")
    p["autoep_turbo_grouped_gemm"] = _as_bool(p.get("autoep_turbo_grouped_gemm", False), "autoep_turbo_grouped_gemm")
    p["turbo_deepep_num_cu"] = int(p.get("turbo_deepep_num_cu", 80) or 80)
    if p["autoep_turbo_grouped_gemm"] and not p["autoep_turbo_deepep"]:
        raise ValueError("[deepspeed] autoep_turbo_grouped_gemm requires autoep_turbo_deepep: true")
    impl = str(p.get("autoep_grouped_gemm_impl", "turbo") or "turbo").strip().lower()
    if impl not in ("turbo", "gmm"):
        raise ValueError(f"[deepspeed] autoep_grouped_gemm_impl must be 'turbo' or 'gmm', got {impl!r}")
    p["autoep_grouped_gemm_impl"] = impl
    if ep < 1:
        raise ValueError(f"[deepspeed] expert_parallel_size must be >= 1, got {ep}")
    if ep > 1 and not p["autoep_enabled"]:
        raise ValueError("[deepspeed] expert_parallel_size > 1 requires autoep_enabled: true (DeepSpeed AutoEP)")
    if not p["autoep_enabled"]:
        for key in ("autoep_compile_non_moe", "autoep_turbo_deepep"):
            if p[key]:
                raise ValueError(f"[deepspeed] {key} requires autoep_enabled: true")
        return
    if p["autoep_turbo_deepep"] and ep == 1:
        raise ValueError("[deepspeed] autoep_turbo_deepep needs expert_parallel_size > 1")
    if dp % ep != 0:
        raise ValueError(f"[deepspeed] data_parallel_size ({dp}) must be divisible by expert_parallel_size ({ep})")
    hf = p.get("hf_config") or {}
    num_experts = next((hf[k] for k in ("num_experts", "num_local_experts", "n_routed_experts") if hf.get(k)), None)
    if num_experts is not None and int(num_experts) % ep != 0:
        raise ValueError(f"[deepspeed] number of experts ({num_experts}) must be divisible by expert_parallel_size ({ep})")
    if p.get("autoep_compile_non_moe", False) and stage == 3:
        raise ValueError("[deepspeed] autoep_compile_non_moe supports ZeRO stages 0-2 only")


def _validate_benchmark_controls(p: Dict[str, Any]) -> None:
    """Opt-in controls for like-for-like comparisons with the Megatron backend.

    * mock_data_replay_dir: replay the exact micro-batches a Megatron run consumed
      (``<dir>/rank<R>.pt`` written by the Megatron ``dump_batches`` patch).
    * moe_router_force_load_balancing (+ _type "uniform"): Megatron's benchmark
      routing -- router logits replaced by N(0,1) noise with a straight-through
      gradient (Megatron ``RandomSTE``), then normal top-k.
    * moe_routing_stats: log routing balance with the backend-agnostic
      ``primus.core.utils.moe_routing_stats`` (same code as the Megatron patch).
    """
    p.setdefault("mock_data_replay_dir", None)
    p.setdefault("mock_data_eod_token", None)
    p["moe_routing_stats"] = _as_bool(p.get("moe_routing_stats", False), "moe_routing_stats")
    p["moe_router_force_load_balancing"] = _as_bool(
        p.get("moe_router_force_load_balancing", False), "moe_router_force_load_balancing"
    )
    p.setdefault("moe_router_force_load_balancing_type", "uniform")
    p.setdefault("moe_router_force_bias_dir", None)
    if p["moe_router_force_bias_dir"] and not p["moe_router_force_load_balancing"]:
        raise ValueError("[deepspeed] moe_router_force_bias_dir requires moe_router_force_load_balancing: true")
    if p["moe_router_force_load_balancing"] and p["moe_router_force_load_balancing_type"] not in ("uniform", "even"):
        raise ValueError("[deepspeed] moe_router_force_load_balancing_type must be 'uniform' or 'even'")
    if p["moe_router_force_load_balancing_type"] == "even" and p.get("moe_router_force_bias_dir"):
        raise ValueError("[deepspeed] moe_router_force_bias_dir cannot be combined with 'even' routing")
    # Loss: "hf" = transformers ForCausalLMLoss (materializes fp32 logits); "te_fused" = Transformer
    # Engine parallel_cross_entropy on the bf16 logits with in-place gradient (Megatron's
    # cross_entropy_fusion_impl: te), which is what lets micro-batch 8 fit.
    p.setdefault("loss_impl", "hf")
    if p["loss_impl"] not in ("hf", "te_fused"):
        raise ValueError(f"[deepspeed] loss_impl must be 'hf' or 'te_fused', got {p['loss_impl']!r}")
    for key in ("moe_routing_stats", "moe_router_force_load_balancing"):
        if p[key] and not p.get("autoep_enabled"):
            raise ValueError(f"[deepspeed] {key} requires autoep_enabled: true (hooks the AutoEP router)")
    if p["mock_data_replay_dir"] and p["mock_data_eod_token"] is None:
        raise ValueError("[deepspeed] mock_data_replay_dir needs mock_data_eod_token (Megatron masks EOD in the loss)")


def build_deepspeed_args(params: Any, world_size: Optional[int] = None) -> SimpleNamespace:
    """Validate params and build the backend args namespace (see module docstring)."""
    p = _to_dict(params)

    for key in ("train_iters", "micro_batch_size", "global_batch_size", "seq_length", "lr"):
        if p.get(key) is None:
            raise ValueError(f"[deepspeed] '{key}' must be set")

    if not p.get("hf_config") and not p.get("hf_model_name_or_path"):
        raise ValueError("[deepspeed] model config needs 'hf_config' (with model_type) or 'hf_model_name_or_path'")
    if p.get("hf_config") and not p.get("hf_model_name_or_path") and "model_type" not in p["hf_config"]:
        raise ValueError("[deepspeed] 'hf_config' must contain 'model_type' when 'hf_model_name_or_path' is unset")

    p["hf_load_pretrained_weights"] = _as_bool(p.get("hf_load_pretrained_weights", False), "hf_load_pretrained_weights")
    if p["hf_load_pretrained_weights"] and not p.get("hf_model_name_or_path"):
        raise ValueError("[deepspeed] hf_load_pretrained_weights needs hf_model_name_or_path (an HF id or local checkpoint dir)")
    stage = int(p.get("zero_stage", 2))
    if stage not in VALID_ZERO_STAGES:
        raise ValueError(f"[deepspeed] zero_stage must be one of {VALID_ZERO_STAGES}, got {stage}")
    p["zero_stage"] = stage
    if p["hf_load_pretrained_weights"] and stage == 3:
        raise ValueError("[deepspeed] hf_load_pretrained_weights is not supported with zero_stage 3")

    impl = p.get("optimizer_impl", "deepspeed")
    if impl not in VALID_OPTIMIZER_IMPLS:
        raise ValueError(f"[deepspeed] optimizer_impl must be one of {VALID_OPTIMIZER_IMPLS}, got {impl!r}")
    p["optimizer_impl"] = impl

    style = p.get("lr_decay_style", "cosine")
    if style not in VALID_LR_DECAY_STYLES:
        raise ValueError(f"[deepspeed] lr_decay_style must be one of {VALID_LR_DECAY_STYLES}, got {style!r}")
    p["lr_decay_style"] = style

    for key in ("zero_offload_optimizer", "zero_offload_param"):
        if p.get(key) not in VALID_OFFLOAD_DEVICES:
            raise ValueError(f"[deepspeed] {key} must be one of {VALID_OFFLOAD_DEVICES}, got {p.get(key)!r}")
    if p.get("zero_offload_param") not in (None, "none") and stage != 3:
        raise ValueError("[deepspeed] zero_offload_param requires zero_stage 3")

    if p.get("bf16", True) and p.get("fp16", False):
        raise ValueError("[deepspeed] bf16 and fp16 are mutually exclusive")

    if not p.get("mock_data", True):
        raise NotImplementedError(
            "[deepspeed] only mock_data: true is supported so far (real datasets are not wired up yet)"
        )

    # Shared defaults for keys a module config may omit.
    p.setdefault("min_lr", 0.0)
    p.setdefault("lr_warmup_iters", 0)
    if p.get("lr_decay_iters") is None:
        p["lr_decay_iters"] = p["train_iters"]
    p.setdefault("weight_decay", 0.0)
    p.setdefault("adam_beta1", 0.9)
    p.setdefault("adam_beta2", 0.999)
    p.setdefault("adam_eps", 1e-8)
    p.setdefault("seed", 1234)
    p.setdefault("log_interval", 1)
    p.setdefault("log_avg_skip_iterations", 2)
    p["profile"] = _as_bool(p.get("profile", False), "profile")
    p.setdefault("profile_ranks", [0])
    p.setdefault("profile_step_start", 10)
    p.setdefault("profile_step_end", 12)
    p.setdefault("profile_dir", None)
    p["profile_record_shapes"] = _as_bool(p.get("profile_record_shapes", False), "profile_record_shapes")
    p.setdefault("profile_table_rows", 60)
    if p["profile"] and not 1 <= int(p["profile_step_start"]) < int(p["profile_step_end"]):
        raise ValueError("[deepspeed] profile needs 1 <= profile_step_start < profile_step_end")

    dp = _world_size(world_size)
    mbs, gbs = int(p["micro_batch_size"]), int(p["global_batch_size"])
    if gbs % (mbs * dp) != 0:
        raise ValueError(
            f"[deepspeed] global_batch_size ({gbs}) must be divisible by "
            f"micro_batch_size ({mbs}) * data_parallel_size ({dp})"
        )
    gas = gbs // (mbs * dp)

    _validate_autoep(p, dp, stage)
    _validate_benchmark_controls(p)

    p["ds_config"] = build_ds_config(p, dp, gas)
    p["data_parallel_size"] = dp
    p["gradient_accumulation_steps"] = gas
    return SimpleNamespace(**p)


def lr_at_step(step: int, args: Any) -> float:
    """Megatron-compatible LR schedule (linear warmup, then constant/linear/cosine decay).

    ``step`` is the number of optimizer steps already taken (0 for the first
    iteration), matching Megatron's ``OptimizerParamScheduler.get_lr``.
    """
    import math

    max_lr, min_lr = float(args.lr), float(args.min_lr)
    warmup, decay = int(args.lr_warmup_iters), int(args.lr_decay_iters)

    if warmup > 0 and step <= warmup:
        return max_lr * step / warmup
    if args.lr_decay_style == "constant":
        return max_lr
    if step > decay:
        return min_lr
    ratio = (step - warmup) / max(1, decay - warmup)
    if args.lr_decay_style == "linear":
        coeff = 1.0 - ratio
    else:  # cosine
        coeff = 0.5 * (math.cos(math.pi * ratio) + 1.0)
    return min_lr + coeff * (max_lr - min_lr)
