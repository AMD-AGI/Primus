"""Configure the opt-in fixed-loop TorchTitan TrainSpec."""

from copy import deepcopy
from dataclasses import asdict, replace
from itertools import count

from primus.looped import FixedLoop

_registration_ids = count()


def configure_fixed_loop(job_config, *, apply_model_args_overrides=None):
    """Register the job's model variant before the trainer builds its process mesh."""
    config = getattr(job_config, "loop", None)
    if config is None:
        return job_config, None

    from torchtitan.protocols import train_spec
    from torchtitan.tools.logging import logger

    from primus.backends.torchtitan.models.fixed_loop import (
        LoopedDeepSeekV3,
        LoopedGptOss,
        LoopedLlama3,
        LoopedLlama4,
        LoopedQwen3,
    )

    loop = FixedLoop(**config)
    model = job_config.model
    variants = {
        "deepseek_v3": LoopedDeepSeekV3,
        "gpt_oss": LoopedGptOss,
        "llama3": LoopedLlama3,
        "llama4": LoopedLlama4,
        "qwen3": LoopedQwen3,
    }
    if model.name not in variants:
        raise ValueError(f"Fixed loops support these TorchTitan models: {', '.join(variants)}")
    parallelism = job_config.parallelism
    for axis in ("pipeline", "tensor", "context", "expert", "expert_tensor"):
        field = f"{axis}_parallel_degree"
        if getattr(parallelism, field) != 1:
            raise ValueError(f"Fixed loops require parallelism.{field}=1")
    if job_config.training.mixed_precision_param != "bfloat16" or job_config.training.dtype != "float32":
        raise ValueError(
            "Fixed loops require training.dtype=float32 and training.mixed_precision_param=bfloat16"
        )
    if set(model.converters) - {"primus_turbo"}:
        raise ValueError("Fixed loops support only the primus_turbo model converter")
    if job_config.compile.enable or job_config.training.enable_cpu_offload:
        raise ValueError("Fixed loops require compile and CPU offload to be disabled")
    if job_config.activation_checkpoint.mode not in ("none", "full"):
        raise ValueError("Fixed loops support activation_checkpoint.mode=none or full")
    if job_config.optimizer.early_step_in_backward:
        raise ValueError("Fixed loops require the optimizer to step after backward")
    if "train_state" in job_config.checkpoint.exclude_from_loading:
        raise ValueError("Fixed-loop training resume requires train_state validation")

    base_name = model.name
    base_spec = train_spec.get_train_spec(base_name)
    if model.flavor not in base_spec.model_args:
        raise ValueError(f"TorchTitan has no {base_name} flavor {model.flavor!r} at the current pin")
    model_args = deepcopy(base_spec.model_args[model.flavor])
    if apply_model_args_overrides is not None:
        apply_model_args_overrides(model_args, job_config)
    if base_name == "qwen3" and model_args.moe_enabled:
        raise ValueError("Fixed-loop Qwen3 requires a dense flavor")
    loop.layer_order(model_args.n_layers)
    model_args.fixed_loop = loop
    adapted_name = f"primus_fixed_loop_{base_name}_{next(_registration_ids)}"
    train_spec.register_train_spec(
        adapted_name,
        replace(
            base_spec,
            model_cls=variants[base_name],
            model_args={model.flavor: model_args},
            pipelining_fn=None,
        ),
    )
    adapted_job = deepcopy(job_config)
    adapted_job.model.name = adapted_name
    if loop.num_core_visits > 1:
        logger.warning(
            "Fixed-loop runs report TorchTitan's physical-depth FLOPs estimate. "
            "TFLOPS and MFU omit extra core visits."
        )
    return adapted_job, {"backbone": base_name, "flavor": model.flavor, **asdict(loop)}
