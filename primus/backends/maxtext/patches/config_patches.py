###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MaxText config schema patch: the config keys Primus adds to MaxText.

MaxText's ``pyconfig`` rejects keys that are not fields of ``types.MaxTextConfig``,
so every Primus-only MaxText config key is added here. From ROCm/maxtext release/v26.10:

- ``expert_balance`` (38d321cff)
- ``jax_distributed_heartbeat_timeout_seconds`` (6d3eab29e)
- ``moe_weights_on_activation`` (Primus, ``moe_routing_patches.py``)
- ``use_turbo_grouped_gemm`` / ``turbo_grouped_gemm_backend`` / ``turbo_grouped_gemm_quant``
  plus their validation (a1efcbc98 .. 2fb48f50e)
- ``use_turbo_attention`` (Primus-Turbo FlyDSL packed attention, see ``maxtext.attention.turbo_flydsl_packed``)
- ``use_turbo_deepep_dispatch`` / ``turbo_deepep_num_cu`` / ``turbo_deepep_fp8_dispatch`` /
  ``turbo_deepep_fused_permute`` (Primus-Turbo DeepEP, see ``maxtext.moe.turbo_deepep``) plus their validation

The fields live on a ``MaxTextConfig`` subclass that becomes the default
``config_class`` of ``pyconfig``. Fields that the installed MaxText already
defines are left alone, so the patch is a no-op on a MaxText that carries them.
"""

from typing import Literal

from primus.core.patches import PatchContext, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

_PATCH_ID = "maxtext.config.primus_fields"
_PREFIX = f"[Patch:{_PATCH_ID}]"

_TURBO_BACKEND_MODULES = {
    "ck": "primus_turbo.jax.lax.grouped_gemm",
    "hipblaslt": "primus_turbo.jax.lax.grouped_gemm_hipblaslt",
    "flydsl": "primus_turbo.jax.lax.grouped_gemm_flydsl",
}


def _new_fields(Field):
    return {
        "expert_balance": (bool, Field(False, description="Whether to use expert balancing.")),
        "use_turbo_grouped_gemm": (
            bool,
            Field(
                False,
                description="Use Primus-Turbo grouped GEMM for MoE sparse matmul. "
                "Requires sparse_matmul=True and megablox=False. "
                "Requires the primus_turbo package to be installed.",
            ),
        ),
        "turbo_grouped_gemm_quant": (
            Literal["bf16", "fp8"],
            Field(
                "bf16",
                description="Quantise the Primus-Turbo grouped GEMM operands to per-tensor float8 (e4m3): "
                "fp8 forward, dA and dW. Backends flydsl and hipblaslt on gfx950.",
            ),
        ),
        "turbo_grouped_gemm_backend": (
            Literal["ck", "hipblaslt", "flydsl"],
            Field(
                "ck",
                description="Primus-Turbo grouped GEMM backend: 'ck' (CK grouped GEMM kernels) or 'hipblaslt' "
                "(one hipBLASLt grouped GEMM launch for all experts, group sizes stay on the device; needs a "
                "primus_turbo build that provides primus_turbo.jax.lax.grouped_gemm_hipblaslt).",
            ),
        ),
        "moe_weights_on_activation": (
            bool,
            Field(
                False,
                description="Dropless MoE with unsharded experts (no expert or tensor parallelism): apply the routing "
                "weights on each token copy's activation before the wo GEMM instead of on its wo output, so the "
                "backward keeps no wo output for the weights' gradient (Primus patch maxtext.moe.weights_on_activation).",
            ),
        ),
        "use_turbo_attention": (
            bool,
            Field(
                False,
                description="With packing: true, run packed (THD) causal training attention on the Primus-Turbo "
                "FlyDSL varlen kernels (gfx950, bf16, head dim 64/128, power-of-two GQA group) instead of "
                "Transformer Engine (Primus patch maxtext.attention.turbo_flydsl_packed). Other attention "
                "(sliding window, sinks, context parallelism, unsupported shapes) stays on Transformer Engine.",
            ),
        ),
        "use_turbo_deepep_dispatch": (
            bool,
            Field(
                False,
                description="Use Primus-Turbo DeepEP for the expert-parallel MoE dispatch/combine instead of "
                "ragged_all_to_all. Requires sparse_matmul=True, bfloat16 and one GPU per process (primus-cli launches "
                "MaxText with torchrun when this is on); the DeepEP groups are runs of ici_expert_parallelism "
                "consecutive processes (8: one node; 16, 32, ...: across nodes). The grouped-GEMM buffer is "
                "ragged_buffer_factor x the balanced size (<= 0: worst case, never drops); pairs over it are "
                "dropped before the dispatch (moe_dropless_fallback='step' replays such steps dropless).",
            ),
        ),
        "turbo_deepep_num_cu": (
            int,
            Field(64, description="Compute units (channels x 2) the DeepEP dispatch/combine kernels use."),
        ),
        "turbo_deepep_fp8_dispatch": (
            bool,
            Field(
                False,
                description="Send the dispatched tokens as FP8 E4M3 with 1x128-block scales (half the dispatch "
                "traffic); they arrive dequantized and the gradients stay bfloat16. Needs emb_dim % 128 == 0 and a "
                "primus_turbo with primus_turbo.jax.lax.moe.moe_dispatch_fp8.",
            ),
        ),
        "turbo_deepep_fused_permute": (
            bool,
            Field(
                True,
                description="Sort the received tokens into the grouped-GEMM layout and sum the expert outputs back "
                "with Primus-Turbo's fused permute / unpermute kernels (when the primus_turbo build provides "
                "primus_turbo.jax.lax.moe.permute_preprocess); False uses XLA sort / gather / reduce.",
            ),
        ),
        "turbo_deepep_recv_token_factor": (
            float,
            Field(
                0.0,
                description="DeepEP receive-buffer rows per GPU as a multiple of its tokens (0: min(tokens x EP, "
                "grouped-GEMM rows), which never drops). Smaller saves memory and the work on unused rows; tokens over "
                "it are dropped before the dispatch. Needs a Primus-Turbo with moe_dispatch(num_worst_tokens).",
            ),
        ),
        "remat_extra_saved_names": (
            list,
            Field(
                default_factory=list,
                description="Checkpoint names saved in addition to those of the minimal* remat policies, e.g. "
                "moe_x_sorted, moe_routing_maps, moe_mlpwi_0, moe_mlpwi_1, mla_q, mla_kv.",
            ),
        ),
        "jax_distributed_heartbeat_timeout_seconds": (
            int,
            Field(
                100,
                description="How long before a missing heartbeat marks a task as dead. "
                "Increase for slow NFS checkpoint restores.",
            ),
        ),
    }


def _validate_turbo_grouped_gemm(config, DType):
    if not config.use_turbo_grouped_gemm:
        return config
    if config.quantization:
        raise ValueError("use_turbo_grouped_gemm is not compatible with quantization.")
    if not config.sparse_matmul:
        raise ValueError("use_turbo_grouped_gemm requires sparse_matmul=True.")
    if config.megablox:
        raise ValueError("use_turbo_grouped_gemm requires megablox=False.")
    if config.use_tokamax_gmm:
        raise ValueError("use_turbo_grouped_gemm requires use_tokamax_gmm=False.")
    if config.dtype not in (DType.BFLOAT16, DType.FLOAT16):
        raise ValueError(f"use_turbo_grouped_gemm requires dtype bfloat16 or float16, got {config.dtype}.")
    try:
        __import__(_TURBO_BACKEND_MODULES[config.turbo_grouped_gemm_backend])
    except ImportError as e:
        raise ValueError(
            f"use_turbo_grouped_gemm with turbo_grouped_gemm_backend={config.turbo_grouped_gemm_backend} "
            "requires a primus_turbo package that provides it."
        ) from e
    return config


def _validate_turbo_deepep(config, DType, DecoderBlockType):
    if not config.use_turbo_deepep_dispatch:
        return config
    from primus.backends.maxtext.kernels import turbo_deepep

    prefix = "use_turbo_deepep_dispatch"
    if not turbo_deepep.PATCHED:
        raise ValueError(
            f"{prefix} needs the maxtext.moe.turbo_deepep patch, which this MaxText does not support."
        )
    if not config.sparse_matmul:
        raise ValueError(f"{prefix} requires sparse_matmul=True.")
    if config.dtype != DType.BFLOAT16:
        raise ValueError(f"{prefix} requires dtype=bfloat16, got {config.dtype}.")
    if config.use_ring_of_experts:
        raise ValueError(f"{prefix} is not compatible with use_ring_of_experts.")
    if config.num_moe_emb_chunks > 0:
        raise ValueError(f"{prefix} does not support num_moe_emb_chunks > 0.")
    if config.decoder_block == DecoderBlockType.LLAMA4:
        raise ValueError(f"{prefix} does not support the Llama4 MoE routing.")
    if config.ici_tensor_parallelism * config.dcn_tensor_parallelism > 1:
        raise ValueError(f"{prefix} does not support tensor parallelism.")
    if config.dcn_expert_parallelism > 1:
        raise ValueError(
            f"{prefix} takes expert parallelism from ici_expert_parallelism over one-GPU processes "
            "(dcn_expert_parallelism must be 1; for EP across nodes set ici_expert_parallelism to 16, 32, ...)."
        )
    if config.moe_dropless_fallback == "layer":
        raise ValueError(f"{prefix} supports moe_dropless_fallback None or 'step', not 'layer'.")
    import jax

    if jax.local_device_count() != 1:
        raise ValueError(
            f"{prefix} needs one GPU per process ({jax.local_device_count()} visible): primus-cli launches MaxText "
            "with torchrun when DeepEP is on (Primus-Turbo's in-process DeepEP mode is not supported)."
        )
    num_ep, nproc = config.ici_expert_parallelism, jax.process_count()
    if num_ep < 2 or nproc % num_ep:
        raise ValueError(
            f"{prefix} needs ici_expert_parallelism >= 2 dividing the number of processes, got "
            f"ici_expert_parallelism={num_ep}, {nproc} processes."
        )
    if num_ep > 8 and num_ep % 8:
        raise ValueError(
            f"{prefix}: expert parallelism across nodes needs whole nodes (a multiple of 8), got {num_ep}."
        )
    if num_ep > 8 and config.turbo_deepep_num_cu > 32:
        # more CUs: the internode kernels stall (160) or fault (48, 64: HSA_STATUS_ERROR_MEMORY_FAULT); Megatron
        # enforces the same limit
        raise ValueError(
            f"{prefix}: DeepEP across nodes needs turbo_deepep_num_cu <= 32, got {config.turbo_deepep_num_cu}."
        )
    if config.num_slices > 1:
        raise ValueError(
            f"{prefix} lays the mesh out over one-GPU processes as one slice (num_slices: 1, other axes in ici_*), "
            f"got num_slices={config.num_slices}."
        )
    if config.num_experts % config.ici_expert_parallelism != 0:
        raise ValueError(f"{prefix} requires num_experts divisible by ici_expert_parallelism.")
    try:
        import primus_turbo.jax.lax.moe as turbo_moe
    except ImportError as e:
        raise ValueError(f"{prefix} requires a primus_turbo build with the DeepEP JAX bindings.") from e
    if config.turbo_deepep_recv_token_factor:
        if not 1.0 < config.turbo_deepep_recv_token_factor <= config.ici_expert_parallelism:
            raise ValueError(
                f"turbo_deepep_recv_token_factor must be in (1, ici_expert_parallelism], "
                f"got {config.turbo_deepep_recv_token_factor}."
            )
        if not turbo_deepep._sized_recv_api():
            raise ValueError(
                "turbo_deepep_recv_token_factor requires a Primus-Turbo with moe_dispatch(num_worst_tokens=...)."
            )
    if config.turbo_deepep_fp8_dispatch:
        if not hasattr(turbo_moe, "moe_dispatch_fp8"):
            raise ValueError("turbo_deepep_fp8_dispatch requires primus_turbo.jax.lax.moe.moe_dispatch_fp8.")
        if config.emb_dim % 128:
            raise ValueError(f"turbo_deepep_fp8_dispatch requires emb_dim % 128 == 0, got {config.emb_dim}.")
    # DeepEP's setup exchanges IPC handles between the processes, so it must run eagerly, before tracing
    turbo_deepep.setup(config.emb_dim, config.turbo_deepep_num_cu, config.ici_expert_parallelism)
    return config


def _validate_moe_dropless_fallback_deepep(orig):
    """MaxText allows moe_dropless_fallback='step' only on the ring-of-experts ragged-sort path; DeepEP supports it too."""

    def validate_moe_dropless_fallback(self):
        if not (self.use_turbo_deepep_dispatch and self.moe_dropless_fallback == "step"):
            return orig(self)
        if self.ragged_buffer_factor <= 0:
            raise ValueError("moe_dropless_fallback='step' requires ragged_buffer_factor > 0.0.")
        if self.enable_diloco or self.compiled_trainstep_file:
            raise ValueError(
                "moe_dropless_fallback='step' is not supported with enable_diloco or compiled_trainstep_file."
            )
        if self.optimizer_memory_host_offload or self.parameter_memory_host_offload:
            raise ValueError("moe_dropless_fallback='step' is not supported with host offload.")

    return validate_moe_dropless_fallback


def _validate_rrbf_probe_deepep(orig):
    """MaxText allows log_required_ragged_buffer_factor only on the ring-of-experts path; DeepEP reports it too."""

    def validate_retry_dropless_first_steps_and_first_phase_buffer(self):
        if not (self.use_turbo_deepep_dispatch and self.log_required_ragged_buffer_factor):
            return orig(self)
        object.__setattr__(self, "log_required_ragged_buffer_factor", False)
        try:
            return orig(self)
        finally:
            object.__setattr__(self, "log_required_ragged_buffer_factor", True)

    return validate_retry_dropless_first_steps_and_first_phase_buffer


def _rebind_default_config_class(pyconfig, old_cls, new_cls) -> None:
    for name in ("initialize", "initialize_pydantic", "_initialize_pydantic", "_prepare_for_pydantic"):
        fn = getattr(pyconfig, name, None)
        if fn is None or not fn.__defaults__:
            continue
        fn.__defaults__ = tuple(new_cls if d is old_cls else d for d in fn.__defaults__)


@register_patch(
    patch_id=_PATCH_ID,
    backend="maxtext",
    phase="setup",
    description="Add the Primus MaxText config keys (expert_balance, heartbeat timeout, turbo grouped GEMM, turbo DeepEP, MoE weights on activation) to MaxTextConfig",
    condition=lambda ctx: True,
    priority=10,
)
def patch_maxtext_config_fields(ctx: PatchContext) -> None:
    del ctx
    try:
        from maxtext.configs import pyconfig, types
    except ImportError as e:
        warning_rank_0(f"{_PREFIX} maxtext.configs not importable (legacy MaxText layout?); skipped: {e}")
        return

    from pydantic import create_model
    from pydantic.fields import Field
    from pydantic.functional_validators import model_validator

    base_cls = types.MaxTextConfig
    if getattr(base_cls, "__primus_fields__", False):
        return
    missing = {k: v for k, v in _new_fields(Field).items() if k not in base_cls.model_fields}
    if not missing:
        log_rank_0(f"{_PREFIX} MaxTextConfig already defines every Primus key; not patched.")
        return

    validators = {}
    if "use_turbo_grouped_gemm" in missing:
        validators["_primus_validate_turbo_grouped_gemm"] = model_validator(mode="after")(
            lambda self: _validate_turbo_grouped_gemm(self, types.DType)
        )

    if "use_turbo_deepep_dispatch" in missing:
        validators["_primus_validate_turbo_deepep"] = model_validator(mode="after")(
            lambda self: _validate_turbo_deepep(self, types.DType, types.DecoderBlockType)
        )

    new_cls = create_model(
        "MaxTextConfig",
        __base__=base_cls,
        __module__=base_cls.__module__,
        __validators__=validators,
        **missing,
    )
    if "use_turbo_deepep_dispatch" in missing and hasattr(base_cls, "validate_moe_dropless_fallback"):
        new_cls.validate_moe_dropless_fallback = _validate_moe_dropless_fallback_deepep(
            base_cls.validate_moe_dropless_fallback
        )
    if "use_turbo_deepep_dispatch" in missing and hasattr(
        base_cls, "validate_retry_dropless_first_steps_and_first_phase_buffer"
    ):
        new_cls.validate_retry_dropless_first_steps_and_first_phase_buffer = _validate_rrbf_probe_deepep(
            base_cls.validate_retry_dropless_first_steps_and_first_phase_buffer
        )
    new_cls.__qualname__ = base_cls.__qualname__
    new_cls.__primus_fields__ = True
    _rebind_default_config_class(pyconfig, base_cls, new_cls)
    types.MaxTextConfig = new_cls
    log_rank_0(f"{_PREFIX} Added MaxTextConfig fields: {sorted(missing)}")
