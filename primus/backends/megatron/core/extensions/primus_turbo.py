###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
from __future__ import annotations

import copy
import gc
import inspect
import os
import types
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from typing import Callable, Iterable, List, Optional, Tuple, Union

import primus_turbo.pytorch as primus_turbo_torch
import torch
import torch.distributed as dist
import transformer_engine as te
from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEGroupedLinear,
    TELayerNormColumnParallelLinear,
    TELinear,
    TERowParallelLinear,
    condition_init_method,
)

try:
    from megatron.core.extensions.transformer_engine import (
        TEQuantizationParams,
        TEQuantizationRecipe,
    )
except ImportError:

    class TEQuantizationParams:  # Bridge Megatron-LM has no TE quantization config types
        pass

    class TEQuantizationRecipe:
        pass


from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import (
    get_context_parallel_group,
    get_hierarchical_context_parallel_groups,
    get_tensor_model_parallel_group,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.moe.token_dispatcher import MoETokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
from megatron.core.utils import get_pg_size

try:
    from megatron.core.transformer.utils import (
        is_layer_window_attention as _is_layer_window_attention,
    )
except ImportError:  # Megatron-core without per-layer window patterns

    def _is_layer_window_attention(window_size, window_attn_skip_freq, layer_number):
        if not window_size:
            return False
        if window_attn_skip_freq is None:
            return True
        if isinstance(window_attn_skip_freq, int):
            return layer_number % window_attn_skip_freq != 0
        return bool(window_attn_skip_freq[layer_number - 1])


from megatron.training.global_vars import get_args

# QuantizedTensor / QuantizedTensorPair are only used in the FP8/FP4 weight
# quantization paths (added in PR #735).  Older primus_turbo 0.2.0 builds shipped
# in the rocm/primus v26.2 / v26.3 containers do not export them yet.  Keep the
# module importable so the BF16 turbo attention / linear paths still work, and only
# fail (with a clear AttributeError on None) if an FP8 quantization path is hit.
try:
    from primus_turbo.pytorch.core import QuantizedTensor as PrimusTurboQuantizedTensor
    from primus_turbo.pytorch.core import (
        QuantizedTensorPair as PrimusTurboQuantizedTensorPair,
    )
except (ImportError, ModuleNotFoundError):
    PrimusTurboQuantizedTensor = None
    PrimusTurboQuantizedTensorPair = None

# ScalingRecipe was renamed to MXScalingRecipe in primus_turbo 0.2.0; keep a fallback
# alias so the module imports against both old and new builds.
try:
    from primus_turbo.pytorch.core.low_precision import ScalingRecipe
except (ImportError, ModuleNotFoundError):
    from primus_turbo.pytorch.core.low_precision import MXScalingRecipe as ScalingRecipe

try:
    from primus_turbo.pytorch.core.quantized_tensor import create_quantized_weight
except (ImportError, ModuleNotFoundError):
    create_quantized_weight = None

from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingStrategy,
    check_fp8_support,
    check_mxfp4_support,
    check_mxfp8_support,
    float4_e2m1fn_x2,
    float8_e4m3,
)
from torch import Tensor

# Imported from .constants (not .fp8) for TransformerEngine >= 2.12 compat;
# the symbol moved out of transformer_engine.pytorch.fp8 in that release.
from transformer_engine.pytorch.constants import dist_group_type
from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, Recipe

from primus.core.pipeline_parallel.handler.offload_handler import OFFLOAD_BUFFER

try:
    pass

    _HAVE_TRITON = True
except (ImportError, ModuleNotFoundError):
    _HAVE_TRITON = False

from primus.backends.megatron.core.extensions._triton.inplace_add import (
    inplace_add_triton_,
)
from primus.core.utils.gpu_arch import is_gfx1250
from primus.core.utils.module_utils import warning_rank_0
from primus.core.utils.turbo_capability import turbo_has

_dummy_wgrads = {}

# Call signatures the xAttention kernels have served, each logged once: turbo_attention_backend
# being xattention does not show that a model's attention actually goes through this class.
_xattention_served = set()

# A fused RMSNorm producer attaches raw MXFP4 buffers to its (deliberately
# unwritten) BF16 autograd carrier. The next ColumnParallelLinear consumes the
# payload exactly once. Keeping this on the tensor, rather than in an id-keyed
# cache, makes ownership and lifetime follow the actual QKV input.
_FUSED_MXFP4_ACTIVATION_ATTR = "_primus_fused_mxfp4_activation"
_LOGGED_FUSED_MXFP4_CONSUMER = False


def can_consume_fused_mxfp4_activation(module) -> bool:
    """Whether ``module`` can consume the GPT-OSS fused activation payload."""
    if PrimusTurboQuantizedTensor is None or PrimusTurboQuantizedTensorPair is None:
        return False
    if not isinstance(
        module,
        (PrimusTurboColumnParallelLinear, PrimusTurboLayerNormColumnParallelLinear),
    ):
        return False
    if (
        isinstance(module, PrimusTurboLayerNormColumnParallelLinear)
        and module.config.normalization != "RMSNorm"
    ):
        return False
    if _use_split_wgrad_op():
        return False
    # This probe runs immediately before the module's own forward, outside its
    # per-module quantization context. Enter the same context briefly so the
    # decision reflects this linear's recipe rather than stale global state.
    with _get_fp8_autocast_for_quant_params(module.te_quant_params, module.training):
        if not PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
            return False
        quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
        if quant_config is None or not quant_config.mxfp4_scaling():
            return False
        config = quant_config.data()
        return (
            not config.use_preshuffle
            and config.granularity == ScalingGranularity.MX_BLOCKWISE
            and config.block_size == 32
            and getattr(config, "scale_rounding_mode", 0) == 2
            and module.in_features == 2880
        )


def attach_fused_mxfp4_activation(
    carrier: torch.Tensor,
    row: torch.Tensor,
    row_scale: torch.Tensor,
    col: torch.Tensor,
    col_scale: torch.Tensor,
) -> None:
    """Attach a single-use, prequantized activation payload to ``carrier``."""
    setattr(carrier, _FUSED_MXFP4_ACTIVATION_ATTR, (row, row_scale, col, col_scale))


def _take_fused_mxfp4_activation(carrier: torch.Tensor):
    payload = getattr(carrier, _FUSED_MXFP4_ACTIVATION_ATTR, None)
    if payload is not None:
        delattr(carrier, _FUSED_MXFP4_ACTIVATION_ATTR)
    return payload


def _bridge_activation_grad(
    carrier: torch.Tensor,
    row: torch.Tensor,
    row_scale: torch.Tensor,
    col: torch.Tensor,
    col_scale: torch.Tensor,
) -> PrimusTurboQuantizedTensorPair:
    """Feed prequantized buffers to GEMM while gradients flow to ``carrier``.

    GEMM differentiates its QuantizedTensor input. This bridge maps that
    gradient onto the fused RMSNorm's BF16 carrier without reading its forward
    bytes, which are intentionally unwritten on the optimized path.
    """

    class _ActivationGradBridge(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, rowwise, colwise):
            return rowwise, colwise

        @staticmethod
        def backward(ctx, grad_rowwise, grad_colwise):
            return grad_rowwise, None, None

    global _LOGGED_FUSED_MXFP4_CONSUMER
    if not _LOGGED_FUSED_MXFP4_CONSUMER:
        warning_rank_0(
            "First fused RMSNorm MXFP4 activation consumed by QKV GEMM: " f"shape={tuple(carrier.shape)}"
        )
        _LOGGED_FUSED_MXFP4_CONSUMER = True

    common = dict(
        shape=carrier.shape,
        orig_dtype=carrier.dtype,
        dest_dtype=float4_e2m1fn_x2,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_rounding_mode=2,
        requires_grad=carrier.requires_grad,
    )
    rowwise = PrimusTurboQuantizedTensor(
        row,
        row_scale,
        scaling_recipe=ScalingRecipe(),
        quantized_axis=-1,
        **common,
    )
    colwise = PrimusTurboQuantizedTensor(
        col,
        col_scale,
        scaling_recipe=ScalingRecipe(use_rht=True),
        quantized_axis=-2,
        **common,
    )
    rowwise, colwise = _ActivationGradBridge.apply(carrier, rowwise, colwise)
    return PrimusTurboQuantizedTensorPair(data=rowwise, data_t=colwise)


try:
    # Primus-Turbo since AMD-AGI/Primus-Turbo#605 caches each environment variable at its first
    # read; set_env() writes os.environ and drops that cached value
    from primus_turbo.common.envs import set_env as _set_turbo_env
except ImportError:  # older Primus-Turbo reads os.environ at every dispatch

    def _set_turbo_env(name: str, value: str) -> None:
        os.environ[name] = value


@lru_cache(maxsize=1)
def _apply_turbo_gemm_backend_env() -> None:
    """Publish ``turbo_gemm_backend`` into the env var Primus-Turbo dispatches on."""
    backend = getattr(get_args(), "turbo_gemm_backend", "default")
    if backend != "default":
        _set_turbo_env("PRIMUS_TURBO_GEMM_BACKEND", backend)
        warning_rank_0(f"Primus-Turbo gemm backend is set to {backend}")


@lru_cache(maxsize=1)
def _apply_turbo_grouped_gemm_backend_env() -> None:
    """Publish ``turbo_grouped_gemm_backend``; see :func:`_apply_turbo_gemm_backend_env`."""
    backend = getattr(get_args(), "turbo_grouped_gemm_backend", "default")
    if backend != "default":
        _set_turbo_env("PRIMUS_TURBO_GROUPED_GEMM_BACKEND", backend)
        warning_rank_0(f"Primus-Turbo grouped gemm backend is set to {backend}")


# turbo_attention_backend value that PrimusTurboAttention serves itself, on xAttention's kernels: it
# is not (yet) one of Primus-Turbo's attention backends.
XATTENTION_BACKEND = "xattention"


def _turbo_attention_backend() -> str:
    """``turbo_attention_backend`` as configured, ``default`` when unset."""
    return str(getattr(get_args(), "turbo_attention_backend", None) or "default").strip()


@lru_cache(maxsize=1)
def _apply_turbo_attention_backend_env() -> None:
    """Publish ``turbo_attention_backend``; see :func:`_apply_turbo_gemm_backend_env`.

    ``default`` leaves ``PRIMUS_TURBO_ATTN_BACKEND`` as the environment has it, and so does
    ``xattention``, which Primus-Turbo does not dispatch.
    """
    backend = _turbo_attention_backend()
    if backend.lower() not in ("default", XATTENTION_BACKEND):
        _set_turbo_env("PRIMUS_TURBO_ATTN_BACKEND", backend)
        warning_rank_0(f"Primus-Turbo attention backend is set to {backend}")


@lru_cache(maxsize=1)
def _warn_xattention_bf16() -> None:
    warning_rank_0(
        "turbo_attention_backend: xattention runs bf16 attention (enable_turbo_attention_float8 is off). "
        "xAttention's bf16 backward has an open issue that returns wrong gradients in a small share of calls "
        "(see xattention_attention.py): watch the loss and the NaN count of this run."
    )


def _is_gfx1250() -> bool:
    """Return True iff the local GPU is a gfx1250 device (:func:`primus.core.utils.gpu_arch.is_gfx1250`).

    Used to route ``main_grad`` accumulation through the single-launch Triton
    in-place add (:func:`inplace_add_triton_`) only on gfx1250, keeping Torch's
    ``add_`` on every other architecture.
    """
    return is_gfx1250()


# The BF16 variable-K (wgrad) backends with a beta = 1 epilogue; CK has none, FlyDSL see below.
_BF16_WGRAD_ACCUM_BACKENDS = ("TRITON", "HIPBLASLT")


def _flydsl_bf16_wgrad_can_accumulate(main_grad: Optional[torch.Tensor]) -> bool:
    """FlyDSL's BF16 variable-K wgrad adds into ``main_grad`` on gfx1250 only, into a buffer of whole
    256 x 256 output tiles that the Primus-Turbo build's accumulate gate admits: an fp32 one, or another
    dtype (a bf16 one, added in one rounding) from the build whose gate takes ``out_dtype``."""
    if not (_is_gfx1250() and isinstance(main_grad, torch.Tensor)):
        return False
    if main_grad.dim() < 2 or main_grad.shape[-2] % 256 or main_grad.shape[-1] % 256:
        return False
    # A build that says it has the gate but does not export it fails here instead of quietly
    # keeping the separate add.
    if not turbo_has("grouped_gemm.flydsl.bf16.wgrad_accum", "gfx1250"):
        return False
    from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
        grouped_gemm_bf16_variable_k_accum_supported as gate,
    )

    rows, cols = main_grad.shape[-2], main_grad.shape[-1]
    if main_grad.dtype == torch.float32:
        return bool(gate(rows, cols))
    if "out_dtype" not in inspect.signature(gate).parameters:
        return False
    return bool(gate(rows, cols, out_dtype=main_grad.dtype))


def _grouped_wgrad_accum_fusion(config) -> bool:
    """``turbo_grouped_gemm_wgrad_accum_fusion``, where null follows ``gradient_accumulation_fusion``."""
    try:
        flag = getattr(get_args(), "turbo_grouped_gemm_wgrad_accum_fusion", None)
    except AssertionError:  # Megatron's args are not initialized (e.g. a unit test)
        flag = None
    return bool(getattr(config, "gradient_accumulation_fusion", False) if flag is None else flag)


def _low_precision_wgrad_accum_fusion(config) -> bool:
    """``turbo_gemm_wgrad_accum_fusion``, where null follows ``gradient_accumulation_fusion``."""
    try:
        flag = getattr(get_args(), "turbo_gemm_wgrad_accum_fusion", None)
    except AssertionError:  # Megatron's args are not initialized (e.g. a unit test)
        flag = None
    return bool(getattr(config, "gradient_accumulation_fusion", False) if flag is None else flag)


def _bf16_grouped_wgrad_can_accumulate(main_grad: Optional[torch.Tensor] = None) -> bool:
    """Whether Primus-Turbo's BF16 grouped-GEMM wgrad can add into ``main_grad``.

    Asks Turbo's backend manager, which reads ``turbo_grouped_gemm_backend`` from the env var it is
    published to (and any in-code setting) the way Turbo's dispatch does. Not cached: the setting
    can change after the model is built.

    - No backend set: the dispatcher picks one that can accumulate.
    - A pinned backend: only those in ``_BF16_WGRAD_ACCUM_BACKENDS`` can, and FlyDSL where
      :func:`_flydsl_bf16_wgrad_can_accumulate` admits ``main_grad``; Turbo raises rather than fall back
      from a pinned backend.
    - Auto-tune, per op or global: older Primus-Turbo builds tune the accumulating wgrad on
      ``main_grad`` itself, or reuse a backend tuned for an overwriting wgrad of the same shapes,
      and Primus cannot tell the builds apart.
    """
    try:
        from primus_turbo.pytorch.core.backend import (
            GlobalBackendManager,
            PrecisionType,
        )

        choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)
        global_auto_tune = GlobalBackendManager.auto_tune_enabled()
    except (ImportError, AttributeError, TypeError):
        # an older Primus-Turbo without per-precision backend choices: it pins nothing that cannot
        # accumulate, so the fusion stays as gradient_accumulation_fusion set it
        return True
    if global_auto_tune or getattr(choice, "auto_tune", False):
        return False
    # an older Primus-Turbo returns the BackendType itself
    backend = getattr(choice, "backend", choice)
    name = getattr(backend, "name", None)
    if name == "FLYDSL":
        return _flydsl_bf16_wgrad_can_accumulate(main_grad)
    return backend is None or name in _BF16_WGRAD_ACCUM_BACKENDS


@lru_cache(maxsize=1)
def _turbo_mx_wgrad_accum_supported() -> Optional[Callable]:
    """Primus-Turbo's ``mx_wgrad_accum_supported(grouped, main_grad)``, or None from one without it."""
    try:
        from primus_turbo.pytorch.ops import mx_wgrad_accum_supported
    except ImportError:
        return None
    return mx_wgrad_accum_supported


@lru_cache(maxsize=1)
def _warn_mxfp8_wgrad_not_fused() -> None:
    warning_rank_0("MXFP8 wgrad: Primus-Turbo does not add it into main_grad here; keeping the separate add.")


def _mxfp8_wgrad_can_accumulate(weight: torch.Tensor, grouped: bool) -> bool:
    """Whether the MXFP8 wgrad of ``weight`` is fused into its ``main_grad`` (beta=1): on gfx1250, where
    Primus-Turbo says its wgrad GEMM (the grouped one for the experts' weight stack, ``grouped``) adds into this
    ``main_grad``. Other archs keep the framework's separate add, and so does a Primus-Turbo that cannot be asked
    or declines (said once)."""
    main_grad = getattr(weight, "main_grad", None)
    if not isinstance(main_grad, torch.Tensor) or not _is_gfx1250():
        return False
    supported = _turbo_mx_wgrad_accum_supported()
    if supported is not None and supported(grouped, main_grad):
        return True
    _warn_mxfp8_wgrad_not_fused()
    return False


def _get_dummy_wgrad(shape: list, dtype: torch.dtype, zero=False) -> torch.Tensor:
    """Returns a dummy tensor of given shape.

    Supports arbitrary rank (2D for plain Linear weights, 3D for stacked
    grouped-linear weights ``(num_gemms, out_features, in_features)``, etc.).
    Tensors are cached by ``(shape, dtype)`` so each distinct weight layout
    only allocates one persistent buffer that gets reused across steps.
    """
    global _dummy_wgrads
    key = (tuple(shape), dtype)
    if key not in _dummy_wgrads:
        _dummy_wgrads[key] = torch.empty(
            shape,
            dtype=dtype,
            device="cuda",
            requires_grad=False,
        )
    if zero:
        _dummy_wgrads[key].fill_(0)
    return _dummy_wgrads[key].detach()


def _bridge_weight_grad(
    x: torch.Tensor,
    weight: torch.nn.Parameter,
    weight_buffer: PrimusTurboQuantizedTensorPair,
    fuse_wgrad_accum: bool = False,
):
    """Bridge quantized weight gradient to the original weight's ``main_grad``.

    Must be called **before** the gemm so that in the backward pass the gemm
    backward fires first (producing the real weight gradient) and then
    ``_WeightGradBridge.backward`` receives it, writes it into
    ``weight.main_grad``, and emits a dummy wgrad so that ``weight``'s
    AccumulateGrad / DDP ``register_grad_ready`` hook fires in the correct
    order.

    With ``fuse_wgrad_accum`` the gemm's own beta=1 epilogue accumulates into
    ``weight.main_grad`` instead, so the add here is skipped and only the flag and the
    dummy wgrad remain. The gemm resolves that target off the quantized buffer it is
    handed, so the parameter's accumulation attributes are forwarded onto it below;
    the flag the gemm sets lives on that buffer and does not propagate back to
    ``weight``, which is why the two paths are selected by this argument rather than
    by reading ``grad_added_to_main_grad``.
    """

    class _WeightGradBridge(torch.autograd.Function):

        @staticmethod
        def forward(ctx, x, weight, quantized_weight, quantized_weight_trans):
            ctx.save_for_backward(weight)
            # the transposed copy only feeds the forward GEMM: never a gradient, and autograd would otherwise
            # allocate and zero a weight-sized one for every backward
            ctx.set_materialize_grads(False)
            return x, quantized_weight, quantized_weight_trans

        @staticmethod
        def backward(ctx, grad_x, grad_quantized_weight, grad_quantized_weight_trans):
            (weight,) = ctx.saved_tensors
            assert hasattr(weight, "main_grad"), "weight.main_grad should be set before backward pass."
            assert hasattr(
                weight, "grad_added_to_main_grad"
            ), "weight.grad_added_to_main_grad don't have grad_added_to_main_grad attribute."

            if fuse_wgrad_accum:
                # The gemm accumulated into main_grad already; grad_quantized_weight is
                # the dummy it returns in that case and must not be added on top.
                weight.grad_added_to_main_grad = True
            else:
                # Unconditional: this backward runs once per microbatch, while
                # grad_added_to_main_grad is a per-iteration flag that DDP resets in
                # zero_grad_buffer() before the microbatch loop. The flag means "main_grad
                # already owns this gradient, so the AccumulateGrad hook must not add
                # param.grad on top" -- not "an add already happened". Gating the add on it
                # lands only the first microbatch and silently drops every later one, and
                # the dummy wgrad returned below means they are not recoverable from
                # param.grad either. The fused path above is immune because its beta=1
                # epilogue accumulates on every microbatch regardless of the flag.
                if grad_quantized_weight is None:
                    pass
                elif _is_gfx1250():
                    inplace_add_triton_(weight.main_grad, grad_quantized_weight)
                else:
                    weight.main_grad.add_(grad_quantized_weight)
                weight.grad_added_to_main_grad = True

            return grad_x, _get_dummy_wgrad(list(weight.shape), weight.dtype), None, None

    assert isinstance(
        weight_buffer, PrimusTurboQuantizedTensorPair
    ), "weight_buffer must be a PrimusTurboQuantizedTensorPair"
    assert weight_buffer.data is not None, "weight_buffer.data must not be None"

    x, quantized_weight, quantized_weight_trans = _WeightGradBridge.apply(
        x, weight, weight_buffer.data, weight_buffer.data_t
    )

    if fuse_wgrad_accum:
        # Give the gemm its accumulation target: it resolves main_grad off the pair's
        # `data`, not off the parameter. The transpose cache is only ever a forward
        # operand, so it needs nothing.
        #
        # This cannot move inside _WeightGradBridge.forward. apply() hands back aliases
        # of the tensors forward returned (`out is not q`), so attributes attached
        # either to the inputs or inside forward do not survive onto what the caller --
        # and therefore the gemm -- actually sees.
        quantized_weight.main_grad = weight.main_grad
        quantized_weight.grad_added_to_main_grad = weight.grad_added_to_main_grad

    # wrapper quantized_weight and quantized_weight_trans into PrimusTurboQuantizedTensorPair
    return x, PrimusTurboQuantizedTensorPair(data=quantized_weight, data_t=quantized_weight_trans)


def _fuse_wgrad_accum_pattern(config, weight: torch.Tensor, grouped: bool = False) -> Optional[str]:
    """Resolve the fused weight-gradient accumulation pattern for ``weight``.

    Fusion has the wgrad GEMM accumulate straight into ``weight.main_grad`` through a
    beta=1 epilogue, replacing the separate elementwise add the framework would run
    over the whole gradient buffer. It is driven by ``gradient_accumulation_fusion``, for the
    grouped-GEMM experts (``grouped``) by ``turbo_grouped_gemm_wgrad_accum_fusion``, and for the dense
    GEMMs that quantize (Turbo FP8 / FP4) by ``turbo_gemm_wgrad_accum_fusion``.

    Only the BF16/FP16 GEMMs, the FP8 current-scaling (tensorwise) ones, and
    non-preshuffled MXFP4 GEMMs (FlyDSL ``gemm_fp4_accum_impl``) carry that
    epilogue, and on gfx1250 the MXFP8 GEMMs are fused too
    (:func:`_mxfp8_wgrad_can_accumulate`). FP8 block scaling, MXFP8 elsewhere and
    preshuffled or non-MX FP4 recipes keep the framework's separate add.

    ``weight`` must be the real parameter, not a quantized buffer: the buffer carries
    no ``main_grad``. On the multi-microbatch path the parameter's attributes are
    forwarded onto the buffer by :func:`_bridge_weight_grad`, which also stands its own
    accumulation down so the two never both write ``main_grad``.
    """
    turbo_fp4_enabled = PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled()
    low_precision = turbo_fp4_enabled or PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled()
    if grouped:
        enabled = _grouped_wgrad_accum_fusion(config)
    elif low_precision:
        enabled = _low_precision_wgrad_accum_fusion(config)
    else:
        enabled = getattr(config, "gradient_accumulation_fusion", False)
    if not enabled:
        return None

    if turbo_fp4_enabled:
        quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
        # FlyDSL MXFP4 already has a beta=1 wgrad epilogue. AITER/preshuffled
        # layouts do not, and neither do non-MX FP4 recipes.
        if quant_config is None or not quant_config.mxfp4_scaling():
            return None
        # The beta=1 epilogue consumes the raw FlyDSL/hipBLASLt layout. Treat a
        # missing use_preshuffle capability as unsupported so older Turbo builds
        # cannot accidentally enter the fused path.
        if getattr(quant_config.data(), "use_preshuffle", True):
            return None
    elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
        quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
        if quant_config is None:
            return None
        if quant_config.mxfp8_scaling():
            if not _mxfp8_wgrad_can_accumulate(weight, grouped):
                return None
        elif not quant_config.current_scaling():
            return None
    elif weight.dtype not in (torch.bfloat16, torch.float16):
        return None

    assert hasattr(weight, "main_grad") and hasattr(weight, "grad_added_to_main_grad"), (
        "gradient_accumulation_fusion is enabled but the weight carries neither "
        "main_grad nor grad_added_to_main_grad. Those are set up by Megatron's "
        "distributed data parallel wrapper, so this usually means the module ran "
        "before the model was wrapped, or that a quantized buffer was passed here "
        "instead of the parameter."
    )

    if turbo_fp4_enabled and (
        weight.dtype not in (torch.bfloat16, torch.float16)
        or not isinstance(weight.main_grad, torch.Tensor)
        or weight.main_grad.dtype != weight.dtype
    ):
        # FlyDSL's MXFP4 accumulation store is 16-bit. Fall back to framework
        # accumulation unless the target buffer exactly matches the weight dtype.
        return None

    return "megatron"


try:
    from primus_turbo.pytorch.ops.grouped_mlp_fp8 import (
        _FP8_PAD_ALIGN as _TURBO_FP8_PAD_ALIGN,
    )
except (ImportError, ModuleNotFoundError):
    _TURBO_FP8_PAD_ALIGN = 128

# Padding Turbo's FP8 ops apply when they quantize a bf16 weight themselves. A
# pre-quantized (cached) weight goes to the kernel as-is, so the multi-micro-batch
# cache must be stored in the same layout, or its K no longer matches the padded
# activation (GPT-OSS hidden 2880 vs 2944). Keyed by (op, weight role, granularity);
# a missing key means the op does not pad that weight and the cache stays unpadded.
#
# Keep this in sync with the pad_align_last / pad_align_penultimate arguments that
# Turbo passes to QuantizedTensor.quantize for bf16 weights in
# primus_turbo/pytorch/ops/grouped_mlp_fp8.py (w1 -> "fc1", w2 -> "fc2") and
# primus_turbo/pytorch/ops/grouped_gemm_fp8.py (b). Update it when a Turbo bump
# changes those arguments, the alignment, or adds padding to another granularity
# (e.g. MX_BLOCKWISE); a stale entry shows up as Turbo's "K mismatch" assertion
# with several micro-batches only.
_TURBO_FP8_WEIGHT_PAD = {
    ("grouped_mlp", "fc1", ScalingGranularity.TENSORWISE): {"pad_align_last": _TURBO_FP8_PAD_ALIGN},
    ("grouped_mlp", "fc2", ScalingGranularity.TENSORWISE): {
        "pad_align_last": _TURBO_FP8_PAD_ALIGN,
        "pad_align_penultimate": _TURBO_FP8_PAD_ALIGN,
    },
    ("grouped_gemm", "b", ScalingGranularity.TENSORWISE): {
        "pad_align_last": _TURBO_FP8_PAD_ALIGN,
        "pad_align_penultimate": _TURBO_FP8_PAD_ALIGN,
    },
}
_PAD_ARG_DIM = {"pad_align_last": -1, "pad_align_penultimate": -2}


@lru_cache(maxsize=1)
def _turbo_quantize_supports_padding() -> bool:
    # Turbo builds without these arguments do not pad weights in their ops either.
    return PrimusTurboQuantizedTensor is not None and "pad_align_last" in (
        inspect.signature(PrimusTurboQuantizedTensor.quantize).parameters
    )


def _turbo_fp8_weight_pad(op: str, role: str, granularity, weight_shape) -> dict:
    """Pad arguments for caching a weight of ``op``'s ``role`` (see _TURBO_FP8_WEIGHT_PAD).

    Dims that are already aligned are dropped, so aligned models keep the unpadded
    ``create_quantized_weight`` cache unchanged.
    """
    if not _turbo_quantize_supports_padding():
        return {}
    spec = _TURBO_FP8_WEIGHT_PAD.get((op, role, granularity), {})
    return {arg: align for arg, align in spec.items() if weight_shape[_PAD_ARG_DIM[arg]] % align}


def _maybe_create_quantized_weight_buffers(
    weight: torch.Tensor,
    dest_dtype: torch.dtype,
    quant_config: "PrimusTurboQuantConfig",
    disable_parameter_transpose_cache: bool,
    weight_pad: Optional[dict] = None,
):
    """Quantize ``weight`` into a rowwise buffer plus an optional transposed
    (colwise) buffer, returning ``(rowwise, colwise_or_None)``.

    Prefers primus_turbo's ``create_quantized_weight`` helper, which picks the
    scaling recipe from the quant config and handles per-granularity transpose.
    Falls back to a manual rowwise/colwise quantize on older primus_turbo builds
    that do not export ``create_quantized_weight`` yet.

    ``weight_pad`` (from :func:`_turbo_fp8_weight_pad`, TENSORWISE only) stores the
    buffers zero-padded the way the consuming Turbo op pads weights it quantizes.
    """
    quant_config_internal = quant_config.data()
    need_weight_transpose_cache = not disable_parameter_transpose_cache

    if weight_pad:
        assert (
            quant_config_internal.granularity == ScalingGranularity.TENSORWISE
        ), f"padded weight cache only supports TENSORWISE, got {quant_config_internal.granularity}"
        quantized_weight_rowwise = PrimusTurboQuantizedTensor.quantize(
            weight,
            dest_dtype=dest_dtype,
            granularity=quant_config_internal.granularity,
            block_size=quant_config_internal.block_size,
            scaling_recipe=ScalingRecipe(),
            axis=-1,
            **weight_pad,
        )
        quantized_weight_colwise = (
            quantized_weight_rowwise.transpose(-2, -1) if need_weight_transpose_cache else None
        )
        return quantized_weight_rowwise, quantized_weight_colwise

    if create_quantized_weight is not None:
        return create_quantized_weight(
            weight,
            dest_dtype,
            quant_config_internal,
            need_weight_transpose_cache=need_weight_transpose_cache,
        )

    # TODO(ruibin): Remove this fallback path once create_quantized_weight is
    # always available in the shipped primus_turbo build.
    def _weight_scaling_recipe(quant_config: Union[Float4QuantConfig, Float8QuantConfig]) -> ScalingRecipe:
        if isinstance(quant_config, Float4QuantConfig):
            weight_scaling_recipe = ScalingRecipe(
                use_2d_block=True,
                shuffle_scale=quant_config.use_preshuffle,
                shuffle_out=quant_config.use_preshuffle,
            )

        if isinstance(quant_config, Float8QuantConfig):
            if quant_config.granularity in [ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE]:
                weight_scaling_recipe = ScalingRecipe(use_2d_block=True)
            else:
                weight_scaling_recipe = ScalingRecipe()

        return weight_scaling_recipe

    quantized_weight_rowwise = PrimusTurboQuantizedTensor.quantize(
        weight,
        dest_dtype=dest_dtype,
        granularity=quant_config.granularity,
        block_size=quant_config.block_size,
        scaling_recipe=_weight_scaling_recipe(quant_config),
        axis=-1,
    )

    quantized_weight_colwise = None
    if need_weight_transpose_cache:
        granularity = quant_config.granularity
        if granularity == ScalingGranularity.TENSORWISE:
            quantized_weight_colwise = quantized_weight_rowwise.transpose(-2, -1)
        elif granularity == ScalingGranularity.ROWWISE:
            # NOTE: rowwise quantization not support transpose, so we need to quantize the transposed weight manually.
            quantized_weight_colwise = PrimusTurboQuantizedTensor.quantize(
                weight.transpose(-2, -1),
                dest_dtype=dest_dtype,
                granularity=quant_config.granularity,
                block_size=quant_config.block_size,
                scaling_recipe=_weight_scaling_recipe(quant_config),
                axis=-2,
            )
        elif granularity in [ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE]:
            quantized_weight_colwise = PrimusTurboQuantizedTensor.quantize(
                weight,
                dest_dtype=dest_dtype,
                granularity=quant_config.granularity,
                block_size=quant_config.block_size,
                scaling_recipe=_weight_scaling_recipe(quant_config),
                # axis=-2 means quant weight along axis 2 which will get a transposed quantized weight.
                axis=-2,
            )
        else:
            raise ValueError(f"Unsupported granularity: {granularity}")

    return quantized_weight_rowwise, quantized_weight_colwise


def _call_fp8_autocast_enter(
    *,
    enabled: bool,
    calibrating: bool,
    fp8_recipe: Optional[Recipe],
    fp8_group: Optional[dist_group_type],
    _graph: bool,
) -> None:
    """Dispatch to whichever FP8 enter API the installed TE exposes."""
    enter_fn = getattr(FP8GlobalStateManager, "autocast_enter", None)
    if enter_fn is None:
        enter_fn = getattr(FP8GlobalStateManager, "fp8_autocast_enter", None)
    if enter_fn is None:
        raise AttributeError("FP8GlobalStateManager has no autocast enter API")
    enter_fn(
        enabled=enabled,
        calibrating=calibrating,
        fp8_recipe=fp8_recipe,
        fp8_group=fp8_group,
        _graph=_graph,
    )


def _call_fp8_autocast_exit(enabled: bool, *, _graph: bool) -> None:
    """Dispatch to whichever FP8 exit API the installed TE exposes."""
    exit_fn = getattr(FP8GlobalStateManager, "autocast_exit", None)
    if exit_fn is None:
        exit_fn = getattr(FP8GlobalStateManager, "fp8_autocast_exit", None)
    if exit_fn is None:
        raise AttributeError("FP8GlobalStateManager has no autocast exit API")
    exit_fn(enabled, _graph=_graph)


def _is_fp4_or_fp8_enabled():
    return (
        PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled()
        or PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled()
    )


def _turbo_fp8_delayed_scaling(module, quant_config) -> bool:
    """``turbo_fp8_delayed_scaling``: the dense linears' tensorwise FP8 casts use delayed scales
    (``turbo_fp8_delayed.py``). Off, outside FP8 tensorwise current scaling, or on a class that opts
    out (the output layer), keeps the default path."""
    if not quant_config.current_scaling() or not getattr(module, "fp8_delayed_scaling_capable", True):
        return False
    try:
        return bool(getattr(get_args(), "turbo_fp8_delayed_scaling", False))
    except AssertionError:  # Megatron's args are not initialized (e.g. a unit test)
        return False


def delayed_fp8_linear(*args):
    # imported on use: the module reaches into Turbo's gemm_fp8 internals, which only this switch needs
    from primus.backends.megatron.core.extensions.turbo_fp8_delayed import (
        delayed_fp8_linear as impl,
    )

    return impl(*args)


def _use_split_wgrad_op():
    args = get_args()

    enable_split_wgrad_op = False
    if args.patch_primus_pipeline and args.pp_algorithm in [
        "zero-bubble",
        "zero-bubble-heuristic",
        "zbv-formatted",
        "v-half",
        "v-min",
    ]:
        enable_split_wgrad_op = True

    elif args.patch_zero_bubble and args.enable_zero_bubble:
        enable_split_wgrad_op = True

    if enable_split_wgrad_op:
        assert (
            not _is_fp4_or_fp8_enabled()
        ), "split wgrad op is not supported when turbo fp8 or fp4 is enabled."

    return enable_split_wgrad_op


class PrimusTurboQuantConfig:

    def __init__(
        self,
        format: Format = Format.E4M3,
        granularity: ScalingGranularity = ScalingGranularity.TENSORWISE,
        strategy: ScalingStrategy = ScalingStrategy.DYNAMIC,
        scale_dtype: ScaleDtype = ScaleDtype.FP32,
        block_size: int = None,
        use_gradient_sr: bool = True,
        scale_rounding_mode: int = 0,
    ):
        self._is_fp4 = False
        self._is_fp8 = False
        if format == Format.E2M1_X2:
            # FP4
            fp4_kwargs = dict(
                format=format,
                granularity=granularity,
                strategy=strategy,
                scale_dtype=scale_dtype,
                block_size=block_size,
                use_gradient_sr=use_gradient_sr,
            )
            # scale_rounding_mode arrived with the Turbo MXFP4 UoS work. Older
            # Turbo builds took the mode from an environment variable, so only
            # pass it when the installed Float4QuantConfig declares it.
            if "scale_rounding_mode" in getattr(Float4QuantConfig, "__dataclass_fields__", {}):
                fp4_kwargs["scale_rounding_mode"] = scale_rounding_mode
            elif scale_rounding_mode:
                warning_rank_0(
                    "Primus-Turbo Float4QuantConfig has no scale_rounding_mode; "
                    f"mxfp4_scale_rounding_mode={scale_rounding_mode} is ignored."
                )
            self._quant_config = Float4QuantConfig(**fp4_kwargs)
            self._is_fp4 = True
        else:
            # FP8
            self._quant_config = Float8QuantConfig(
                format=format,
                granularity=granularity,
                strategy=strategy,
                scale_dtype=scale_dtype,
                block_size=block_size,
            )
            self._is_fp8 = True

    def data(self):
        return self._quant_config

    def is_fp4(self):
        return self._is_fp4

    def is_fp8(self):
        return self._is_fp8

    def block_scaling(self):
        return (
            self._quant_config.granularity == ScalingGranularity.BLOCKWISE
            and self._quant_config.strategy == ScalingStrategy.DYNAMIC
        )

    def current_scaling(self):
        return (
            self._quant_config.granularity == ScalingGranularity.TENSORWISE
            and self._quant_config.strategy == ScalingStrategy.DYNAMIC
        )

    def mxfp8_scaling(self):
        # NOTE: The mxfp8 recipe only support e4m3 format in megatron-lm backend.
        return (
            self._quant_config.granularity == ScalingGranularity.MX_BLOCKWISE
            and self._quant_config.strategy == ScalingStrategy.DYNAMIC
            and self._quant_config.format == Format.E4M3
        )

    def mxfp4_scaling(self):
        return (
            self._quant_config.granularity == ScalingGranularity.MX_BLOCKWISE
            and self._quant_config.strategy == ScalingStrategy.DYNAMIC
            and self._quant_config.format == Format.E2M1_X2
            and self._quant_config.scale_dtype == ScaleDtype.E8M0
        )


class PrimusTurboLowPrecisionGlobalStateManager(FP8GlobalStateManager):
    PRIMUS_TURBO_QUANT_CONFIG: PrimusTurboQuantConfig = None
    PRIMUS_TURBO_FP8_ENABLED: bool = False
    PRIMUS_TURBO_FP4_ENABLED: bool = False

    @classmethod
    def is_turbo_fp8_enabled(cls) -> bool:
        """Is FP8 enabled"""
        return cls.PRIMUS_TURBO_FP8_ENABLED

    @classmethod
    def is_turbo_fp4_enabled(cls) -> bool:
        """Is FP4 enabled"""
        return cls.PRIMUS_TURBO_FP4_ENABLED

    @classmethod
    def reset(cls) -> None:
        """Reset the global state"""
        FP8GlobalStateManager.reset()

        cls.PRIMUS_TURBO_FP8_ENABLED = False
        cls.PRIMUS_TURBO_FP4_ENABLED = False
        cls.PRIMUS_TURBO_QUANT_CONFIG = None

    @classmethod
    def autocast_enter(
        cls,
        enabled: bool = False,
        calibrating: bool = False,
        fp8_recipe: Optional[Recipe] = None,
        fp8_group: Optional[dist_group_type] = None,
        _graph: bool = False,
        enabled_turbo: bool = False,
        turbo_quant_config: Optional[PrimusTurboQuantConfig] = None,
    ) -> None:
        _call_fp8_autocast_enter(
            enabled=enabled,
            calibrating=calibrating,
            fp8_recipe=fp8_recipe,
            fp8_group=fp8_group,
            _graph=_graph,
        )

        # Default is fp8 tensorwise
        turbo_quant_config = PrimusTurboQuantConfig() if turbo_quant_config is None else turbo_quant_config

        cls.PRIMUS_TURBO_FP8_ENABLED = enabled_turbo and turbo_quant_config.is_fp8()
        cls.PRIMUS_TURBO_FP4_ENABLED = enabled_turbo and turbo_quant_config.is_fp4()
        cls.PRIMUS_TURBO_QUANT_CONFIG = turbo_quant_config

        if enabled_turbo:
            fp8_available, reason_for_no_fp8 = check_fp8_support()
            assert fp8_available, reason_for_no_fp8
            if turbo_quant_config.mxfp8_scaling():
                mxfp8_available, reason_for_no_mxfp8 = check_mxfp8_support()
                assert mxfp8_available, reason_for_no_mxfp8
            if turbo_quant_config.mxfp4_scaling():
                mxfp4_available, reason_for_no_mxfp4 = check_mxfp4_support()
                assert mxfp4_available, reason_for_no_mxfp4

    @classmethod
    def get_turbo_quant_config(cls) -> PrimusTurboQuantConfig:
        """Return the turbo's quant_config"""
        return cls.PRIMUS_TURBO_QUANT_CONFIG

    @classmethod
    def get_fp8_autocast_state(
        cls,
    ) -> Tuple[bool, bool, Recipe, dist_group_type, bool, bool, bool, bool, PrimusTurboQuantConfig]:
        """FP8 autocast state getter"""
        return (
            FP8GlobalStateManager.FP8_ENABLED,
            FP8GlobalStateManager.FP8_CALIBRATION,
            FP8GlobalStateManager.FP8_RECIPE,
            FP8GlobalStateManager.FP8_DISTRIBUTED_GROUP,
            FP8GlobalStateManager.IS_FIRST_FP8_MODULE,
            FP8GlobalStateManager.FP8_GRAPH_CAPTURING,
            cls.PRIMUS_TURBO_FP8_ENABLED,
            cls.PRIMUS_TURBO_FP4_ENABLED,
            cls.PRIMUS_TURBO_QUANT_CONFIG,
        )

    @classmethod
    def set_fp8_autocast_state(
        cls,
        fp8_state: Tuple[bool, bool, Recipe, dist_group_type, bool, bool, bool, bool, PrimusTurboQuantConfig],
    ) -> None:
        """FP8 autocast state setter"""
        (
            FP8GlobalStateManager.FP8_ENABLED,
            FP8GlobalStateManager.FP8_CALIBRATION,
            FP8GlobalStateManager.FP8_RECIPE,
            FP8GlobalStateManager.FP8_DISTRIBUTED_GROUP,
            FP8GlobalStateManager.IS_FIRST_FP8_MODULE,
            FP8GlobalStateManager.FP8_GRAPH_CAPTURING,
            cls.PRIMUS_TURBO_FP8_ENABLED,
            cls.PRIMUS_TURBO_FP4_ENABLED,
            cls.PRIMUS_TURBO_QUANT_CONFIG,
        ) = fp8_state


@contextmanager
def primus_turbo_fp8_autocast(
    enabled: bool = True,
    calibrating: bool = False,
    fp8_recipe: Optional[Recipe] = None,
    fp8_group: Optional[dist_group_type] = None,
    _graph: bool = False,
    enabled_turbo: bool = False,
    turbo_quant_config: Optional[PrimusTurboQuantConfig] = None,
) -> None:  # type: ignore
    fp8_state = PrimusTurboLowPrecisionGlobalStateManager.get_fp8_autocast_state()
    PrimusTurboLowPrecisionGlobalStateManager.autocast_enter(
        enabled=enabled,
        calibrating=calibrating,
        fp8_recipe=fp8_recipe,
        fp8_group=fp8_group,
        _graph=_graph,
        enabled_turbo=enabled_turbo,
        turbo_quant_config=turbo_quant_config,
    )
    try:
        yield
    finally:
        PrimusTurboLowPrecisionGlobalStateManager.set_fp8_autocast_state(fp8_state)
        # Use the base TE state manager so depth accounting stays in sync
        # across both old and new TE autocast APIs.
        _call_fp8_autocast_exit(enabled, _graph=_graph)


@contextmanager
def primus_turbo_fp4_autocast(
    enabled: bool = True,
    calibrating: bool = False,
    fp4_recipe: Optional[Recipe] = None,
    fp4_group: Optional[dist_group_type] = None,
    _graph: bool = False,
    enabled_turbo: bool = False,
    turbo_quant_config: Optional[PrimusTurboQuantConfig] = None,
) -> None:  # type: ignore
    # TE currently uses fp8_autocast for fp8 and fp4 quantization.
    fp8_state = PrimusTurboLowPrecisionGlobalStateManager.get_fp8_autocast_state()
    PrimusTurboLowPrecisionGlobalStateManager.autocast_enter(
        enabled=enabled,
        calibrating=calibrating,
        fp8_recipe=fp4_recipe,
        fp8_group=fp4_group,
        _graph=_graph,
        enabled_turbo=enabled_turbo,
        turbo_quant_config=turbo_quant_config,
    )
    try:
        yield
    finally:
        PrimusTurboLowPrecisionGlobalStateManager.set_fp8_autocast_state(fp8_state)
        _call_fp8_autocast_exit(enabled, _graph=_graph)


def _get_fp8_autocast_for_quant_recipe(qrecipe: TEQuantizationRecipe):
    # Decide from the same state the Turbo forward will consult. The Turbo GEMM
    # branch is chosen from the Turbo fp8/fp4 flags, and those stay on in places
    # where TE's own flag no longer is: inside an MXFP4 layer, once the QKV
    # site's BF16 override has exited, the site sees turbo_fp4 on with te_fp8
    # off. Reading TE's flag alone then treats the context as non-quantized and
    # drops the override, which sent a BF16-pinned O projection to the MXFP4
    # GEMM and lost the loss to NaN from the first step.
    if FP8GlobalStateManager.is_fp8_enabled() or _is_fp4_or_fp8_enabled():
        if not qrecipe.override_quantized_autocast:
            return nullcontext()
    else:
        if not qrecipe.override_nonquantized_autocast:
            return nullcontext()

    if qrecipe.fp8_quantization_recipe is None and qrecipe.fp4_quantization_recipe is None:
        # Force BF16 for this layer and override autocast
        return primus_turbo_fp8_autocast(enabled=False, enabled_turbo=False)
    else:
        if (
            qrecipe.fp8_quantization_recipe == Fp8Recipe.custom
            or qrecipe.fp4_quantization_recipe == Fp4Recipe.custom
        ):
            assert qrecipe.custom_recipe_factory is not None
            assert False, "Custom recipe is not supported for Primus-Turbo"

        elif qrecipe.fp8_quantization_recipe is not None:
            from primus.backends.megatron.core.fp8_utils import (
                MXFP8_SCALING_BLOCK_SIZE,
                SCALING_BLOCK_SIZE,
            )

            if qrecipe.fp8_format == "e4m3":
                fp8_format = Format.E4M3
            elif qrecipe.fp8_format == "hybrid":
                fp8_format = Format.HYBRID
            else:
                raise ValueError(f"Unhandled fp8_format {qrecipe.fp8_format}")

            if qrecipe.fp8_quantization_recipe == Fp8Recipe.tensorwise:
                quant_recipe = PrimusTurboQuantConfig(
                    granularity=ScalingGranularity.TENSORWISE, format=fp8_format
                )
            elif qrecipe.fp8_quantization_recipe == Fp8Recipe.blockwise:
                quant_recipe = PrimusTurboQuantConfig(
                    granularity=ScalingGranularity.BLOCKWISE, format=fp8_format, block_size=SCALING_BLOCK_SIZE
                )
            elif qrecipe.fp8_quantization_recipe == Fp8Recipe.mxfp8:
                quant_recipe = PrimusTurboQuantConfig(
                    granularity=ScalingGranularity.MX_BLOCKWISE,
                    format=fp8_format,
                    block_size=MXFP8_SCALING_BLOCK_SIZE,
                    scale_dtype=ScaleDtype.E8M0,
                )
            else:
                raise ValueError(f"Unhandled fp8 recipe: {qrecipe.fp8_quantization_recipe}")

            return primus_turbo_fp8_autocast(
                enabled=False, enabled_turbo=True, turbo_quant_config=quant_recipe
            )
        else:
            # Fp4 configured.
            if qrecipe.fp4_quantization_recipe == Fp4Recipe.nvfp4:
                assert False, "NVFP4 is not supported for Primus-Turbo"
            elif qrecipe.fp4_quantization_recipe == Fp4Recipe.mxfp4:
                from primus.backends.megatron.core.fp4_utils import (
                    MXFP4_SCALING_BLOCK_SIZE,
                )

                quant_recipe = PrimusTurboQuantConfig(
                    granularity=ScalingGranularity.MX_BLOCKWISE,
                    format=Format.E2M1_X2,
                    block_size=MXFP4_SCALING_BLOCK_SIZE,
                    scale_dtype=ScaleDtype.E8M0,
                )
            else:
                raise ValueError(f"Unhandled fp4 recipe: {qrecipe.fp4_quantization_recipe}")

            return primus_turbo_fp4_autocast(
                enabled=False, enabled_turbo=True, turbo_quant_config=quant_recipe
            )


def _get_fp8_autocast_for_quant_params(qparams: TEQuantizationParams | None, training: bool):
    if qparams is None:
        return nullcontext()
    elif not training and qparams.evaluation_recipe is not None:
        return _get_fp8_autocast_for_quant_recipe(qparams.evaluation_recipe)
    else:
        return _get_fp8_autocast_for_quant_recipe(qparams.training_recipe)


class PrimusTurboAttention(te.pytorch.DotProductAttention):
    """
    Wrapper for the Transformer-Engine's `DotProductAttention` layer that also
    has "flash attention" enabled.

    Note that if Megatron's parallel_state has not been initialized yet, the
    tp_group and cp_group passed to TE will be None and must be set later
    via set_tensor_parallel_group() and set_context_parallel_group().

    Supports sink attention (PR 208) when use_sink_attention is enabled.
    GPT-OSS style sink attention uses learned sink parameters per attention head,
    which act as virtual attention targets that help stabilize attention patterns
    especially with sliding window attention.

    Primus-Turbo API (flash_attn_interface.py):
        flash_attn_func(..., sink: Optional[torch.Tensor] = None)
        - sink: learned sink parameters, shape (num_attention_heads,)
        - FlyDSL sink attention requires an FP32 parameter.

    Reference: gpt-oss/gpt_oss/triton/attention.py
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        cp_comm_type: str = "p2p",
        pg_collection: ProcessGroupCollection = None,
    ):
        self.config = config
        self.qkv_format: str = "sbhd"
        self.softmax_scale = softmax_scale
        self.layer_number = layer_number

        args = get_args()

        # Sink attention configuration (PR 208) - GPT-OSS style learned sinks
        # Reference: Primus-Turbo/primus_turbo/pytorch/ops/attention/flash_attn_interface.py
        # Note: We store config here but create self.sinks AFTER super().__init__()
        # because PyTorch requires Module.__init__() to be called before assigning parameters
        _use_sink_attention = getattr(args, "use_sink_attention", False)
        # Sliding window size (gpt-oss uses 128, applied to even layers only)
        self.sink_sliding_window = getattr(args, "sink_sliding_window", 0)
        # Whether to apply sliding window only to even layers (gpt-oss pattern)
        self.sink_window_even_layers_only = getattr(args, "sink_window_even_layers_only", True)

        # Note: Sink attention is currently only supported in non-CP mode
        # (flash_attn_usp_func does not support sink parameter yet)
        if _use_sink_attention and self.config.context_parallel_size > 1:
            import warnings

            warnings.warn(
                "Sink attention is not supported with Context Parallel (CP > 1). "
                "Disabling sink attention for this configuration."
            )
            _use_sink_attention = False

        # set deterministic flag
        self.deterministic_mode = args.deterministic_mode

        # Store for later use after super().__init__()
        self._init_sink_attention = _use_sink_attention
        self._num_heads_for_sinks = self.config.num_attention_heads

        self.offload = args.offload and "attn" in args.offload_ops
        self.use_fp8_attention = args.enable_turbo_attention_float8
        if args.enable_turbo_attention_float8:
            self.attn = (
                primus_turbo_torch.ops.flash_attn_fp8_usp_func
                if self.config.context_parallel_size > 1
                else primus_turbo_torch.ops.flash_attn_fp8_func
            )
        else:
            self.attn = (
                primus_turbo_torch.ops.flash_attn_usp_func
                if self.config.context_parallel_size > 1
                else primus_turbo_torch.ops.flash_attn_func
            )
        # turbo_attention_backend: one of Primus-Turbo's own backends (published to the env var it
        # dispatches on), or xattention, which runs here: the op takes this rank's SBHD q/k/v as
        # they are (TP only), bf16 or, with enable_turbo_attention_float8, per-tensor FP8.
        _apply_turbo_attention_backend_env()
        self.xattention_op = None
        if _turbo_attention_backend().lower() == XATTENTION_BACKEND:
            option = f"turbo_attention_backend: {XATTENTION_BACKEND}"
            if self.config.context_parallel_size > 1:
                raise NotImplementedError(f"{option} does not support context parallel (CP > 1)")
            if self.offload:
                raise NotImplementedError(f"{option} does not support attention offload")
            from primus.backends.megatron.core.extensions.xattention_attention import (
                XAttentionOp,
                check_head_dims,
                check_precision,
            )

            xattention_precision = "fp8" if self.use_fp8_attention else "bf16"
            try:
                check_precision(xattention_precision)
            except NotImplementedError as e:
                raise NotImplementedError(
                    f"{option} with enable_turbo_attention_float8: {bool(self.use_fp8_attention)} asks for "
                    f"{xattention_precision} attention: {e}"
                ) from e
            # Multi-latent attention passes its own k and v head dims; fail here and not in the first forward.
            if k_channels is not None and v_channels is not None:
                check_head_dims(k_channels, k_channels, v_channels, xattention_precision)
            else:
                check_head_dims(*(self.config.kv_channels,) * 3, xattention_precision)
            if xattention_precision == "bf16":
                _warn_xattention_bf16()
            self.xattention_op = XAttentionOp(
                precision=xattention_precision,
                ds_guard=getattr(args, "xattention_fp8_ds_guard", "sync"),
                ds_headroom=getattr(args, "xattention_fp8_ds_headroom", 8.0),
                name=f"attention layer {layer_number}",
            )
        if pg_collection is None:
            # For backward compatibility, remove in v0.14 and raise error
            # raise ValueError("TEDotProductAttention was called without ProcessGroupCollection")
            pg_collection = ProcessGroupCollection(
                tp=get_tensor_model_parallel_group(check_initialized=False),
                cp=get_context_parallel_group(check_initialized=False),
                hcp=get_hierarchical_context_parallel_groups(check_initialized=False),
            )
        else:
            assert hasattr(pg_collection, "tp"), "TEDotProductAttention pg_collection must have tp pg"
            assert hasattr(pg_collection, "cp"), "TEDotProductAttention pg_collection must have cp pg"
            if cp_comm_type == "a2a+p2p":
                assert hasattr(
                    pg_collection, "hcp"
                ), "TEDotProductAttention pg_collection must have hierarchical cp pg"

        self.attn_kwargs = {}
        if self.config.context_parallel_size > 1:
            self.attn_kwargs["ulysses_group"] = pg_collection.cp
            # TODO (limou)
            # enable ring attention
            self.attn_kwargs["ring_group"] = dist.new_group(ranks=[dist.get_rank()])

        # Sliding window from the config (e.g. Muse Spark: window_size + per-layer
        # window_attn_skip_freq), with Megatron's rule for which layers take it, as
        # TEDotProductAttention does. Turbo takes a causal window (left, 0).
        self.layer_window_size = None
        if config.window_size is not None and _is_layer_window_attention(
            config.window_size, config.window_attn_skip_freq, layer_number
        ):
            assert (
                tuple(config.window_size)[1] == 0
            ), f"primus_turbo supports a causal sliding window (left, 0), got {config.window_size}"
            assert config.context_parallel_size == 1, "primus_turbo sliding window needs CP 1"
            self.layer_window_size = tuple(int(w) for w in config.window_size)
        # Check version

        kv_channels = (
            (k_channels, v_channels)
            if k_channels is not None and v_channels is not None
            else self.config.kv_channels
        )

        super().__init__(
            num_attention_heads=self.config.num_attention_heads,
            kv_channels=kv_channels,
            num_gqa_groups=self.config.num_query_groups,
            attention_dropout=(
                self.config.attention_dropout if attention_dropout is None else attention_dropout
            ),
            qkv_format="sbhd",
            attn_mask_type=attn_mask_type.name,
            # TE's forward never runs; its ``window_size`` attribute then reports the window
            # this layer attends with ((-1, 0) for a causal layer without one).
            window_size=self.layer_window_size,
            sequence_parallel=self.config.sequence_parallel,
            tp_size=self.config.tensor_model_parallel_size,
            get_rng_state_tracker=None,
            tp_group=pg_collection.tp,
            layer_number=layer_number,
            attention_type=attention_type,
            # cp is not support
            softmax_scale=softmax_scale,
        )

        # Initialize learned sink parameters AFTER super().__init__()
        # Shape: (num_attention_heads,) - one sink value per head
        # This matches gpt-oss model: self.sinks = torch.nn.Parameter(torch.empty(num_attention_heads))
        self.use_sink_attention = self._init_sink_attention
        if self.use_sink_attention:
            self.sinks = torch.nn.Parameter(torch.zeros(self._num_heads_for_sinks, dtype=torch.float32))
        else:
            self.sinks = None
        # Clean up temporary attributes
        del self._init_sink_attention
        del self._num_heads_for_sinks

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor,
        attn_mask_type: AttnMaskType,
        attention_bias: Tensor = None,
        packed_seq_params: PackedSeqParams = None,
    ):
        """Forward."""
        packed_seq_kwargs = (
            {key: getattr(packed_seq_params, key) for key in self.kept_packed_seq_params}
            if packed_seq_params is not None
            else {}
        )

        qkv_format = packed_seq_kwargs.get("qkv_format", self.qkv_format)
        mask_type = attn_mask_type.name
        if mask_type == AttnMaskType.causal.name:
            causal = True
        elif mask_type == AttnMaskType.no_mask.name:
            causal = False
        else:
            raise ValueError(f"Unsupported mask type: {mask_type}")

        # Sink attention support (PR 208) - GPT-OSS style
        # Learned sinks act as virtual attention targets that help stabilize
        # attention patterns, especially with sliding window attention.
        #
        # Primus-Turbo API (flash_attn_interface.py line 316-348):
        #   flash_attn_func(..., sink: Optional[torch.Tensor] = None)
        #   - sink: learned sink parameters, shape (num_attention_heads,)
        #   - FlyDSL requires sink to remain FP32
        #
        # Reference: gpt-oss/gpt_oss/triton/attention.py
        sink_tensor = None
        window_size = self.layer_window_size or (-1, -1)

        use_sink_attn = self.use_sink_attention and self.sinks is not None

        if use_sink_attn:
            # Module-wide BF16 conversion may cast the Parameter after init;
            # FlyDSL requires an FP32 sink and autograd propagates through this cast.
            sink_tensor = self.sinks.float()

            # Apply sliding window based on layer pattern (gpt-oss: even layers only)
            # gpt-oss pattern: self.sliding_window = config.sliding_window if layer_idx % 2 == 0 else 0
            if self.sink_sliding_window > 0:
                if self.sink_window_even_layers_only:
                    # Only apply sliding window to even layers (layer_number is 1-indexed in Megatron)
                    if (self.layer_number - 1) % 2 == 0:
                        window_size = (self.sink_sliding_window, 0)
                else:
                    window_size = (self.sink_sliding_window, 0)

        if self.offload:
            OFFLOAD_BUFFER.add_offload_tensor(f"attn_q", query)
            OFFLOAD_BUFFER.add_offload_tensor(f"attn_k", key)
            OFFLOAD_BUFFER.add_offload_tensor(f"attn_v", value)

        # NOTE: query, key, value maybe a view of the original tensor, call contiguous to copy a new tensor
        # and let torch allocator can release the original tensor.
        # This must also run under no-grad evaluation: the unified FlyDSL
        # dispatcher relies on the subsequent BSHD view retaining SBHD storage.
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        if self.xattention_op is not None:
            if qkv_format != "sbhd":
                raise NotImplementedError(
                    f"turbo_attention_backend: {XATTENTION_BACKEND} takes sbhd q/k/v, got {qkv_format}"
                )
            served = (
                tuple(query.shape),
                tuple(key.shape),
                causal,
                tuple(window_size),
                sink_tensor is not None,
            )
            if served not in _xattention_served:
                _xattention_served.add(served)
                warning_rank_0(
                    f"xAttention ({self.xattention_op.precision}) serves attention: q {served[0]}, k/v {served[1]} "
                    f"(sbhd), causal={causal}, window_size={served[3]}, sink={served[4]}; first seen at layer "
                    f"{self.layer_number}"
                )
            o = self.xattention_op(
                query,
                key,
                value,
                softmax_scale=self.softmax_scale,
                causal=causal,
                window_size=window_size,
                deterministic=self.deterministic_mode,
                sink=sink_tensor,
            )
            return o.view(o.shape[0], o.shape[1], -1)

        if qkv_format == "sbhd":
            query = query.permute(1, 0, 2, 3)
            key = key.permute(1, 0, 2, 3)
            value = value.permute(1, 0, 2, 3)
        elif qkv_format == "bhsd":
            query = query.permute(0, 2, 1, 3)
            key = key.permute(0, 2, 1, 3)
            value = value.permute(0, 2, 1, 3)

        if self.use_fp8_attention:
            # flash_attn_fp8_func permutes non-bshd *storage* as if it were the
            # logical layout, swapping b and s, so hand it bshd-contiguous q/k/v.
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()

        # flash_attn_fp8_func takes no ``sink`` argument.
        sink_kwargs = {"sink": sink_tensor} if sink_tensor is not None else {}
        o = self.attn(
            query,
            key,
            value,
            dropout_p=0.0,
            softmax_scale=self.softmax_scale,
            causal=causal,
            window_size=window_size,
            bias=None,
            alibi_slopes=None,
            deterministic=self.deterministic_mode,
            return_lse=False,
            return_attn_probs=False,
            **sink_kwargs,
            **self.attn_kwargs,
        )

        if qkv_format == "sbhd":
            o = o.permute(1, 0, 2, 3)
        elif qkv_format == "bhsd":
            o = o.permute(0, 2, 1, 3)

        o = o.view(o.shape[0], o.shape[1], -1)

        return o


class PrimusTurboLinear(TELinear):
    """
    Wrapper for the Transformer-Engine's `Linear` layer
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        parallel_mode: Optional[str],
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        skip_bias_add: bool,
        skip_weight_param_allocation: bool,
        tp_comm_buffer_name: Optional[str] = None,
        is_expert: bool = False,
        symmetric_ar_type: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        _apply_turbo_gemm_backend_env()

        args = get_args()
        self.offload = args.offload and "parallel_gemm" in args.offload_ops
        assert not self.offload, "gemm offload still have some problems"

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            parallel_mode=parallel_mode,
            config=config,
            init_method=init_method,
            bias=bias,
            skip_bias_add=skip_bias_add,
            skip_weight_param_allocation=skip_weight_param_allocation,
            tp_comm_buffer_name=tp_comm_buffer_name,
            is_expert=is_expert,
            symmetric_ar_type=symmetric_ar_type,
            tp_group=tp_group,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboLinear only supports tensor parallel size = 1"

        self.register_buffer("quantized_weight_buffer", None, persistent=False)
        self.register_buffer("quantized_weight_t_buffer", None, persistent=False)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 1, bias not sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(state_dict, prefix, {"weight": 1}, sharded_offsets)

    def __repr__(self):
        return (
            f"{type(self).__name__}(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.use_bias}, TP={self.tp_size})"
        )

    def forward(self, x: torch.Tensor):
        _is_first_microbatch = self.is_first_microbatch

        # Rewrite quant context
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

        with quant_context:
            out = self.forward_internal(x, _is_first_microbatch)

        self.is_first_microbatch = False

        return out

    def forward_internal(
        self,
        x: torch.Tensor,
        is_first_microbatch: bool = False,
    ):
        weight = self._parameters["weight"]
        if self.use_bias:
            bias_tensor = torch.cat([getattr(self, name) for name in self.bias_names])
        original_shape = x.size()
        if not x.is_contiguous():
            x = x.contiguous()
        x = x.view(-1, original_shape[-1])

        if self.offload:
            OFFLOAD_BUFFER.add_offload_tensor(f"linear_input", x)

        if _use_split_wgrad_op():
            from .zbpp_gemm import gemm_with_weight_gradient_store

            out = gemm_with_weight_gradient_store(x, weight, bias=None)
        else:
            if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert (
                    quant_config.mxfp8_scaling()
                    or quant_config.current_scaling()
                    or quant_config.block_scaling()
                ), "Turbo FP8 is enabled but quant config is not mxfp8, current scaling, or block scaling."

                if _turbo_fp8_delayed_scaling(self, quant_config):
                    out = delayed_fp8_linear(
                        self,
                        x,
                        weight,
                        quant_config,
                        _fuse_wgrad_accum_pattern(self.config, weight),
                        is_first_microbatch,
                    )
                elif get_num_microbatches() == 1:
                    out = primus_turbo_torch.ops.gemm_fp8(
                        x,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float8_e4m3,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache
                            or quant_config.current_scaling(),
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    x, quantized_weight = _bridge_weight_grad(
                        x,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    out = primus_turbo_torch.ops.gemm_fp8(
                        x,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert quant_config.mxfp4_scaling(), "Turbo FP4 is enabled but quant config is not mxfp4."

                if get_num_microbatches() == 1:
                    if is_first_microbatch:
                        self.quantized_weight_buffer = torch.empty(
                            0, device=weight.device, dtype=float4_e2m1fn_x2
                        )
                    out = primus_turbo_torch.ops.gemm_fp4(
                        x,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float4_e2m1fn_x2,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache,
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    x, quantized_weight = _bridge_weight_grad(
                        x,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    out = primus_turbo_torch.ops.gemm_fp4(
                        x,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            else:
                out = primus_turbo_torch.ops.gemm(
                    x,
                    weight,
                    trans_a=False,
                    trans_b=True,
                    out_dtype=None,
                    fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                )

        out = out.view(original_shape[0], original_shape[1], -1)

        if self.use_bias:
            out = out + bias_tensor

        return out, None


class PrimusTurboRowParallelLinear(TERowParallelLinear):
    """
    Wrapper for the Transformer-Engine's `Linear` layer but specialized similar
    to megatron's `RowParallelLinear` layer.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        input_is_parallel: bool,
        skip_bias_add: bool,
        is_expert: bool,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        if not input_is_parallel:
            raise ValueError(f"{__class__.__name__} layers do not support input_is_parallel = False")

        _apply_turbo_gemm_backend_env()

        args = get_args()
        self.offload = args.offload and "row_parallel_gemm" in args.offload_ops
        assert not self.offload, "gemm offload still have some problems"

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            config=config,
            init_method=init_method,
            bias=bias,
            input_is_parallel=input_is_parallel,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            tp_group=tp_group,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboRowParallelLinear only supports tensor parallel size = 1"

        self.register_buffer("quantized_weight_buffer", None, persistent=False)
        self.register_buffer("quantized_weight_t_buffer", None, persistent=False)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 1, bias not sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(state_dict, prefix, {"weight": 1}, sharded_offsets)

    def __repr__(self):
        return (
            f"{type(self).__name__}(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.use_bias}, TP={self.tp_size})"
        )

    def forward(self, x: torch.Tensor):
        _is_first_microbatch = self.is_first_microbatch

        # Rewrite quant context
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

        with quant_context:
            out = self.forward_internal(x, _is_first_microbatch)

        self.is_first_microbatch = False

        return out

    def forward_internal(
        self,
        x: torch.Tensor,
        is_first_microbatch: bool = False,
    ):
        weight = self._parameters["weight"]

        if self.use_bias:
            bias_tensor = torch.cat([getattr(self, name) for name in self.bias_names])
        original_shape = x.size()
        if not x.is_contiguous():
            x = x.contiguous()

        if self.offload:
            OFFLOAD_BUFFER.add_offload_tensor(f"row_parallel_linear_input", x)

        x = x.view(-1, original_shape[-1])

        if self.offload:
            OFFLOAD_BUFFER.add_offload_tensor(f"row_parallel_linear_input", x)

        if _use_split_wgrad_op():
            from .zbpp_gemm import gemm_with_weight_gradient_store

            out = gemm_with_weight_gradient_store(x, weight, bias=None)
        else:
            if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert (
                    quant_config.mxfp8_scaling()
                    or quant_config.current_scaling()
                    or quant_config.block_scaling()
                ), "Turbo FP8 is enabled but quant config is not mxfp8, current scaling, or block scaling."

                if _turbo_fp8_delayed_scaling(self, quant_config):
                    out = delayed_fp8_linear(
                        self,
                        x,
                        weight,
                        quant_config,
                        _fuse_wgrad_accum_pattern(self.config, weight),
                        is_first_microbatch,
                    )
                elif get_num_microbatches() == 1:
                    out = primus_turbo_torch.ops.gemm_fp8(
                        x,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float8_e4m3,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache
                            or quant_config.current_scaling(),
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    x, quantized_weight = _bridge_weight_grad(
                        x,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    out = primus_turbo_torch.ops.gemm_fp8(
                        x,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert quant_config.mxfp4_scaling(), "Turbo FP4 is enabled but quant config is not mxfp4."

                if get_num_microbatches() == 1:
                    if is_first_microbatch:
                        self.quantized_weight_buffer = torch.empty(
                            0, device=weight.device, dtype=float4_e2m1fn_x2
                        )
                    out = primus_turbo_torch.ops.gemm_fp4(
                        x,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float4_e2m1fn_x2,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache,
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    x, quantized_weight = _bridge_weight_grad(
                        x,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    out = primus_turbo_torch.ops.gemm_fp4(
                        x,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            else:
                out = primus_turbo_torch.ops.gemm(
                    x,
                    weight,
                    trans_a=False,
                    trans_b=True,
                    out_dtype=None,
                    fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                )

        out = out.view(original_shape[0], original_shape[1], -1)

        if self.use_bias:
            out = out + bias_tensor

        return out, None


class PrimusTurboColumnParallelLinear(TEColumnParallelLinear):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        gather_output: bool,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        skip_weight_param_allocation: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        stride: int = 1,  # TODO(ruibin): compatible with Megatron-LM. Not used.
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        _apply_turbo_gemm_backend_env()

        args = get_args()
        self.offload = args.offload and "column_parallel_gemm" in args.offload_ops
        assert not self.offload, "gemm offload still have some problems"

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            config=config,
            init_method=init_method,
            gather_output=gather_output,
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            skip_weight_param_allocation=skip_weight_param_allocation,
            tp_comm_buffer_name=tp_comm_buffer_name,
            tp_group=tp_group,
            stride=stride,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboColumnParallelLinear only supports tensor parallel size = 1"

        self.register_buffer("quantized_weight_buffer", None, persistent=False)
        self.register_buffer("quantized_weight_t_buffer", None, persistent=False)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict, prefix, {"weight": 0, "bias": 0}, sharded_offsets
        )

    def __repr__(self):
        return (
            f"{type(self).__name__}(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.use_bias}, TP={self.tp_size})"
        )

    def forward(self, x: torch.Tensor):
        _is_first_microbatch = self.is_first_microbatch

        # Rewrite quant context
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

        with quant_context:
            out = self.forward_internal(x, _is_first_microbatch)

        self.is_first_microbatch = False

        return out

    def forward_internal(
        self,
        x: torch.Tensor,
        is_first_microbatch: bool = False,
    ):
        fused_mxfp4_payload = _take_fused_mxfp4_activation(x)
        if fused_mxfp4_payload is not None:
            assert x.is_contiguous(), "fused RMSNorm MXFP4 carrier must remain contiguous"
            assert (
                PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled()
            ), "fused RMSNorm MXFP4 payload reached a non-FP4 linear context"
        weight = self._parameters["weight"]
        if self.use_bias:
            bias_tensor = torch.cat([getattr(self, name) for name in self.bias_names])
        original_shape = x.size()
        if not x.is_contiguous():
            x = x.contiguous()
        x = x.view(-1, original_shape[-1])

        if self.offload:
            OFFLOAD_BUFFER.add_offload_tensor(f"column_parallel_linear_input", x)

        if _use_split_wgrad_op():
            from .zbpp_gemm import gemm_with_weight_gradient_store

            out = gemm_with_weight_gradient_store(x, weight, bias=None)
        else:
            if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert (
                    quant_config.mxfp8_scaling()
                    or quant_config.current_scaling()
                    or quant_config.block_scaling()
                ), "Turbo FP8 is enabled but quant config is not mxfp8, current scaling, or block scaling."

                if _turbo_fp8_delayed_scaling(self, quant_config):
                    out = delayed_fp8_linear(
                        self,
                        x,
                        weight,
                        quant_config,
                        _fuse_wgrad_accum_pattern(self.config, weight),
                        is_first_microbatch,
                    )
                elif get_num_microbatches() == 1:
                    out = primus_turbo_torch.ops.gemm_fp8(
                        x,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float8_e4m3,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache
                            or quant_config.current_scaling(),
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    x, quantized_weight = _bridge_weight_grad(
                        x,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    out = primus_turbo_torch.ops.gemm_fp8(
                        x,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert quant_config.mxfp4_scaling(), "Turbo FP4 is enabled but quant config is not mxfp4."

                if fused_mxfp4_payload is not None:
                    assert can_consume_fused_mxfp4_activation(
                        self
                    ), "fused RMSNorm MXFP4 payload reached an incompatible linear"

                if get_num_microbatches() == 1:
                    if is_first_microbatch:
                        self.quantized_weight_buffer = torch.empty(
                            0, device=weight.device, dtype=float4_e2m1fn_x2
                        )
                    if fused_mxfp4_payload is not None:
                        x = _bridge_activation_grad(x, *fused_mxfp4_payload)
                    out = primus_turbo_torch.ops.gemm_fp4(
                        x,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float4_e2m1fn_x2,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache,
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    x, quantized_weight = _bridge_weight_grad(
                        x,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    if fused_mxfp4_payload is not None:
                        x = _bridge_activation_grad(x, *fused_mxfp4_payload)
                    out = primus_turbo_torch.ops.gemm_fp4(
                        x,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            else:
                out = primus_turbo_torch.ops.gemm(
                    x,
                    weight,
                    trans_a=False,
                    trans_b=True,
                    out_dtype=None,
                    fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                )

        out = out.view(original_shape[0], original_shape[1], -1)

        if self.use_bias:
            out = out + bias_tensor

        return out, None


class PrimusTurboOutputLayer(PrimusTurboColumnParallelLinear):
    """GPTModel's output layer on the Primus-Turbo GEMMs (``turbo_fp8_output_layer``).

    Takes ``tensor_parallel.ColumnParallelLinear``'s output-layer arguments and runs
    :class:`PrimusTurboColumnParallelLinear` inside the model's FP8 context, which the
    output layer, called after the decoder's per-layer contexts, is otherwise outside of.
    With ``fp8_recipe: tensorwise`` its three products (logits, input gradient, weight
    gradient) are Turbo ``gemm_fp8`` with current scaling and BF16 outputs, as in the decoder
    linears. Tensor parallel size 1 only. The checkpoint keys are ``ColumnParallelLinear``'s.

    With ``turbo_fp8_output_layer_fwd_only`` (``fp8_forward_only``) only the logits are FP8, by the
    same forward; the input and weight gradients are ``ColumnParallelLinear``'s BF16 backward on the
    saved BF16 input and weight (:class:`_Fp8ForwardBf16Backward`).
    """

    # keeps current scaling under turbo_fp8_delayed_scaling (its scope is the decoder's linears)
    fp8_delayed_scaling_capable = False

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        init_method: Callable,
        bias: bool = False,
        gather_output: bool = False,
        stride: int = 1,
        keep_master_weight_for_test: bool = False,
        skip_bias_add: bool = False,
        skip_weight_param_allocation: bool = False,
        embedding_activation_buffer=None,
        grad_output_buffer=None,
        is_expert: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        disable_grad_reduce: bool = False,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        unsupported = [
            name
            for name, value in (
                ("bias", bias),
                ("keep_master_weight_for_test", keep_master_weight_for_test),
                (
                    "skip_weight_param_allocation (tied embedding and output weights)",
                    skip_weight_param_allocation,
                ),
                (
                    "embedding_activation_buffer / grad_output_buffer (defer_embedding_wgrad_compute)",
                    embedding_activation_buffer is not None or grad_output_buffer is not None,
                ),
                ("disable_grad_reduce", disable_grad_reduce),
                ("is_expert", is_expert),
            )
            if value
        ]
        if unsupported:
            raise ValueError("turbo_fp8_output_layer does not support: " + ", ".join(unsupported) + ".")
        # The Turbo forward computes the weight gradient in its backward, like ColumnParallelLinear.
        config = copy.copy(config)
        config.delay_wgrad_compute = False
        # gather_output is a no-op at tensor parallel size 1, which the parent requires.
        super().__init__(
            input_size,
            output_size,
            config=config,
            init_method=init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=skip_bias_add,
            is_expert=False,
            tp_comm_buffer_name=tp_comm_buffer_name,
            tp_group=tp_group,
            stride=stride,
        )
        # Checkpoints written with ColumnParallelLinear may lack the extra-state key.
        self._register_load_state_dict_pre_hook(
            lambda state_dict, prefix, *args, **kwargs: state_dict.setdefault(f"{prefix}_extra_state")
        )
        self.fp8_forward_only = bool(getattr(get_args(), "turbo_fp8_output_layer_fwd_only", False))
        self.fp8_bwd_rowwise = bool(getattr(get_args(), "turbo_fp8_output_layer_bwd_rowwise", False))
        if self.fp8_bwd_rowwise and not self.fp8_forward_only:
            raise ValueError("turbo_fp8_output_layer_bwd_rowwise requires turbo_fp8_output_layer_fwd_only.")
        self.fp8_bwd_impl = getattr(get_args(), "turbo_fp8_output_layer_bwd_impl", None) or "turbo_ck"
        if self.fp8_bwd_impl not in OUTPUT_BWD_IMPLS:
            raise ValueError(f"turbo_fp8_output_layer_bwd_impl must be one of {OUTPUT_BWD_IMPLS}.")
        self.ce_fused_topout = bool(getattr(get_args(), "turbo_fp8_output_layer_ce_fused_topout", False))
        if self.ce_fused_topout and not (self.fp8_bwd_rowwise and self.fp8_bwd_impl == "hipblaslt_topout"):
            raise ValueError(
                "turbo_fp8_output_layer_ce_fused_topout requires turbo_fp8_output_layer_bwd_impl: hipblaslt_topout."
            )
        self._dgrad_weight_fp8 = None

    _logged = False

    def get_extra_state(self):
        return None

    def set_extra_state(self, state):
        """Ignored: the layer keeps no extra state (ColumnParallelLinear's checkpoints have none)."""

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
    ):
        if weight is not None and weight is not self.weight:
            raise RuntimeError("turbo_fp8_output_layer does not support a runtime output weight.")
        from primus.backends.megatron.core.fp8_utils import get_fp8_context

        with get_fp8_context(self.config):
            if not PrimusTurboOutputLayer._logged:
                PrimusTurboOutputLayer._logged = True
                quant = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                warning_rank_0(
                    "turbo_fp8_output_layer: output layer "
                    f"{tuple(input_.shape)} x {tuple(self.weight.shape)} runs "
                    + (
                        f"Primus-Turbo gemm_fp8 ({quant.data().granularity.name}, {quant.data().format.name})"
                        if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled()
                        else "Primus-Turbo BF16 gemm (no Turbo FP8 context)"
                    )
                    + (", BF16 backward" if self.fp8_forward_only else "")
                )
            if not self.fp8_forward_only:
                return super().forward(input_)
            # The logits by the forward above, run without autograd: no FP8 copy of the input is kept.
            run_forward = lambda x: super(PrimusTurboOutputLayer, self).forward(x)[0]  # noqa: E731
            if self.fp8_bwd_rowwise:
                # The weight's FP8 copy for the dgrad is made once a step (on the first micro-batch's
                # backward), as the forward's FP8 weight cache is.
                if self.is_first_microbatch:
                    self._dgrad_weight_fp8 = None
                slot = None
                if self.ce_fused_topout:
                    from .ce_fused_topout import CeTopOutSlot

                    slot = CeTopOutSlot()
                out = _Fp8ForwardRowwiseDgrad.apply(input_, self.weight, run_forward, self.config, self, slot)
                if slot is not None:
                    # read by the cross entropy (make_ce_fused_topout_cross_entropy): its backward leaves
                    # the logits gradient's top-out cast here instead of writing it in BF16
                    out._primus_ce_topout_slot = slot
            else:
                out = _Fp8ForwardBf16Backward.apply(input_, self.weight, run_forward, self.config)
            return out, None


class _Fp8ForwardBf16Backward(torch.autograd.Function):
    """Logits from ``run_forward`` (the FP8 forward, called with autograd off); input and weight
    gradients from ``ColumnParallelLinear``'s backward (``LinearWithGradAccumulationAndAsyncCommunication``,
    as installed at run time) on the saved BF16 input and weight, with the arguments
    ``ColumnParallelLinear.forward`` gives it at tensor parallel size 1. The weight gradient therefore
    lands where the BF16 output layer's lands: ``main_grad`` with ``gradient_accumulation_fusion``,
    ``weight.grad`` otherwise."""

    @staticmethod
    def forward(ctx, input_, weight, run_forward, config):
        ctx.save_for_backward(input_, weight)
        ctx.main_grad = getattr(weight, "main_grad", None)
        ctx.gradient_accumulation_fusion = config.gradient_accumulation_fusion
        return run_forward(input_.detach())

    @staticmethod
    def backward(ctx, grad_output):
        import inspect as _inspect

        from megatron.core.tensor_parallel import layers as _layers

        input_, weight = ctx.saved_tensors
        bf16_ctx = types.SimpleNamespace(
            saved_tensors=(input_, weight),
            main_grad=ctx.main_grad,
            weight_main_grad=ctx.main_grad,  # Primus' split-wgrad variant of the function
            use_bias=False,
            gradient_accumulation_fusion=ctx.gradient_accumulation_fusion,
            allreduce_dgrad=False,
            sequence_parallel=False,
            grad_output_buffer=None,
            wgrad_deferral_limit=None,
            tp_group=None,
            gtp_remat_size=1,
        )
        # The undecorated backward: the forward ran outside autocast, so custom_bwd would add nothing.
        backward = _inspect.unwrap(_layers.LinearWithGradAccumulationAndAsyncCommunication.backward)
        grad_input, grad_weight = backward(bf16_ctx, grad_output)[:2]
        return grad_input, grad_weight, None, None


# The rowwise dgrad's FP8 formats, GEMM backend, and whether each row's largest entry (the label's in
# softmax - onehot) is taken out of the cast and added back exactly (b13_check.py measured the choice).
ROWWISE_DGRAD_GRAD_DTYPE = "e4m3"
ROWWISE_DGRAD_WEIGHT_DTYPE = "e4m3"
ROWWISE_DGRAD_BACKEND = "CK"
ROWWISE_DGRAD_TOP_OUT = True


def rowwise_fp8_dgrad(
    grad_2d, weight, weight_fp8, weight_scale_inv, grad_dtype=None, backend=None, top_out=None
):
    """``grad_2d @ weight`` on Turbo's rowwise FP8 GEMM: ``grad_2d`` [T, V] cast with one scale per token
    (row), ``weight_fp8`` [V, H] the weight cast with one scale per column of H
    (:func:`rowwise_fp8_dgrad_weight`). With ``top_out`` each row's largest-magnitude entry is left out of
    the cast and added back after the GEMM as ``value * weight[index]`` (BF16 ``weight``). BF16 output."""
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import float8_e5m2
    from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl

    from ._triton.output_rowwise_dgrad import add_top_rows, cast_rows_top_out

    dtype = {"e4m3": float8_e4m3, "e5m2": float8_e5m2}[grad_dtype or ROWWISE_DGRAD_GRAD_DTYPE]
    top_out = ROWWISE_DGRAD_TOP_OUT if top_out is None else top_out
    grad_fp8, grad_scale_inv, idx, val = cast_rows_top_out(grad_2d, dtype, take_top=top_out)
    out = gemm_fp8_impl(
        grad_fp8,
        grad_scale_inv.view(_rowwise_scale_shape_template()),
        False,
        weight_fp8,
        weight_scale_inv,
        False,
        grad_2d.dtype,
        False,
        granularity=ScalingGranularity.ROWWISE.value,
        default_backend=getattr(BackendType, backend or ROWWISE_DGRAD_BACKEND).value,
    )
    if top_out:
        add_top_rows(out, weight, idx, val)
    return out


@lru_cache(maxsize=None)
def _rowwise_scale_shape_template():
    """The shape Turbo's rowwise ``quantize_fp8`` gives the scale of a [rows, n] tensor along axis -1,
    as ``(-1,)`` or ``(-1, 1)``: the layout its rowwise GEMM expects."""
    from primus_turbo.pytorch.ops.quantization import quantize_fp8

    _, s = quantize_fp8(
        torch.ones(4, 32, device="cuda", dtype=torch.bfloat16),
        float8_e4m3,
        ScalingGranularity.ROWWISE,
        axis=-1,
    )
    return (-1,) + tuple(s.shape[1:])


def rowwise_fp8_dgrad_weight(weight, weight_dtype=None):
    """The output weight [V, H] in FP8 with one scale per column of H, for :func:`rowwise_fp8_dgrad`."""
    from primus_turbo.pytorch.core.low_precision import float8_e5m2
    from primus_turbo.pytorch.ops.quantization import quantize_fp8

    dtype = {"e4m3": float8_e4m3, "e5m2": float8_e5m2}[weight_dtype or ROWWISE_DGRAD_WEIGHT_DTYPE]
    return quantize_fp8(weight.detach(), dtype, ScalingGranularity.ROWWISE, axis=-2)


# turbo_fp8_output_layer_bwd_impl: which GEMMs of the rowwise backward run where. "turbo_ck" is the default
# (Turbo's rowwise GEMM for the dgrad, BF16 wgrad); the two hipBLASLt modes run torch._scaled_mm.
OUTPUT_BWD_IMPLS = ("turbo_ck", "hipblaslt_topout", "dgrad_hipblaslt_topout")


def hipblaslt_dgrad_weight(weight):
    """The output weight [V, H] in e4m3 with one scale per column of H, stored transposed ([H, V]
    contiguous: ``.t()`` is the column-major B of ``torch._scaled_mm``), and its scale_inv [H]."""
    from ._triton.output_rowwise_dgrad import cast_cols_t

    return cast_cols_t(weight.detach(), float8_e4m3)


def hipblaslt_topout_cast(grad_2d):
    """The logits gradient [T, V] in e4m3 per token, each row's largest entry taken out:
    (q, scale_inv [T], index [T], value [T])."""
    from ._triton.output_rowwise_dgrad import cast_rows_top_out

    return cast_rows_top_out(grad_2d, float8_e4m3, take_top=True)


def hipblaslt_fp8_dgrad(cast, weight, weight_fp8_t, weight_scale_inv):
    """dX [T, H] BF16 = (q @ Wq) * s_t * s_W on hipBLASLt, then the taken-out entries added back
    exactly: ``dX[t] += value[t] * W[index[t]]``."""
    from ._triton.output_rowwise_dgrad import add_top_rows

    q, s_t, idx, val = cast
    _pin_tuned_gemms()
    out = torch._scaled_mm(
        q,
        weight_fp8_t.t(),
        scale_a=s_t.view(-1, 1),
        scale_b=weight_scale_inv.view(1, -1),
        out_dtype=torch.bfloat16,
    )
    return add_top_rows(out, weight, idx, val)


# PRIMUS_OUT_TUNED_GEMMS=1: the output layer's two e4m3 GEMMs on the hipBLASLt solutions TunableOp found for
# them at the shapes in out_layer_tuned.csv (beside this file), read once, never tuned in the training. TunableOp
# is enabled with tuning and recording off: a GEMM is looked up in the file, and every GEMM whose shape is not
# there runs its default solution, as with TunableOp off. TunableOp is process-wide: any other GEMM of the
# process with a shape and type listed in the file also runs the listed solution. With the switch off again
# (a later training in the process), TunableOp is turned back off.
_TUNED_READ = False


_TUNABLE_BEFORE = {}  # TunableOp's settings before _pin_tuned_gemms changed them


def unpin_tuned_gemms():
    """TunableOp's settings back as they were, if ``_pin_tuned_gemms`` changed them."""
    global _TUNED_READ
    if _TUNED_READ:
        tun = torch.cuda.tunable
        tun.enable(_TUNABLE_BEFORE.get("enabled", False))
        tun.tuning_enable(_TUNABLE_BEFORE.get("tuning", False))
        _TUNED_READ = False


def _pin_tuned_gemms():
    global _TUNED_READ
    on = os.environ.get("PRIMUS_OUT_TUNED_GEMMS", "0") == "1"
    if not on:
        unpin_tuned_gemms()
    if not on or _TUNED_READ:
        return
    _TUNED_READ = True
    tun = torch.cuda.tunable
    _TUNABLE_BEFORE.update(enabled=tun.is_enabled(), tuning=tun.tuning_is_enabled())
    tun.enable(True)
    tun.tuning_enable(False)
    if hasattr(tun, "record_untuned_enable"):
        tun.record_untuned_enable(False)
    tun.read_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_layer_tuned.csv"))


@lru_cache(maxsize=4)
def _ones_scale(n, device):
    return torch.ones((n, 1), device=device, dtype=torch.float32)


def hipblaslt_fp8_wgrad(cast, x_2d, accumulate_into=None, q_t=None):
    """dW [V, H] = q^T @ (s_t * x) on hipBLASLt (q^T one FP8 transpose, or ``q_t`` when the caller has it;
    s_t * x cast per column of H), then ``dW[index[t]] += value[t] * x[t]``. With ``accumulate_into``
    (``main_grad``) both are added into it and it is returned; otherwise an FP32 dW is returned."""
    from ._triton.output_rowwise_dgrad import cast_cols_t, transpose_2d

    q, s_t, idx, val = cast
    if q_t is None:
        q_t = transpose_2d(q)
    x_fp8_t, x_scale_inv = cast_cols_t(x_2d, float8_e4m3, row_scale=s_t)
    out = torch._scaled_mm(
        q_t,
        x_fp8_t.t(),
        scale_a=_ones_scale(q_t.shape[0], q_t.device),
        scale_b=x_scale_inv.view(1, -1),
        out_dtype=torch.bfloat16,  # hipBLASLt's rowwise _scaled_mm refuses FP32 output (ValueError)
    )
    del q_t, x_fp8_t
    if accumulate_into is None and _topadd_rows():
        return _add_top_rows_touched(out, x_2d, idx, val)
    if accumulate_into is None:
        accumulate_into = out.float()
    else:
        accumulate_into.add_(out)
    del out
    top = (x_2d.float() * val.view(-1, 1)).to(accumulate_into.dtype)
    accumulate_into.index_add_(0, idx.long(), top)
    return accumulate_into


# PRIMUS_OUT_TOPADD_ROWS=1: the label-term correction of dW on the touched rows only. Without it the whole
# [V, H] BF16 GEMM output is converted to FP32, the T label rows are index_added, and the [V, H] result is
# converted back to BF16 (two [V, H] round trips). The rows no label touches come back unchanged from a
# BF16 -> FP32 -> BF16 round trip, so only the touched rows need the FP32 add: the same association (the GEMM's
# row first, then each label's term), the result bitwise equal. No host sync: the touched rows get one slot each
# from the sorted labels, without torch.unique's count.
def _topadd_rows():
    """PRIMUS_OUT_TOPADD_ROWS, read at the call (a launcher or a config's env block may set it after import)."""
    return os.environ.get("PRIMUS_OUT_TOPADD_ROWS", "0") == "1"


def _add_top_rows_touched(out, x_2d, idx, val):
    """``out`` [V, H] BF16; returns it with ``out[idx[t]] += val[t] * x[t]`` added in FP32 per touched row."""
    idx = idx.long()
    sidx, order = torch.sort(idx)
    first = torch.ones_like(sidx, dtype=torch.bool)
    first[1:] = sidx[1:] != sidx[:-1]
    slot_sorted = torch.cumsum(first, 0) - 1
    slot = torch.empty_like(slot_sorted)
    slot[order] = slot_sorted
    rows = out.index_select(0, sidx).float()  # duplicate labels write the same row into the same slot
    acc = torch.zeros_like(rows)
    acc.index_copy_(0, slot_sorted, rows)
    acc.index_add_(0, slot, x_2d.float() * val.view(-1, 1))
    out.index_copy_(0, sidx, acc.index_select(0, slot_sorted).to(out.dtype))
    return out


class _Fp8ForwardRowwiseDgrad(torch.autograd.Function):
    """``turbo_fp8_output_layer_bwd_rowwise``. With ``turbo_fp8_output_layer_bwd_impl`` ``hipblaslt_topout``
    the input and weight gradients run on hipBLASLt's scaled GEMM (:func:`hipblaslt_fp8_dgrad`,
    :func:`hipblaslt_fp8_wgrad`, one top-out cast of the logits gradient shared by both);
    ``dgrad_hipblaslt_topout`` runs the input gradient so and keeps the BF16 weight gradient below.
    ``turbo_ck`` (the default): logits as :class:`_Fp8ForwardBf16Backward`; the input
    gradient on Turbo's rowwise FP8 GEMM (:func:`rowwise_fp8_dgrad`, the weight's FP8 copy cached on
    ``layer`` for the step); the weight gradient ``ColumnParallelLinear``'s BF16 one at tensor parallel
    size 1 (the same GEMM calls, so the same bits): ``wgrad_gemm_accum_fp32/fp16`` into ``main_grad``
    with ``gradient_accumulation_fusion``, ``dY^T @ x`` otherwise."""

    @staticmethod
    def forward(ctx, input_, weight, run_forward, config, layer, slot=None):
        ctx.save_for_backward(input_, weight)
        ctx.main_grad = getattr(weight, "main_grad", None)
        ctx.gradient_accumulation_fusion = config.gradient_accumulation_fusion
        ctx.layer = layer
        ctx.slot = slot
        return run_forward(input_.detach())

    @staticmethod
    def backward(ctx, grad_output):
        from megatron.core.tensor_parallel import layers as _layers

        input_, weight = ctx.saved_tensors
        layer = ctx.layer
        impl = layer.fp8_bwd_impl
        x_2d = input_.contiguous().view(-1, input_.shape[-1])
        slot = ctx.slot
        if slot is not None and slot.cast is not None:
            # turbo_fp8_output_layer_ce_fused_topout: the cross entropy's backward made the top-out cast
            # and its transpose; grad_output is a placeholder (an expanded zero), never read.
            cast, q_t = slot.cast, slot.q_t
            slot.cast = slot.q_t = None
            del grad_output
            if layer._dgrad_weight_fp8 is None:
                layer._dgrad_weight_fp8 = hipblaslt_dgrad_weight(weight)
            grad_input = hipblaslt_fp8_dgrad(cast, weight, *layer._dgrad_weight_fp8).view(input_.shape)
            if ctx.gradient_accumulation_fusion:
                hipblaslt_fp8_wgrad(cast, x_2d, ctx.main_grad, q_t=q_t)
                grad_weight = _dummy_wgrad_after_main_grad(weight, ctx.main_grad, input_.dtype)
            else:
                grad_weight = hipblaslt_fp8_wgrad(cast, x_2d, q_t=q_t).to(input_.dtype)
            return grad_input, grad_weight, None, None, None, None
        grad_output = grad_output.contiguous()
        grad_2d = grad_output.view(-1, grad_output.shape[-1])
        if impl == "turbo_ck":
            if layer._dgrad_weight_fp8 is None:
                layer._dgrad_weight_fp8 = rowwise_fp8_dgrad_weight(weight)
            grad_input = rowwise_fp8_dgrad(grad_2d, weight, *layer._dgrad_weight_fp8).view(input_.shape)
        else:
            if layer._dgrad_weight_fp8 is None:
                layer._dgrad_weight_fp8 = hipblaslt_dgrad_weight(weight)
            cast = hipblaslt_topout_cast(grad_2d)
            grad_input = hipblaslt_fp8_dgrad(cast, weight, *layer._dgrad_weight_fp8).view(input_.shape)

        if impl == "hipblaslt_topout":
            del grad_2d, grad_output
            if ctx.gradient_accumulation_fusion:
                hipblaslt_fp8_wgrad(cast, x_2d, ctx.main_grad)
                grad_weight = _dummy_wgrad_after_main_grad(weight, ctx.main_grad, input_.dtype)
            else:
                grad_weight = hipblaslt_fp8_wgrad(cast, x_2d).to(input_.dtype)
        elif ctx.gradient_accumulation_fusion:
            main_grad = ctx.main_grad
            if main_grad.dtype == torch.float32:
                _layers.fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(x_2d, grad_2d, main_grad)
            elif main_grad.dtype in (torch.float16, torch.bfloat16):
                _layers.fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(x_2d, grad_2d, main_grad)
            else:
                raise RuntimeError("Unsupported gradient type for gradient accumulation fusion")
            grad_weight = _dummy_wgrad_after_main_grad(weight, main_grad, input_.dtype)
        else:
            grad_weight = grad_2d.t().matmul(x_2d)
        return grad_input, grad_weight, None, None, None, None


def _dummy_wgrad_after_main_grad(weight, main_grad, dtype):
    """What ColumnParallelLinear returns as the weight gradient once it is in ``main_grad``."""
    from megatron.core.tensor_parallel import layers as _layers

    if not hasattr(weight, "grad_added_to_main_grad"):
        return None
    zero = getattr(weight, "zero_out_wgrad", False)
    weight.grad_added_to_main_grad = True
    if _layers.HAVE_TE:
        return _layers.get_dummy_wgrad(list(main_grad.shape), dtype, zero=zero)
    return (torch.zeros if zero else torch.empty)(main_grad.shape, dtype=dtype, device=main_grad.device)


class PrimusTurboLayerNormColumnParallelLinear(TELayerNormColumnParallelLinear):
    """
    Wrapper for the Transformer-Engine's `LayerNormLinear` layer that combines
    layernorm and linear layers
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        init_method: Callable,
        gather_output: bool,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        skip_weight_param_allocation: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        stride: int = 1,
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        _apply_turbo_gemm_backend_env()

        args = get_args()
        self.offload = args.offload and "column_parallel_gemm" in args.offload_ops
        assert not self.offload, "gemm offload still have some problems"

        super().__init__(
            input_size,
            output_size,
            config=config,
            init_method=init_method,
            gather_output=gather_output,
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            skip_weight_param_allocation=skip_weight_param_allocation,
            tp_comm_buffer_name=tp_comm_buffer_name,
            tp_group=tp_group,
            stride=stride,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboLayerNormColumnParallelLinear only supports tensor parallel size = 1"

        self.register_buffer("quantized_weight_buffer", None, persistent=False)
        self.register_buffer("quantized_weight_t_buffer", None, persistent=False)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Sharding along axis 0, bias sharded"""
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(
            state_dict, prefix, {"weight": 0, "bias": 0}, sharded_offsets
        )

    def __repr__(self):
        return (
            f"{type(self).__name__}(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.use_bias}, TP={self.tp_size})"
        )

    def forward(self, x):
        _is_first_microbatch = self.is_first_microbatch

        # Rewrite quant context
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)

        with quant_context:
            out = self.forward_internal(x, _is_first_microbatch)

        self.is_first_microbatch = False

        return out

    def forward_internal(self, x, is_first_microbatch: bool = False):
        """Forward."""
        fused_mxfp4_payload = _take_fused_mxfp4_activation(x)
        if fused_mxfp4_payload is not None:
            assert getattr(
                self, "_skip_fused_norm", False
            ), "fused RMSNorm MXFP4 payload requires the fused layernorm to be skipped"
            assert x.is_contiguous(), "fused RMSNorm MXFP4 carrier must remain contiguous"
            assert (
                PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled()
            ), "fused RMSNorm MXFP4 payload reached a non-FP4 linear context"

        norm_weight = self.layer_norm_weight
        if self.zero_centered_gamma:
            # TE's LayerNormLinear stores gamma centered on zero (zero init) and
            # applies (1 + w) in its own forward; both norms below take the scale
            # verbatim, so the +1 has to happen here or every output is zero.
            # Same fix as PrimusTurboRMSNorm.forward.
            norm_weight = norm_weight + 1
        if self.config.normalization == "LayerNorm":
            norm_out = torch.nn.functional.layer_norm(
                x, [x.size(-1)], norm_weight, self.layer_norm_bias, self.eps
            )
        elif self.config.normalization == "RMSNorm":
            from primus_turbo.pytorch.ops.normalization import rmsnorm

            if getattr(self, "_skip_fused_norm", False):
                # x arrives normalized by fused_residual_rmsnorm, which applies the +1 itself
                norm_out = x
            else:
                norm_out = rmsnorm(x, norm_weight, self.eps)
        else:
            assert False, "Not support normalization type."

        weight = self._parameters["weight"]
        if self.use_bias:
            bias_tensor = torch.cat([getattr(self, name) for name in self.bias_names])
        else:
            bias_tensor = None

        original_shape = x.size()
        if not norm_out.is_contiguous():
            norm_out = norm_out.contiguous()
        inp = norm_out.view(-1, original_shape[-1])

        if _use_split_wgrad_op():
            assert fused_mxfp4_payload is None, "fused RMSNorm MXFP4 payload is incompatible with split wgrad"
            from .zbpp_gemm import gemm_with_weight_gradient_store

            out = gemm_with_weight_gradient_store(inp, weight, bias=None)
        else:
            if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert (
                    quant_config.mxfp8_scaling()
                    or quant_config.current_scaling()
                    or quant_config.block_scaling()
                ), "Turbo FP8 is enabled but quant config is not mxfp8, current scaling, or block scaling."

                if _turbo_fp8_delayed_scaling(self, quant_config):
                    out = delayed_fp8_linear(
                        self,
                        inp,
                        weight,
                        quant_config,
                        _fuse_wgrad_accum_pattern(self.config, weight),
                        is_first_microbatch,
                    )
                elif get_num_microbatches() == 1:
                    out = primus_turbo_torch.ops.gemm_fp8(
                        inp,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float8_e4m3,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache
                            or quant_config.current_scaling(),
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    inp, quantized_weight = _bridge_weight_grad(
                        inp,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    out = primus_turbo_torch.ops.gemm_fp8(
                        inp,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
                quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
                assert quant_config.mxfp4_scaling(), "Turbo FP4 is enabled but quant config is not mxfp4."

                if fused_mxfp4_payload is not None:
                    assert can_consume_fused_mxfp4_activation(
                        self
                    ), "fused RMSNorm MXFP4 payload reached an incompatible linear"

                if get_num_microbatches() == 1:
                    if is_first_microbatch:
                        self.quantized_weight_buffer = torch.empty(
                            0, device=weight.device, dtype=float4_e2m1fn_x2
                        )
                    legacy_prequant = getattr(self, "_prequant_x", None)
                    if legacy_prequant is not None:
                        raise RuntimeError(
                            "Primus-Turbo gemm_fp4 does not support the legacy "
                            "PRIMUS_FUSED_RMSNORM_MXFP4 prequantized tuple"
                        )
                    if fused_mxfp4_payload is not None:
                        inp = _bridge_activation_grad(inp, *fused_mxfp4_payload)
                    out = primus_turbo_torch.ops.gemm_fp4(
                        inp,
                        weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                    )
                else:
                    if is_first_microbatch:
                        (
                            self.quantized_weight_buffer,
                            self.quantized_weight_t_buffer,
                        ) = _maybe_create_quantized_weight_buffers(
                            weight,
                            float4_e2m1fn_x2,
                            quant_config,
                            disable_parameter_transpose_cache=self.disable_parameter_transpose_cache,
                        )

                    fuse_pattern = _fuse_wgrad_accum_pattern(self.config, weight)
                    inp, quantized_weight = _bridge_weight_grad(
                        inp,
                        weight,
                        PrimusTurboQuantizedTensorPair(
                            data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                        ),
                        fuse_wgrad_accum=fuse_pattern is not None,
                    )
                    if fused_mxfp4_payload is not None:
                        inp = _bridge_activation_grad(inp, *fused_mxfp4_payload)
                    out = primus_turbo_torch.ops.gemm_fp4(
                        inp,
                        quantized_weight,
                        trans_a=False,
                        trans_b=True,
                        out_dtype=None,
                        config=quant_config.data(),
                        fuse_bgrad_accum_pattern=fuse_pattern,
                    )
            else:
                out = primus_turbo_torch.ops.gemm(
                    inp,
                    weight,
                    trans_a=False,
                    trans_b=True,
                    out_dtype=None,
                    fuse_bgrad_accum_pattern=_fuse_wgrad_accum_pattern(self.config, weight),
                )

        out = out.view(original_shape[0], original_shape[1], -1)

        if self.use_bias:
            out = out + bias_tensor

        return out, None


def _make_primus_turbo_norm_te_column_parallel_linear():
    """Build a layernorm+linear module that keeps the GEMM on Transformer Engine.

    ``PrimusTurboLayerNormColumnParallelLinear`` above routes both the norm and
    the GEMM through Turbo. On the GPT-OSS-20B shapes only the norm is worth
    moving: Turbo's Triton rmsnorm is markedly cheaper than TE's ``general``
    kernels (measured 21.3 ms/step against 26.9 with the dgamma fix, and 38.5
    without it), while Turbo's dense FP8 GEMM is slower than hipBLASLt here
    (69.6 ms/step against 59.7).

    TE fuses norm and GEMM inside one autograd function, so there is no way to
    substitute just the norm. This composes ``PrimusTurboRMSNorm`` with
    ``TEColumnParallelLinear`` instead, trading the fused launch for the faster
    norm. Built in a factory so the TE import stays lazy.
    """
    import torch.nn as nn
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        _get_extra_te_kwargs,
    )

    class PrimusTurboNormTEColumnParallelLinear(nn.Module):
        """See ``_make_primus_turbo_norm_te_column_parallel_linear``."""

        def __init__(
            self,
            input_size: int,
            output_size: int,
            *,
            config: TransformerConfig,
            init_method: Callable,
            gather_output: bool,
            bias: bool,
            skip_bias_add: bool,
            is_expert: bool,
            skip_weight_param_allocation: bool = False,
            tp_comm_buffer_name: Optional[str] = None,
            tp_group: Optional[torch.distributed.ProcessGroup] = None,
            stride: int = 1,
            name: Optional[str] = None,  # passed by Megatron-core >= 0.19
            pg_collection: Optional[ProcessGroupCollection] = None,  # passed by Megatron-LM main
        ):
            super().__init__()
            self.config = config
            # Mirror the kwargs TELayerNormColumnParallelLinear feeds into
            # te.pytorch.LayerNormLinear, so the norm behaves identically.
            extra = _get_extra_te_kwargs(config)
            self.layernorm = PrimusTurboRMSNorm(
                normalized_shape=input_size,
                eps=config.layernorm_epsilon,
                sequence_parallel=config.sequence_parallel,
                zero_centered_gamma=config.layernorm_zero_centered_gamma,
                params_dtype=extra.get("params_dtype", torch.float32),
                device=extra.get("device", torch.cuda.current_device()),
            )
            self.linear = TEColumnParallelLinear(
                input_size=input_size,
                output_size=output_size,
                config=config,
                init_method=init_method,
                gather_output=gather_output,
                bias=bias,
                skip_bias_add=skip_bias_add,
                is_expert=is_expert,
                skip_weight_param_allocation=skip_weight_param_allocation,
                tp_comm_buffer_name=tp_comm_buffer_name,
                tp_group=tp_group,
                **({"name": name} if name is not None else {}),
                **({"pg_collection": pg_collection} if pg_collection is not None else {}),
            )

        def finish_init(self, quantization_config):
            """Forward TE per-module precision onto the inner linear.

            gpt_model walks named_modules and only calls finish_init on
            modules that define it. This wrapper sits at linear_qkv; the TE
            recipe glob is written for that name. Without this forward, the
            matcher never reaches self.linear (path linear_qkv.linear) and
            QKV stays on the experiment-wide MXFP4 autocast.
            """
            if hasattr(self.linear, "finish_init"):
                self.linear.finish_init(quantization_config)

        # Callers reach for these names on the fused TE module directly
        # (te_op_fuser, modelopt state-dict hooks, checkpoint conversion), so
        # expose them rather than forcing every caller to know the layout.
        @property
        def layer_norm_weight(self):
            return self.layernorm.weight

        @property
        def normalization(self):
            return self.config.normalization

        @property
        def weight(self):
            return self.linear.weight

        @property
        def bias(self):
            return getattr(self.linear, "bias", None)

        @property
        def in_features(self):
            return self.linear.in_features

        @property
        def out_features(self):
            return self.linear.out_features

        def forward(self, x):
            return self.linear(self.layernorm(x))

        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            """Flatten to the names a checkpoint from the fused class carries."""
            sd = {}
            sd.update(
                self.linear.sharded_state_dict(
                    prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
                )
            )
            norm_sd = self.layernorm.state_dict(prefix="", keep_vars=True)
            sd.update(
                make_sharded_tensors_for_checkpoint(
                    {"layer_norm_weight": norm_sd["weight"]}, prefix, {}, sharded_offsets
                )
            )
            return sd

        def __repr__(self):
            return (
                f"{type(self).__name__}(in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"norm={type(self.layernorm).__name__})"
            )

    return PrimusTurboNormTEColumnParallelLinear


def fused_bias_act_with_probs(
    intermediate_parallel: torch.Tensor,
    bias_parallel: torch.Tensor,
    permuted_probs: torch.Tensor,
    tokens_per_experts: torch.Tensor,
    activation_func: str,
    clamp_value: Optional[float] = None,
):
    assert intermediate_parallel.ndim == 2
    assert permuted_probs.ndim == 1
    assert tokens_per_experts.device == intermediate_parallel.device

    # TODO(ruibin): fuse bias addition with activation function
    if bias_parallel is not None:
        intermediate_parallel = intermediate_parallel + bias_parallel

    num_tokens = intermediate_parallel.shape[0]
    row_mask = primus_turbo_torch.ops.tokens_per_expert_to_mask(tokens_per_experts, num_tokens)

    # TODO(ruibin): support more activation functions
    if activation_func == "silu":
        fused_act_with_probs = primus_turbo_torch.ops.swiglu_with_probs
    elif activation_func == "gelu":
        fused_act_with_probs = primus_turbo_torch.ops.geglu_with_probs
    else:
        raise ValueError(f"Activation function {activation_func} is not supported.")

    return fused_act_with_probs(intermediate_parallel, permuted_probs, row_mask, clamp_limit=clamp_value)


class PrimusTurboGroupedLinear(TEGroupedLinear):
    """
    Wrapper for the PrimusTurbo `grouped_gemm` ops.
    """

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        parallel_mode: Optional[str],
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool = False,
        tp_comm_buffer_name: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        _apply_turbo_grouped_gemm_backend_env()

        args = get_args()
        self.offload = args.offload and "column_parallel_gemm" in args.offload_ops
        assert not self.offload, "gemm offload still have some problems"

        super().__init__(
            num_gemms,
            input_size,
            output_size,
            parallel_mode=parallel_mode,
            config=config,
            init_method=init_method,
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            pg_collection=pg_collection,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboGroupedLinear only supports tensor parallel size = 1"

        w0 = self.weight0
        buffer = torch.empty(
            self.num_gemms,
            self.out_features,
            self.in_features,
            device=w0.device,
            dtype=w0.dtype,
        )

        with torch.no_grad():
            for i in range(self.num_gemms):
                weight = getattr(self, f"weight{i}")
                buffer[i].copy_(weight)

        self.register_parameter("weights", torch.nn.Parameter(buffer))

        # Capture the per-expert weights' extra attributes BEFORE deleting them.
        saved_weight_attrs = [dict(getattr(self, f"weight{i}").__dict__) for i in range(self.num_gemms)]

        # All experts share the same routing/parallel markers, so weight0's are
        # representative for the consolidated parameter.
        for attr_name, attr_val in saved_weight_attrs[0].items():
            setattr(self.weights, attr_name, attr_val)

        # Free the per-expert weight{i} Parameters now that their data has been
        # consolidated into self.weights.
        for i in range(self.num_gemms):
            name = f"weight{i}"
            if name in self._parameters:
                del self._parameters[name]

        gc.collect()
        torch.cuda.empty_cache()

        # Defer weight{i} view registration until after DDP has remapped
        # self.weights into the distributed-optimizer param buffer. Registering
        # views here would pin the pre-remap storage and leave a duplicate copy
        # of the consolidated weights resident on GPU.
        self._saved_weight_attrs = saved_weight_attrs
        self._weight_views_registered = False
        self.register_forward_pre_hook(self._forward_pre_hook_ensure_weight_views)

        self.register_buffer("quantized_weight_buffer", None, persistent=False)
        self.register_buffer("quantized_weight_t_buffer", None, persistent=False)
        self.cache_quantized_weights = getattr(args, "turbo_grouped_gemm_cache_quantized_weights", True)

    def _ensure_weight_views(self) -> None:
        """Register per-expert weight{i} views after DDP param-buffer remap."""
        if self._weight_views_registered:
            return

        for i in range(self.num_gemms):
            weight_i = torch.nn.Parameter(self.weights[i], requires_grad=False)
            for attr_name, attr_val in self._saved_weight_attrs[i].items():
                setattr(weight_i, attr_name, attr_val)
            self.register_parameter(f"weight{i}", weight_i)

        self._weight_views_registered = True

    @staticmethod
    def _forward_pre_hook_ensure_weight_views(module, _inputs):
        module._ensure_weight_views()

    def state_dict(self, *args, **kwargs):
        self._ensure_weight_views()
        return super().state_dict(*args, **kwargs)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Accept the stacked ``weights`` alone (torch_dist) or the per-expert ``weight{i}`` alone
        (TE grouped linears); ``weight{i}`` are views of ``weights``, so either fills both."""
        self._ensure_weight_views()
        stacked = f"{prefix}weights"
        views = [f"{prefix}weight{i}" for i in range(self.num_gemms)]
        has_stacked = stacked in state_dict
        has_views = all(key in state_dict for key in views)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if has_views and not has_stacked and stacked in missing_keys:
            missing_keys.remove(stacked)
        if has_stacked and not has_views:
            missing_keys[:] = [key for key in missing_keys if key not in views]

    def _sharded_state_dict_grouped(self, tp_axis_map, prefix="", sharded_offsets=(), metadata=None):
        """TE's per-expert checkpoint tensors, written from the stacked ``weights``.

        The distributed optimizer looks up every trained parameter in the model's sharded
        state dict, so ``weights`` replaces its ``weight{i}`` views there, as a factory that
        builds TE's per-expert tensors (same keys and expert offsets) and stacks them on load.
        """
        # With singleton_local_shards, TE gives every expert its own key, which build() below would
        # collapse onto one; Megatron's training saves always use False.
        assert not (metadata or {}).get(
            "singleton_local_shards"
        ), "Turbo grouped weights support only singleton_local_shards=False"
        sharded = super()._sharded_state_dict_grouped(tp_axis_map, prefix, sharded_offsets, metadata)
        experts = [sharded.pop(f"{prefix}weight{i}") for i in range(self.num_gemms)]

        def build(key, data, replica_id, flattened_range):
            assert flattened_range is None, (
                "Turbo grouped weights don't support the distributed optimizer's flattened "
                "(fully_sharded_model_space) checkpoint format; use dist_ckpt_optim_fully_reshardable "
                "or the default dp_reshardable format"
            )
            return {
                i: replace(expert, key=key, data=data[i], dtype=data.dtype, replica_id=replica_id)
                for i, expert in enumerate(experts)
            }

        def merge(loaded):
            return torch.stack([loaded[i] for i in range(len(experts))])

        sharded[f"{prefix}weights"] = ShardedTensorFactory(
            experts[0].key, self.weights, build, merge, replica_id=experts[0].replica_id
        )
        return sharded

    def prepare_weights(self, x: torch.Tensor, turbo_op: str = "grouped_gemm", weight_role: str = "b"):
        """Resolve the weight operand for grouped GEMM / fused grouped MLP.

        Owns ``is_first_microbatch``: first-microbatch quantized-weight cache,
        the MXFP4 de-osc dtype marker, and :func:`_bridge_weight_grad` so DDP
        still sees ``main_grad`` on the real ``self.weights`` Parameter.
        Returns ``(x, weight, fuse_wgrad_accum_pattern)`` where ``weight`` is
        either that Parameter or a :class:`PrimusTurboQuantizedTensorPair`.

        ``turbo_op`` / ``weight_role`` name the Turbo op and operand that consume
        the weight; the FP8 cache is stored in that op's layout (see
        ``_TURBO_FP8_WEIGHT_PAD``).
        """
        self._ensure_weight_views()
        weights = self.weights
        is_first_microbatch = self.is_first_microbatch
        self.is_first_microbatch = False
        fuse_wgrad_accum_pattern = _fuse_wgrad_accum_pattern(self.config, weights, grouped=True)

        if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
            quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
            # Without the cache the op quantizes the bf16 weights itself on every call, as with one micro-batch.
            if get_num_microbatches() == 1 or not getattr(self, "cache_quantized_weights", True):
                return x, weights, fuse_wgrad_accum_pattern
            if is_first_microbatch:
                (
                    self.quantized_weight_buffer,
                    self.quantized_weight_t_buffer,
                ) = _maybe_create_quantized_weight_buffers(
                    weights,
                    float8_e4m3,
                    quant_config,
                    disable_parameter_transpose_cache=self.disable_parameter_transpose_cache
                    or quant_config.current_scaling(),
                    weight_pad=_turbo_fp8_weight_pad(
                        turbo_op, weight_role, quant_config.data().granularity, weights.shape
                    ),
                )
            x, quantized_weights = _bridge_weight_grad(
                x,
                weights,
                PrimusTurboQuantizedTensorPair(
                    data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                ),
                fuse_wgrad_accum=fuse_wgrad_accum_pattern is not None,
            )
            return x, quantized_weights, fuse_wgrad_accum_pattern

        if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
            quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
            if get_num_microbatches() == 1:
                # Direct path quantizes bf16 internally. Mark float4_e2m1fn_x2 so
                # de-osc can tell MXFP4 weights from an FP8 quantized_weight_buffer.
                if is_first_microbatch:
                    self.quantized_weight_buffer = torch.empty(
                        0, device=weights.device, dtype=float4_e2m1fn_x2
                    )
                return x, weights, fuse_wgrad_accum_pattern
            if is_first_microbatch:
                (
                    self.quantized_weight_buffer,
                    self.quantized_weight_t_buffer,
                ) = _maybe_create_quantized_weight_buffers(
                    weights,
                    float4_e2m1fn_x2,
                    quant_config,
                    disable_parameter_transpose_cache=self.disable_parameter_transpose_cache,
                )
            x, quantized_weights = _bridge_weight_grad(
                x,
                weights,
                PrimusTurboQuantizedTensorPair(
                    data=self.quantized_weight_buffer, data_t=self.quantized_weight_t_buffer
                ),
                fuse_wgrad_accum=fuse_wgrad_accum_pattern is not None,
            )
            return x, quantized_weights, fuse_wgrad_accum_pattern

        # Where the BF16 wgrad backend cannot add into main_grad, these weights keep DDP's separate add.
        if fuse_wgrad_accum_pattern is not None and not _bf16_grouped_wgrad_can_accumulate(weights.main_grad):
            fuse_wgrad_accum_pattern = None
        return x, weights, fuse_wgrad_accum_pattern

    def forward(self, x: torch.Tensor, m_splits: torch.Tensor):
        quant_context = _get_fp8_autocast_for_quant_params(self.te_quant_params, self.training)
        with quant_context:
            out = self.forward_internal(x, m_splits)
        return out

    def forward_internal(
        self,
        x: torch.Tensor,
        m_splits: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward step of the legacy PrimusTurbo grouped-gemm MLP."""
        # NOTE: keep x and m_splits on the same device
        if m_splits.device != x.device:
            m_splits = m_splits.to(x.device)

        x, weights, fuse_wgrad_accum_pattern = self.prepare_weights(x)

        if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
            quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
            assert (
                quant_config.mxfp8_scaling() or quant_config.current_scaling() or quant_config.block_scaling()
            ), "Turbo FP8 is enabled but quant config is not mxfp8, current scaling, or block scaling."
            out = primus_turbo_torch.ops.grouped_gemm_fp8(
                x,
                weights,
                m_splits,
                trans_b=True,
                config=quant_config.data(),
                fuse_bgrad_accum_pattern=fuse_wgrad_accum_pattern,
            )
        elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
            quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
            assert quant_config.mxfp4_scaling(), "Turbo FP4 is enabled but quant config is not mxfp4."
            out = primus_turbo_torch.ops.grouped_gemm_fp4(
                x,
                weights,
                m_splits,
                trans_b=True,
                config=quant_config.data(),
                fuse_bgrad_accum_pattern=fuse_wgrad_accum_pattern,
            )
        else:
            out = primus_turbo_torch.ops.grouped_gemm(
                x,
                weights,
                m_splits,
                trans_b=True,
                fuse_bgrad_accum_pattern=fuse_wgrad_accum_pattern,
            )

        return out, None


class PrimusTurboColumnParallelGroupedLinear(PrimusTurboGroupedLinear):
    """
    Wrapper for the PrimusTurboGroupedLinear layer but specialized
    to column-parallel style.
    """

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        tp_comm_buffer_name: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        super().__init__(
            num_gemms=num_gemms,
            input_size=input_size,
            output_size=output_size,
            parallel_mode="column",
            config=config,
            init_method=condition_init_method(config, init_method),
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            pg_collection=pg_collection,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboColumnParallelGroupedLinear only supports tensor parallel size = 1"

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Same as TEColumnParallelGroupedLinear: one key per weight, experts on the EP axis."""
        tp_axis_map = {}
        for gemm_idx in range(self.num_gemms):
            tp_axis_map.update({f"{gemm_idx}.weight": 0, f"{gemm_idx}.bias": 0})
        return super()._sharded_state_dict_grouped(tp_axis_map, prefix, sharded_offsets, metadata)


class PrimusTurboRowParallelGroupedLinear(PrimusTurboGroupedLinear):
    """
    Wrapper for the PrimusTurboGroupedLinear layer but specialized
    to row-parallel style.
    """

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: ModelParallelConfig,
        init_method: Callable,
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        tp_comm_buffer_name: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,  # passed by Megatron-core 0.19+
    ):
        super().__init__(
            num_gemms=num_gemms,
            input_size=input_size,
            output_size=output_size,
            parallel_mode="row",
            config=config,
            init_method=condition_init_method(config, init_method),
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            pg_collection=pg_collection,
            **({"name": name} if name is not None else {}),
        )

        tp_size = get_pg_size(self._tp_group)
        assert tp_size == 1, "PrimusTurboRowParallelGroupedLinear only supports tensor parallel size = 1"

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Same as TERowParallelGroupedLinear: one key per weight, experts on the EP axis."""
        tp_axis_map = {f"{gemm_idx}.weight": 1 for gemm_idx in range(self.num_gemms)}
        return super()._sharded_state_dict_grouped(tp_axis_map, prefix, sharded_offsets, metadata)


class PrimusTurboDeepEPTokenDispatcher(MoETokenDispatcher):
    """
    PrimusTurbo token dispatcher using DeepEP.
    """

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        """
        Initialize the DeepEP token dispatcher.

        Args:
            num_local_experts (int): Number of local experts on the current device.
            local_expert_indices (List[int]): Indices of local experts on the current device.
            config (TransformerConfig): Configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        super().__init__(config=config, pg_collection=pg_collection)

        if self.tp_size * self.ep_size <= 1:
            raise ValueError("DeepEP token dispatcher requires TPxEP > 1")
        assert (
            self.config.moe_enable_deepep
        ), "DeepEP is not enabled. Please set --moe-enable-deepep to use DeepEP backend."
        assert (
            self.config.moe_pad_expert_input_to_capacity is False
        ), "DeepEP token dispatcher does not support --moe-pad-expert-input-to-capacity"

        args = get_args()

        # enable sync-free moe to elimiate deepep cpu busy-wait
        num_worst_tokens, permute_max_token_num = 0, 0
        if args.turbo_sync_free_moe_stage > 1:
            if args.sequence_parallel:
                seq_length = args.seq_length // self.tp_size
            else:
                seq_length = args.seq_length
            num_tokens = seq_length // args.context_parallel_size * args.micro_batch_size
            num_worst_tokens = num_tokens * self.tp_ep_group.size()
            if args.turbo_sync_free_moe_stage > 2:
                # fully sync-free moe
                permute_max_token_num = num_worst_tokens * config.moe_router_topk

        pad_multiple = 0
        if args.moe_router_padding_for_quantization:
            if PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
                pad_multiple = (
                    32
                    if PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config().mxfp8_scaling()
                    else 16
                )
            elif PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp4_enabled():
                pad_multiple = 32

        use_turbo_grouped_gemm = args.use_turbo_grouped_gemm
        self.deepep_dispatcher = primus_turbo_torch.modules.DeepEPTokenDispatcher(
            num_experts=config.num_moe_experts,
            router_topk=config.moe_router_topk,
            ep_group=self.ep_group,
            tp_group=self.tp_group,
            tp_ep_group=self.tp_ep_group,
            expert_capacity_factor=config.moe_expert_capacity_factor,
            permute_fusion=config.moe_permute_fusion,
            pad_multiple=pad_multiple,
            permute_max_token_num=permute_max_token_num,
            deepep_use_comm_stream=args.turbo_deepep_use_comm_stream,
            deepep_num_use_cu=args.turbo_deepep_num_cu,
            deepep_num_worst_tokens=num_worst_tokens,
            deepep_use_cuda_num_tokens_per_expert=use_turbo_grouped_gemm,
            deepep_async_finish=True,
            deepep_allocate_on_comm_stream=True,
        )
        # This is just a place holder.
        # The communication manager class is not used in Primus Turbo's DeepEP dispatcher.
        # But it may get referenced in some Megatron code paths.
        self._comm_manager = self.deepep_dispatcher

        self.moe_router_force_load_balancing = args.moe_router_force_load_balancing
        # "even" -> deterministic round-robin token assignment (constant per-expert
        # counts / constant M_total); "uniform" -> Megatron-LM original random-logits
        # balancing (handled upstream in the router, token_indices stays None here).
        self.moe_router_force_load_balancing_type = getattr(
            args, "moe_router_force_load_balancing_type", "uniform"
        )
        self.turbo_fp8_permute = getattr(args, "turbo_fp8_permute", False)
        # Stage 2 with turbo_sync_free_moe_row_bounded (opt-in): the dispatched buffer has worst-case rows,
        # the received ones first. Bound the permute's FP8 cast and the unpermute (both passes) by the
        # received-row count the permute preprocessing keeps on the device. Without it, and at stage 3,
        # Turbo's own path runs.
        self.row_bounded_permute = getattr(args, "turbo_sync_free_moe_stage", 0) == 2 and bool(
            getattr(args, "turbo_sync_free_moe_row_bounded", False)
        )
        # turbo_fused_permute_cast: the row-bounded FP8 permute casts in its load (no FP8 staging copy)
        self.fused_permute_cast = bool(getattr(args, "turbo_fused_permute_cast", False))
        # turbo_fp8_delayed_scaling: those two casts (tokens forward, combine gradient backward) use held
        # scales and record the routed amax in the cast (turbo_fp8_delayed.py), no routed-amax pass
        self.delayed_permute_cast = (
            self.row_bounded_permute
            and self.fused_permute_cast
            and bool(getattr(args, "turbo_fp8_delayed_scaling", False))
        )
        self._fp8_delayed_scales = None
        # the permute preprocessing token_dispatch issued for the next dispatch_postprocess
        self._permute_preprocessed = None

    def _fp8_permute_dtypes(self):
        """(input, grad) FP8 dtypes the fused grouped MLP expects, or (None, None).

        Only tensorwise current scaling: that is the one recipe whose scale is a single scalar,
        so quantizing the dispatched tokens before permute is exact.
        """
        if not self.turbo_fp8_permute or not PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled():
            return None, None
        quant_config = PrimusTurboLowPrecisionGlobalStateManager.get_turbo_quant_config()
        if not quant_config.current_scaling():
            return None, None
        from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

        fmt = quant_config.data().format
        return _get_fp8_dtype(fmt, True), _get_fp8_dtype(fmt, False)

    def dispatch_preprocess(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        """Initializes routing metadata and prepares tensors for fused dispatch.

        ``padding_mask`` is what Megatron-LM main passes to flex dispatchers. Upstream only
        consumes it on the HybridEP backend; DeepEP ignores it, and so does this dispatcher.

        This method reshapes input tensors and processes routing information into a
        unified format, where the routing map is expanded to cover the TPxEP communication domain,
        enabling the token dispatch logic to be agnostic to parallelism strategies.

        Args:
            hidden_states (torch.Tensor): Input hidden states to be processed
            routing_map (torch.Tensor): Map indicating which expert each token should be routed to
            probs (torch.Tensor): Routing probabilities for each token-expert pair

        Returns:
            A tuple of reshaped hidden states and token probabilities.
        """
        self.hidden_shape = hidden_states.shape
        # view as [num_tokens, hidden]; hidden is moe_latent_size when the latent projections are active
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        num_tokens = hidden_states.shape[0]

        # when force_load_balancing with type "even", we use round-robin token_indices
        # to make sure each expert gets the same (deterministic) number of tokens.
        # type "uniform" keeps token_indices=None and relies on the router's upstream
        # random-logits balancing.
        token_indices = None
        if self.moe_router_force_load_balancing and self.moe_router_force_load_balancing_type == "even":
            token_indices = (
                torch.arange(num_tokens * self.config.moe_router_topk, device=hidden_states.device).view(
                    num_tokens, self.config.moe_router_topk
                )
                % self.config.num_moe_experts
            )

        hidden_states, probs = self.deepep_dispatcher._pre_dispatch(
            hidden_states, probs, routing_map, token_indices
        )
        return hidden_states, probs

    def token_dispatch(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor = None,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        """
        Execute fused permutation and AlltoAll communication.

        This method currently leverages DeepEP's fused dispatch kernel, which combines token
        permutation and AlltoAll communication into a single optimized operation.
        The fused approach reduces memory bandwidth requirements and enables better
        overlap between computation and communication operations.

        Args:
            hidden_states (torch.Tensor): Preprocessed hidden states to be dispatched
            probs (torch.Tensor): Routing probabilities (unused in current implementation)
            async_finish (bool): Whether to use asynchronous communication completion
            allocate_on_comm_stream (bool): Whether to allocate buffers on communication stream

        Returns:
            A tuple of dispatched tokens and probabilities.
        """
        dispatched_tokens, dispatched_probs = self.deepep_dispatcher._exec_dispatch(hidden_states, probs)
        if self.row_bounded_permute and self.deepep_dispatcher.permute_max_token_num <= 0:
            # Count the permuted rows now, on the stream the dispatch ran on (in combined 1F1B, the comm
            # stream), so that the permute waits for the dispatch only, not for the compute stream.
            from primus.backends.megatron.core.extensions._triton.moe_row_bound import (
                permute_preprocess_ahead,
            )

            d = self.deepep_dispatcher
            self._permute_preprocessed = permute_preprocess_ahead(
                d.dispatched_indices,
                num_local_experts=d.num_local_experts,
                num_topk=d.router_topk,
                pad_multiple=d.pad_multiple,
            )
        return dispatched_tokens, dispatched_probs

    def dispatch_postprocess(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Converts dispatched tokens to a per-expert format for expert processing.

        This method transforms the output of the fused dispatch into the tensor
        organization required for the expert computation.

        Args:
            hidden_states (torch.Tensor): Hidden states after fused dispatch
            probs (torch.Tensor): Routing probabilities after fused dispatch

        Returns:
            A tuple of permuted tokens, token counts per expert, and permuted probabilities.
        """
        quantize_dtype, _ = self._fp8_permute_dtypes()
        if self.row_bounded_permute:
            permuted_input, tokens_per_expert, permuted_probs = self._post_dispatch_row_bounded(
                hidden_states, probs, quantize_dtype
            )
        elif quantize_dtype is None:
            permuted_input, tokens_per_expert, permuted_probs = self.deepep_dispatcher._post_dispatch(
                hidden_states, probs
            )
        else:
            permuted_input, tokens_per_expert, permuted_probs = self.deepep_dispatcher._post_dispatch(
                hidden_states, probs, quantize_dtype=quantize_dtype
            )
        if self.config.moe_router_dtype == "fp64":
            permuted_probs = permuted_probs.to(torch.float64)
        return permuted_input, tokens_per_expert, permuted_probs

    def combine_preprocess(self, hidden_states: torch.Tensor):
        """Pre-processes hidden states before combining them after expert processing.

        This method restores the hidden states to their original ordering before expert processing
        by using the communication manager's restoration function.
        """
        _, grad_quantize_dtype = self._fp8_permute_dtypes()
        if self.row_bounded_permute:
            hidden_states = self._pre_combine_row_bounded(hidden_states, grad_quantize_dtype)
        elif grad_quantize_dtype is None:
            hidden_states = self.deepep_dispatcher._pre_combine(hidden_states)
        else:
            hidden_states = self.deepep_dispatcher._pre_combine(
                hidden_states, grad_quantize_dtype=grad_quantize_dtype
            )
        return hidden_states

    def _post_dispatch_row_bounded(self, hidden_states, probs, quantize_dtype):
        """The Turbo dispatcher's ``_post_dispatch`` (worst-case mode) with the permute's FP8 cast bounded
        by the received rows; keeps the received-row count for ``_pre_combine_row_bounded``."""
        from primus_turbo.pytorch.core.backend import BackendType

        from primus.backends.megatron.core.extensions._triton.moe_row_bound import (
            row_bounded_permute,
        )

        d = self.deepep_dispatcher
        needs = [
            text
            for bad, text in (
                (d.tokens_per_expert.numel() != 0, "DeepEP's worst-case allocation mode"),
                (getattr(d, "permute_backend", None) is not BackendType.TURBO, "Turbo's permute backend"),
                (probs.dtype != torch.float32, "float32 routing probabilities"),
            )
            if bad
        ]
        if needs:
            raise ValueError("turbo_sync_free_moe_row_bounded requires: " + "; ".join(needs) + ".")
        num_permuted_tokens = -1
        if d.permute_max_token_num > 0:
            num_permuted_tokens = d.permute_max_token_num
            if d.pad_multiple > 0:
                num_permuted_tokens += d.num_local_experts * (d.pad_multiple - 1)
        preprocessed, self._permute_preprocessed = self._permute_preprocessed, None
        if preprocessed is not None and preprocessed.topk_indices is not d.dispatched_indices:
            preprocessed = None  # issued for another dispatch: count with Turbo's .item()
        d.hidden_shape_before_permute = hidden_states.shape
        permuted, d.row_id_map, tokens_per_expert, self._received_rows, permuted_probs = row_bounded_permute(
            hidden_states,
            d.dispatched_indices,
            probs,
            num_local_experts=d.num_local_experts,
            num_topk=d.router_topk,
            pad_multiple=d.pad_multiple,
            num_permuted_tokens=num_permuted_tokens,
            quantize_dtype=quantize_dtype,
            preprocessed=preprocessed,
            fused_cast=self.fused_permute_cast,
            delayed=self._delayed_cast(0, quantize_dtype, hidden_states),
        )
        if not d.deepep_use_cuda_num_tokens_per_expert:
            tokens_per_expert = tokens_per_expert.cpu()
        d.tokens_per_expert = None
        return permuted, tokens_per_expert, permuted_probs

    def _pre_combine_row_bounded(self, hidden_states, grad_quantize_dtype):
        """The Turbo dispatcher's ``_pre_combine`` over the received rows only, its backward included."""
        from primus.backends.megatron.core.extensions._triton.moe_row_bound import (
            row_bounded_unpermute,
        )

        d = self.deepep_dispatcher
        bound, self._received_rows = self._received_rows, None
        assert bound is not None, (
            "turbo_sync_free_moe_row_bounded: combine_preprocess without its dispatch_postprocess "
            "(the received-row bound is consumed once per dispatch)"
        )
        return row_bounded_unpermute(
            hidden_states,
            d.row_id_map,
            bound,
            restore_shape=d.hidden_shape_before_permute,
            num_local_experts=d.num_local_experts,
            num_topk=d.router_topk,
            pad_multiple=d.pad_multiple,
            grad_quantize_dtype=grad_quantize_dtype,
            fused_cast=self.fused_permute_cast,
            delayed=self._delayed_cast(2, grad_quantize_dtype, hidden_states),
        )

    def _delayed_cast(self, track, dtype, like):
        """``(scale, amax_slots, current)`` of a delayed-scale permute cast (track 0: the dispatched tokens,
        2: the combine gradient), or None for the current-scaling cast."""
        if not self.delayed_permute_cast or dtype is None:
            return None
        from primus.backends.megatron.core.extensions import turbo_fp8_delayed

        st = self._fp8_delayed_scales
        if st is None:
            fwd, bwd = self._fp8_permute_dtypes()
            fmax = (torch.finfo(fwd).max, torch.finfo(fwd).max, torch.finfo(bwd).max)
            st = self._fp8_delayed_scales = turbo_fp8_delayed.DelayedScales(
                like.device, fmax, tracks=(turbo_fp8_delayed.X, turbo_fp8_delayed.G)
            )
            turbo_fp8_delayed.registry().register(st)
        current = st.current[track] and not torch.cuda.is_current_stream_capturing()
        return st.scale[track], st.slots[track], current

    def token_combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        """Executes fused un-permutation and communication using DeepEP kernels.

        This is the inverse of the `token_dispatch` operation.

        Args:
            hidden_states (torch.Tensor): Expert outputs ready for combination
            async_finish (bool): Whether to use asynchronous communication completion
            allocate_on_comm_stream (bool): Whether to allocate buffers on communication stream

        Returns:
            Combined tokens after fused un-permutation and communication.
        """
        combined_tokens = self.deepep_dispatcher._exec_combine(hidden_states)
        return combined_tokens

    def combine_postprocess(self, hidden_states: torch.Tensor):
        """
        Restores the original tensor shape and finalizes the MoE layer output.

        This method performs the final step of the MoE token processing pipeline
        by reshaping the combined tokens back to their original input dimensions.

        Args:
            hidden_states (torch.Tensor): Combined tokens.

        Returns:
            The final MoE layer output reshaped to its original dimensions.
        """
        hidden_states = self.deepep_dispatcher._post_combine(hidden_states)
        return hidden_states.view(self.hidden_shape)


class PrimusTurboRMSNorm(te.pytorch.RMSNorm):
    def __init__(
        self,
        normalized_shape: Union[Iterable[int], int, None] = None,
        eps: float = 1e-5,
        sequence_parallel: Optional[bool] = None,  # legacy
        params_dtype: Optional[torch.dtype] = None,  # deprecated
        zero_centered_gamma: bool = False,
        hidden_size: Optional[int] = None,  # deprecated
        **kwargs,
    ):

        super().__init__(
            normalized_shape, eps, sequence_parallel, params_dtype, zero_centered_gamma, hidden_size, **kwargs
        )

    def forward(self, x):
        from primus_turbo.pytorch.ops.normalization import rmsnorm

        weight = self.weight
        if self.zero_centered_gamma:
            # TE stores gamma centered on zero and applies (1 + w) itself; the
            # turbo kernel takes the scale verbatim, so the +1 has to happen
            # here. Without it the weight's zero init makes every norm output
            # zero, which silently freezes the whole model (loss pinned at the
            # uniform value, gradients ~0). The fused-residual path does the
            # same thing -- see fused_residual_rmsnorm.py.
            weight = weight + 1
        return rmsnorm(x, weight, self.eps)
