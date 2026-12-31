###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark latent MoE and router.

HF ``MuseSparkMoE``::

    w, idx = gate(x)                      # sigmoid(fp32 logits * mult), bias for choice only
    h = pre_expert_norm(pre_expert_proj(x))          # centered RMSNorm on the latent
    y = sum_k w_k * post_expert_norm(expert_k(h))    # input-scaled RMSNorm per expert output
    out = post_expert_proj(y)

Megatron's ``MoELayer`` with ``moe_latent_size`` already has
``fc1_latent_proj`` (= pre_expert_proj) and ``fc2_latent_proj``
(= post_expert_proj). This module adds:

* :class:`MuseSparkTopKRouter`: fp32 gating scaled by ``moe_router_output_multiplier``.
* :class:`MuseSparkMoELayer`: ``pre_expert_norm`` after ``fc1_latent_proj``; it owns
  ``post_expert_norm`` (one weight shared by all experts).
* :class:`MuseSparkGroupedMLP`, :class:`MuseSparkSequentialMLP` and the Primus-Turbo
  ``PrimusGroupedMLP`` variant (see :func:`muse_spark_expert_cls`): experts that apply ``post_expert_norm``
  to each expert output and then the routing prob (the backend applies the prob
  inside the activation, before ``linear_fc2``; the norm makes that order wrong
  here). With ``muse_spark_fused_post_expert_norm`` (default on) the norm and the prob run as
  one Triton kernel per pass (:mod:`.post_expert_norm`), with the same roundings. Expert TP is not supported: ``post_expert_norm`` needs full expert output
  rows, so ``MuseSparkTransformerConfig`` requires ``expert_tensor_parallel_size == 1``.
"""

import functools
import inspect
from dataclasses import replace
from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.moe_utils import (
    maybe_skip_or_early_return_by_cudagraph,
)

from primus.backends.megatron.core.models.muse_spark.model_types import (
    config_flag,
    mark_muse_spark_param,
)
from primus.backends.megatron.core.transformer.muse_spark.compiled_norms import (
    compiled,
    swiglu_math,
)
from primus.backends.megatron.core.transformer.muse_spark.forward_pre_hooks import (
    run_forward_pre_hooks,
)
from primus.backends.megatron.core.transformer.muse_spark.norms import (
    MuseSparkCenteredRMSNorm,
    MuseSparkInputScaledRMSNorm,
    apply_keeping_fp32,
)
from primus.backends.megatron.core.transformer.muse_spark.post_expert_norm import (
    post_expert_norm_probs,
)
from primus.core.utils.module_utils import log_rank_0

try:
    # Subclass Primus's router explicitly: ``topk_router_patches`` rebinds
    # ``megatron.core.transformer.moe.router.TopKRouter`` only in training (build_args), so
    # an import-time ``TopKRouter`` binding would depend on the import order.
    from primus.backends.megatron.core.transformer.moe.router import PrimusTopKRouter
except ImportError:  # pragma: no cover - no Triton (CPU-only install)
    PrimusTopKRouter = None
    from megatron.core.transformer.moe.router import TopKRouter as _RouterBase
else:
    _RouterBase = PrimusTopKRouter

# The args PrimusTopKRouter.routing reads. Megatron-only arg sets (the converter's
# build_margs, the logprob-parity harness, unit tests) lack them; there the upstream
# TopKRouter.routing runs.
_PRIMUS_ROUTER_ARGS = (
    "router_logit_softcapping",
    "enable_primus_turbo",
    "moe_use_fused_router_with_aux_score",
    "moe_router_force_load_balancing",
)


def _primus_router_args_present():
    """True / False once the global args exist (they do not change after that), None while
    they are unset (the caller must not cache that answer)."""
    try:
        from megatron.training import global_vars
    except ImportError:  # pragma: no cover
        return False
    args = getattr(global_vars, "_GLOBAL_ARGS", None)
    if args is None:
        return None
    return all(hasattr(args, k) for k in _PRIMUS_ROUTER_ARGS)


# The expert indices / probs the dispatchers take, attached to the routing map by the fused top-k routing
# (``extensions/_triton/router_topk.py``): (ascending experts [T, k] — DeepEP's ``token_indices``; the experts in
# the order ``topk`` of the map gives them [T, k] — Mega MoE's ``topk_idx``; their probs [T, k]; the probs of the
# ascending experts [T, k] — DeepEP's token probs; the dense probs [T, E] they were taken from).
DISPATCH_TOPK_ATTR = "_primus_dispatch_topk"


def _fused_topk_available() -> bool:
    from primus.core.utils.gpu_arch import is_gfx1250

    return is_gfx1250()


__all__ = [
    "MuseSparkTopKRouter",
    "MuseSparkMoELayer",
    "MuseSparkGroupedMLP",
    "MuseSparkSequentialMLP",
    "muse_spark_expert_cls",
    "muse_spark_turbo_grouped_mlp_cls",
]


def _cap_wgrad_accum_merge(cap):
    """Lower Primus-Turbo's ``PRIMUS_TURBO_WGRAD_ACCUM_MERGE`` to ``cap`` (None: leave it)."""
    if cap is None:
        return
    from primus_turbo.common import envs

    if envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE > cap:
        log_rank_0(
            f"Muse Spark Mega MoE: PRIMUS_TURBO_WGRAD_ACCUM_MERGE {envs.PRIMUS_TURBO_WGRAD_ACCUM_MERGE} -> {cap}"
        )
        envs.set_env("PRIMUS_TURBO_WGRAD_ACCUM_MERGE", str(cap))


class _FSDP2LayoutBase(MegatronModule):
    """Empty leading base: lets FSDP2's ``fully_shard`` swap the router's class.

    Megatron's ``Router(ABC, MegatronModule)`` (a base of ``PrimusTopKRouter``) lists
    ``ABC`` first, so CPython rejects
    ``module.__class__ = FSDP<Router>`` ("object layout differs"). With this base first,
    the class's layout base is ``nn.Module`` like FSDPModule's. The MRO is unchanged otherwise.
    """


class _RouterBF16x3(torch.autograd.Function):
    """FP32 router logits of BF16 ``x`` and the FP32 weight on BF16 matrix cores (``muse_spark_router_bf16x3_gemm``):
    the weight and the FP32 dlogits enter the MMAs as three BF16 pieces each (``router_gemm.split3``), so the
    products are exact and only the FP32 summation order differs from the FP32 GEMM. The weight gradient is added
    into the weight's FP32 ``main_grad`` by the kernel that sums it, when there is one (``norm_wgrad_accum``).
    """

    @staticmethod
    def forward(ctx, x, weight):
        from primus.backends.megatron.core.extensions._triton import router_gemm

        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        pieces = router_gemm.split3(weight)
        ctx.save_for_backward(x2, pieces, weight)
        return router_gemm.forward_fp32_weight(x2, pieces).view(*shape[:-1], -1)

    @staticmethod
    def backward(ctx, g):
        from primus.backends.megatron.core.extensions._triton import router_gemm
        from primus.backends.megatron.core.transformer.muse_spark.norm_wgrad_accum import (
            accum_target,
            hand_over,
        )

        x2, pieces, weight = ctx.saved_tensors
        main = accum_target(weight)
        if main is not None and main.dtype != torch.float32:
            main = None
        dx, dw = router_gemm.backward_fp32_weight(g.reshape(-1, g.shape[-1]), x2, pieces, main_grad=main)
        if main is not None:
            dw = hand_over(weight)
        return dx.view(*g.shape[:-1], -1), dw


def _router_bf16x3_logits(x, weight, bias):
    """``_RouterBF16x3`` when its kernels take the operands, else None (the caller's FP32 GEMM runs)."""
    if not x.is_cuda or hasattr(weight, "device_mesh"):  # CPU, or an FSDP2-sharded weight
        return None
    from primus.backends.megatron.core.extensions._triton import router_gemm

    if not router_gemm.supported_fp32_weight(x, weight, bias):
        return None
    return _RouterBF16x3.apply(x, weight)


class MuseSparkTopKRouter(_FSDP2LayoutBase, _RouterBase):
    """Sigmoid top-k router; logits = linear * ``moe_router_output_multiplier``, computed in
    fp32 (fp64 when ``moe_router_dtype == 'fp64'``; bf16 / unset run fp32, like HF).

    The router weight is stored fp32 through Float16Module (HF keeps ``mlp.gate.weight`` fp32).
    Under FSDP2 the fp32 weight is its own parameter group (muse_spark/fsdp2_islands.py).
    """

    fsdp2_dtype_island = True

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.output_multiplier = float(config.moe_router_output_multiplier)
        mark_muse_spark_param(self.weight)

    def _apply(self, fn, *args, **kwargs):
        # Keep the router weight fp32 through Float16Module's blanket ``.bfloat16()``
        # (HF keeps ``mlp.gate.weight`` fp32). Only a cast to bf16 / fp16 snapshots the
        # fp32 value and restores it (lossless; a bf16-built weight is promoted). Float16Module
        # casts before DDP / the distributed optimizer wrap the model, so no grad buffer
        # exists yet. ``.to(device)`` / ``.cuda()`` / fp32 casts do not clone.
        return apply_keeping_fp32(self, "weight", fn, super()._apply, *args, **kwargs)

    def _use_primus_routing(self):
        # PrimusTopKRouter.routing under Primus's args (training); upstream routing when the
        # global args are Megatron-only or unset (converter / parity harness / unit tests).
        # Decided once per router after the global args exist (cached on the instance);
        # while they are unset the answer is not cached.
        use_primus = self.__dict__.get("_use_primus_routing_cached")
        if use_primus is None:
            use_primus = _primus_router_args_present()
            if use_primus is not None:
                self.__dict__["_use_primus_routing_cached"] = use_primus
        return use_primus

    def forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        # TopKRouter.forward without its optional steps (input jitter, forced balancing / bias, padding mask),
        # so the fused top-k routing also applies the output multiplier: the raw GEMM logits go straight in.
        c = self.config
        if (
            padding_mask is not None
            or c.moe_input_jitter_eps is not None
            or c.moe_router_force_load_balancing
            or c.moe_router_force_biased is not None
        ):
            return super().forward(input, padding_mask)
        self._maintain_float32_expert_bias()
        z = self._gating_unscaled(input)
        fused = self._fused_topk_routing(z, self._use_primus_routing(), mult=self.output_multiplier)
        if fused is not None:
            return fused
        return self.routing(z * self.output_multiplier)

    def routing(self, logits: torch.Tensor, **kwargs):
        use_primus = self._use_primus_routing()
        # The top-k sigmoid weights are normalized by Megatron's topk_routing_with_score_function:
        # s / (sum + 1e-20). HF (norm_topk_prob_eps) and torchtitan's 816B flavor add 1e-15. In fp32
        # the two agree bit for bit unless the selected scores sum to less than about 5e-8 (every
        # selected logit below about -17), so the difference is not reproduced.
        fused = self._fused_topk_routing(logits, use_primus, padding_mask=kwargs.get("padding_mask"))
        if fused is not None:
            return fused
        if PrimusTopKRouter is not None and not use_primus:
            # skip PrimusTopKRouter in the MRO: the upstream TopKRouter.routing
            return super(PrimusTopKRouter, self).routing(logits, **kwargs)
        return super().routing(logits, **kwargs)

    def _fused_topk_routing(self, logits: torch.Tensor, use_primus, mult=1.0, padding_mask=None):
        """(probs, routing_map) of the sigmoid top-k routing of ``logits * mult`` as one Triton kernel per pass
        (``router_topk``: bit for bit the eager multiply and routing, its expert-bias token counts and its
        gradient), with the dispatchers' expert indices attached to the map (``DISPATCH_TOPK_ATTR``); None when
        the routing takes a step the kernel does not do (the caller runs the eager routing)."""
        if not logits.is_cuda or padding_mask is not None or not _fused_topk_available():
            return None
        c = self.config
        if (
            self.score_function != "sigmoid"
            or self.routing_type != "none"
            or (c.moe_router_num_groups or 1) > 1
            or c.moe_router_group_topk
            or c.moe_router_fusion
            or getattr(self, "router_replay", None) is not None
            or c.moe_expert_capacity_factor is not None
            or (c.moe_z_loss_coeff is not None and self.training and torch.is_grad_enabled())
        ):
            return None
        if use_primus:
            # PrimusTopKRouter.routing's own steps: logit soft-capping, the Turbo fused router, forced balancing
            from megatron.training import get_args

            args = get_args()
            if (
                (args.router_logit_softcapping or 0.0) > 0.0
                or (args.enable_primus_turbo and args.moe_use_fused_router_with_aux_score)
                or args.moe_router_force_load_balancing
            ):
                return None
        from primus.backends.megatron.core.extensions._triton import router_topk

        z = logits.reshape(-1, c.num_moe_experts)
        if not router_topk.supported(z, self.topk):
            return None
        bias = self.expert_bias
        if bias is None:
            bias = self.__dict__.get("_zero_expert_bias")
            if bias is None or bias.device != z.device:
                bias = self.__dict__["_zero_expert_bias"] = torch.zeros(z.shape[1], device=z.device)
        count = self.local_tokens_per_expert if self.enable_expert_bias and torch.is_grad_enabled() else None
        probs, routing_map, asc, order, weights, asc_weights = router_topk.fused_sigmoid_topk(
            z, bias.float(), mult, c.moe_router_topk_scaling_factor or 1.0, self.topk, count
        )
        setattr(routing_map, DISPATCH_TOPK_ATTR, (asc, order, weights, asc_weights, probs))
        return probs, routing_map

    def _router_dtype(self):
        # HF computes the router logits in fp32; fp64 is honoured, bf16 / None fall back to fp32.
        return torch.float64 if getattr(self.config, "moe_router_dtype", None) == "fp64" else torch.float32

    def gating(self, input: torch.Tensor):
        # HF: F.linear(x.float(), W.float()) * output_multiplier.
        return self._gating_unscaled(input) * self.output_multiplier

    def _gating_unscaled(self, input: torch.Tensor):
        # Plain torch GEMM (TE's general_gemm finds no algorithm on ROCm for bf16 input x fp32 weight).
        dtype = self._router_dtype()
        if dtype == torch.float32 and config_flag(self.config, "muse_spark_router_bf16x3_gemm", False):
            logits = _router_bf16x3_logits(input, self.weight, self.bias)
            if logits is not None:
                return logits
        # one .to (a no-op when device and dtype match); a temporary copy under
        # use_cpu_initialization before the caller moves the model (the parameter is kept)
        weight = self.weight.to(device=input.device, dtype=dtype)
        bias = None if self.bias is None else self.bias.to(device=input.device, dtype=dtype)
        return torch.nn.functional.linear(input.to(dtype), weight, bias)


def _run_forward_pre_hooks(module, x):
    """Run ``module``'s forward pre-hooks (``forward_pre_hooks.run_forward_pre_hooks``) and return the
    input after them; the fused post-expert norm takes one positional input only."""
    args, kwargs = run_forward_pre_hooks(module, (x,))
    if kwargs or len(args) != 1:
        raise RuntimeError(
            f"a forward pre-hook of {type(module).__name__} changed its call to {len(args)} args / "
            f"kwargs {sorted(kwargs)}; the fused post-expert norm takes one input"
        )
    return args[0]


_FLYDSL_SWIGLU = []


def _flydsl_swiglu_bwd(x):
    """Primus-Turbo's FlyDSL SwiGLU backward when it takes ``x`` (gfx950 or gfx1250, a supported width),
    else None."""
    if not _FLYDSL_SWIGLU:
        kernels = None
        try:
            from primus.core.utils.gpu_arch import is_gfx950, is_gfx1250

            if is_gfx950() or is_gfx1250():
                from primus_turbo.flydsl.activation import (
                    muse_swiglu_bwd_kernel as kernels,
                )
            if is_gfx950() and not hasattr(kernels, "is_gfx950"):
                kernels = None  # a Primus-Turbo whose kernel is gfx1250's only
        except ImportError:
            kernels = None
        _FLYDSL_SWIGLU.append(kernels)
    kernels = _FLYDSL_SWIGLU[0]
    return kernels if kernels is not None and kernels.muse_swiglu_bwd_supported(x) else None


class _SwiGLUFlyDSLBackward(torch.autograd.Function):
    """``compiled(swiglu_math)`` forward; the backward as Primus-Turbo's FlyDSL kernel (the eager bf16 formula, at
    about three times the bandwidth of the compiled region's backward on gfx1250)."""

    @staticmethod
    def forward(ctx, x, kernels):
        ctx.save_for_backward(x)
        ctx.kernels = kernels
        return compiled(swiglu_math)(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return ctx.kernels.muse_swiglu_bwd(x, g.contiguous()), None


_UNIT = {}
_UNIT_ROWS = {}


@functools.lru_cache(maxsize=None)
def _turbo_mlp_takes_unit_probs() -> bool:
    """Whether Primus-Turbo's fused MXFP8 grouped MLP takes ``probs=None`` (unit probs: its GLU epilogue runs
    unweighted and skips the routing-weight gradient)."""
    try:
        from primus_turbo.pytorch.ops.grouped_mlp_fp8 import grouped_mlp_fp8
    except ImportError:
        return False
    probs = inspect.signature(grouped_mlp_fp8).parameters.get("probs")
    return probs is not None and probs.default is None


def _unit_rows(like: torch.Tensor) -> torch.Tensor:
    """``torch.ones_like(like)`` for a contiguous ``like``: the first ``like.numel()`` ones of a buffer kept per
    device and dtype (grown to the most asked for), so no allocation and no fill is launched per call. Nothing
    writes unit probs."""
    if torch.compiler.is_compiling() or not like.is_contiguous():
        return torch.ones_like(like)
    key, n = (like.device, like.dtype), like.numel()
    ones = _UNIT_ROWS.get(key)
    if ones is None or ones.numel() < n:
        size = n if ones is None else max(n, 2 * ones.numel())
        ones = _UNIT_ROWS[key] = torch.ones(size, dtype=like.dtype, device=like.device)
    return ones[:n].view(like.shape)


def _fused_mlp_takes_unit_probs() -> bool:
    """Whether the experts' Primus-Turbo fused grouped MLP runs, in MXFP8, and takes ``probs=None``: the parent's
    other paths (FP4, the fallback without the fused MLP) read the probs."""
    if not _turbo_mlp_takes_unit_probs():
        return False
    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboLowPrecisionGlobalStateManager,
    )
    from primus.backends.megatron.core.transformer.experts import (
        is_turbo_fused_grouped_mlp_supported,
    )

    return (
        PrimusTurboLowPrecisionGlobalStateManager.is_turbo_fp8_enabled()
        and is_turbo_fused_grouped_mlp_supported()[0]
    )


class _PostExpertNormMixin:
    """Run the experts with unit probs, then ``post_expert_norm`` and the routing prob."""

    def _init_post_expert_norm(self):
        # Set by MuseSparkMoELayer (not registered here: the weight belongs to the MoE layer).
        object.__setattr__(self, "_muse_post_expert_norm", None)

    def _compiled_swiglu(self) -> bool:
        """The configuration under which ``bias_act_func`` (on GPU, without a bias) runs the compiled SwiGLU, which
        does not read the probs."""
        c = self.config
        return (
            config_flag(c, "muse_spark_compile_norms", False)
            and self.training
            and c.gated_linear_unit
            and self.activation_func is F.silu
            and not c.use_te_activation_func
            and not c.bias_activation_fusion
            and c.activation_func_clamp_value is None
            and not c.glu_linear_offset
        )

    def _unit_probs(self, x, permuted_probs):
        """Unit probs for the experts: none for Primus-Turbo's fused MXFP8 grouped MLP when it takes ``probs=None``,
        a broadcast 1 when only the compiled SwiGLU reads them, else materialized ones (``_unit_rows``); none
        launches a fill."""
        c = self.config
        if getattr(self, "turbo_fused_grouped_gemm", False) and _fused_mlp_takes_unit_probs():
            return None
        if (
            self._compiled_swiglu()
            and x.is_cuda
            and not getattr(self, "use_turbo_fused_act_with_probs", False)
            and not getattr(c, "moe_apply_probs_on_input", False)
            and not getattr(self, "turbo_fused_grouped_gemm", False)
            and not (
                hasattr(self, "_use_explicit_quantization_padding")
                and self._use_explicit_quantization_padding()
            )
        ):
            key = (permuted_probs.device, permuted_probs.dtype)
            one = _UNIT.get(key)
            if one is None:
                one = _UNIT[key] = torch.ones((), dtype=permuted_probs.dtype, device=permuted_probs.device)
            return one.expand_as(permuted_probs)
        return _unit_rows(permuted_probs)

    def bias_act_func(self, intermediate_parallel, bias_parallel, permuted_probs):
        # forward() passes unit probs (the routing prob is applied after post_expert_norm), so
        # the eager glu's "* probs" is the identity: compile silu(a) * b alone.
        if self._compiled_swiglu() and intermediate_parallel.is_cuda and bias_parallel is None:
            kernels = _flydsl_swiglu_bwd(intermediate_parallel)
            if kernels is not None and torch.is_grad_enabled() and intermediate_parallel.requires_grad:
                return _SwiGLUFlyDSLBackward.apply(intermediate_parallel, kernels)
            return compiled(swiglu_math)(intermediate_parallel)
        return super().bias_act_func(intermediate_parallel, bias_parallel, permuted_probs)

    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
        # Expert TP is rejected by MuseSparkTransformerConfig (ETP must be 1), so the
        # expert output rows here are complete and the norm sees the full row.
        output, output_bias = super().forward(
            permuted_local_hidden_states,
            tokens_per_expert,
            self._unit_probs(permuted_local_hidden_states, permuted_probs),
        )
        if output_bias is not None:
            raise RuntimeError("Muse Spark experts have no bias (add_bias_linear must be False)")
        norm = self._muse_post_expert_norm
        if norm is not None:
            if config_flag(self.config, "muse_spark_fused_post_expert_norm", True):
                # The kernel reads norm.weight without norm.forward, so run the norm's
                # forward-pre-hooks first: with overlap_param_gather the DDP hook waits there
                # for the weight's all-gather (as PrimusGroupedMLP does for fc1 / fc2).
                output = _run_forward_pre_hooks(norm, output)
                # one Triton kernel per pass, same roundings as below (eager on CPU)
                accum = config_flag(self.config, "muse_spark_norm_wgrad_accum", False)
                output = post_expert_norm_probs(
                    output,
                    norm.weight,
                    permuted_probs,
                    norm.eps,
                    **({"accum_main_grad": True} if accum else {}),
                )
                return output, output_bias
            output = norm(output)
        # HF rounding order (MuseSparkTextExperts): the norm output is rounded to the model
        # dtype, then multiplied by the fp32 routing weight and rounded again. Fusing the
        # prob into the norm would drop the first rounding and move off HF's numerics.
        output = (output.float() * permuted_probs.float().unsqueeze(-1)).to(output.dtype)
        return output, output_bias


class MuseSparkGroupedMLP(_PostExpertNormMixin, TEGroupedMLP):
    """TEGroupedMLP (grouped GEMM) with the per-expert ``post_expert_norm``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_post_expert_norm()


class MuseSparkSequentialMLP(_PostExpertNormMixin, SequentialMLP):
    """SequentialMLP (one MLP per expert) with the per-expert ``post_expert_norm``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_post_expert_norm()


# the expert linears with a stacked ``weights`` Parameter: saved through it
# (``sharded_state_dict``) and synced from / to it on load (:func:`_sync_stacked_expert_weights`)
_STACKED_EXPERT_LINEARS = ("linear_fc1", "linear_fc2")

_TURBO_GROUPED_MLP = None


def muse_spark_turbo_grouped_mlp_cls():
    """``PrimusGroupedMLP`` (Primus-Turbo grouped GEMM) with the per-expert ``post_expert_norm``.

    Built on first use, so the subclass is defined only when the spec provider hands out
    Turbo grouped linears (``muse_spark_expert_cls`` imports ``PrimusGroupedMLP`` for its
    ``issubclass`` check).
    """
    global _TURBO_GROUPED_MLP
    if _TURBO_GROUPED_MLP is None:
        from primus.backends.megatron.core.transformer.experts import PrimusGroupedMLP

        class MuseSparkTurboGroupedMLP(_PostExpertNormMixin, PrimusGroupedMLP):
            """PrimusGroupedMLP with the per-expert ``post_expert_norm`` (probs applied after it).

            Checkpoints: the Turbo grouped linears train one stacked ``weights`` Parameter
            (the per-expert ``weight{i}`` are frozen views of it), so the sharded state dict
            is bound to ``weights`` (see :func:`stack_expert_sharded_state_dict`); the keys
            and offsets on disk stay those of TEGroupedMLP / SequentialMLP.
            """

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._init_post_expert_norm()
                self._register_load_state_dict_pre_hook(_sync_stacked_expert_weights, with_module=True)

            def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
                sd = super().sharded_state_dict(prefix, sharded_offsets, metadata)
                for name in _STACKED_EXPERT_LINEARS:
                    linear = getattr(self, name)
                    if hasattr(linear, "weights"):
                        stack_expert_sharded_state_dict(sd, f"{prefix}{name}.", linear)
                return sd

        _TURBO_GROUPED_MLP = MuseSparkTurboGroupedMLP
    return _TURBO_GROUPED_MLP


def stack_expert_sharded_state_dict(sharded_sd, key_prefix, linear):
    """Bind the per-expert sharded entries ``<key_prefix>weight{i}`` to ``linear.weights``.

    Primus-Turbo grouped linears keep the trained expert weights in one stacked
    ``weights`` Parameter ([E, out, in]); ``weight{i}`` are frozen views registered after
    DDP set-up. TEGroupedMLP.sharded_state_dict emits one ShardedTensor (or SwiGLU
    ShardedTensorFactory) per view, which matches no optimizer param: the optimizer's
    sharded_state_dict then fails (``KeyError`` in ``id_to_sharded_param_map``). This
    replaces them with one ShardedTensorFactory over ``weights`` that builds exactly
    the per-expert entries (same keys, offsets and SwiGLU split), so the files on disk
    do not change; on load it stacks them back. In place; returns ``sharded_sd``.
    """

    n = linear.num_gemms
    names = [f"{key_prefix}weight{i}" for i in range(n)]
    if not all(k in sharded_sd for k in names):
        return sharded_sd
    subs = [sharded_sd.pop(k) for k in names]
    key0 = subs[0].key
    # TE grouped experts share one key (they differ by the expert offset); the parents
    # may rename it later (layer / optimizer prefixes), so build_fn uses the key it gets.
    if any(sub.key != key0 for sub in subs):
        raise ValueError(f"Muse Spark Turbo experts: per-expert keys differ under {key_prefix!r}")

    def build_fn(key, data, replica_id, flattened_range):
        if flattened_range is not None:
            raise NotImplementedError(
                "Muse Spark Turbo experts: flattened optimizer ranges of the stacked expert "
                "weights are not supported. The distributed optimizer's 'fully_sharded_model_space' "
                "format (only used to load pre-MCore-0.13 checkpoints) makes them; save with "
                "Megatron's default 'dp_reshardable' format or with "
                "--dist_ckpt_optim_fully_reshardable ('fully_reshardable'), or use the "
                "non-distributed optimizer"
            )
        out = {}
        for i, sub in enumerate(subs):
            # every expert keeps the stacked tensor's key; the experts differ by their offsets
            if isinstance(sub, ShardedTensorFactory):
                out[f"expert{i}"] = sub.build_fn(key, data[i], replica_id, None)
            else:
                out[f"expert{i}"] = replace(
                    sub, key=key, data=data[i], dtype=data.dtype, replica_id=replica_id
                )
        return out

    def merge_fn(sub_sd):
        parts = []
        for i, sub in enumerate(subs):
            part = sub_sd[f"expert{i}"]
            parts.append(sub.merge_fn(part) if isinstance(sub, ShardedTensorFactory) else part)
        return torch.stack(parts)

    sharded_sd[f"{key_prefix}weights"] = ShardedTensorFactory(
        key0, linear.weights, build_fn, merge_fn, subs[0].replica_id
    )
    return sharded_sd


def _sync_stacked_expert_weights(module, state_dict, prefix, *args, **kwargs):
    """Load pre-hook: fill ``weights`` from ``weight{i}`` (TE / legacy checkpoints) or
    ``weight{i}`` from ``weights`` (torch_dist checkpoints), so both forms load strictly."""
    for name in _STACKED_EXPERT_LINEARS:
        linear = getattr(module, name, None)
        if linear is None or not hasattr(linear, "weights"):
            continue
        p = f"{prefix}{name}."
        stacked_key = f"{p}weights"
        per = [f"{p}weight{i}" for i in range(linear.num_gemms)]
        # the weight{i} views exist only after the first forward / state_dict()
        views = all(f"weight{i}" in linear._parameters for i in range(linear.num_gemms))
        if stacked_key in state_dict:
            stacked = state_dict[stacked_key]
            if views:
                for i, k in enumerate(per):
                    state_dict.setdefault(k, stacked[i])
            else:
                for k in per:
                    state_dict.pop(k, None)
        elif all(k in state_dict for k in per):
            state_dict[stacked_key] = torch.stack([state_dict[k] for k in per])
            if not views:
                for k in per:
                    state_dict.pop(k)


def muse_spark_expert_cls(base_cls):
    """The Muse Spark expert class for the spec provider's ``base_cls``.

    Raises for an unknown base instead of handing its submodules to another class.
    """
    try:
        from primus.backends.megatron.core.transformer.experts import PrimusGroupedMLP
    except ImportError:  # no Primus-Turbo extension importable: only TE / sequential
        PrimusGroupedMLP = None
    if PrimusGroupedMLP is not None and issubclass(base_cls, PrimusGroupedMLP):
        return muse_spark_turbo_grouped_mlp_cls()
    if issubclass(base_cls, TEGroupedMLP):
        return MuseSparkGroupedMLP
    if issubclass(base_cls, SequentialMLP):
        return MuseSparkSequentialMLP
    raise TypeError(f"Muse Spark has no expert variant for {base_cls.__name__}")


_LOGGED_EXPERTS = False


class _LatentWidthConfig:
    """A live view of a transformer config with ``hidden_size`` replaced by
    ``moe_latent_size``. Every other attribute is read from the shared config at access
    time, so later changes to that config are seen (a copy would go stale)."""

    __slots__ = ("_base",)

    def __init__(self, base):
        object.__setattr__(self, "_base", base)

    @property
    def hidden_size(self):
        return self._base.moe_latent_size

    def __getattr__(self, name):
        # Only reached when normal lookup fails. ``_base`` itself must not recurse: it is
        # unset only on an instance made with ``object.__new__`` (no __init__); copy and
        # pickle go through __reduce__ below, which calls __init__.
        if name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)

    def __reduce__(self):
        # copy / deepcopy / pickle rebuild through __init__ (the default slot state would be
        # restored with our __setattr__, which writes to the shared config instead)
        return (type(self), (self._base,))

    def __setattr__(self, name, value):
        if name == "hidden_size":
            raise AttributeError("hidden_size of the latent dispatch config is moe_latent_size")
        setattr(self._base, name, value)


def latent_dispatch_config(config):
    """The config the Primus-Turbo DeepEP dispatcher sees with latent MoE.

    That dispatcher reshapes tokens with ``config.hidden_size`` in
    ``dispatch_preprocess`` (the upstream dispatchers use the input's last dim), but
    with latent MoE the dispatched tokens are ``moe_latent_size`` wide. Its constructor
    sizes nothing from ``hidden_size`` (DeepEP buffers are sized at dispatch time from
    the tensor), so giving it this view after construction is enough."""
    return _LatentWidthConfig(config)


def _turbo_deepep_dispatcher_cls():
    """``PrimusTurboDeepEPTokenDispatcher``, or None when Primus-Turbo is not importable
    (not installed, or its import queries a GPU and finds none: RuntimeError)."""
    try:
        from primus.backends.megatron.core.extensions.primus_turbo import (
            PrimusTurboDeepEPTokenDispatcher,
        )
    except (ImportError, RuntimeError):
        return None
    return PrimusTurboDeepEPTokenDispatcher


def _turbo_latent_linear_cls():
    """``PrimusTurboLinear`` when the dense linears run on Primus-Turbo's GEMMs (``use_turbo_gemm``), else None.

    Megatron builds the MoE latent projections as ``TELinear`` whatever the spec provider says; on gfx1250
    TransformerEngine's MXFP8 recipe does not run, so they would stay BF16 while ``fp8_recipe: mxfp8`` quantizes the
    other dense linears."""
    try:
        from megatron.training import get_args

        if not getattr(get_args(), "use_turbo_gemm", False):
            return None
    except (ImportError, AssertionError):  # no Megatron args (e.g. a unit test)
        return None
    from primus.backends.megatron.core.extensions.primus_turbo import PrimusTurboLinear

    return PrimusTurboLinear


# Primus-Turbo's fused_mega_moe_dispatch_prologue, looked up at the first Mega MoE forward (None: not there)
_mega_dispatch_prologue = False


@functools.lru_cache(maxsize=None)
def _mega_fp8_stage1_takes_prologue() -> bool:
    """Whether Primus-Turbo's MXFP8 Mega stage1 takes a dispatch prologue launched ahead."""
    try:
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (
            fused_mega_moe_fp8_stage1,
        )
    except ImportError:
        return False
    return "prologue" in inspect.signature(fused_mega_moe_fp8_stage1).parameters


class MuseSparkMoELayer(MoELayer):
    """MoELayer with Muse Spark latent norms."""

    # Expert replication (moe_replica_planner): preprocess hands the latent tokens to the dispatcher's
    # dispatch_preprocess, which remaps the routes to the replica slots, and the Turbo grouped experts compute
    # the slots. post_expert_norm is one weight shared by every expert, so a replica needs no copy of it.
    supports_moe_replica = True

    def __init__(self, config, submodules=None, layer_number: Optional[int] = None, *args, **kwargs):
        latent_cls = _turbo_latent_linear_cls()
        if latent_cls is None:
            super().__init__(config, submodules, layer_number, *args, **kwargs)
        else:
            # MoELayer.__init__ reads moe_layer.TELinear when it builds fc1 / fc2_latent_proj: the same arguments,
            # parameter names and init order, on Primus-Turbo's linear
            import megatron.core.transformer.moe.moe_layer as moe_layer_module

            te_linear = moe_layer_module.TELinear
            moe_layer_module.TELinear = latent_cls
            try:
                super().__init__(config, submodules, layer_number, *args, **kwargs)
            finally:
                moe_layer_module.TELinear = te_linear
        latent = config.moe_latent_size
        assert latent, "Muse Spark MoE needs moe_latent_size"
        self.pre_expert_norm = MuseSparkCenteredRMSNorm(config, latent, eps=config.layernorm_epsilon)
        self.post_expert_norm = MuseSparkInputScaledRMSNorm(config, latent, eps=config.post_norm_eps)
        deepep_cls = _turbo_deepep_dispatcher_cls()
        if deepep_cls is not None and isinstance(self.token_dispatcher, deepep_cls):
            self.token_dispatcher.config = latent_dispatch_config(config)
        if isinstance(self.experts, _PostExpertNormMixin):
            global _LOGGED_EXPERTS
            if not _LOGGED_EXPERTS:
                _LOGGED_EXPERTS = True
                log_rank_0(
                    f"Muse Spark experts: {type(self.experts).__name__} "
                    f"(fc1={type(self.experts.linear_fc1).__name__ if hasattr(self.experts, 'linear_fc1') else '-'}), "
                    f"dispatcher: {type(self.token_dispatcher).__name__}"
                )
            object.__setattr__(self.experts, "_muse_post_expert_norm", self.post_expert_norm)
        else:
            raise TypeError("Muse Spark MoE needs Muse Spark experts (see muse_spark_expert_cls)")
        self.mega_moe = config_flag(config, "muse_spark_mega_moe", False)
        self.mega_moe_post_norm_overlap = config_flag(config, "muse_spark_mega_moe_post_norm_overlap", True)
        self.mega_moe_fp8 = False
        if self.mega_moe:
            self._check_mega_moe(config)

    def _check_mega_moe(self, config):
        fc1 = getattr(self.experts, "linear_fc1", None)
        fc2 = getattr(self.experts, "linear_fc2", None)
        if not (
            isinstance(getattr(fc1, "weights", None), torch.Tensor)
            and isinstance(getattr(fc2, "weights", None), torch.Tensor)
        ):
            raise ValueError(
                "muse_spark_mega_moe runs on the experts' stacked weights: it needs Primus-Turbo grouped GEMM "
                "experts (use_turbo_grouped_gemm)"
            )
        if config.params_dtype != torch.bfloat16:
            raise ValueError(f"muse_spark_mega_moe needs bf16 parameters, got {config.params_dtype}")
        ep_size = self.ep_group.size()
        if not 1 < ep_size <= 8:
            raise ValueError(
                f"muse_spark_mega_moe needs expert parallelism within one node (EP 2 to 8), got EP {ep_size}"
            )
        if not (config.gated_linear_unit and self.experts.activation_func is F.silu):
            raise ValueError("muse_spark_mega_moe computes the experts' SiLU-SwiGLU only")
        if config.activation_func_clamp_value is not None or config.glu_linear_offset:
            raise ValueError("muse_spark_mega_moe computes the plain SiLU-SwiGLU (no clamp, no glu offset)")
        if getattr(config, "overlap_moe_expert_parallel_comm", False):
            # the a2a overlap's schedule plan runs the layer stage by stage, never this forward
            raise ValueError(
                "muse_spark_mega_moe does not run with overlap_moe_expert_parallel_comm: the a2a overlap "
                "calls the MoE layer's stages, not the forward the Mega MoE replaces"
            )
        from megatron.training import get_args

        precision = getattr(get_args(), "turbo_mega_moe_precision", "bf16") or "bf16"
        if precision not in ("bf16", "mxfp8"):
            raise ValueError(f"turbo_mega_moe_precision must be bf16 or mxfp8, got {precision!r}")
        if precision == "mxfp8":
            from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (
                fused_mega_moe_fp8_stage2,
            )

            if "post_norm_weight" not in inspect.signature(fused_mega_moe_fp8_stage2).parameters:
                raise ValueError(
                    "muse_spark_mega_moe with turbo_mega_moe_precision=mxfp8 needs a Primus-Turbo whose "
                    "fused_mega_moe_fp8_stage2 takes post_norm_weight"
                )
            self.mega_moe_fp8 = True
        log_rank_0(
            f"Muse Spark MoE: Primus-Turbo Mega MoE (EP {ep_size}, post-norm stage2, {precision} experts) in place "
            f"of {type(self.token_dispatcher).__name__} + {type(self.experts).__name__}"
        )
        _cap_wgrad_accum_merge(getattr(config, "muse_spark_mega_moe_wgrad_accum_merge", None))

    def routed_experts_compute(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        # the experts' weight preparation runs before dispatch_postprocess, whose DeepEP count wait would otherwise
        # leave it between the wait and the first expert GEMM, with the GPU idle (the diagram:
        # PrimusGroupedMLP.prepared_before_permute)
        prepared_before_permute = getattr(self.experts, "prepared_before_permute", None)
        if prepared_before_permute is None:
            return super().routed_experts_compute(hidden_states, probs)
        with prepared_before_permute(hidden_states) as hidden_states:
            return super().routed_experts_compute(hidden_states, probs)

    def forward(self, hidden_states, intermediate_tensors=None, padding_mask=None):
        if not self.mega_moe:
            return super().forward(hidden_states, intermediate_tensors, padding_mask)
        global _mega_dispatch_prologue
        if _mega_dispatch_prologue is False:
            try:
                from primus_turbo.pytorch.ops.moe.fused_mega_moe import (
                    fused_mega_moe_dispatch_prologue,
                )
            except ImportError:  # a Primus-Turbo without it: stage1 runs the prologue itself
                fused_mega_moe_dispatch_prologue = None
            _mega_dispatch_prologue = fused_mega_moe_dispatch_prologue
        if intermediate_tensors is not None or padding_mask is not None:
            raise NotImplementedError(
                "muse_spark_mega_moe takes neither intermediate tensors nor a padding mask"
            )
        from primus_turbo.flydsl.utils.glu_activation import GLUActivation
        from primus_turbo.pytorch.ops.moe.fused_mega_moe import (
            fused_mega_moe_stage1,
            fused_mega_moe_stage2,
        )

        from primus.backends.megatron.core.extensions.primus_turbo import (
            _fuse_wgrad_accum_pattern,
        )

        shape = hidden_states.shape
        probs, routing_map = self.route(hidden_states)
        probs = probs.reshape(-1, probs.shape[-1])
        # the routed experts of each token (exactly topk per row) and their probs: from the fused routing, or
        # derived from the routing map
        fused = getattr(routing_map, DISPATCH_TOPK_ATTR, None)
        if fused is not None:
            topk_idx, topk_weights = fused[1], fused[2]
        else:
            topk_idx = (
                routing_map.reshape(probs.shape)
                .to(probs.dtype)
                .topk(self.config.moe_router_topk, dim=-1)
                .indices
            )
            topk_weights = probs.gather(1, topk_idx).float()
        fc1, fc2, norm = self.experts.linear_fc1, self.experts.linear_fc2, self.post_expert_norm
        # The dispatch prologue needs the routing only: launched before the latent projection and norm, its host
        # step (the wait for the pool row count) leaves them queued on the GPU. Same outputs either way.
        prologue = None
        if _mega_dispatch_prologue is not None and (
            not self.mega_moe_fp8 or _mega_fp8_stage1_takes_prologue()
        ):
            prologue = _mega_dispatch_prologue(
                topk_idx.shape[0], fc1.weights.shape[-1], topk_idx, topk_weights, fc1.weights, self.ep_group
            )
        x, _ = self.fc1_latent_proj(hidden_states)
        x = self.pre_expert_norm(x)
        x = x.reshape(-1, x.shape[-1])
        # the expert wgrads go into main_grad (fp32 too) as the Turbo grouped GEMM experts' do
        pattern = _fuse_wgrad_accum_pattern(self.config, fc1.weights, grouped=True)
        accum = {"fuse_wgrad_accum_pattern": pattern, "wgrad_accum_fp32": True} if pattern else {}
        # DDP's parameter all-gather (overlap_param_gather) waits in these modules' forward pre-hooks
        x = _run_forward_pre_hooks(fc1, x)
        if self.mega_moe_fp8:
            return self._mega_moe_fp8(x, topk_idx, topk_weights, pattern, shape, prologue), None
        if prologue is not None:
            accum["prologue"] = prologue
        l1_out, dispatch_weights, handle = fused_mega_moe_stage1(
            x, topk_idx, topk_weights, fc1.weights, self.ep_group, **accum
        )
        accum.pop("prologue", None)
        _run_forward_pre_hooks(fc2, l1_out)
        _run_forward_pre_hooks(norm, l1_out)
        y = fused_mega_moe_stage2(
            l1_out,
            dispatch_weights,
            handle,
            topk_idx,
            topk_weights,
            fc2.weights,
            self.ep_group,
            GLUActivation.swiglu(),
            post_norm_weight=norm.weight,
            post_norm_eps=norm.eps,
            post_norm_overlap=self.mega_moe_post_norm_overlap,
            **accum,
        )
        output, _ = self.fc2_latent_proj(y.view(*shape[:-1], y.shape[-1]))
        return output, None

    def _mega_moe_fp8(self, x, topk_idx, topk_weights, pattern, shape, prologue=None):
        """The Mega MoE's experts in MXFP8 (turbo_mega_moe_precision=mxfp8): Primus-Turbo's MXFP8 stages, with the
        post-norm stage2. The op keeps the experts' MXFP8 weights for a step (megatron.turbo.mega_moe_weight_generation
        advances it); the parameters stay bf16."""
        from primus_turbo.flydsl.utils.glu_activation import GLUActivation
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (
            fused_mega_moe_fp8_stage1,
            fused_mega_moe_fp8_stage2,
        )

        fc1, fc2, norm = self.experts.linear_fc1, self.experts.linear_fc2, self.post_expert_norm
        activation = GLUActivation.swiglu()
        accum = {"fuse_wgrad_accum_pattern": pattern} if pattern else {}
        ahead = {"prologue": prologue} if prologue is not None else {}
        l1, dispatch_weights, handle, state = fused_mega_moe_fp8_stage1(
            x, topk_idx, topk_weights, fc1.weights, self.ep_group, activation=activation, **accum, **ahead
        )
        _run_forward_pre_hooks(fc2, l1)
        _run_forward_pre_hooks(norm, l1)
        y = fused_mega_moe_fp8_stage2(
            l1,
            dispatch_weights,
            handle,
            state,
            topk_idx,
            topk_weights,
            fc2.weights,
            self.ep_group,
            activation,
            post_norm_weight=norm.weight,
            post_norm_eps=norm.eps,
            **accum,
        )
        output, _ = self.fc2_latent_proj(y.view(*shape[:-1], y.shape[-1]))
        return output

    @maybe_skip_or_early_return_by_cudagraph("preprocess")
    def preprocess(self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor):
        """Upstream ``MoELayer.preprocess`` plus ``pre_expert_norm`` after ``fc1_latent_proj``.

        Same decorator and the same shared-expert-overlap check as upstream; the only
        change is the norm between the latent projection and the dispatch.
        """
        assert (
            not self.shared_expert_overlap
        ), "Shared expert overlap not supported when MoE latent projections are used."
        hidden_states, _ = self.fc1_latent_proj(hidden_states)
        hidden_states = self.pre_expert_norm(hidden_states)
        hidden_states, probs = self.token_dispatcher.dispatch_preprocess(hidden_states, routing_map, probs)
        return hidden_states, probs
