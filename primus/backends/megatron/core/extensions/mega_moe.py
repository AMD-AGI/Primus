###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MegaMoE layer, drop-in for Megatron MoELayer (EP-only, bf16 params).

``turbo_mega_moe_precision`` selects the expert class; the flavours differ only in which stage pair
they call, so precision is decided once when the layer is built and nowhere else. ``mxfp8`` is an
op-internal change: w1/w2 stay bf16 parameters and the op maintains their mxfp8 quant in an
internal cache. Because the precision-aware optimizer may not bump ``w._version``, the fp8 path
advances a separate generation counter (``advance_weight_generation()``) at the optimizer-step
boundary to invalidate that cache, so initialization, checkpointing and the optimizer remain
unchanged.

The expert activation is SiLU-SwiGLU or Megatron's ``quick_geglu`` (``activation_func =
quick_gelu`` with ``glu_linear_offset`` / ``activation_func_clamp_value``, i.e. MiniMax-M3's and
GPT-OSS's ``swigluoai``); see :func:`mega_moe_activation`.

``add_bias_linear`` gives every expert an fc1 and an fc2 bias (GPT-OSS), applied the way Megatron's
grouped experts do: the fc1 bias before the activation and its clamp, the fc2 bias scaled by the
routing weight. Both flavours take them; the ops own how each is applied.
"""

import contextlib
import functools
import inspect
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    get_expert_parallel_rng_tracker_name,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group
from primus_turbo.pytorch.ops.moe.fused_mega_moe import (
    GLUActivation,
    fused_mega_moe_stage1,
    fused_mega_moe_stage2,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (
    fused_mega_moe_fp8_stage1,
    fused_mega_moe_fp8_stage2,
)

from primus.core.utils.module_utils import log_rank_0

# Megatron's quick_gelu hardcodes its sigmoid scale.
_QUICK_GELU_ALPHA = 1.702


def _is_silu(activation_func) -> bool:
    return activation_func in (F.silu, torch.nn.SiLU)


def mega_moe_activation(config: TransformerConfig) -> Optional[GLUActivation]:
    """The MegaMoE kernel activation for ``config``; ``None`` keeps the kernels' SiLU default.

    ``quick_gelu`` is Megatron's ``quick_geglu``: ``g * sigmoid(1.702 g) * (u + glu_linear_offset)``
    with the gate clamped from above only and ``up`` on both sides by ``activation_func_clamp_value``
    (``moe/experts.py``), which is MiniMax-M3's ``swigluoai``.

    SiLU always gets the default, whatever ``activation_func_clamp_value`` says: DeepSeek-V4 runs
    MegaMoE with a SiLU config that sets it, and honouring it would change that model's numerics.
    """
    if _is_silu(config.activation_func):
        return None
    assert config.activation_func is quick_gelu, f"no MegaMoE activation for {config.activation_func!r}"
    limit = config.activation_func_clamp_value
    return GLUActivation(
        alpha=_QUICK_GELU_ALPHA,
        glu_offset=float(config.glu_linear_offset),
        gate_clamp_lo=None,
        gate_clamp_hi=limit,
        up_clamp=limit,
    )


def mega_moe_precision() -> str:
    """Read ``turbo_mega_moe_precision`` off the Megatron args namespace."""
    from megatron.training import get_args

    supported = ("bf16", "mxfp8", "fp8_block")
    precision = getattr(get_args(), "turbo_mega_moe_precision", "bf16") or "bf16"
    assert precision in supported, f"turbo_mega_moe_precision must be one of {supported}, got {precision!r}"
    return precision


def mega_moe_wgrad_accum_fusion(config: TransformerConfig) -> bool:
    """``turbo_mega_moe_wgrad_accum_fusion``, where null follows ``gradient_accumulation_fusion``.

    Off under Megatron-FSDP whatever the setting: the stages set ``grad_added_to_main_grad`` in
    forward, Megatron DDP's contract, but Megatron-FSDP clears it before every backward and its
    hook would then add the stages' dummy gradient into ``main_grad``.
    """
    from megatron.training import get_args

    args = get_args()
    flag = getattr(args, "turbo_mega_moe_wgrad_accum_fusion", None)
    fuse = bool(config.gradient_accumulation_fusion if flag is None else flag)
    if fuse and (getattr(args, "use_megatron_fsdp", False) or getattr(args, "use_custom_fsdp", False)):
        _log_once(
            "[MegaMoE] Megatron-FSDP: the expert wgrads keep the separate main_grad add "
            "(turbo_mega_moe_wgrad_accum_fusion needs Megatron DDP)"
        )
        return False
    return fuse


@functools.lru_cache(maxsize=None)
def _log_once(message: str) -> None:
    log_rank_0(message)


@functools.lru_cache(maxsize=None)
def _turbo_stages_take_wgrad_accum() -> bool:
    """Whether this Primus-Turbo's staged MegaMoE ops take ``fuse_wgrad_accum_pattern`` (logged once)."""
    takes = all(
        "fuse_wgrad_accum_pattern" in inspect.signature(fn).parameters
        for fn in (fused_mega_moe_stage1, fused_mega_moe_stage2)
    )
    if not takes:
        log_rank_0(
            "[MegaMoE] this Primus-Turbo's staged ops cannot accumulate the expert wgrads into "
            "main_grad; keeping the separate DDP add"
        )
    return takes


def mega_moe_router(router):
    """The router builder MegaMoE uses: Megatron's ``TopKRouter`` becomes ``PrimusTopKRouter``.

    The ``megatron.moe.primus_topk_router`` patch makes that swap in ``MoELayer.__init__``, which this
    layer replaces, and in specs from the GPT MoE spec builders it wraps, which reach only modules that
    import those builders after the patch runs. So MegaMoE applies the same rule itself, unless
    ``disable_primus_topk_router`` is set.
    """
    from megatron.training import get_args

    from primus.backends.megatron.core.transformer.moe.router import (
        primus_topk_router_for,
    )

    primus_router = primus_topk_router_for(router)
    if primus_router is router or getattr(get_args(), "disable_primus_topk_router", False):
        return router
    return primus_router


class MegaMoEWeightModule(MegatronModule):
    """Callable expert-weight module used as a DDP overlap boundary.

    ``forward`` returns ``(weight, bias)``; ``bias`` is None unless ``bias_shape`` is given."""

    def __init__(self, config: TransformerConfig, weight_shape, bias_shape=None) -> None:
        super().__init__(config)
        device = torch.device("cpu") if config.use_cpu_initialization else torch.cuda.current_device()
        self.weight = torch.nn.Parameter(torch.empty(weight_shape, device=device, dtype=config.params_dtype))
        # zeros, like the bias of Megatron's grouped expert linears
        self.bias = (
            torch.nn.Parameter(torch.zeros(bias_shape, device=device, dtype=config.params_dtype))
            if bias_shape is not None
            else None
        )

    def forward(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.weight, self.bias

    def backward_dw(self) -> None:
        # wgrad produced in custom autograd backward
        return None


class MegaMoEExperts(MegatronModule):
    """Two-stage bf16 expert with separately wrapped w1/w2 parameters."""

    def __init__(
        self,
        config: TransformerConfig,
        experts_per_rank: int,
        hidden_size: int,
        intermediate_size: int,
        ep_group,
    ) -> None:
        super().__init__(config)
        self.ep_group = ep_group
        self.experts_per_rank = experts_per_rank
        self.activation = mega_moe_activation(config)
        self.wgrad_accum_pattern = self._wgrad_accum_pattern(config)
        bias = config.add_bias_linear
        # w1 [g, 2I, H] gate+up; w2 [g, H, I] down; biases b1 [g, 2I], b2 [g, H]
        self.fc1_weight = MegaMoEWeightModule(
            config,
            (experts_per_rank, 2 * intermediate_size, hidden_size),
            (experts_per_rank, 2 * intermediate_size) if bias else None,
        )
        self.fc2_weight = MegaMoEWeightModule(
            config,
            (experts_per_rank, hidden_size, intermediate_size),
            (experts_per_rank, hidden_size) if bias else None,
        )
        # Expert weights are already EP-sharded, so the DP allreduce hook must
        # not touch them.
        expert_parallel = config.expert_model_parallel_size > 1
        for p in self.parameters():
            setattr(p, "allreduce", not expert_parallel)

    def reset_parameters(self, ep_rank: int) -> None:
        """Init expert weights exactly like Megatron TEGroupedLinear."""
        init_fc1 = self.config.init_method
        init_fc2 = self.config.output_layer_init_method
        assert init_fc1 is not None and init_fc2 is not None, "config init methods are unset"
        # fc1 <- init_method, fc2 <- output_layer_init_method
        weights = (
            (self.fc1_weight.weight, init_fc1),
            (self.fc2_weight.weight, init_fc2),
        )
        for module in (self.fc1_weight, self.fc2_weight):
            if module.bias is not None:
                module.bias.data.zero_()

        if self.config.use_cpu_initialization:
            # cpu rng is rank-identical: draw all experts, keep this rank's shard
            first_expert = ep_rank * self.experts_per_rank
            for weight, init_method in weights:
                master = torch.empty(weight.shape[1:], dtype=torch.float32)
                for e in range(self.config.num_moe_experts):
                    init_method(master)
                    if first_expert <= e < first_expert + self.experts_per_rank:
                        weight.data[e - first_expert].copy_(master)
            return

        tracker = get_cuda_rng_tracker()
        rng_fork = (
            tracker.fork(get_expert_parallel_rng_tracker_name())
            if tracker.is_initialized()
            else contextlib.nullcontext()
        )
        with rng_fork:
            # init each expert as a 2D [out, in] slice, like TE per-gemm weights
            for weight, init_method in weights:
                for expert_weight in weight.data:
                    init_method(expert_weight)

    def _wgrad_accum_pattern(self, config: TransformerConfig) -> Optional[str]:
        """``"megatron"`` when DDP's add of the expert wgrads may be fused into the staged ops.

        The ops resolve ``main_grad`` per call and fall back to the ordinary gradient when they
        cannot accumulate into it, so this only says that DDP's add may be fused away.
        """
        if mega_moe_wgrad_accum_fusion(config) and _turbo_stages_take_wgrad_accum():
            return "megatron"
        return None

    def forward(self, x, topk_idx, topk_weights):
        # only passed when set, so a Primus-Turbo without the argument still runs
        accum = {"fuse_wgrad_accum_pattern": self.wgrad_accum_pattern} if self.wgrad_accum_pattern else {}
        # w2 is fetched only after stage1 so the two weight modules keep their fc1-then-fc2 order.
        w1, b1 = self.fc1_weight()
        l1_out, dwib, handle = fused_mega_moe_stage1(x, topk_idx, topk_weights, w1, self.ep_group, **accum)
        w2, b2 = self.fc2_weight()
        # stage2 owns the activation, so fc1's bias, which sits in front of it, is applied there
        return fused_mega_moe_stage2(
            l1_out,
            dwib,
            handle,
            topk_idx,
            topk_weights,
            w2,
            self.ep_group,
            self.activation,
            fc1_bias=b1,
            fc2_bias=b2,
            **accum,
        )

    def backward_dw(self) -> None:
        # match native fc2-then-fc1 order
        self.fc2_weight.backward_dw()
        self.fc1_weight.backward_dw()


class MegaMoEFP8Experts(MegaMoEExperts):
    """MXFP8 sibling: same parameters and same two-stage shape, different stage pair.

    The fp8 stages thread an extra opaque ``state`` from stage1 to stage2, which carries the
    quantized operands that cannot ride autograd's gradient slots.
    """

    def _wgrad_accum_pattern(self, config: TransformerConfig) -> Optional[str]:
        """None: the mxfp8 stages take no accumulation pattern, so DDP keeps adding their wgrads."""
        if mega_moe_wgrad_accum_fusion(config):
            _log_once(
                "[MegaMoE] mxfp8 experts: the expert wgrads keep the separate main_grad add "
                "(turbo_mega_moe_wgrad_accum_fusion applies to the bf16 experts)"
            )
        return None

    # The mxfp8 weight-quant cache is dropped by the megatron.turbo.mega_moe_weight_generation
    # patch, which advances the generation once per optimizer step. Doing it there rather than
    # here keeps the refresh tied to the weights actually moving, not to how often this layer
    # happens to run a forward.
    def forward(self, x, topk_idx, topk_weights):
        w1, b1 = self.fc1_weight()
        l1_out, dwib, handle, state = fused_mega_moe_fp8_stage1(x, topk_idx, topk_weights, w1, self.ep_group)
        w2, b2 = self.fc2_weight()
        return fused_mega_moe_fp8_stage2(
            l1_out,
            dwib,
            handle,
            state,
            topk_idx,
            topk_weights,
            w2,
            self.ep_group,
            self.activation,
            fc1_bias=b1,
            fc2_bias=b2,
        )


class MegaMoEFP8BlockExperts(MegaMoEExperts):
    """FP8 with the DeepSeek-V3/V4 recipe: E4M3, power-of-two (UE8M0) scales per 1x128 activation tile and
    128x128 weight block (``turbo_mega_moe_precision=fp8_block``, gfx1250; EP>1 through fused_mega_moe_fp8blk_ep).

    The quantized weights live in fixed per-weight buffers that ``refresh_fp8blk_weights()`` rewrites once per
    optimizer step (the megatron.turbo.mega_moe_fp8blk_weights patch hooks it after ``train_step``), so the
    forward / backward have no host-side checks or syncs and can be captured in a CUDA graph. The wgrads add into
    the bf16 ``main_grad`` when the accumulation fusion is on.
    """

    def __init__(self, config, experts_per_rank, hidden_size, intermediate_size, ep_group) -> None:
        super().__init__(config, experts_per_rank, hidden_size, intermediate_size, ep_group)
        # EP>1: Turbo's fused_mega_moe_fp8blk_ep (FP8 dispatch, BF16 combine over the EP group)
        self._ep = ep_group if ep_group is not None and ep_group.size() > 1 else None
        assert not config.add_bias_linear, "fp8_block MegaMoE experts take no expert biases"
        self._caches = None

    def _wgrad_accum_pattern(self, config: TransformerConfig) -> Optional[str]:
        return "megatron" if mega_moe_wgrad_accum_fusion(config) else None

    def forward(self, x, topk_idx, topk_weights, add=None, routing=None, add_join=None):
        """``add``: optional [T, H] added to the output inside the combine kernel (routed + shared add).
        ``routing`` (route3): precomputed pool tables for these routes (see fused_mega_moe_fp8blk)."""
        from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk import (
            FP8BlockWeightCache,
            fused_mega_moe_fp8blk,
        )

        w1, _ = self.fc1_weight()
        w2, _ = self.fc2_weight()
        H, I = w2.shape[1], w2.shape[2]
        if H % 256 or I % 256:
            # GPT-OSS (H = I = 2880): zero-padded FP8 caches / pool columns (Turbo fused_mega_moe_fp8blk_pad)
            from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk_pad import (
                PaddedFP8BlockWeightCache,
                fused_mega_moe_fp8blk_padded,
                pad_dim,
            )

            assert self._ep is None and add is None and routing is None and add_join is None, (
                "padded fp8_block MegaMoE: EP=1, no fused add / precomputed routing"
            )
            if self._caches is None or self._caches[0].weight is not w1 or self._caches[1].weight is not w2:
                HP, IP = pad_dim(H), pad_dim(I)
                _log_once(f"[MegaMoE] fp8_block experts padded H {H}->{HP}, I {I}->{IP}")
                self._caches = (
                    PaddedFP8BlockWeightCache(w1, 2 * IP, HP, split=2),
                    PaddedFP8BlockWeightCache(w2, HP, IP),
                )
            return fused_mega_moe_fp8blk_padded(
                x,
                topk_idx,
                topk_weights,
                w1,
                w2,
                *self._caches,
                activation=self.activation,
                accumulate_wgrad=self.wgrad_accum_pattern is not None,
            )
        if self._caches is None or self._caches[0].weight is not w1 or self._caches[1].weight is not w2:
            self._caches = (FP8BlockWeightCache(w1), FP8BlockWeightCache(w2))
        if self._ep is not None:
            from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8blk_ep import fused_mega_moe_fp8blk_ep

            assert routing is None and add_join is None, "EP>1 fp8_block MegaMoE takes no precomputed routing"
            y = fused_mega_moe_fp8blk_ep(
                x,
                topk_idx,
                topk_weights,
                w1,
                w2,
                *self._caches,
                self._ep,
                activation=self.activation,
                accumulate_wgrad=self.wgrad_accum_pattern is not None,
            )
            return y if add is None else y + add
        return fused_mega_moe_fp8blk(
            x,
            topk_idx,
            topk_weights,
            w1,
            w2,
            *self._caches,
            activation=self.activation,
            accumulate_wgrad=self.wgrad_accum_pattern is not None,
            **({} if add is None else {"add": add}),
            **({} if routing is None else {"routing": routing}),
            **({} if add_join is None else {"add_join": add_join}),
        )


_EXPERTS_BY_PRECISION = {
    "bf16": MegaMoEExperts,
    "mxfp8": MegaMoEFP8Experts,
    "fp8_block": MegaMoEFP8BlockExperts,
}


def mega_moe_experts_cls(precision: str):
    return _EXPERTS_BY_PRECISION[precision]


class PrimusTurboMegaMoELayer(MegatronModule):
    """EP MoE layer: Megatron router -> two-stage experts -> shared expert."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: Optional[object] = None,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        hash_moe_layer_threshold: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(config)

        assert (
            pg_collection is not None and pg_collection.ep is not None
        ), "MegaMoE requires an expert-parallel process group"
        assert submodules is not None, "MegaMoE requires MoESubmodules (router/shared_experts)"
        self._assert_supported_config(config)

        self.config = config
        self.layer_number = layer_number
        self.is_mtp_layer = is_mtp_layer

        # experts sharded evenly across EP group
        self.ep_group = pg_collection.ep
        self.ep_size = self.ep_group.size()
        self.ep_rank = self.ep_group.rank()
        assert config.num_moe_experts % self.ep_size == 0, "num_experts must be divisible by EP size"
        self.experts_per_rank = config.num_moe_experts // self.ep_size

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_ffn_hidden_size

        # router owns all routing logic
        self.router = mega_moe_router(submodules.router)(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            # passed by Megatron-LM main (core 0.20), whose routers take it
            **(
                {"hash_moe_layer_threshold": hash_moe_layer_threshold}
                if hash_moe_layer_threshold is not None
                else {}
            ),
        )

        # separate w1/w2 modules give DDP overlap boundaries
        experts_cls = mega_moe_experts_cls(mega_moe_precision())
        self.experts = experts_cls(
            config,
            self.experts_per_rank,
            self.hidden_size,
            self.intermediate_size,
            self.ep_group,
        )
        if config.perform_initialization:
            self.reset_parameters()

        # optional shared expert
        self.use_shared_expert = config.moe_shared_expert_intermediate_size is not None
        if self.use_shared_expert:
            assert (
                submodules.shared_experts is not None
            ), "Shared experts builder is not provided in the module spec."
            shared_experts_kwargs = dict(
                config=config, pg_collection=pg_collection, gate=config.moe_shared_expert_gate
            )
            if isinstance(submodules.shared_experts, ModuleSpec):
                self.shared_experts = build_module(submodules.shared_experts, **shared_experts_kwargs)
            else:
                # Megatron-LM core_v0.19+: a builder callable, which also takes the module name
                self.shared_experts = submodules.shared_experts(
                    **shared_experts_kwargs, name=(name + ".shared_experts") if name is not None else None
                )
        else:
            self.shared_experts = None

    def reset_parameters(self) -> None:
        """Init expert weights exactly like Megatron TEGroupedLinear."""
        self.experts.reset_parameters(self.ep_rank)

    @staticmethod
    def _assert_supported_config(config: TransformerConfig) -> None:
        """Only kernel-level constraints; routing features are handled by the router."""
        assert config.tensor_model_parallel_size == 1, "MegaMoE is EP-only (TP==1)"
        # Holds for the fp8 path too: fp8 is internal to the op, the parameters stay bf16.
        assert config.params_dtype == torch.bfloat16, "MegaMoE only supports bf16 params"
        assert config.gated_linear_unit, "MegaMoE fuses a gated (GLU) MLP only"
        # `is`, not ==: Megatron defines quick_gelu twice, and configs carry the fusions one.
        assert _is_silu(config.activation_func) or config.activation_func is quick_gelu, (
            "MegaMoE supports SiLU-SwiGLU and quick_geglu (swigluoai) only, got "
            f"{config.activation_func!r}"
        )
        assert (
            config.moe_expert_capacity_factor is None
        ), "MegaMoE is dropless; moe_expert_capacity_factor must be None"
        assert not config.init_model_with_meta_device, "MegaMoE does not support meta-device init"
        load_balancing_type = config.moe_router_load_balancing_type
        load_balancing_types = (
            load_balancing_type if isinstance(load_balancing_type, (list, tuple)) else [load_balancing_type]
        )
        assert "sinkhorn" not in load_balancing_types, "MegaMoE does not support sinkhorn load balancing"

    def forward(
        self,
        hidden_states: torch.Tensor,
        intermediate_tensors: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        in_shape = hidden_states.shape
        # transpose [bsz, seq] -> [seq, bsz]
        if padding_mask is not None:
            padding_mask = padding_mask.transpose(0, 1).bool()

        # Megatron-LM main hands its router the token ids (hash routing) and the packed-sequence
        # params (aux-loss groups) through the MoE layer; older routers take neither
        router_kwargs = {
            key: value
            for key, value in (("input_ids", input_ids), ("packed_seq_params", packed_seq_params))
            if value is not None
        }
        # dense probs [T, E], aux-loss grad baked in
        probs, _ = self.router(hidden_states, padding_mask, **router_kwargs)
        probs = probs.reshape(-1, self.config.num_moe_experts)

        # dense -> sparse top-k
        even_topk = self.router.__dict__.pop("_primus_even_topk", None)  # PRIMUS_OSS_EVEN_TOPK_DIRECT
        if even_topk is not None and even_topk[0].shape[0] == probs.shape[0]:
            topk_weights, topk_idx = even_topk
        else:
            topk_weights, topk_idx = probs.topk(self.router.topk, dim=-1)

        x = hidden_states.reshape(-1, self.hidden_size).to(torch.bfloat16)
        y = self.experts(
            x,
            topk_idx,
            topk_weights.to(torch.float32),
        )
        y = y.reshape(in_shape).to(hidden_states.dtype)
        if self.shared_experts is not None:
            y = y + self.shared_experts(hidden_states)
        return y, None

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: Tuple[Tuple[int, int, int], ...] = (),
        metadata: Optional[dict] = None,
    ):
        # delegates below need metadata["dp_cp_group"]
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        prepend_axis_num = len(sharded_offsets)
        edp_rank = parallel_state.get_expert_data_parallel_rank()
        expert_replica_id = (0, 0, edp_rank)

        sharded_sd: dict = {}
        # expert weights and biases: EP-sharded on axis 0
        for module_name in ("fc1_weight", "fc2_weight"):
            module = getattr(self.experts, module_name)
            for param_name in ("weight", "bias"):
                param = getattr(module, param_name)
                if param is None:
                    continue
                key = f"{prefix}experts.{module_name}.{param_name}"
                sharded_sd[key] = ShardedTensor.from_rank_offsets(
                    key,
                    param,
                    *sharded_offsets,
                    (prepend_axis_num, self.ep_rank, self.ep_size),
                    replica_id=expert_replica_id,
                    prepend_axis_num=prepend_axis_num,
                )
        # router + shared expert: delegate to their own sharded_state_dict
        sharded_sd.update(self.router.sharded_state_dict(f"{prefix}router.", sharded_offsets, metadata))
        if self.shared_experts is not None:
            sharded_sd.update(
                self.shared_experts.sharded_state_dict(f"{prefix}shared_experts.", sharded_offsets, metadata)
            )
        return sharded_sd

    def set_layer_number(self, layer_number: int) -> None:
        self.layer_number = layer_number
        self.router.set_layer_number(layer_number)

    def backward_dw(self, *args: object, **kwargs: object) -> None:
        return None
