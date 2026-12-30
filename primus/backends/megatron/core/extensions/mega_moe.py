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
routing weight. The bf16 and mxfp8 flavours take them; the ops own how each is applied.

``turbo_mega_moe_balance`` picks a third flavour, :class:`MegaMoEBalancedExperts` (bf16 only): its
training forwards run Primus-Turbo's single fused op with the in-kernel expert balance, which lends
the busiest ranks' hot experts to weight slots on other ranks inside the launch. The step's last
micro-batch gathers the lent experts' gradients back to their owners in its backward, and the
generation the mxfp8 cache uses also starts a new balance plan after every optimizer step.
"""

import contextlib
import functools
import inspect
import weakref
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    get_expert_parallel_rng_tracker_name,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    sharded_state_dict_default,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe import (
    GLUActivation,
    fused_mega_moe_stage1,
    fused_mega_moe_stage2,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import (
    fused_mega_moe_fp8_stage1,
    fused_mega_moe_fp8_stage2,
)

from primus.backends.megatron.patches.turbo.mega_moe_host_sync_patches import (
    MEGA_MOE_TOPK_ATTR,
    _skip_re_topk_enabled,
)
from primus.core.utils.gpu_arch import is_gfx1250
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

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

    supported = ("bf16", "mxfp8")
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


def mega_moe_balance() -> Optional[dict]:
    """``turbo_mega_moe_balance``: the experts' balance settings (``slots``, ``max_lend``), or None if off."""
    from megatron.training import get_args

    args = get_args()
    if not getattr(args, "turbo_mega_moe_balance", False):
        return None
    return {
        "slots": int(getattr(args, "turbo_mega_moe_balance_slots", 4)),
        "max_lend": int(getattr(args, "turbo_mega_moe_balance_max_lend", 8)),
    }


@functools.lru_cache(maxsize=None)
def _log_once(message: str) -> None:
    log_rank_0(message)


@functools.lru_cache(maxsize=None)
def _takes(fn, name: str) -> bool:
    """Whether ``fn`` (a Primus-Turbo op) takes the argument ``name``."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


@functools.lru_cache(maxsize=None)
def _turbo_stages_take_wgrad_accum(fp8: bool = False) -> bool:
    """Whether this Primus-Turbo's staged MegaMoE ops (the mxfp8 pair for ``fp8``) take
    ``fuse_wgrad_accum_pattern`` (logged once)."""
    stages = (
        (fused_mega_moe_fp8_stage1, fused_mega_moe_fp8_stage2)
        if fp8
        else (fused_mega_moe_stage1, fused_mega_moe_stage2)
    )
    takes = all(_takes(fn, "fuse_wgrad_accum_pattern") for fn in stages)
    if not takes:
        log_rank_0(
            "[MegaMoE] this Primus-Turbo's staged ops cannot accumulate the expert wgrads into "
            "main_grad; keeping the separate DDP add"
        )
    return takes


# Called with no arguments right before each MegaMoE backward stage runs; None (the default) leaves
# the stages alone. The megatron.turbo.mega_moe_grad_reduce_order patch sets it.
before_backward_stage = None


def _before_backward_stage_hook(grad: torch.Tensor) -> None:
    # read at backward time: the callback may have been dropped since the forward registered this
    if before_backward_stage is not None:
        before_backward_stage()


def run_before_backward_stage(stage_output: torch.Tensor) -> None:
    """Have ``before_backward_stage`` run right before the backward of the stage that made ``stage_output``.

    A hook on a stage's output runs when autograd is about to execute that stage's backward node, so
    anything the callback puts on the current stream is ahead of the stage's kernels.
    """
    if before_backward_stage is not None and stage_output.requires_grad:
        stage_output.register_hook(_before_backward_stage_hook)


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

    _fp8_stages = False  # the stage pair forward() calls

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
        if mega_moe_wgrad_accum_fusion(config) and _turbo_stages_take_wgrad_accum(self._fp8_stages):
            return "megatron"
        return None

    def forward(self, x, topk_idx, topk_weights):
        # only passed when set, so a Primus-Turbo without the argument still runs
        accum = {"fuse_wgrad_accum_pattern": self.wgrad_accum_pattern} if self.wgrad_accum_pattern else {}
        # w2 is fetched only after stage1 so the two weight modules keep their fc1-then-fc2 order.
        w1, b1 = self.fc1_weight()
        l1_out, dwib, handle = fused_mega_moe_stage1(x, topk_idx, topk_weights, w1, self.ep_group, **accum)
        run_before_backward_stage(l1_out)
        w2, b2 = self.fc2_weight()
        # stage2 owns the activation, so fc1's bias, which sits in front of it, is applied there
        out = fused_mega_moe_stage2(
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
        run_before_backward_stage(out)
        return out

    def backward_dw(self) -> None:
        # match native fc2-then-fc1 order
        self.fc2_weight.backward_dw()
        self.fc1_weight.backward_dw()


class MegaMoEFP8Experts(MegaMoEExperts):
    """MXFP8 sibling: same parameters and same two-stage shape, different stage pair.

    The fp8 stages thread an extra opaque ``state`` from stage1 to stage2, which carries the
    quantized operands that cannot ride autograd's gradient slots.
    """

    _fp8_stages = True

    def __init__(self, config: TransformerConfig, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        # gfx1250's mxfp8 stages compute the configured activation exactly and take no kernel default: a SiLU
        # config without a clamp (DeepSeek-V3) is plain SwiGLU, which they compute without an offset.
        if self.activation is None and config.activation_func_clamp_value is None and is_gfx1250():
            if config.glu_linear_offset:
                raise ValueError(
                    "MegaMoE mxfp8 experts on gfx1250 compute SiLU-SwiGLU without a glu_linear_offset; got "
                    f"glu_linear_offset={config.glu_linear_offset}"
                )
            self.activation = GLUActivation(gate_clamp_lo=None, gate_clamp_hi=None, up_clamp=None)

    # The mxfp8 weight-quant cache is dropped by the megatron.turbo.mega_moe_weight_generation
    # patch, which advances the generation once per optimizer step. Doing it there rather than
    # here keeps the refresh tied to the weights actually moving, not to how often this layer
    # happens to run a forward.
    def forward(self, x, topk_idx, topk_weights):
        # only passed when set, so a Primus-Turbo without the argument still runs
        accum = {"fuse_wgrad_accum_pattern": self.wgrad_accum_pattern} if self.wgrad_accum_pattern else {}
        # stage2 owns the activation. A stage1 that takes it too checks it before its dispatch prologue, so an
        # activation the stages cannot compute fails before any rank has sent anything.
        act = {"activation": self.activation} if _takes(fused_mega_moe_fp8_stage1, "activation") else {}
        w1, b1 = self.fc1_weight()
        l1_out, dwib, handle, state = fused_mega_moe_fp8_stage1(
            x, topk_idx, topk_weights, w1, self.ep_group, **accum, **act
        )
        run_before_backward_stage(l1_out)
        w2, b2 = self.fc2_weight()
        out = fused_mega_moe_fp8_stage2(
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
            **accum,
        )
        run_before_backward_stage(out)
        return out


# layer number -> its live InKernelBalance
_BALANCE_LAYERS: "weakref.WeakValueDictionary[int, InKernelBalance]" = weakref.WeakValueDictionary()


class InKernelBalance:
    """One layer's Primus-Turbo in-kernel balance: its ``BalanceConfig`` and which micro-batch of the step the
    next training forward is. The step's last micro-batch gathers the layer's gradient slots in its backward,
    before the op returns dW, so before DDP's grad hooks reduce it.

    Only forwards that build a graph count: a recompute's first forward runs without grad and its replay (in
    the backward, in micro-batch order) is the one that counts; evaluation does not count at all. A
    complete pass leaves the count at 0; every ``forward_backward_func`` call of a training step checks and
    restarts it (:func:`restart_balance_counts`), so a pass cut short cannot shift the next one.
    """

    def __init__(self, layer: int, slots: int, max_lend: int) -> None:
        # imported here, so that a Primus-Turbo without the balance still runs every other flavour
        try:
            from primus_turbo.pytorch.ops.moe.fused_mega_moe import (
                BalanceConfig,
                fused_mega_moe,
                gather_balance_grads,
            )
        except ImportError:
            raise RuntimeError(
                "turbo_mega_moe_balance needs a Primus-Turbo with the in-kernel expert balance "
                "(BalanceConfig in primus_turbo.pytorch.ops.moe.fused_mega_moe)"
            ) from None
        # The balance keeps one heap per layer number: two live layers with the same number would share it.
        if _BALANCE_LAYERS.get(layer) is not None:
            raise RuntimeError(
                f"turbo_mega_moe_balance: two live MoE layers have balance layer number {layer}, and the "
                "balance keeps its state per layer number, once per process: build one model with the "
                "balance per process, or turn the balance off"
            )
        _BALANCE_LAYERS[layer] = self
        # min_gain_permille keeps Primus-Turbo's default: a plan that barely helps lends nothing
        self.config = BalanceConfig(layer=layer, slots=slots, max_lend=max_lend)
        self._fused_mega_moe = fused_mega_moe
        self._gather_balance_grads = gather_balance_grads
        self.next_microbatch = 0

    def __call__(self, group, x, topk_idx, topk_weights, w1, w2, activation) -> torch.Tensor:
        """The balanced fused op for one training forward; it gathers on the step's last micro-batch."""
        return self._fused_mega_moe(
            group,
            x,
            topk_idx,
            topk_weights,
            w1,
            w2,
            activation,
            balance=self.config,
            gather=self.next_forward(),
        )

    def next_forward(self) -> bool:
        """Count one training forward; whether it is the step's last micro-batch."""
        last = self.next_microbatch == get_num_microbatches() - 1
        self.next_microbatch = 0 if last else self.next_microbatch + 1
        return last

    def restart_count(self) -> None:
        self.next_microbatch = 0

    def reset(self) -> None:
        """Forget micro-batches that are not part of a step (the PP warmup): restart the count and gather
        their slot gradients, which the caller then zeroes with the rest of ``main_grad``."""
        self.restart_count()
        self._gather_balance_grads(layers=[self.config.layer])


def restart_balance_counts() -> None:
    """Start a pass of the step's micro-batches on every live :class:`InKernelBalance`. A count that is not
    0 here means the last pass stopped before its last micro-batch; that is logged, then restarted."""
    for balance in list(_BALANCE_LAYERS.values()):
        if balance.next_microbatch != 0:
            warning_rank_0(
                f"turbo_mega_moe_balance: layer {balance.config.layer} starts a pass at micro-batch "
                f"{balance.next_microbatch}, not 0: the previous pass stopped early; restarting the count"
            )
        balance.restart_count()


class MegaMoEBalancedExperts(MegaMoEExperts):
    """bf16 experts with Primus-Turbo's in-kernel expert balance (``turbo_mega_moe_balance``).

    A training forward with grad runs the single fused op with ``balance``; evaluation and a recompute's
    first (no-grad) forward run the staged ops like :class:`MegaMoEExperts`. The balance is keyed by the
    Megatron layer number, which :meth:`set_layer_number` gives.
    """

    def __init__(self, config: TransformerConfig, *args, slots: int, max_lend: int, **kwargs) -> None:
        if config.add_bias_linear:
            raise ValueError(
                "turbo_mega_moe_balance does not support add_bias_linear (the fused op has no bias)"
            )
        super().__init__(config, *args, **kwargs)
        self._balance_slots, self._balance_max_lend = slots, max_lend
        self.balance: Optional[InKernelBalance] = None

    def set_layer_number(self, layer_number: int) -> None:
        self.balance = None  # release this layer's old number before claiming the new one
        self.balance = InKernelBalance(layer_number, self._balance_slots, self._balance_max_lend)

    def reset_in_kernel_balance(self) -> None:
        """See :meth:`InKernelBalance.reset`; called by the PP warmup."""
        if self.balance is None:
            raise RuntimeError("turbo_mega_moe_balance: the MegaMoE layer number was never set")
        self.balance.reset()

    def forward(self, x, topk_idx, topk_weights):
        if not (self.training and torch.is_grad_enabled()):
            return super().forward(x, topk_idx, topk_weights)
        if self.balance is None:
            raise RuntimeError("turbo_mega_moe_balance: the MegaMoE layer number was never set")
        w1, _ = self.fc1_weight()
        w2, _ = self.fc2_weight()
        # a recompute's first (no-grad) forward ran the staged ops, which mark the weights as accumulated into
        # main_grad; this op returns dW, and DDP's hook would skip the add
        w1.grad_added_to_main_grad = w2.grad_added_to_main_grad = False
        out = self.balance(self.ep_group, x, topk_idx, topk_weights, w1, w2, self.activation)
        run_before_backward_stage(out)
        return out


class PrimusTurboMegaMoELayer(MegatronModule):
    """EP MoE layer: Megatron router -> experts (two stages, or one fused op with the balance) -> shared
    expert."""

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
        # the experts run at moe_latent_size when it is set; the router and shared experts stay at hidden_size
        self.expert_hidden_size = config.moe_latent_size or self.hidden_size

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

        precision = mega_moe_precision()
        balance = mega_moe_balance()
        if balance is not None and precision != "bf16":
            raise NotImplementedError(
                "turbo_mega_moe_balance runs with bf16 experts only (turbo_mega_moe_precision: bf16)"
            )
        if config.moe_latent_size and precision == "mxfp8":
            raise NotImplementedError(
                "MegaMoE runs moe_latent_size with bf16 experts only (turbo_mega_moe_precision: bf16)"
            )
        # Megatron's MoELayer latent projections, shared by every expert (moe_layer.py)
        if config.moe_latent_size:
            from megatron.core.extensions.transformer_engine import TELinear

            self.fc1_latent_proj = TELinear(
                config.hidden_size,
                config.moe_latent_size,
                parallel_mode="duplicated",
                config=config,
                init_method=config.init_method,
                bias=config.add_bias_linear,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                is_expert=False,
                name=(name + ".fc1_latent_proj") if name is not None else None,
            )
            self.fc2_latent_proj = TELinear(
                config.moe_latent_size,
                config.hidden_size,
                parallel_mode="duplicated",
                config=config,
                init_method=config.output_layer_init_method,
                bias=config.add_bias_linear,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                is_expert=False,
                name=(name + ".fc2_latent_proj") if name is not None else None,
            )

        # separate w1/w2 modules give DDP overlap boundaries
        experts_cls = MegaMoEFP8Experts if precision == "mxfp8" else MegaMoEExperts
        experts_kwargs = {}
        if balance is not None:
            experts_cls, experts_kwargs = MegaMoEBalancedExperts, balance
        self.experts = experts_cls(
            config,
            self.experts_per_rank,
            self.expert_hidden_size,
            self.intermediate_size,
            self.ep_group,
            **experts_kwargs,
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
        probs, routing_map = self.router(hidden_states, padding_mask, **router_kwargs)
        probs = probs.reshape(-1, self.config.num_moe_experts)

        # Prefer fused-router indices (PRIMUS_MEGA_MOE_SKIP_RE_TOPK=1) to avoid a second
        # bitonicSortKVInPlace on the dense map. Falls back to probs.topk when the map
        # has no stamp. Prefer MegaMoE's own stamp; also accept MuseSpark's 3-tuple.
        fused = None
        if routing_map is not None:
            fused = getattr(routing_map, MEGA_MOE_TOPK_ATTR, None)
            if fused is None:
                fused = getattr(routing_map, "_primus_dispatch_topk", None)
        if fused is not None and _skip_re_topk_enabled():
            if len(fused) == 3:
                # MuseSpark stamp: (ascending, topk_order, weights)
                _, topk_idx, topk_weights = fused
            elif len(fused) == 1:
                (topk_idx,) = fused
                if topk_idx.dim() != 2 or topk_idx.shape[-1] != self.router.topk:
                    topk_weights, topk_idx = probs.topk(self.router.topk, dim=-1)
                else:
                    topk_weights = probs.gather(1, topk_idx.long()).to(probs.dtype)
            else:
                topk_weights, topk_idx = probs.topk(self.router.topk, dim=-1)
        else:
            topk_weights, topk_idx = probs.topk(self.router.topk, dim=-1)

        x = hidden_states.reshape(-1, self.hidden_size)
        if self.config.moe_latent_size:
            x, _ = self.fc1_latent_proj(x)
        y = self.experts(
            x.to(torch.bfloat16),
            topk_idx,
            topk_weights.to(torch.float32),
        )
        y = self.postprocess(y)
        y = y.reshape(in_shape).to(hidden_states.dtype)
        if self.shared_experts is not None:
            y = y + self.shared_experts(hidden_states)
        return y, None

    def postprocess(self, output: torch.Tensor) -> torch.Tensor:
        """Lift the combined ``[T, moe_latent_size]`` expert output back to ``hidden_size``.

        ``MoELayer.postprocess`` (``moe_layer.py``) without the dispatcher combine, which the op does,
        and the shared experts, which ``forward`` adds.
        """
        if self.config.moe_latent_size:
            output, _ = self.fc2_latent_proj(output)
        return output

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
        # router, latent projections, shared expert: delegate to their own sharded_state_dict
        sharded_sd.update(self.router.sharded_state_dict(f"{prefix}router.", sharded_offsets, metadata))
        if self.config.moe_latent_size:
            for module_name in ("fc1_latent_proj", "fc2_latent_proj"):
                sharded_sd.update(
                    sharded_state_dict_default(
                        getattr(self, module_name), f"{prefix}{module_name}.", sharded_offsets, metadata
                    )
                )
        if self.shared_experts is not None:
            sharded_sd.update(
                self.shared_experts.sharded_state_dict(f"{prefix}shared_experts.", sharded_offsets, metadata)
            )
        return sharded_sd

    def set_layer_number(self, layer_number: int) -> None:
        self.layer_number = layer_number
        self.router.set_layer_number(layer_number)
        if isinstance(self.experts, MegaMoEBalancedExperts):
            # MTP layers number themselves from 1; offset them past the decoder, as Megatron's router does
            offset = self.config.num_layers if self.is_mtp_layer else 0
            self.experts.set_layer_number(layer_number + offset)

    def backward_dw(self, *args: object, **kwargs: object) -> None:
        return None
