###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The vision tower's layers as one loop (``muse_spark_vision_lean_layers``).

With its attention on the flash kernels the tower is bound by the host: a layer is about a dozen
kernel launches, and between them Megatron's ``TransformerBlock`` / ``TransformerLayer`` /
``SelfAttention`` / ``MLP`` / parallel linears run about a millisecond of Python per layer
(module calls with their forward pre-hooks, context managers, keyword plumbing, the
tensor-parallel wrappers, an autograd function of ten arguments per linear) while the GPU waits.

:func:`lean_stack` runs the layers' operations on the same values in the same order, with nothing
in between:

    h = input_layernorm(x)
    a = attention(h W_qkv^T + b_qkv)                    vision_attention._FusedSegmentAttention
    x = x + (a W_proj^T + b_proj)
    h = pre_mlp_layernorm(x)
    x = x + (gelu(h W_fc1^T + b_fc1) W_fc2^T + b_fc2)

Every GEMM, bias addition, norm, activation and residual addition is the one the modules launch:
:class:`_Linear` is Megatron's linear function at tensor-parallel size 1 (the same GEMMs for the
output, the input gradient and the weight gradient, the same bias sum), and with
``vision_bf16x3_gemm`` an fp32 GEMM goes through ``vision_linear.bf16x3_linear`` as it does in
the modules. The features and the gradients are the same bits as on Megatron's path; the
activations are ``[tokens, hidden]`` where Megatron's are ``[tokens, 1, hidden]``.

It takes the stack only as the tower builds and calls it: plain vision layers (torch LayerNorm,
the fused attention, biased Megatron linears at tensor-parallel size 1, an exact-GELU MLP, no
dropout, recompute, offloading, CUDA graphs or fp32 residual) under autograd, on the device of
the flash kernels. The structure is checked when the stack first runs and again whenever one of
its modules is replaced; the hooks are checked on every call. Hooks are kept as follows: the
norms are called as modules; the forward pre-hooks of the four linears run before their weights
are read (Megatron DDP's ``overlap_param_gather`` waits there for the weights' all-gather); the
block, layer, attention and MLP modules are not called, and DDP's pre-hooks on them cover no
parameter. Any other hook on a module the loop does not call, a global module hook, a method
that a patch or a subclass replaced, Megatron's linear function replaced by a patch:
:func:`lean_stack` returns None and the caller runs Megatron's block (why is logged once).
"""

import logging
import os
import weakref
from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.transformer.identity_op import IdentityFuncOp, IdentityOp
from torch.nn.modules import module as _torch_module

from primus.backends.megatron.core.transformer.muse_spark import vision_attention as _va
from primus.backends.megatron.core.transformer.muse_spark.forward_pre_hooks import (
    run_forward_pre_hooks,
)
from primus.backends.megatron.core.transformer.muse_spark.vision_linear import (
    _Bf16x3Mixin,
    bf16x3_linear,
    megatron_linear_replaced,
)

__all__ = ["lean_stack"]

logger = logging.getLogger(__name__)

# Where Megatron defines the methods the loop stands in for (a method defined anywhere else is a
# patch's or a subclass's, and keeps the stack on Megatron's path).
_BLOCK = "megatron/core/transformer/transformer_block.py"
_LAYER = "megatron/core/transformer/transformer_layer.py"
_MLP = "megatron/core/transformer/mlp.py"
_LINEAR = "megatron/core/tensor_parallel/layers.py"
# The module of DDP's forward pre-hook (``_make_forward_pre_hook``): it finishes the all-gather
# of the hooked module's own parameters, so on a module without parameters it does nothing.
_DDP = "megatron.core.distributed.distributed_data_parallel"
# Config switches under which Megatron's block / layer / MLP / linears do more than the loop.
_CONFIG_OFF = (
    "fp32_residual_connection",
    "sequence_parallel",
    "fp8",
    "fp4",
    "cpu_offloading",
    "fine_grained_activation_offloading",
    "recompute_granularity",
    "gated_linear_unit",
    "bias_activation_fusion",
    "use_te_activation_func",
    "defer_embedding_wgrad_compute",
    "inference_fuse_tp_communication",
    "_cpu_offloading_context",
)
# The plan of each block that ran (weak: nothing is added to the module or its state).
_PLANS = weakref.WeakKeyDictionary()


class _Linear(torch.autograd.Function):
    """``x W^T + b`` on ``[rows, features]`` operands with the operations of Megatron's
    ``LinearWithGradAccumulationAndAsyncCommunication`` at tensor-parallel size 1: forward
    ``matmul(x, W.t())`` then the bias; backward ``g W``, ``g^T x`` and the column sums of ``g``
    (only those that are needed, as ``LinearWithFrozenWeight`` skips the weight's)."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        out = torch.matmul(x, weight.t())
        return out if bias is None else out + bias

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad
        return (
            grad.matmul(weight) if need_x else None,
            grad.t().matmul(x) if need_w else None,
            grad.sum(dim=0) if need_b else None,
        )


class _Plan:
    """What the loop reads of one block. ``layers``: per layer ``(input_layernorm, linear_qkv,
    linear_proj, pre_mlp_layernorm, linear_fc1, linear_fc2, window layer?, bf16x3 linears?)``, or
    None when the stack is not one the loop runs. ``links``: ``(parent._modules, name, module)`` of
    every module read, to see a replaced one. ``containers`` / ``linears``: the modules the loop
    does not call. ``sizes``: ``(heads, head_dim)``; ``scale``: the attention's softmax scale.
    ``told``: the hook that last kept the loop off (logged once per reason)."""

    __slots__ = ("layers", "links", "containers", "linears", "sizes", "scale", "window", "frame", "told")


def _megatrons(cls, name: str, path: str) -> bool:
    """``cls.name`` is the function that ``path`` of Megatron defines."""
    code = getattr(getattr(cls, name, None), "__code__", None)
    return code is not None and code.co_filename.replace(os.sep, "/").endswith(path)


def _first_false(checks) -> Optional[str]:
    """The name of the first ``(name, ok)`` whose ``ok`` is false, else None."""
    for name, ok in checks:
        if not ok:
            return name
    return None


def _config_reason(cfg) -> Optional[str]:
    """Why Megatron's modules do more under ``cfg`` than the loop does, or None."""
    for name in _CONFIG_OFF:
        if getattr(cfg, name, None):
            return f"{name} is set"
    if getattr(cfg, "mlp_chunks_for_training", 1) > 1:
        return "mlp_chunks_for_training is set"
    if getattr(cfg, "cuda_graph_impl", "none") != "none":
        return "CUDA graphs are on"
    return None


def _linear_reason(lin, base, skip_bias_add: bool) -> Optional[str]:
    """None when ``lin`` is Megatron's parallel linear (or ``vision_linear``'s) and its forward is
    one GEMM plus, with ``skip_bias_add`` False, the bias: tensor-parallel size 1, no
    communication, no gradient fusion, an allocated weight. Else what is different."""
    cls = type(lin)
    if not isinstance(lin, base):
        return f"is a {cls.__name__}"
    column = base is ColumnParallelLinear
    return _first_false(
        (
            ("has another forward", _megatrons(cls, "forward", _LINEAR)),
            (
                "has another GEMM",
                _megatrons(cls, "_forward_impl", _LINEAR) or cls._forward_impl is _Bf16x3Mixin._forward_impl,
            ),
            ("adds its bias elsewhere", bool(lin.skip_bias_add) is skip_bias_add),
            ("has no weight of its own", lin._parameters.get("weight") is not None),
            (
                "is split over tensor-parallel ranks",
                (
                    (lin.output_size_per_partition == lin.output_size)
                    if column
                    else (lin.input_size_per_partition == lin.input_size)
                ),
            ),
            ("gathers its output", not (column and lin.gather_output)),
            ("reduces its input gradient", not (column and lin.allreduce_dgrad)),
            ("runs sequence parallel", not lin.sequence_parallel),
            ("is an expert's", not lin.explicit_expert_comm),
            ("fuses its gradient accumulation", not lin.gradient_accumulation_fusion),
            ("re-gathers its weight", getattr(lin, "gtp_remat_size", 1) == 1),
        )
    )


def _layer_parts(layer, links: list):
    """The modules of a plain vision layer (see the module docstring) that the loop reads, or why
    the layer is not one (a str). Where those modules hang is added to ``links`` first, so that a
    layer that is refused is looked at again once one of them is replaced."""
    cls = type(layer)
    methods = (
        "forward",
        "_forward_attention",
        "_forward_pre_mlp_layernorm",
        "_forward_mlp",
        "_forward_post_mlp",
    )
    attn, mlp = layer.self_attention, layer.mlp
    norms = (layer.input_layernorm, layer.pre_mlp_layernorm)
    links += [
        (layer._modules, "input_layernorm", norms[0]),
        (layer._modules, "self_attention", attn),
        (layer._modules, "pre_mlp_layernorm", norms[1]),
        (layer._modules, "mlp", mlp),
    ]
    for owner, names in (
        (attn, ("linear_qkv", "core_attention", "linear_proj")),
        (mlp, ("linear_fc1", "linear_fc2")),
    ):
        links += [(owner._modules, name, owner._modules.get(name)) for name in names]
    reason = (
        _config_reason(layer.config)
        or _config_reason(mlp.config)
        or _first_false(
            (
                ("its forward is not Megatron's", all(_megatrons(cls, name, _LAYER) for name in methods)),
                (
                    "its norms are not torch LayerNorm",
                    all(type(norm) is torch.nn.LayerNorm for norm in norms),
                ),
                (
                    "it has cross attention",
                    type(layer.pre_cross_attn_layernorm) is IdentityOp
                    and type(layer.cross_attention) is IdentityOp
                    and type(layer.cross_attn_bda) is IdentityFuncOp,
                ),
                (
                    "its residuals are not Megatron's bias-dropout-add",
                    layer.self_attn_bda is get_bias_dropout_add and layer.mlp_bda is get_bias_dropout_add,
                ),
                ("it has dropout", layer.hidden_dropout == 0),
                ("it is an MoE layer", not layer.is_moe_layer),
                (
                    "it recomputes activations",
                    not (
                        layer.recompute_input_layernorm
                        or layer.recompute_pre_mlp_layernorm
                        or layer.recompute_mlp
                    ),
                ),
                ("it offloads activations", not (layer.offload_attn_norm or layer.offload_mlp_norm)),
                (
                    "its attention is not the fused vision attention",
                    type(attn).forward is _va.MuseSparkVisionSelfAttention.forward and bool(attn._fused),
                ),
                ("its MLP's forward is not Megatron's", _megatrons(type(mlp), "forward", _MLP)),
                ("its activation is not the exact GELU", mlp.activation_func is F.gelu),
            )
        )
    )
    if reason is not None:
        return reason
    qkv, proj, fc1, fc2 = attn.linear_qkv, attn.linear_proj, mlp.linear_fc1, mlp.linear_fc2
    for name, lin, base, skip in (
        ("linear_qkv", qkv, ColumnParallelLinear, False),
        ("linear_proj", proj, RowParallelLinear, True),
        ("linear_fc1", fc1, ColumnParallelLinear, True),
        ("linear_fc2", fc2, RowParallelLinear, True),
    ):
        reason = _linear_reason(lin, base, skip)
        if reason is not None:
            return f"{name} {reason}"
    x3 = tuple(isinstance(lin, _Bf16x3Mixin) for lin in (qkv, proj, fc1, fc2))
    return (norms[0], qkv, proj, norms[1], fc1, fc2, bool(attn.core_attention.window), x3)


def _fill(plan: _Plan, block) -> Optional[str]:
    """Fill ``plan`` for ``block``; why the loop does not run it (a str), else None."""
    cls = type(block)
    reason = _config_reason(block.config) or _first_false(
        (
            ("the block has no layers", len(block.layers) > 0),
            (
                "the block's forward is not Megatron's",
                _megatrons(cls, "forward", _BLOCK) and _megatrons(cls, "__call__", _BLOCK),
            ),
            ("the block is not on the first pipeline stage", bool(block.pre_process)),
            ("the block has a final norm", block.final_layernorm is None),
            # a function that splits the weight gradient off the backward: the loop's does not
            ("Megatron's linear function is replaced", megatron_linear_replaced() is None),
        )
    )
    if reason is not None:
        return reason
    parts, sizes = [], set()
    for index, layer in enumerate(block.layers):
        found = _layer_parts(layer, plan.links)
        if isinstance(found, str):
            return f"layer {index + 1}: {found}"
        attn = layer.self_attention
        parts.append(found)
        plan.containers += [layer, attn, attn.core_attention, layer.mlp]
        plan.linears += [attn.linear_qkv, attn.linear_proj, layer.mlp.linear_fc1, layer.mlp.linear_fc2]
        sizes.add(
            (
                attn.num_attention_heads_per_partition,
                attn.hidden_size_per_attention_head,
                float(attn.core_attention.scale),
            )
        )
        if plan.window is None and found[6]:
            plan.window = attn
        if plan.frame is None and not found[6]:
            plan.frame = attn
    if len(sizes) != 1:
        return "the layers' attentions differ in heads, head width or scale"
    # a module the loop skips must own no parameter: DDP's pre-hook on it then covers nothing
    if any(p is not None for m in plan.containers for p in m._parameters.values()):
        return "a block, layer, attention or MLP module owns a parameter"
    nh, hd, plan.scale = sizes.pop()
    plan.sizes = (nh, hd)
    plan.layers = parts
    return None


def _not_used(reason: str) -> None:
    logger.warning(
        f"Muse Spark vision tower: the lean layer loop is not used ({reason}); the layers run "
        "Megatron's TransformerBlock"
    )


def _plan(block) -> _Plan:
    plan = _Plan()
    plan.layers, plan.containers, plan.linears = None, [block], []
    plan.window = plan.frame = plan.sizes = plan.scale = plan.told = None
    plan.links = [(block._modules, "layers", block._modules.get("layers"))]
    try:
        plan.links += [(block.layers._modules, name, layer) for name, layer in block.layers._modules.items()]
        reason = _fill(plan, block)
    except AttributeError as exc:  # another Megatron's modules: not the stack the loop stands in for
        reason = f"{type(exc).__name__}: {exc}"
    if reason is not None:
        plan.layers = None
        _not_used(reason)
    return plan


def _hook_reason(plan: _Plan) -> Optional[str]:
    """The hook that the loop would skip (see the module docstring), or None."""
    for name in (
        "_global_forward_pre_hooks",
        "_global_forward_hooks",
        "_global_backward_pre_hooks",
        "_global_backward_hooks",
    ):
        if getattr(_torch_module, name, None):
            return "a global module hook is registered"
    for module in plan.containers:
        if module._forward_hooks or module._backward_hooks or module._backward_pre_hooks:
            return f"a {type(module).__name__} has a forward or backward hook"
        for hook in module._forward_pre_hooks.values():
            owner = getattr(hook, "__module__", None)
            if owner != _DDP:
                return f"a {type(module).__name__} has a forward pre-hook of {owner}"
    for module in plan.linears:
        if module._forward_hooks or module._backward_hooks or module._backward_pre_hooks:
            return f"a {type(module).__name__} has a forward or backward hook"
    return None


def _linear(lin, x, x3: bool, bias_in_function: bool):
    """The output of the parallel linear ``lin`` for ``x`` (``[rows, features]``) with its bias
    added. ``x3``: through ``vision_linear.bf16x3_linear`` (an fp32 input of ``vision_linear``'s
    linears: the bf16x3 GEMM, or the fp32 one for a small input, with one way for the weight
    gradient). ``bias_in_function``: Megatron hands this linear's bias to its linear function,
    which gives it no gradient when the weight is frozen (the other three biases are added
    outside)."""
    if lin._forward_pre_hooks:
        (x,) = run_forward_pre_hooks(lin, (x,))[0]
    params = lin._parameters
    weight, bias = params["weight"], params.get("bias")
    if bias_in_function and bias is not None and bias.requires_grad and not weight.requires_grad:
        bias = bias.detach()
    if x3:
        out = bf16x3_linear(lin, x, weight, bias)
        if out is not None:
            return out
    return _Linear.apply(x, weight, bias)


def lean_stack(block, hidden, rotary_pos_emb, packed_seq_params) -> Optional[torch.Tensor]:
    """The output ``[tokens, hidden]`` of the tower's ``TransformerBlock`` ``block`` for the
    window-ordered patches ``hidden`` (``[tokens, hidden]``), the RoPE angles and
    :class:`~vision_attention.MuseSparkVisionPackedSeqParams` that the block's forward takes; or
    None where the loop does not apply (the caller then runs ``block``)."""
    plan = _PLANS.get(block)
    if plan is None or any(owner.get(name) is not module for owner, name, module in plan.links):
        plan = _PLANS[block] = _plan(block)
    if plan.layers is None or not torch.is_grad_enabled() or hidden.dim() != 2:
        return None
    reason = _hook_reason(plan)
    if reason is not None:
        if reason != plan.told:
            plan.told = reason
            _not_used(reason)
        return None
    # the checks of the attention's own forward, once per kind of layer instead of once per layer
    states = hidden.unsqueeze(1)
    window = frame = None
    if plan.window is not None:
        window = plan.window._fused_plan(states, rotary_pos_emb, packed_seq_params)
        if window is None:
            return None
    if plan.frame is not None:
        frame = plan.frame._fused_plan(states, rotary_pos_emb, packed_seq_params)
        if frame is None:
            return None
    _, cos, sin, kernel_dim = window if window is not None else frame
    nh, hd = plan.sizes
    sizes, scale, width = (nh, hd, kernel_dim), plan.scale, nh * 3 * hd
    backend, kernels = _va._FLASH_BACKEND, _va._FUSED_KERNELS
    attention = _va._FusedSegmentAttention.apply
    fp32 = hidden.dtype == torch.float32
    x = hidden
    for ln1, qkv, proj, ln2, fc1, fc2, is_window, x3 in plan.layers:
        mixed = _linear(qkv, ln1(x), fp32 and x3[0], True)
        if mixed.dim() != 2 or mixed.shape[1] != width:
            raise ValueError(
                f"vision attention: the QKV linear gave {tuple(mixed.shape)}, expected ({x.shape[0]}, {width})"
            )
        if not mixed.is_contiguous():
            mixed = mixed.contiguous()
        seg = window[0] if is_window else frame[0]
        out = attention(mixed, cos, sin, seg, scale, sizes, backend, kernels)
        x = x + _linear(proj, out, fp32 and x3[1], False)
        mid = F.gelu(_linear(fc1, ln2(x), fp32 and x3[2], False))
        x = x + _linear(fc2, mid, fp32 and x3[3], False)
    return x
