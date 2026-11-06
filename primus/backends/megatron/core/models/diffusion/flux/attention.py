# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Portions copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Flux attention mechanisms.

This module implements specialized attention for Flux's MMDiT architecture:
    - JointSelfAttention: Processes concatenated image + text tokens
    - FluxSingleAttention: Processes image tokens only
    - JointSelfAttentionSubmodules: Configuration for joint attention

These implementations follow Megatron-Core's attention patterns with
customizations for diffusion model conditioning.

Reference:
    - MMDiT: "Scaling Rectified Flow Transformers"
    - Megatron-Core: megatron.core.transformer.attention
"""

import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from megatron.core.models.common.embeddings.rotary_pos_embedding import (
    apply_rotary_pos_emb,
)
from megatron.core.transformer.attention import (
    Attention,
    SelfAttention,
    SelfAttentionSubmodules,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor

try:
    from megatron.core.transformer.custom_layers.transformer_engine import SplitAlongDim
except ImportError:
    SplitAlongDim = None

try:  # Primus-Turbo's DiT QK-norm + RoPE op (Triton)
    from primus_turbo.pytorch.ops import dit_qk_norm_rope, dit_qk_norm_rope_cos_sin
except ImportError:  # a Primus-Turbo without it, or no triton
    dit_qk_norm_rope = dit_qk_norm_rope_cos_sin = None


# ---------------------------------------------------------------------------
# QK RMSNorm + RoPE fusions (opt-in; the MXFP6 / MXFP4 Flux recipe's keys)
#
# The mxfp6_ prefix groups these keys with the MXFP6 recipe; mxfp6_fused_qk_rope does not need fp6 and
# works in a bf16 run too.
#
#   mxfp6_fused_qk_rope  the QK norm and the interleaved RoPE as one Triton kernel per direction
#                        (Primus-Turbo's dit_qk_norm_rope), per stream before the joint
#                        concatenation, reading q and k as strided slices of the QKV output; the split
#                        happens inside the op, so its backward writes d(mixed_qkv) directly.
#   mxfp6_fused_qkv      MXFP6 only: the QKV projection, the norm and RoPE as one autograd Function
#                        whose backward packs d(mixed_qkv) in Primus-Turbo's packer prologue instead
#                        of writing it ("auto": fall back with a warning when unusable, "on": raise).
#   mxfp6_strided_v      under mxfp6_fused_qkv, v reaches attention as a strided view of the QKV
#                        output (no copy).
#   mxfp6_joint_qkv      under mxfp6_fused_qkv + mxfp6_strided_v, the joint blocks project both
#                        streams into one buffer: q / k / v come out joint, no torch.cat.
# Every fused path applies the same norm and rotation the unfused path does (rotary_interleaved;
# the norm in fp32 rounded once, where the unfused path rounds after the norm and again after RoPE).
# ---------------------------------------------------------------------------


_QK_ROPE_OFF_WARNED = set()  # reasons already reported


def _can_fuse_qk_norm_rope(attn, *names: str) -> bool:
    """Whether ``mxfp6_fused_qk_rope`` applies to this module: the key is set, triton is there, and
    every QK norm (all four in a joint block) is an RMSNorm with a weight. Decided once, at build time,
    because the getters and the forward have to agree on who applies the norm. When the key is set but
    the fusion cannot apply, warns once per reason."""
    if not getattr(attn.config, "mxfp6_fused_qk_rope", False):
        return False
    reason = ""
    if dit_qk_norm_rope is None:
        reason = "this Primus-Turbo has no dit_qk_norm_rope (primus_turbo.pytorch.ops)"
    else:
        for name in names or ("q_layernorm", "k_layernorm"):
            norm = getattr(attn, name, None)
            if not isinstance(norm, torch.nn.RMSNorm) or norm.weight is None or norm.eps is None:
                reason = f"{name} is {type(norm).__name__}, not a torch.nn.RMSNorm with a weight and an eps"
                break
    if reason:
        if reason not in _QK_ROPE_OFF_WARNED:
            _QK_ROPE_OFF_WARNED.add(reason)
            warnings.warn(f"mxfp6_fused_qk_rope: the QK norm and RoPE stay unfused: {reason}", stacklevel=3)
        return False
    return True


def _slice_rope(rotary_pos_emb, lo: int, hi):
    """Positions [lo, hi) of a (q_pos_emb, k_pos_emb) pair, keeping ``k is q`` when it was (the
    whole-QKV fusions take one table for both)."""
    if rotary_pos_emb is None:
        return None
    q, k = rotary_pos_emb
    q_slice = q[lo:hi]
    return (q_slice, q_slice if k is q else k[lo:hi])


def _apply_qk_norm_rope(attn, query, key, q_norm, k_norm, out_dtype, rotary_pos_emb, packed_seq_params):
    """QK norm then RoPE on separate q and k, unfused (the step's shapes are not the whole-QKV op's: GQA, packed
    sequences, per-stream tables that differ for q and k).

    Callers that enable the fusion get q and k back from the projection *before* the norm, so
    every path out of here applies it."""
    q_pos_emb, k_pos_emb = rotary_pos_emb if rotary_pos_emb is not None else (None, None)
    cu_q = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
    cu_kv = packed_seq_params.cu_seqlens_kv if packed_seq_params is not None else None
    query = q_norm(query).to(out_dtype)
    key = k_norm(key).to(out_dtype)
    if q_pos_emb is not None:
        query = apply_rotary_pos_emb(query, q_pos_emb, config=attn.config, cu_seqlens=cu_q)
        key = apply_rotary_pos_emb(key, k_pos_emb, config=attn.config, cu_seqlens=cu_kv)
    return query, key


def _apply_qkv_norm_rope(attn, mixed_qkv, split_arg_list, q_norm, k_norm, rotary_pos_emb, packed_seq_params):
    """Split the QKV output into q, k, v with the QK norm and RoPE applied (``mxfp6_fused_qk_rope``).

    The whole-QKV op takes the projection output, so its backward writes d(mixed_qkv) at stride 3D
    instead of leaving autograd a concatenation of dq / dk / dv."""
    D = attn.hidden_size_per_attention_head
    q_pos_emb, k_pos_emb = rotary_pos_emb if rotary_pos_emb is not None else (None, None)
    fusable = (
        packed_seq_params is None
        and q_pos_emb is not None
        and mixed_qkv.dim() == 4
        # MHA only: under GQA the q columns are wider than one head and not at 0, D, 2D.
        and mixed_qkv.shape[-1] == 3 * D
        and k_pos_emb is q_pos_emb
        and q_pos_emb.shape[-1] == D
        and q_norm.eps == k_norm.eps
        # The op takes norm weights in the activations' dtype (known at run time: a torch.nn.RMSNorm starts fp32).
        and q_norm.weight.dtype == mixed_qkv.dtype
        and k_norm.weight.dtype == mixed_qkv.dtype
        and mixed_qkv.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 16 <= D <= 256
        and D & (D - 1) == 0
        # One table row per position, or per (position, batch element).
        and q_pos_emb.dim() == 4
        and q_pos_emb.shape[0] == mixed_qkv.shape[0]
        and q_pos_emb.shape[1] in (1, mixed_qkv.shape[1])
    )
    if fusable:
        cos, sin = dit_qk_norm_rope_cos_sin(q_pos_emb, mixed_qkv.dtype)
        # round_normed=False: the norm is rounded once, after the RoPE (the fp32 arithmetic of the unfused
        # kernels this replaced).
        return dit_qk_norm_rope(
            mixed_qkv,
            q_norm.weight,
            k_norm.weight,
            cos,
            sin,
            q_norm.eps,
            layout="sbhd",
            rope="interleaved" if attn.config.rotary_interleaved else "half",
            round_normed=False,
        )
    query, key, value = torch.split(mixed_qkv, split_arg_list, dim=3)
    query = query.reshape(query.size(0), query.size(1), -1, D)
    query, key = _apply_qk_norm_rope(
        attn, query, key, q_norm, k_norm, value.dtype, rotary_pos_emb, packed_seq_params
    )
    return query, key, value


def fused_qkv_unusable_reason(attn, linear, q_norm, k_norm) -> str:
    """Why ``mxfp6_fused_qkv`` cannot be used for this module, or ``""`` if it can. Checked at build
    time; every branch is a path the fused Function does not reproduce."""
    if getattr(attn.config, "mxfp6_fused_qkv", "off") == "off":
        return "mxfp6_fused_qkv is off"
    try:
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local import (
            MXFP6ColumnParallelLinear,
        )
        from primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions import (
            QKV_PROLOGUE_HEAD_DIM,
            qkv_prologue_unavailable_reason,
        )
    except ImportError as exc:
        return f"the MXFP6 layers are unavailable ({exc})"
    reason = qkv_prologue_unavailable_reason()
    if reason:
        return reason
    if not isinstance(linear, MXFP6ColumnParallelLinear):
        return f"linear_qkv is {type(linear).__name__}, not an MXFP6 column-parallel linear"
    if linear.skip_bias_add:
        return "linear_qkv adds its bias outside the GEMM, so the norm's input is not its output"
    for name, norm in (("q", q_norm), ("k", k_norm)):
        if not isinstance(norm, torch.nn.RMSNorm) or norm.weight is None or norm.eps is None:
            return f"the {name} norm is not an RMSNorm with a weight and an eps"
    if q_norm.eps != k_norm.eps:
        return "the fused op carries one epsilon for both norms"
    # The prologue pairs elements 2i and 2i + 1; nothing in the operands shows the convention.
    if not attn.config.rotary_interleaved:
        return "the prologue implements interleaved rotary only, and rotary_interleaved is False"
    d = attn.hidden_size_per_attention_head
    if d != QKV_PROLOGUE_HEAD_DIM:
        return f"the prologue's tile width is head_dim, which must be {QKV_PROLOGUE_HEAD_DIM}, got {d}"
    heads = attn.num_attention_heads_per_partition
    if heads % 2:
        return f"the prologue needs an even head count, got {heads}"
    if attn.num_query_groups_per_partition != heads:
        return "GQA puts the q / k / v slices off the prologue's stride-3D geometry"
    return ""


def joint_qkv_unusable_reason(attn) -> str:
    """Why the joint blocks' streams cannot share one QKV Function (``mxfp6_joint_qkv``), or ``""``.

    The joint Function carries one norm epsilon for all four QK norms; ``fused_qkv_unusable_reason``
    already requires q and k of each stream to agree."""
    if attn.q_layernorm.eps != attn.added_q_layernorm.eps:
        return "the two streams' QK norms have different epsilons, and the joint Function carries one"
    return ""


def _init_fused_qkv_mxfp6(attn, reason: str) -> None:
    """Set ``attn._fused_qkv_mxfp6`` from a reason string, honouring ``mxfp6_fused_qkv``."""
    mode = getattr(attn.config, "mxfp6_fused_qkv", "off")
    attn._fused_qkv_mxfp6 = reason == ""
    attn._mxfp6_strided_v = bool(getattr(attn.config, "mxfp6_strided_v", False))
    attn._mxfp6_joint_qkv = bool(getattr(attn.config, "mxfp6_joint_qkv", False))
    if reason and mode == "on":
        raise RuntimeError(f"mxfp6_fused_qkv='on' but the fused QKV path is unusable: {reason}")
    if reason and mode == "auto":
        warnings.warn(f"mxfp6_fused_qkv: falling back to the unfused QKV path: {reason}", stacklevel=3)


def _fused_qkv_rope_ok(attn, hidden_states, q_norm, k_norm, rotary_pos_emb, packed_seq_params) -> bool:
    """Whether this step's tensors suit the fused QKV Function (the runtime half of the check).

    The norm weights must have the activations' dtype -- only knowable at run time (a
    ``torch.nn.RMSNorm`` starts fp32 and ``Float16Module`` casts it later) -- and the RoPE table one
    row per (position, batch): the prologue indexes it by packer row."""
    if rotary_pos_emb is None or packed_seq_params is not None:
        return False
    if q_norm.weight.dtype != hidden_states.dtype or k_norm.weight.dtype != hidden_states.dtype:
        return False
    q_pos_emb, k_pos_emb = rotary_pos_emb
    return (
        q_pos_emb is not None
        and k_pos_emb is q_pos_emb
        and q_pos_emb.shape[-1] == attn.hidden_size_per_attention_head
        and hidden_states.dim() == 3
        and q_pos_emb.shape[0] == hidden_states.shape[0]
        and q_pos_emb.shape[1] == hidden_states.shape[1]
    )


@dataclass
class JointSelfAttentionSubmodules:
    """
    Submodules configuration for Joint Self-Attention layer.

    Joint attention processes both image and text tokens together (MMDiT architecture).
    It requires separate QKV projections for image and text (context) streams.

    Attributes:
        linear_qkv: QKV projection for main stream (image tokens)
        added_linear_qkv: QKV projection for added stream (text/context tokens)
        core_attention: Core attention computation module
        linear_proj: Output projection for main stream
        q_layernorm: Optional layer norm for queries (main stream)
        k_layernorm: Optional layer norm for keys (main stream)
        added_q_layernorm: Optional layer norm for queries (added stream)
        added_k_layernorm: Optional layer norm for keys (added stream)

    Note:
        Flux uses RMSNorm for Q/K normalization to improve training stability.

    Reference:
        - Paper: "Scaling Rectified Flow Transformers"
    """

    linear_qkv: Union[ModuleSpec, type] = None
    added_linear_qkv: Union[ModuleSpec, type] = None
    core_attention: Union[ModuleSpec, type] = None
    linear_proj: Union[ModuleSpec, type] = None
    q_layernorm: Union[ModuleSpec, type] = None
    k_layernorm: Union[ModuleSpec, type] = None
    added_q_layernorm: Union[ModuleSpec, type] = None
    added_k_layernorm: Union[ModuleSpec, type] = None


class JointSelfAttention(Attention):
    """
    Joint Self-Attention for MMDiT (Multimodal Diffusion Transformer).

    Processes two token streams jointly -- main (image) and added (text) --
    by projecting each through separate QKV layers, concatenating, computing
    joint attention, then splitting back. This enables cross-modal interaction
    in Flux's "double blocks".

    Args:
        config: Transformer configuration
        submodules: JointSelfAttentionSubmodules with layer specifications
        layer_number: Layer index in the model
        attn_mask_type: Type of attention mask (default: padding)
        context_pre_only: If True, only compute Q/K/V for context (default: False)

    Input/Output:
        hidden_states [seq_main, B, H] + additional_hidden_states [seq_added, B, H]
        -> (main_output, added_output) with same shapes

    Reference:
        - "Scaling Rectified Flow Transformers"
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: JointSelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType = AttnMaskType.padding,
        context_pre_only: bool = False,
        **kwargs,
    ):
        # Use RMSNorm for Q/K normalization (improves stability)
        config.normalization = "RMSNorm"

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type="self",
            **kwargs,
        )

        # QKV projection for main stream (image tokens)
        self.linear_qkv = build_module(
            submodules.linear_qkv,
            self.config.hidden_size,
            self.query_projection_size + 2 * self.kv_projection_size,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.config.add_bias_linear or self.config.add_qkv_bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="qkv",
        )

        # QKV projection for added stream (text tokens)
        if submodules.added_linear_qkv is not None:
            self.added_linear_qkv = build_module(
                submodules.added_linear_qkv,
                self.config.hidden_size,
                self.query_projection_size + 2 * self.kv_projection_size,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=self.config.add_qkv_bias,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name="qkv",
            )

        # Output projection for added stream (text tokens)
        if not context_pre_only:
            self.added_linear_proj = build_module(
                submodules.linear_proj,
                self.query_projection_size,
                self.config.hidden_size,
                config=self.config,
                init_method=self.config.output_layer_init_method,
                bias=self.config.add_bias_linear,
                input_is_parallel=True,
                skip_bias_add=True,
                is_expert=False,
                tp_comm_buffer_name="proj",
            )

        if (
            not context_pre_only
            and getattr(self.config, "use_dual_fp8_output_projection", False)
            and hasattr(self.linear_proj, "_fp8_config")
        ):
            from primus_turbo.pytorch.core.low_precision import ScalingGranularity

            if self.linear_proj._fp8_config.granularity == ScalingGranularity.TENSORWISE:
                from primus_turbo.pytorch.core.backend import BackendType

                from primus.backends.megatron.core.extensions.primus_turbo_float8_local import (
                    DualFP8LinearTensorwiseFunction,
                    _get_fp8_dtype,
                )

                self._dual_fp8_fn = DualFP8LinearTensorwiseFunction
                cfg = self.linear_proj._fp8_config
                self._dual_fp8_fwd_dtype = _get_fp8_dtype(cfg.format, is_fwd=True)
                self._dual_fp8_bwd_dtype = _get_fp8_dtype(cfg.format, is_fwd=False)
                self._dual_fp8_gran_value = ScalingGranularity.TENSORWISE.value
                self._dual_fp8_backend_value = BackendType.HIPBLASLT.value

        # Optional Q/K layer normalization for main stream
        if submodules.q_layernorm is not None:
            self.q_layernorm = build_module(
                submodules.q_layernorm,
                hidden_size=self.hidden_size_per_attention_head,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.q_layernorm = None

        if submodules.k_layernorm is not None:
            self.k_layernorm = build_module(
                submodules.k_layernorm,
                hidden_size=self.hidden_size_per_attention_head,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.k_layernorm = None

        # Optional Q/K layer normalization for added stream
        if submodules.added_q_layernorm is not None:
            self.added_q_layernorm = build_module(
                submodules.added_q_layernorm,
                hidden_size=self.hidden_size_per_attention_head,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.added_q_layernorm = None

        if submodules.added_k_layernorm is not None:
            self.added_k_layernorm = build_module(
                submodules.added_k_layernorm,
                hidden_size=self.hidden_size_per_attention_head,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.added_k_layernorm = None

        # QK norm + RoPE fusions (module docstring of the fusions above). Both streams qualify
        # together or neither: the two getters and the concatenation are one dataflow.
        self._fused_qk_rope = _can_fuse_qk_norm_rope(
            self, "q_layernorm", "k_layernorm", "added_q_layernorm", "added_k_layernorm"
        )
        reasons = [
            fused_qkv_unusable_reason(self, self.linear_qkv, self.q_layernorm, self.k_layernorm),
            fused_qkv_unusable_reason(
                self, getattr(self, "added_linear_qkv", None), self.added_q_layernorm, self.added_k_layernorm
            ),
        ]
        _init_fused_qkv_mxfp6(self, next((r for r in reasons if r), ""))
        if self._mxfp6_joint_qkv and self._fused_qkv_mxfp6:
            joint_reason = joint_qkv_unusable_reason(self)
            if joint_reason:
                warnings.warn(
                    f"mxfp6_joint_qkv: the streams project separately: {joint_reason}", stacklevel=2
                )
                self._mxfp6_joint_qkv = False

        # mxfp6_joint_proj: both out-projections as one MXFP6 Function sharing dO. An explicit request, so modules
        # it cannot pair raise here; a block without the text stream's out-projection has nothing to pair.
        self._mxfp6_joint_proj = (
            bool(getattr(self.config, "mxfp6_joint_proj", False)) and not context_pre_only
        )
        if self._mxfp6_joint_proj:
            from primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions import (
                joint_proj_unusable_reason,
            )

            reason = joint_proj_unusable_reason(self.linear_proj, self.added_linear_proj)
            if reason:
                raise ValueError(f"mxfp6_joint_proj is set but this joint block cannot use it: {reason}")

    def _split_qkv(self, mixed_qkv: Tensor, split: bool = True):
        """
        Split mixed QKV tensor into separate Q, K, V tensors.

        Args:
            mixed_qkv: Combined QKV tensor [seq, batch, hidden]
            split: When False, stop after the reshape and return ``(mixed_qkv, split_arg_list)``
                (``mxfp6_fused_qk_rope``: the fused op splits, so its backward writes d(mixed_qkv)).

        Returns:
            Tuple of (query, key, value) tensors
        """
        # Reshape: [sq, b, hp] --> [sq, b, ng, (np/ng + 2) * hn]
        new_tensor_shape = mixed_qkv.size()[:-1] + (
            self.num_query_groups_per_partition,
            (
                (self.num_attention_heads_per_partition // self.num_query_groups_per_partition + 2)
                * self.hidden_size_per_attention_head
            ),
        )
        mixed_qkv = mixed_qkv.view(*new_tensor_shape)

        # Define split sizes for Q, K, V
        split_arg_list = [
            (
                self.num_attention_heads_per_partition
                // self.num_query_groups_per_partition
                * self.hidden_size_per_attention_head
            ),
            self.hidden_size_per_attention_head,
            self.hidden_size_per_attention_head,
        ]
        if not split:
            return mixed_qkv, split_arg_list

        # Split tensor
        if SplitAlongDim is not None:
            # Use Transformer Engine's optimized split if available
            (query, key, value) = SplitAlongDim(mixed_qkv, 3, split_arg_list)
        else:
            # Fallback to PyTorch split
            (query, key, value) = torch.split(mixed_qkv, split_arg_list, dim=3)

        # Reshape query: [sq, b, ng, np/ng * hn] -> [sq, b, np, hn]
        query = query.reshape(query.size(0), query.size(1), -1, self.hidden_size_per_attention_head)

        return query, key, value

    def get_query_key_value_tensors(
        self, hidden_states: Tensor, key_value_states: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Derive Q, K, V tensors from main stream hidden states.

        Args:
            hidden_states: Main stream tokens [seq, batch, hidden]
            key_value_states: Not used for self-attention

        Returns:
            Tuple of (query, key, value) tensors
        """
        # Project to QKV: [sq, b, h] --> [sq, b, ng * (np/ng + 2) * hn)]
        mixed_qkv, _ = self.linear_qkv(hidden_states)
        if self._fused_qk_rope:  # the fused op splits and normalizes; see forward
            return self._split_qkv(mixed_qkv, split=False)

        # Split into Q, K, V
        query, key, value = self._split_qkv(mixed_qkv)

        # Apply optional Q/K normalization
        if self.q_layernorm is not None:
            query = self.q_layernorm(query)

        if self.k_layernorm is not None:
            key = self.k_layernorm(key)

        return query, key, value

    def get_added_query_key_value_tensors(
        self, added_hidden_states: Tensor, key_value_states: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Derive Q, K, V tensors from added stream (text) hidden states.

        Args:
            added_hidden_states: Added stream tokens [seq, batch, hidden]
            key_value_states: Not used for self-attention

        Returns:
            Tuple of (query, key, value) tensors
        """
        # Project to QKV
        mixed_qkv, _ = self.added_linear_qkv(added_hidden_states)
        if self._fused_qk_rope:  # as in get_query_key_value_tensors
            return self._split_qkv(mixed_qkv, split=False)

        # Split into Q, K, V
        query, key, value = self._split_qkv(mixed_qkv)

        # Apply optional Q/K normalization
        if self.added_q_layernorm is not None:
            query = self.added_q_layernorm(query)

        if self.added_k_layernorm is not None:
            key = self.added_k_layernorm(key)

        return query, key, value

    def _joint_qkv(
        self, hidden_states, additional_hidden_states, rotary_pos_emb, inference_params, packed_seq_params
    ):
        """q, k, v over the joint sequence ``[added; main]``, and whether RoPE is already applied.

        Unfused: both getters, then the concatenation. ``mxfp6_fused_qk_rope``: the norm and RoPE per
        stream on its slice of the table (RoPE is positionwise), then the concatenation.
        ``mxfp6_fused_qkv``: the MXFP6 Function per stream, or with ``mxfp6_joint_qkv`` one Function for
        both streams that emits q / k / v joint (no concatenation)."""
        n_added = additional_hidden_states.shape[0]
        # Splitting the table per stream needs it laid out over the joint sequence, with nothing
        # downstream re-indexing it.
        per_stream_rope = (
            inference_params is None
            and packed_seq_params is None
            and rotary_pos_emb is not None
            and rotary_pos_emb[0].shape[0] == n_added + hidden_states.shape[0]
        )
        added_rope = _slice_rope(rotary_pos_emb, 0, n_added) if per_stream_rope else None
        main_rope = _slice_rope(rotary_pos_emb, n_added, None) if per_stream_rope else None

        # Both streams or neither.
        use_mxfp6 = (
            self._fused_qkv_mxfp6
            and _fused_qkv_rope_ok(
                self,
                additional_hidden_states,
                self.added_q_layernorm,
                self.added_k_layernorm,
                added_rope,
                packed_seq_params,
            )
            and _fused_qkv_rope_ok(
                self, hidden_states, self.q_layernorm, self.k_layernorm, main_rope, packed_seq_params
            )
        )
        if use_mxfp6:
            from primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions import (
                joint_qkv_pair_ok,
                mxfp6_joint_qkv_norm_rope,
                mxfp6_qkv_norm_rope,
            )

            if self._mxfp6_joint_qkv and joint_qkv_pair_ok(
                self.added_linear_qkv, self.linear_qkv, additional_hidden_states, hidden_states
            ):
                query, key, value = mxfp6_joint_qkv_norm_rope(
                    self.added_linear_qkv,
                    self.linear_qkv,
                    additional_hidden_states,
                    hidden_states,
                    (self.added_q_layernorm, self.added_k_layernorm),
                    (self.q_layernorm, self.k_layernorm),
                    rotary_pos_emb[0],
                )
                return query, key, value, True
            added_query, added_key, added_value = mxfp6_qkv_norm_rope(
                self.added_linear_qkv,
                additional_hidden_states,
                self.added_q_layernorm,
                self.added_k_layernorm,
                added_rope[0],
                self._mxfp6_strided_v,
            )
            query, key, value = mxfp6_qkv_norm_rope(
                self.linear_qkv,
                hidden_states,
                self.q_layernorm,
                self.k_layernorm,
                main_rope[0],
                self._mxfp6_strided_v,
            )
            fused_rope_applied = True
        elif self._fused_qk_rope:
            (main_qkv, main_split) = self.get_query_key_value_tensors(hidden_states)
            (added_qkv, added_split) = self.get_added_query_key_value_tensors(additional_hidden_states)
            added_query, added_key, added_value = _apply_qkv_norm_rope(
                self,
                added_qkv,
                added_split,
                self.added_q_layernorm,
                self.added_k_layernorm,
                added_rope,
                packed_seq_params,
            )
            query, key, value = _apply_qkv_norm_rope(
                self, main_qkv, main_split, self.q_layernorm, self.k_layernorm, main_rope, packed_seq_params
            )
            # Without a per-stream table the helpers applied the norm only; RoPE follows the cat.
            fused_rope_applied = per_stream_rope
        else:
            query, key, value = self.get_query_key_value_tensors(hidden_states)
            added_query, added_key, added_value = self.get_added_query_key_value_tensors(
                additional_hidden_states
            )
            fused_rope_applied = False

        # Concatenate streams: [added; main]
        query = torch.cat([added_query, query], dim=0)
        key = torch.cat([added_key, key], dim=0)
        value = torch.cat([added_value, value], dim=0)
        return query, key, value, fused_rope_applied

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor],
        key_value_states: Optional[Tensor] = None,
        inference_params=None,
        rotary_pos_emb=None,
        packed_seq_params=None,
        additional_hidden_states: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass: Joint attention over image and text tokens.

        Args:
            hidden_states: Main stream (image) tokens [seq_main, batch, hidden]
            attention_mask: Attention mask
            key_value_states: Not used for self-attention
            inference_params: Parameters for inference (e.g., KV cache)
            rotary_pos_emb: RoPE position embeddings
            packed_seq_params: Parameters for packed sequences
            additional_hidden_states: Added stream (text) tokens [seq_added, batch, hidden]

        Returns:
            Tuple of (main_output, added_output):
                - main_output: Processed main stream [seq_main, batch, hidden]
                - added_output: Processed added stream [seq_added, batch, hidden]
        """
        # Ensure rotary_pos_emb is a tuple for Q and K
        if rotary_pos_emb is not None and not isinstance(rotary_pos_emb, tuple):
            rotary_pos_emb = (rotary_pos_emb,) * 2

        query, key, value, fused_rope_applied = self._joint_qkv(
            hidden_states, additional_hidden_states, rotary_pos_emb, inference_params, packed_seq_params
        )

        # Adjust for inference (KV caching, etc.)
        query, key, value, rotary_pos_emb, attn_mask_type, *_ = self._adjust_key_value_for_inference(
            inference_params, query, key, value, rotary_pos_emb
        )

        # Handle packed sequences
        if packed_seq_params is not None:
            query = query.squeeze(1)
            key = key.squeeze(1)
            value = value.squeeze(1)

        # Apply RoPE position embeddings
        if rotary_pos_emb is not None and not fused_rope_applied:
            q_pos_emb, k_pos_emb = rotary_pos_emb

            cu_seqlens_q = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
            cu_seqlens_kv = packed_seq_params.cu_seqlens_kv if packed_seq_params is not None else None

            query = apply_rotary_pos_emb(query, q_pos_emb, config=self.config, cu_seqlens=cu_seqlens_q)
            key = apply_rotary_pos_emb(key, k_pos_emb, config=self.config, cu_seqlens=cu_seqlens_kv)

        # Core attention computation
        if self.checkpoint_core_attention and self.training:
            core_attn_out = self._checkpointed_attention_forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                packed_seq_params=packed_seq_params,
            )
        else:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                packed_seq_params=packed_seq_params,
            )

        # Handle packed sequences output
        if packed_seq_params is not None:
            # Reshape: (t, np, hn) -> (t, b=1, h=np*hn)
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        # Split output back into added and main streams
        encoder_attention_output = core_attn_out[: additional_hidden_states.shape[0], :, :]
        attention_output = core_attn_out[additional_hidden_states.shape[0] :, :, :]

        # Project outputs
        if hasattr(self, "_dual_fp8_fn"):
            from primus.backends.megatron.core.extensions.primus_turbo_float8_local import (
                _extract_fp8_weight,
            )

            w_fp8_a, w_scale_a = _extract_fp8_weight(
                self.linear_proj.weight,
                self._dual_fp8_fwd_dtype,
            )
            w_fp8_b, w_scale_b = _extract_fp8_weight(
                self.added_linear_proj.weight,
                self._dual_fp8_fwd_dtype,
            )
            result = self._dual_fp8_fn.apply(
                attention_output,
                self.linear_proj.weight,
                w_fp8_a,
                w_scale_a,
                encoder_attention_output,
                self.added_linear_proj.weight,
                w_fp8_b,
                w_scale_b,
                self._dual_fp8_fwd_dtype,
                self._dual_fp8_bwd_dtype,
                self._dual_fp8_gran_value,
                self._dual_fp8_backend_value,
            )
            output, encoder_output = result[0], result[1]
            if self.linear_proj.bias is not None:
                output = output + self.linear_proj.bias
            if self.added_linear_proj.bias is not None:
                encoder_output = encoder_output + self.added_linear_proj.bias
        else:
            pair = None
            if self._mxfp6_joint_proj and packed_seq_params is None:
                from primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions import (
                    mxfp6_joint_proj,
                )

                # One Function for both out-projections, so their dgrads land in one dO instead of being
                # reassembled by autograd. None when this call is ineligible.
                pair = mxfp6_joint_proj(
                    self.linear_proj, self.added_linear_proj, core_attn_out, additional_hidden_states.shape[0]
                )
            if pair is not None:
                output, encoder_output = pair
                bias, encoder_bias = self.linear_proj.bias, self.added_linear_proj.bias
            else:
                output, bias = self.linear_proj(attention_output)
                encoder_output, encoder_bias = self.added_linear_proj(encoder_attention_output)
            output = output + bias
            encoder_output = encoder_output + encoder_bias

        return output, encoder_output


class FluxSingleAttention(SelfAttention):
    """
    Single-stream Self-Attention for Flux (image tokens only).

    Standard self-attention without cross-modal interaction. Used in Flux's
    "single blocks" after the joint MMDiT blocks.

    Args:
        config: Transformer configuration
        submodules: SelfAttentionSubmodules with layer specifications
        layer_number: Layer index in the model
        attn_mask_type: Type of attention mask (default: padding)
        cp_comm_type: Communication type for context parallelism
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: SelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType = AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        **kwargs,
    ):
        # Use RMSNorm for Q/K normalization
        config.normalization = "RMSNorm"

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            cp_comm_type=cp_comm_type,
            **kwargs,
        )

        # The original Flux proj_out (Diffusers) / linear2 (TorchTitan) is a single fused
        # projection with one bias. Megatron splits it into linear_proj + linear_fc2, so the
        # bias only needs to be on one path (linear_fc2) to preserve mathematical equivalence.
        self.linear_proj = build_module(
            submodules.linear_proj,
            self.query_projection_size,
            self.config.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name="proj",
        )

        # QK norm + RoPE fusions; decided once, so the getter and the forward agree on who
        # applies the norm.
        self._fused_qk_rope = _can_fuse_qk_norm_rope(self)
        _init_fused_qkv_mxfp6(
            self, fused_qkv_unusable_reason(self, self.linear_qkv, self.q_layernorm, self.k_layernorm)
        )

    def get_query_key_value_tensors(self, *args, **kwargs):
        """Megatron's getter; under ``mxfp6_fused_qk_rope`` it stops before the split and the norm
        (``(mixed_qkv, split_arg_list)``) and the forward finishes the job."""
        if self._fused_qk_rope:
            return super().get_query_key_value_tensors(*args, split_qkv=False, **kwargs)
        return super().get_query_key_value_tensors(*args, **kwargs)

    def _single_qkv(
        self, hidden_states, key_value_states, rotary_pos_emb, inference_params, packed_seq_params
    ):
        """q, k, v and whether RoPE is already applied (the fusions above)."""
        # KV caching and packed sequences re-index q and k later, so they keep the original order
        # and get no rotation folded in here.
        rope_here = inference_params is None and packed_seq_params is None
        if self._fused_qkv_mxfp6 and _fused_qkv_rope_ok(
            self,
            hidden_states,
            self.q_layernorm,
            self.k_layernorm,
            rotary_pos_emb if rope_here else None,
            packed_seq_params,
        ):
            from primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions import (
                mxfp6_qkv_norm_rope,
            )

            query, key, value = mxfp6_qkv_norm_rope(
                self.linear_qkv,
                hidden_states,
                self.q_layernorm,
                self.k_layernorm,
                rotary_pos_emb[0],
                self._mxfp6_strided_v,
            )
            return query, key, value, True
        qkv = self.get_query_key_value_tensors(hidden_states, key_value_states)
        if self._fused_qk_rope:
            mixed_qkv, split_arg_list = qkv
            query, key, value = _apply_qkv_norm_rope(
                self,
                mixed_qkv,
                split_arg_list,
                self.q_layernorm,
                self.k_layernorm,
                rotary_pos_emb if rope_here else None,
                packed_seq_params,
            )
            return query, key, value, rope_here
        query, key, value = qkv
        return query, key, value, False

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor],
        key_value_states: Optional[Tensor] = None,
        inference_params=None,
        rotary_pos_emb=None,
        packed_seq_params=None,
        skip_output_proj: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Forward pass: Self-attention on image tokens.

        Args:
            hidden_states: Image tokens [seq, batch, hidden]
            attention_mask: Attention mask
            key_value_states: Not used for self-attention
            inference_params: Parameters for inference (e.g., KV cache)
            rotary_pos_emb: RoPE position embeddings
            packed_seq_params: Parameters for packed sequences
            skip_output_proj: return the attention output before ``linear_proj`` (the caller projects it,
                e.g. fused with the MLP under ``mxfp6_shared_grad_pack``)

        Returns:
            Tuple of (output, bias):
                - output: Projected attention output [seq, batch, hidden]
                - bias: Projection bias (None when linear_proj has bias=False)
            or with ``skip_output_proj`` the unprojected attention output [seq, batch, hidden].
        """
        # Ensure rotary_pos_emb is a tuple for Q and K
        if rotary_pos_emb is not None and not isinstance(rotary_pos_emb, tuple):
            rotary_pos_emb = (rotary_pos_emb,) * 2

        # Get Q, K, V
        query, key, value, fused_rope_applied = self._single_qkv(
            hidden_states, key_value_states, rotary_pos_emb, inference_params, packed_seq_params
        )

        # Adjust for inference
        query, key, value, rotary_pos_emb, attn_mask_type, *_ = self._adjust_key_value_for_inference(
            inference_params, query, key, value, rotary_pos_emb
        )

        # Handle packed sequences
        if packed_seq_params is not None:
            query = query.squeeze(1)
            key = key.squeeze(1)
            value = value.squeeze(1)

        # Apply RoPE position embeddings
        if rotary_pos_emb is not None and not fused_rope_applied:
            q_pos_emb, k_pos_emb = rotary_pos_emb

            cu_seqlens_q = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
            cu_seqlens_kv = packed_seq_params.cu_seqlens_kv if packed_seq_params is not None else None

            query = apply_rotary_pos_emb(query, q_pos_emb, config=self.config, cu_seqlens=cu_seqlens_q)
            key = apply_rotary_pos_emb(key, k_pos_emb, config=self.config, cu_seqlens=cu_seqlens_kv)

        # Core attention computation
        if self.checkpoint_core_attention and self.training:
            core_attn_out = self._checkpointed_attention_forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                packed_seq_params=packed_seq_params,
            )
        else:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                packed_seq_params=packed_seq_params,
            )

        # Handle packed sequences output
        if packed_seq_params is not None:
            # Reshape: (t, np, hn) -> (t, b=1, h=np*hn)
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        if skip_output_proj:
            return core_attn_out

        # Project output (return both output and bias for skip_bias_add pattern)
        output, bias = self.linear_proj(core_attn_out)

        return output, bias
