###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4 gated delta net (HF ``Qwen4MoeTextGatedDeltaNet``) on packed THD sequences.

Heads are sharded over TP. ``in_proj`` is one column-parallel GEMM whose per-rank output is
``[q_r | k_r | v_r | z_r | b_r | a_r]`` (rank ``r``'s slice of each HF projection, heads
contiguous), so one SP all-gather feeds all six. ``conv1d`` holds the matching
``[q_r | k_r | v_r]`` channels. ``out_proj`` is row-parallel.

Differences from ``hybrid/gated_delta_net.py``: packed ``cu_seqlens`` (the RL batch is always
packed), the output gate activation is ``linear_output_gate_type`` (sigmoid for Qwen4), and the
gated norm is fla's ``FusedRMSNormGated`` (plain ``weight``, not zero-centred).

Context parallelism: fla's state-passing CP over this rank's contiguous all-gather shard (see
``context_parallel.py``), built from the global ``cu_seqlens``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core import tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
from torch import Tensor

from primus.backends.megatron.core.transformer.glm5_next.fp32_params import KeepFp32ParamsMixin
from primus.backends.megatron.core.transformer.qwen4_moe.context_parallel import (
    check_contiguous_shard,
    cp_state,
)

__all__ = ["Qwen4GatedDeltaNet", "gdn_decay", "head_shared_weight"]


def gdn_decay(A_log: Tensor, dt_bias: Tensor, alpha: Tensor) -> Tensor:
    """fp32 log-decay ``g = -exp(A_log) * softplus(alpha + dt_bias)``.

    SGLang holds dt_bias in bf16 (A_log stays fp32), so the rollout gates with the bf16-rounded
    value of the fp32 master. The rounding is straight-through: the master's fp32 gradient is
    not rounded to bf16 on the way back.
    """
    dt_bias = dt_bias.float()
    dt_bias = dt_bias + (dt_bias.to(torch.bfloat16).float() - dt_bias).detach()
    return -A_log.float().exp() * F.softplus(alpha.float() + dt_bias)


def head_shared_weight(weight: Tensor, tp_group) -> Tensor:
    """A weight shared by all heads while heads are TP-sharded: identity forward, gradient
    summed over TP backward, so every rank holds the full-model gradient."""
    if tp_group is None or tp_group.size() == 1 or not weight.requires_grad:
        return weight
    return tensor_parallel.copy_to_tensor_model_parallel_region(weight, group=tp_group)


class Qwen4GatedDeltaNet(KeepFp32ParamsMixin, MegatronModule):
    # HF ``mamba_ssm_dtype: float32``. SGLang keeps A_log in fp32 but dt_bias in bf16.
    _fp32_param_names = ("A_log", "dt_bias")

    def __init__(self, config, layer_number: int, tp_group=None) -> None:
        super().__init__(config=config)
        from fla.modules import FusedRMSNormGated, ShortConvolution
        from fla.modules.fused_norm_gate import rms_norm_gated
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        self._chunk_gated_delta_rule = chunk_gated_delta_rule
        self._rms_norm_gated = rms_norm_gated
        self.layer_number = layer_number
        self.tp_group = tp_group
        self.tp_size = tp_group.size() if tp_group is not None else 1
        self.sp = bool(config.sequence_parallel)

        self.head_k_dim = int(config.linear_key_head_dim)
        self.head_v_dim = int(config.linear_value_head_dim)
        nk, nv = int(config.linear_num_key_heads), int(config.linear_num_value_heads)
        if nk % self.tp_size or nv % self.tp_size:
            raise ValueError(f"GDN heads ({nk} key, {nv} value) must divide TP={self.tp_size}")
        self.nk_local, self.nv_local = nk // self.tp_size, nv // self.tp_size
        self.key_dim_local = self.nk_local * self.head_k_dim
        self.value_dim_local = self.nv_local * self.head_v_dim
        self.conv_dim_local = 2 * self.key_dim_local + self.value_dim_local
        self.split_sizes = [
            self.key_dim_local,
            self.key_dim_local,
            self.value_dim_local,
            self.value_dim_local,
            self.nv_local,
            self.nv_local,
        ]
        in_proj_dim = (2 * nk * self.head_k_dim + 2 * nv * self.head_v_dim + 2 * nv)

        self.in_proj = tensor_parallel.ColumnParallelLinear(
            config.hidden_size,
            in_proj_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=True,
            tp_group=tp_group,
        )
        device = torch.cuda.current_device()
        self.conv1d = ShortConvolution(
            hidden_size=self.conv_dim_local,
            kernel_size=int(config.linear_conv_kernel_dim),
            bias=False,
            activation="silu",
            device=device,
            dtype=config.params_dtype,
        )
        self.dt_bias = torch.nn.Parameter(torch.ones(self.nv_local, dtype=torch.float32, device=device))
        self.A_log = torch.nn.Parameter(
            torch.log(torch.empty(self.nv_local, dtype=torch.float32, device=device).uniform_(0.01, 16))
        )
        for p in (self.conv1d.weight, self.dt_bias, self.A_log):
            tensor_parallel.set_tensor_model_parallel_attributes(p, is_parallel=True, dim=0, stride=1)
        self.norm = FusedRMSNormGated(
            self.head_v_dim,
            eps=float(config.layernorm_epsilon),
            activation=config.linear_output_gate_type,
            device=device,
            dtype=config.params_dtype,
        )
        self.out_proj = tensor_parallel.RowParallelLinear(
            nv * self.head_v_dim,
            config.hidden_size,
            config=config,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            tp_group=tp_group,
        )
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)

    def _cp_context(self, cu_seqlens: Optional[Tensor], local_len: int, packed_seq_params):
        cp_size, _, cp_group = cp_state()
        if cp_size == 1:
            return None
        host = getattr(packed_seq_params, "cu_seqlens_host", None)
        check_contiguous_shard(cu_seqlens, local_len, cp_size, host)
        from fla.ops.cp import build_cp_context

        kwargs = {"cu_seqlens_cpu": torch.as_tensor(host, dtype=torch.int64)} if host is not None else {}
        return build_cp_context(
            cu_seqlens=cu_seqlens.to(dtype=torch.int32),
            group=cp_group,
            conv1d_kernel_size=self.conv_kernel_size,
            **kwargs,
        )

    def forward(self, hidden_states: Tensor, packed_seq_params: Optional[PackedSeqParams] = None) -> Tensor:
        """``hidden_states`` ``[s(/tp), 1, h]`` packed -> ``[s(/tp), 1, h]``."""
        proj, _ = self.in_proj(hidden_states)  # [s, b, in_proj_local]
        s, b = proj.shape[:2]
        if b != 1 and packed_seq_params is not None:
            raise ValueError("packed GDN expects micro-batch dim 1")
        cu_seqlens = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
        cp_context = self._cp_context(cu_seqlens, s, packed_seq_params)
        cp_kwargs = {}
        if cp_context is not None:
            cu_seqlens = cp_context.cu_seqlens
            cp_kwargs["cp_context"] = cp_context
        proj = proj.transpose(0, 1)  # [b, s, d]
        q, k, v, z, beta, alpha = torch.split(proj, self.split_sizes, dim=-1)

        qkv, _ = self.conv1d(x=torch.cat([q, k, v], dim=-1).contiguous(), cu_seqlens=cu_seqlens, **cp_kwargs)
        q, k, v = torch.split(qkv, [self.key_dim_local, self.key_dim_local, self.value_dim_local], dim=-1)
        q = q.reshape(b, s, self.nk_local, self.head_k_dim)
        k = k.reshape(b, s, self.nk_local, self.head_k_dim)
        v = v.reshape(b, s, self.nv_local, self.head_v_dim)
        rep = self.nv_local // self.nk_local
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        beta = beta.sigmoid()
        g = gdn_decay(self.A_log, self.dt_bias, alpha)
        out, _ = self._chunk_gated_delta_rule(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g=g,
            beta=beta.contiguous(),
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            **cp_kwargs,
        )
        out = self._rms_norm_gated(
            out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
            head_shared_weight(self.norm.weight, self.tp_group),
            None,
            self.norm.activation,
            eps=self.norm.eps,
        )
        out = out.reshape(b, s, -1).transpose(0, 1).contiguous()
        out, _ = self.out_proj(out)
        return out

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None):
        sharded = {}
        for name, module in (("in_proj", self.in_proj), ("out_proj", self.out_proj)):
            sharded.update(module.sharded_state_dict(f"{prefix}{name}.", sharded_offsets, metadata))
        local = {
            "conv1d.weight": self.conv1d.weight,
            "dt_bias": self.dt_bias,
            "A_log": self.A_log,
            "norm.weight": self.norm.weight,
        }
        sharded.update(
            make_sharded_tensors_for_checkpoint(
                local,
                prefix,
                {"conv1d.weight": 0, "dt_bias": 0, "A_log": 0},
                sharded_offsets,
            )
        )
        return sharded
