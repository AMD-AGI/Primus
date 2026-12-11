###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ergo MoE: per-expert output RMSNorm before the routing prob, and a normed shared expert.

HF ``ErgoMoE``::

    w, idx = gate(x)                          # sigmoid, bias for the choice only, sum-normalised * sqrt(8)
    y_k   = expert_k(x)                       # down(relu(up(x)) ** 2), no gate projection
    y     = sum_k w_k * round(rms_norm(y_k.float()) * norm_w[k])   # a weight row per expert
    out   = y + shared_norm(shared(x))

Megatron applies the routing prob inside the expert activation, before ``linear_fc2``; the
per-expert norm makes that order wrong here. :class:`_ErgoExpertNormMixin` runs the experts with
unit probs, then the per-expert norm (the row of each token's expert) and then the prob. The
norm weight is a parameter of the experts module (``post_expert_norm.weight``, ``[local experts,
hidden]``), sharded with expert parallelism like the expert linears. Expert TP must be 1 (the
norm needs full rows; ``ErgoTransformerConfig`` checks it).

The norm and the prob run eagerly (one gather of the weight rows). A fused Triton kernel that
indexes a weight row per expert is a later phase of this port.
"""

import torch
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

from primus.backends.megatron.core.transformer.ergo.norms import (
    ErgoExpertNorm,
    ErgoRMSNorm,
)
from primus.backends.megatron.core.transformer.muse_spark.moe import (
    _STACKED_EXPERT_LINEARS,
    _sync_stacked_expert_weights,
    stack_expert_sharded_state_dict,
)

__all__ = [
    "ErgoExpertNorm",
    "ErgoGroupedMLP",
    "ErgoSequentialMLP",
    "ErgoSharedExpertMLP",
    "ergo_expert_cls",
    "ergo_turbo_grouped_mlp_cls",
]


def _expert_ids(tokens_per_expert, rows: int, device) -> torch.Tensor:
    counts = torch.as_tensor(tokens_per_expert, device=device, dtype=torch.long).reshape(-1)
    ids = torch.repeat_interleave(torch.arange(counts.numel(), device=device), counts)
    if ids.numel() != rows:
        raise RuntimeError(
            f"Ergo experts: {rows} expert output rows, tokens_per_expert sums to {ids.numel()} "
            "(padded expert inputs, e.g. FP8 alignment, are not supported by the per-expert norm)"
        )
    return ids


class _ErgoExpertNormMixin:
    """Run the experts with unit probs, then the per-expert norm and the routing prob."""

    def _init_ergo_expert_norm(self):
        dp = getattr(self, "dp_group", None)
        if dp is None:
            dp = getattr(self, "_ergo_expt_dp_group", None)
        self.post_expert_norm = ErgoExpertNorm(self.config, self.num_local_experts, self.ep_group, dp)

    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
        output, output_bias = super().forward(
            permuted_local_hidden_states, tokens_per_expert, torch.ones_like(permuted_probs)
        )
        if output_bias is not None:
            raise RuntimeError("Ergo experts have no bias (add_bias_linear must be False)")
        ids = _expert_ids(tokens_per_expert, output.shape[0], output.device)
        normed = self.post_expert_norm(output, ids)
        # HF rounds the normed expert output to the model dtype, then weights it in fp32
        out = (normed.float() * permuted_probs.float().reshape(-1, 1)).to(output.dtype)
        return out, None


def _pg_kwargs(kwargs):
    pg = kwargs.get("pg_collection")
    return getattr(pg, "expt_dp", None)


class ErgoGroupedMLP(_ErgoExpertNormMixin, TEGroupedMLP):
    """TEGroupedMLP (grouped GEMM) with the per-expert output norm."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ergo_expt_dp_group = _pg_kwargs(kwargs)
        self._init_ergo_expert_norm()


class ErgoSequentialMLP(_ErgoExpertNormMixin, SequentialMLP):
    """SequentialMLP (one MLP per expert) with the per-expert output norm."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_ergo_expert_norm()

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        sd = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        sd.update(
            self.post_expert_norm.sharded_state_dict(f"{prefix}post_expert_norm.", sharded_offsets, metadata)
        )
        return sd


_TURBO_GROUPED_MLP = None


def ergo_turbo_grouped_mlp_cls():
    """``PrimusGroupedMLP`` (Primus-Turbo grouped GEMM) with the per-expert output norm (built on use).

    The Turbo grouped linears train one stacked ``weights`` Parameter; checkpoints are bound to it
    with Muse Spark's helpers (``stack_expert_sharded_state_dict``), so the keys on disk stay
    those of TEGroupedMLP."""
    global _TURBO_GROUPED_MLP
    if _TURBO_GROUPED_MLP is None:
        from primus.backends.megatron.core.transformer.experts import PrimusGroupedMLP

        class ErgoTurboGroupedMLP(_ErgoExpertNormMixin, PrimusGroupedMLP):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._ergo_expt_dp_group = _pg_kwargs(kwargs)
                self._init_ergo_expert_norm()
                self._register_load_state_dict_pre_hook(_sync_stacked_expert_weights, with_module=True)

            def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
                sd = super().sharded_state_dict(prefix, sharded_offsets, metadata)
                for name in _STACKED_EXPERT_LINEARS:
                    linear = getattr(self, name)
                    if hasattr(linear, "weights"):
                        stack_expert_sharded_state_dict(sd, f"{prefix}{name}.", linear)
                return sd

        _TURBO_GROUPED_MLP = ErgoTurboGroupedMLP
    return _TURBO_GROUPED_MLP


def ergo_expert_cls(base_cls):
    """The Ergo expert class for the spec provider's ``base_cls``; raises for an unknown base."""
    try:
        from primus.backends.megatron.core.transformer.experts import PrimusGroupedMLP
    except ImportError:
        PrimusGroupedMLP = None
    if PrimusGroupedMLP is not None and issubclass(base_cls, PrimusGroupedMLP):
        return ergo_turbo_grouped_mlp_cls()
    if issubclass(base_cls, TEGroupedMLP):
        return ErgoGroupedMLP
    if issubclass(base_cls, SequentialMLP):
        return ErgoSequentialMLP
    raise TypeError(f"Ergo has no expert variant for {base_cls.__name__}")


class ErgoSharedExpertMLP(SharedExpertMLP):
    """The shared ReLU^2 expert followed by its own weighted RMSNorm (``output_norm``), rounded to
    the input dtype; no gate."""

    def __init__(self, config, submodules, gate: bool, pg_collection=None, name=None):
        if gate:
            raise ValueError("Ergo's shared expert has no gate (moe_shared_expert_gate must be false)")
        if config.moe_shared_expert_overlap:
            raise ValueError(
                "Ergo: moe_shared_expert_overlap is not supported (the shared expert has an output norm)"
            )
        super().__init__(
            config=config, submodules=submodules, gate=False, pg_collection=pg_collection, name=name
        )
        self.output_norm = ErgoRMSNorm(
            self.config, self.config.hidden_size, eps=self.config.layernorm_epsilon
        )

    def forward(self, hidden_states):
        output = super().forward(hidden_states)
        return self.output_norm(output)
