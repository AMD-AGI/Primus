###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Parameters one rank holds, split the way Megatron's data-parallel groups split them.

Dense (non-expert) parameters are replicated over the full data-parallel group; expert
parameters only over the expert data-parallel group, ``dp * cp * tp / (etp * ep)``. With
expert parallelism filling the data-parallel group that group is one rank, and expert
parameters are neither reduced nor sharded by the distributed optimizer.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LocalParams:
    dense: int
    expert: int

    @property
    def total(self) -> int:
        return self.dense + self.expert


def _mp(training_config, name, default=1):
    return getattr(training_config.model_parallel_config, name, None) or default


def attention_params(model_config) -> int:
    """Q, K, V and O weights of one layer (grouped-query aware)."""
    h = model_config.hidden_size
    heads = model_config.num_attention_heads
    kv_ch = getattr(model_config, "kv_channels", None) or h // max(1, heads)
    groups = getattr(model_config, "num_query_groups", None) or heads
    return 2 * h * heads * kv_ch + 2 * h * groups * kv_ch


def expert_dp_size(training_config, dp: int) -> int:
    tp = _mp(training_config, "tensor_model_parallel_size")
    cp = _mp(training_config, "context_model_parallel_size")
    ep = _mp(training_config, "expert_model_parallel_size")
    etp = _mp(training_config, "expert_tensor_parallel_size", tp)
    return max(1, (dp * cp * tp) // max(1, etp * ep))


def local_params(training_config) -> LocalParams:
    """Parameters on the most loaded pipeline stage of one rank, after TP/PP/EP sharding."""
    m = training_config.model_config
    tp = _mp(training_config, "tensor_model_parallel_size")
    pp = _mp(training_config, "pipeline_model_parallel_size")
    ep = _mp(training_config, "expert_model_parallel_size")
    etp = _mp(training_config, "expert_tensor_parallel_size", tp)
    h = m.hidden_size
    ffn = m.ffn_hidden_size or 4 * h
    moe_ffn = m.moe_ffn_hidden_size or ffn
    mlp_mats = 3 if getattr(m, "swiglu", True) else 2
    pattern = list(m.moe_pattern or [0] * m.num_layers)
    layers = (m.num_layers + pp - 1) // pp
    moe_layers = round(sum(1 for p in pattern if p == 1) * layers / max(1, m.num_layers))
    dense_layers = layers - moe_layers
    shared = getattr(m, "moe_shared_expert_intermediate_size", 0) or 0
    experts = m.num_experts or 0

    dense = layers * attention_params(m) // tp + dense_layers * mlp_mats * h * ffn // tp
    dense += moe_layers * (h * experts + mlp_mats * h * shared // tp)
    vocab = getattr(m, "padded_vocab_size", 0) or 0
    tied = getattr(m, "share_embeddings_and_output_weights", False)
    # The first stage holds the embedding and the last the output layer; at PP 1 one rank holds both.
    dense += vocab * h // tp * (2 if (pp == 1 and not tied) else 1)
    expert = moe_layers * (experts // max(1, ep)) * mlp_mats * h * moe_ffn // max(1, etp)
    return LocalParams(int(dense), int(expert))


LORA_TARGET_MODULES = ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2")


def lora_params(training_config) -> Optional[int]:
    """LoRA adapter parameters on the most loaded pipeline stage of one rank; None without LoRA.

    Megatron SFT's LoRA puts a rank-``dim`` pair ``linear_in`` (in x dim) / ``linear_out``
    (dim x out) next to each targeted linear, both sharded by TP (ETP for experts). A grouped-GEMM
    expert linear gets one adapter shared by its local experts, the sequential MLP one per expert.
    Only the ``LORA_TARGET_MODULES`` names are counted.
    """
    m = training_config.model_config
    dim = getattr(m, "lora_dim", 0) or 0
    if not dim:
        return None
    targets = set(getattr(m, "lora_target_modules", None) or ())
    tp = _mp(training_config, "tensor_model_parallel_size")
    pp = _mp(training_config, "pipeline_model_parallel_size")
    ep = _mp(training_config, "expert_model_parallel_size")
    etp = _mp(training_config, "expert_tensor_parallel_size", tp)
    h = m.hidden_size
    heads = m.num_attention_heads
    kv_ch = getattr(m, "kv_channels", None) or h // max(1, heads)
    groups = getattr(m, "num_query_groups", None) or heads
    ffn = m.ffn_hidden_size or 4 * h
    moe_ffn = m.moe_ffn_hidden_size or ffn
    fc1_out = 2 if getattr(m, "swiglu", True) else 1
    shared = getattr(m, "moe_shared_expert_intermediate_size", 0) or 0
    pattern = list(m.moe_pattern or [0] * m.num_layers)
    layers = (m.num_layers + pp - 1) // pp

    def adapter(n_in, n_out, shard):
        return dim * (n_in + n_out) // max(1, shard)

    def mlp(ffn_size, shard):
        n = adapter(h, fc1_out * ffn_size, shard) if "linear_fc1" in targets else 0
        return n + (adapter(ffn_size, h, shard) if "linear_fc2" in targets else 0)

    attn = 0
    if "linear_qkv" in targets and not getattr(m, "multi_latent_attention", False):
        attn += adapter(h, (heads + 2 * groups) * kv_ch, tp)
    if "linear_proj" in targets:
        attn += adapter(heads * kv_ch, h, tp)
    local_experts = 1 if getattr(m, "moe_grouped_gemm", False) else (m.num_experts or 0) // max(1, ep)
    moe = local_experts * mlp(moe_ffn, etp) + (mlp(shared, tp) if shared else 0)
    per_layer = {False: attn + mlp(ffn, tp), True: attn + moe}
    # Dense and MoE layers need not spread evenly over the stages (e.g. leading dense layers).
    stages = [pattern[i : i + layers] for i in range(0, len(pattern), layers)]
    return int(max(sum(per_layer[p == 1] for p in stage) for stage in stages))


def param_optimizer_bytes(training_config, num_params, bytes_per_param: float) -> float:
    """Weights, gradients and optimizer state of ``num_params`` model parameters on one rank.

    With LoRA the frozen base weights hold only their bf16 copy and the adapters pay
    ``bytes_per_param`` each.
    """
    adapters = lora_params(training_config)
    if adapters is None:
        return num_params * bytes_per_param
    return num_params * 2 + adapters * bytes_per_param


def optimizer_params(training_config, dp: int) -> int:
    """Parameters one rank's optimizer steps: its shard of each group under the distributed optimizer."""
    p = local_params(training_config)
    mp = training_config.model_parallel_config
    if not (getattr(mp, "use_distributed_optimizer", False) or getattr(mp, "use_torch_fsdp2", False)):
        return p.total
    return p.dense // max(1, dp) + p.expert // expert_dp_size(training_config, dp)


def grad_bytes_per_param(training_config) -> int:
    return (
        4
        if getattr(training_config.model_parallel_config, "accumulate_allreduce_grads_in_fp32", False)
        else 2
    )
