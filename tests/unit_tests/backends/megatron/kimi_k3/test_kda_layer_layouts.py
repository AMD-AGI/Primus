###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The ``[b, s, h]`` projection layout of ``KimiDeltaAttention``.

Without sequence or context parallelism the layer runs its projections on one ``[b, s, h]`` copy of the
``[s, b, h]`` input and transposes only the output back. With one sample the two layouts are the same memory, so a
batch of two must give what its samples give one at a time, in the output and the input gradient: a reshape or a
transpose that mixes the batch and the sequence axes fails that. The layer is built as GLM-5.3's KDA layer is in
``glm5_next/run_one_layer_thd_cp.py``, with Kimi K3's full-rank output gate and GLM-5.3's low-rank one, on the eager
backend, so any GPU runs it.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip(
    "megatron.core.transformer.module",
    reason="megatron.core is not importable in this environment",
)
if not torch.cuda.is_available():
    pytest.skip("builds Megatron's tensor-parallel layers on a GPU", allow_module_level=True)

from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.tensor_parallel.layers import (  # noqa: E402
    ColumnParallelLinear,
    RowParallelLinear,
)

from primus.backends.megatron.core.models.glm5_next.glm5_next_transformer_config import (  # noqa: E402
    Glm5NextTransformerConfig,
)
from primus.backends.megatron.core.transformer.glm5_next.kda import (  # noqa: E402
    Glm5NextKimiDeltaAttention,
)
from primus.backends.megatron.core.transformer.kimi_k3.kimi_delta_attention import (  # noqa: E402
    KimiDeltaAttentionSubmodules,
)

HIDDEN = 128


def _layer(full_rank_gate: bool):
    config = Glm5NextTransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        num_query_groups=4,
        ffn_hidden_size=256,
        kv_channels=32,
        layernorm_epsilon=1e-5,
        normalization="RMSNorm",
        pipeline_dtype=torch.bfloat16,
        params_dtype=torch.bfloat16,
        bf16=True,
        sequence_parallel=False,
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        linear_attention_freq=[1],
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_head_dim=32,
        v_head_dim=32,
        index_n_heads=4,
        index_head_dim=32,
        index_topk=8,
        index_kpool=4,
        dsa_backend="torch",
        kda_backend="eager",
        kda_gate_lower_bound=-5.0,
        kda_use_full_rank_gate=full_rank_gate,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        perform_initialization=True,
    )
    layer = Glm5NextKimiDeltaAttention(
        config,
        KimiDeltaAttentionSubmodules(
            q_proj=ColumnParallelLinear,
            k_proj=ColumnParallelLinear,
            v_proj=ColumnParallelLinear,
            f_a_proj=ColumnParallelLinear,
            f_b_proj=ColumnParallelLinear,
            b_proj=ColumnParallelLinear,
            g_proj=ColumnParallelLinear,
            g_a_proj=ColumnParallelLinear,
            g_b_proj=ColumnParallelLinear,
            o_proj=RowParallelLinear,
        ),
        layer_number=1,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return layer.cuda().to(torch.bfloat16)


def _forward(layer, hidden):
    hidden = hidden.detach().requires_grad_(True)
    out, _ = layer(hidden)
    out.float().square().sum().backward()
    return out.detach(), hidden.grad


def _rel_err(got, ref):
    """Max-normalised: the layer's outputs are small at Megatron's 0.02-std init, so an absolute bound says little."""
    return ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


@pytest.mark.parametrize("full_rank_gate", [True, False], ids=["kimi_k3_gate", "low_rank_gate"])
def test_a_batch_matches_its_samples_one_at_a_time(init_parallel_state, full_rank_gate):
    layer = _layer(full_rank_gate)
    torch.manual_seed(0)
    hidden = torch.randn(64, 2, HIDDEN, device="cuda", dtype=torch.bfloat16)  # [s, b, h]
    out, grad = _forward(layer, hidden)
    assert out.shape == hidden.shape
    singles = [_forward(layer, hidden[:, i : i + 1].contiguous()) for i in range(hidden.shape[1])]
    ref_out = torch.cat([o for o, _ in singles], dim=1)
    ref_grad = torch.cat([g for _, g in singles], dim=1)
    # bf16, and the GEMMs see different row counts; mixing the batch and sequence axes is an error of order 1
    assert _rel_err(out, ref_out) <= 2e-2 and _rel_err(grad, ref_grad) <= 2e-2
