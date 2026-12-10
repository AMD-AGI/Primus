###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``_NopeKeyValue`` (the NoPE MLA key / value builder) against upstream's split / cat / expand chain.

Upstream (``multi_latent_attention.py``) builds ``key = cat(k_no_pe, k_pos_emb expanded over the heads)`` and
``value = kv[..., qk:].contiguous()`` from ``kv`` and the MQA-shared ``k_pos_emb``; the slice-copy version must give
the same key and value and the same gradients of ``kv`` and ``k_pos_emb``, bit for bit. On a whole layer,
``KimiK3MLASelfAttention.get_query_key_value_tensors`` must equal upstream's method the same way.
"""

import pytest

torch = pytest.importorskip("torch")

# kimi_k3/__init__.py imports megatron.core (kimi_delta_attention.py)
pytest.importorskip(
    "megatron.core.transformer.module",
    reason="megatron.core is not importable in this environment",
)

try:
    from primus.backends.megatron.core.transformer.kimi_k3.kimi_k3_mla_attention import (
        _NopeKeyValue,
    )
except RuntimeError as error:
    # the MLA module's import chain needs a GPU (as in test_model_registry.py)
    if torch.cuda.is_available():
        raise
    pytest.skip(f"importing kimi_k3_mla_attention needs a GPU: {error}", allow_module_level=True)

QK, V, PE = 128, 128, 64


def _upstream(kv, k_pos_emb, heads):
    k_no_pe, value = torch.split(kv, [QK, V], dim=-1)
    k_pos_emb = torch.unsqueeze(k_pos_emb, -2).expand(-1, -1, heads, -1)
    key = torch.cat([k_no_pe, k_pos_emb], dim=-1)
    return key.contiguous(), value.contiguous()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matches_upstream_bit_for_bit(dtype):
    s, b, heads = 33, 2, 6
    g = torch.Generator().manual_seed(0)
    kv = torch.randn(s, b, heads, QK + V, generator=g).to(dtype)
    pe = torch.randn(s, b, PE, generator=g).to(dtype)
    d_key = torch.randn(s, b, heads, QK + PE, generator=g).to(dtype)
    d_value = torch.randn(s, b, heads, V, generator=g).to(dtype)

    outs, grads = [], []
    for fn in (lambda a, c: _upstream(a, c, heads), lambda a, c: _NopeKeyValue.apply(a, c, QK)):
        a, c = kv.clone().requires_grad_(), pe.clone().requires_grad_()
        key, value = fn(a, c)
        torch.autograd.backward((key, value), (d_key, d_value))
        outs.append((key.detach(), value.detach()))
        grads.append((a.grad, c.grad))

    for x, y in zip(outs[0] + grads[0], outs[1] + grads[1]):
        assert x.shape == y.shape and x.is_contiguous() == y.is_contiguous()
        assert torch.equal(x, y)


def test_value_is_contiguous_and_key_owns_its_storage():
    kv = torch.randn(4, 1, 2, QK + V)
    key, value = _NopeKeyValue.apply(kv, torch.randn(4, 1, PE), QK)
    assert key.is_contiguous() and value.is_contiguous()
    assert key.untyped_storage().data_ptr() != kv.untyped_storage().data_ptr()


class _UnusedCoreAttention(torch.nn.Module):
    """Stand-in core attention: the test never runs attention itself."""

    def __init__(self, *args, **kwargs):
        super().__init__()


def _tiny_kimi_mla(q_lora_rank):
    import dataclasses

    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    from primus.backends.megatron.core.transformer.kimi_k3.kimi_k3_mla_attention import (
        KimiK3MLASelfAttention,
    )

    # qk_head_dim != v_head_dim, so mixing them up changes a shape
    config = MLATransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=32,
        qk_head_dim=16,
        qk_pos_emb_head_dim=8,
        v_head_dim=12,
        rope_type="rope",
        apply_rope_fusion=False,
        normalization="RMSNorm",
        params_dtype=torch.float32,
    )
    spec = get_gpt_layer_local_spec(multi_latent_attention=True).submodules.self_attention
    submodules = dataclasses.replace(spec.submodules, core_attention=_UnusedCoreAttention)
    return KimiK3MLASelfAttention(config, submodules, layer_number=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MLA builds its rotary embedding on the GPU")
@pytest.mark.parametrize("q_lora_rank", [None, 16], ids=["direct_q", "q_lora"])
def test_layer_matches_upstream_method_bit_for_bit(init_parallel_state, q_lora_rank):
    """``KimiK3MLASelfAttention.get_query_key_value_tensors`` (``q`` as the query, ``_NopeKeyValue`` for key and
    value) against upstream's method on the same layer, which runs the zero-width rotary: the same query, key and
    value and the same gradients of the input and of every weight."""
    from primus.backends.megatron.core.transformer.kimi_k3.kimi_k3_mla_attention import (
        KimiK3MLASelfAttention,
    )

    torch.manual_seed(0)
    attn = _tiny_kimi_mla(q_lora_rank)
    device = attn.linear_kv_down_proj.weight.device
    hidden = torch.randn(6, 2, attn.config.hidden_size, device=device)
    upstream = super(KimiK3MLASelfAttention, attn).get_query_key_value_tensors

    results, d_out = [], None
    for method in (upstream, attn.get_query_key_value_tensors):
        attn.zero_grad(set_to_none=True)
        x = hidden.clone().requires_grad_()
        query, key, value = method(x)[:3]
        if d_out is None:
            g = torch.Generator().manual_seed(1)
            d_out = [torch.randn(t.shape, generator=g).to(device) for t in (query, key, value)]
        torch.autograd.backward((query, key, value), d_out)
        grads = [(name, p.grad) for name, p in attn.named_parameters() if p.grad is not None]
        results.append(
            ([query.detach(), key.detach(), value.detach(), x.grad], grads, type(key.grad_fn).__name__)
        )

    (ref, ref_grads, ref_fn), (got, got_grads, got_fn) = results
    assert "NopeKeyValue" not in ref_fn and "NopeKeyValue" in got_fn
    assert [name for name, _ in ref_grads] == [name for name, _ in got_grads] and ref_grads
    for name, a, b in zip(("query", "key", "value", "d_hidden"), ref, got):
        assert a.shape == b.shape and torch.equal(a, b), f"{name} differs"
    for (name, a), (_, b) in zip(ref_grads, got_grads):
        assert torch.equal(a, b), f"grad of {name} differs"
