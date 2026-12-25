###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU unit tests for ``PrimusTurboLocalAttention.forward``'s parameter handling.

``forward`` accepts ``attention_bias`` because Megatron's core-attention protocol says
it must, but forwards it nowhere: every kernel call passes ``bias=None``/
``alibi_slopes=None`` unconditionally. It used to be accepted and ignored -- a silent
drop, which trains a different model than the config asks for while the log stays
clean. These tests pin that refusal, and pin that it does NOT fire on the ordinary
dense call.

``packed_seq_params`` with ``qkv_format="thd"`` is served by the varlen path; any other
packing leaves the dense call exactly as it was (the GPU counterpart is
``diffusion/test_wan_thd_attention.py::test_only_thd_reaches_the_varlen_kernel``).

No GPU and no real Turbo build are needed: ``forward`` is invoked unbound against a
lightweight stub, so nothing in ``__init__`` (device queries, process groups,
``get_args``) runs.
"""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.enums import AttnMaskType

from primus.backends.megatron.core.extensions.primus_turbo_local_spec import (
    PrimusTurboLocalAttention,
)


class _Recorder:
    """Stands in for the bound ``attn_func``; records what it was handed."""

    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, **kwargs):
        self.calls.append({"q": q, "k": k, "v": v, **kwargs})
        return torch.zeros_like(q)


class _ThdRecorder:
    """Stands in for ``_forward_thd``; records that the varlen path was taken."""

    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, packed_seq_params, causal):
        self.calls.append({"packed_seq_params": packed_seq_params, "causal": causal})
        return torch.zeros(q.shape[0], q.shape[1] * q.shape[2])


def _stub(attn_func=None, forward_thd=None):
    """The exact attribute surface ``forward`` reads -- nothing more."""
    return SimpleNamespace(
        attn_func=attn_func if attn_func is not None else _Recorder(),
        _forward_thd=forward_thd if forward_thd is not None else _ThdRecorder(),
        softmax_scale=0.125,
        force_contiguous_qkv=False,
        deterministic=False,
        attn_kwargs={},
    )


def _qkv(s=4, b=2, h=2, d=8):
    """sbhd, the layout ``forward`` documents as its input."""
    return [torch.randn(s, b, h, d) for _ in range(3)]


def _call(stub, *, attention_bias=None, packed_seq_params=None, mask_type=AttnMaskType.causal, qkv=None):
    q, k, v = qkv if qkv is not None else _qkv()
    return PrimusTurboLocalAttention.forward(
        stub,
        q,
        k,
        v,
        attention_mask=None,
        attn_mask_type=mask_type,
        attention_bias=attention_bias,
        packed_seq_params=packed_seq_params,
    )


def test_attention_bias_is_refused_not_dropped():
    with pytest.raises(NotImplementedError, match="attention_bias"):
        _call(_stub(), attention_bias=torch.zeros(1, 2, 4, 4))


def test_the_attention_bias_refusal_names_alibi():
    # ALiBi is the way this actually reaches people: Megatron delivers it as an
    # attention bias, so a user who sets position_embedding_type=alibi lands here
    # without ever typing the word "bias". The message has to say so.
    with pytest.raises(NotImplementedError, match="(?i)alibi"):
        _call(_stub(), attention_bias=torch.zeros(1, 2, 4, 4))


def test_a_thd_packing_takes_the_varlen_path_not_the_dense_kernel():
    dense, thd = _Recorder(), _ThdRecorder()
    packing = SimpleNamespace(qkv_format="thd")
    t, h, d = 8, 2, 8
    qkv = [torch.randn(t, h, d) for _ in range(3)]
    out = _call(_stub(dense, thd), packed_seq_params=packing, qkv=qkv)
    assert dense.calls == []
    assert len(thd.calls) == 1
    assert thd.calls[0]["packed_seq_params"] is packing
    assert thd.calls[0]["causal"] is True
    assert out.shape == (t, h * d)


@pytest.mark.parametrize("qkv_format", ["sbhd", "bshd", None])
def test_a_non_thd_packing_leaves_the_dense_call_unchanged(qkv_format):
    plain, packed, thd = _Recorder(), _Recorder(), _ThdRecorder()
    q, k, v = _qkv()
    _call(_stub(plain), qkv=(q, k, v))
    _call(_stub(packed, thd), packed_seq_params=SimpleNamespace(qkv_format=qkv_format), qkv=(q, k, v))
    assert thd.calls == []
    assert len(packed.calls) == 1
    expected, actual = plain.calls[0], packed.calls[0]
    assert expected.keys() == actual.keys()
    for key in expected:
        if isinstance(expected[key], torch.Tensor):
            assert torch.equal(actual[key], expected[key]), key
        else:
            assert actual[key] == expected[key], key


def test_the_ordinary_dense_call_is_untouched():
    rec = _Recorder()
    out = _call(_stub(rec))
    assert len(rec.calls) == 1
    call = rec.calls[0]
    # The guards must not have perturbed the call the kernel actually receives.
    assert call["causal"] is True
    assert call["bias"] is None
    assert call["alibi_slopes"] is None
    assert call["window_size"] == (-1, -1)
    assert call["deterministic"] is False
    # sbhd in -> sbhd out with heads merged.
    assert out.shape == (4, 2, 2 * 8)


def test_no_mask_still_reaches_the_kernel_as_non_causal():
    rec = _Recorder()
    _call(_stub(rec), mask_type=AttnMaskType.no_mask)
    assert rec.calls[0]["causal"] is False
