###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""PrimusTurboAttention and Megatron's per-layer sliding window.

``window_size`` / ``window_attn_skip_freq`` choose, layer by layer, sliding-window or full causal
attention (TEDotProductAttention reads them the same way). PrimusTurboAttention hands the layer's
window to Primus-Turbo's ``flash_attn_func`` on every call, ``(-1, -1)`` for none.

Also its ``turbo_attention_backend: xattention`` wiring, on a stand-in for ``XAttentionOp``: what the
layer refuses when it is built, what it builds the op with, and what it hands it in forward.
"""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.enums import AttnMaskType

import primus.core.utils.gpu_arch as gpu_arch
from primus.backends.megatron.core.extensions import xattention_attention
from primus.backends.megatron.core.extensions.primus_turbo import PrimusTurboAttention
from tests.utils import PrimusUT

HEADS, GROUPS, HEAD_DIM = 8, 2, 16


def _attention(
    window_size, window_attn_skip_freq, layer_number, context_parallel_size=1, kv_channels=HEAD_DIM, **kwargs
):
    config = SimpleNamespace(  # the attributes PrimusTurboAttention reads from a TransformerConfig
        num_attention_heads=HEADS,
        num_query_groups=GROUPS,
        kv_channels=kv_channels,
        attention_dropout=0.0,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        context_parallel_size=context_parallel_size,
        window_size=window_size,
        window_attn_skip_freq=window_attn_skip_freq,
    )
    return PrimusTurboAttention(
        config=config,
        layer_number=layer_number,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        softmax_scale=0.5,
        **kwargs,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/Transformer Engine")
class TestPrimusTurboAttentionWindow(PrimusUT):
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state, monkeypatch):
        import megatron.training.global_vars as global_vars_module

        args = SimpleNamespace(
            offload=False,
            offload_ops=[],
            enable_turbo_attention_float8=False,
            deterministic_mode=False,
            use_sink_attention=False,
        )
        monkeypatch.setattr(global_vars_module, "_GLOBAL_ARGS", args)

    def test_layer_window(self):
        cases = {
            # a list has one entry per layer, 1 = sliding window (the Muse Spark pattern)
            "per_layer_list": ((2047, 0), [1, 0, 1, 1], [(2047, 0), None, (2047, 0), (2047, 0)]),
            # an int n: every n-th layer attends in full
            "every_nth_full": ((127, 0), 2, [(127, 0), None, (127, 0), None]),
            "all_layers": ((127, 0), None, [(127, 0)] * 2),
            "no_window": (None, None, [None] * 2),
        }
        for name, (window_size, skip_freq, expected) in cases.items():
            for layer_number, window in enumerate(expected, start=1):
                with self.subTest(case=name, layer_number=layer_number):
                    attention = _attention(window_size, skip_freq, layer_number)
                    assert attention.layer_window_size == window
                    # what the layer reports is what it attends with; TE keeps (-1, 0) for plain causal
                    assert tuple(int(w) for w in attention.window_size) == (window or (-1, 0))

    def test_forward_passes_the_layer_window(self):
        seq, batch = 12, 2
        for layer_number, window in ((1, (5, 0)), (2, (-1, -1))):
            with self.subTest(layer_number=layer_number):
                attention = _attention((5, 0), [1, 0], layer_number)
                calls = []
                attention.attn = lambda q, k, v, **kwargs: calls.append(kwargs) or torch.zeros_like(q)
                query = torch.randn(seq, batch, HEADS, HEAD_DIM)
                key = torch.randn(seq, batch, GROUPS, HEAD_DIM)
                out = attention(query, key, torch.randn_like(key), None, attn_mask_type=AttnMaskType.causal)

                assert out.shape == (seq, batch, HEADS * HEAD_DIM)
                assert calls[0]["window_size"] == window and calls[0]["causal"] is True

    def test_unsupported_windows_are_refused(self):
        # Primus-Turbo takes a causal window (left, 0); its context-parallel attention takes none
        with pytest.raises(AssertionError, match="causal sliding window"):
            _attention((127, 127), None, 1)
        with pytest.raises(AssertionError, match="sliding window needs CP 1"):
            _attention((127, 0), None, 1, context_parallel_size=2)


class FakeXAttentionOp:
    """Stands in for ``XAttentionOp``: keeps what it was built and called with."""

    def __init__(self, **kwargs):
        self.built = kwargs
        self.precision = kwargs["precision"]
        self.calls = []

    def __call__(self, q, k, v, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros_like(q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/Transformer Engine")
class TestPrimusTurboAttentionOnXAttention:
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state, monkeypatch):
        import megatron.training.global_vars as global_vars_module

        self.args = SimpleNamespace(
            offload=False,
            offload_ops=[],
            enable_turbo_attention_float8=True,
            deterministic_mode=False,
            use_sink_attention=False,
            turbo_attention_backend="xattention",
            xattention_fp8_ds_guard="async",
            xattention_fp8_ds_headroom=4.0,
        )
        monkeypatch.setattr(global_vars_module, "_GLOBAL_ARGS", self.args)
        monkeypatch.setattr(xattention_attention, "XAttentionOp", FakeXAttentionOp)
        self.on_arch = lambda arch: monkeypatch.setattr(gpu_arch, "gfx_arch", lambda: arch)
        self.on_arch("gfx950")

    def test_the_op_is_built_with_the_precision_of_the_fp8_switch(self):
        attention = _attention(None, None, 3, kv_channels=64)
        assert attention.xattention_op.built == dict(
            precision="fp8", ds_guard="async", ds_headroom=4.0, name="attention layer 3"
        )

        self.on_arch("gfx1250")  # bf16 kernels exist there
        self.args.enable_turbo_attention_float8 = False
        assert _attention(None, None, 1).xattention_op.built["precision"] == "bf16"

    def test_the_default_backend_does_not_build_it(self):
        for backend in ("default", None):
            self.args.turbo_attention_backend = backend
            assert _attention(None, None, 1).xattention_op is None

    def test_what_xattention_cannot_serve_is_refused_at_build(self):
        with pytest.raises(NotImplementedError, match="context parallel"):
            _attention(None, None, 1, context_parallel_size=2, kv_channels=64)
        with pytest.raises(NotImplementedError, match="head dims .* on gfx950"):
            _attention(None, None, 1, kv_channels=96)
        # multi-latent attention hands over its own k and v head dims
        with pytest.raises(NotImplementedError, match="got 192/192/128"):
            _attention(None, None, 1, kv_channels=64, k_channels=192, v_channels=128)

        self.args.offload, self.args.offload_ops = True, ["attn"]
        with pytest.raises(NotImplementedError, match="attention offload"):
            _attention(None, None, 1, kv_channels=64)

    def test_bf16_on_an_fp8_only_gpu_names_the_switch(self):
        self.args.enable_turbo_attention_float8 = False
        with pytest.raises(
            NotImplementedError, match="enable_turbo_attention_float8: False .* no bf16 kernels for gfx950"
        ):
            _attention(None, None, 1, kv_channels=64)

    def test_forward_hands_the_op_sbhd_tensors_and_the_layer_settings(self):
        seq, batch, head_dim = 12, 2, 64
        attention = _attention((5, 0), [1, 0], 1, kv_channels=head_dim)
        attention.attn = None  # Primus-Turbo's kernel is not reached
        query = torch.randn(seq, batch, HEADS, head_dim)
        key = torch.randn(seq, batch, GROUPS, head_dim)
        out = attention(query, key, torch.randn_like(key), None, attn_mask_type=AttnMaskType.causal)

        assert out.shape == (seq, batch, HEADS * head_dim)
        assert attention.xattention_op.calls == [
            dict(softmax_scale=0.5, causal=True, window_size=(5, 0), deterministic=False, sink=None)
        ]

        attention(query, key, torch.randn_like(key), None, attn_mask_type=AttnMaskType.no_mask)
        assert attention.xattention_op.calls[1]["causal"] is False

    def test_forward_refuses_another_layout(self):
        attention = _attention(None, None, 1, kv_channels=64)
        attention.qkv_format = "bshd"
        query = torch.randn(2, 12, HEADS, 64)
        key = torch.randn(2, 12, GROUPS, 64)
        with pytest.raises(NotImplementedError, match="takes sbhd q/k/v, got bshd"):
            attention(query, key, torch.randn_like(key), None, attn_mask_type=AttnMaskType.causal)
        assert attention.xattention_op.calls == []
