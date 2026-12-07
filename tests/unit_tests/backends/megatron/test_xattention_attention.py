###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``XAttentionOp`` (``use_xattention``).

Without an xAttention build: what the op accepts on each GPU architecture, and its sink arithmetic.
With one (``XATTENTION_ROOT``) and a GPU: output and gradients against a float32 reference.
"""

import sys
import types

import pytest
import torch

import primus.core.utils.gpu_arch as gpu_arch
from primus.backends.megatron.core.extensions import xattention_attention as xatt


@pytest.fixture
def on_arch(monkeypatch):
    def set_arch(arch: str) -> None:
        monkeypatch.setattr(gpu_arch, "gfx_arch", lambda: arch)

    return set_arch


@pytest.mark.parametrize(
    "arch, precision, supported",
    [
        ("gfx950", "fp8", True),
        ("gfx950", "bf16", False),  # CDNA4 has kernels for FP8 q/k/v only
        ("gfx1250", "fp8", True),
        ("gfx1250", "bf16", True),
        ("gfx942", "bf16", True),  # not listed: left to xAttention
        ("", "fp8", True),
    ],
)
def test_precision_by_architecture(on_arch, arch, precision, supported):
    on_arch(arch)
    if supported:
        xatt.check_precision(precision)
    else:
        with pytest.raises(NotImplementedError, match=f"no {precision} kernels for {arch}"):
            xatt.check_precision(precision)


def test_unknown_precision_is_refused(on_arch):
    on_arch("gfx1250")
    with pytest.raises(ValueError, match="must be one of"):
        xatt.check_precision("fp16")


@pytest.mark.parametrize(
    "arch, dims, precision, error",
    [
        ("gfx950", (128, 128, 128), "fp8", None),
        ("gfx950", (64, 64, 64), "fp8", None),
        ("gfx950", (96, 96, 96), "fp8", "head dims .* on gfx950"),
        ("gfx1250", (96, 96, 96), "fp8", None),
        ("gfx1250", (100, 100, 100), "bf16", None),
        ("gfx1250", (100, 100, 100), "fp8", "multiple of 8"),
        ("gfx1250", (192, 192, 192), "bf16", "up to 128"),
        ("gfx950", (192, 192, 128), "fp8", "multi-latent"),  # DeepSeek-V3's q/k and v head dims
        ("", (256, 256, 256), "bf16", "up to 128"),
    ],
)
def test_head_dims_by_architecture(on_arch, arch, dims, precision, error):
    on_arch(arch)
    if error is None:
        xatt.check_head_dims(*dims, precision)
    else:
        with pytest.raises(NotImplementedError, match=error):
            xatt.check_head_dims(*dims, precision)


def test_fp8_needs_a_quantizer_that_takes_a_scale(monkeypatch):
    def install(quantize_fp8):
        names = ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops")
        for name in names:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        quantization = types.ModuleType(names[-1] + ".quantization")
        quantization.quantize_fp8 = quantize_fp8
        monkeypatch.setitem(sys.modules, quantization.__name__, quantization)

    install(lambda x, dtype, granularity, block_size=None, axis=None, scale=None: None)
    xatt.check_fp8_quantizer()

    install(lambda x, dtype, granularity, block_size=None, axis=None: None)  # before Primus-Turbo 0ea9ac64f
    with pytest.raises(ImportError, match="quantize_fp8\\(\\) takes `scale`"):
        xatt.check_fp8_quantizer()


@pytest.mark.parametrize("sbhd", [True, False])
def test_not_on_sink_is_the_softmax_weight_off_the_sink(sbhd):
    torch.manual_seed(0)
    batch, heads, seq, keys = 2, 3, 5, 7
    logits = torch.randn(batch, heads, seq, keys)
    sink = torch.randn(heads)

    with_sink = torch.cat((logits, sink.view(1, heads, 1, 1).expand(batch, heads, seq, 1)), dim=-1)
    expected = torch.softmax(with_sink, dim=-1)[..., :keys].sum(-1)  # (B, H, S)

    share = xatt._not_on_sink(torch.logsumexp(logits, dim=-1), sink, sbhd)
    assert share.shape == ((seq, batch, heads, 1) if sbhd else (batch, seq, heads, 1))
    share = share.squeeze(-1).permute(1, 2, 0) if sbhd else share.squeeze(-1).permute(0, 2, 1)
    torch.testing.assert_close(share, expected, rtol=1e-5, atol=1e-6)


def test_page_aligned_empty():
    for shape, dtype in (((3, 5, 7), torch.bfloat16), ((1,), torch.float32), ((2, 4096), torch.uint8)):
        t = xatt._page_aligned_empty(shape, dtype, "cpu")
        assert t.shape == shape and t.dtype == dtype and t.is_contiguous()
        assert t.data_ptr() % 4096 == 0


# ----------------------------------------------------------------------------------------
# On the kernels
# ----------------------------------------------------------------------------------------
SEQ, BATCH, HEADS, GROUPS = 512, 2, 8, 2

# Relative L2 error against the float32 reference on the unquantized inputs. Per-tensor E4M3 keeps
# three mantissa bits, a relative error of a few percent per element.
TOLERANCE = {"bf16": 0.02, "fp8": 0.10}


@pytest.fixture(scope="module")
def precisions():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    try:
        xatt.load_xattention()
    except ImportError as e:
        pytest.skip(f"no xAttention build ({e})")
    return xatt.ARCH_SUPPORT.get(gpu_arch.gfx_arch(), (xatt.PRECISIONS, None))[0]


def _reference(q, k, v, causal, window_left, sink):
    """Float32 attention on batch-first q (B, S, H, D) and k/v (B, Sk, Hkv, D), with autograd."""
    seq, keys, heads, head_dim = q.shape[1], k.shape[1], q.shape[2], q.shape[3]
    k = k.repeat_interleave(heads // k.shape[2], dim=2)
    v = v.repeat_interleave(heads // v.shape[2], dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * head_dim**-0.5
    i = torch.arange(seq, device=q.device)[:, None]
    j = torch.arange(keys, device=q.device)[None, :]
    masked = torch.zeros(seq, keys, dtype=torch.bool, device=q.device)
    if causal:
        masked |= j > i
    if window_left >= 0:
        masked |= j < i - window_left
    scores = scores.masked_fill(masked, float("-inf"))
    if sink is not None:
        scores = torch.cat((scores, sink.view(1, heads, 1, 1).expand(*scores.shape[:3], 1)), dim=-1)
    weights = torch.softmax(scores, dim=-1)[..., :keys]
    return torch.einsum("bhqk,bkhd->bqhd", weights, v)


def _relative_error(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("layout", ["sbhd", "bshd"])
@pytest.mark.parametrize("head_dim", [128, 64])
@pytest.mark.parametrize(
    "causal, window_left, with_sink",
    [(True, -1, False), (False, -1, False), (True, 127, False), (True, 127, True)],
    ids=["causal", "full", "window", "window_sink"],
)
def test_output_and_gradients_match_the_reference(
    precisions, layout, head_dim, causal, window_left, with_sink
):
    torch.manual_seed(0)
    device = "cuda"
    lead = (SEQ, BATCH) if layout == "sbhd" else (BATCH, SEQ)

    def batch_first(t):
        return t.transpose(0, 1) if layout == "sbhd" else t

    q = torch.randn(*lead, HEADS, head_dim, device=device)
    k = torch.randn(*lead, GROUPS, head_dim, device=device)
    v = torch.randn(*lead, GROUPS, head_dim, device=device)
    dout = torch.randn(*lead, HEADS, head_dim, device=device)
    sink = torch.randn(HEADS, device=device) if with_sink else None

    leaves = [t.clone().requires_grad_() for t in (q, k, v)] + (
        [sink.clone().requires_grad_()] if with_sink else []
    )
    ref = _reference(
        *(batch_first(t) for t in leaves[:3]), causal, window_left, leaves[3] if with_sink else None
    )
    ref_grads = torch.autograd.grad(ref, leaves, batch_first(dout))
    ref = batch_first(ref)

    for precision in precisions:
        op = xatt.XAttentionOp(precision=precision, ds_guard="sync", name=f"test {precision}", layout=layout)
        inputs = [t.to(torch.bfloat16).requires_grad_() for t in (q, k, v)]
        op_sink = sink.clone().requires_grad_() if with_sink else None
        out = op(
            *inputs, causal=causal, window_size=(window_left, 0 if window_left >= 0 else -1), sink=op_sink
        )
        grads = torch.autograd.grad(out, inputs + ([op_sink] if with_sink else []), dout.to(out.dtype))

        tolerance = TOLERANCE[precision]
        assert out.shape == q.shape and out.dtype == torch.bfloat16
        assert _relative_error(out, ref) < tolerance, f"{precision} out"
        for name, grad, ref_grad in zip(("dq", "dk", "dv", "dsink"), grads, ref_grads):
            assert torch.isfinite(grad).all(), f"{precision} {name}"
            assert _relative_error(grad, ref_grad) < 2 * tolerance, f"{precision} {name}"
