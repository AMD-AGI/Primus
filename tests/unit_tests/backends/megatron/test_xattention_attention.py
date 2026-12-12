###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``XAttentionOp`` (``turbo_attention_backend: xattention``).

Without an xAttention build: what the op accepts on each GPU architecture, its sink arithmetic, and,
on stand-in kernels, the inputs it refuses and how the fp8 backward follows and guards its dS scale.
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
# On stand-in kernels: the op's own logic around the calls
# ----------------------------------------------------------------------------------------
class FakeKernels:
    """Stands in for the ``xattention`` module. The outputs are zeros; the fp8 backward reports the
    dS maximum the test sets in ``amax_ds`` and records the dS scale of every launch."""

    class MHADataLayout:
        SBHD, BSHD = "sbhd", "bshd"

    def __init__(self):
        self.amax_ds = 2.0
        self.ds_scales = []  # of every backward launch, in order
        self.forwards = 0

    def get_mha_fwd_workspace_size(self, *args):
        return 0

    def get_mha_bwd_workspace_size(self, *args):
        return 0

    def mha_fwd(self, q, k, v, out, lse, *args, **kwargs):
        self.forwards += 1
        out.zero_()
        lse.zero_()

    def mha_fwd_quant(self, q, k, v, scales, out, lse, amax_s, amax_o, *args, **kwargs):
        self.mha_fwd(q, k, v, out, lse)

    def mha_bwd(self, dout, q, k, v, out, lse, dq, dk, dv, *args, **kwargs):
        for grad in (dq, dk, dv):
            grad.zero_()

    def mha_bwd_quant(
        self, dout, q, k, v, out, lse, scales, dq, dk, dv, amax_dq, amax_dk, amax_dv, amax_ds, *a, **kw
    ):
        self.ds_scales.append(scales[7].item())  # after the seven scales of _quantize_grad
        amax_ds.fill_(self.amax_ds)
        for grad in (dq, dk, dv):
            grad.zero_()


@pytest.fixture
def kernels(monkeypatch, on_arch):
    """An ``XAttentionOp`` factory on ``FakeKernels``, with a stand-in for Primus-Turbo's FP8 cast."""
    on_arch("gfx1250")
    fake = FakeKernels()
    monkeypatch.setattr(xatt, "_xa", fake)
    monkeypatch.setattr(xatt, "check_fp8_quantizer", lambda: None)
    monkeypatch.setattr(xatt, "_quantize_fp8", lambda x, scale=None: (x, torch.ones(1)))
    monkeypatch.setattr(xatt, "_async_ops", type(xatt._async_ops)())
    return fake


def _qkv(seq=6, batch=2, heads=4, groups=2, head_dim=16, dtype=torch.bfloat16):
    q = torch.randn(seq, batch, heads, head_dim, dtype=dtype, requires_grad=True)
    k = torch.randn(seq, batch, groups, head_dim, dtype=dtype, requires_grad=True)
    return q, k, torch.randn_like(k).requires_grad_()


def _backward(op, fake, amax_ds):
    """One forward and backward of ``op`` whose dS maximum is ``amax_ds``; the dS scales it launched with."""
    fake.amax_ds = amax_ds
    launched = len(fake.ds_scales)
    op(*_qkv()).sum().backward()
    return fake.ds_scales[launched:]


def test_bf16_call_reaches_the_kernels_and_keeps_the_layout(kernels):
    q, k, v = _qkv()
    out = xatt.XAttentionOp(precision="bf16")(q, k, v)
    assert out.shape == q.shape and out.dtype == q.dtype and kernels.forwards == 1
    out.sum().backward()
    assert q.grad.shape == q.shape and k.grad.shape == k.shape and v.grad.shape == v.shape


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda q, k, v: (q.float(), k, v), "needs bf16 or fp16"),
        (lambda q, k, v: (q, k.float(), v), "one dtype on one device.*k torch.float32"),
        (lambda q, k, v: (q, k, v.half()), "one dtype on one device.*v torch.float16"),
        (lambda q, k, v: (q, k, v[:-1]), "k and v of one shape"),
        (lambda q, k, v: (q, k[:, :1], v[:, :1]), "one batch size"),
        (lambda q, k, v: (q[:, :, :3], k, v), "multiple of the key/value heads, got 3 and 2"),
        (lambda q, k, v: (q[0], k, v), "4-dimensional"),
    ],
    ids=["q_fp32", "k_dtype", "v_dtype", "kv_shape", "batch", "head_ratio", "rank"],
)
@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_mismatched_inputs_are_refused_before_the_kernels(kernels, precision, change, error):
    op = xatt.XAttentionOp(precision=precision)
    with pytest.raises(ValueError, match=error):
        op(*change(*_qkv()))
    assert kernels.forwards == 0


def test_a_longer_key_sequence_is_accepted(kernels):
    q, k, v = _qkv()
    k2, v2 = torch.cat((k, k)), torch.cat((v, v))  # sbhd: twice the keys
    assert xatt.XAttentionOp(precision="bf16")(q, k2, v2).shape == q.shape


def test_fp8_backward_follows_the_ds_maximum(kernels):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="sync", ds_headroom=8.0)
    # the first backward learns the maximum with scale 1, then runs with 448 / 8 / amax
    assert _backward(op, kernels, 2.0) == [1.0, 28.0]
    assert _backward(op, kernels, 4.0) == [28.0]  # 4 * 28 fits in 448
    assert _backward(op, kernels, 4.0) == [14.0]  # and the scale has followed
    assert op.ds_reruns == 0


def test_sync_guard_reruns_a_backward_whose_ds_did_not_fit(kernels):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="sync", ds_headroom=8.0)
    _backward(op, kernels, 2.0)
    assert _backward(op, kernels, 100.0) == pytest.approx([28.0, 0.56])  # 100 * 28 > 448: again with 56 / 100
    assert op.ds_reruns == 1
    assert _backward(op, kernels, 100.0) == pytest.approx([0.56])


@pytest.mark.parametrize("guard", ["sync", "async"])
def test_a_zero_first_backward_leaves_no_scale_behind(kernels, guard):
    op = xatt.XAttentionOp(precision="fp8", ds_guard=guard)
    assert _backward(op, kernels, 0.0) == [1.0]  # exact for a zero dS; nothing to fit a scale to
    assert _backward(op, kernels, 0.0) == [1.0]
    assert _backward(op, kernels, 2.0) == [1.0, 28.0]  # the first usable maximum sets it
    assert _backward(op, kernels, 2.0) == [28.0]
    assert op.ds_reruns == 0
    xatt.raise_on_ds_overflow()


def test_a_zero_later_backward_keeps_the_scale(kernels):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="sync")
    _backward(op, kernels, 2.0)
    assert _backward(op, kernels, 0.0) == [28.0]
    assert _backward(op, kernels, 2.0) == [28.0]


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_sync_guard_does_not_fit_a_scale_to_a_non_finite_ds(kernels, bad):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="sync", name="layer 3")
    _backward(op, kernels, 2.0)
    with pytest.warns(UserWarning, match="layer 3: dS is not finite"):
        assert _backward(op, kernels, bad) == [28.0]  # no rerun: no scale makes it finite
    assert (op.ds_nonfinite, op.ds_reruns) == (1, 0)
    assert _backward(op, kernels, 2.0) == [28.0]  # and the scale is still the last usable one


def test_a_non_finite_first_backward_leaves_no_scale_behind(kernels):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="sync")
    with pytest.warns(UserWarning, match="dS is not finite"):
        assert _backward(op, kernels, float("nan")) == [1.0]
    assert _backward(op, kernels, 2.0) == [1.0, 28.0]


def test_async_guard_raises_at_the_next_forward_on_any_layer(kernels):
    # a pipeline stage that does not hold the model's first layer
    ops = [xatt.XAttentionOp(precision="fp8", ds_guard="async", name=f"layer {n}") for n in (17, 18)]
    for op in ops:
        _backward(op, kernels, 2.0)
    assert _backward(ops[0], kernels, 2.0) == [28.0]
    assert _backward(ops[1], kernels, 100.0) == [28.0]  # no read, so no rerun
    assert ops[1].ds_reruns == 0

    with pytest.raises(RuntimeError, match=r"dS exceeded the FP8 range or was not finite in \['layer 18'\]"):
        ops[0](*_qkv())  # the next pass begins on the stage's first layer
    assert all(op._ds_overflow is None for op in ops)  # reported once
    for op in ops:
        op(*_qkv())


def test_async_guard_reads_once_per_pass(kernels, monkeypatch):
    ops = [xatt.XAttentionOp(precision="fp8", ds_guard="async", name=f"layer {n}") for n in (1, 2)]
    for op in ops:
        _backward(op, kernels, 2.0)
    reads = []
    check = xatt.raise_on_ds_overflow
    monkeypatch.setattr(xatt, "raise_on_ds_overflow", lambda: reads.append(1) or check())
    for _ in range(3):  # three microbatches
        outs = [op(*_qkv()) for op in ops]
        for out in outs:
            out.sum().backward()
    assert len(reads) == 3


def test_async_guard_reports_a_non_finite_ds(kernels):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="async", name="layer 5")
    _backward(op, kernels, 2.0)
    _backward(op, kernels, float("nan"))
    with pytest.raises(RuntimeError, match="not finite in \\['layer 5'\\]"):
        xatt.raise_on_ds_overflow()
    xatt.raise_on_ds_overflow()  # cleared
    assert _backward(op, kernels, 2.0) == [28.0]


def test_async_ops_are_dropped_with_their_model(kernels):
    op = xatt.XAttentionOp(precision="fp8", ds_guard="async")
    assert len(xatt._async_ops) == 1
    del op
    assert len(xatt._async_ops) == 0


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
