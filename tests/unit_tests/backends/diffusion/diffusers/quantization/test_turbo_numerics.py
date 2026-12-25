###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Turbo linears (``quantization/turbo.py``): what carries the numerics around the Turbo ops.

CPU, against a fake ``primus_turbo`` (``fake_turbo``): its ``gemm_fp4`` / ``gemm_fp8`` compute the exact matmul and
record the format every operand would be quantized to, so the tests see the token padding, the compute dtype, the
gradients and the FP8 recipe of the backward without a GPU. ``test_*_against_bf16`` run the real Turbo on a gfx950 GPU
and are skipped anywhere else.
"""

import sys
import types
from dataclasses import dataclass
from enum import Enum, auto

import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization import turbo as tq  # noqa: E402

SECTION = "primus_diffusion_precision"
E4M3, E5M2 = "e4m3", "e5m2"  # stand-ins for Turbo's ``float8_e4m3`` / ``float8_e5m2`` (the arch's FP8 dtypes)


# ---------------------------------------------------------------- a fake Primus-Turbo
class Format(Enum):
    E4M3 = auto()
    E5M2 = auto()
    HYBRID = auto()


class ScalingGranularity(Enum):
    TENSORWISE = auto()
    MX_BLOCKWISE = auto()


@dataclass(frozen=True)
class Float8QuantConfig:
    format: Format = Format.E4M3
    granularity: ScalingGranularity = ScalingGranularity.TENSORWISE
    block_size: object = None
    scale_dtype: object = None


@dataclass(frozen=True)
class Float4QuantConfig:
    use_gradient_sr: bool = False
    use_preshuffle: bool = True


class Quantized:
    """A pre-quantized operand: the (exact) values and the FP8 format they were cast to."""

    def __init__(self, value, fmt, granularity):
        self.value, self.fmt, self.granularity = value, fmt, granularity


class Turbo:
    """The fake: ``calls`` is the record of every GEMM, ``quantized`` that of every ``quantize_fp8``."""

    def __init__(self):
        self.calls, self.quantized, self.rows = [], [], []  # rows: the token count of every ``gemm_fp8`` call

    def operand_format(self, operand, config):
        """What Turbo's tensorwise ``gemm_fp8`` does to an operand: a pre-quantized one keeps its format, a plain one
        is quantized for the forward stage (E4M3 for E4M3 and HYBRID, E5M2 for E5M2)."""
        if isinstance(operand, Quantized):
            return operand.fmt
        return E5M2 if config.format == Format.E5M2 else E4M3

    def install(self, monkeypatch):
        turbo = self

        def quantize_fp8(x, out_dtype, granularity, **kw):
            turbo.quantized.append(out_dtype)
            return x.detach().clone(), torch.ones(())

        class QuantizedTensor:
            @classmethod
            def quantize(cls, hp, dest_dtype, granularity, **kw):
                data, _ = quantize_fp8(hp, dest_dtype, granularity)  # as the real one does
                return Quantized(data, dest_dtype, granularity)

        class Gemm(torch.autograd.Function):
            """``a @ b.T``: the autograd of the real ``gemm_fp8`` on plain tensors (forward E4M3, gradient by format)."""

            @staticmethod
            def forward(ctx, a, b, config):
                ctx.save_for_backward(a, b)
                ctx.config = config
                return a @ b.t()

            @staticmethod
            def backward(ctx, grad):
                a, b = ctx.saved_tensors
                cfg = ctx.config
                grad_fmt = E4M3 if cfg.format == Format.E4M3 else E5M2  # HYBRID: E5M2 in the backward stage
                turbo.calls.append(
                    (
                        "bwd",
                        dict(grad=grad_fmt, a=turbo.operand_format(a, cfg), b=turbo.operand_format(b, cfg)),
                    )
                )
                return grad @ b, grad.t() @ a, None

        def gemm_fp8(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None):
            config = config or Float8QuantConfig()
            turbo.rows.append((a.value if isinstance(a, Quantized) else a).shape[0])
            fmts = dict(a=turbo.operand_format(a, config), b=turbo.operand_format(b, config))
            av = a.value if isinstance(a, Quantized) else a
            bv = b.value if isinstance(b, Quantized) else b
            if isinstance(a, Quantized) or isinstance(b, Quantized) or trans_a or not trans_b:
                turbo.calls.append(("gemm", dict(fmts, trans_a=trans_a, trans_b=trans_b)))
                out = (av.t() if trans_a else av) @ (bv if not trans_b else bv.t())
            else:  # the linear's forward: autograd, so its backward is recorded when it runs
                turbo.calls.append(("fwd", dict(fmts)))
                out = Gemm.apply(av, bv, config)
            return out.to(out_dtype or out.dtype)

        def gemm_fp4(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None):
            turbo.calls.append(("fp4", dict(rows=a.shape[0])))
            return (a @ b.t()).to(out_dtype or a.dtype)

        ops = types.ModuleType("primus_turbo.pytorch.ops")
        ops.gemm_fp8, ops.gemm_fp4, ops.quantize_fp8 = gemm_fp8, gemm_fp4, quantize_fp8
        core = types.ModuleType("primus_turbo.pytorch.core")
        core.QuantizedTensor = QuantizedTensor
        lp = types.ModuleType("primus_turbo.pytorch.core.low_precision")
        lp.Float8QuantConfig, lp.Format, lp.ScalingGranularity = Float8QuantConfig, Format, ScalingGranularity
        lp.Float4QuantConfig = Float4QuantConfig
        lp.float8_e4m3, lp.float8_e5m2 = E4M3, E5M2
        pkgs = {name: types.ModuleType(name) for name in ("primus_turbo", "primus_turbo.pytorch")}
        for pkg in pkgs.values():
            pkg.__path__ = []
        for name, mod in {
            **pkgs,
            "primus_turbo.pytorch.ops": ops,
            "primus_turbo.pytorch.core": core,
            "primus_turbo.pytorch.core.low_precision": lp,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)
        return self


@pytest.fixture
def fake_turbo(monkeypatch):
    return Turbo().install(monkeypatch)


def hybrid_config():
    return Float8QuantConfig(format=Format.HYBRID, granularity=ScalingGranularity.TENSORWISE)


def float4(backward, fp8_config=None):
    """A Float4Linear (``in 16, out 8``) with the given backward, as ``TurboBackend.fp4`` converts a plain linear."""
    lin = nn.Linear(16, 8)
    lin.__class__ = tq.Float4Linear
    lin.fp4_config, lin.backward_precision, lin.fp8_backward_config = None, backward, fp8_config
    return lin


def reference_grads(lin, x):
    """The gradients of an unquantized ``nn.Linear`` with the same weights."""
    ref = nn.Linear(lin.in_features, lin.out_features)
    ref.load_state_dict(lin.state_dict())
    x = x.detach().clone().requires_grad_()
    ref(x).square().sum().backward()
    return x.grad, ref.weight.grad, ref.bias.grad


def reference_grads_of_sum(lin, x):
    """Like :func:`reference_grads` for the loss ``out.sum()``."""
    ref = nn.Linear(lin.in_features, lin.out_features)
    ref.load_state_dict(lin.state_dict())
    x = x.detach().clone().requires_grad_()
    ref(x).sum().backward()
    return x.grad, ref.weight.grad, ref.bias.grad


# ---------------------------------------------------------------- token padding
@pytest.mark.parametrize("tokens,multiple,expected", [(5, 8, 8), (8, 8, 8), (37, 32, 64), (1, 256, 256)])
def test_pad_tokens_pads_with_zero_rows_and_reports_the_real_count(tokens, multiple, expected):
    x = torch.randn(tokens, 4)
    padded, real = tq._pad_tokens(x, multiple)
    assert padded.shape == (expected, 4) and real == tokens
    assert torch.equal(padded[:tokens], x) and not padded[tokens:].any()
    if tokens == expected:
        assert padded is x  # aligned: no copy


def test_padding_is_exact_for_the_output_and_both_gradients():
    torch.manual_seed(0)
    x, w = torch.randn(5, 4, requires_grad=True), torch.randn(3, 4, requires_grad=True)
    padded, real = tq._pad_tokens(x, 8)
    padded.retain_grad()
    out = padded @ w.t()
    assert torch.equal(out[:real], x @ w.t())  # the real rows are the unpadded result
    g = torch.randn(8, 3)  # an arbitrary gradient on the padded outputs too
    out.backward(g)
    ref_x, ref_w = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    (ref_x @ ref_w.t()).backward(g[:real])
    torch.testing.assert_close(
        w.grad, ref_w.grad
    )  # the weight gradient is a sum over tokens: padded rows add 0
    torch.testing.assert_close(x.grad, ref_x.grad)


def test_fp4_forward_pads_tokens_to_the_AITER_multiple_and_cuts_them_off(fake_turbo):
    x, w = torch.randn(37, 16), torch.randn(8, 16)
    out = tq._fp4_forward(x, w, torch.float32, None)
    assert out.shape == (37, 8) and fake_turbo.calls == [("fp4", {"rows": 256})]  # the GEMM saw 256 rows
    torch.testing.assert_close(out, x @ w.t())


# ---------------------------------------------------------------- compute dtype
def test_compute_dtype_is_the_input_dtype_without_autocast_and_the_autocast_dtype_with_it(monkeypatch):
    lin = nn.Linear(4, 6)  # fp32 master weights
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    x2d, weight, dtype = tq._compute(x, lin)
    assert dtype == torch.float64 and x2d.dtype == weight.dtype == torch.float64 and x2d.shape == (6, 4)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type="cuda": True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type="cuda": torch.bfloat16)
    x2d, weight, dtype = tq._compute(x, lin)
    assert dtype == torch.bfloat16 and x2d.dtype == weight.dtype == torch.bfloat16  # as nn.Linear does


def test_compute_makes_a_chunk_of_a_modulation_output_contiguous():
    lin = nn.Linear(4, 6)
    chunk = torch.randn(3, 8).chunk(2, dim=-1)[1]  # a view with the strides of the full tensor
    assert not chunk.is_contiguous()
    assert tq._compute(chunk, lin)[0].is_contiguous()


# ---------------------------------------------------------------- bf16 backward against nn.Linear
@pytest.mark.parametrize("bias", [True, False])
def test_the_bf16_backward_matches_nn_linear(fake_turbo, bias):
    torch.manual_seed(0)
    lin = float4("bf16")
    if not bias:
        lin.bias = None
    x = torch.randn(3, 5, 16, requires_grad=True)  # 15 tokens: padded to 256 inside
    lin(x).square().sum().backward()
    ref = nn.Linear(16, 8, bias=bias)
    ref.weight.data.copy_(lin.weight)
    if bias:
        ref.bias.data.copy_(lin.bias)
    xr = x.detach().clone().requires_grad_()
    ref(xr).square().sum().backward()
    torch.testing.assert_close(x.grad, xr.grad)
    torch.testing.assert_close(lin.weight.grad, ref.weight.grad)
    if bias:
        torch.testing.assert_close(lin.bias.grad, ref.bias.grad)
    assert [
        c for c in fake_turbo.calls if c[0] in ("gemm", "bwd")
    ] == []  # the bf16 backward calls no FP8 GEMM


def test_a_frozen_weight_skips_its_gradient_gemm(fake_turbo):
    lin = float4("fp8", hybrid_config())
    lin.weight.requires_grad_(False)
    x = torch.randn(4, 16, requires_grad=True)
    lin(x).sum().backward()
    gemms = [c for c in fake_turbo.calls if c[0] == "gemm"]
    assert len(gemms) == 1 and gemms[0][1]["trans_a"] is False and lin.weight.grad is None  # dX only


# ---------------------------------------------------------------- the FP8 backward recipe, before and after the switch
def backward_recipe(fake_turbo):
    """The formats of the gradient GEMMs of the last backward: ``{(grad, W, x)}`` over its GEMM calls."""
    grads = [c[1] for c in fake_turbo.calls if c[0] == "gemm"]
    if grads:  # the pre-switch path: grad is operand a of both, W / x the other operand
        return {(g["a"], g["b"]) for g in grads}
    (bwd,) = [
        c[1] for c in fake_turbo.calls if c[0] == "bwd"
    ]  # the post-switch path: gemm_fp8's own backward
    return {(bwd["grad"], bwd["a"]), (bwd["grad"], bwd["b"])}


def test_fp8_backward_quantizes_the_gradient_as_e5m2_and_weight_and_activation_as_e4m3(fake_turbo):
    torch.manual_seed(0)
    lin = float4("fp8", hybrid_config())
    x = torch.randn(3, 5, 16, requires_grad=True)
    lin(x).square().sum().backward()
    # the gradient is quantized once, as E5M2, through Turbo's quantize_fp8
    assert fake_turbo.quantized == [E5M2]
    gemms = [c[1] for c in fake_turbo.calls if c[0] == "gemm"]
    assert len(gemms) == 2
    dx, dw = gemms
    assert (dx["a"], dx["b"], dx["trans_a"]) == (E5M2, E4M3, False)  # dX = grad @ W
    assert (dw["a"], dw["b"], dw["trans_a"]) == (E5M2, E4M3, True)  # dW = grad.T @ x
    # and with unquantized fakes the numbers are the plain linear's
    ref_x, ref_w, ref_b = reference_grads(lin, x)
    torch.testing.assert_close(x.grad, ref_x)
    torch.testing.assert_close(lin.weight.grad, ref_w)
    torch.testing.assert_close(lin.bias.grad, ref_b)


def test_the_recipe_is_the_same_after_the_switch(fake_turbo):
    torch.manual_seed(0)
    lin = float4("fp8", hybrid_config())
    x = torch.randn(4, 16, requires_grad=True)
    lin(x).square().sum().backward()
    before = backward_recipe(fake_turbo)
    fake_turbo.calls.clear()
    lin.fprop_override = (
        "fp8"  # fprop_switch_step reached: the forward runs gemm_fp8, whose autograd does the backward
    )
    x2 = x.detach().clone().requires_grad_()
    lin.weight.grad = None
    lin(x2).square().sum().backward()
    assert [c[0] for c in fake_turbo.calls] == [
        "fwd",
        "bwd",
    ]  # weight and activation quantized for the forward stage
    fwd, bwd = (c[1] for c in fake_turbo.calls)
    assert fwd == {"a": E4M3, "b": E4M3} and bwd == {"grad": E5M2, "a": E4M3, "b": E4M3}
    assert backward_recipe(fake_turbo) == before == {(E5M2, E4M3)}  # (gradient, weight or activation)
    torch.testing.assert_close(x2.grad, x.grad)


def test_the_fp8_config_of_the_backward_is_tensorwise_hybrid(monkeypatch, fake_turbo):
    cfg = tq._hybrid_tensorwise_fp8()
    assert cfg.format == Format.HYBRID and cfg.granularity == ScalingGranularity.TENSORWISE
    options.load({SECTION: {"linear": "mxfp4", "mxfp4_backward": "fp8"}})
    lin = nn.Linear(16, 8)
    tq.TurboBackend().fp4(prec.Precision.from_options())(lin)
    assert lin.backward_precision == "fp8" and lin.fp8_backward_config == cfg
    options.reset_for_tests()


# ---------------------------------------------------------------- Float8Linear
def float8(token_align=1, min_tokens=2):
    lin = nn.Linear(16, 8)
    lin.__class__ = tq.Float8Linear
    lin.config, lin.token_align, lin.min_tokens = hybrid_config(), token_align, min_tokens
    return lin


def test_mxfp8_zero_pads_tokens_and_the_result_is_the_unpadded_one(fake_turbo):
    lin = float8(token_align=32)
    x = torch.randn(37, 16, requires_grad=True)
    out = lin(x)
    assert fake_turbo.rows == [64] and out.shape == (37, 8)  # the GEMM saw 64 rows, the caller gets 37
    torch.testing.assert_close(out, F.linear(x, lin.weight, lin.bias))
    out.sum().backward()
    ref_x, ref_w, _ = reference_grads_of_sum(lin, x)
    torch.testing.assert_close(x.grad, ref_x)
    torch.testing.assert_close(lin.weight.grad, ref_w)  # the padded rows add nothing to the weight gradient


def test_a_single_token_skips_the_fp8_gemm(fake_turbo):
    lin = float8()
    x = torch.randn(1, 16)
    out = lin(x)
    assert not fake_turbo.calls  # tokens < min_tokens: the plain linear
    torch.testing.assert_close(out, F.linear(x, lin.weight, lin.bias))
    lin(torch.randn(2, 16))
    assert fake_turbo.calls  # two tokens reach the GEMM


def test_eval_bf16_runs_the_unquantized_forward_in_eval_mode_only(fake_turbo):
    lin = float8()
    lin.eval_bf16 = True
    x = torch.randn(4, 16)
    lin.eval()
    lin(x)
    assert not fake_turbo.calls
    lin.train()
    lin(x)
    assert fake_turbo.calls


# ---------------------------------------------------------------- the real Turbo on gfx950
def _gfx950_with_turbo():
    if not torch.cuda.is_available():
        return "no GPU"
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if "gfx950" not in arch:
        return f"not a gfx950 device ({arch or 'unknown'})"
    try:
        import primus_turbo.pytorch.ops  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        return f"Primus-Turbo does not import: {exc}"
    return None


_GPU_SKIP = _gfx950_with_turbo()

#: per case: minimum cosine of the output, of dX and of dW against bf16. The shapes are random, the floor catches what
#: a broken swap does (a wrong scale, layout or a lost gradient gives a cosine far below), not the format's rounding.
GPU_CASES = {
    "fp8": ({"linear": "fp8"}, (0.995, 0.99, 0.98)),
    "fp8-hybrid": ({"linear": "fp8", "fp8_format": "hybrid"}, (0.99, 0.99, 0.97)),
    "mxfp8": ({"linear": "mxfp8"}, (0.995, 0.99, 0.98)),
    "mxfp4": ({"linear": "mxfp4"}, (0.97, 0.95, 0.9)),
    "mxfp4-bwd-fp8": ({"linear": "mxfp4", "mxfp4_backward": "fp8"}, (0.97, 0.97, 0.95)),
    "mxfp4-bwd-bf16": ({"linear": "mxfp4", "mxfp4_backward": "bf16"}, (0.97, 0.9999, 0.9999)),
}

#: Cases whose backward is the plain bf16 backward of the saved operands: both modules get the same output gradient. With
#: the loss ``mean(out ** 2)`` the output gradient is ``2 * out / N``, so the MXFP4 forward's rounding is carried into dX
#: and dW (cosine about 0.99 against bf16, whatever the backward does) and a floor above that fails a correct backward.
#: With the same gradient the two backwards are the same bf16 GEMMs on the same operands. CPU emulation over 8 seeds, the
#: deficit 1 - cosine of dX / dW against that bf16 backward: the same GEMMs with another accumulation order 4.5e-6 /
#: 1.8e-5 at most, a tensorwise FP8 backward 6.8e-4 / 7.1e-4, an MXFP4 backward 1.4e-2 / 1.3e-2. The floors allow a deficit
#: of 1e-4: more than 5 times the accumulation-order deficit and 7 times less than the FP8 one.
SAME_OUTPUT_GRAD = {"mxfp4-bwd-bf16"}


def _cos(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@pytest.mark.skipif(_GPU_SKIP is not None, reason=_GPU_SKIP or "")
@pytest.mark.parametrize("case", list(GPU_CASES))
def test_turbo_linears_against_bf16(case):
    """One 512x512 linear in each mode, fp32 master weights under bf16 autocast (the production configuration), on 300
    tokens (not a multiple of 32 or 256: the padding runs) against an ``nn.Linear`` of the same weights."""
    opts, (cos_out, cos_dx, cos_dw) = GPU_CASES[case]
    options.load({SECTION: opts})
    try:
        p = prec.Precision.from_options()
        backend = tq.TurboBackend()
        try:
            backend.check(p)
        except RuntimeError as exc:
            pytest.skip(str(exc))
        torch.manual_seed(0)
        ref = nn.Linear(512, 512).cuda()
        lin = nn.Linear(512, 512).cuda()
        lin.load_state_dict(ref.state_dict())
        (backend.fp4(p) if p.linear == "mxfp4" else backend.fp8(p))(lin)
        x = torch.randn(300, 512, device="cuda")
        g = torch.randn(300, 512, device="cuda")  # the output gradient of the cases in SAME_OUTPUT_GRAD
        results = []
        for module in (ref, lin):
            xi = x.clone().requires_grad_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = module(xi)
            if case in SAME_OUTPUT_GRAD:
                out.backward(g.to(out.dtype))
            else:
                out.float().square().mean().backward()
            results.append((out.detach(), xi.grad, module.weight.grad))
        (r_out, r_dx, r_dw), (o, dx, dw) = results
        print(f"{case}: cos out {_cos(o, r_out):.6f} dx {_cos(dx, r_dx):.6f} dw {_cos(dw, r_dw):.6f}")
        assert _cos(o, r_out) >= cos_out, _cos(o, r_out)
        assert _cos(dx, r_dx) >= cos_dx, _cos(dx, r_dx)
        assert _cos(dw, r_dw) >= cos_dw, _cos(dw, r_dw)
    finally:
        options.reset_for_tests()
