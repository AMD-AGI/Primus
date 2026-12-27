###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Flux fused ops composed with the MXFP6 linear precision (``linear: mxfp6``).

CPU, tiny 256-aligned Flux, a fake Primus-Turbo with both the fused FLUX ops and an exact ``gemm_fp6`` (plain matmul).
Defended here: which keys the build hooks let through with ``linear: mxfp6``; the hook order (projection fusion 150,
fused ops 160, quantization 200); how many linears the quantization hook converts with and without the fused q/k/v
(the 418 -> 266 of the full model); that the fused attention projection reaches ``gemm_fp6`` as ONE GEMM per attention
stream; that the fused ops that need a plain BF16 linear (``fused_gelu``, ``fused_adaln``) are refused instead of
silently falling back; and that, with an exact GEMM, the composed model equals the unfused MXFP6 model (output and
gradients). The real kernels are checked on a GPU (the op-ran line of a run's log), not here.
"""

import collections
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")  # requires-diffusers

import torch.nn.functional as F  # noqa: E402

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.models.flux import (  # noqa: E402
    fused_forwards,
    fused_ops,
)
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.quantization import (  # noqa: E402
    test_mxfp6_precision as mx,
)

FLUX = "primus_diffusion_flux"
PREC = "primus_diffusion_precision"
HOOKS = ("projection_fusion", "flux_fused_ops", "quantization")
#: 256-aligned tiny Flux: width 2 x 128 = 256, MLP 1024, 1 double block and 2 single blocks
CFG = dict(
    in_channels=64,
    num_layers=1,
    num_single_layers=2,
    attention_head_dim=128,
    num_attention_heads=2,
    joint_attention_dim=256,
    pooled_projection_dim=256,
    axes_dims_rope=(16, 56, 56),
    guidance_embeds=False,
)
DUAL, SINGLE = CFG["num_layers"], CFG["num_single_layers"]


def flux(seed=0):
    torch.manual_seed(seed)
    return PrimusFluxTransformer(**CFG)


def batch(seed=0, b=2):
    g = torch.Generator().manual_seed(seed)
    latents = torch.randn(b, 16, 64, generator=g)
    cond = {
        "encoder_hidden_states": torch.randn(b, 6, 256, generator=g),
        "pooled_projections": torch.randn(b, 256, generator=g),
    }
    return latents, torch.rand(b, generator=g), cond


def install_turbo(monkeypatch, strict=False):
    """One fake ``primus_turbo`` with the fused FLUX ops (the fake of test_flux_fused_ops, ``gfx950`` true) and an exact
    ``gemm_fp6``; returns ``(fused_op_calls, gemm_calls)``. Default: the per-call CUDA / BF16 guard of the fused forwards is
    lifted (as in test_flux_fused_ops.cpu_calls) so the fake ops run on CPU in FP32. ``strict``: the production operand rule
    runs and the fake ops enforce Turbo's all-BF16 operand contract; only the device test is a stand-in (CPU counts as CUDA,
    and ``nn.LayerNorm`` returns FP32 under autocast, as it does on a GPU).
    """
    from tests.unit_tests.backends.diffusion.diffusers.models.flux import (
        test_flux_fused_ops as fo,
    )

    if strict:
        monkeypatch.setattr(fused_forwards, "_is_cuda", lambda x: True)
        layer_norm_forward = torch.nn.LayerNorm.forward

        def cuda_like_layer_norm(self, x):
            y = layer_norm_forward(self, x)
            return y.float() if torch.is_autocast_enabled("cpu") else y

        monkeypatch.setattr(torch.nn.LayerNorm, "forward", cuda_like_layer_norm)
    else:
        monkeypatch.setattr(
            fused_forwards, "fusable", lambda x, lin, tanh: tanh and fused_forwards.is_plain_linear(lin)
        )
        monkeypatch.setattr(fused_forwards, "_bf16_cuda", lambda x: True)
    fused_calls = fo.fake_turbo(monkeypatch, strict=strict)
    old_ops = sys.modules["primus_turbo.pytorch.ops"]
    old_utils = sys.modules["primus_turbo.pytorch.core.utils"]
    mx.install_fake_turbo(monkeypatch)  # replaces the primus_turbo modules: carry the fused ops over
    ops = sys.modules["primus_turbo.pytorch.ops"]
    for name in ("linear_gelu", "adaln_modulate", "gated_residual_adaln"):
        setattr(ops, name, getattr(old_ops, name))
    core = sys.modules["primus_turbo.pytorch.core"]
    core.utils = old_utils
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.utils", old_utils)

    def gemm_fp6(a, b, trans_a=False, trans_b=False, out_dtype=None, config=None, **kw):
        mx.calls.append((tuple(a.shape), tuple(b.shape), trans_a, trans_b, out_dtype, config))
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    ops.gemm_fp6 = gemm_fp6
    mx.calls.clear()
    return fused_calls, mx.calls


@pytest.fixture
def turbo_both(monkeypatch):
    return install_turbo(monkeypatch)


@pytest.fixture
def turbo_strict(monkeypatch):
    return install_turbo(monkeypatch, strict=True)


def build(model, **sections):
    """The three build hooks in order (what the trainer runs): returns the swap report of the quantization hook."""
    options.load(sections)
    models.load_all(strict=True)
    components.load_all()
    hooks = sorted((h for h in extension_points.model_build_hooks if h.name in HOOKS), key=lambda h: h.order)
    assert [h.name for h in hooks] == list(HOOKS) and [h.order for h in hooks] == [150, 160, 200]
    report = None
    for h in hooks:
        if h.applies(model, None):
            h.apply(model, None)
            if h.name == "quantization":
                report = h.last_report
    return report


X_PREC = {PREC: {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}}


def converted(report):
    return sorted(report.converted["mxfp6"])


# ---- which keys the build hooks let through with mxfp6 -------------------------------------------------


def test_unfused_mxfp6_counts_are_the_418_formula(fresh_options, turbo_both):
    """X: 12 per double block + 5 per single block converted; the filtered rest (report.filtered) is 2 + 1 per block and 8 outside."""
    model = flux()
    report = build(model, **X_PREC)
    assert len(converted(report)) == 12 * DUAL + 5 * SINGLE == 22  # 418 at 19 + 38 blocks
    assert report.filtered == 2 * DUAL + 1 * SINGLE + 8 == 12  # 84 at 19 + 38 blocks
    assert report.kept == 0  # nothing misaligned: the 0 kept of the log line
    assert not getattr(model, "_primus_fused_qkv", False)


def test_fused_qkv_and_dual_compose_and_cut_the_converted_count(fresh_options, turbo_both):
    """XF: to_qkv and to_added_qkv are converted instead of six projections; filtered count unchanged."""
    model = flux()
    report = build(model, **X_PREC, **{FLUX: {"fused_qkv": True, "fused_adaln_dual": True}})
    names = converted(report)
    assert len(names) == 8 * DUAL + 3 * SINGLE == 14  # 266 at 19 + 38 blocks
    assert report.filtered == 12  # 84 at 19 + 38 blocks, unchanged by the fusion
    assert report.kept == 0
    assert "transformer_blocks.0.attn.to_qkv" in names and "transformer_blocks.0.attn.to_added_qkv" in names
    assert "single_transformer_blocks.1.attn.to_qkv" in names
    assert not [n for n in names if n.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v", "add_q_proj")]
    for n in names:
        assert type(model.get_submodule(n)) is turbo.Float6Linear
    qkv = model.transformer_blocks[0].attn.to_qkv
    assert (qkv.in_features, qkv.out_features) == (256, 768)  # 3072 -> 9216 at full width
    assert model.transformer_blocks[0].attn.fused_projections is True
    assert fused_ops.is_bound(model.transformer_blocks[0])  # the dual-block forward is bound
    assert not fused_ops.is_bound(model.single_transformer_blocks[0])  # single blocks stay stock


@pytest.mark.parametrize(
    "keys",
    [
        {"fused_gelu": True},
        {"fused_adaln": True, "fused_gelu": True},
        {"fused_adaln_dual": True, "fused_gelu": True},
    ],
)
def test_gelu_and_adaln_stay_refused_with_mxfp6(fresh_options, turbo_both, keys):
    """linear_gelu / adaln_modulate need the stock BF16 nn.Linear: refused, never a silent per-call fallback."""
    with pytest.raises(ValueError, match="quantized precision"):
        build(flux(), **X_PREC, **{FLUX: keys})


def test_the_literal_four_key_arm_is_refused_at_build(fresh_options, turbo_both):
    four = {k: True for k in ("fused_qkv", "fused_gelu", "fused_adaln", "fused_adaln_dual")}
    with pytest.raises(ValueError, match="quantized precision"):
        build(flux(), **X_PREC, **{FLUX: four})


@pytest.mark.parametrize("linear", ["fp8", "mxfp8", "mxfp4"])
def test_other_quantized_modes_keep_every_refusal(fresh_options, turbo_both, linear):
    for key in ("fused_qkv", "fused_adaln_dual"):
        with pytest.raises(ValueError, match="quantized precision"):
            build(flux(), **{PREC: {"linear": linear}, FLUX: {key: True}})


def test_groups_are_still_refused_with_fused_qkv(fresh_options, turbo_both):
    with pytest.raises(ValueError, match="precision.groups"):
        build(flux(), **{PREC: {"linear": "mxfp6", "groups": {"qkv": "mxfp4"}}, FLUX: {"fused_qkv": True}})


def test_bf16_fused_arm_is_unchanged(fresh_options, turbo_both):
    """No precision block: the four fused keys without a precision block still build (the lift is mxfp6-only)."""
    model = flux()
    options.load(
        {FLUX: {"fused_qkv": True, "fused_gelu": True, "fused_adaln": True, "fused_adaln_dual": True}}
    )
    models.load_all(strict=True)
    components.load_all()
    for h in sorted(
        (h for h in extension_points.model_build_hooks if h.name in HOOKS[:2]), key=lambda h: h.order
    ):
        h.apply(model, None)
    assert all(
        fused_ops.is_bound(b) for b in list(model.transformer_blocks) + list(model.single_transformer_blocks)
    )


# ---- what runs: GEMM and fused-op call counts of one eager forward + backward, and exact equality --------------


def run(model, seed=0):
    latents, t, cond = batch(seed)
    out = model.predict(latents, t, cond)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_call_counts_and_equal_outputs_with_an_exact_gemm(fresh_options, turbo_both):
    fused_calls, gemm_calls = turbo_both
    x_model = flux(seed=3)
    build(x_model, **X_PREC)
    gemm_calls.clear()
    out_x, grads_x = run(x_model)
    assert (
        len(gemm_calls) == 12 * DUAL + 5 * SINGLE == 22
    )  # one forward GEMM per converted linear (no backward in the fake)
    assert fused_calls["gated_residual_adaln"] == 0 and fused_calls["linear_gelu"] == 0

    options.reset_for_tests()
    fused_calls.clear()
    f_model = flux(seed=3)
    build(f_model, **X_PREC, **{FLUX: {"fused_qkv": True, "fused_adaln_dual": True}})
    gemm_calls.clear()
    out_f, grads_f = run(f_model)
    assert (
        len(gemm_calls) == 8 * DUAL + 3 * SINGLE == 14
    )  # 152 fewer forward GEMMs per step at 19 + 38 blocks
    assert (
        collections.Counter(tuple(c[1]) for c in gemm_calls)[(768, 256)] == 2 * DUAL + SINGLE
    )  # the fused projections
    assert fused_calls["gated_residual_adaln"] == DUAL  # one per double block, 19 at full size
    assert (
        fused_calls["linear_gelu"] == 0 and fused_calls["adaln_modulate"] == 0
    )  # keys off: not bound, not called

    torch.testing.assert_close(out_f, out_x, rtol=1e-4, atol=1e-6)
    # a fused q/k/v gradient is the row-concatenation of the three stock gradients; every other gradient is equal
    fused_names = {
        "to_qkv": ("to_q", "to_k", "to_v"),
        "to_added_qkv": ("add_q_proj", "add_k_proj", "add_v_proj"),
    }
    checked = 0
    for name, g in grads_f.items():
        head, _, tail = name.rpartition(".")
        prefix, _, leaf = head.rpartition(".")
        if leaf in fused_names:
            parts = [grads_x[f"{prefix}.{p}.{tail}"] for p in fused_names[leaf]]
            torch.testing.assert_close(g, torch.cat(parts, 0), rtol=1e-3, atol=1e-5, msg=name)
        else:
            torch.testing.assert_close(g, grads_x[name], rtol=1e-3, atol=1e-5, msg=name)
        checked += 1
    assert checked == len(grads_f) > 40
    # every stock projection gradient of X was consumed by a fused one
    consumed = sum(1 for n in grads_f if n.rpartition(".")[0].rpartition(".")[2] in fused_names)
    assert consumed == 2 * (2 * DUAL + SINGLE)  # weight and bias of each fused projection


def test_fp32_masters_under_bf16_autocast_compose_with_mxfp6_and_the_op_gets_bf16_operands(
    fresh_options, turbo_strict
):
    """The default precision of the trainer (FP32 master weights under BF16 autocast) with ``linear: mxfp6``: the fused dual
    block's op takes BF16 operands only (the fake enforces it), the call is cast by the operand rule and not a fallback, and
    the model agrees with the unfused MXFP6 model to BF16 rounding, outputs and FP32 gradients."""
    fused_calls, _gemm_calls = turbo_strict

    def run_autocast(model, seed=0):
        latents, t, cond = batch(seed)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model.predict(latents, t, cond)
        out.float().pow(2).mean().backward()
        return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    x_model = flux(seed=3)
    build(x_model, **X_PREC)
    out_x, grads_x = run_autocast(x_model)
    options.reset_for_tests()
    fused_calls.clear()
    f_model = flux(seed=3)
    build(f_model, **X_PREC, **{FLUX: {"fused_qkv": True, "fused_adaln_dual": True}})
    assert all(p.dtype == torch.float32 for p in f_model.parameters())  # the masters stay FP32
    out_f, grads_f = run_autocast(f_model)
    assert fused_calls["gated_residual_adaln"] == DUAL  # the op ran on every double block: no silent fallback

    def close(got, want):
        return (got.float() - want.float()).norm() <= 0.05 * want.float().norm() + 1e-6

    assert close(out_f, out_x)
    assert all(g.dtype == torch.float32 for g in grads_f.values())
    assert all(torch.isfinite(g).all() for g in grads_f.values())
    shared = [n for n in grads_f if n in grads_x]
    assert len(shared) > 30 and all(close(grads_f[n], grads_x[n]) for n in shared), [
        n for n in shared if not close(grads_f[n], grads_x[n])
    ]
