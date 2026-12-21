###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_flux.fused_ln_modulate`` composed with the MXFP6 linear precision (``linear: mxfp6``).

Same CPU setup as ``test_flux_fused_mxfp6_compose`` (tiny 256-aligned Flux, a fake Primus-Turbo with the fused FLUX ops and an
exact ``gemm_fp6``) plus the fake ``adaln_modulate_bsh_alias`` of ``test_flux_fused_ln_modulate``. Defended: the build
refusal lets the key through with ``linear: mxfp6`` and nothing else; the key does not change which linears are converted or how
many GEMMs run (every linear stays a module call, one ``gemm_fp6`` each: no ``linear_gelu``, no dissolved linear); on its own and
with ``fused_qkv`` + ``fused_adaln_dual`` the model equals the unfused MXFP6 model (output and gradients, exact GEMM); the refusals
of the bf16-only paths (``fused_gelu``, ``fused_adaln``) and of every other quantized precision stay, alone and with this key.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")  # requires-diffusers

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import fused_ops  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import turbo  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_ln_modulate import (  # noqa: E402
    OP,
    install_bsh_ops,
)
from tests.unit_tests.backends.diffusion.diffusers.models.flux.test_flux_fused_mxfp6_compose import (  # noqa: F401  (a fixture); noqa: E402
    DUAL,
    FLUX,
    PREC,
    SINGLE,
    X_PREC,
    build,
    converted,
    flux,
    run,
    turbo_both,
)

MOD = {FLUX: {"fused_ln_modulate": True}}


@pytest.fixture
def turbo_all(monkeypatch, turbo_both):  # noqa: F811
    """``turbo_both`` plus the fake ``adaln_modulate_bsh_alias``; returns ``(fused_op_calls, gemm_calls)``."""
    fused_calls, gemm_calls = turbo_both
    install_bsh_ops(monkeypatch, fused_calls)
    return fused_calls, gemm_calls


def assert_same_model(got, want, fused_names=None):
    out_g, grads_g = got
    out_w, grads_w = want
    torch.testing.assert_close(out_g, out_w, rtol=1e-4, atol=1e-6)
    for name, g in grads_g.items():
        if fused_names and name in fused_names:
            g_w = fused_names[name](grads_w)
        else:
            g_w = grads_w[name]
        torch.testing.assert_close(g, g_w, rtol=1e-3, atol=1e-5, msg=name)


def test_the_key_alone_keeps_every_linear_and_gemm_and_matches_the_unfused_model(fresh_options, turbo_all):
    fused_calls, gemm_calls = turbo_all
    x_model = flux(seed=3)
    build(x_model, **X_PREC)
    gemm_calls.clear()
    want = run(x_model)
    assert len(gemm_calls) == 12 * DUAL + 5 * SINGLE == 22 and fused_calls[OP] == 0

    options.reset_for_tests()
    fused_calls.clear()
    model = flux(seed=3)
    report = build(model, **X_PREC, **MOD)
    assert (
        len(converted(report)) == 22 and report.kept == 0 and report.filtered == 12
    )  # the same 418 / 84 at full size
    single = model.single_transformer_blocks[0]
    assert fused_ops.is_bound(single) and fused_ops.is_bound(model.transformer_blocks[0])
    for lin in (single.proj_mlp, single.proj_out, single.attn.to_q, single.attn.to_k, single.attn.to_v):
        assert (
            type(lin) is turbo.Float6Linear
        )  # the single block is diffusers' forward: its linears are module calls
    gemm_calls.clear()
    got = run(model)
    assert len(gemm_calls) == 22  # one gemm_fp6 per converted linear, as unfused
    assert fused_calls[OP] == 4 * DUAL + SINGLE == 6 and fused_calls["linear_gelu"] == 0
    assert (
        fused_calls["gated_residual_adaln"] == 0
    )  # the dual key is off: the key took all four norms of the dual block
    assert_same_model(got, want)


def test_the_key_composes_with_fused_qkv_and_fused_adaln_dual(fresh_options, turbo_all):
    """XF + the key: the dual op keeps norm2 / norm2_context, the key takes norm1 / norm1_context and the single norm."""
    fused_calls, gemm_calls = turbo_all
    x_model = flux(seed=4)
    build(x_model, **X_PREC)
    want = run(x_model)

    options.reset_for_tests()
    fused_calls.clear()
    model = flux(seed=4)
    report = build(
        model, **X_PREC, **{FLUX: {"fused_qkv": True, "fused_adaln_dual": True, "fused_ln_modulate": True}}
    )
    assert (
        len(converted(report)) == 8 * DUAL + 3 * SINGLE == 14
    )  # 266 at full size: the key does not change XF's count
    gemm_calls.clear()
    got = run(model)
    assert len(gemm_calls) == 14
    assert (
        fused_calls[OP] == 2 * DUAL + SINGLE == 4
    )  # norm1 + norm1_context per dual block, the single norm (76 at full size)
    assert fused_calls["gated_residual_adaln"] == DUAL  # norm2 / norm2_context stay with the dual op
    assert fused_calls["linear_gelu"] == 0 and fused_calls["adaln_modulate"] == 0
    fused = {"to_qkv": ("to_q", "to_k", "to_v"), "to_added_qkv": ("add_q_proj", "add_k_proj", "add_v_proj")}

    def rows(name):
        head, _, tail = name.rpartition(".")
        prefix, _, leaf = head.rpartition(".")
        return lambda grads: torch.cat([grads[f"{prefix}.{p}.{tail}"] for p in fused[leaf]], 0)

    names = {n: rows(n) for n in got[1] if n.rpartition(".")[0].rpartition(".")[2] in fused}
    assert len(names) == 2 * (2 * DUAL + SINGLE)
    assert_same_model(got, want, names)


def test_the_bf16_only_paths_and_other_precisions_stay_refused(fresh_options, turbo_all):
    """``linear_gelu`` / ``adaln_modulate`` need the stock BF16 nn.Linear: refused with mxfp6, alone or with this key; every other
    quantized precision and a mixed-mode layer group keep the refusal for the key itself."""
    for keys in (
        {"fused_gelu": True, "fused_ln_modulate": True},
        {"fused_gelu": True, "fused_adaln": True, "fused_ln_modulate": True},
        {"fused_adaln": True, "fused_gelu": True, "fused_adaln_dual": True, "fused_ln_modulate": True},
    ):
        with pytest.raises(ValueError, match="quantized precision"):
            build(flux(), **X_PREC, **{FLUX: keys})
        options.reset_for_tests()
    for linear in ("fp8", "mxfp8", "mxfp4"):
        with pytest.raises(ValueError, match="quantized precision"):
            build(flux(), **{PREC: {"linear": linear}, FLUX: {"fused_ln_modulate": True}})
        options.reset_for_tests()
    with pytest.raises(ValueError, match="only the keys without a linear inside"):
        build(
            flux(),
            **{PREC: {"linear": "mxfp6", "groups": {"qkv": "mxfp4"}}, FLUX: {"fused_ln_modulate": True}},
        )
