###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Flux out-projection fusions: ``mxfp6_shared_grad_pack`` (+ ``_bias``), ``mxfp6_gate_mul_pack`` (+ ``_bias``),
``mxfp6_single_linear2_cat``, ``mxfp6_joint_proj``.

CPU: config validation (defaults off, the keys, each key's prerequisite, fp6), the trainer passes
the keys, the build-time eligibility reasons, the per-call plan (the shared gradient pack must serve fc2 and the
out-projection in one layout), the gate shape check.

GPU: each Function against the composition of the separate MXFP6 Functions it replaces (``MXFP6MLPFunction`` +
``MXFP6LinearFunction`` summed / gated / with the residual; two ``MXFP6LinearFunction`` + ``torch.cat``) -- forward
and every gradient bit for bit, except the bias gradients taken from the packer's column sums (another summation
order) -- at the MXFP6 and the MXFP4 backward, on the AITER blob (narrow widths) and the tilescale kernels (Flux
widths); the two-segment GEMM path (Flux single-block shape) within bf16 rounding of the two-GEMM path and with the
same packs in the backward; ``main_grad`` accumulation; the Flux single block and joint attention modules with
every key set (bitwise where the arithmetic is the same), eager and compiled.
"""

import functools
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.unit_tests.backends.megatron.conftest import requires_mxfp6

mx = pytest.importorskip(
    "primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local",
    reason="needs a Primus-Turbo with the MXFP6 op layer",
)
fm = pytest.importorskip(
    "primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions",
    reason="needs a Primus-Turbo with the MXFP6 op layer",
)

BWD4 = mx.DGRAD_FP4 | mx.WGRAD_FP4


def _diffusion_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.common.config import (
        BaseDiffusionConfig,
    )

    defaults = dict(
        hidden_size=256,
        num_attention_heads=2,
        num_layers=1,
        params_dtype=torch.bfloat16,
        transformer_impl="local",
        fp6="mxfp6",
    )
    defaults.update(overrides)
    return BaseDiffusionConfig(**defaults)


RECIPE_KEYS = dict(
    mxfp6_fused_mlp=True,
    mxfp6_shared_grad_pack=True,
    mxfp6_gate_mul_pack=True,
    mxfp6_gate_mul_pack_bias=True,
    mxfp6_single_linear2_cat=True,
    mxfp6_joint_proj=True,
)


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_off(self):
        cfg = _diffusion_config()
        for key in RECIPE_KEYS:
            assert not getattr(cfg, key), key
        assert not cfg.mxfp6_shared_grad_pack_bias

    def test_recipe_keys(self):
        _diffusion_config(**RECIPE_KEYS)

    @pytest.mark.parametrize(
        "key,needs",
        [
            ("mxfp6_shared_grad_pack", "mxfp6_fused_mlp"),
            ("mxfp6_shared_grad_pack_bias", "mxfp6_shared_grad_pack"),
            ("mxfp6_gate_mul_pack", "mxfp6_shared_grad_pack"),
            ("mxfp6_gate_mul_pack_bias", "mxfp6_gate_mul_pack"),
            ("mxfp6_single_linear2_cat", "mxfp6_gate_mul_pack"),
        ],
    )
    def test_prerequisites(self, key, needs):
        # The key's whole prerequisite chain on, except `needs`.
        chain = ["mxfp6_fused_mlp", "mxfp6_shared_grad_pack", "mxfp6_gate_mul_pack"]
        keys = {k: True for k in chain[: chain.index(needs) + 1] if k != needs}
        keys[key] = True
        with pytest.raises(ValueError, match=f"{key} needs {needs}"):
            _diffusion_config(**keys)

    @pytest.mark.parametrize("key", ["mxfp6_joint_proj", "mxfp6_shared_grad_pack"])
    def test_needs_fp6(self, key):
        with pytest.raises(ValueError, match="needs fp6"):
            _diffusion_config(fp6=None, mxfp6_fused_mlp=key == "mxfp6_shared_grad_pack", **{key: True})

    def test_gate_mul_pack_refuses_the_shared_pack_bias(self):
        with pytest.raises(ValueError, match="cannot both be set"):
            _diffusion_config(**dict(RECIPE_KEYS, mxfp6_shared_grad_pack_bias=True))

    def test_trainer_passes_the_keys(self):
        import inspect

        from primus.backends.megatron import flux_pretrain_trainer

        src = inspect.getsource(flux_pretrain_trainer)
        for key in list(RECIPE_KEYS)[1:] + ["mxfp6_shared_grad_pack_bias"]:
            assert f'"{key}": getattr(params, "{key}"' in src
            assert f'                "{key}",\n' in src


@pytest.fixture(autouse=True)
def _hybrid_plan(hybrid_plan):
    """The recipe's opt-in: tilescale (and so the two-segment GEMM) is planned where Turbo's FLYDSL_HYBRID backend is the
    resolved one."""


def _linear(cls, n, k, tilescale="auto", bias=False, prec=0):
    lin = object.__new__(cls)
    torch.nn.Module.__init__(lin)
    lin.weight = torch.nn.Parameter(torch.zeros(n, k))
    lin.bias = torch.nn.Parameter(torch.zeros(n)) if bias else None
    lin._mxfp6_operand_layout = tilescale
    lin._mxfp6_bwd_precision = prec
    lin._mxfp6_fwd_fp4 = False
    lin._mxfp6_fwd_fp4_healed = False
    return lin


def _mlp(k, f, tilescale="auto", prec=0):
    mlp = object.__new__(mx.MXFP6FusedMLP)
    torch.nn.Module.__init__(mlp)
    mlp.linear_fc1 = _linear(mx.MXFP6ColumnParallelLinear, f, k, tilescale, True, prec)
    mlp.linear_fc2 = _linear(mx.MXFP6RowParallelLinear, k, f, tilescale, True, prec)
    mlp.config = SimpleNamespace()
    return mlp


class TestEligibility:
    def test_mlp_proj_reasons(self):
        mlp, proj = _mlp(256, 1024), _linear(mx.MXFP6RowParallelLinear, 256, 256)
        assert fm.mlp_proj_unusable_reason(mlp, proj) == ""
        assert "MXFP6FusedMLP" in fm.mlp_proj_unusable_reason(SimpleNamespace(), proj)
        assert "row-parallel" in fm.mlp_proj_unusable_reason(mlp, torch.nn.Linear(4, 4))
        biased = _linear(mx.MXFP6RowParallelLinear, 256, 256, bias=True)
        assert "bias" in fm.mlp_proj_unusable_reason(mlp, biased)
        blob = _linear(mx.MXFP6RowParallelLinear, 256, 256, tilescale="aiter")
        assert "layout" in fm.mlp_proj_unusable_reason(mlp, blob)

    def test_joint_proj_reasons(self):
        a = _linear(mx.MXFP6RowParallelLinear, 256, 256)
        assert fm.joint_proj_unusable_reason(a, _linear(mx.MXFP6RowParallelLinear, 256, 256)) == ""
        assert "shape" in fm.joint_proj_unusable_reason(a, _linear(mx.MXFP6RowParallelLinear, 512, 256))
        assert "layout" in fm.joint_proj_unusable_reason(
            a, _linear(mx.MXFP6RowParallelLinear, 256, 256, "aiter")
        )
        assert "row-parallel" in fm.joint_proj_unusable_reason(a, torch.nn.Linear(4, 4))

    def test_plan_needs_one_gradient_layout(self):
        mlp, proj = _mlp(256, 1024, prec=BWD4), _linear(mx.MXFP6RowParallelLinear, 256, 256, prec=BWD4)
        x, o = torch.zeros(64, 8, 256), torch.zeros(64, 8, 256)
        assert fm._mlp_proj_plan(mlp, proj, x, o) is not None
        # fc2 dgrad / wgrad in MXFP4, the out-projection's in MXFP6: two packs would be needed.
        proj6 = _linear(mx.MXFP6RowParallelLinear, 256, 256, prec=0)
        assert fm._mlp_proj_plan(mlp, proj6, x, o) is None
        assert fm._mlp_proj_plan(mlp, proj, x, torch.zeros(32, 8, 256)) is None  # rows differ

    def test_cat_off_reasons(self):
        """Why the two-segment GEMM is off for a call (warned once per reason) and, from the modules alone, for a
        block (warned when it is built): AITER's layout (policy or plan), no kernel for the shape, no residual.
        """
        k, f, s, b = 3072, 12288, 512, 32  # the shape the two-segment kernel serves
        mlp, proj = _mlp(k, f), _linear(mx.MXFP6RowParallelLinear, k, k)
        x, o, res, gate = torch.zeros(s, b, k), torch.zeros(s, b, k), torch.zeros(s, b, k), torch.zeros(b, k)
        plan = fm._mlp_proj_plan(mlp, proj, x, o)
        reason = functools.partial(fm._linear2_cat_unusable_reason, plan, mlp, x, o)
        assert reason(gate, res) == ""
        assert reason(gate, None) == "no residual"
        assert fm.linear2_cat_policy_reason(mlp, proj) == ""
        amlp, aproj = _mlp(k, f, "aiter"), _linear(mx.MXFP6RowParallelLinear, k, k, "aiter")
        aplan = fm._mlp_proj_plan(amlp, aproj, x, o)
        assert "'aiter' / 'aiter' layouts" in fm._linear2_cat_unusable_reason(aplan, amlp, x, o, gate, res)
        assert "AITER's layout" in fm.linear2_cat_policy_reason(amlp, aproj)
        # 64 sequence rows (2048 GEMM rows): below every row count the two-segment kernel serves
        x2, o2, r2 = torch.zeros(64, b, k), torch.zeros(64, b, k), torch.zeros(64, b, k)
        plan2 = fm._mlp_proj_plan(mlp, proj, x2, o2)
        assert "no two-segment kernel" in fm._linear2_cat_unusable_reason(plan2, mlp, x2, o2, gate, r2)
        with pytest.warns(UserWarning, match="the gated-residual fusion. is off here: test reason"):
            fm._warn_cat_off("test reason")

    def test_gated_call_warns_when_the_cat_is_off(self, monkeypatch):
        """mlp_proj_gated under mxfp6_single_linear2_cat on AITER's layout: the unfused Function and a warning."""
        k, f, s, b = 3072, 12288, 512, 32
        mlp, proj = _mlp(k, f, "aiter"), _linear(mx.MXFP6RowParallelLinear, k, k, "aiter")
        mlp.config = SimpleNamespace(mxfp6_single_linear2_cat=True, mxfp6_gate_mul_pack_bias=False)
        for lin in (mlp.linear_fc1, mlp.linear_fc2, proj):
            lin._mxfp6_fuse_wgrad, lin._mxfp6_overwrite_allowed, lin._mxfp6_fused_small_grads = (
                False,
                False,
                False,
            )
        seen = []

        def fake_apply(*args):
            seen.append(args[8])  # the residual slot: None when unfused
            return torch.zeros(s, b, k), None

        monkeypatch.setattr(fm.MXFP6GatedMLPProjFunction, "apply", fake_apply)
        x, o, res, gate = torch.zeros(s, b, k), torch.zeros(s, b, k), torch.ones(s, b, k), torch.zeros(b, k)
        with pytest.warns(UserWarning, match="two-segment GEMM .the gated-residual fusion. is off here"):
            out = fm.mlp_proj_gated(mlp, proj, x, o, gate, res)
        assert seen == [None] and torch.equal(out, res)

    def test_older_turbo_means_no_shared_pack_and_no_two_segment_gemm(self, monkeypatch):
        k, f, s, b = 3072, 12288, 512, 32
        mlp, proj = _mlp(k, f), _linear(mx.MXFP6RowParallelLinear, k, k)
        x, o, res, gate = torch.zeros(s, b, k), torch.zeros(s, b, k), torch.zeros(s, b, k), torch.zeros(b, k)
        plan = fm._mlp_proj_plan(mlp, proj, x, o)
        monkeypatch.setattr(fm, "mxfp6_cat_supported", None)
        assert "no two-segment GEMM" in fm._linear2_cat_unusable_reason(plan, mlp, x, o, gate, res)
        monkeypatch.setattr(fm, "mxfp6_shared_pack_layout", None)
        assert "mxfp6_shared_pack_layout" in fm.mlp_proj_unusable_reason(mlp, proj)

    def test_gate_mul_pack_reasons(self, monkeypatch):
        mlp = _mlp(256, 1024)
        assert fm.gate_mul_pack_unusable_reason(mlp) == ""
        mlp.linear_fc2.bias = None
        assert "no bias" in fm.gate_mul_pack_unusable_reason(mlp)
        monkeypatch.setattr(fm, "quantize_mxfp6_gate_mul", None)
        assert "gate prologue" in fm.gate_mul_pack_unusable_reason(mlp)

    def test_per_call_fallbacks_warn_once(self, monkeypatch):
        monkeypatch.setattr(fm, "_FALLBACK_WARNED", set())
        a, b = _linear(mx.MXFP6RowParallelLinear, 256, 256), _linear(mx.MXFP6RowParallelLinear, 256, 256)
        with pytest.warns(UserWarning, match="mxfp6_joint_proj is set, but this call runs the separate"):
            assert fm.mxfp6_joint_proj(a, b, torch.zeros(64, 8, 256).transpose(0, 1), 32) is None
        with pytest.warns(UserWarning, match="not a multiple of 256"):
            assert fm.mxfp6_joint_proj(a, b, torch.zeros(48, 2, 256), 24) is None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert fm.mxfp6_joint_proj(a, b, torch.zeros(48, 2, 256), 24) is None  # reported once
        # fc2's gradient packs in MXFP4, the out-projection's in MXFP6: the shared pack falls back
        mlp, proj6 = _mlp(256, 1024, prec=BWD4), _linear(mx.MXFP6RowParallelLinear, 256, 256, prec=0)
        mlp.config = SimpleNamespace(mxfp6_shared_grad_pack_bias=False)
        x = torch.zeros(64, 8, 256)
        with pytest.warns(
            UserWarning, match="mxfp6_shared_grad_pack is set, but this call runs the separate"
        ):
            assert fm.mlp_proj_shared(mlp, proj6, x, x) is None

    def test_gate_shape(self):
        x = torch.zeros(64, 8, 256)
        assert fm._gate_ok(torch.zeros(8, 256), x)
        assert not fm._gate_ok(torch.zeros(6, 256), torch.zeros(64, 6, 256))  # not a power of two
        assert not fm._gate_ok(torch.zeros(8, 128), x)
        assert not fm._gate_ok(torch.zeros(1, 8, 256), x)


# ---------------------------------------------------------------------------
# The Functions (GPU)
# ---------------------------------------------------------------------------


def _rnd(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).cuda()


# (S, B, hidden K, MLP width F): narrow widths run on the AITER blob, Flux widths on the tilescale kernels.
NARROW = (64, 8, 256, 1024)
FLUX = (64, 8, 3072, 12288)
CAT = (512, 32, 3072, 12288)  # the shape the two-segment kernel serves


def _single_inputs(shape, seed=0):
    s, b, k, f = shape
    return dict(
        x=_rnd(s, b, k, seed=seed),
        w1=_rnd(f, k, seed=seed + 1, scale=k**-0.5),
        b1=_rnd(f, seed=seed + 2, scale=0.1),
        w2=_rnd(k, f, seed=seed + 3, scale=f**-0.5),
        o=_rnd(s, b, k, seed=seed + 4),
        wp=_rnd(k, k, seed=seed + 5, scale=k**-0.5),
        b2=_rnd(k, seed=seed + 6, scale=0.1),
        table=_rnd(b, 3 * k, seed=seed + 7, scale=0.5),
        res=_rnd(s, b, k, seed=seed + 8),
        dy=_rnd(s, b, k, seed=seed + 9),
    )


_SINGLE_LEAVES = ("x", "w1", "b1", "w2", "o", "wp", "b2", "table", "res")


def _plan(shape, tilescale, prec):
    s, b, k, f = shape
    m = s * b
    mlp = mx._mlp_layouts(tilescale, m, k, f, k, prec | (prec << 3))
    proj = mx._linear_layouts(tilescale, m, k, k, False, prec)
    return mlp, proj


def _fargs(tilescale, prec):
    """The Functions' (operand-layout policy, MLP precision, out-projection precision) arguments."""
    return tilescale, prec | (prec << 3), prec


def _leaves(d, names):
    return [d[n].clone().requires_grad_(True) for n in names]


def _grads(out, dy, leaves):
    out.backward(dy)
    return [out.detach()] + [None if t.grad is None else t.grad.clone() for t in leaves]


def _separate(d, shape, tilescale, prec, gated=True):
    """The block as the separate MXFP6 Functions and tensor ops compose it."""
    s, b, k, f = shape
    x, w1, b1, w2, o, wp, b2, table, res = _leaves(d, _SINGLE_LEAVES)
    gate = table[:, 2 * k :]
    mlp = mx.MXFP6MLPFunction.apply(
        x, w1, b1, w2, mx.WGRAD_RETURN, mx.WGRAD_RETURN, True, tilescale, prec | (prec << 3)
    )[0]
    proj = mx.MXFP6LinearFunction.apply(o, wp, None, mx.WGRAD_RETURN, True, tilescale, prec)[0]
    h = mlp + b2 + proj
    out = res + gate * h if gated else h
    return _grads(out, d["dy"], [x, w1, b1, w2, o, wp, b2, table, res])


def _modes():
    return (mx.WGRAD_RETURN,) * 3


def _shared(d, shape, tilescale, prec, own_b2=False):
    x, w1, b1, w2, o, wp, b2, table, res = _leaves(d, _SINGLE_LEAVES)
    out = fm.MXFP6MLPProjFunction.apply(
        x, w1, b1, w2, o, wp, b2 if own_b2 else None, *_modes(), True, *_fargs(tilescale, prec)
    )
    h = out[0] + (b2.detach() if own_b2 else b2) + out[1]
    return _grads(h, d["dy"], [x, w1, b1, w2, o, wp, b2, table, res])


def _gated(d, shape, tilescale, prec, b2_from_pack=False, cat=False):
    k = shape[2]
    x, w1, b1, w2, o, wp, b2, table, res = _leaves(d, _SINGLE_LEAVES)
    gate = table[:, 2 * k :]
    out = fm.MXFP6GatedMLPProjFunction.apply(
        x,
        w1,
        b1,
        w2,
        o,
        wp,
        b2,
        gate,
        res if cat else None,
        *_modes(),
        True,
        *_fargs(tilescale, prec),
        b2_from_pack,
    )
    y = out[0] if cat else res + out[0]
    return _grads(y, d["dy"], [x, w1, b1, w2, o, wp, b2, table, res]), out[1].detach()


NAMES = ("out", "x", "w1", "b1", "w2", "o", "wp", "b2", "gate table", "residual")


def _assert_bitwise(a, b, skip=()):
    for name, u, v in zip(NAMES, a, b):
        if name in skip:
            continue
        assert (u is None) == (v is None), name
        if u is not None:
            assert torch.equal(u, v), name


def _close(a, b, tol=1e-2):
    rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
    assert rel < tol, rel.item()


CASES = [(NARROW, "aiter", 0), (NARROW, "aiter", BWD4), (FLUX, "auto", 0), (FLUX, "auto", BWD4)]


@requires_mxfp6
class TestSingleBlockFunctionsGPU:
    @pytest.mark.parametrize("shape,tilescale,prec", CASES)
    def test_shared_pack_is_the_separate_functions(self, shape, tilescale, prec):
        d = _single_inputs(shape)
        sep = _separate(d, shape, tilescale, prec, gated=False)
        _assert_bitwise(_shared(d, shape, tilescale, prec), sep)
        # fc2's bias gradient from the pack's column sums: another summation order.
        own = _shared(d, shape, tilescale, prec, own_b2=True)
        _assert_bitwise(own, sep, skip=("b2",))
        _close(own[7], sep[7])

    @pytest.mark.parametrize("shape,tilescale,prec", CASES)
    def test_gated_is_the_separate_functions(self, shape, tilescale, prec):
        d = _single_inputs(shape, seed=20)
        sep = _separate(d, shape, tilescale, prec)
        gated, _ = _gated(d, shape, tilescale, prec)
        _assert_bitwise(gated, sep)
        from_pack, _ = _gated(d, shape, tilescale, prec, b2_from_pack=True)
        _assert_bitwise(from_pack, sep, skip=("b2",))
        _close(from_pack[7], sep[7])

    @pytest.mark.parametrize("prec", [0, BWD4])
    def test_two_segment_gemm(self, prec):
        d = _single_inputs(CAT, seed=40)
        two, h_two = _gated(d, CAT, "auto", prec, b2_from_pack=True)
        one, h_one = _gated(d, CAT, "auto", prec, b2_from_pack=True, cat=True)
        # proj + fc2 summed in one accumulator and rounded once: bf16 rounding apart.
        torch.testing.assert_close(h_one, h_two, rtol=2e-2, atol=2e-2 * h_two.abs().max().item())
        torch.testing.assert_close(one[0], two[0], rtol=2e-2, atol=2e-2 * two[0].abs().max().item())
        # The backward packs the same gate * dy: every gradient but the gate's (it reads h) is the same.
        _assert_bitwise(one, two, skip=("out", "gate table"))
        _close(one[8], two[8])

    def test_two_segment_gemm_is_its_kernel(self):
        """The fused forward is exactly the Turbo op on the forward packs (fc2's bias, the gate view, the residual)."""
        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.kernels.gemm.gemm_fp6_cat_impl import (
            gemm_fp6_cat_out_impl,
        )

        d = _single_inputs(CAT, seed=41)
        s, b, k, f = CAT
        mlp_l, proj_l = _plan(CAT, "auto", 0)
        gate = d["table"][:, 2 * k :]
        with torch.no_grad():
            out, h = fm.MXFP6GatedMLPProjFunction.apply(
                d["x"],
                d["w1"],
                d["b1"],
                d["w2"],
                d["o"],
                d["wp"],
                d["b2"],
                gate,
                d["res"],
                *_modes(),
                False,
                *_fargs("auto", 0),
                False,
            )[:2]
            mlp_rows, _, _ = mx._mlp_fwd(
                d["x"].view(-1, k), d["w1"], d["b1"], d["w2"], False, mlp_l, torch.bfloat16, run_fc2=False
            )
            proj_rows, _ = mx._linear_fwd(
                d["o"].view(-1, k), d["wp"], None, False, proj_l, torch.bfloat16, False
            )
            o2, h2 = torch.empty_like(d["res"]), torch.empty_like(d["res"])
            gemm_fp6_cat_out_impl(
                *proj_rows,
                *mlp_rows,
                d["b2"],
                d["res"].view(-1, k),
                gate,
                o2.view(-1, k),
                h2.view(-1, k),
                k,
                f,
                "tilescale",
                BackendType.FLYDSL_HYBRID.value,
            )
        assert torch.equal(out, o2) and torch.equal(h, h2)

    def test_main_grad_accumulates(self):
        shape = FLUX
        d = _single_inputs(shape, seed=50)
        ref, _ = _gated(d, shape, "auto", BWD4)
        k = shape[2]
        x, w1, b1, w2, o, wp, b2, table, res = _leaves(d, _SINGLE_LEAVES)
        for w in (w1, w2, wp):
            w.main_grad = torch.zeros_like(w)
        out = fm.MXFP6GatedMLPProjFunction.apply(
            x,
            w1,
            b1,
            w2,
            o,
            wp,
            b2,
            table[:, 2 * k :],
            None,
            *(mx.WGRAD_ACCUMULATE,) * 3,
            True,
            *_fargs("auto", BWD4),
            False,
        )
        (res + out[0]).backward(d["dy"])
        for w, want in ((w1, ref[2]), (w2, ref[4]), (wp, ref[6])):
            assert torch.equal(w.main_grad, want)


def _joint_inputs(s_txt, s_img, b, k, seed=60):
    return dict(
        o=_rnd(s_txt + s_img, b, k, seed=seed),
        w_img=_rnd(k, k, seed=seed + 1, scale=k**-0.5),
        w_txt=_rnd(k, k, seed=seed + 2, scale=k**-0.5),
        g_img=_rnd(s_img, b, k, seed=seed + 3),
        g_txt=_rnd(s_txt, b, k, seed=seed + 4),
    )


@requires_mxfp6
class TestJointProjGPU:
    @pytest.mark.parametrize("k,tilescale", [(256, "aiter"), (3072, "auto")])
    @pytest.mark.parametrize("prec_img,prec_txt", [(0, 0), (BWD4, BWD4), (BWD4, BWD4 | mx.FWD_FP4)])
    def test_is_two_linears_and_the_cat(self, k, tilescale, prec_img, prec_txt):
        s_txt, s_img, b = 32, 64, 8
        d = _joint_inputs(s_txt, s_img, b, k)
        o, wi, wt = (d[n].clone().requires_grad_(True) for n in ("o", "w_img", "w_txt"))
        img, txt = fm.MXFP6JointProjFunction.apply(
            o, s_txt, wi, wt, mx.WGRAD_RETURN, mx.WGRAD_RETURN, True, tilescale, prec_img, prec_txt
        )[:2]
        torch.autograd.backward((img, txt), (d["g_img"], d["g_txt"]))
        o2, wi2, wt2 = (d[n].clone().requires_grad_(True) for n in ("o", "w_img", "w_txt"))
        img2 = mx.MXFP6LinearFunction.apply(
            o2[s_txt:], wi2, None, mx.WGRAD_RETURN, True, tilescale, prec_img
        )[0]
        txt2 = mx.MXFP6LinearFunction.apply(
            o2[:s_txt], wt2, None, mx.WGRAD_RETURN, True, tilescale, prec_txt
        )[0]
        torch.autograd.backward((img2, txt2), (d["g_img"], d["g_txt"]))
        for u, v in ((img, img2), (txt, txt2), (o.grad, o2.grad), (wi.grad, wi2.grad), (wt.grad, wt2.grad)):
            assert torch.equal(u, v)

    def test_ineligible_returns_none(self):
        proj = SimpleNamespace(weight=None)
        assert (
            fm.mxfp6_joint_proj(proj, proj, torch.zeros(10, 8, 256, device="cuda"), 5) is None
        )  # rows % 256
        assert (
            fm.mxfp6_joint_proj(proj, proj, torch.zeros(64, 8, 256, device="cuda").transpose(0, 1), 32)
            is None
        )


# ---------------------------------------------------------------------------
# The Flux modules (GPU)
# ---------------------------------------------------------------------------


def _flux_config(hidden, heads, **keys):
    from primus.backends.megatron.core.models.diffusion.flux.config import FluxConfig

    return FluxConfig(
        num_joint_layers=1,
        num_single_layers=1,
        hidden_size=hidden,
        num_attention_heads=heads,
        ffn_hidden_size=4 * hidden,
        axes_dim=(16, 56, 56),
        transformer_impl="local",
        fp6="mxfp6",
        params_dtype=torch.bfloat16,
        bf16=True,
        activation_func=functools.partial(F.gelu, approximate="tanh"),
        mxfp6_fused_mlp=True,
        **keys,
    )


SINGLE_KEYSETS = {
    "separate": {},
    "shared": dict(mxfp6_shared_grad_pack=True),
    "shared_bias": dict(mxfp6_shared_grad_pack=True, mxfp6_shared_grad_pack_bias=True),
    "gated": dict(mxfp6_shared_grad_pack=True, mxfp6_gate_mul_pack=True),
    "gated_bias": dict(mxfp6_shared_grad_pack=True, mxfp6_gate_mul_pack=True, mxfp6_gate_mul_pack_bias=True),
    "cat": dict(
        mxfp6_shared_grad_pack=True,
        mxfp6_gate_mul_pack=True,
        mxfp6_gate_mul_pack_bias=True,
        mxfp6_single_linear2_cat=True,
    ),
}
BIAS_FROM_PACK = ("shared_bias", "gated_bias", "cat")
BITWISE_WEIGHTS = ("mlp.linear_fc1.weight", "mlp.linear_fc2.weight", "self_attention.linear_proj.weight")


@requires_mxfp6
class TestFluxModulesGPU:
    @pytest.fixture(autouse=True)
    def setup(self, init_parallel_state, monkeypatch):
        from primus.backends.megatron.core.extensions import primus_turbo_local_spec

        monkeypatch.setattr(
            primus_turbo_local_spec, "get_args", lambda: SimpleNamespace(enable_turbo_attention_float8=False)
        )
        yield
        torch._dynamo.reset()

    @staticmethod
    def _build(kind, hidden, heads, keys, state=None, bwd4=True):
        from megatron.core.transformer.spec_utils import build_module

        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )

        if bwd4:
            keys = dict(keys, mxfp6_bwd_fp4_dgrad=True, mxfp6_bwd_fp4_wgrad=True)
        # the recipe's opt-in, through the real config path: the layers read it when they are built
        keys = dict(keys, mxfp6_default_backend="flydsl_hybrid")
        config = _flux_config(hidden, heads, **keys)
        specs = get_flux_layer_spec(config, backend=None).layer_specs
        spec = next(s for s in specs if (s.module.__name__ == "MMDiTLayer") == (kind == "joint"))
        if kind == "joint":
            spec = spec.submodules.self_attention
        torch.manual_seed(0)
        mod = build_module(spec, config=config, layer_number=1).cuda().bfloat16()
        if state is None:
            g = torch.Generator().manual_seed(1)
            with torch.no_grad():
                for p in mod.parameters():  # AdaLN starts at zero; every gate must be live here
                    p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(p.dtype))
        else:
            mod.load_state_dict(state)
        return mod

    @staticmethod
    def _run_single(block, s, b, hidden, compiled=False):
        x = _rnd(s, b, hidden, seed=90).requires_grad_(True)
        emb = _rnd(b, hidden, seed=91)
        freqs = (torch.rand(s, b, 1, 64, generator=torch.Generator().manual_seed(92)) * 20).repeat_interleave(
            2, -1
        )
        block.zero_grad(set_to_none=True)
        f = torch.compile(block) if compiled else block
        out, _ = f(x, None, rotary_pos_emb=freqs.cuda(), timestep_emb=emb)
        out.backward(_rnd(s, b, hidden, seed=93))
        grads = {n: p.grad.clone() for n, p in block.named_parameters() if p.grad is not None}
        return out.detach(), x.grad, grads

    def test_single_block_keysets(self):
        s, b, hidden, heads = CAT[0], CAT[1], CAT[2], 24
        base = self._build("single", hidden, heads, {})
        state = base.state_dict()
        runs = {
            name: self._run_single(self._build("single", hidden, heads, keys, state), s, b, hidden)
            for name, keys in SINGLE_KEYSETS.items()
        }
        ref = runs["separate"]
        for name, (out, gx, grads) in runs.items():
            if name == "cat":
                torch.testing.assert_close(out, ref[0], rtol=2e-2, atol=2e-2 * ref[0].abs().max().item())
                _close(gx, ref[1], 2e-2)
                for p, g in ref[2].items():
                    _close(grads[p], g, 5e-2)
                continue
            if name.startswith("gated"):
                # The block's scale_add is jit-fused (residual + gate * h rounded once); the gated Function forms
                # gate * h as a tensor op, rounded, then adds (as the MXFP6 / MXFP4 Flux recipe's eager
                # path). Its gradient packs are
                # gate * dy either way, so the linears' weight gradients are bitwise.
                torch.testing.assert_close(out, ref[0], rtol=1e-2, atol=1e-2 * ref[0].abs().max().item())
                assert torch.equal(out, runs["gated"][0])
                _close(gx, ref[1], 1e-2)
                for p, g in ref[2].items():
                    if p in BITWISE_WEIGHTS:
                        assert torch.equal(grads[p], g), (name, p)
                    else:
                        _close(grads[p], g, 2e-2)
                continue
            assert torch.equal(out, ref[0]), name
            assert torch.equal(gx, ref[1]), name
            for p, g in ref[2].items():
                if name in BIAS_FROM_PACK and p == "mlp.linear_fc2.bias":
                    _close(grads[p], g)
                else:
                    assert torch.equal(grads[p], g), (name, p)

    @pytest.fixture
    def eager_adaln(self, monkeypatch):
        """AdaLN as the compiled per-block model sees it in a run: its plain methods.

        A block built without ``enable_torch_compile`` swaps five AdaLN methods for ``jit_fuser`` (torch.compile)
        wrappers at class level for the whole process; a block compiled afterwards traces into those wrappers and
        Dynamo fails building a guard. Keep the plain methods for this test and restore the class afterwards.
        """
        from primus.backends.megatron.core.models.diffusion.common.normalization import (
            AdaLN,
        )

        monkeypatch.setattr(AdaLN, "_apply_jit_fuser", classmethod(lambda cls: None))
        if getattr(AdaLN, "_jit_fuser_applied", False):
            for name in (
                "forward",
                "modulate",
                "scale_add",
                "modulated_layernorm",
                "scaled_modulated_layernorm",
            ):
                method = AdaLN.__dict__[name]
                monkeypatch.setattr(AdaLN, name, getattr(method, "__wrapped__", method))
            monkeypatch.setattr(AdaLN, "_jit_fuser_applied", False)

    def test_single_block_compiled(self, eager_adaln):
        """The single block with every key on, compiled per block as in training, against eager."""
        s, b, hidden, heads = CAT[0], CAT[1], CAT[2], 24
        # MXFP6 backward: an MXFP4 dgrad would turn the small input differences below into MXFP4-sized ones.
        block = self._build("single", hidden, heads, SINGLE_KEYSETS["cat"], bwd4=False)
        eager = self._run_single(block, s, b, hidden)
        compiled = self._run_single(block, s, b, hidden, compiled=True)
        # Inductor fuses the norm and modulation around the MXFP6 packs without eager's intermediate roundings, so the
        # packs quantize slightly different inputs: the two agree to MXFP6's resolution (in norm), as the gradients.
        # Why 5e-2 (relative, in norm) and not tighter: an E2M3 value has 3 mantissa bits, so an input
        # that rounds differently before its pack moves by a whole code (1/16 to 1/8 of its magnitude),
        # and the flips carry through the following GEMMs; over a tensor they average to a few percent.
        # A real error (a wrong layout, gradient or bias) is off by O(1). The Functions themselves are
        # held bitwise by the tests above (each against the separate Functions it replaces); this test
        # only checks that compiling the block adds no more than that rounding difference.
        _close(compiled[0], eager[0], 5e-2)
        _close(compiled[1], eager[1], 5e-2)
        for p, g in eager[2].items():
            _close(compiled[2][p], g, 5e-2)

    @pytest.mark.parametrize("cat", [False, True])
    def test_gated_function_compiles(self, cat):
        """The gated Function (and the two-segment GEMM op) under torch.compile(fullgraph=True) against eager:
        the same GEMMs and packs; Inductor may fuse the elementwise tail without the intermediate rounding."""
        d = _single_inputs(CAT, seed=97)
        k = CAT[2]

        def fn(x, w1, b1, w2, o, wp, b2, table, res):
            out = fm.MXFP6GatedMLPProjFunction.apply(
                x,
                w1,
                b1,
                w2,
                o,
                wp,
                b2,
                table[:, 2 * k :],
                res if cat else None,
                *_modes(),
                True,
                *_fargs("auto", BWD4),
                True,
            )
            return out[0] if cat else res + out[0]

        runs = []
        for f in (fn, torch.compile(fn, fullgraph=True)):
            lv = _leaves(d, _SINGLE_LEAVES)
            runs.append(_grads(f(*lv), d["dy"], lv))
        eager, compiled = runs
        torch.testing.assert_close(compiled[0], eager[0], rtol=1e-2, atol=1e-2 * eager[0].abs().max().item())
        for i, name in enumerate(NAMES[1:], 1):
            if name in ("w1", "w2", "wp", "x", "o"):
                assert torch.equal(compiled[i], eager[i]), name
            elif eager[i] is not None:
                _close(compiled[i], eager[i], 2e-2)

    @pytest.mark.parametrize("compiled", [False, True])
    def test_joint_attention(self, compiled):
        s, b, hidden, heads = 128, 8, 3072, 24
        base = self._build("joint", hidden, heads, {})
        state = base.state_dict()
        runs = []
        for keys in ({}, dict(mxfp6_joint_proj=True)):
            attn = self._build("joint", hidden, heads, keys, state)
            assert attn._mxfp6_joint_proj == bool(keys)
            x = _rnd(s, b, hidden, seed=94).requires_grad_(True)
            ctx = _rnd(s, b, hidden, seed=95).requires_grad_(True)
            freqs = (
                (torch.rand(2 * s, b, 1, 64, generator=torch.Generator().manual_seed(96)) * 20)
                .repeat_interleave(2, -1)
                .cuda()
            )
            f = torch.compile(attn) if compiled else attn
            out, enc = f(x, None, rotary_pos_emb=freqs, additional_hidden_states=ctx)
            (out.float().square().mean() + enc.float().square().mean()).backward()
            runs.append(
                (
                    [out.detach(), enc.detach(), x.grad, ctx.grad],
                    {n: p.grad for n, p in attn.named_parameters() if p.grad is not None},
                )
            )
        for u, v in zip(runs[0][0], runs[1][0]):
            assert torch.equal(u, v)
        for p, g in runs[0][1].items():
            assert torch.equal(runs[1][1][p], g), p


class TestCatGemmRouting:
    """The two-segment GEMM goes through Turbo's dispatcher op (its FLYDSL_HYBRID entry, which the plan makes the resolved
    backend; the recipe's ``mxfp6_default_backend`` reaches it as the op's ``default_backend``); Primus never runs
    Turbo's kernel op itself.
    """

    @staticmethod
    def _spy(monkeypatch, name):
        calls = []
        monkeypatch.setattr(fm, name, lambda *a, **kw: calls.append((a, kw)))
        return calls

    def test_dispatcher_op_gets_the_tilescale_layout(self, monkeypatch, hybrid_opt_in):
        via_dispatcher = self._spy(monkeypatch, "gemm_fp6_cat_out_impl")
        fm._cat_gemm(1, 2, 3)
        assert via_dispatcher == [((1, 2, 3, fm.TILESCALE, hybrid_opt_in.value), {})]

    def test_primus_does_not_reach_the_kernel_op(self):
        """Turbo's two-segment kernel op is private to its hybrid entry: Primus has no name for it, and a Turbo without
        the dispatcher op has no two-segment GEMM at all (the block runs the separate GEMMs)."""
        assert not hasattr(fm, "gemm_tilescale_cat_out_impl")

    def test_a_turbo_without_the_dispatcher_op_has_no_two_segment_gemm(self, monkeypatch):
        monkeypatch.setattr(fm, "gemm_fp6_cat_out_impl", None)
        reason = fm._linear2_cat_unusable_reason(None, None, None, None, None, None)
        assert reason == "this Primus-Turbo has no two-segment GEMM"

    def test_the_dispatcher_op_gets_the_configs_default_backend_only_when_set(self, monkeypatch):
        calls = self._spy(monkeypatch, "gemm_fp6_cat_out_impl")
        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", None)
        fm._cat_gemm(1, 2)
        assert calls == [((1, 2, fm.TILESCALE, None), {})]  # off: Turbo's own default
