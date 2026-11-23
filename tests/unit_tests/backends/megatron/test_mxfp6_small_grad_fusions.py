###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Small gradients into ``main_grad`` and the LN-modulate backward fusions: ``mxfp6_fused_small_grads``,
``mxfp6_ln_mod_strided``, ``mxfp6_fused_ln_mod_bwd``, ``mxfp6_ln_bwd_fused_sum``.

CPU: config validation, the trainer passes the keys, the LN-modulate option bits, the small-gradient mode
(claim, ``main_grad_overwritten``) and write, the post-grad pass on a traced graph.

GPU: AdaLN's LN-modulate with every option (Primus-Turbo's ``fused_ln_modulate`` ops) against Primus's
two-kernel ops at ``opts == 0`` (dx and dshift bit for bit, dscale within one bf16 rounding of its fp32 partial
sums; strided chunks bit for bit the copies), the compiled pass rewriting the add with the same gradients (the
ops themselves, incl. the gradient-sum op, are tested in Primus-Turbo, ``test_ln_modulate.py``);
the MXFP6 QKV / joint QKV / MLP Functions and a single block's shared-pack / gated Functions (fc1's bias, fc2's
from the pack) writing the bias and norm-weight gradients into ``main_grad`` bit for
bit what autograd returns (overwrite) or added to it (accumulate).
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.backends.megatron.conftest import requires_mxfp6

mx = pytest.importorskip(
    "primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local",
    reason="needs a Primus-Turbo with the MXFP6 op layer",
)
fm = pytest.importorskip(
    "primus.backends.megatron.core.models.diffusion.flux.mxfp6_fusions",
    reason="needs a Primus-Turbo with the MXFP6 op layer",
)
nm = pytest.importorskip(
    "primus.backends.megatron.core.models.diffusion.common.normalization",
    reason="needs triton",
)

# The LN-modulate options run on Primus-Turbo's fused_ln_modulate ops (its LN-modulate options).
needs_ln_ops = pytest.mark.skipif(
    nm._turbo_ln_mod_error is not None, reason="needs Primus-Turbo's fused_ln_modulate options"
)

KEYS = (
    "mxfp6_fused_small_grads",
    "mxfp6_ln_mod_strided",
    "mxfp6_fused_ln_mod_bwd",
    "mxfp6_ln_bwd_fused_sum",
)


@pytest.fixture(autouse=True)
def _hybrid_plan(hybrid_plan):
    """The recipe's opt-in: tilescale (and so the two-segment GEMM) is planned where Turbo's FLYDSL_HYBRID backend is the
    resolved one; without it Turbo plans AITER's layout and these Functions' tilescale packs would not match.
    """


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


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_off(self):
        cfg = _diffusion_config()
        assert not any(getattr(cfg, k) for k in KEYS)
        assert nm.ln_modulate_opts(cfg) == 0

    @needs_ln_ops
    def test_recipe_keys(self):
        cfg = _diffusion_config(
            mxfp6_fused_wgrad_accum=True,
            mxfp6_fused_small_grads=True,
            mxfp6_ln_mod_strided=True,
            mxfp6_fused_ln_mod_bwd=True,
            mxfp6_ln_bwd_fused_sum=True,
        )
        assert nm.ln_modulate_opts(cfg) == nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS

    def test_small_grads_need_the_wgrad_fusion(self):
        with pytest.raises(ValueError, match="mxfp6_fused_wgrad_accum"):
            _diffusion_config(mxfp6_fused_small_grads=True)

    def test_small_grads_need_fp6(self):
        with pytest.raises(ValueError, match="mxfp6_fused_small_grads=True needs fp6"):
            _diffusion_config(fp6=None, gradient_accumulation_fusion=True, mxfp6_fused_small_grads=True)

    def test_fused_sum_needs_the_single_pass(self):
        with pytest.raises(ValueError, match="mxfp6_fused_ln_mod_bwd"):
            _diffusion_config(mxfp6_ln_bwd_fused_sum=True)

    def test_ns16_key_is_gone(self):
        # Primus-Turbo's single-pass backward always runs over 16 sequence slices.
        assert not hasattr(_diffusion_config(), "mxfp6_ln_bwd_ns16")

    @needs_ln_ops
    def test_ln_keys_need_no_fp6(self):
        cfg = _diffusion_config(fp6=None, mxfp6_ln_mod_strided=True, mxfp6_fused_ln_mod_bwd=True)
        assert nm.ln_modulate_opts(cfg) == nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS

    def test_trainer_passes_the_keys(self):
        from primus.backends.megatron import flux_pretrain_trainer

        src = inspect.getsource(flux_pretrain_trainer)
        for key in KEYS:
            assert f'"{key}": getattr(params, "{key}"' in src

    @needs_ln_ops
    def test_adaln_takes_the_options(self):
        cfg = SimpleNamespace(mxfp6_ln_mod_strided=True, mxfp6_fused_ln_mod_bwd=True)
        assert nm.ln_modulate_opts(cfg) == nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS


class TestFallbacks:
    """The LN-modulate keys only change speed: without the ops, or with another post-grad pass, they warn and
    leave AdaLN on its unfused ops."""

    def test_without_turbo_ops_the_options_are_off(self, monkeypatch):
        monkeypatch.setattr(nm, "_turbo_ln_mod_error", ImportError("no ops"))
        cfg = SimpleNamespace(mxfp6_ln_mod_strided=True, mxfp6_fused_ln_mod_bwd=True)
        with pytest.warns(UserWarning, match="does not have"):
            assert nm.ln_modulate_opts(cfg) == 0

    def test_another_post_grad_pass_is_kept(self, monkeypatch):
        import torch._inductor.config as inductor_config

        other = object()
        monkeypatch.setattr(inductor_config, "post_grad_custom_post_pass", other)
        with pytest.warns(UserWarning, match="not replacing it"):
            nm.install_ln_bwd_sum_pass()
        assert inductor_config.post_grad_custom_post_pass is other


class _Param:
    """A parameter-like leaf with a bf16 main_grad (Megatron DDP's view)."""

    def __new__(cls, n, requires_grad=True):
        t = torch.zeros(n, dtype=torch.bfloat16, requires_grad=requires_grad)
        t.main_grad = torch.full((n,), float("nan"), dtype=torch.bfloat16)
        return t


def _module(small=True, fuse=True, overwrite=True):
    return SimpleNamespace(
        _mxfp6_fused_small_grads=small, _mxfp6_fuse_wgrad=fuse, _mxfp6_overwrite_allowed=overwrite
    )


@pytest.fixture
def one_microbatch(monkeypatch):
    monkeypatch.setattr(mx, "_one_microbatch_per_step", lambda: True)


class TestSmallGradMode:
    def test_off_returns(self, one_microbatch):
        p = _Param(4)
        with torch.enable_grad():
            assert mx._small_grad_mode(_module(small=False), p) == mx.WGRAD_RETURN
        assert not getattr(p, "grad_added_to_main_grad", False)

    def test_overwrite_claims_and_marks(self, one_microbatch):
        p = _Param(4)
        with torch.enable_grad():
            assert mx._small_grad_mode(_module(), p) == mx.WGRAD_OVERWRITE
        assert p.grad_added_to_main_grad and p.main_grad_overwritten

    def test_cuda_graphs_accumulate(self, one_microbatch):
        p = _Param(4)
        with torch.enable_grad():
            assert mx._small_grad_mode(_module(overwrite=False), p) == mx.WGRAD_ACCUMULATE
        assert p.grad_added_to_main_grad and not getattr(p, "main_grad_overwritten", False)

    def test_several_microbatches_accumulate(self, monkeypatch):
        monkeypatch.setattr(mx, "_one_microbatch_per_step", lambda: False)
        p = _Param(4)
        with torch.enable_grad():
            assert mx._small_grad_mode(_module(), p) == mx.WGRAD_ACCUMULATE

    def test_no_grad_and_frozen_and_none_return(self, one_microbatch):
        with torch.no_grad():
            assert mx._small_grad_mode(_module(), _Param(4)) == mx.WGRAD_RETURN
        with torch.enable_grad():
            assert mx._small_grad_mode(_module(), _Param(4, requires_grad=False)) == mx.WGRAD_RETURN
            assert mx._small_grad_mode(_module(), None) == mx.WGRAD_RETURN

    def test_qkv_modes_pack(self, one_microbatch):
        lin = SimpleNamespace(bias=_Param(6), **vars(_module()))
        with torch.enable_grad():
            modes = fm._qkv_small_modes(lin, _Param(2), None)
        assert fm._small_mode(modes, fm._SMALL_BIAS) == mx.WGRAD_OVERWRITE
        assert fm._small_mode(modes, fm._SMALL_WQ) == mx.WGRAD_OVERWRITE
        assert fm._small_mode(modes, fm._SMALL_WK) == mx.WGRAD_RETURN

    @pytest.mark.parametrize("b2_from_pack", [False, True])
    def test_mlp_proj_modes_pack(self, one_microbatch, b2_from_pack):
        """The single block's pair (mxfp6_shared_grad_pack / mxfp6_gate_mul_pack): fc1's bias always, fc2's only
        when the Function takes it from the pack (mxfp6_shared_grad_pack_bias / mxfp6_gate_mul_pack_bias)."""
        fc1 = SimpleNamespace(bias=_Param(8), **vars(_module()))
        fc2 = SimpleNamespace(bias=_Param(4), **vars(_module()))
        with torch.enable_grad():
            modes = fm._mlp_proj_small_modes(SimpleNamespace(linear_fc1=fc1, linear_fc2=fc2), b2_from_pack)
        assert fm._small_mode(modes, fm._SMALL_B1) == mx.WGRAD_OVERWRITE
        want = mx.WGRAD_OVERWRITE if b2_from_pack else mx.WGRAD_RETURN
        assert fm._small_mode(modes, fm._SMALL_B2) == want
        assert bool(getattr(fc2.bias, "grad_added_to_main_grad", False)) == b2_from_pack


class TestSmallGradWrite:
    def _partial(self):
        g = torch.Generator().manual_seed(0)
        return torch.randn(5, 3, 8, generator=g)

    def test_return(self):
        part = self._partial()
        got = mx._small_grad(mx.WGRAD_RETURN, None, part, (0, 1), torch.bfloat16)
        assert torch.equal(got, part.sum((0, 1)).to(torch.bfloat16))

    def test_overwrite_copies_the_returned_gradient(self):
        part, p = self._partial(), _Param(8)
        got = mx._small_grad(mx.WGRAD_OVERWRITE, p, part, (0, 1), torch.bfloat16)
        assert got.shape == p.shape  # the placeholder
        assert torch.equal(p.main_grad, part.sum((0, 1)).to(torch.bfloat16))

    def test_accumulate_adds_what_the_hook_would(self):
        part, p = self._partial(), _Param(8)
        p.main_grad = torch.linspace(-1, 1, 8).float()  # an fp32 main_grad: the gradient is rounded first
        before = p.main_grad.clone()
        mx._small_grad(mx.WGRAD_ACCUMULATE, p, part, (0, 1), torch.bfloat16)
        assert torch.equal(p.main_grad, before + part.sum((0, 1)).to(torch.bfloat16))


@needs_ln_ops
class TestSumPass:
    def _graph(self, opts, extra_user=False):
        """A post-grad-like graph: backward(add(a, b), x, mean, rstd, scale, opts)."""
        import torch.fx as fx

        g = fx.Graph()
        a, b, x, mean, rstd, scale = (g.placeholder(n) for n in ("a", "b", "x", "mean", "rstd", "scale"))
        vals = dict(a=torch.empty(4, 2, 8), b=torch.empty(4, 2, 8))
        for n in (a, b):
            n.meta["val"] = vals[n.name]
        add = g.call_function(torch.ops.aten.add.Tensor, (a, b))
        add.meta["val"] = torch.empty(4, 2, 8)
        bwd = g.call_function(
            torch.ops.primus_turbo.fused_ln_modulate_backward.default, (add, x, mean, rstd, scale, opts)
        )
        outs = [bwd]
        if extra_user:
            outs.append(g.call_function(torch.ops.aten.neg.default, (add,)))
        g.output(tuple(outs))
        return g

    def test_rewrites_the_single_pass_backward(self):
        g = self._graph(nm.LN_MOD_SINGLE_PASS)
        assert nm._ln_bwd_sum_pass_impl(g) == 1
        targets = [n.target for n in g.nodes if n.op == "call_function"]
        assert torch.ops.primus_turbo.fused_ln_modulate_backward2.default in targets
        assert torch.ops.aten.add.Tensor not in targets

    def test_leaves_the_two_kernel_backward(self):
        assert nm._ln_bwd_sum_pass_impl(self._graph(0)) == 0

    def test_leaves_an_add_with_another_user(self):
        assert nm._ln_bwd_sum_pass_impl(self._graph(nm.LN_MOD_SINGLE_PASS, extra_user=True)) == 0


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

S, B, H = 256, 32, 3072
EPS = 1e-6


def _rnd(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).cuda()


def _ln(opts, chunks=6, seed=0, s=S):
    """Forward + backward through AdaLN's fused LN-modulate (the opaque ops: Primus's at ``opts == 0``,
    Primus-Turbo's ``fused_ln_modulate`` otherwise) with scale / shift chunks of one modulation output."""
    x = (_rnd(s, B, H, seed=seed, scale=2.0) + 0.5).requires_grad_(True)
    mod = _rnd(B, chunks * H, seed=seed + 1, scale=0.3).requires_grad_(True)
    parts = mod.chunk(chunks, dim=-1)
    out = nm._fused_eager_ln_modulate(SimpleNamespace(eps=EPS), x, parts[1], parts[0], False, opts)
    out.backward(_rnd(s, B, H, seed=seed + 2))
    dmod = mod.grad.view(B, chunks, H)
    return out.detach(), x.grad, dmod[:, 1], dmod[:, 0]


@requires_mxfp6
@needs_ln_ops
class TestLnModulateGPU:
    @pytest.mark.parametrize("chunks,s", [(6, 256), (3, 512)])
    def test_strided_is_bitwise_the_copies(self, chunks, s):
        for a, b in zip(_ln(0, chunks, s=s), _ln(nm.LN_MOD_STRIDED, chunks, s=s)):
            assert torch.equal(a, b)

    def test_single_pass_against_two_kernels(self):
        opts = nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS
        ref = _ln(0, seed=10)
        got = _ln(opts, seed=10)
        for name, a, b in zip(("out", "dx", "dscale", "dshift"), got, ref):
            if name == "dscale":  # fp32 partial sums regrouped: within one bf16 rounding
                torch.testing.assert_close(a.float(), b.float(), rtol=1e-2, atol=1e-2)
            else:
                assert torch.equal(a, b), name

    def test_compiled_pass_rewrites_with_the_same_gradients(self, monkeypatch):
        import torch._inductor.config as inductor_config

        # Both compiles for real: Inductor's FX-graph cache could serve the second from an earlier process (the
        # pass's uuid is a hash of normalization.py), and the pass would then never run.
        monkeypatch.setattr(inductor_config, "force_disable_caches", True)
        opts = nm.LN_MOD_STRIDED | nm.LN_MOD_SINGLE_PASS
        x0 = _rnd(512, B, H, seed=30)
        mod0 = _rnd(B, 3 * H, seed=31, scale=0.3)
        # Two consumers whose input gradients are bf16 GEMM outputs, as the single block's attention and MLP.
        w1, w2 = _rnd(H, 64, seed=32, scale=H**-0.5), _rnd(H, 64, seed=33, scale=H**-0.5)
        ga, gb = _rnd(512, B, 64, seed=34), _rnd(512, B, 64, seed=35)

        def f(x, mod):
            parts = mod.chunk(3, dim=-1)
            y = nm._fused_eager_ln_modulate(SimpleNamespace(eps=EPS), x, parts[1], parts[0], False, opts)
            return y @ w1, y @ w2

        def run():
            torch._dynamo.reset()
            x, mod = x0.clone().requires_grad_(True), mod0.clone().requires_grad_(True)
            a, b = torch.compile(f)(x, mod)
            torch.autograd.backward([a, b], [ga, gb])
            return x.grad, mod.grad

        want = run()
        counts = []
        impl = nm._ln_bwd_sum_pass_impl
        monkeypatch.setattr(nm, "_ln_bwd_sum_pass_impl", lambda g: counts.append(impl(g)) or counts[-1])
        monkeypatch.setattr(inductor_config, "post_grad_custom_post_pass", None)
        nm.install_ln_bwd_sum_pass()
        try:
            got = run()
        finally:
            inductor_config.post_grad_custom_post_pass = None
            torch._dynamo.reset()
        assert sum(counts) == 1
        for a, b in zip(got, want):
            assert torch.equal(a, b)


def _with_main_grad(t):
    t = t.clone().requires_grad_(True)
    t.main_grad = torch.full_like(t, float("nan"))
    return t


@requires_mxfp6
class TestSmallGradsGPU:
    """Every Function: the main_grad written equals what autograd gets with the routing off."""

    D, HEADS, K = 128, 2, 256

    def _qkv(self, seed, s=64):
        n = 3 * self.HEADS * self.D
        g = [_rnd(s, 4, self.HEADS, self.D, seed=seed + 6 + i) for i in range(3)]
        freqs = (
            (torch.rand(s, 4, 1, self.D // 2, generator=torch.Generator().manual_seed(seed)) * 20)
            .repeat_interleave(2, -1)
            .cuda()
        )
        from primus_turbo.pytorch.ops import dit_qk_norm_rope_cos_sin

        cos, sin = dit_qk_norm_rope_cos_sin(freqs, torch.bfloat16)
        return dict(
            x=_rnd(s, 4, self.K, seed=seed),
            w=_rnd(n, self.K, seed=seed + 1, scale=self.K**-0.5),
            b=_rnd(n, seed=seed + 2, scale=0.1),
            wq=(1 + _rnd(self.D, seed=seed + 3, scale=0.2).float()).bfloat16(),
            wk=(1 + _rnd(self.D, seed=seed + 4, scale=0.2).float()).bfloat16(),
            cos=cos,
            sin=sin,
            g=g,
        )

    @pytest.mark.parametrize("mode", [mx.WGRAD_OVERWRITE, mx.WGRAD_ACCUMULATE])
    def test_qkv_function(self, mode):
        d = self._qkv(40)
        names = ("x", "w", "b", "wq", "wk")

        def run(small):
            leaves = [d[n].clone().requires_grad_(True) for n in names]
            for t in leaves[2:]:
                t.main_grad = (
                    torch.ones_like(t) if mode == mx.WGRAD_ACCUMULATE else torch.full_like(t, float("nan"))
                )
            out = fm.MXFP6QKVNormRopeFunction.apply(
                *leaves, d["cos"], d["sin"], EPS, mx.WGRAD_RETURN, True, "auto", 0, True, small
            )[:3]
            torch.autograd.backward(out, d["g"])
            return leaves

        ref = run(0)
        got = run((mode << fm._SMALL_BIAS) | (mode << fm._SMALL_WQ) | (mode << fm._SMALL_WK))
        assert torch.equal(got[0].grad, ref[0].grad) and torch.equal(got[1].grad, ref[1].grad)
        for r, t in zip(ref[2:], got[2:]):
            want = r.grad if mode == mx.WGRAD_OVERWRITE else torch.ones_like(r) + r.grad
            assert torch.equal(t.main_grad, want)

    def test_joint_function(self):
        da, db = self._qkv(50, s=64), self._qkv(60, s=128)
        names = ("x", "w", "b", "wq", "wk")
        o = mx.WGRAD_OVERWRITE
        modes = (o << fm._SMALL_BIAS) | (o << fm._SMALL_WQ) | (o << fm._SMALL_WK)

        def run(small):
            la = [_with_main_grad(da[n]) for n in names]
            lb = [_with_main_grad(db[n]) for n in names]
            out = fm.MXFP6JointQKVFunction.apply(
                la[0],
                lb[0],
                la[1],
                lb[1],
                la[2],
                lb[2],
                la[3],
                la[4],
                lb[3],
                lb[4],
                torch.cat([da["cos"], db["cos"]]),  # one table over the joint sequence, stream a first
                torch.cat([da["sin"], db["sin"]]),
                EPS,
                mx.WGRAD_RETURN,
                mx.WGRAD_RETURN,
                True,
                "auto",
                0,
                small,
            )[:3]
            torch.autograd.backward(out, [torch.cat([ga, gb], 0) for ga, gb in zip(da["g"], db["g"])])
            return la, lb

        ref_a, ref_b = run(0)
        got_a, got_b = run(modes | (modes << 6))
        for r, t in zip(ref_a + ref_b, got_a + got_b):
            if t.grad is not None and t.main_grad.isnan().all():  # not routed: x and w
                assert torch.equal(t.grad, r.grad)
            else:
                assert torch.equal(t.main_grad, r.grad)

    def test_joint_only_one_stream_routed(self):
        da, db = self._qkv(70, s=64), self._qkv(80, s=64)
        names = ("x", "w", "b", "wq", "wk")
        la = [_with_main_grad(da[n]) for n in names]
        lb = [_with_main_grad(db[n]) for n in names]
        small_b = mx.WGRAD_OVERWRITE << fm._SMALL_BIAS
        out = fm.MXFP6JointQKVFunction.apply(
            la[0],
            lb[0],
            la[1],
            lb[1],
            la[2],
            lb[2],
            la[3],
            la[4],
            lb[3],
            lb[4],
            torch.cat([da["cos"], db["cos"]]),
            torch.cat([da["sin"], db["sin"]]),
            EPS,
            mx.WGRAD_RETURN,
            mx.WGRAD_RETURN,
            True,
            "auto",
            0,
            small_b << 6,
        )[:3]
        torch.autograd.backward(out, [torch.cat([ga, gb], 0) for ga, gb in zip(da["g"], db["g"])])
        assert la[2].main_grad.isnan().all() and la[2].grad is not None  # stream a's bias through autograd
        assert not lb[2].main_grad.isnan().any()

    def test_mlp_function(self):
        k, f, m = 256, 1024, 512
        x, w1, b1, w2, g = (
            _rnd(m, k, seed=90),
            _rnd(f, k, seed=91, scale=k**-0.5),
            _rnd(f, seed=92, scale=0.1),
            _rnd(k, f, seed=93, scale=f**-0.5),
            _rnd(m, k, seed=94),
        )

        def run(b1_mode):
            leaves = [
                x.clone().requires_grad_(True),
                w1.clone().requires_grad_(True),
                _with_main_grad(b1),
                w2.clone().requires_grad_(True),
            ]
            out = mx.MXFP6MLPFunction.apply(
                *leaves, mx.WGRAD_RETURN, mx.WGRAD_RETURN, True, "auto", 0, b1_mode
            )[0]
            out.backward(g)
            return leaves

        ref, got = run(mx.WGRAD_RETURN), run(mx.WGRAD_OVERWRITE)
        assert torch.equal(got[2].main_grad, ref[2].grad)
        for i in (0, 1, 3):
            assert torch.equal(got[i].grad, ref[i].grad)

    # The single block's Functions (mxfp6_shared_grad_pack, mxfp6_gate_mul_pack; S, B, K, F, layout policy, precision):
    # the AITER blob at narrow widths, and tilescale with the MXFP4 backward, also with the two-segment GEMM.
    @pytest.mark.parametrize(
        "shape,tilescale,prec,cat",
        [
            ((64, 8, 256, 1024), "aiter", 0, False),
            ((64, 8, 3072, 12288), "auto", mx.DGRAD_FP4 | mx.WGRAD_FP4, False),
            ((512, 32, 3072, 12288), "auto", mx.DGRAD_FP4 | mx.WGRAD_FP4, True),
        ],
    )
    @pytest.mark.parametrize("gated", [False, True])
    @pytest.mark.parametrize("mode", [mx.WGRAD_OVERWRITE, mx.WGRAD_ACCUMULATE])
    def test_mlp_proj_functions(self, shape, tilescale, prec, cat, gated, mode):
        if cat and not gated:
            pytest.skip("the two-segment GEMM is the gated Function's")
        s, b, k, f = shape
        d = dict(
            x=_rnd(s, b, k, seed=100),
            w1=_rnd(f, k, seed=101, scale=k**-0.5),
            b1=_rnd(f, seed=102, scale=0.1),
            w2=_rnd(k, f, seed=103, scale=f**-0.5),
            o=_rnd(s, b, k, seed=104),
            wp=_rnd(k, k, seed=105, scale=k**-0.5),
            b2=_rnd(k, seed=106, scale=0.1),
            gate=_rnd(b, k, seed=107, scale=0.5),
            res=_rnd(s, b, k, seed=108),
        )
        dy = _rnd(s, b, k, seed=109)
        names = ("x", "w1", "b1", "w2", "o", "wp", "b2", "gate", "res")
        fargs = (mx.WGRAD_RETURN,) * 3 + (True, tilescale, prec | (prec << 3), prec)

        def run(small):
            leaves = [d[n].clone().requires_grad_(True) for n in names]
            for t in (leaves[2], leaves[6]):
                t.main_grad = (
                    torch.ones_like(t) if mode == mx.WGRAD_ACCUMULATE else torch.full_like(t, float("nan"))
                )
            x, w1, b1, w2, o, wp, b2, gate, res = leaves
            if gated:  # b2 from the pack (mxfp6_gate_mul_pack_bias)
                out = fm.MXFP6GatedMLPProjFunction.apply(
                    x, w1, b1, w2, o, wp, b2, gate, res if cat else None, *fargs, True, small
                )[0]
                y = out if cat else res + out
            else:  # b2 from the pack (mxfp6_shared_grad_pack_bias)
                out = fm.MXFP6MLPProjFunction.apply(x, w1, b1, w2, o, wp, b2, *fargs, small)
                y = out[0] + b2.detach() + out[1]
            y.backward(dy)
            return leaves

        ref = run(0)
        got = run((mode << fm._SMALL_B1) | (mode << fm._SMALL_B2))
        for i, (r, t) in enumerate(zip(ref, got)):
            if i in (2, 6):  # b1, b2: into main_grad
                want = r.grad if mode == mx.WGRAD_OVERWRITE else torch.ones_like(r) + r.grad
                assert torch.equal(t.main_grad, want), names[i]
            elif r.grad is not None:
                assert torch.equal(t.grad, r.grad), names[i]
