###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Flux attention prologue fusions: ``mxfp6_fused_qk_rope``, ``mxfp6_fused_qkv``, ``mxfp6_strided_v``,
``mxfp6_joint_qkv``.

CPU: config validation, the trainer passes the keys, the per-stream RoPE slice keeps ``k is q``, the
build-time eligibility of the fused QKV path.

GPU (the Triton QK-norm + RoPE op, ``dit_qk_norm_rope``, is Primus-Turbo's and tested there):
the MXFP6 QKV Function against the unfused composition of the MXFP6 linear and the Triton op (forward bit
for bit, backward at the packer's resolution), v strided or copied bit for bit, the joint Function equal
to two per-stream Functions and the concatenation bit for bit, ``main_grad`` written in place; the Flux
attention modules with every combination of the keys (each against the next: same forward bits where the
arithmetic is the same, the unfused path within bf16 rounding of the fused ones) and compiled.
"""

import functools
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
        assert cfg.mxfp6_fused_qkv == "off"
        assert not (cfg.mxfp6_fused_qk_rope or cfg.mxfp6_strided_v or cfg.mxfp6_joint_qkv)
        assert not hasattr(cfg, "mxfp6_norm_rope_pin")  # dit_qk_norm_rope's forward has one fixed config

    def test_recipe_keys(self):
        _diffusion_config(
            mxfp6_fused_qk_rope=True,
            mxfp6_fused_qkv="on",
            mxfp6_strided_v=True,
            mxfp6_joint_qkv=True,
        )

    def test_fused_qk_rope_alone_needs_no_fp6(self):
        _diffusion_config(fp6=None, mxfp6_fused_qk_rope=True)

    def test_bad_mode(self):
        with pytest.raises(ValueError, match="'off', 'auto' or 'on'"):
            _diffusion_config(mxfp6_fused_qkv="yes")

    def test_fused_qkv_needs_fp6(self):
        with pytest.raises(ValueError, match="mxfp6_fused_qkv needs fp6"):
            _diffusion_config(fp6=None, mxfp6_fused_qkv="auto")

    @pytest.mark.parametrize(
        "over", [dict(mxfp6_fused_qkv="on"), dict(mxfp6_strided_v=True, mxfp6_fused_qkv="off")]
    )
    def test_joint_qkv_needs_strided_v_and_fused_qkv(self, over):
        with pytest.raises(ValueError, match="mxfp6_joint_qkv needs"):
            _diffusion_config(mxfp6_joint_qkv=True, **over)

    def test_strided_v_needs_fused_qkv(self):
        with pytest.raises(ValueError, match="mxfp6_strided_v applies"):
            _diffusion_config(mxfp6_strided_v=True)

    def test_trainer_passes_the_keys(self):
        import inspect

        from primus.backends.megatron import flux_pretrain_trainer

        src = inspect.getsource(flux_pretrain_trainer)
        for key in (
            "mxfp6_fused_qk_rope",
            "mxfp6_fused_qkv",
            "mxfp6_strided_v",
            "mxfp6_joint_qkv",
        ):
            assert f'"{key}": getattr(params, "{key}"' in src
        assert "mxfp6_norm_rope_pin" not in src


class TestHelpers:
    def test_slice_rope_keeps_the_shared_table(self):
        from primus.backends.megatron.core.models.diffusion.flux.attention import (
            _slice_rope,
        )

        f = torch.arange(10.0).view(10, 1, 1, 1)
        q, k = _slice_rope((f, f), 3, None)
        assert k is q and torch.equal(q, f[3:])
        other = f + 1
        q, k = _slice_rope((f, other), 0, 4)
        assert k is not q and torch.equal(k, other[:4])

    def _attn(self, **cfg):
        config = SimpleNamespace(
            mxfp6_fused_qkv="on", rotary_interleaved=True, mxfp6_fused_qk_rope=False, **cfg
        )
        return SimpleNamespace(
            config=config,
            hidden_size_per_attention_head=128,
            num_attention_heads_per_partition=24,
            num_query_groups_per_partition=24,
        )

    def test_unusable_reasons(self, monkeypatch):
        from primus.backends.megatron.core.models.diffusion.flux import attention as A

        monkeypatch.setattr(fm, "qkv_prologue_unavailable_reason", lambda: "")
        norm = torch.nn.RMSNorm(128, eps=1e-6)
        attn = self._attn()
        assert "not an MXFP6" in A.fused_qkv_unusable_reason(attn, torch.nn.Linear(4, 4), norm, norm)
        linear = mx.MXFP6ColumnParallelLinear.__new__(mx.MXFP6ColumnParallelLinear)
        linear.skip_bias_add = False
        assert A.fused_qkv_unusable_reason(attn, linear, norm, norm) == ""
        assert "eps" in A.fused_qkv_unusable_reason(attn, linear, norm, torch.nn.RMSNorm(128, eps=1e-5))
        attn.config.rotary_interleaved = False
        assert "interleaved" in A.fused_qkv_unusable_reason(attn, linear, norm, norm)
        attn = self._attn()
        attn.hidden_size_per_attention_head = 64
        assert "head_dim" in A.fused_qkv_unusable_reason(attn, linear, norm, norm)
        attn = self._attn()
        attn.num_attention_heads_per_partition = attn.num_query_groups_per_partition = 3
        assert "even head count" in A.fused_qkv_unusable_reason(attn, linear, norm, norm)
        attn = self._attn()
        attn.num_query_groups_per_partition = 8
        assert "GQA" in A.fused_qkv_unusable_reason(attn, linear, norm, norm)
        attn = self._attn()
        attn.config.mxfp6_fused_qkv = "off"
        assert "off" in A.fused_qkv_unusable_reason(attn, linear, norm, norm)

    def test_fused_qk_rope_off_warns_with_the_reason(self, monkeypatch):
        from primus.backends.megatron.core.models.diffusion.flux import attention as A

        monkeypatch.setattr(A, "_QK_ROPE_OFF_WARNED", set())
        attn = SimpleNamespace(
            config=SimpleNamespace(mxfp6_fused_qk_rope=True),
            q_layernorm=torch.nn.RMSNorm(128, eps=1e-6),
            k_layernorm=torch.nn.LayerNorm(128),
        )
        monkeypatch.setattr(A, "dit_qk_norm_rope", None)
        with pytest.warns(UserWarning, match="no dit_qk_norm_rope"):
            assert A._can_fuse_qk_norm_rope(attn) is False
        monkeypatch.setattr(A, "dit_qk_norm_rope", object())
        with pytest.warns(UserWarning, match="k_layernorm is LayerNorm"):
            assert A._can_fuse_qk_norm_rope(attn) is False
        attn.k_layernorm = torch.nn.RMSNorm(128, eps=1e-6)
        assert A._can_fuse_qk_norm_rope(attn) is True
        attn.config.mxfp6_fused_qk_rope = False
        assert A._can_fuse_qk_norm_rope(attn) is False

    def test_prologue_needs_return_rstd(self, monkeypatch):
        """The packer prologue takes the forward's rstd: a Turbo whose op cannot return it is reported, and the
        fused QKV path is unusable (feature detection, no import-time failure)."""

        def with_rstd(qkv, wq, wk, cos, sin, eps=1e-6, *, return_rstd=False):
            pass

        def without_rstd(qkv, wq, wk, cos, sin, eps=1e-6):
            pass

        monkeypatch.setattr(fm, "quantize_mxfp6_qk_norm_rope_bwd", object())
        monkeypatch.setattr(fm, "dit_qk_norm_rope", with_rstd)
        assert fm._dit_returns_rstd() and fm.qkv_prologue_unavailable_reason() == ""
        monkeypatch.setattr(fm, "dit_qk_norm_rope", without_rstd)
        assert not fm._dit_returns_rstd()
        assert "return_rstd" in fm.qkv_prologue_unavailable_reason()
        monkeypatch.setattr(fm, "dit_qk_norm_rope", None)
        monkeypatch.setattr(fm, "_qk_norm_rope_import_error", ImportError("absent"), raising=False)
        assert "no dit_qk_norm_rope" in fm.qkv_prologue_unavailable_reason()

    def _qkv_args(self, wdtype=torch.bfloat16, gqa=False, rope_rows=2):
        S_, B_, H_, D_ = 4, 2, 2, 128
        width = 3 * D_ if not gqa else 4 * D_
        attn = SimpleNamespace(
            hidden_size_per_attention_head=D_, config=SimpleNamespace(rotary_interleaved=True)
        )
        mixed = torch.zeros(S_, B_, H_, width, dtype=torch.bfloat16)
        norm = torch.nn.RMSNorm(D_, eps=1e-6, dtype=wdtype)
        freqs = torch.zeros(S_, rope_rows, 1, D_)
        return attn, mixed, norm, (freqs, freqs)

    def test_whole_qkv_goes_to_dit_qk_norm_rope(self, monkeypatch):
        from primus.backends.megatron.core.models.diffusion.flux import attention as A

        calls = []

        def op(qkv, wq, wk, cos, sin, eps, **kw):
            calls.append((cos.shape, kw))
            return "q", "k", "v"

        monkeypatch.setattr(A, "dit_qk_norm_rope", op)
        monkeypatch.setattr(A, "dit_qk_norm_rope_cos_sin", lambda f, dt: (f.reshape(-1, f.shape[-1]),) * 2)
        attn, mixed, norm, rope = self._qkv_args()
        assert A._apply_qkv_norm_rope(attn, mixed, [128, 128, 128], norm, norm, rope, None) == ("q", "k", "v")
        ((cs_shape, kw),) = calls
        assert cs_shape == (8, 128)  # one table row per (position, batch element)
        # One rounding of the norm (the unfused kernels' fp32 arithmetic), interleaved RoPE, sbhd.
        assert kw == dict(layout="sbhd", rope="interleaved", round_normed=False)
        attn.config.rotary_interleaved = False
        A._apply_qkv_norm_rope(attn, mixed, [128, 128, 128], norm, norm, rope, None)
        assert calls[-1][1]["rope"] == "half"

    @pytest.mark.parametrize("opt_in", [False, True])
    def test_joint_qkv_gemms_get_the_configs_default_backend(self, monkeypatch, opt_in):
        """The joint QKV Function's GEMMs (``gemm_fp6_out_impl`` into the joint buffer) are handed
        ``mxfp6_default_backend``'s ``default_backend``: its value with the key, None without."""
        from primus_turbo.pytorch.core.backend import BackendType

        backend = BackendType.FLYDSL_HYBRID if opt_in else None
        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", backend)
        seen = []
        monkeypatch.setattr(fm, "dit_qk_norm_rope", lambda *a, **kw: ("q", "k", "v", "q_rstd", "k_rstd"))
        monkeypatch.setattr(fm, "_linear_layouts", lambda *a: (fm.AITER,) * 3)
        monkeypatch.setattr(fm, "_pack", lambda x, *a: tuple(torch.zeros(1) for _ in range(4)))
        monkeypatch.setattr(fm, "gemm_fp6_out_impl", lambda *a, **kw: seen.append(kw))
        s_a, s_b, batch, heads, d, k = 4, 6, 2, 2, 128, 256
        bf = torch.bfloat16
        x_a, x_b = torch.zeros(s_a, batch, k, dtype=bf), torch.zeros(s_b, batch, k, dtype=bf)
        w = torch.zeros(3 * heads * d, k, dtype=bf)
        wq_a, wk_a, wq_b, wk_b = (torch.ones(d, dtype=bf) for _ in range(4))
        cos = sin = torch.zeros((s_a + s_b) * batch, d, dtype=bf)
        fm.MXFP6JointQKVFunction.forward(
            x_a, x_b, w, w, None, None, wq_a, wk_a, wq_b, wk_b, cos, sin, 1e-6, 0, 0, False, "auto", 0
        )
        assert len(seen) == 2 and all(
            kw["default_backend"] == (None if backend is None else backend.value) for kw in seen
        )

    def test_joint_qkv_gives_the_op_one_joint_buffer_with_txt_seq_len(self, monkeypatch):
        """The joint QKV prologue's call shape (Primus-Turbo's ``dit_qk_norm_rope`` refuses two views of one buffer):
        ONE joint buffer, text rows first, ``txt_seq_len``, the image streams' norm weights as ``w_q`` / ``w_k`` and the
        text ones as ``w_txt_*``, no ``txt_qkv``, ``v_out="none"``, ``return_rstd=True``."""
        s_a, s_b, batch, heads, d, k = 4, 6, 2, 2, 128, 256
        n = 3 * heads * d
        calls = []

        def op(qkv, wq, wk, cos, sin, eps, **kw):
            calls.append((qkv, wq, wk, kw))
            return "q", "k", "v", "q_rstd", "k_rstd"

        monkeypatch.setattr(fm, "dit_qk_norm_rope", op)
        monkeypatch.setattr(fm, "_linear_layouts", lambda *a: (fm.AITER,) * 3)
        monkeypatch.setattr(fm, "_pack", lambda x, *a: tuple(torch.zeros(1) for _ in range(4)))
        monkeypatch.setattr(fm, "gemm_fp6_out_impl", lambda *a, **kw: None)
        bf = torch.bfloat16
        x_a, x_b = torch.zeros(s_a, batch, k, dtype=bf), torch.zeros(s_b, batch, k, dtype=bf)
        w = torch.zeros(n, k, dtype=bf)
        wq_a, wk_a, wq_b, wk_b = (torch.full((d,), float(i), dtype=bf) for i in range(4))
        cos = sin = torch.zeros((s_a + s_b) * batch, d, dtype=bf)
        out = fm.MXFP6JointQKVFunction.forward(
            x_a, x_b, w, w, None, None, wq_a, wk_a, wq_b, wk_b, cos, sin, 1e-6, 0, 0, False, "auto", 0
        )
        ((qkv, wq, wk, kw),) = calls
        assert qkv.shape == (s_a + s_b, batch, heads, 3 * d)
        assert qkv.data_ptr() == out[3].data_ptr()  # the buffer both streams' GEMMs wrote, not a copy
        assert wq is wq_b and wk is wk_b  # the image stream's norm weights are the op's main ones
        assert kw.pop("w_txt_q") is wq_a and kw.pop("w_txt_k") is wk_a
        assert kw == dict(
            layout="sbhd",
            rope="interleaved",
            round_normed=False,
            txt_seq_len=s_a,
            v_out="none",
            return_rstd=True,
        )
        assert "txt_qkv" not in kw

    @pytest.mark.parametrize("case", ["gqa", "weight_dtype", "packed", "table_rows", "different_tables"])
    def test_shapes_the_op_does_not_take_run_the_eager_path(self, monkeypatch, case):
        """The per-tensor fallback is Primus's own eager norm + RoPE (no kernel in Primus)."""
        from primus.backends.megatron.core.models.diffusion.flux import attention as A

        def op(*a, **k):
            raise AssertionError("the op must not be called")

        monkeypatch.setattr(A, "dit_qk_norm_rope", op)
        monkeypatch.setattr(A, "apply_rotary_pos_emb", lambda x, *a, **k: x + 1)
        attn, mixed, norm, rope = self._qkv_args(
            wdtype=torch.float32 if case == "weight_dtype" else torch.bfloat16,
            gqa=case == "gqa",
            rope_rows=3 if case == "table_rows" else 2,
        )
        psp = SimpleNamespace(cu_seqlens_q=None, cu_seqlens_kv=None) if case == "packed" else None
        if case == "different_tables":
            rope = (rope[0], rope[1].clone())
        split = [256, 128, 128] if case == "gqa" else [128, 128, 128]
        q, k, v = A._apply_qkv_norm_rope(attn, mixed, split, norm, norm, rope, psp)
        assert q.shape[-1] == 128 and torch.equal(
            q, torch.ones_like(q)
        )  # norm of zeros (0), then the stub's +1
        assert v.shape[-1] == 128

    def test_joint_qkv_needs_one_epsilon_for_both_streams(self):
        from primus.backends.megatron.core.models.diffusion.flux import attention as A

        attn = SimpleNamespace(
            q_layernorm=torch.nn.RMSNorm(128, eps=1e-6), added_q_layernorm=torch.nn.RMSNorm(128, eps=1e-6)
        )
        assert A.joint_qkv_unusable_reason(attn) == ""
        attn.added_q_layernorm = torch.nn.RMSNorm(128, eps=1e-5)
        assert "epsilon" in A.joint_qkv_unusable_reason(attn)

    def test_on_raises_auto_warns(self):
        from primus.backends.megatron.core.models.diffusion.flux import attention as A

        attn = self._attn()
        with pytest.raises(RuntimeError, match="unusable: why"):
            A._init_fused_qkv_mxfp6(attn, "why")
        attn.config.mxfp6_fused_qkv = "auto"
        with pytest.warns(UserWarning, match="falling back"):
            A._init_fused_qkv_mxfp6(attn, "why")
        assert attn._fused_qkv_mxfp6 is False
        A._init_fused_qkv_mxfp6(attn, "")
        assert attn._fused_qkv_mxfp6 is True


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

S, B, H, D = 256, 2, 2, 128
K = 256
N = 3 * H * D
EPS = 1e-6


def _rnd(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).cuda()


def _freqs(s, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(s, B, 1, D // 2, generator=g) * 20.0).repeat_interleave(2, -1).cuda()


def _qkv_inputs(s=S, seed=10):
    return dict(
        x=_rnd(s, B, K, seed=seed),
        w=_rnd(N, K, seed=seed + 1, scale=K**-0.5),
        b=_rnd(N, seed=seed + 2, scale=0.1),
        wq=(1 + _rnd(D, seed=seed + 3, scale=0.2).float()).bfloat16(),
        wk=(1 + _rnd(D, seed=seed + 4, scale=0.2).float()).bfloat16(),
        freqs=_freqs(s, seed + 5),
        g=[_rnd(s, B, H, D, seed=seed + 6 + i) for i in range(3)],
    )


_LEAVES = ("x", "w", "b", "wq", "wk")


def rope_cos_sin(freqs, dtype):
    from primus_turbo.pytorch.ops import dit_qk_norm_rope_cos_sin

    return dit_qk_norm_rope_cos_sin(freqs, dtype)


def _fused(d, precision=0, strided_v=False, mode=mx.WGRAD_RETURN):
    leaves = [d[n].clone().requires_grad_(True) for n in _LEAVES]
    cos, sin = rope_cos_sin(d["freqs"], torch.bfloat16)
    out = fm.MXFP6QKVNormRopeFunction.apply(*leaves, cos, sin, EPS, mode, True, "auto", precision, strided_v)[
        :3
    ]
    torch.autograd.backward(out, d["g"])
    return [o.detach().contiguous() for o in out] + [t.grad for t in leaves], out


def _unfused(d, precision=0):
    """MXFP6 linear, then the Triton whole-QKV op: the same forward, the gradient written then packed."""
    from primus_turbo.pytorch.ops import dit_qk_norm_rope

    leaves = [d[n].clone().requires_grad_(True) for n in _LEAVES]
    x, w, b, wq, wk = leaves
    cos, sin = rope_cos_sin(d["freqs"], torch.bfloat16)
    mixed = mx.MXFP6LinearFunction.apply(x, w, b, mx.WGRAD_RETURN, True, "auto", precision)[0]
    out = dit_qk_norm_rope(
        mixed.view(S, B, H, 3 * D),
        wq,
        wk,
        cos,
        sin,
        EPS,
        layout="sbhd",
        rope="interleaved",
        round_normed=False,
    )
    torch.autograd.backward(out, d["g"])
    return [o.detach() for o in out] + [t.grad for t in leaves]


@requires_mxfp6
class TestQKVFunctionGPU:
    @pytest.mark.parametrize("precision", [0, mx.DGRAD_FP4 | mx.WGRAD_FP4])
    def test_against_the_unfused_composition(self, precision):
        d = _qkv_inputs()
        fused, _ = _fused(d, precision)
        ref = _unfused(d, precision)
        for name, a, b in zip(("q", "k", "v"), fused[:3], ref[:3]):
            assert torch.equal(a, b), name  # same GEMM, same Triton forward
        # The backward packs d(mixed_qkv) computed in the prologue instead of the Triton op's bf16 output:
        # equal up to the packer's resolution (a few codes one step apart).
        tol = 0.15 if precision else 0.05
        for name, a, b in zip(("dx", "dw", "db", "dwq", "dwk"), fused[3:], ref[3:]):
            rel = (a.float() - b.float()).norm() / b.float().norm()
            assert rel < tol, f"{name}: relative error {rel:.3e}"

    @pytest.mark.parametrize("precision", [0, mx.DGRAD_FP4 | mx.WGRAD_FP4])
    def test_strided_v_is_bitwise_the_copy(self, precision):
        d = _qkv_inputs(seed=30)
        copied, out_c = _fused(d, precision, strided_v=False)
        strided, out_s = _fused(d, precision, strided_v=True)
        assert out_c[2].is_contiguous() and not out_s[2].is_contiguous()
        assert out_s[2].stride()[-2] == 3 * D  # a view of the projection output
        for a, b in zip(copied, strided):
            assert torch.equal(a, b)

    def test_no_grad_forward_matches(self):
        d = _qkv_inputs(seed=40)
        cos, sin = rope_cos_sin(d["freqs"], torch.bfloat16)
        args = [d[n] for n in _LEAVES]
        with torch.no_grad():
            out = fm.MXFP6QKVNormRopeFunction.apply(
                *args, cos, sin, EPS, mx.WGRAD_RETURN, False, "auto", 0, True
            )
        assert out[6] is None  # no column packs without a backward
        trained, _ = _fused(d, 0, strided_v=True)
        for a, b in zip(out[:3], trained[:3]):
            assert torch.equal(a.contiguous(), b)

    def test_overwrite_mode_writes_main_grad(self):
        d = _qkv_inputs(seed=50)
        want, _ = _fused(d)
        leaves = [d[n].clone().requires_grad_(True) for n in _LEAVES]
        leaves[1].main_grad = torch.full_like(d["w"], float("nan"))
        cos, sin = rope_cos_sin(d["freqs"], torch.bfloat16)
        out = fm.MXFP6QKVNormRopeFunction.apply(
            *leaves, cos, sin, EPS, mx.WGRAD_OVERWRITE, True, "auto", 0, False
        )[:3]
        torch.autograd.backward(out, d["g"])
        assert torch.equal(leaves[1].main_grad, want[4])
        assert torch.equal(leaves[0].grad, want[3])

    @pytest.mark.parametrize("precision", [0, mx.DGRAD_FP4 | mx.WGRAD_FP4])
    def test_joint_equals_two_streams_and_the_cat(self, precision):
        a, b = _qkv_inputs(seed=60), _qkv_inputs(seed=70)
        g = [torch.cat([ga, gb]) for ga, gb in zip(a["g"], b["g"])]
        la = [a[n].clone().requires_grad_(True) for n in _LEAVES]
        lb = [b[n].clone().requires_grad_(True) for n in _LEAVES]
        ca, sa = rope_cos_sin(a["freqs"], torch.bfloat16)
        cb, sb = rope_cos_sin(b["freqs"], torch.bfloat16)
        # One table over the joint sequence, stream a's positions first.
        cj, sj = rope_cos_sin(torch.cat([a["freqs"], b["freqs"]]), torch.bfloat16)
        assert torch.equal(cj, torch.cat([ca, cb])) and torch.equal(sj, torch.cat([sa, sb]))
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
            cj,
            sj,
            EPS,
            mx.WGRAD_RETURN,
            mx.WGRAD_RETURN,
            True,
            "auto",
            precision,
        )[:3]
        # q / k are fresh contiguous tensors; v is one strided view over both streams (no copy).
        assert out[0].is_contiguous() and out[1].is_contiguous() and out[2].stride()[-2] == 3 * D
        torch.autograd.backward(out, g)
        joint = [o.detach().contiguous() for o in out] + [t.grad for t in la + lb]

        ra = [a[n].clone().requires_grad_(True) for n in _LEAVES]
        rb = [b[n].clone().requires_grad_(True) for n in _LEAVES]
        qa = fm.MXFP6QKVNormRopeFunction.apply(
            *ra, ca, sa, EPS, mx.WGRAD_RETURN, True, "auto", precision, True
        )[:3]
        qb = fm.MXFP6QKVNormRopeFunction.apply(
            *rb, cb, sb, EPS, mx.WGRAD_RETURN, True, "auto", precision, True
        )[:3]
        cat = [torch.cat([x, y]) for x, y in zip(qa, qb)]
        torch.autograd.backward(cat, g)
        ref = [c.detach() for c in cat] + [t.grad for t in ra + rb]
        for i, (x, y) in enumerate(zip(joint, ref)):
            assert torch.equal(x, y), i

    def test_compile_matches_eager(self):
        torch._dynamo.reset()
        d = _qkv_inputs(seed=80)
        cos, sin = rope_cos_sin(d["freqs"], torch.bfloat16)

        def fn(x, w, b, wq, wk):
            return fm.MXFP6QKVNormRopeFunction.apply(
                x, w, b, wq, wk, cos, sin, EPS, mx.WGRAD_RETURN, True, "auto", 0, True
            )[:3]

        def run(f):
            leaves = [d[n].clone().requires_grad_(True) for n in _LEAVES]
            out = f(*leaves)
            torch.autograd.backward(out, d["g"])
            return [o.detach().contiguous() for o in out] + [t.grad for t in leaves]

        for e, c in zip(run(fn), run(torch.compile(fn, fullgraph=True))):
            assert torch.equal(e, c)


# ---------------------------------------------------------------------------
# The Flux attention modules (GPU)
# ---------------------------------------------------------------------------


def _flux_config(**keys):
    from primus.backends.megatron.core.models.diffusion.flux.config import FluxConfig

    return FluxConfig(
        num_joint_layers=1,
        num_single_layers=1,
        hidden_size=K,
        num_attention_heads=H,
        ffn_hidden_size=4 * K,
        axes_dim=(16, 56, 56),
        transformer_impl="local",
        fp6="mxfp6",
        params_dtype=torch.bfloat16,
        bf16=True,
        activation_func=functools.partial(F.gelu, approximate="tanh"),
        **keys,
    )


KEYSETS = {
    "unfused": {},
    "qk_rope": dict(mxfp6_fused_qk_rope=True),
    "fused_qkv": dict(mxfp6_fused_qk_rope=True, mxfp6_fused_qkv="on"),
    "strided_v": dict(mxfp6_fused_qk_rope=True, mxfp6_fused_qkv="on", mxfp6_strided_v=True),
    "joint_qkv": dict(
        mxfp6_fused_qk_rope=True,
        mxfp6_fused_qkv="on",
        mxfp6_strided_v=True,
        mxfp6_joint_qkv=True,
    ),
}


@requires_mxfp6
class TestFluxAttentionGPU:
    @pytest.fixture(autouse=True)
    def setup(self, init_parallel_state, monkeypatch):
        from primus.backends.megatron.core.extensions import primus_turbo_local_spec

        monkeypatch.setattr(
            primus_turbo_local_spec, "get_args", lambda: SimpleNamespace(enable_turbo_attention_float8=False)
        )
        # The keysets are compared bit for bit, so nothing timing-dependent may pick a kernel per keyset:
        # - attention on aiter, with Primus-Turbo's backend auto-tune off (its key has no strides, so an
        #   earlier test that enabled it could leave the contiguous and the strided-v calls on two backends).
        from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager

        GlobalBackendManager.set_auto_tune(False)
        GlobalBackendManager.set_attn_backend(BackendType.AITER)
        yield
        GlobalBackendManager.reset()
        torch._dynamo.reset()

    @staticmethod
    def _build(kind, keys, state=None):
        from megatron.core.transformer.spec_utils import build_module

        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )

        config = _flux_config(**keys)
        specs = get_flux_layer_spec(config, backend=None).layer_specs
        spec = next(
            s for s in specs if (s.module.__name__ == "MMDiTLayer") == (kind == "joint")
        ).submodules.self_attention
        torch.manual_seed(0)
        attn = build_module(spec, config=config, layer_number=1).cuda().bfloat16()
        if state is not None:
            attn.load_state_dict(state)
        return attn

    @staticmethod
    def _run(attn, kind, compiled=False):
        x = _rnd(S, B, K, seed=90).requires_grad_(True)
        freqs = _freqs(2 * S if kind == "joint" else S, 91)
        attn.zero_grad(set_to_none=True)
        f = torch.compile(attn) if compiled else attn
        if kind == "joint":
            ctx = _rnd(S, B, K, seed=92).requires_grad_(True)
            out, enc = f(x, None, rotary_pos_emb=freqs, additional_hidden_states=ctx)
            loss = out.float().square().mean() + enc.float().square().mean()
            leaves, outs = (x, ctx), (out, enc)
        else:
            out, _ = f(x, None, rotary_pos_emb=freqs)
            loss = out.float().square().mean()
            leaves, outs = (x,), (out,)
        loss.backward()
        grads = {n: p.grad.clone() for n, p in attn.named_parameters() if p.grad is not None}
        return [o.detach() for o in outs], [t.grad for t in leaves], grads

    @pytest.mark.parametrize("kind", ["joint", "single"])
    def test_keysets(self, kind):
        base = self._build(kind, {})
        state = base.state_dict()
        runs = {}
        for name, keys in KEYSETS.items():
            if kind == "single" and name == "joint_qkv":
                continue
            attn = self._build(kind, keys, state)
            if name in ("fused_qkv", "strided_v", "joint_qkv"):
                assert attn._fused_qkv_mxfp6
            runs[name] = self._run(attn, kind)
        # The fused forwards apply the same Triton norm + RoPE (rounded once) and the same GEMMs.
        for name in runs:
            if name != "unfused":
                for a, b in zip(runs[name][0], runs["qk_rope"][0]):
                    assert torch.equal(a, b), name
        # strided v: bit for bit the per-stream fused path, gradients included (the concatenation copies v).
        if "strided_v" in runs:
            for a, b in zip(runs["strided_v"][1], runs["fused_qkv"][1]):
                assert torch.equal(a, b)
            for p, g in runs["fused_qkv"][2].items():
                assert torch.equal(runs["strided_v"][2][p], g), p
        # joint q / k / v: one op call writes the joint tensors (no concatenation); the gradients agree to the
        # attention backward's rounding (the Functions themselves are bitwise:
        # TestQKVFunctionGPU.test_joint_equals_two_streams_and_the_cat).
        if "joint_qkv" in runs:
            for a, b in zip(runs["joint_qkv"][1], runs["fused_qkv"][1]):
                torch.testing.assert_close(a, b, rtol=2e-2, atol=1e-2 * b.abs().max().item())
            for p, g in runs["fused_qkv"][2].items():
                rel = (runs["joint_qkv"][2][p].float() - g.float()).norm() / g.float().norm().clamp_min(1e-12)
                assert rel < 1e-2, (p, rel.item())
        # Unfused (norm rounded, then RoPE in bf16) and fused: bf16 rounding apart.
        for a, b in zip(runs["unfused"][0], runs["qk_rope"][0]):
            torch.testing.assert_close(a, b, rtol=5e-2, atol=5e-2)
        for p, g in runs["qk_rope"][2].items():
            for other in ("unfused", "fused_qkv"):
                rel = (runs[other][2][p].float() - g.float()).norm() / g.float().norm().clamp_min(1e-12)
                assert rel < 0.1, (other, p, rel.item())

    @pytest.mark.parametrize("kind", ["joint", "single"])
    def test_compiled_matches_eager(self, kind):
        keys = KEYSETS["joint_qkv"] if kind == "joint" else KEYSETS["strided_v"]
        attn = self._build(kind, keys)
        eager = self._run(attn, kind)
        compiled = self._run(attn, kind, compiled=True)
        for a, b in zip(eager[0] + eager[1], compiled[0] + compiled[1]):
            assert torch.equal(a, b)
        for p, g in eager[2].items():
            assert torch.equal(compiled[2][p], g), p
