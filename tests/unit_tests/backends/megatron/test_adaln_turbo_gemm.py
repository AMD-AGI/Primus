###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The AdaLN modulation linear on Primus-Turbo's AdaLN GEMMs (``adaln_gemm_backend``) with its wgrad into
``main_grad`` (``adaln_wgrad_main_grad``): ``diffusion/common/adaln_linear.py``.

CPU: config keys and validation, the per-layer plan (keys, TP / SP, a Turbo without the ops or a GPU without the
kernels), which calls Turbo serves per pass, the torch path of ``AdaLNLinearFunction`` bitwise equal to Megatron's linear
(forward ``x @ W^T`` then ``+ b``; dgrad, wgrad, bias grad) in every wgrad mode, and the ownership patch trusting
the new producer.

gfx950 with Turbo's AdaLN ops: the Turbo path bitwise equal to the composition of the ops, close to fp64, the
wgrad stored into ``main_grad`` and recorded (overwrite) or added (accumulate), unsupported shapes on torch, a
shape outside the dgrad's envelope with only its dgrad on torch, the
``AdaLN`` module end to end, and ``torch.compile`` without graph breaks and with the eager bits.
"""

import warnings
from types import SimpleNamespace

import pytest
import torch

al = pytest.importorskip(
    "primus.backends.megatron.core.models.diffusion.common.adaln_linear",
    reason="needs a Primus-Turbo with the MXFP6 op layer",
)
grad_ownership = pytest.importorskip("primus_turbo.pytorch.core.grad_ownership")

K = 3072
NS = (18432, 9216)
PASSES = ("fwd", "dgrad", "wgrad")


@pytest.fixture(autouse=True)
def _clean_ownership_state():
    grad_ownership._written = set()
    yield
    grad_ownership._written = set()


@pytest.fixture
def one_microbatch(monkeypatch):
    from megatron.core import num_microbatches_calculator as nmc

    monkeypatch.setattr(nmc, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", SimpleNamespace(get=lambda: 1))


def _diffusion_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.common.config import (
        BaseDiffusionConfig,
    )

    defaults = dict(hidden_size=256, num_attention_heads=8, num_layers=1, params_dtype=torch.bfloat16)
    defaults.update(overrides)
    return BaseDiffusionConfig(**defaults)


def _x(*shape, seed, scale=1.0, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(*shape, generator=g, device=device) * scale).to(torch.bfloat16)


def _operands(n, seed, device="cpu", m=32, k=K):
    x = torch.nn.functional.silu(_x(m, k, seed=seed, device=device))
    w = _x(n, k, seed=seed + 1, scale=0.02, device=device)
    b = _x(n, seed=seed + 2, scale=0.1, device=device)
    g = _x(m, n, seed=seed + 3, scale=0.01, device=device)
    return x, w, b, g


def _megatron_linear(x, w, b, g):
    """Megatron's LinearWithGradAccumulationAndAsyncCommunication at TP=1 without fusion, its formulas: the
    reference (forward ``x @ W^T`` then ``+ b``, dgrad ``g @ W``, wgrad ``g^T @ x``, bias ``g.sum(0)``)."""
    return torch.matmul(x, w.t()) + b, g.matmul(w), g.t().matmul(x), g.sum(dim=0)


def _function(x, w, b, g, use_turbo, mode, main_grad=None):
    xx, ww, bb = (t.clone().requires_grad_(True) for t in (x, w, b))
    if main_grad is not None:
        ww.main_grad = main_grad
    out = al.AdaLNLinearFunction.apply(xx, ww, bb, use_turbo, mode)
    out.backward(g)
    return out.detach(), xx.grad, ww, bb.grad


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults(self):
        cfg = _diffusion_config()
        assert cfg.adaln_gemm_backend == "hipblaslt" and not cfg.adaln_wgrad_main_grad

    def test_recipe_keys_without_fp6(self):
        cfg = _diffusion_config(adaln_gemm_backend="turbo", adaln_wgrad_main_grad=True)
        assert cfg.fp6 is None

    def test_unknown_backend(self):
        with pytest.raises(ValueError, match="adaln_gemm_backend"):
            _diffusion_config(adaln_gemm_backend="aiter")


def _cfg(**kw):
    base = dict(
        adaln_gemm_backend="hipblaslt",
        adaln_wgrad_main_grad=False,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class TestPlan:
    def test_off_by_default(self):
        assert al.adaln_linear_plan(_cfg(), SimpleNamespace()) == (False, False, False, False)

    def test_wgrad_main_grad_only(self):
        assert al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True), SimpleNamespace()) == (
            True,
            False,
            True,
            True,
        )

    def test_cuda_graphs_forbid_the_overwrite(self):
        plan = al.adaln_linear_plan(
            _cfg(adaln_wgrad_main_grad=True, enable_cuda_graph=True), SimpleNamespace()
        )
        assert plan == (True, False, True, False)

    def test_turbo(self, monkeypatch):
        monkeypatch.setattr(al, "adaln_gemm_available", lambda: True)
        monkeypatch.setattr(al, "adaln_gemm_supported", lambda m, n, k, pass_=None: True)
        assert al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo"), SimpleNamespace()) == (
            True,
            True,
            False,
            True,
        )

    def test_turbo_without_kernels_here_runs_torch(self, monkeypatch):
        monkeypatch.setattr(al, "adaln_gemm_available", lambda: False)
        monkeypatch.setattr(al, "adaln_gemm_supported", lambda m, n, k, pass_=None: True)
        with pytest.warns(UserWarning, match="run on torch"):
            plan = al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo"), SimpleNamespace())
        assert plan == (True, False, False, True)

    def test_turbo_without_the_ops_runs_torch(self, monkeypatch):
        monkeypatch.setattr(al, "adaln_gemm_supported", None)
        with pytest.warns(UserWarning, match="no AdaLN GEMM ops"):
            plan = al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo"), SimpleNamespace())
        assert plan == (True, False, False, True)

    @pytest.mark.parametrize("kw", [dict(tensor_model_parallel_size=2), dict(sequence_parallel=True)])
    def test_parallel_linear_keeps_megatron(self, kw):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            plan = al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True, **kw), SimpleNamespace())
        assert plan == (False, False, False, False)

    def test_skip_bias_add_keeps_megatron(self):
        plan = al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True), SimpleNamespace(skip_bias_add=True))
        assert plan == (False, False, False, False)


class TestServes:
    @pytest.mark.skipif(al.adaln_gemm_supported is None, reason="a Primus-Turbo without the AdaLN ops")
    def test_shapes_dtypes_bias(self):
        bf = dict(dtype=torch.bfloat16, device="meta")
        x, b = torch.empty(32, K, **bf), torch.empty(9216, **bf)
        w = torch.empty(9216, K, **bf)
        for p in PASSES:
            assert al._turbo_serves(True, x, w, b, p)
            assert not al._turbo_serves(False, x, w, b, p)
            assert not al._turbo_serves(True, x, w, None, p)
            assert not al._turbo_serves(True, torch.empty(128, K, **bf), w, b, p)
            assert not al._turbo_serves(True, x, torch.empty(1536, K, **bf), torch.empty(1536, **bf), p)
            assert not al._turbo_serves(True, x.float(), w, b, p)

    @pytest.mark.skipif(al.adaln_gemm_supported is None, reason="a Primus-Turbo without the AdaLN ops")
    def test_per_pass_at_micro_batch_64(self):
        # M 64: the forward and wgrad are in the envelope, the dgrad stops at M 32
        bf = dict(dtype=torch.bfloat16, device="meta")
        x, w, b = torch.empty(64, K, **bf), torch.empty(18432, K, **bf), torch.empty(18432, **bf)
        assert [al._turbo_serves(True, x, w, b, p) for p in PASSES] == [True, False, True]


class TestTorchPath:
    """``use_turbo=False``: the values of Megatron's linear, wherever the weight gradient goes."""

    def test_return(self):
        x, w, b, g = _operands(256, 1, k=128)
        out, dx, ww, db = _function(x, w, b, g, False, al.WGRAD_RETURN)
        ref = _megatron_linear(x, w, b, g)
        for got, want in zip((out, dx, ww.grad, db), ref):
            assert torch.equal(got, want)

    @pytest.mark.parametrize("mode", ["accumulate", "overwrite"])
    def test_main_grad_add(self, mode):
        # overwrite needs a Turbo GEMM; on torch the gradient is added (the slice is cleared as usual)
        x, w, b, g = _operands(256, 2, k=128)
        main_grad = torch.full((256, 128), 0.5, dtype=torch.bfloat16)
        m = al.WGRAD_ACCUMULATE if mode == "accumulate" else al.WGRAD_OVERWRITE
        out, dx, ww, db = _function(x, w, b, g, False, m, main_grad=main_grad)
        ref = _megatron_linear(x, w, b, g)
        assert torch.equal(out, ref[0]) and torch.equal(dx, ref[1]) and torch.equal(db, ref[3])
        assert torch.equal(main_grad, torch.full_like(main_grad, 0.5).add_(ref[2]))
        assert ww.grad.shape == w.shape  # the placeholder the DDP hook drops
        assert not grad_ownership._written

    def test_forward_selects_mode_and_claims(self, one_microbatch):
        x, w, b, g = _operands(256, 3, k=128)
        linear = SimpleNamespace(weight=w.clone().requires_grad_(True), bias=b.clone().requires_grad_(True))
        linear.weight.main_grad = torch.zeros(256, 128, dtype=torch.bfloat16)
        out = al.adaln_linear_forward(x.unsqueeze(1), linear, False, True, True)
        assert out.shape == (32, 1, 256) and linear.weight.grad_added_to_main_grad
        out.backward(g.unsqueeze(1))
        assert torch.equal(linear.weight.main_grad, _megatron_linear(x, w, b, g)[2])


class TestOwnershipPatch:
    def test_trusts_adaln_wgrad_main_grad(self, monkeypatch):
        gbo = pytest.importorskip("primus.backends.megatron.patches.turbo.grad_buffer_ownership_patches")
        monkeypatch.setattr(gbo, "_DISABLED", False)
        monkeypatch.setattr(
            gbo,
            "get_args",
            lambda ctx: SimpleNamespace(
                gradient_accumulation_fusion=False,
                mxfp6_fused_wgrad_accum=False,
                adaln_wgrad_main_grad=True,
            ),
        )
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)
        assert gbo._is_enabled(ctx=None) is True


# ---------------------------------------------------------------------------
# gfx950
# ---------------------------------------------------------------------------


def _turbo_here():
    return al.adaln_gemm_available is not None and torch.cuda.is_available() and al.adaln_gemm_available()


requires_adaln = pytest.mark.skipif(not _turbo_here(), reason="gfx950 and a Primus-Turbo with the AdaLN ops")


def _ops_composition(x, w, b, g):
    ops = torch.ops.primus_turbo
    return ops.adaln_gemm_fwd(x, w, b), ops.adaln_gemm_dgrad(g, w), ops.adaln_gemm_wgrad(g, x), g.sum(0)


@requires_adaln
class TestTurboPathGPU:
    @pytest.mark.parametrize("n", NS)
    def test_return_equals_the_ops_and_is_close_to_fp64(self, n):
        x, w, b, g = _operands(n, 10, device="cuda")
        out, dx, ww, db = _function(x, w, b, g, True, al.WGRAD_RETURN)
        for got, want in zip((out, dx, ww.grad, db), _ops_composition(x, w, b, g)):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        gold = (x.double() @ w.double().T + b.double(), g.double() @ w.double(), g.double().T @ x.double())
        ref = (torch.addmm(b, x, w.T), g @ w, g.T @ x)
        for got, r, gd in zip((out, dx, ww.grad), ref, gold):
            err = lambda t: ((t.double() - gd).abs().max() / gd.abs().max()).item()  # noqa: E731
            assert err(got) <= 1.5 * err(r) + 1e-3

    @pytest.mark.parametrize("n", NS)
    def test_overwrite_stores_into_main_grad_and_records(self, n):
        x, w, b, g = _operands(n, 11, device="cuda")
        flat = torch.full((n * K + 128,), float("nan"), dtype=torch.bfloat16, device="cuda")
        main_grad = flat[64 : 64 + n * K].view(n, K)  # a slice of a flat grad buffer
        _, _, ww, _ = _function(x, w, b, g, True, al.WGRAD_OVERWRITE, main_grad=main_grad)
        want = torch.ops.primus_turbo.adaln_gemm_wgrad(g, x)
        assert torch.equal(main_grad.view(torch.int16), want.view(torch.int16))
        assert (main_grad.data_ptr(), main_grad.numel(), main_grad.dtype) in grad_ownership._written
        assert torch.isnan(flat[:64]).all() and torch.isnan(flat[64 + n * K :]).all()

    def test_accumulate_adds_and_does_not_record(self):
        n = 9216
        x, w, b, g = _operands(n, 12, device="cuda")
        main_grad = torch.full((n, K), 0.25, dtype=torch.bfloat16, device="cuda")
        _function(x, w, b, g, True, al.WGRAD_ACCUMULATE, main_grad=main_grad)
        want = torch.full_like(main_grad, 0.25).add_(torch.ops.primus_turbo.adaln_gemm_wgrad(g, x))
        assert torch.equal(main_grad, want) and not grad_ownership._written

    def test_unserved_shape_runs_torch(self):
        x, w, b, g = _operands(1536, 13, device="cuda")  # N below every pass's envelope: no AdaLN kernel
        got = _function(x, w, b, g, True, al.WGRAD_RETURN)
        ref = _megatron_linear(x, w, b, g)
        for a, r in zip((got[0], got[1], got[2].grad, got[3]), ref):
            assert torch.equal(a, r)

    def test_dgrad_outside_its_envelope_runs_torch(self):
        # M 64: the forward and wgrad on Turbo, the dgrad (envelope M <= 32) on torch
        n = 18432
        x, w, b, g = _operands(n, 15, device="cuda", m=64)
        out, dx, ww, db = _function(x, w, b, g, True, al.WGRAD_RETURN)
        ops = torch.ops.primus_turbo
        assert torch.equal(out.view(torch.int16), ops.adaln_gemm_fwd(x, w, b).view(torch.int16))
        assert torch.equal(dx, g.matmul(w))
        assert torch.equal(ww.grad.view(torch.int16), ops.adaln_gemm_wgrad(g, x).view(torch.int16))
        assert torch.equal(db, g.sum(0))

    def test_compiled_matches_eager_without_graph_breaks(self):
        torch._dynamo.reset()
        n = 18432
        x, w, b, g = _operands(n, 14, device="cuda")

        def fn(x, w, b):
            return al.AdaLNLinearFunction.apply(x, w, b, True, al.WGRAD_RETURN)

        explanation = torch._dynamo.explain(fn)(x, w, b)
        assert explanation.graph_break_count == 0, explanation.break_reasons

        def run(f):
            xx, ww, bb = (t.clone().requires_grad_(True) for t in (x, w, b))
            out = f(xx, ww, bb)
            out.backward(g)
            return out, xx.grad, ww.grad, bb.grad

        for eager, compiled in zip(run(fn), run(torch.compile(fn))):
            assert torch.equal(eager.view(torch.int16), compiled.view(torch.int16))


@requires_adaln
class TestAdaLNModuleGPU:
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @pytest.mark.parametrize("chunks", [6, 3])
    def test_module_routes_and_matches_the_function(self, chunks, one_microbatch):
        from primus.backends.megatron.core.models.diffusion.common.normalization import (
            AdaLN,
        )

        if getattr(AdaLN, "_jit_fuser_applied", False):
            pytest.skip("AdaLN's methods were jit-fused by an earlier test; this one compares eager bits")
        config = _diffusion_config(
            hidden_size=K,
            num_attention_heads=24,
            adaln_gemm_backend="turbo",
            adaln_wgrad_main_grad=True,
        )
        plain = _diffusion_config(hidden_size=K, num_attention_heads=24)
        for cfg in (config, plain):
            cfg.enable_torch_compile = (
                True  # keeps AdaLN eager here (no jit_fuser), as under per-block compile
            )
        torch.manual_seed(0)
        mod = AdaLN(
            config, n_adaln_chunks=chunks, modulation_bias=True, init_method=torch.nn.init.normal_
        ).cuda()
        ref = AdaLN(plain, n_adaln_chunks=chunks, modulation_bias=True).cuda()
        ref.load_state_dict(mod.state_dict())
        assert mod._adaln_fn == (True, True, True, True) and ref._adaln_fn[0] is False
        lin = mod.adaLN_modulation[-1]
        lin.weight.main_grad = torch.zeros_like(lin.weight)
        lin.weight.grad_added_to_main_grad = False
        c = _x(32, K, seed=20, device="cuda")
        g = _x(32, chunks * K, seed=21, scale=0.01, device="cuda")
        out = torch.cat(mod(c), dim=-1)
        out.backward(g)
        x = torch.nn.functional.silu(c)
        want = _ops_composition(x, lin.weight.detach(), lin.bias.detach(), g)
        assert torch.equal(out.detach().view(torch.int16), want[0].view(torch.int16))
        assert torch.equal(lin.weight.main_grad.view(torch.int16), want[2].view(torch.int16))
        assert torch.equal(lin.bias.grad, want[3])
        assert lin.weight.grad_added_to_main_grad
        # Megatron's path (hipBLASLt + a separate bias add): the same function to bf16 rounding
        ref_out = torch.cat(ref(c), dim=-1)
        assert ((ref_out.float() - out.float()).abs().max() / ref_out.float().abs().max()).item() < 2e-2
