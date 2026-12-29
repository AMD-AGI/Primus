###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The AdaLN modulation linear on Primus-Turbo's AdaLN GEMMs (``adaln_gemm_backend``) with its wgrad into
``main_grad`` (``adaln_wgrad_main_grad``): ``diffusion/common/adaln_linear.py``.

CPU: config keys and validation, the per-layer plan (keys, TP / SP, a Turbo without the ops or a GPU without the
kernels), which calls Turbo serves per pass, the torch path of ``AdaLNLinearFunction`` bitwise equal to Megatron's linear
(forward ``x @ W^T`` then ``+ b``; dgrad, wgrad, bias grad) in every wgrad mode, the ownership patch trusting
the new producer only on Turbo's GEMM, AdaLN calling the linear as a module (a forward pre-hook runs before the
GEMM, as Megatron's DDP all-gather hook needs) and the state-dict and sharded-state-dict keys with the keys on
and off.

gfx950 with Turbo's AdaLN ops: the Turbo path bitwise equal to the composition of the ops, close to fp64, the
wgrad stored into ``main_grad`` and recorded (overwrite) or added (accumulate), unsupported shapes on torch, a
shape outside the dgrad's envelope with only its dgrad on torch, the
``AdaLN`` module end to end, and ``torch.compile`` without graph breaks and with the eager bits.
"""

import re
import warnings
from types import SimpleNamespace

import pytest
import torch

# Primus-Turbo's own import queries the device and raises RuntimeError on a host without a GPU: skip there.
try:
    import primus.backends.megatron.core.models.diffusion.common.adaln_linear as al
except RuntimeError as exc:
    if torch.cuda.is_available():  # a GPU is present: this is an import regression, not a missing device
        raise
    pytest.skip(f"Primus-Turbo does not import on a host without a GPU: {exc}", allow_module_level=True)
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


_JIT_FUSED_ADALN_METHODS = (
    "forward",
    "modulate",
    "scale_add",
    "modulated_layernorm",
    "scaled_modulated_layernorm",
)


@pytest.fixture
def plain_adaln_methods(monkeypatch):
    """Run the test with AdaLN's methods eager, whatever an earlier test built.

    Building an AdaLN without torch.compile swaps five of its methods for jit_fuser (torch.compile) wrappers at class
    level for the rest of the process; the bitwise checks compare eager bits. Undo an earlier swap through
    ``__wrapped__`` and turn the swap off; monkeypatch puts the class back as it was after the test. The same fixture
    as ``_plain_adaln_methods`` in ``diffusion/test_flux_single_block_graph.py``, local to this file and not autouse.
    """
    from primus.backends.megatron.core.models.diffusion.common.normalization import (
        AdaLN,
    )

    if getattr(AdaLN, "_jit_fuser_applied", False):
        for name in _JIT_FUSED_ADALN_METHODS:
            method = AdaLN.__dict__[name]
            monkeypatch.setattr(AdaLN, name, getattr(method, "__wrapped__", method))
        monkeypatch.setattr(AdaLN, "_jit_fuser_applied", False)
    monkeypatch.setattr(AdaLN, "_apply_jit_fuser", classmethod(lambda cls: None))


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

    def test_the_backends_are_defined_once(self):
        from primus.backends.megatron.core.models.diffusion.common import (
            config as common_config,
        )

        assert al.ADALN_GEMM_BACKENDS is common_config.ADALN_GEMM_BACKENDS == ("hipblaslt", "turbo")
        # the config and the plan reject an unknown backend with the same list
        listed = re.escape(str(list(al.ADALN_GEMM_BACKENDS)))
        with pytest.raises(ValueError, match=rf"adaln_gemm_backend must be one of {listed}, got 'aiter'"):
            _diffusion_config(adaln_gemm_backend="aiter")
        with pytest.raises(ValueError, match=rf"adaln_gemm_backend must be one of {listed}, got 'aiter'"):
            al.adaln_linear_plan(SimpleNamespace(adaln_gemm_backend="aiter"))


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
        assert al.adaln_linear_plan(_cfg()) == (False, False, False, False)

    def test_wgrad_main_grad_only(self):
        assert al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True)) == (
            True,
            False,
            True,
            True,
        )

    def test_wgrad_main_grad_with_turbo_off_uses_no_turbo_gemm(self):
        """``enable_primus_turbo: false`` keeps the key (FluxConfig refuses only the Turbo GEMM backend with it): the
        plan runs the weight gradient on torch, whatever else the config says."""
        plan = al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True, enable_primus_turbo=False))
        assert plan == (True, False, True, True)

    def test_cuda_graphs_forbid_the_overwrite(self):
        plan = al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True, enable_cuda_graph=True))
        assert plan == (True, False, True, False)

    def test_turbo(self, monkeypatch):
        monkeypatch.setattr(al, "adaln_gemm_available", lambda: True)
        monkeypatch.setattr(al, "adaln_gemm_supported", lambda m, n, k, pass_=None: True)
        assert al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo")) == (
            True,
            True,
            False,
            True,
        )

    def test_turbo_without_kernels_here_runs_torch(self, monkeypatch):
        monkeypatch.setattr(al, "adaln_gemm_available", lambda: False)
        monkeypatch.setattr(al, "adaln_gemm_supported", lambda m, n, k, pass_=None: True)
        with pytest.warns(UserWarning, match="run on torch"):
            plan = al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo"))
        assert plan == (True, False, False, True)

    def test_turbo_without_the_ops_runs_torch(self, monkeypatch):
        monkeypatch.setattr(al, "adaln_gemm_supported", None)
        with pytest.warns(UserWarning, match="no AdaLN GEMM ops"):
            plan = al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo"))
        assert plan == (True, False, False, True)

    @pytest.mark.parametrize("kw", [dict(tensor_model_parallel_size=2), dict(sequence_parallel=True)])
    def test_parallel_linear_keeps_megatron(self, kw):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            plan = al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True, **kw))
        assert plan == (False, False, False, False)

    def test_plan_is_a_named_tuple(self):
        plan = al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True))
        assert (plan.use_function, plan.use_turbo, plan.fuse_wgrad, plan.overwrite_allowed) == plan


class TestMegatronFSDP:
    """``adaln_wgrad_main_grad`` needs Megatron DDP: Megatron-FSDP resets ``grad_added_to_main_grad`` when it
    unshards a weight and then copies the placeholder gradient the layer returns into ``main_grad``."""

    @staticmethod
    def _args(monkeypatch, **flags):
        import megatron.training.global_vars as global_vars

        monkeypatch.setattr(global_vars, "get_args", lambda: SimpleNamespace(**flags))

    @pytest.mark.parametrize("flag", ["use_megatron_fsdp", "use_custom_fsdp"])
    def test_wgrad_main_grad_is_refused(self, monkeypatch, flag):
        self._args(monkeypatch, **{flag: True})
        with pytest.raises(
            ValueError, match=r"main_grad \(adaln_wgrad_main_grad\).*needs Megatron DDP"
        ) as err:
            al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True))
        assert "mxfp6" not in str(err.value) and "Turn it off" in str(err.value)

    def test_the_backend_alone_is_not_refused(self, monkeypatch):
        # the Turbo GEMMs return the weight gradient to autograd without the key: nothing is written into main_grad
        monkeypatch.setattr(al, "adaln_gemm_available", lambda: True)
        monkeypatch.setattr(al, "adaln_gemm_supported", lambda m, n, k, pass_=None: True)
        self._args(monkeypatch, use_megatron_fsdp=True)
        assert al.adaln_linear_plan(_cfg(adaln_gemm_backend="turbo")) == (True, True, False, True)

    @pytest.mark.parametrize(
        "flags",
        [dict(use_megatron_fsdp=False, use_custom_fsdp=False), dict()],  # DDP; arguments without the flags
    )
    def test_ddp_builds(self, monkeypatch, flags):
        self._args(monkeypatch, **flags)
        assert al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True)) == (True, False, True, True)

    def test_outside_a_training_run_builds(self, monkeypatch):
        import megatron.training.global_vars as global_vars

        def no_args():
            raise AssertionError("args is not initialized")

        monkeypatch.setattr(global_vars, "get_args", no_args)
        assert al.adaln_linear_plan(_cfg(adaln_wgrad_main_grad=True)) == (True, False, True, True)


class TestSharedWgradHelpers:
    """The MXFP6 linears' ``_select_wgrad_mode`` and ``_refuse_megatron_fsdp`` serve AdaLN's linear: their errors
    name AdaLN's key, and with no key text given they still word the MXFP6 linears' keys."""

    def test_a_weight_claimed_twice_names_the_adaln_key(self, one_microbatch):
        x, w, b, _ = _operands(256, 4, k=128)
        linear = SimpleNamespace(weight=w.clone().requires_grad_(True), bias=b.clone().requires_grad_(True))
        linear.weight.main_grad = torch.zeros(256, 128, dtype=torch.bfloat16)
        al.adaln_linear_forward(x.unsqueeze(1), linear, False, True, True)
        with pytest.raises(
            RuntimeError, match=r"AdaLN modulation linear weight was used twice.*adaln_wgrad_main_grad"
        ) as err:
            al.adaln_linear_forward(x.unsqueeze(1), linear, False, True, True)
        assert "mxfp6" not in str(err.value) and "gradient_accumulation_fusion" not in str(err.value)

    def test_the_mxfp6_errors_keep_their_wording(self, one_microbatch):
        from primus.backends.megatron.core.extensions import (
            primus_turbo_mxfp6_local as mx,
        )

        weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
        weight.main_grad = torch.zeros(4, 4, dtype=torch.bfloat16)
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_OVERWRITE
        with pytest.raises(RuntimeError) as err:
            mx._select_wgrad_mode(True, True, weight)
        assert "An MXFP6 linear weight was used twice" in str(err.value)
        assert "with mxfp6_fused_wgrad_accum / gradient_accumulation_fusion." in str(err.value)
        with pytest.raises(ValueError) as err:
            mx._refuse_megatron_fsdp("SomeLinear", SimpleNamespace(use_megatron_fsdp=True))
        assert str(err.value).startswith("SomeLinear: the weight gradient is written into main_grad")
        assert "(mxfp6_fused_wgrad_accum or gradient_accumulation_fusion)" in str(err.value)
        assert "Turn both off to train with Megatron-FSDP." in str(err.value)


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

    @pytest.mark.parametrize("enabled", [False, True])
    def test_the_forward_records_the_autocast_state_for_the_backward(self, enabled):
        # torch.amp.custom_fwd / custom_bwd, as Megatron's linear has: the backward runs in the forward's autocast
        # state (this host has no GPU to autocast on; the GPU test below runs the difference)
        x, w, b, _ = _operands(256, 5, k=128)
        previous = torch.is_autocast_enabled("cuda")
        torch.set_autocast_enabled("cuda", enabled)
        try:
            out = al.AdaLNLinearFunction.apply(x.clone().requires_grad_(True), w, b, False, al.WGRAD_RETURN)
        finally:
            torch.set_autocast_enabled("cuda", previous)
        assert out.grad_fn._fwd_used_autocast is enabled

    def test_the_function_traces_without_graph_breaks(self):
        torch._dynamo.reset()
        x, w, b, _ = _operands(256, 6, k=128)

        def fn(x, w, b):
            return al.AdaLNLinearFunction.apply(x, w, b, False, al.WGRAD_RETURN)

        explanation = torch._dynamo.explain(fn)(
            x.requires_grad_(True), w.requires_grad_(True), b.requires_grad_(True)
        )
        assert explanation.graph_break_count == 0, explanation.break_reasons


class TestOwnershipPatch:
    def _enabled(self, monkeypatch, **adaln):
        gbo = pytest.importorskip("primus.backends.megatron.patches.turbo.grad_buffer_ownership_patches")
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = dict(gradient_accumulation_fusion=False, mxfp6_fused_wgrad_accum=False)
        monkeypatch.setattr(gbo, "get_args", lambda ctx: SimpleNamespace(**args, **adaln))
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)
        return gbo._is_enabled(ctx=None)

    def test_trusts_adaln_wgrad_main_grad_on_turbo(self, monkeypatch):
        assert self._enabled(monkeypatch, adaln_wgrad_main_grad=True, adaln_gemm_backend="turbo") is True

    def test_does_not_trust_it_on_torch(self, monkeypatch):
        # on torch the gradient is added into main_grad, no beta=0 store is ever recorded
        assert self._enabled(monkeypatch, adaln_wgrad_main_grad=True, adaln_gemm_backend="hipblaslt") is False
        assert self._enabled(monkeypatch, adaln_wgrad_main_grad=True) is False

    def test_the_backend_alone_is_no_producer(self, monkeypatch):
        assert self._enabled(monkeypatch, adaln_wgrad_main_grad=False, adaln_gemm_backend="turbo") is False


def _module_config(**overrides):
    # CPU weights: the tests build the module without a GPU
    return _diffusion_config(hidden_size=256, num_attention_heads=8, use_cpu_initialization=True, **overrides)


def _tensor_layout(state_dict):
    """{key: (shape, dtype)}; None for the entries that are not tensors (a module's extra state)."""
    return {k: None if v is None else (tuple(v.shape), v.dtype) for k, v in state_dict.items()}


class TestModuleCall:
    """AdaLN calls its modulation linear as a module, so forward pre-hooks run before the GEMM reads the weight.

    Megatron's DDP registers one on every module; with ``use_distributed_optimizer`` and ``overlap_param_gather``
    it waits for or starts the parameter all-gather the GEMM then reads."""

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @pytest.fixture
    def adaln(self):
        from primus.backends.megatron.core.models.diffusion.common.normalization import (
            AdaLN,
        )

        def build(**keys):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return AdaLN(_module_config(**keys), n_adaln_chunks=3, modulation_bias=True)

        return build

    def test_keys_off_is_megatrons_linear(self, adaln):
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        assert type(adaln().adaLN_modulation[-1]) is ColumnParallelLinear

    @pytest.mark.parametrize(
        "keys",
        [
            dict(adaln_wgrad_main_grad=True),
            dict(adaln_gemm_backend="turbo"),
            dict(adaln_gemm_backend="turbo", adaln_wgrad_main_grad=True),
        ],
    )
    def test_keys_on_is_a_column_parallel_linear_subclass(self, adaln, keys):
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        lin = adaln(**keys).adaLN_modulation[-1]
        assert isinstance(lin, ColumnParallelLinear) and type(lin) is al.AdaLNModulationLinear

    def test_forward_pre_hook_runs_before_the_gemm(self, adaln, one_microbatch):
        mod = adaln(adaln_wgrad_main_grad=True)
        lin = mod.adaLN_modulation[-1]
        lin.weight.main_grad = torch.zeros_like(lin.weight)
        seen = []

        def hook(module, args):
            # what Megatron's DDP hook does for the weight: it must be ready before the GEMM reads it
            seen.append(module)
            with torch.no_grad():
                module.weight.fill_(0.5)

        lin.register_forward_pre_hook(hook)
        c = _x(4, 256, seed=30)
        out = torch.cat(mod(c), dim=-1)
        assert seen == [lin]
        ref = torch.nn.functional.silu(c) @ torch.full_like(lin.weight, 0.5).t() + lin.bias
        assert torch.equal(out, ref)

    def test_the_plain_linear_runs_the_same_hook(self, adaln):
        # the reference: Megatron's own linear is called as a module, so its hook runs too
        mod = adaln()
        seen = []
        mod.adaLN_modulation[-1].register_forward_pre_hook(lambda m, a: seen.append(m))
        torch.cat(mod(_x(4, 256, seed=31)), dim=-1)
        assert len(seen) == 1

    def test_state_dict_keys_are_the_same_with_the_keys_on_and_off(self, adaln):
        off = adaln()
        for keys in (
            dict(adaln_wgrad_main_grad=True),
            dict(adaln_gemm_backend="turbo", adaln_wgrad_main_grad=True),
        ):
            on = adaln(**keys)
            assert list(on.state_dict()) == list(off.state_dict())
            assert [n for n, _ in on.named_parameters()] == [n for n, _ in off.named_parameters()]
            assert _tensor_layout(on.state_dict()) == _tensor_layout(off.state_dict())

    def test_sharded_state_dict_keys_are_the_same_with_the_keys_on_and_off(self, adaln):
        def signature(module):
            # ShardedTensor and ShardedObject (a module's extra state) entries alike
            return {
                k: (
                    type(v).__name__,
                    v.key,
                    tuple(v.global_shape),
                    tuple(v.global_offset),
                    v.replica_id,
                    getattr(v, "prepend_axis_num", None),
                )
                for k, v in module.sharded_state_dict(prefix="adaln.").items()
            }

        off = signature(adaln())
        assert "adaln.adaLN_modulation.1.weight" in off
        assert signature(adaln(adaln_gemm_backend="turbo", adaln_wgrad_main_grad=True)) == off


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


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@needs_gpu
class TestAutocastGPU:
    """Flux runs the model under ``torch.autocast`` and calls ``backward`` outside it. Megatron's linear wraps its
    forward and backward in ``custom_fwd`` / ``custom_bwd`` so the backward runs in the forward's autocast state;
    the AdaLN function does the same. On torch (``adaln_gemm_backend: hipblaslt``) its values are Megatron's
    linear's: output, dgrad, the weight gradient (into ``main_grad`` here, ``.grad`` there) and the bias gradient.
    """

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @pytest.mark.parametrize("c_dtype", [torch.bfloat16, torch.float32], ids=["bf16_input", "fp32_input"])
    def test_matches_megatrons_linear_under_autocast(self, c_dtype, one_microbatch, plain_adaln_methods):
        from primus.backends.megatron.core.models.diffusion.common.normalization import (
            AdaLN,
        )

        ours = _diffusion_config(hidden_size=K, num_attention_heads=24, adaln_wgrad_main_grad=True)
        plain = _diffusion_config(hidden_size=K, num_attention_heads=24)
        for cfg in (ours, plain):
            cfg.enable_torch_compile = (
                True  # keeps AdaLN eager here (no jit_fuser), as under per-block compile
            )
        torch.manual_seed(0)
        mod = AdaLN(ours, n_adaln_chunks=3, modulation_bias=True, init_method=torch.nn.init.normal_).cuda()
        ref = AdaLN(plain, n_adaln_chunks=3, modulation_bias=True).cuda()
        ref.load_state_dict(mod.state_dict())
        lin, ref_lin = mod.adaLN_modulation[-1], ref.adaLN_modulation[-1]
        assert type(lin) is al.AdaLNModulationLinear and type(ref_lin) is not al.AdaLNModulationLinear
        assert not lin.use_turbo and lin.fuse_wgrad
        lin.weight.main_grad = torch.zeros_like(lin.weight)
        lin.weight.grad_added_to_main_grad = False
        g = _x(32, 3 * K, seed=41, scale=0.01, device="cuda")

        def run(module):
            c = _x(32, K, seed=40, device="cuda").to(c_dtype).requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):  # the forward only, as the training step
                out = torch.cat(module(c), dim=-1)
            out.backward(g)
            return out.detach(), c.grad

        got, want = run(mod), run(ref)
        for a, b in zip(got, want):
            assert torch.equal(a, b)
        assert torch.equal(lin.weight.main_grad, ref_lin.weight.grad)
        assert torch.equal(lin.bias.grad, ref_lin.bias.grad)

    def test_traces_without_graph_breaks_under_autocast(self):
        torch._dynamo.reset()
        x, w, b, _ = _operands(18432, 16, device="cuda")

        def fn(x, w, b):
            return al.AdaLNLinearFunction.apply(x, w, b, False, al.WGRAD_RETURN)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            explanation = torch._dynamo.explain(fn)(
                x.requires_grad_(True), w.requires_grad_(True), b.requires_grad_(True)
            )
        assert explanation.graph_break_count == 0, explanation.break_reasons


@requires_adaln
class TestAdaLNModuleGPU:
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @pytest.mark.parametrize("chunks", [6, 3])
    def test_module_routes_and_matches_the_function(self, chunks, one_microbatch, plain_adaln_methods):
        from primus.backends.megatron.core.models.diffusion.common.normalization import (
            AdaLN,
        )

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
        lin = mod.adaLN_modulation[-1]
        assert isinstance(lin, al.AdaLNModulationLinear) and not isinstance(
            ref.adaLN_modulation[-1], al.AdaLNModulationLinear
        )
        assert (lin.use_turbo, lin.fuse_wgrad, lin.overwrite_allowed) == (True, True, True)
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
