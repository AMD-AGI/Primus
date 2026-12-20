###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for the MXFP6 local-spec layers (``primus_turbo_mxfp6_local``).

No MXFP6 kernel needed (they run on any host where Primus-Turbo imports; Primus-Turbo's own
import queries the GPU, so on a host without one this module is skipped): the weight-gradient
mode rules and their fallbacks, the ``main_grad`` ownership bookkeeping against the grad-buffer
ownership patch over several steps (one and two microbatches, an accumulating neighbour), the
fused-MLP eligibility rules, the 256-alignment check, config validation, the spec provider and
the recipe.

gfx950 (``requires_mxfp6``): bit-identity with Primus-Turbo's ``gemm_fp6`` autograd op,
accuracy against BF16, bias and bias gradient, the three wgrad modes on real buffers, the
fused MLP against the unfused one, torch.compile, and the Megatron modules.

Every GEMM shape keeps M, N and K multiples of 256 (MXFP6's training contract).
"""

import functools
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

# Imports with a Primus-Turbo that lacks the MXFP6 op layer too, so the tests that need no MXFP6 kernel run on any
# Turbo. Primus-Turbo's own import queries the device and raises RuntimeError on a host without a GPU: skip there.
try:
    import primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local as mx
except RuntimeError as exc:
    if torch.cuda.is_available():  # a GPU is present: this is an import regression, not a missing device
        raise
    pytest.skip(f"Primus-Turbo does not import on a host without a GPU: {exc}", allow_module_level=True)
from tests.unit_tests.backends.megatron.conftest import requires_mxfp6

gbo = pytest.importorskip("primus.backends.megatron.patches.turbo.grad_buffer_ownership_patches")
try:  # Primus-Turbo's grad-buffer ownership log (the ownership bookkeeping tests read it)
    from primus_turbo.pytorch.core import grad_ownership
except ImportError:
    grad_ownership = None
needs_grad_ownership = pytest.mark.skipif(
    grad_ownership is None, reason="needs Primus-Turbo's grad_ownership (primus_turbo.pytorch.core)"
)

M, N, K = 256, 512, 256
F_HIDDEN = 1024


@pytest.fixture(autouse=True)
def _clean_ownership_state():
    def reset():
        gbo._state = {"owned": frozenset(), "seen": set(), "logged": False}
        gbo._POISON = False
        if grad_ownership is None:
            return
        grad_ownership._written = set()
        grad_ownership._skipped = set()
        grad_ownership._previous = frozenset()
        grad_ownership._ever_recorded = False

    reset()
    yield
    reset()


def _microbatches(monkeypatch, count):
    """Pin Megatron's microbatch count as both the layer and the ownership patch read it."""
    calc = None if count is None else SimpleNamespace(get=lambda: count)
    monkeypatch.setattr(mx.num_microbatches_calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", calc)
    monkeypatch.setattr(gbo, "_get_num_microbatches", lambda: count)


def _param(shape=(N, K), main_grad_dtype=torch.bfloat16, buffer=None):
    weight = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
    if buffer is not None:
        weight.main_grad = buffer
    elif main_grad_dtype is not None:
        weight.main_grad = torch.zeros(shape, dtype=main_grad_dtype)
    weight.grad_added_to_main_grad = False
    return weight


# ---------------------------------------------------------------------------
# Weight-gradient mode selection (CPU)
# ---------------------------------------------------------------------------


class TestWgradModeSelection:
    def test_no_fusion_returns_the_gradient_and_leaves_the_flag(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param()
        assert mx._select_wgrad_mode(False, True, weight) == mx.WGRAD_RETURN
        assert weight.grad_added_to_main_grad is False

    def test_no_grad_forward_returns(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param()
        with torch.no_grad():
            assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_RETURN
        assert weight.grad_added_to_main_grad is False

    def test_without_main_grad_returns(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param(main_grad_dtype=None)
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_RETURN

    def test_single_microbatch_first_use_overwrites_and_claims(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param()
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_OVERWRITE
        assert weight.grad_added_to_main_grad is True

    def test_multi_microbatch_accumulates_every_microbatch(self, monkeypatch):
        _microbatches(monkeypatch, 2)
        weight = _param()
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_ACCUMULATE
        assert weight.grad_added_to_main_grad is True
        # The second microbatch sees the claim and still accumulates, without raising.
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_ACCUMULATE

    def test_reads_megatrons_microbatch_calculator(self):
        """Pins the private name ``_one_microbatch_per_step`` reads on the Megatron pin.

        A rename would leave every weight in accumulate mode (correct, but the overwrite
        speedup would disappear without an error).
        """
        calculators = mx.num_microbatches_calculator
        assert hasattr(calculators, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR")
        saved = calculators._GLOBAL_NUM_MICROBATCHES_CALCULATOR
        try:
            for global_batch, expected in ((4, True), (8, False)):
                calculators.unset_num_microbatches_calculator()
                calculators.init_num_microbatches_calculator(
                    0, None, global_batch_size=global_batch, micro_batch_size=4, data_parallel_size=1
                )
                assert mx._one_microbatch_per_step() is expected
        finally:
            calculators._GLOBAL_NUM_MICROBATCHES_CALCULATOR = saved

    def test_uninitialised_calculator_accumulates(self, monkeypatch):
        _microbatches(monkeypatch, None)
        assert mx._one_microbatch_per_step() is False
        assert mx._select_wgrad_mode(True, True, _param()) == mx.WGRAD_ACCUMULATE

    def test_fp32_main_grad_accumulates(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param(main_grad_dtype=torch.float32)
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_ACCUMULATE

    def test_non_contiguous_main_grad_accumulates(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param(buffer=torch.zeros(K, N, dtype=torch.bfloat16).t())
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_ACCUMULATE

    def test_overwrite_not_allowed_accumulates_even_when_already_claimed(self, monkeypatch):
        """CUDA graphs: Megatron leaves the flag set across steps, so it must not raise."""
        _microbatches(monkeypatch, 1)
        weight = _param()
        weight.grad_added_to_main_grad = True
        assert mx._select_wgrad_mode(True, False, weight) == mx.WGRAD_ACCUMULATE

    def test_second_use_in_a_single_microbatch_step_raises(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        weight = _param()
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_OVERWRITE
        with pytest.raises(RuntimeError, match="used twice"):
            mx._select_wgrad_mode(True, True, weight)

    @pytest.mark.parametrize("kind", ["fp32", "non_contiguous"])
    def test_shared_weight_with_an_accumulated_main_grad_takes_both_uses(self, monkeypatch, kind):
        """A second use raises only where it would get the beta=0 store: a main_grad that is added into takes
        both uses of a shared weight."""
        _microbatches(monkeypatch, 1)
        if kind == "fp32":
            weight = _param(main_grad_dtype=torch.float32)
        else:
            weight = _param(buffer=torch.zeros(K, N, dtype=torch.bfloat16).t())
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_ACCUMULATE
        assert mx._select_wgrad_mode(True, True, weight) == mx.WGRAD_ACCUMULATE
        assert weight.grad_added_to_main_grad is True

    def test_reentrant_recompute_claims_main_grad_once_in_the_backward(self, monkeypatch):
        """Megatron's activation recompute (``tensor_parallel.checkpoint``) is reentrant: its first forward runs
        without grad and leaves the weight unclaimed, the forward the backward reruns is the step's only claim.
        """
        from torch.utils.checkpoint import checkpoint

        _microbatches(monkeypatch, 1)
        weight = _param()
        modes = []

        def block(x):
            modes.append((torch.is_grad_enabled(), mx._select_wgrad_mode(True, True, weight)))
            return x * x

        x = torch.ones(2, requires_grad=True)
        checkpoint(block, x, use_reentrant=True).sum().backward()
        assert modes == [(False, mx.WGRAD_RETURN), (True, mx.WGRAD_OVERWRITE)]
        assert weight.grad_added_to_main_grad is True

    @pytest.mark.parametrize(
        "config, expected",
        [
            (SimpleNamespace(), False),
            (SimpleNamespace(enable_cuda_graph=True), True),
            (SimpleNamespace(external_cuda_graph=True), True),
            (SimpleNamespace(cuda_graph_impl="local"), True),
            (SimpleNamespace(cuda_graph_impl="transformer_engine"), True),
            (SimpleNamespace(cuda_graph_impl="none"), False),
            (SimpleNamespace(cuda_graph_impl=None), False),
        ],
    )
    def test_cuda_graph_detection(self, config, expected):
        assert mx._uses_cuda_graphs(config) is expected


# ---------------------------------------------------------------------------
# main_grad bookkeeping against the ownership patch, several steps (CPU)
# ---------------------------------------------------------------------------


class _FakeGemms:
    """CPU stand-ins for Turbo's A6W6 GEMMs, following their documented contract.

    ``gemm_fp6_impl`` returns a new tensor; ``gemm_fp6_out_impl`` replaces ``out`` (beta=0)
    and, with ``record_ownership``, reports it to ``grad_ownership``. The "blobs" passed in
    are the dense wgrad itself, so the arithmetic is exact.
    """

    def __init__(self):
        self.calls = []

    def impl(self, a, a_s, b, b_s, m, n, k, out_dtype, gran, bias=None, layout="aiter", default_backend=None):
        self.calls.append(("impl", m, n, k))
        return a.to(out_dtype).clone()

    def out_impl(
        self, a, a_s, b, b_s, out, m, n, k, gran, bias=None, record_ownership=False, layout="aiter",
        default_backend=None,
    ):  # fmt: skip
        self.calls.append(("out", m, n, k, record_ownership))
        out.copy_(a)
        if record_ownership:
            grad_ownership.record_overwrite(out)


class _Buffer:
    """A Megatron-like flat bf16 grad buffer: an MXFP6 weight, padding, an accumulating weight."""

    def __init__(self):
        self.mx_numel = 4 * 8
        self.acc_numel = 6
        self.pad = 2
        total = self.mx_numel + self.pad + self.acc_numel + self.pad
        self.grad_data = torch.zeros(total, dtype=torch.bfloat16)
        self.mx = _param((4, 8), buffer=self.grad_data[: self.mx_numel].view(4, 8))
        start = self.mx_numel + self.pad
        self.acc = _param((self.acc_numel,), buffer=self.grad_data[start : start + self.acc_numel])
        self.param_index_map = {
            self.mx: (0, self.mx_numel, 0),
            self.acc: (start, start + self.acc_numel, 0),
        }


def _step(buffer, args, microbatch_grads, fakes, poison=False):
    """One training step the way Megatron + the ownership patch run it.

    ``zero_grad_buffer`` (rotate the ownership log, reset ``grad_added_to_main_grad``, clear
    the buffer or its complement), then per microbatch the MXFP6 producer (mode chosen in
    the forward, written in the backward) and an accumulating producer that adds into its
    ``main_grad`` as TE / Megatron's accumulate fusion does, then the pre-collective check.
    """
    gbo._POISON = poison
    gbo._state["owned"] = gbo._rotate_ownership(grad_ownership, discard=gbo._discard_ownership_for_step(args))
    for p in (buffer.mx, buffer.acc):
        p.grad_added_to_main_grad = False
    if not gbo._reset_complement(buffer):
        buffer.grad_data.zero_()
    for mx_grad, acc_grad in microbatch_grads:
        mode = mx._select_wgrad_mode(True, True, buffer.mx)
        mx._wgrad(mode, buffer.mx, mx_grad, None, None, None, 4, 8, 256, torch.bfloat16)
        buffer.acc.main_grad.add_(acc_grad)
    grad_ownership.validate_overwritten(
        [(p.main_grad.data_ptr(), p.main_grad.numel(), p.main_grad.dtype) for p in (buffer.mx, buffer.acc)]
    )
    return mode


@needs_grad_ownership
class TestOwnershipBookkeeping:
    @pytest.fixture(autouse=True)
    def fakes(self, monkeypatch):
        fakes = _FakeGemms()
        monkeypatch.setattr(mx, "gemm_fp6_impl", fakes.impl)
        monkeypatch.setattr(mx, "gemm_fp6_out_impl", fakes.out_impl)
        return fakes

    @staticmethod
    def _grads(seed):
        g = torch.Generator().manual_seed(seed)
        return (
            torch.randn(4, 8, generator=g).to(torch.bfloat16),
            torch.randn(6, generator=g).to(torch.bfloat16),
        )

    @pytest.mark.parametrize("poison", [False, True])
    def test_single_microbatch_skips_only_the_overwritten_slice(self, monkeypatch, fakes, poison):
        _microbatches(monkeypatch, 1)
        buffer, args = _Buffer(), SimpleNamespace(curr_iteration=0)
        buffer.grad_data.fill_(float("nan"))  # stale garbage before the first step

        for step in range(4):
            mx_grad, acc_grad = self._grads(step)
            buffer.grad_data[buffer.mx_numel : buffer.mx_numel + buffer.pad].fill_(7.0)  # dirty padding
            mode = _step(buffer, args, [(mx_grad, acc_grad)], fakes, poison=poison)

            assert mode == mx.WGRAD_OVERWRITE
            assert torch.equal(buffer.mx.main_grad, mx_grad)
            assert torch.equal(buffer.acc.main_grad, acc_grad), "the accumulating slice must be cleared"
            assert not buffer.grad_data[buffer.mx_numel : buffer.mx_numel + buffer.pad].any()
            # Iteration 0 clears everything; afterwards only the MXFP6 slice is skipped.
            skipped = grad_ownership._skipped
            assert (len(skipped) == 1) == (step > 0)
        assert fakes.calls[-1] == ("out", 4, 8, 256, True)

    def test_two_microbatches_accumulate_and_get_a_full_clear(self, monkeypatch, fakes):
        _microbatches(monkeypatch, 2)
        buffer, args = _Buffer(), SimpleNamespace(curr_iteration=0)
        buffer.grad_data.fill_(3.0)

        for step in range(3):
            mb = [self._grads(10 * step), self._grads(10 * step + 1)]
            mode = _step(buffer, args, mb, fakes)

            assert mode == mx.WGRAD_ACCUMULATE
            assert torch.equal(buffer.mx.main_grad, (mb[0][0] + mb[1][0]).to(torch.bfloat16))
            assert torch.equal(buffer.acc.main_grad, (mb[0][1] + mb[1][1]).to(torch.bfloat16))
            assert not grad_ownership._written, "an accumulating producer must not record ownership"
            assert not grad_ownership._skipped
        assert all(call[0] == "impl" for call in fakes.calls)

    def test_switch_to_two_microbatches_falls_back_to_a_full_clear(self, monkeypatch, fakes):
        """Ownership recorded at one microbatch is discarded when the next step has two."""
        buffer, args = _Buffer(), SimpleNamespace(curr_iteration=0)
        _microbatches(monkeypatch, 1)
        _step(buffer, args, [self._grads(0)], fakes)
        _step(buffer, args, [self._grads(1)], fakes)
        assert grad_ownership._written

        _microbatches(monkeypatch, 2)
        mb = [self._grads(2), self._grads(3)]
        _step(buffer, args, mb, fakes, poison=True)
        assert torch.equal(buffer.mx.main_grad, (mb[0][0] + mb[1][0]).to(torch.bfloat16))
        assert not grad_ownership._skipped

    def test_a_skipped_slice_that_is_not_overwritten_fails_before_communication(self, monkeypatch, fakes):
        _microbatches(monkeypatch, 1)
        buffer, args = _Buffer(), SimpleNamespace(curr_iteration=0)
        _step(buffer, args, [self._grads(0)], fakes)
        _step(buffer, args, [self._grads(1)], fakes)

        # Next step the MXFP6 producer stops overwriting (e.g. fusion switched off mid-run).
        gbo._state["owned"] = gbo._rotate_ownership(grad_ownership, discard=False)
        assert gbo._reset_complement(buffer)
        with pytest.raises(RuntimeError, match="no overwrite"):
            grad_ownership.validate_overwritten(
                [(buffer.mx.main_grad.data_ptr(), buffer.mx.main_grad.numel(), torch.bfloat16)]
            )

    def test_return_mode_hands_the_gradient_to_autograd(self, fakes):
        weight = _param((4, 8))
        grad = torch.ones(4, 8, dtype=torch.bfloat16)
        out = mx._wgrad(mx.WGRAD_RETURN, weight, grad, None, None, None, 4, 8, 256, torch.bfloat16)
        assert torch.equal(out, grad)
        assert not weight.main_grad.any()


# ---------------------------------------------------------------------------
# Fused-MLP eligibility, alignment (CPU)
# ---------------------------------------------------------------------------


def _fake_mlp(**config):
    defaults = dict(gated_linear_unit=False, bias_activation_fusion=False, use_te_activation_func=False)
    defaults.update(config)
    fc1 = object.__new__(mx.MXFP6ColumnParallelLinear)
    fc2 = object.__new__(mx.MXFP6RowParallelLinear)
    for linear in (fc1, fc2):
        linear.__dict__["skip_bias_add"] = True
    return SimpleNamespace(
        config=SimpleNamespace(**defaults),
        activation_func=functools.partial(F.gelu, approximate="tanh"),
        linear_fc1=fc1,
        linear_fc2=fc2,
    )


class TestFusedMLPEligibility:
    def test_tanh_gelu_mlp_is_fusable(self):
        assert mx.fused_mlp_unusable_reason(_fake_mlp()) == ""

    @pytest.mark.parametrize(
        "config, match",
        [
            (dict(gated_linear_unit=True), "gated_linear_unit"),
            (dict(bias_activation_fusion=True), "bias_activation_fusion"),
            (dict(use_te_activation_func=True), "use_te_activation_func"),
        ],
    )
    def test_config_paths_it_does_not_reproduce(self, config, match):
        assert match in mx.fused_mlp_unusable_reason(_fake_mlp(**config))

    @pytest.mark.parametrize(
        "fn",
        [F.gelu, functools.partial(F.gelu, approximate="none"), lambda x: x, torch.tanh],
    )
    def test_other_activations(self, fn):
        mlp = _fake_mlp()
        mlp.activation_func = fn
        assert "tanh" in mx.fused_mlp_unusable_reason(mlp)

    def test_flux_default_openai_gelu_no_jit_is_rejected(self):
        from primus.backends.megatron.core.models.diffusion.flux.config import (
            openai_gelu_no_jit,
        )

        mlp = _fake_mlp()
        mlp.activation_func = openai_gelu_no_jit
        assert mx.fused_mlp_unusable_reason(mlp) != ""

    def test_non_mxfp6_linears(self):
        mlp = _fake_mlp()
        mlp.linear_fc2 = SimpleNamespace(skip_bias_add=True)
        assert "not an MXFP6 linear" in mx.fused_mlp_unusable_reason(mlp)

    def test_linear_that_adds_its_own_bias(self):
        mlp = _fake_mlp()
        mlp.linear_fc1.__dict__["skip_bias_add"] = False
        assert "adds its own bias" in mx.fused_mlp_unusable_reason(mlp)


class _LoggedLinear(torch.nn.Module):
    """A stand-in for an MXFP6 linear that logs when its weight is read."""

    def __init__(self, name, events):
        super().__init__()
        self._name, self._events = name, events
        self._weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
        self.bias = None
        self._mxfp6_fuse_wgrad = False
        self._mxfp6_overwrite_allowed = False
        self._mxfp6_operand_layout = "auto"
        self._mxfp6_bwd_precision = 0
        self._mxfp6_fwd_fp4 = False
        self._mxfp6_fwd_fp4_healed = False

    @property
    def weight(self):
        self._events.append(f"{self._name} weight")
        return self._weight


class TestFusedMLPForwardPreHooks:
    """The fused MLP never calls ``fc1`` / ``fc2``, so Megatron DDP's forward pre-hooks on them (they wait on the
    weights' parameter all-gather) have to run before the GEMM reads the weights."""

    @staticmethod
    def _mlp(monkeypatch, events):
        mlp = object.__new__(mx.MXFP6FusedMLP)
        torch.nn.Module.__init__(mlp)
        mlp.linear_fc1 = _LoggedLinear("fc1", events)
        mlp.linear_fc2 = _LoggedLinear("fc2", events)

        def apply(*args):
            events.append("gemm")
            return (torch.zeros(1),)

        monkeypatch.setattr(mx.MXFP6MLPFunction, "apply", apply)
        return mlp

    def test_hooks_of_fc1_and_fc2_run_before_the_weights_are_read(self, monkeypatch):
        events = []
        mlp = self._mlp(monkeypatch, events)
        mlp.linear_fc1.register_forward_pre_hook(lambda module, args: events.append("fc1 hook"))
        mlp.linear_fc2.register_forward_pre_hook(lambda module, args: events.append("fc2 hook"))
        mlp.forward(torch.zeros(1, 4))
        assert events[:2] == ["fc1 hook", "fc2 hook"]
        assert events.count("fc1 hook") == events.count("fc2 hook") == 1
        assert events[-1] == "gemm" and "fc1 weight" in events and "fc2 weight" in events

    def test_hook_arguments_are_the_hidden_states(self, monkeypatch):
        events, seen = [], []
        mlp = self._mlp(monkeypatch, events)
        hidden = torch.zeros(1, 4)
        mlp.linear_fc1.register_forward_pre_hook(lambda module, args: seen.append(args))
        mlp.forward(hidden)
        assert len(seen) == 1 and seen[0][0] is hidden

    def test_without_hooks_nothing_changes(self, monkeypatch):
        events = []
        mlp = self._mlp(monkeypatch, events)
        mlp.forward(torch.zeros(1, 4))
        assert events[-1] == "gemm" and "fc1 weight" in events and "fc2 weight" in events
        assert not any("hook" in event for event in events)


class TestUnsupportedParallelism:
    """The MXFP6 linears hold the whole weight on one device: tensor and sequence parallelism are refused when the
    layer is built, before anything asks Primus-Turbo about the device."""

    @staticmethod
    def _module(monkeypatch, tensor_model_parallel_size=1, sequence_parallel=False):
        monkeypatch.setattr(
            mx, "check_mxfp6_support", lambda *args, **kwargs: pytest.fail("the device was queried")
        )
        return SimpleNamespace(
            config=SimpleNamespace(tensor_model_parallel_size=tensor_model_parallel_size),
            sequence_parallel=sequence_parallel,
        )

    def test_tensor_parallelism_is_refused(self, monkeypatch):
        with pytest.raises(ValueError, match="requires tensor_model_parallel_size=1. Got 2"):
            mx._init_mxfp6_linear(self._module(monkeypatch, tensor_model_parallel_size=2))

    def test_sequence_parallelism_is_refused(self, monkeypatch):
        with pytest.raises(ValueError, match="requires sequence_parallel=False"):
            mx._init_mxfp6_linear(self._module(monkeypatch, sequence_parallel=True))


class TestMegatronFSDP:
    """The fused main_grad paths need Megatron DDP: Megatron-FSDP resets ``grad_added_to_main_grad`` when it
    unshards a weight and then copies the placeholder gradient into ``main_grad``."""

    @staticmethod
    def _args(monkeypatch, **flags):
        import megatron.training.global_vars as global_vars

        monkeypatch.setattr(global_vars, "get_args", lambda: SimpleNamespace(**flags))

    @staticmethod
    def _module(accum_key=False, megatron_flag=False):
        return SimpleNamespace(
            config=SimpleNamespace(tensor_model_parallel_size=1, mxfp6_fused_wgrad_accum=accum_key),
            sequence_parallel=False,
            weight=torch.empty(512, 256),
            gradient_accumulation_fusion=megatron_flag,
        )

    @pytest.fixture(autouse=True)
    def _supported(self, monkeypatch):
        monkeypatch.setattr(mx, "check_mxfp6_support", lambda *a, **k: (True, ""))
        monkeypatch.setattr(mx, "_TURBO_MXFP6_ERROR", None)

    @pytest.mark.parametrize("flag", ["use_megatron_fsdp", "use_custom_fsdp"])
    @pytest.mark.parametrize("fusion", [dict(accum_key=True), dict(megatron_flag=True)])
    def test_fused_wgrad_is_refused(self, monkeypatch, flag, fusion):
        self._args(monkeypatch, **{flag: True})
        with pytest.raises(ValueError, match="needs Megatron DDP"):
            mx._init_mxfp6_linear(self._module(**fusion))

    @pytest.mark.skipif(
        mx._TURBO_MXFP6_ERROR is not None, reason="needs a Primus-Turbo with the MXFP6 op layer"
    )
    @pytest.mark.parametrize(
        "flags, module",
        [
            (dict(use_megatron_fsdp=True), dict()),  # FSDP without the fusion: the gradients are returned
            (dict(use_megatron_fsdp=False, use_custom_fsdp=False), dict(accum_key=True)),  # DDP with it
            (None, dict(accum_key=True)),  # not in a Megatron training run
        ],
    )
    def test_everything_else_builds(self, monkeypatch, flags, module):
        if flags is None:
            import megatron.training.global_vars as global_vars

            def no_args():
                raise AssertionError("args is not initialized")

            monkeypatch.setattr(global_vars, "get_args", no_args)
        else:
            self._args(monkeypatch, **flags)
        mx._init_mxfp6_linear(self._module(**module))


class TestAlignment:
    def test_aligned_passes(self):
        mx._check_alignment("L", in_features=3072, out_features=12288)

    def test_names_every_unaligned_dimension(self):
        with pytest.raises(ValueError, match="in_features=128, out_features=384"):
            mx._check_alignment("L", in_features=128, out_features=384)


# ---------------------------------------------------------------------------
# GEMM layout plan (CPU)
# ---------------------------------------------------------------------------

TS = mx.TILESCALE
AI = mx.AITER
AUTO = "auto"  # Turbo's operand_layout policy: tilescale where a kernel serves the GEMM


def _pol(tilescale: bool) -> str:
    """The layers' operand-layout policy for a test that runs both plans: Turbo's ``auto``, or all AITER blobs."""
    return AUTO if tilescale else AI


class _PackGemmLog:
    """CPU stand-ins for the packers and GEMMs that remember each pack's layout.

    Every pack is a distinct one-byte tensor keyed by its storage, so a GEMM can check the
    layouts of the operands it is handed against its own layout, whichever path (saved for
    backward or not) brought them there.
    """

    def __init__(self):
        self.layout_of = {}
        self.keep = []
        self.gemms = []
        self.backends = []  # the ``default_backend`` each GEMM was handed
        self.stores = []  # the address of each buffer ``gemm_fp6_out_impl`` stored into

    def _blob(self, layout):
        t = torch.empty(1, dtype=torch.uint8)
        self.keep.append(t)
        self.layout_of[t.data_ptr()] = layout
        return t

    def dual(self, x, row_layout="aiter", col_layout="aiter"):
        return self._blob(row_layout), self._blob(row_layout), self._blob(col_layout), self._blob(col_layout)

    def row(self, x, layout="aiter"):
        return self._blob(layout), self._blob(layout)

    def fused(self, x, aux, bias, prologue, want_col_sum, row_layout="aiter", col_layout="aiter"):
        return (*self.dual(x, row_layout, col_layout), torch.zeros(4, x.shape[1]))

    def _check(self, a, b, m, n, k, layout):
        got = (self.layout_of[a.data_ptr()], self.layout_of[b.data_ptr()])
        assert got == (("ts_a", "ts_b") if layout == TS else ("aiter", "aiter")), (m, n, k, layout, got)
        self.gemms.append(((m, n, k), layout))

    def gemm(self, a, a_s, b, b_s, m, n, k, out_dtype, gran, bias=None, layout="aiter", default_backend=None):
        self._check(a, b, m, n, k, layout)
        self.backends.append(default_backend)
        return torch.zeros(m, n, dtype=out_dtype)

    def gemm_out(
        self, a, a_s, b, b_s, out, m, n, k, gran, bias=None, record_ownership=False, layout="aiter",
        default_backend=None,
    ):  # fmt: skip
        self._check(a, b, m, n, k, layout)
        self.backends.append(default_backend)
        self.stores.append(out.data_ptr())


@pytest.fixture
def pack_gemm_log(monkeypatch):
    log = _PackGemmLog()
    monkeypatch.setattr(mx, "quantize_mxfp6_dual", log.dual)
    monkeypatch.setattr(mx, "quantize_mxfp6_row", log.row)
    monkeypatch.setattr(mx, "quantize_mxfp6_fused_dual", log.fused)
    monkeypatch.setattr(mx, "gemm_fp6_impl", log.gemm)
    monkeypatch.setattr(mx, "gemm_fp6_out_impl", log.gemm_out)
    return log


# The per-direction precision (MXFP4 forward and backward GEMMs) needs a Primus-Turbo with MXFP4 directions in its
# MXFP6 packers.
needs_fp4_turbo = pytest.mark.skipif(
    mx.mxfp6_fp4_gemm_supported is None,
    reason="needs a Primus-Turbo with MXFP4 directions in the MXFP6 packers",
)

# The layout plan is Primus-Turbo's: these tests need its MXFP6 op layer (not a GPU).
needs_turbo_mxfp6 = pytest.mark.skipif(
    mx._TURBO_MXFP6_ERROR is not None, reason="needs a Primus-Turbo with the MXFP6 op layer"
)


@needs_turbo_mxfp6
class TestOverwriteUnderCompile:
    """A compiled layer cannot read ``main_grad``'s address, so the beta=0 store is only allowed where Megatron's grad
    buffer is padded (the distributed optimizer): on an unaligned view Turbo's non-AITER GEMM raises. Without the
    padding a compiled model adds every step."""

    RECIPE = "examples/megatron/configs/MI355X/diffusion/flux_12b_ddp_energon_schnell_resample_local_spec_mxfp6.yaml"

    @staticmethod
    def _build(monkeypatch, args, **config):
        monkeypatch.setattr(mx, "check_mxfp6_support", lambda *a, **k: (True, ""))
        monkeypatch.setattr(mx, "_publish_turbo_gemm_backend", lambda: None)
        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", None)
        monkeypatch.setattr(mx, "_megatron_args", lambda: args)
        base = dict(tensor_model_parallel_size=1, mxfp6_fused_wgrad_accum=True)
        base.update(config)
        module = SimpleNamespace(
            config=SimpleNamespace(**base),
            sequence_parallel=False,
            weight=torch.empty(N, K),
            gradient_accumulation_fusion=False,
        )
        mx._init_mxfp6_linear(module)
        return module

    @staticmethod
    def _mode(module):
        return mx._select_wgrad_mode(True, module._mxfp6_overwrite_allowed, _param())

    @pytest.mark.parametrize("compiled_by", ["config", "args"])
    def test_compiled_without_the_distributed_optimizer_always_adds(self, monkeypatch, compiled_by):
        _microbatches(monkeypatch, 1)
        args = SimpleNamespace(
            use_distributed_optimizer=False, torch_compile=SimpleNamespace(enable=compiled_by == "args")
        )
        module = self._build(monkeypatch, args, enable_torch_compile=compiled_by == "config")
        assert module._mxfp6_fuse_wgrad and not module._mxfp6_overwrite_allowed
        assert self._mode(module) == mx.WGRAD_ACCUMULATE

    def test_compiled_with_the_distributed_optimizer_still_overwrites(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        args = SimpleNamespace(use_distributed_optimizer=True, torch_compile=SimpleNamespace(enable=True))
        module = self._build(monkeypatch, args, enable_torch_compile=True)
        assert module._mxfp6_overwrite_allowed
        assert self._mode(module) == mx.WGRAD_OVERWRITE

    @pytest.mark.parametrize("distributed_optimizer", [False, True])
    def test_not_compiled_is_unchanged(self, monkeypatch, distributed_optimizer):
        _microbatches(monkeypatch, 1)
        args = SimpleNamespace(
            use_distributed_optimizer=distributed_optimizer, torch_compile=SimpleNamespace(enable=False)
        )
        module = self._build(monkeypatch, args, enable_torch_compile=False)
        assert module._mxfp6_overwrite_allowed
        assert self._mode(module) == mx.WGRAD_OVERWRITE

    def test_outside_a_megatron_run_a_compiled_layer_adds(self, monkeypatch):
        module = self._build(monkeypatch, None, enable_torch_compile=True)
        assert not module._mxfp6_overwrite_allowed

    def test_cuda_graphs_still_turn_the_overwrite_off(self, monkeypatch):
        args = SimpleNamespace(use_distributed_optimizer=True, torch_compile=SimpleNamespace(enable=False))
        assert not self._build(monkeypatch, args, enable_cuda_graph=True)._mxfp6_overwrite_allowed

    def test_the_flux_recipe_keeps_the_overwrite(self, monkeypatch):
        """The recipe compiles (``torch_compile.enable``) and uses the distributed optimizer: nothing changes for it."""
        from pathlib import Path

        from primus.core.config.primus_config import load_primus_config
        from primus.core.utils import file_utils

        monkeypatch.setattr(file_utils, "create_path_if_not_exists", lambda *a, **kw: None)
        cfg = load_primus_config(Path(__file__).resolve().parents[4] / self.RECIPE, None)
        (pre_trainer,) = [m for m in cfg.modules if m.name == "pre_trainer"]
        args = pre_trainer.params
        assert args.torch_compile.enable and args.use_distributed_optimizer
        _microbatches(monkeypatch, 1)
        # FluxConfig.enable_torch_compile is torch_compile.enable (flux_pretrain_trainer)
        module = self._build(monkeypatch, args, enable_torch_compile=bool(args.torch_compile.enable))
        assert module._mxfp6_overwrite_allowed
        assert self._mode(module) == mx.WGRAD_OVERWRITE


@needs_turbo_mxfp6
class TestPackGrad:
    def test_returns_five_values_with_and_without_the_column_sum(self, monkeypatch):
        monkeypatch.setattr(
            mx, "quantize_mxfp6_dual", lambda x, row_layout, col_layout: ("r", "rs", "c", "cs")
        )
        monkeypatch.setattr(
            mx, "quantize_mxfp6_fused_dual", lambda *args: ("r", "rs", "c", "cs", torch.ones(2, 3))
        )
        grad = torch.zeros(4, 4)
        assert mx._pack_grad(grad, False) == ("r", "rs", "c", "cs", None)
        packed = mx._pack_grad(grad, True)
        assert packed[:4] == ("r", "rs", "c", "cs") and packed[4].tolist() == [2.0, 2.0, 2.0]


class TestBackendKey:
    """``turbo_gemm_backend`` reaches Turbo when an MXFP6 layer is built, before the layout policy reads it."""

    @staticmethod
    def _run(monkeypatch, args):
        import sys

        import megatron.training.global_vars as global_vars

        calls = []
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
        monkeypatch.setitem(
            sys.modules,
            "primus.backends.megatron.core.extensions.primus_turbo",
            SimpleNamespace(_apply_turbo_gemm_backend_env=lambda: calls.append(True)),
        )
        mx._publish_turbo_gemm_backend()
        return calls

    def test_publishes_a_set_key(self, monkeypatch):
        assert self._run(monkeypatch, SimpleNamespace(turbo_gemm_backend="fp6:aiter")) == [True]

    def test_default_key_and_no_megatron_args_publish_nothing(self, monkeypatch):
        assert self._run(monkeypatch, SimpleNamespace(turbo_gemm_backend="default")) == []
        assert self._run(monkeypatch, None) == []


@needs_turbo_mxfp6
class TestDefaultBackendKey:
    """``mxfp6_default_backend`` (YAML) is ``Float6QuantConfig.default_backend``: reachable from the recipe, handed to
    every Turbo MXFP6 call, and off by default."""

    def test_names_parse(self):
        from primus_turbo.pytorch.core.backend import BackendType

        assert mx.parse_default_backend("default") is None and mx.parse_default_backend(None) is None
        assert mx.parse_default_backend("flydsl_hybrid") is BackendType.FLYDSL_HYBRID
        assert mx.parse_default_backend("flydsl") is BackendType.FLYDSL
        assert mx.parse_default_backend("aiter") is BackendType.AITER
        with pytest.raises(ValueError, match="mxfp6_default_backend must be one of"):
            mx.parse_default_backend("hipblaslt")

    def test_an_older_turbo_without_the_hybrid_gives_a_clear_error(self, monkeypatch):
        import enum

        monkeypatch.setattr(mx, "BackendType", enum.Enum("BackendType", {"FLYDSL": 1, "AITER": 2}))
        with pytest.raises(ValueError, match="FLYDSL_HYBRID.*does not have"):
            mx.parse_default_backend("flydsl_hybrid")
        assert mx.parse_default_backend("flydsl").name == "FLYDSL"  # the names it has still parse

    def test_off_by_default(self, monkeypatch):
        assert mx._DEFAULT_BACKEND is None and mx._backend_value() is None

    @staticmethod
    def _module(**config):
        base = dict(tensor_model_parallel_size=1, mxfp6_fused_wgrad_accum=False)
        base.update(config)
        return SimpleNamespace(
            config=SimpleNamespace(**base),
            sequence_parallel=False,
            weight=torch.empty(512, 256),
            gradient_accumulation_fusion=False,
        )

    def test_a_layer_reads_the_key_from_its_config(self, monkeypatch):
        from primus_turbo.pytorch.core.backend import BackendType

        monkeypatch.setattr(mx, "check_mxfp6_support", lambda *a, **k: (True, ""))
        monkeypatch.setattr(mx, "_publish_turbo_gemm_backend", lambda: None)
        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", None)
        mx._init_mxfp6_linear(self._module())  # key absent: off
        assert mx._DEFAULT_BACKEND is None
        mx._init_mxfp6_linear(self._module(mxfp6_default_backend="default"))
        assert mx._DEFAULT_BACKEND is None
        module = self._module(mxfp6_default_backend="flydsl_hybrid")
        mx._init_mxfp6_linear(module)
        assert mx._DEFAULT_BACKEND is BackendType.FLYDSL_HYBRID
        assert mx._backend_value() == BackendType.FLYDSL_HYBRID.value
        assert module._mxfp6_operand_layout == "auto"  # the policy is Turbo's; the plan is made per GEMM

    @pytest.mark.parametrize("opt_in", [False, True])
    def test_every_turbo_gemm_call_receives_it(self, pack_gemm_log, monkeypatch, pretend_gfx950, opt_in):
        """The forward, dgrad and wgrad GEMMs of a linear (wgrad into main_grad too) and of the fused MLP are handed
        ``default_backend``: the opt-in's value, or None (Turbo's own default) without the key."""
        from primus_turbo.pytorch.core.backend import BackendType

        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", BackendType.FLYDSL_HYBRID if opt_in else None)
        want = BackendType.FLYDSL_HYBRID.value if opt_in else None
        m, n, k = 2048, 3072, 3072
        for mode in (mx.WGRAD_RETURN, mx.WGRAD_OVERWRITE):
            pack_gemm_log.backends.clear()
            x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
            out = mx.MXFP6LinearFunction.apply(x, _param((n, k)), None, mode, True, "auto")[0]
            out.backward(torch.zeros(m, n, dtype=torch.bfloat16))
            assert pack_gemm_log.backends == [want] * 3, mode
        pack_gemm_log.backends.clear()
        f = 12288
        x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
        b1 = torch.zeros(f, dtype=torch.bfloat16, requires_grad=True)
        out = mx.MXFP6MLPFunction.apply(
            x, _param((f, k)), b1, _param((k, f)), mx.WGRAD_RETURN, mx.WGRAD_OVERWRITE, True, "auto"
        )[0]
        out.backward(torch.zeros(m, k, dtype=torch.bfloat16))
        assert pack_gemm_log.backends == [want] * 6
        # the layout plan sees it too: tilescale packs exactly where the hybrid is the default
        tilescale = TS if opt_in else AI
        assert {layout for _, layout in pack_gemm_log.gemms} == {tilescale}

    def test_the_plan_gets_it(self, monkeypatch, pretend_gfx950):
        """``_linear_layouts`` hands Turbo's plan the default: tilescale with the opt-in, AITER's blob without."""
        from primus_turbo.pytorch.core.backend import BackendType

        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", None)
        assert mx._linear_layouts("auto", 8192, 3072, 3072, False)[0] == AI
        monkeypatch.setattr(mx, "_DEFAULT_BACKEND", BackendType.FLYDSL_HYBRID)
        assert mx._linear_layouts("auto", 8192, 3072, 3072, False)[0] == TS
        assert mx._linear_layouts("auto", 8192, 3072, 3072, True) == (TS, TS, TS)

    def test_a_pin_beats_the_default_not_the_other_way(self, monkeypatch, pretend_gfx950, hybrid_opt_in):
        """``turbo_gemm_backend: fp6:flydsl`` (a pin) wins over ``mxfp6_default_backend`` in Turbo's dispatcher: the plan
        is AITER's layout."""
        from primus_turbo.pytorch.core.backend import (
            BackendType,
            GlobalBackendManager,
            PrecisionType,
        )

        GlobalBackendManager.reset()
        try:
            GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, precision=PrecisionType.FP6)
            assert mx._linear_layouts("auto", 8192, 3072, 3072, False)[0] == AI
        finally:
            GlobalBackendManager.reset()


@needs_turbo_mxfp6
class TestTilescalePlan:
    @pytest.fixture(autouse=True)
    def _opt_in(self, pretend_gfx950, hybrid_opt_in):
        """The tilescale layout is planned where Turbo's FLYDSL_HYBRID backend is the resolved one: opted in here."""

    def test_follows_turbos_resolved_backend(self):
        from primus_turbo.pytorch.core.backend import (
            BackendType,
            GlobalBackendManager,
            PrecisionType,
        )
        from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl

        if not hasattr(BackendType, "FLYDSL_HYBRID"):
            pytest.skip("needs a Primus-Turbo with the FLYDSL_HYBRID backend")
        GlobalBackendManager.reset()
        try:
            assert (
                mx._operand_layout() == AUTO
            )  # the policy is Turbo's config field; the plan resolves per GEMM
            for pin, layout in (
                (BackendType.AITER, AI),
                (BackendType.FLYDSL_HYBRID, TS),
                (BackendType.FLYDSL, AI),  # the native kernel reads AITER's layout only
            ):
                impl.clear_mxfp6_plan_cache()
                GlobalBackendManager.set_gemm_backend(pin, precision=PrecisionType.FP6)
                assert mx._linear_layouts(AUTO, 8192, 3072, 3072, False)[0] == layout, pin
            impl.clear_mxfp6_plan_cache()
            GlobalBackendManager.set_gemm_backend(BackendType.AITER, precision=PrecisionType.FP8)
            assert (
                mx._linear_layouts(AUTO, 8192, 3072, 3072, False)[0] == AI
            )  # another precision's choice leaves FP6 alone
        finally:
            GlobalBackendManager.reset()

    def test_env_opt_out(self, monkeypatch):
        from primus_turbo.pytorch.core.backend import GlobalBackendManager

        GlobalBackendManager.reset()  # also drops Primus-Turbo's cached reading of the variable
        monkeypatch.setenv("PRIMUS_TURBO_GEMM_BACKEND", "fp6:aiter")
        try:
            assert mx._linear_layouts(AUTO, 8192, 3072, 3072, False)[0] == AI
        finally:
            GlobalBackendManager.reset()

    def test_roles_are_turbos(self):
        from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_pack_role

        assert mx._role is mxfp6_pack_role
        assert (mx._role(TS, True), mx._role(TS, False), mx._role(AI, True)) == ("ts_a", "ts_b", "aiter")

    def test_linear_layouts(self):
        # Flux 12B shapes: every GEMM of a 3072 x 3072 projection is served
        assert mx._linear_layouts(AUTO, 8192, 3072, 3072, True) == (TS, TS, TS)
        assert mx._linear_layouts(AI, 8192, 3072, 3072, True) == (AI, AI, AI)
        # 768 tokens: wgrad contracts M = 768, below every tilescale kernel's K class -- FlyDSL's kblk entry
        # reads the same layout, so every GEMM stays tilescale
        assert mx._linear_layouts(AUTO, 768, 3072, 3072, False) == (TS, TS, TS)
        # K = 1024: no tilescale kernel for the forward either (kblk)
        assert mx._linear_layouts(AUTO, 2048, 3072, 1024, False) == (TS, TS, TS)
        # the small shapes the GPU tests below use: kblk for every GEMM
        assert mx._linear_layouts(AUTO, M, N, K, True) == (TS, TS, TS)
        # a dimension off 256: AITER's blob
        assert mx._linear_layouts(AUTO, 2048, 3072, 3200, False) == (AI, AI, AI)

    def test_mlp_layouts(self):
        fc1, fc2 = mx._mlp_layouts(AUTO, 8192, 3072, 12288, 3072)
        assert fc1 == fc2 == (TS, TS, TS)
        assert mx._mlp_layouts(AI, 8192, 3072, 12288, 3072) == ((AI,) * 3, (AI,) * 3)

    @pytest.mark.parametrize("tilescale", [False, True])
    @pytest.mark.parametrize("m", [2048, 768])
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.parametrize("mode", [mx.WGRAD_RETURN, mx.WGRAD_OVERWRITE])
    def test_linear_packs_each_operand_for_its_gemm(self, pack_gemm_log, tilescale, m, bias, mode):
        n, k = 3072, 3072
        x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
        w = _param((n, k))
        b = torch.zeros(n, dtype=torch.bfloat16, requires_grad=True) if bias else None
        out = mx.MXFP6LinearFunction.apply(x, w, b, mode, True, _pol(tilescale))[0]
        out.backward(torch.zeros(m, n, dtype=torch.bfloat16))
        expected = mx._linear_layouts(_pol(tilescale), m, n, k, bias)
        assert pack_gemm_log.gemms == list(zip(((m, n, k), (m, k, n), (n, k, m)), expected))
        assert (TS in expected) == tilescale

    @pytest.mark.parametrize("tilescale", [False, True])
    @pytest.mark.parametrize("offset", [0, 1, 8])  # in bf16 elements: 0 and 8 are 16-byte aligned, 1 is not
    def test_overwrite_wants_an_aligned_main_grad_off_aiter(self, pack_gemm_log, tilescale, offset):
        """Turbo's rule (its ``_wgrad_overwrite_enabled``): off AITER's layout the beta=0 store needs a 16-byte
        aligned ``main_grad``; an unaligned one takes the add path and nothing is stored."""
        m, n, k = 2048, 3072, 3072
        buffer = torch.zeros(n * k + 16, dtype=torch.bfloat16)
        main_grad = buffer[offset : offset + n * k].view(n, k)
        w = _param((n, k), buffer=main_grad)
        x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
        out = mx.MXFP6LinearFunction.apply(x, w, None, mx.WGRAD_OVERWRITE, True, _pol(tilescale))[0]
        out.backward(torch.zeros(m, n, dtype=torch.bfloat16))
        aligned = main_grad.data_ptr() % 16 == 0
        assert aligned == (offset != 1)
        stored = [ptr for ptr in pack_gemm_log.stores if ptr == main_grad.data_ptr()]
        assert bool(stored) == (aligned or not tilescale)
        # the wgrad GEMM ran either way, and the placeholder reached autograd, not the gradient
        assert len(pack_gemm_log.gemms) == 3 and pack_gemm_log.gemms[2][0] == (n, k, m)
        assert w.grad is not None

    def test_no_grad_forward_packs_rows_in_the_forward_layout(self, pack_gemm_log):
        with torch.no_grad():
            mx.MXFP6LinearFunction.apply(
                torch.zeros(2048, 3072, dtype=torch.bfloat16), _param((3072, 3072)), None, 0, False, AUTO
            )
        assert pack_gemm_log.gemms == [((2048, 3072, 3072), TS)]

    @pytest.mark.parametrize("tilescale", [False, True])
    @pytest.mark.parametrize("m", [2048, 768])
    def test_fused_mlp_packs_each_operand_for_its_gemm(self, pack_gemm_log, tilescale, m):
        k, f, h = 3072, 12288, 3072
        x = torch.zeros(m, k, dtype=torch.bfloat16, requires_grad=True)
        w1, w2 = _param((f, k)), _param((h, f))
        b1 = torch.zeros(f, dtype=torch.bfloat16, requires_grad=True)
        out = mx.MXFP6MLPFunction.apply(
            x, w1, b1, w2, mx.WGRAD_RETURN, mx.WGRAD_OVERWRITE, True, _pol(tilescale)
        )[0]
        out.backward(torch.zeros(m, h, dtype=torch.bfloat16))
        fc1, fc2 = mx._mlp_layouts(_pol(tilescale), m, k, f, h)
        shapes_and_layouts = [
            ((m, f, k), fc1[0]),  # fc1 forward
            ((m, h, f), fc2[0]),  # fc2 forward, A from the bias + GELU packer
            ((m, f, h), fc2[1]),  # fc2 dgrad
            ((h, f, m), fc2[2]),  # fc2 wgrad, B from the bias + GELU packer
            ((m, k, f), fc1[1]),  # fc1 dgrad, A from the backward GELU packer
            ((f, k, m), fc1[2]),  # fc1 wgrad, A from the backward GELU packer
        ]
        assert pack_gemm_log.gemms == shapes_and_layouts
        assert (TS in fc1 + fc2) == tilescale


# ---------------------------------------------------------------------------
# Config, spec provider, recipe (CPU)
# ---------------------------------------------------------------------------


def _diffusion_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.common.config import (
        BaseDiffusionConfig,
    )

    defaults = dict(
        hidden_size=K,
        num_attention_heads=8,
        num_layers=1,
        params_dtype=torch.bfloat16,
        transformer_impl="local",
        fp6="mxfp6",
    )
    defaults.update(overrides)
    return BaseDiffusionConfig(**defaults)


class TestConfigValidation:
    def test_defaults_leave_mxfp6_off(self):
        config = _diffusion_config(fp6=None)
        assert (config.fp6, config.mxfp6_fused_wgrad_accum, config.mxfp6_fused_mlp) == (None, False, False)

    def test_accepts_mxfp6_with_both_options(self):
        _diffusion_config(mxfp6_fused_wgrad_accum=True, mxfp6_fused_mlp=True)

    def test_rejects_unknown_format(self):
        with pytest.raises(ValueError, match="fp6 must be None or 'mxfp6'"):
            _diffusion_config(fp6="e3m2")

    def test_rejects_fp6_with_fp4(self):
        with pytest.raises(ValueError, match="fp6 and fp4"):
            _diffusion_config(fp4="mxfp4", fp4_recipe="mxfp4")

    def test_rejects_fp6_with_fp8(self):
        with pytest.raises(ValueError, match="fp6 and fp8"):
            _diffusion_config(fp8="e4m3")

    def test_rejects_fp6_outside_the_local_spec(self):
        with pytest.raises(ValueError, match="transformer_impl='local'"):
            _diffusion_config(transformer_impl="transformer_engine")

    @pytest.mark.parametrize("key", ["mxfp6_fused_wgrad_accum", "mxfp6_fused_mlp"])
    def test_options_need_fp6(self, key):
        with pytest.raises(ValueError, match=f"{key}=True needs fp6"):
            _diffusion_config(fp6=None, **{key: True})

    def test_default_backend_key(self):
        assert _diffusion_config().mxfp6_default_backend == "default"  # off
        assert (
            _diffusion_config(mxfp6_default_backend="flydsl_hybrid").mxfp6_default_backend == "flydsl_hybrid"
        )
        for name in ("flydsl", "aiter", "default"):
            _diffusion_config(mxfp6_default_backend=name)
        with pytest.raises(ValueError, match="mxfp6_default_backend must be one of"):
            _diffusion_config(mxfp6_default_backend="hipblaslt")
        with pytest.raises(ValueError, match="mxfp6_default_backend='flydsl_hybrid' needs fp6"):
            _diffusion_config(fp6=None, mxfp6_default_backend="flydsl_hybrid")
        _diffusion_config(fp6=None)  # off without fp6 is fine

    def test_validates_without_importing_the_layer_module(self, monkeypatch):
        """The config checks need no Primus-Turbo: importing the layer module (which imports Turbo, and that
        initialises a GPU) is blocked here, and the config still builds and still rejects an unknown name."""
        monkeypatch.setitem(
            sys.modules, "primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local", None
        )
        config = _diffusion_config(mxfp6_default_backend="flydsl_hybrid", mxfp6_fwd_fp4_joint_mlp=True)
        assert config.mxfp6_default_backend == "flydsl_hybrid"
        with pytest.raises(ValueError, match="mxfp6_default_backend must be one of"):
            _diffusion_config(mxfp6_default_backend="hipblaslt")

    def test_unknown_format_is_reported_before_anything_else(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local", None
        )
        with pytest.raises(ValueError, match="fp6 must be None or 'mxfp6'"):
            _diffusion_config(fp6="MXFP6", mxfp6_default_backend="hipblaslt")


def _mlp_class(mlp_spec):
    """The module class of a layer spec's MLP entry: a ModuleSpec, or an as_mlp_submodule factory."""
    if isinstance(mlp_spec, functools.partial):
        return mlp_spec.func.__self__
    return mlp_spec.module


class TestSpecProvider:
    def test_provider_returns_mxfp6_linears_and_the_mlp_class(self):
        from megatron.core.transformer.mlp import MLP

        from primus.backends.megatron.core.extensions.primus_turbo_local_spec import (
            PrimusTurboMXFP6LocalSpecProvider,
        )

        provider = PrimusTurboMXFP6LocalSpecProvider()
        assert provider.column_parallel_linear() is mx.MXFP6ColumnParallelLinear
        assert provider.row_parallel_linear() is mx.MXFP6RowParallelLinear
        assert provider.mlp() is MLP
        assert PrimusTurboMXFP6LocalSpecProvider(fused_mlp=True).mlp() is mx.MXFP6FusedMLP

    @pytest.mark.parametrize("fused_mlp", [False, True])
    def test_flux_layer_spec_selects_the_mxfp6_backend(self, fused_mlp):
        from megatron.core.transformer.mlp import MLP

        from primus.backends.megatron.core.models.diffusion.flux.config import (
            FluxConfig,
        )
        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )

        config = FluxConfig.flux_535m(transformer_impl="local", fp6="mxfp6", mxfp6_fused_mlp=fused_mlp)
        specs = get_flux_layer_spec(config, backend=None).layer_specs
        attn = specs[0].submodules.self_attention.submodules
        assert attn.linear_qkv is mx.MXFP6ColumnParallelLinear
        assert attn.linear_proj is mx.MXFP6RowParallelLinear
        expected_mlp = mx.MXFP6FusedMLP if fused_mlp else MLP
        assert all(_mlp_class(spec.submodules.mlp) is expected_mlp for spec in specs)
        # TransformerLayer only rewraps an exact MLP ModuleSpec; a subclass must arrive as the factory.
        assert all(isinstance(spec.submodules.mlp, functools.partial) == fused_mlp for spec in specs)

    def test_flux_sensitive_layers_keep_their_backend(self):
        from megatron.core.tensor_parallel import ColumnParallelLinear
        from megatron.core.transformer.mlp import MLP

        from primus.backends.megatron.core.models.diffusion.flux.config import (
            FluxConfig,
        )
        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )

        config = FluxConfig.flux_535m(
            transformer_impl="local",
            fp6="mxfp6",
            mxfp6_fused_mlp=True,
            sensitive_layers_enabled=True,
            sensitive_layers_start=1,
            sensitive_layers_end=0,
        )
        specs = get_flux_layer_spec(config, backend=None).layer_specs
        assert specs[0].submodules.self_attention.submodules.linear_qkv is ColumnParallelLinear
        assert _mlp_class(specs[0].submodules.mlp) is MLP
        assert _mlp_class(specs[1].submodules.mlp) is mx.MXFP6FusedMLP


class TestRecipe:
    def test_recipe_carries_the_mxfp6_keys(self):
        import yaml

        path = os.path.join(
            os.path.dirname(__file__),
            "../../../../examples/megatron/configs/MI355X/diffusion/"
            "flux_12b_ddp_energon_schnell_resample_local_spec_mxfp6.yaml",
        )
        with open(path) as f:
            overrides = yaml.safe_load(f)["modules"]["pre_trainer"]["overrides"]
        assert overrides["fp6"] == "mxfp6"
        assert overrides["transformer_impl"] == "local"
        assert overrides["activation_func"] == "openai_gelu"  # the fused MLP's tanh GELU
        assert "fp4" not in overrides and "fp8" not in overrides
        assert overrides["mxfp6_fused_wgrad_accum"] is True
        assert overrides["mxfp6_fused_mlp"] is True
        # the Flux recipe opts in to Turbo's hybrid MXFP6 backend as a default (Float6QuantConfig.default_backend)
        assert overrides["mxfp6_default_backend"] == "flydsl_hybrid"
        assert "turbo_gemm_backend" not in overrides  # a default, not a pin
        assert overrides["main_grads_dtype"] == "bf16"  # the beta=0 store writes bf16


# ---------------------------------------------------------------------------
# GPU (gfx950)
# ---------------------------------------------------------------------------


def _snr_db(got, want):
    want = want.float()
    return (10 * torch.log10((want**2).mean() / ((got.float() - want) ** 2).mean())).item()


def _apply_linear(x, w, bias=None, mode=mx.WGRAD_RETURN, tilescale=True):
    return mx.MXFP6LinearFunction.apply(x, w, bias, mode, torch.is_grad_enabled(), _pol(tilescale))[0]


@requires_mxfp6
class TestLinearGPU:
    def test_forward_and_gradients_bitwise_equal_turbo_gemm_fp6(self):
        from primus_turbo.pytorch.ops import gemm_fp6

        torch.manual_seed(0)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        g = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")

        out = _apply_linear(x, w)
        out.backward(g)
        ref = gemm_fp6(x_ref, w_ref, trans_b=True)
        ref.backward(g)

        assert torch.equal(out, ref)
        assert torch.equal(x.grad, x_ref.grad)
        assert torch.equal(w.grad, w_ref.grad)

    def test_accuracy_against_bf16(self):
        torch.manual_seed(1)
        x = torch.randn(2, M // 2, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        g = torch.randn(2, M // 2, N, dtype=torch.bfloat16, device="cuda")
        out = _apply_linear(x, w)
        out.backward(g)

        xf, wf, gf = x.detach().float(), w.detach().float(), g.float()
        assert out.shape == (2, M // 2, N)
        assert _snr_db(out, xf @ wf.t()) > 24
        assert _snr_db(x.grad, gf @ wf) > 24
        assert _snr_db(w.grad, gf.reshape(-1, N).t() @ xf.reshape(-1, K)) > 24

    def test_bias_and_bias_gradient(self):
        torch.manual_seed(2)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        b = torch.randn(N, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        g = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")

        out = _apply_linear(x, w, b)
        out.backward(g)
        with torch.no_grad():
            unbiased = _apply_linear(x, w)
        # FlyDSL's store epilogue (Turbo's default MXFP6 backend, either layout) adds the bias before the one
        # rounding: within a bf16 step (of the larger of the two results) of the separate add
        mag = torch.maximum(out.float().abs(), unbiased.float().abs()).clamp_min(2**-126)
        diff = (out.float() - (unbiased.float() + b.float())).abs()
        assert bool((diff <= torch.finfo(torch.bfloat16).eps * mag).all())
        assert torch.allclose(b.grad.float(), g.float().sum(0), rtol=1e-2, atol=1e-2)

        # Bias gradient taken from the packer's column sums leaves dgrad / wgrad as they were.
        x2, w2 = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
        _apply_linear(x2, w2).backward(g)
        assert torch.equal(x.grad, x2.grad) and torch.equal(w.grad, w2.grad)

    def test_no_grad_forward_matches_training_forward(self):
        torch.manual_seed(3)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            eval_out = _apply_linear(x, w)
        train_out = _apply_linear(x.clone().requires_grad_(True), w.clone().requires_grad_(True))
        assert torch.equal(eval_out, train_out)

    def _main_grad_run(self, mode, prefill):
        torch.manual_seed(4)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.nn.Parameter(torch.randn(N, K, dtype=torch.bfloat16, device="cuda"))
        w.main_grad = torch.full((N, K), prefill, dtype=torch.bfloat16, device="cuda")
        g = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
        out = _apply_linear(x, w, mode=mode)
        out.backward(g)
        torch.cuda.synchronize()
        return x, w, g

    def test_overwrite_mode_replaces_main_grad_and_records_it(self):
        x, w, g = self._main_grad_run(mx.WGRAD_RETURN, 0.0)
        reference = w.grad.clone()
        x_ow, w_ow, _ = self._main_grad_run(mx.WGRAD_OVERWRITE, float("nan"))
        assert torch.equal(w_ow.main_grad, reference)
        assert torch.equal(x_ow.grad, x.grad)
        key = (w_ow.main_grad.data_ptr(), w_ow.main_grad.numel(), w_ow.main_grad.dtype)
        assert key in grad_ownership._written

    def test_accumulate_mode_adds_into_main_grad_and_records_nothing(self):
        _, w, _ = self._main_grad_run(mx.WGRAD_RETURN, 0.0)
        reference = w.grad.clone()
        _, w_acc, _ = self._main_grad_run(mx.WGRAD_ACCUMULATE, 0.5)
        assert torch.equal(w_acc.main_grad, torch.full_like(reference, 0.5).add_(reference))
        assert not grad_ownership._written

    def test_two_microbatches_accumulate_exactly(self):
        torch.manual_seed(5)
        w = torch.nn.Parameter(torch.randn(N, K, dtype=torch.bfloat16, device="cuda"))
        w.main_grad = torch.zeros(N, K, dtype=torch.bfloat16, device="cuda")
        expected = torch.zeros_like(w.main_grad)
        for _ in range(2):
            x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            g = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
            _apply_linear(x, w, mode=mx.WGRAD_ACCUMULATE).backward(g)
            w_ref = w.detach().clone().requires_grad_(True)
            _apply_linear(x, w_ref).backward(g)
            expected.add_(w_ref.grad)
        assert torch.equal(w.main_grad, expected)
        assert not grad_ownership._written

    def test_compile_has_no_graph_break_and_matches_eager(self):
        torch._dynamo.reset()
        torch.manual_seed(6)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(N, dtype=torch.bfloat16, device="cuda")
        fn = functools.partial(mx.MXFP6LinearFunction.apply)
        explanation = torch._dynamo.explain(fn)(x, w, b, mx.WGRAD_RETURN, True, AUTO)
        assert explanation.graph_break_count == 0, explanation.break_reasons

        def run(f):
            xx = x.clone().requires_grad_(True)
            ww = w.clone().requires_grad_(True)
            out = f(xx, ww, b, mx.WGRAD_RETURN, True, AUTO)[0]
            out.float().square().sum().backward()
            return out, xx.grad, ww.grad

        for eager, compiled in zip(run(fn), run(torch.compile(fn))):
            assert torch.equal(eager, compiled)


def _unfused_mxfp6_mlp(x, w1, b1, w2):
    y1 = _apply_linear(x, w1)
    return _apply_linear(F.gelu(y1 + b1, approximate="tanh"), w2)


@requires_mxfp6
class TestCompiledMainGradGPU:
    """The main_grad modes inside a compiled region, as Flux's per-block compile runs them."""

    @pytest.mark.parametrize("mode", [mx.WGRAD_OVERWRITE, mx.WGRAD_ACCUMULATE])
    def test_compiled_matches_eager_and_does_not_break_the_graph(self, monkeypatch, mode):
        _microbatches(monkeypatch, 1)
        torch._dynamo.reset()
        torch.manual_seed(11)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        g = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
        w0 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        overwrite_allowed = mode == mx.WGRAD_OVERWRITE

        def block(xx, weight):
            chosen = mx._select_wgrad_mode(True, overwrite_allowed, weight)
            return (
                mx.MXFP6LinearFunction.apply(xx, weight, None, chosen, torch.is_grad_enabled(), AUTO)[0] * 2
            )

        def run(fn):
            grad_ownership._written = set()
            w = torch.nn.Parameter(w0.clone())
            w.main_grad = torch.full_like(w, 0.25)
            w.grad_added_to_main_grad = False
            xx = x.clone().requires_grad_(True)
            fn(xx, w).backward(g)
            torch.cuda.synchronize()
            # The record must name main_grad itself, not a functionalisation copy of it.
            key = (w.main_grad.data_ptr(), w.main_grad.numel(), w.main_grad.dtype)
            assert grad_ownership._written <= {key}
            return xx.grad, w.main_grad, set(grad_ownership._written)

        eager = run(block)
        compiled = run(torch.compile(block))
        assert torch.equal(eager[0], compiled[0])
        assert torch.equal(eager[1], compiled[1])
        assert (len(eager[2]) == 1) == (mode == mx.WGRAD_OVERWRITE)
        assert len(compiled[2]) == len(eager[2])

        torch._dynamo.reset()
        w = torch.nn.Parameter(w0.clone())
        w.main_grad = torch.zeros_like(w)
        w.grad_added_to_main_grad = False
        explanation = torch._dynamo.explain(block)(x.clone().requires_grad_(True), w)
        assert explanation.graph_break_count == 0, explanation.break_reasons


@requires_mxfp6
class TestFusedMLPGPU:
    def _operands(self, seed=7):
        torch.manual_seed(seed)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w1 = torch.randn(F_HIDDEN, K, dtype=torch.bfloat16, device="cuda") * K**-0.5
        b1 = torch.randn(F_HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.1
        w2 = torch.randn(K, F_HIDDEN, dtype=torch.bfloat16, device="cuda") * F_HIDDEN**-0.5
        g = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        return x, w1, b1, w2, g

    @staticmethod
    def _grads(fn, x, w1, b1, w2, g):
        leaves = [t.clone().requires_grad_(True) for t in (x, w1, b1, w2)]
        out = fn(*leaves)
        out.backward(g)
        return [out] + [t.grad for t in leaves]

    def test_matches_unfused_mxfp6_mlp_and_bf16(self):
        x, w1, b1, w2, g = self._operands()

        def fused(x, w1, b1, w2):
            return mx.MXFP6MLPFunction.apply(x, w1, b1, w2, mx.WGRAD_RETURN, mx.WGRAD_RETURN, True, AUTO)[0]

        def bf16(x, w1, b1, w2):
            xf, w1f, b1f, w2f = (t.float() for t in (x, w1, b1, w2))
            return F.gelu(xf @ w1f.t() + b1f, approximate="tanh") @ w2f.t()

        got = self._grads(fused, x, w1, b1, w2, g)
        unfused = self._grads(_unfused_mxfp6_mlp, x, w1, b1, w2, g)
        truth = self._grads(bf16, x, w1, b1, w2, g)
        for name, a, b, t in zip(("out", "x", "w1", "b1", "w2"), got, unfused, truth):
            # Only the prologue's tanh rounding separates fused from unfused.
            assert _snr_db(a, b) > 35, name
            assert _snr_db(a, t) > 20, name

    def test_overwrite_mode_writes_both_weights_main_grad(self):
        x, w1, b1, w2, g = self._operands(8)
        ref = self._grads(
            lambda *t: mx.MXFP6MLPFunction.apply(*t, mx.WGRAD_RETURN, mx.WGRAD_RETURN, True, AUTO)[0],
            x,
            w1,
            b1,
            w2,
            g,
        )
        p1, p2 = torch.nn.Parameter(w1.clone()), torch.nn.Parameter(w2.clone())
        for p in (p1, p2):
            p.main_grad = torch.full_like(p, float("nan"))
        b1p = b1.clone().requires_grad_(True)
        xp = x.clone().requires_grad_(True)
        out = mx.MXFP6MLPFunction.apply(xp, p1, b1p, p2, mx.WGRAD_OVERWRITE, mx.WGRAD_OVERWRITE, True, AUTO)[
            0
        ]
        out.backward(g)
        assert torch.equal(out, ref[0])
        assert torch.equal(xp.grad, ref[1])
        assert torch.equal(p1.main_grad, ref[2])
        assert torch.equal(b1p.grad, ref[3])
        assert torch.equal(p2.main_grad, ref[4])
        assert len(grad_ownership._written) == 2

    def test_no_grad_forward_matches_training_forward(self):
        x, w1, b1, w2, _ = self._operands(9)
        with torch.no_grad():
            eval_out = mx.MXFP6MLPFunction.apply(x, w1, b1, w2, 0, 0, False, AUTO)[0]
        train_out = mx.MXFP6MLPFunction.apply(x.requires_grad_(True), w1, b1, w2, 0, 0, True, AUTO)[0]
        assert torch.equal(eval_out, train_out)

    def test_compile_has_no_graph_break(self):
        torch._dynamo.reset()
        x, w1, b1, w2, _ = self._operands(10)
        explanation = torch._dynamo.explain(mx.MXFP6MLPFunction.apply)(x, w1, b1, w2, 0, 0, True, AUTO)
        assert explanation.graph_break_count == 0, explanation.break_reasons


@requires_mxfp6
class TestModulesGPU:
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @staticmethod
    def _config(**overrides):
        return _diffusion_config(
            hidden_size=K,
            ffn_hidden_size=F_HIDDEN,
            add_bias_linear=True,
            activation_func=functools.partial(F.gelu, approximate="tanh"),
            **overrides,
        )

    def _column(self, config, bias=True):
        return mx.MXFP6ColumnParallelLinear(
            input_size=K,
            output_size=N,
            config=config,
            init_method=torch.nn.init.xavier_uniform_,
            bias=bias,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()

    def test_column_and_row_linears_train(self):
        config = self._config()
        column = self._column(config)
        row = mx.MXFP6RowParallelLinear(
            input_size=N,
            output_size=K,
            config=config,
            init_method=torch.nn.init.xavier_uniform_,
            bias=True,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
        ).cuda()
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        hidden, _ = column(x)
        out, out_bias = row(hidden)
        assert out.shape == (M, K) and out_bias is row.bias
        (out + out_bias).float().square().mean().backward()
        for p in (column.weight, column.bias, row.weight, x):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    def test_fused_wgrad_into_main_grad_through_the_module(self, monkeypatch):
        _microbatches(monkeypatch, 1)
        column = self._column(self._config(mxfp6_fused_wgrad_accum=True), bias=False)
        assert column._mxfp6_fuse_wgrad and column._mxfp6_overwrite_allowed
        column.weight.main_grad = torch.full_like(column.weight, float("nan"))
        column.weight.grad_added_to_main_grad = False
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        g = torch.randn(M, N, dtype=torch.bfloat16, device="cuda")
        column(x)[0].backward(g)
        assert column.weight.grad_added_to_main_grad is True
        reference = column.weight.detach().clone().requires_grad_(True)
        _apply_linear(x, reference).backward(g)
        assert torch.equal(column.weight.main_grad, reference.grad)

    def test_rejects_unaligned_features(self):
        with pytest.raises(ValueError, match="multiple of 256"):
            mx.MXFP6ColumnParallelLinear(
                input_size=K,
                output_size=N + 128,
                config=self._config(),
                init_method=torch.nn.init.xavier_uniform_,
                bias=False,
                gather_output=False,
                skip_bias_add=False,
                is_expert=False,
            )

    def test_fused_mlp_module_matches_the_function(self):
        from megatron.core.transformer.mlp import MLPSubmodules

        config = self._config(mxfp6_fused_mlp=True)
        submodules = MLPSubmodules(
            linear_fc1=mx.MXFP6ColumnParallelLinear, linear_fc2=mx.MXFP6RowParallelLinear
        )
        mlp = mx.MXFP6FusedMLP(config=config, submodules=submodules, ffn_hidden_size=F_HIDDEN).cuda()
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        out, out_bias = mlp(x)
        assert out_bias is mlp.linear_fc2.bias
        expected = mx.MXFP6MLPFunction.apply(
            x, mlp.linear_fc1.weight, mlp.linear_fc1.bias, mlp.linear_fc2.weight, 0, 0, True, AUTO
        )[0]
        assert torch.equal(out, expected)
        out.float().square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in mlp.parameters() if p.grad is not None)

    def test_flux_spec_builds_the_fused_mlp_the_way_transformer_layer_calls_it(self):
        from megatron.core import parallel_state

        from primus.backends.megatron.core.models.diffusion.flux.config import (
            FluxConfig,
        )
        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )

        config = FluxConfig.flux_535m(
            transformer_impl="local",
            fp6="mxfp6",
            mxfp6_fused_mlp=True,
            activation_func=functools.partial(F.gelu, approximate="tanh"),
            params_dtype=torch.bfloat16,
        )
        pg_collection = SimpleNamespace(tp=parallel_state.get_tensor_model_parallel_group())
        for spec in get_flux_layer_spec(config, backend=None).layer_specs:
            # TransformerLayer.__init__: submodules.mlp(config=, pg_collection=, is_mtp_layer=, name=)
            mlp = spec.submodules.mlp(
                config=config, pg_collection=pg_collection, is_mtp_layer=False, name="mlp"
            )
            assert isinstance(mlp, mx.MXFP6FusedMLP)
            assert isinstance(mlp.linear_fc1, mx.MXFP6ColumnParallelLinear)

    @staticmethod
    def _joint_layers(**overrides):
        """The joint (MMDiT) layers of a small Flux block on the MXFP6 local spec, with the recipe's text-stream MXFP4
        forward keys on, built the way ``Flux`` builds its transformer."""
        from primus.backends.megatron.core.models.diffusion.flux.config import (
            FluxConfig,
        )
        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )
        from primus.backends.megatron.core.transformer.diffusion_transformer_block import (
            DiffusionTransformerBlock,
        )

        config = FluxConfig.flux_535m(
            transformer_impl="local",
            fp6="mxfp6",
            num_joint_layers=3,
            num_single_layers=1,
            params_dtype=torch.bfloat16,
            mxfp6_fwd_fp4_joint_mlp=True,
            mxfp6_fwd_fp4_joint_mlp_parts="txt_fc1,txt_fc2",
            mxfp6_fwd_fp4_joint_txt_proj=True,
            **overrides,
        )
        block = DiffusionTransformerBlock(
            config=config,
            spec=get_flux_layer_spec(config, backend=None),
            post_layer_norm=False,
            pre_process=True,
            post_process=True,
        )
        return block.layers[: config.num_joint_layers]

    @staticmethod
    def _fp4_forward_flags(layer):
        """Which of a joint layer's linears carry the MXFP4 forward marking (False for a linear that is not MXFP6)."""
        linears = {
            "img_fc1": layer.mlp.linear_fc1,
            "img_fc2": layer.mlp.linear_fc2,
            "txt_fc1": layer.context_mlp.linear_fc1,
            "txt_fc2": layer.context_mlp.linear_fc2,
            "txt_proj": layer.self_attention.added_linear_proj,
        }
        return {name: getattr(linear, "_mxfp6_fwd_fp4", False) for name, linear in linears.items()}

    TEXT_STREAM_FP4 = dict(img_fc1=False, img_fc2=False, txt_fc1=True, txt_fc2=True, txt_proj=True)

    @needs_fp4_turbo
    def test_joint_layers_mark_the_text_stream_for_the_mxfp4_forward(self):
        """``MMDiTLayer`` marks the text stream's MLP and out-projection (the image stream stays MXFP6): without the
        marking the recipe's text stream silently runs the MXFP6 forward."""
        layers = self._joint_layers()
        assert [self._fp4_forward_flags(layer) for layer in layers] == [self.TEXT_STREAM_FP4] * 3

    @needs_fp4_turbo
    def test_a_sensitive_first_layer_keeps_its_precision_and_the_others_are_marked(self):
        """A sensitive joint block is built on the bf16 provider: it builds, its linears are not MXFP6 and are not
        marked, and the joint blocks after it get the text-stream MXFP4 forward."""
        layers = self._joint_layers(
            sensitive_layers_enabled=True, sensitive_layers_start=1, sensitive_layers_end=0
        )
        assert not isinstance(layers[0].mlp.linear_fc1, mx.MXFP6ColumnParallelLinear)
        assert isinstance(layers[1].mlp.linear_fc1, mx.MXFP6ColumnParallelLinear)
        assert self._fp4_forward_flags(layers[0]) == dict.fromkeys(self.TEXT_STREAM_FP4, False)
        assert [self._fp4_forward_flags(layer) for layer in layers[1:]] == [self.TEXT_STREAM_FP4] * 2

    def test_fused_mlp_module_rejects_an_unfusable_activation(self):
        from megatron.core.transformer.mlp import MLPSubmodules

        config = self._config(mxfp6_fused_mlp=True)
        config.activation_func = F.silu
        submodules = MLPSubmodules(
            linear_fc1=mx.MXFP6ColumnParallelLinear, linear_fc2=mx.MXFP6RowParallelLinear
        )
        with pytest.raises(ValueError, match="cannot be fused"):
            mx.MXFP6FusedMLP(config=config, submodules=submodules, ffn_hidden_size=F_HIDDEN)


# Shapes every GEMM of which a tilescale kernel serves (K classes from 2048, multiples of 512).
TM, TN, TK = 2048, 2560, 2048
TF = 4096


class _GemmSpy:
    """Wraps the module's GEMMs to record the layout each call ran on."""

    def __init__(self, monkeypatch):
        self.layouts = []
        impl, out_impl = mx.gemm_fp6_impl, mx.gemm_fp6_out_impl

        def spy_impl(*args, layout=mx.AITER, **kwargs):
            self.layouts.append(layout)
            return impl(*args, layout=layout, **kwargs)

        def spy_out(*args, layout=mx.AITER, **kwargs):
            self.layouts.append(layout)
            return out_impl(*args, layout=layout, **kwargs)

        monkeypatch.setattr(mx, "gemm_fp6_impl", spy_impl)
        monkeypatch.setattr(mx, "gemm_fp6_out_impl", spy_out)


def _bitwise(a, b):
    return a is None and b is None or torch.equal(a.view(torch.int16), b.view(torch.int16))


@requires_mxfp6
class TestTilescaleGPU:
    """Turbo's ``auto`` plan on gfx950 with the hybrid opted in (``mxfp6_default_backend: flydsl_hybrid``: tilescale
    where a kernel serves the GEMM): same results as the all-blob plan (the native FLYDSL kernel on AITER's layout), bit
    for bit."""

    @pytest.fixture(autouse=True)
    def _opt_in(self, hybrid_opt_in):
        pass

    @staticmethod
    def _linear(x, w, b, g, tilescale, mode=mx.WGRAD_RETURN, m=None):
        xx = x.clone().requires_grad_(True)
        ww = torch.nn.Parameter(w.clone())
        if mode != mx.WGRAD_RETURN:
            ww.main_grad = torch.full_like(ww, float("nan"))
        bb = None if b is None else b.clone().requires_grad_(True)
        out = _apply_linear(xx, ww, bb, mode=mode, tilescale=tilescale)
        out.backward(g)
        wgrad = ww.grad if mode == mx.WGRAD_RETURN else ww.main_grad
        return out.detach(), xx.grad, wgrad, None if bb is None else bb.grad

    @staticmethod
    def _operands(m, n, k, seed):
        torch.manual_seed(seed)
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * k**-0.5
        b = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1
        g = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
        return x, w, b, g

    @pytest.mark.parametrize("m", [TM, 768])
    def test_linear_without_bias_equals_the_blob_path(self, monkeypatch, m):
        """m = 768: forward and dgrad on the tilescale kernels, wgrad (K = M = 768) on FlyDSL's kblk entry."""
        x, w, _, g = self._operands(m, TN, TK, 20)
        spy = _GemmSpy(monkeypatch)
        ts = self._linear(x, w, None, g, True)
        assert spy.layouts == list(mx._linear_layouts(AUTO, m, TN, TK, False))
        assert mx.TILESCALE in spy.layouts
        blob = self._linear(x, w, None, g, False)
        assert spy.layouts[3:] == [mx.AITER] * 3
        for name, a, c in zip(("out", "dgrad", "wgrad"), ts, blob):
            assert _bitwise(a, c), name

    def test_linear_with_bias(self):
        """Both plans round the forward bias once (the tilescale epilogue; FLYDSL's on AITER's layout, Turbo's
        default backend), so every output is bit-identical, the bias gradient from the packer included."""
        x, w, b, g = self._operands(TM, TN, TK, 21)
        assert mx._linear_layouts(AUTO, TM, TN, TK, True) == (mx.TILESCALE,) * 3
        ts = self._linear(x, w, b, g, True)
        blob = self._linear(x, w, b, g, False)
        for name, a, c in zip(("out", "dgrad", "wgrad", "bias grad"), ts, blob):
            assert _bitwise(a, c), name

    def test_linear_equals_turbo_gemm_fp6(self):
        """Turbo's autograd op makes the same per-GEMM choice by default."""
        from primus_turbo.pytorch.ops import gemm_fp6

        x, w, _, g = self._operands(TM, TN, TK, 22)
        ours = self._linear(x, w, None, g, True)
        xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        ref = gemm_fp6(xr, wr, trans_b=True)
        ref.backward(g)
        for name, a, c in zip(("out", "dgrad", "wgrad"), ours, (ref.detach(), xr.grad, wr.grad)):
            assert _bitwise(a, c), name

    def test_overwrite_mode_on_tilescale_writes_and_records_main_grad(self, monkeypatch):
        x, w, _, g = self._operands(TM, TN, TK, 23)
        spy = _GemmSpy(monkeypatch)
        ow = self._linear(x, w, None, g, True, mode=mx.WGRAD_OVERWRITE)
        assert spy.layouts == [mx.TILESCALE] * 3
        ref = self._linear(x, w, None, g, False)
        assert _bitwise(ow[2], ref[2]) and _bitwise(ow[1], ref[1])
        assert len(grad_ownership._written) == 1

    def test_overwrite_into_an_unaligned_main_grad_adds_instead(self, monkeypatch):
        """Off AITER's layout the beta=0 store needs a 16-byte aligned ``main_grad`` (Turbo's own rule); an eager call
        with a view one element into its buffer takes the add path instead and records nothing."""
        x, w, _, g = self._operands(TM, TN, TK, 27)
        reference = self._linear(x, w, None, g, True)[2]  # the weight gradient, returned
        buffer = torch.full((TN * TK + 16,), 0.25, dtype=torch.bfloat16, device="cuda")
        main_grad = buffer[1 : TN * TK + 1].view(TN, TK)
        assert main_grad.data_ptr() % 16 != 0 and main_grad.is_contiguous()
        xx, ww = x.clone().requires_grad_(True), torch.nn.Parameter(w.clone())
        ww.main_grad = main_grad
        _apply_linear(xx, ww, mode=mx.WGRAD_OVERWRITE).backward(g)
        assert _bitwise(ww.main_grad, torch.full_like(reference, 0.25).add_(reference))
        assert not grad_ownership._written

    def test_compiled_overwrite_does_not_guard_on_the_main_grad_offset(self, monkeypatch):
        """Every block's ``main_grad`` is a view at its own offset into the grad buffer. The compiled block must not
        guard on that offset (a recompile per block, and the eager fallback past the recompile limit): one compile
        serves weights at different offsets, with the overwrite store (recorded) on the tilescale layout."""
        from torch._dynamo.testing import CompileCounterWithBackend

        _microbatches(monkeypatch, 1)
        torch._dynamo.reset()
        x, w, _, g = self._operands(TM, TN, TK, 28)
        reference = self._linear(x, w, None, g, True)[2]
        buffer = torch.zeros(4 * TN * TK + 128, dtype=torch.bfloat16, device="cuda")
        counter = CompileCounterWithBackend("aot_eager")

        def block(xx, weight):
            mode = mx._select_wgrad_mode(True, True, weight)
            return mx.MXFP6LinearFunction.apply(xx, weight, None, mode, torch.is_grad_enabled(), AUTO)[0]

        compiled = torch.compile(block, backend=counter)
        for index, offset in enumerate((0, TN * TK + 64, 3 * TN * TK + 128)):  # all 16-byte aligned
            grad_ownership._written = set()
            ww = torch.nn.Parameter(w.clone())
            ww.main_grad, ww.grad_added_to_main_grad = buffer[offset : offset + TN * TK].view(TN, TK), False
            compiled(x.clone().requires_grad_(True), ww).backward(g)
            torch.cuda.synchronize()
            assert _bitwise(ww.main_grad, reference), index
            assert len(grad_ownership._written) == 1, index  # the store ran, and was recorded
        assert counter.frame_count == 1, counter.frame_count

    def test_no_grad_forward_matches_training_forward(self):
        x, w, b, _ = self._operands(TM, TN, TK, 24)
        with torch.no_grad():
            eval_out = _apply_linear(x, w, b, tilescale=True)
        train_out = _apply_linear(x.clone().requires_grad_(True), w.clone().requires_grad_(True), b)
        assert torch.equal(eval_out, train_out)

    @staticmethod
    def _mlp(x, w1, b1, w2, g, tilescale, modes=(mx.WGRAD_RETURN, mx.WGRAD_RETURN)):
        xx = x.clone().requires_grad_(True)
        p1, p2 = torch.nn.Parameter(w1.clone()), torch.nn.Parameter(w2.clone())
        for p, mode in zip((p1, p2), modes):
            if mode != mx.WGRAD_RETURN:
                p.main_grad = torch.full_like(p, float("nan"))
        bb = b1.clone().requires_grad_(True)
        out = mx.MXFP6MLPFunction.apply(xx, p1, bb, p2, *modes, True, _pol(tilescale))[0]
        out.backward(g)
        grads = [p.grad if mode == mx.WGRAD_RETURN else p.main_grad for p, mode in zip((p1, p2), modes)]
        return out.detach(), xx.grad, grads[0], bb.grad, grads[1]

    @staticmethod
    def _mlp_operands(m, k, f, seed):
        torch.manual_seed(seed)
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w1 = torch.randn(f, k, dtype=torch.bfloat16, device="cuda") * k**-0.5
        b1 = torch.randn(f, dtype=torch.bfloat16, device="cuda") * 0.1
        w2 = torch.randn(k, f, dtype=torch.bfloat16, device="cuda") * f**-0.5
        g = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        return x, w1, b1, w2, g

    @pytest.mark.parametrize("m", [TM, 768])
    def test_fused_mlp_equals_the_blob_path(self, monkeypatch, m):
        x, w1, b1, w2, g = self._mlp_operands(m, TK, TF, 25)
        spy = _GemmSpy(monkeypatch)
        ts = self._mlp(x, w1, b1, w2, g, True)
        fc1, fc2 = mx._mlp_layouts(AUTO, m, TK, TF, TK)
        assert spy.layouts == [fc1[0], fc2[0], fc2[1], fc2[2], fc1[1], fc1[2]]
        assert (fc1 + fc2).count(mx.TILESCALE) == 6  # m = 768: the two wgrads on kblk
        blob = self._mlp(x, w1, b1, w2, g, False)
        for name, a, c in zip(("out", "dgrad x", "wgrad w1", "grad b1", "wgrad w2"), ts, blob):
            assert _bitwise(a, c), name

    def test_fused_mlp_overwrite_mode_on_tilescale(self):
        x, w1, b1, w2, g = self._mlp_operands(TM, TK, TF, 26)
        ow = self._mlp(x, w1, b1, w2, g, True, (mx.WGRAD_OVERWRITE, mx.WGRAD_OVERWRITE))
        ref = self._mlp(x, w1, b1, w2, g, False)
        for name, a, c in zip(("out", "dgrad x", "wgrad w1", "grad b1", "wgrad w2"), ow, ref):
            assert _bitwise(a, c), name
        assert len(grad_ownership._written) == 2

    def test_compiled_tilescale_has_no_graph_break_and_matches_eager(self):
        torch._dynamo.reset()
        x, w, b, g = self._operands(TM, TN, TK, 27)
        fn = mx.MXFP6LinearFunction.apply
        explanation = torch._dynamo.explain(fn)(x, w, b, mx.WGRAD_RETURN, True, AUTO)
        assert explanation.graph_break_count == 0, explanation.break_reasons

        def run(f):
            xx, ww = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            out = f(xx, ww, b, mx.WGRAD_RETURN, True, AUTO)[0]
            out.backward(g)
            return out, xx.grad, ww.grad

        for eager, compiled in zip(run(fn), run(torch.compile(fn))):
            assert torch.equal(eager, compiled)

        torch._dynamo.reset()
        x1, w1, b1, w2, _ = self._mlp_operands(TM, TK, TF, 28)
        explanation = torch._dynamo.explain(mx.MXFP6MLPFunction.apply)(x1, w1, b1, w2, 0, 0, True, AUTO)
        assert explanation.graph_break_count == 0, explanation.break_reasons


@requires_mxfp6
class TestTilescaleModulesGPU:
    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    def _column(self):
        return mx.MXFP6ColumnParallelLinear(
            input_size=TK,
            output_size=TN,
            config=_diffusion_config(
                hidden_size=TK, add_bias_linear=False, mxfp6_default_backend="flydsl_hybrid"
            ),
            init_method=torch.nn.init.xavier_uniform_,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()

    def test_module_plans_from_the_resolved_backend(self, monkeypatch, hybrid_opt_in):
        from primus_turbo.pytorch.core.backend import (
            BackendType,
            GlobalBackendManager,
            PrecisionType,
        )

        GlobalBackendManager.reset()
        on, off = self._column(), self._column()
        # the layers' policy is Turbo's config field; each GEMM's layout is planned in the forward, from the backend
        # Turbo's dispatcher resolves then (here: the opted-in hybrid, or a pin to AITER, which beats the default)
        assert on._mxfp6_operand_layout == AUTO and off._mxfp6_operand_layout == AUTO

        off.weight.data.copy_(on.weight.data)
        x = torch.randn(TM, TK, dtype=torch.bfloat16, device="cuda")
        g = torch.randn(TM, TN, dtype=torch.bfloat16, device="cuda")
        spy = _GemmSpy(monkeypatch)
        results = []
        try:
            for module, pin in ((on, None), (off, BackendType.AITER)):
                if pin is not None:
                    GlobalBackendManager.set_gemm_backend(pin, precision=PrecisionType.FP6)
                xx = x.clone().requires_grad_(True)
                out = module(xx)[0]
                out.backward(g)
                results.append((out.detach(), xx.grad, module.weight.grad))
        finally:
            GlobalBackendManager.reset()
        assert spy.layouts == [mx.TILESCALE] * 3 + [mx.AITER] * 3
        for a, c in zip(*results):
            assert _bitwise(a, c)
