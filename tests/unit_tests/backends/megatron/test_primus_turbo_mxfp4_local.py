# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Unit tests for compile-friendly MXFP4 linear layers (primus_turbo_mxfp4_local).

Tests cross-validation against Primus-Turbo's FP4GemmMXFunction reference,
torch.compile graph-break validation, Megatron linear backward flow,
2-step training loop, hybrid (FP4 fwd / FP8 bwd) mode, and init guards.
"""

import functools
import os
from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.transformer_config import TransformerConfig

from tests.unit_tests.backends.megatron.conftest import requires_mxfp4
from tests.utils import PrimusUT


def _init_method():
    return functools.partial(torch.nn.init.xavier_uniform_)


def _make_mxfp4_transformer_config(**overrides):
    defaults = dict(
        hidden_size=256,
        num_attention_heads=8,
        num_layers=1,
        params_dtype=torch.bfloat16,
        fp4="mxfp4",
        fp4_recipe="mxfp4",
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _pin_fp4_aiter(monkeypatch):
    """Pin the FP4 GEMM backend to AITER with autotune off for MXFP4 module tests.

    That is the only config under which _enable_preshuffle() is True, so the
    module-instantiation tests run the AITER preshuffle fast path; monkeypatch auto-restores on teardown so the .apply-direct tests
    keep their default (preshuffle=False) dispatch. Also clears any baked-empty
    PRIMUS_TURBO_GEMM_BACKEND so the in-code pin is authoritative (mirrors
    test_native_fp8_layout.py).
    """
    from primus_turbo.pytorch.core.backend import (
        BackendType,
        GlobalBackendManager,
        PrecisionType,
    )

    if os.environ.get("PRIMUS_TURBO_GEMM_BACKEND", None) == "":
        monkeypatch.delenv("PRIMUS_TURBO_GEMM_BACKEND", raising=False)
    # set_gemm_backend builds the table entries the GEMM dispatcher reads too;
    # the setattr before it puts the original table back on teardown.
    monkeypatch.setattr(GlobalBackendManager, "_gemm_backend", None)
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP4)
    monkeypatch.setattr(GlobalBackendManager, "_auto_tune", False)


def _set_linear_args(monkeypatch):
    """The Megatron args an MXFP4 linear's construction reads, plus the AITER pin."""
    import megatron.training.global_vars as gvars

    dummy_args = SimpleNamespace(
        rank=0,
        world_size=1,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        offload=False,
        offload_ops=[],
        patch_primus_pipeline=False,
        pp_algorithm=None,
        patch_zero_bubble=False,
        enable_zero_bubble=False,
        rampup_batch_size=None,
        global_batch_size=1,
        micro_batch_size=1,
        data_parallel_size=1,
        decrease_batch_size_if_needed=False,
    )
    monkeypatch.setattr(gvars, "_GLOBAL_ARGS", dummy_args)
    _pin_fp4_aiter(monkeypatch)


# ---------------------------------------------------------------------------
# Cross-validation against Primus-Turbo's FP4GemmMXFunction reference
# ---------------------------------------------------------------------------


class TestMXFP4CrossValidation(PrimusUT):
    """Verify MXFP4LinearFunction produces bit-identical results to FP4GemmMXFunction.

    Catches wrong boolean flags in _quantize_input_dual / _quantize_weight_dual /
    _quantize_grad_dual. A single wrong flag produces silently incorrect numerics
    that may still pass SNR thresholds vs BF16 but diverges from the canonical path.
    """

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @requires_mxfp4
    def test_forward_matches_reference_fp4gemm(self):
        from primus_turbo.pytorch.core.low_precision import Float4QuantConfig
        from primus_turbo.pytorch.ops.gemm_fp4 import FP4GemmMXFunction

        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _enable_preshuffle,
        )

        torch.manual_seed(42)
        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
        preshuffle = _enable_preshuffle()

        result = MXFP4LinearFunction.apply(
            x,
            w,
            preshuffle,
            False,
            None,
            0,
            0,
            False,
        )
        our_output = result[0]

        config = Float4QuantConfig(use_preshuffle=preshuffle)
        ref_output = FP4GemmMXFunction.apply(
            x.clone(),
            w.clone(),
            None,
            None,
            False,
            True,
            x.dtype,
            config,
        )

        assert torch.equal(our_output, ref_output), (
            f"Forward outputs differ. Max abs diff: " f"{(our_output - ref_output).abs().max().item():.6e}"
        )

    @requires_mxfp4
    def test_backward_matches_reference_fp4gemm(self):
        from primus_turbo.pytorch.core.low_precision import Float4QuantConfig
        from primus_turbo.pytorch.ops.gemm_fp4 import FP4GemmMXFunction

        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _enable_preshuffle,
        )

        torch.manual_seed(42)
        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        preshuffle = _enable_preshuffle()

        result = MXFP4LinearFunction.apply(x, w, preshuffle, False, None, 0, 0, False)
        our_output = result[0]
        grad_out = torch.ones_like(our_output)
        our_output.backward(grad_out)

        config = Float4QuantConfig(use_preshuffle=preshuffle)
        ref_output = FP4GemmMXFunction.apply(
            x_ref,
            w_ref,
            None,
            None,
            False,
            True,
            x_ref.dtype,
            config,
        )
        ref_output.backward(torch.ones_like(ref_output))

        # grad_weight stays bit-identical to the reference: our grad_weight
        # GEMM pair (g_t colwise + a_t colwise) and the reference's both use the
        # RHT recipe, so the quantization is identical. Keep torch.equal here --
        # it still catches a wrong flag in _quantize_input_dual (colwise a_t) or
        # the g_t branch of _quantize_grad_dual.
        assert torch.equal(w.grad, w_ref.grad), (
            f"grad_weight differs. Max abs diff: " f"{(w.grad - w_ref.grad).abs().max().item():.6e}"
        )

        # grad_input is NOT bit-identical, and that is expected post Primus-Turbo
        # PR #383. The grad_input GEMM pair is (grad rowwise) x (weight colwise b_t).
        # Our production deliberately quantizes this pair without RHT
        # (_quantize_grad_dual rowwise use_rht=False + _quantize_weight_dual
        # colwise use_rht=False -- an internally consistent no-RHT pair), whereas
        # Primus-Turbo PR #383's FP4GemmMXFunction.backward unconditionally quantizes the grad
        # with use_rht=True and derives b_t with use_rht=True. Both compute a
        # valid grad_input (RHT cancels within each consistent pair); they only
        # differ in MXFP4 quantization noise. Measured against the true BF16
        # gradient, our no-RHT grad_input is actually marginally more accurate
        # than the reference's RHT grad_input (~18.4 dB vs ~17.7 dB SNR), so this
        # is a recipe choice, not a regression. Assert SNR vs the BF16 truth
        # (same >10 dB bar as the forward SNR test) instead of bit-identity.
        bf16_grad_input = grad_out.float() @ w.detach().float()
        signal = (bf16_grad_input**2).mean()
        noise = ((x.grad.float() - bf16_grad_input) ** 2).mean()
        snr_db = 10 * torch.log10(signal / noise).item()
        assert snr_db > 10, (
            f"grad_input SNR {snr_db:.1f} dB vs BF16 is below the 10 dB threshold "
            f"(max abs diff vs Primus-Turbo PR #383 reference: {(x.grad - x_ref.grad).abs().max().item():.6e})"
        )


# ---------------------------------------------------------------------------
# torch.compile graph-break validation
# ---------------------------------------------------------------------------


class TestMXFP4Compile(PrimusUT):
    """Verify MXFP4LinearFunction has zero graph breaks under torch.compile."""

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @requires_mxfp4
    def test_no_graph_break_pure_mxfp4(self):
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _enable_preshuffle,
        )

        torch._dynamo.reset()

        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
        preshuffle = _enable_preshuffle()

        explanation = torch._dynamo.explain(
            MXFP4LinearFunction.apply,
        )(x, w, preshuffle, False, None, 0, 0, False)

        assert explanation.graph_break_count == 0, (
            f"Expected 0 graph breaks, got {explanation.graph_break_count}. "
            f"Reasons: {explanation.break_reasons}"
        )

    @requires_mxfp4
    def test_no_graph_break_hybrid(self):
        from primus_turbo.pytorch.core.backend import BackendType
        from primus_turbo.pytorch.core.low_precision import (
            ScalingGranularity,
            float8_e5m2,
        )

        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _enable_preshuffle,
        )

        torch._dynamo.reset()

        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
        preshuffle = _enable_preshuffle()

        explanation = torch._dynamo.explain(
            MXFP4LinearFunction.apply,
        )(
            x,
            w,
            preshuffle,
            True,
            float8_e5m2,
            ScalingGranularity.TENSORWISE.value,
            BackendType.HIPBLASLT.value,
            False,
        )

        assert explanation.graph_break_count == 0, (
            f"Expected 0 graph breaks, got {explanation.graph_break_count}. "
            f"Reasons: {explanation.break_reasons}"
        )

    @requires_mxfp4
    def test_compiled_forward_matches_eager(self):
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _enable_preshuffle,
        )

        torch._dynamo.reset()
        torch.manual_seed(42)

        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
        preshuffle = _enable_preshuffle()

        eager_result = MXFP4LinearFunction.apply(x, w, preshuffle, False, None, 0, 0, False)
        eager_out = eager_result[0]

        compiled_fn = torch.compile(MXFP4LinearFunction.apply)
        compiled_result = compiled_fn(x, w, preshuffle, False, None, 0, 0, False)
        compiled_out = compiled_result[0]

        assert torch.equal(eager_out, compiled_out), (
            f"Compiled output differs from eager. Max abs diff: "
            f"{(eager_out - compiled_out).abs().max().item():.6e}"
        )


# ---------------------------------------------------------------------------
# Init guard (TP > 1 rejection)
# ---------------------------------------------------------------------------


class TestMXFP4LinearGuard(PrimusUT):
    """Test that MXFP4 linear layers reject invalid configurations."""

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state, monkeypatch):
        _set_linear_args(monkeypatch)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_column_parallel_rejects_tp_gt_1(self):
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4ColumnParallelLinear,
        )

        config = _make_mxfp4_transformer_config(tensor_model_parallel_size=2)
        with pytest.raises(ValueError, match="tensor_model_parallel_size=1"):
            MXFP4ColumnParallelLinear(
                input_size=256,
                output_size=512,
                config=config,
                init_method=_init_method(),
                bias=False,
                gather_output=False,
                skip_bias_add=False,
                is_expert=False,
            )


# ---------------------------------------------------------------------------
# Reduction-axis alignment
# ---------------------------------------------------------------------------


def _mxfp4_module():
    """The extension module, skipped where Primus-Turbo's FP4 ops are absent."""
    return pytest.importorskip(
        "primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local",
        reason="Requires the Primus-Turbo MXFP4 extension",
    )


class TestMXFP4ReductionAlignment:
    """Integer-math tests for the FP4 reduction-axis padding rules.

    A shuffled colwise scale buffer covers ``cdiv(cdiv(d, 32), 8) * 8`` E8M0
    blocks while the packed FP4 data covers only ``cdiv(d, 128) * 128``. When
    ``cdiv(d, 128)`` is odd, some blocks have no backing data and the wgrad
    GEMM sums uninitialized memory -- finite, but a gradient norm that varies
    run to run. Padding is what closes that, and it is conditional because a
    full operand copy at every FP4 linear is not free, so both halves of the
    rule need holding down: pad when either invariant fails, and pad nothing
    when both already hold.
    """

    def test_padding_alignment_is_a_multiple_of_the_block_size(self):
        module = _mxfp4_module()

        assert module.MXFP4_REDUCTION_ALIGN % module.MXFP4_PADDING_ALIGN_SIZE == 0
        assert module.MXFP4_REDUCTION_ALIGN % 16 == 0

    @pytest.mark.parametrize("dim", [256, 512, 1536, 4608, 8960])
    def test_already_conforming_axis_is_returned_untouched(self, dim):
        """Wan 1.3B's hidden dims pay no copy: this is the common case."""
        module = _mxfp4_module()

        assert module._aligned(dim) == dim

    @pytest.mark.parametrize(
        "dim,expected",
        [
            (128, 256),  # 16-aligned, but cdiv(128, 128) == 1 is odd
            (384, 512),  # cdiv(384, 128) == 3 is odd
            (640, 768),  # cdiv(640, 128) == 5 is odd
            (100, 256),  # not a multiple of 16 at all
            (1, 256),
        ],
    )
    def test_offending_axis_is_padded_up(self, dim, expected):
        module = _mxfp4_module()

        assert module._aligned(dim) == expected

    @pytest.mark.parametrize("dim", [240, 400, 1520])
    def test_last_dim_axis_needs_the_mx_block(self, dim):
        """16-aligned with an even 128-block count, but not a multiple of 32.

        ``quantize_mxfp4_dual`` asserts on these as a last dimension, so K and N
        pad; M is never a last dimension and keeps them.
        """
        module = _mxfp4_module()

        assert module._aligned(dim) == dim
        assert module._aligned(dim, module.MXFP4_BLOCK_SIZE) == module._cdiv(dim, 256) * 256

    def test_padded_axis_meets_the_kernel_constraints(self):
        """Whatever comes out clears the dispatcher, the quantizer, and backs every block.

        The constraints are the kernels' own: AITER's FP4 dispatcher needs every
        reduction axis % 16, ``quantize_mxfp4_dual`` needs its input's last
        dimension % 32 (K and N), and an odd 128-block count leaves scale blocks
        unbacked.
        """
        module = _mxfp4_module()
        block = module.MXFP4_PADDING_ALIGN_SIZE

        for dim in range(1, 4097):
            m, k, n = module._aligned_gemm_dims(dim, dim, dim)

            for aligned in (m, k, n):
                assert aligned >= dim, dim
                assert aligned % 16 == 0, dim
                assert module._cdiv(aligned, block) % 2 == 0, dim
            assert k % 32 == 0 and n % 32 == 0, dim

    def test_each_gemm_axis_is_aligned_independently(self):
        """M, K and N are each the reduction axis of one of the three GEMMs."""
        module = _mxfp4_module()

        # M offends, K and N do not.
        assert module._aligned_gemm_dims(128, 256, 512) == (256, 256, 512)
        # Nothing offends.
        assert module._aligned_gemm_dims(256, 1536, 8960) == (256, 1536, 8960)
        # All three offend.
        assert module._aligned_gemm_dims(128, 384, 100) == (256, 512, 256)
        # K and N miss the MX block; the same size on M is fine.
        assert module._aligned_gemm_dims(240, 240, 1520) == (240, 256, 1536)
        # WAN at micro-batch 10: 109,200 tokens is a multiple of 16 but not of 32.
        assert module._aligned_gemm_dims(109200, 1536, 8960) == (109200, 1536, 8960)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_pad2d_is_identity_at_the_requested_size(self):
        """The usual case must not copy, so identity is returned by object."""
        module = _mxfp4_module()

        tensor = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")

        assert module._pad2d(tensor, 256, 512) is tensor

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_pad2d_appends_zeros_and_preserves_the_original_block(self):
        module = _mxfp4_module()

        tensor = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        padded = module._pad2d(tensor, 256, 256)

        assert padded.shape == (256, 256)
        assert torch.equal(padded[:128], tensor)
        assert not padded[128:].any()


class TestMXFP4UnpaddedShape(PrimusUT):
    """Cross-validation at a shape that pads nothing.

    Every other numeric test in this file runs at 128 rows, which the
    alignment rule pads to 256, so without this the unpadded fast path is
    never exercised against the reference at all.
    """

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @requires_mxfp4
    def test_forward_matches_reference_without_padding(self):
        from primus_turbo.pytorch.core.low_precision import Float4QuantConfig
        from primus_turbo.pytorch.ops.gemm_fp4 import FP4GemmMXFunction

        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _aligned_gemm_dims,
            _enable_preshuffle,
        )

        # Guard the premise: this shape must reach the GEMM unpadded.
        assert _aligned_gemm_dims(256, 256, 512) == (256, 256, 512)

        torch.manual_seed(42)
        x = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
        preshuffle = _enable_preshuffle()

        our_output = MXFP4LinearFunction.apply(x, w, preshuffle, False, None, 0, 0, False)[0]

        config = Float4QuantConfig(use_preshuffle=preshuffle)
        ref_output = FP4GemmMXFunction.apply(
            x.clone(),
            w.clone(),
            None,
            None,
            False,
            True,
            x.dtype,
            config,
        )

        assert torch.equal(our_output, ref_output), (
            f"Forward outputs differ. Max abs diff: " f"{(our_output - ref_output).abs().max().item():.6e}"
        )

    @requires_mxfp4
    def test_padded_shape_returns_unpadded_output(self):
        """A padded M must be sliced back off before the result is returned."""
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4LinearFunction,
            _aligned_gemm_dims,
            _enable_preshuffle,
        )

        # Guard the premise: this shape must be padded on M.
        assert _aligned_gemm_dims(128, 256, 512)[0] == 256

        torch.manual_seed(42)
        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")

        output = MXFP4LinearFunction.apply(x, w, _enable_preshuffle(), False, None, 0, 0, False)[0]

        assert output.shape == (128, 512)
        assert torch.isfinite(output.float()).all()


def _mxfp4_step(x, w, m=None, n=None):
    """One forward and backward through MXFP4LinearFunction (no SR, so deterministic).

    The loss covers only the leading ``[m, n]`` block of the output, so a
    zero-padded reference gets exactly the zero gradient padding the Function
    applies internally.
    """
    from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
        MXFP4LinearFunction,
        _enable_preshuffle,
    )

    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    out = MXFP4LinearFunction.apply(x, w, _enable_preshuffle(), False, None, 0, 0, False)[0]
    m, n = m or out.shape[0], n or out.shape[1]
    torch.manual_seed(7)
    grad = torch.randn(m, n, dtype=out.dtype, device=out.device)
    (out[:m, :n] * grad).sum().backward()
    return out.detach(), x.grad, w.grad


class TestMXFP4PaddedShapes:
    """Forward and backward at shapes the Function pads, against explicit padding.

    Zero padding is exact for the GEMMs, and the Function pads to exactly the
    sizes ``_aligned_gemm_dims`` reports, so running the unpadded operands must
    give bit for bit what the zero-padded operands give once sliced back. This
    covers the slices of the output and of both gradients, and, for K / N that
    are not a multiple of 32, that the quantizer accepts what it is handed.
    """

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @requires_mxfp4
    @pytest.mark.parametrize(
        "m,k,n",
        [
            (256, 240, 512),  # K % 32 == 16: padded to 256
            (256, 256, 1520),  # N % 32 == 16: padded to 1536
            (240, 256, 512),  # M % 32 == 16: not padded by the Function
            (200, 240, 1520),  # all three padded
        ],
    )
    def test_padded_step_matches_explicit_zero_padding(self, m, k, n):
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            _aligned_gemm_dims,
        )

        _, k_a, n_a = _aligned_gemm_dims(m, k, n)
        # M is padded here even where the Function leaves it alone, so the
        # unpadded M = 240 case is checked against zero rows too.
        m_a = -(-m // 256) * 256
        torch.manual_seed(42)
        x_pad = torch.zeros(m_a, k_a, dtype=torch.bfloat16, device="cuda")
        w_pad = torch.zeros(n_a, k_a, dtype=torch.bfloat16, device="cuda")
        x_pad[:m, :k] = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w_pad[:n, :k] = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

        out, x_grad, w_grad = _mxfp4_step(x_pad[:m, :k], w_pad[:n, :k])
        ref_out, ref_x_grad, ref_w_grad = _mxfp4_step(x_pad, w_pad, m=m, n=n)

        assert out.shape == (m, n) and x_grad.shape == (m, k) and w_grad.shape == (n, k)
        assert torch.equal(out, ref_out[:m, :n])
        assert torch.equal(x_grad, ref_x_grad[:m, :k])
        assert torch.equal(w_grad, ref_w_grad[:n, :k])

    @requires_mxfp4
    @pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
    def test_gradient_dtypes_follow_input_and_weight(self, input_dtype):
        """grad_input takes the input's dtype and grad_weight the weight's.

        The output and both GEMMs run at the bf16 parameter dtype; an fp32
        activation (as diffusion backbones feed) gets an fp32 gradient back.
        """
        torch.manual_seed(42)
        x = torch.randn(256, 256, dtype=input_dtype, device="cuda")
        w = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")

        out, x_grad, w_grad = _mxfp4_step(x, w)

        assert out.dtype == torch.bfloat16
        assert x_grad.dtype == input_dtype
        assert w_grad.dtype == torch.bfloat16


class TestMXFP4BF16Forward:
    """``mxfp4_forward_precision: bf16``: bf16 forward GEMM, MXFP4 dgrad and wgrad."""

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @staticmethod
    def _step(function, x, w, *args):
        x = x.detach().clone().requires_grad_(True)
        w = w.detach().clone().requires_grad_(True)
        out = function.apply(x, w, *args)
        out = out[0] if isinstance(out, tuple) else out
        torch.manual_seed(7)
        grad = torch.randn_like(out)
        out.backward(grad)
        return out.detach(), x.grad, w.grad, grad

    @requires_mxfp4
    @pytest.mark.parametrize("m,k,n", [(256, 256, 512), (200, 240, 1520)], ids=["unpadded", "padded"])
    def test_forward_is_the_bf16_linear_and_backward_is_mxfp4(self, m, k, n):
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4BackwardLinearFunction,
            MXFP4LinearFunction,
            _enable_preshuffle,
        )

        torch.manual_seed(42)
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        preshuffle = _enable_preshuffle()

        out, x_grad, w_grad, grad = self._step(MXFP4BackwardLinearFunction, x, w, preshuffle, False)
        _, _, pure_w_grad, _ = self._step(MXFP4LinearFunction, x, w, preshuffle, False, None, 0, 0, False)

        assert torch.equal(out, torch.nn.functional.linear(x, w))
        # wgrad's operands (colwise activation, colwise gradient) carry the
        # pure recipe's RHT flags, so it is the pure MXFP4 wgrad exactly.
        assert torch.equal(w_grad, pure_w_grad)
        # dgrad differs from the pure path only in RHT and the weight block
        # shape, so check it against the bf16 gradient: close, but quantized.
        bf16_x_grad = grad.float() @ w.float()
        snr_db = 10 * torch.log10((bf16_x_grad**2).mean() / ((x_grad.float() - bf16_x_grad) ** 2).mean())
        assert snr_db.item() > 10
        assert not torch.equal(x_grad, bf16_x_grad.to(x_grad.dtype))
        assert x_grad.shape == (m, k) and w_grad.shape == (n, k)

    @pytest.mark.parametrize(
        "forward,backward,match",
        [("bf16", "fp8", "needs mxfp4_backward_precision"), ("fp8", "mxfp4", "must be 'mxfp4' or 'bf16'")],
    )
    def test_unsupported_combinations_are_rejected(self, forward, backward, match):
        module = _mxfp4_module()
        config = SimpleNamespace(mxfp4_forward_precision=forward, mxfp4_backward_precision=backward)

        with pytest.raises(ValueError, match=match):
            module._forward_is_bf16(config)

    def test_default_is_the_mxfp4_forward(self):
        assert _mxfp4_module()._forward_is_bf16(SimpleNamespace()) is False

    @requires_mxfp4
    def test_linear_module_routes_to_the_bf16_forward(self, monkeypatch):
        from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
            MXFP4ColumnParallelLinear,
        )

        _set_linear_args(monkeypatch)
        config = _make_mxfp4_transformer_config()
        config.mxfp4_forward_precision = "bf16"
        linear = MXFP4ColumnParallelLinear(
            input_size=256,
            output_size=512,
            config=config,
            init_method=_init_method(),
            bias=True,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
        ).cuda()
        torch.manual_seed(42)
        x = torch.randn(256, 1, 256, dtype=torch.bfloat16, device="cuda")

        output, _ = linear(x)

        expected = torch.nn.functional.linear(x, linear.weight) + linear.bias
        assert torch.equal(output, expected)


# ---------------------------------------------------------------------------
# Without the AITER pin: canonical operands on the configured FP4 backend
# ---------------------------------------------------------------------------


class TestMXFP4LinearWithoutAiterPin(PrimusUT):
    """The MXFP4 linears build and train with any FP4 backend, not only with FP4:AITER.

    They used to raise in __init__ unless PRIMUS_TURBO_GEMM_BACKEND=FP4:AITER was set, which kept
    every other FP4 GEMM backend (FlyDSL, the tilescale kernel, hipBLASLt) off the MXFP4 local
    spec. Without the pin the preshuffle fast path is off and the operands are canonical.
    """

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state, monkeypatch):
        import megatron.training.global_vars as gvars

        dummy_args = SimpleNamespace(
            rank=0,
            world_size=1,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            global_batch_size=1,
            micro_batch_size=1,
            data_parallel_size=1,
            rampup_batch_size=None,
            decrease_batch_size_if_needed=False,
        )
        monkeypatch.setattr(gvars, "_GLOBAL_ARGS", dummy_args)
        if os.environ.get("PRIMUS_TURBO_GEMM_BACKEND", None) is not None:
            monkeypatch.delenv("PRIMUS_TURBO_GEMM_BACKEND", raising=False)
        monkeypatch.delenv("PRIMUS_TURBO_AUTO_TUNE", raising=False)
        from primus_turbo.pytorch.core.backend import GlobalBackendManager

        monkeypatch.setattr(GlobalBackendManager, "_gemm_backend", {})
        monkeypatch.setattr(GlobalBackendManager, "_auto_tune", False)
        _drop_turbo_env_cache()
        yield
        monkeypatch.undo()
        _drop_turbo_env_cache()

    # name -> (layer, m, k, n, config overrides). The padded shapes have a K that is no multiple of
    # 128 and an M that fills no tile (M=200 against 128/256-row tiles).
    _CASES = {
        "column": ("column", 256, 512, 512, {}),
        "row": ("row", 256, 512, 512, {}),
        "column_fp8_backward": ("column", 256, 512, 512, {"mxfp4_backward_precision": "fp8"}),
        "row_fp8_backward": ("row", 256, 512, 512, {"mxfp4_backward_precision": "fp8"}),
        "column_bf16_forward": ("column", 256, 512, 512, {"mxfp4_forward_precision": "bf16"}),
        "row_bf16_forward": ("row", 256, 512, 512, {"mxfp4_forward_precision": "bf16"}),
        "column_padded": ("column", 200, 352, 384, {}),
        "row_padded": ("row", 200, 352, 384, {}),
    }

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    @requires_mxfp4
    def test_builds_and_trains(self):
        # PrimusUT is a unittest.TestCase: no pytest parametrization, so the cases and backends run in
        # turn, and every failure is collected so one failing case does not hide the others.
        failures = []
        for name, (layer, m, k, n, overrides) in self._CASES.items():
            try:
                self._check_case(layer, m, k, n, overrides)
            except Exception as e:  # noqa: BLE001 - report every case
                failures.append(f"{name}: {type(e).__name__}: {e}")
        assert not failures, "\n".join(failures)

    def _check_case(self, layer, m, k, n, overrides):
        ref, weight = self._builds_and_trains(None, layer, m, k, n, overrides)
        outs = {
            backend: self._builds_and_trains(backend, layer, m, k, n, overrides, weight)[0]
            for backend in ("FLYDSL", "HIPBLASLT")
        }
        # Same input, same weight, same canonical operands: the backends differ only in the GEMM,
        # so they agree far more closely than MXFP4 agrees with the bf16 product.
        ref = ref.float()
        for backend, out in outs.items():
            rel = (out.float() - ref).norm() / ref.norm()
            assert rel < 0.02, f"MXFP4 forward on {backend} differs from the default backend by {rel:.4f}"

    def _builds_and_trains(self, backend, layer, m, k, n, overrides, weight=None):
        from primus_turbo.pytorch.core.backend import (
            BackendType,
            GlobalBackendManager,
            PrecisionType,
        )

        from primus.backends.megatron.core.extensions import (
            primus_turbo_mxfp4_local as mod,
        )

        # set_gemm_backend keeps its value, so clear the table before every run: otherwise a pin
        # from an earlier run leaks into the next "default backend" run. (The fixture's
        # monkeypatch.undo restores the original table.)
        GlobalBackendManager._gemm_backend = {}
        if backend is not None:
            GlobalBackendManager.set_gemm_backend(BackendType[backend], PrecisionType.FP4)
        else:
            assert PrecisionType.FP4 not in (GlobalBackendManager._gemm_backend or {}), "FP4 pin active"
            choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
            assert getattr(choice, "backend", choice) is None, f"default run is pinned to {choice}"
        config = _make_mxfp4_transformer_config()
        for key, value in overrides.items():
            setattr(config, key, value)
        common = dict(
            input_size=k,
            output_size=n,
            config=config,
            init_method=_init_method(),
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        )
        if layer == "column":
            linear = mod.MXFP4ColumnParallelLinear(gather_output=False, **common).cuda()
        else:
            linear = mod.MXFP4RowParallelLinear(input_is_parallel=True, **common).cuda()
        assert linear._preshuffle is False
        if weight is not None:  # Megatron's init draws from its own RNG tracker: share the first weight
            with torch.no_grad():
                linear.weight.copy_(weight)

        torch.manual_seed(0)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out, _ = linear(x)
        assert out.shape == (m, n)
        ref = x.detach().float() @ linear.weight.detach().float().t()
        rel = (out.float() - ref).norm() / ref.norm()
        limit = 0.01 if overrides.get("mxfp4_forward_precision") == "bf16" else 0.25
        assert rel < limit, f"forward off by {rel:.3f} (relative) on backend {backend}"
        out.float().pow(2).sum().backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        assert torch.isfinite(linear.weight.grad).all() and linear.weight.grad.abs().sum() > 0
        return out.detach(), linear.weight.detach().clone()


def _drop_turbo_env_cache():
    """A Primus-Turbo with ``primus_turbo.common.envs`` caches each variable at its first read; drop the
    two backend variables so an earlier cached value (e.g. ``FP4:AITER``) does not leak into these tests
    (older Primus-Turbo reads ``os.environ`` each time)."""
    try:
        from primus_turbo.common import envs
    except ImportError:
        return
    envs.reset_cache("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE")


# ---------------------------------------------------------------------------
# _enable_preshuffle() against the installed Primus-Turbo's own env parsing
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="importing primus_turbo needs a GPU")
@pytest.mark.parametrize(
    "env, auto_tune, expected",
    [
        ("FP4:AITER", None, True),
        ("aiter", None, True),
        ("FP4:AITER", "1", False),
        ("FP4:HIPBLASLT", None, False),
        ("FP4:AUTOTUNE", None, False),
        (None, None, False),
    ],
)
def test_enable_preshuffle_reads_env(monkeypatch, env, auto_tune, expected):
    """The AITER pin (and only it, with autotune off) turns the preshuffle fast path on."""
    from primus_turbo.pytorch.core.backend import GlobalBackendManager

    from primus.backends.megatron.core.extensions.primus_turbo_mxfp4_local import (
        _enable_preshuffle,
    )

    monkeypatch.setattr(GlobalBackendManager, "_gemm_backend", None)
    monkeypatch.setattr(GlobalBackendManager, "_auto_tune", None)
    for key, value in (("PRIMUS_TURBO_GEMM_BACKEND", env), ("PRIMUS_TURBO_AUTO_TUNE", auto_tune)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    _drop_turbo_env_cache()
    try:
        assert _enable_preshuffle() is expected
    finally:
        monkeypatch.undo()
        _drop_turbo_env_cache()


# ---------------------------------------------------------------------------
# The preshuffle-off note: a warning, once, only for mxfp4 without preshuffle
# ---------------------------------------------------------------------------


def test_preshuffle_off_note_warns_once_only_for_mxfp4_without_preshuffle(monkeypatch):
    from primus.backends.megatron.core.extensions import primus_turbo_mxfp4_local as mod
    from primus.core.utils import module_utils

    calls = []
    monkeypatch.setattr(module_utils, "warning_rank_0", lambda msg, *a, **k: calls.append(msg))
    monkeypatch.setattr(mod, "_PRESHUFFLE_OFF_LOGGED", False)

    mod._note_preshuffle_off(SimpleNamespace(fp4="mxfp4"), True)
    mod._note_preshuffle_off(SimpleNamespace(fp4="e2m1"), False)
    mod._note_preshuffle_off(SimpleNamespace(), False)
    assert calls == []

    mod._note_preshuffle_off(SimpleNamespace(fp4="mxfp4"), False)
    mod._note_preshuffle_off(SimpleNamespace(fp4="mxfp4"), False)
    assert len(calls) == 1
    assert "preshuffle fast path is off" in calls[0]


def test_preshuffle_off_note_names_the_backend_in_use(monkeypatch):
    from primus.backends.megatron.core.extensions import primus_turbo_mxfp4_local as mod
    from primus.core.utils import module_utils

    calls = []
    monkeypatch.setattr(module_utils, "warning_rank_0", lambda msg, *a, **k: calls.append(msg))
    monkeypatch.setattr(mod, "_PRESHUFFLE_OFF_LOGGED", False)
    monkeypatch.setattr(
        mod.GlobalBackendManager,
        "get_gemm_backend",
        staticmethod(lambda precision: SimpleNamespace(backend=SimpleNamespace(name="HIPBLASLT"))),
    )

    mod._note_preshuffle_off(SimpleNamespace(fp4="mxfp4"), False)
    assert len(calls) == 1
    assert "HIPBLASLT" in calls[0]


def _label_warning(monkeypatch, choice, global_auto_tune=False):
    from primus.backends.megatron.core.extensions import primus_turbo_mxfp4_local as mod
    from primus.core.utils import module_utils

    calls = []
    monkeypatch.setattr(module_utils, "warning_rank_0", lambda msg, *a, **k: calls.append(msg))
    monkeypatch.setattr(mod, "_PRESHUFFLE_OFF_LOGGED", False)
    monkeypatch.setattr(mod.GlobalBackendManager, "get_gemm_backend", staticmethod(lambda p: choice))
    monkeypatch.setattr(mod.GlobalBackendManager, "auto_tune_enabled", staticmethod(lambda: global_auto_tune))
    mod._note_preshuffle_off(SimpleNamespace(fp4="mxfp4"), False)
    assert len(calls) == 1
    return calls[0]


def test_preshuffle_off_note_names_default_backend_without_pin(monkeypatch):
    msg = _label_warning(monkeypatch, None)
    assert "HIPBLASLT" in msg
    assert "no FP4 pin" in msg


def test_preshuffle_off_note_says_autotuned(monkeypatch):
    # Per-op FP4:AUTOTUNE gives BackendChoice(backend=None, auto_tune=True).
    msg = _label_warning(monkeypatch, SimpleNamespace(backend=None, auto_tune=True))
    assert "autotuned" in msg
    assert "HIPBLASLT" not in msg
    # Global PRIMUS_TURBO_AUTO_TUNE=1 with no pin at all.
    msg = _label_warning(monkeypatch, None, global_auto_tune=True)
    assert "autotuned" in msg
