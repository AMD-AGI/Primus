###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Regression tests for ``grad_buffer_ownership_patches``.

Covers the pure, megatron-independent helpers that decide which slices of a
``_ParamAndGradBuffer.grad_data`` may skip zeroing (``_owned_slices``,
``_reset_complement``) and the registration gate (``_is_enabled``). These run
on plain CPU tensors and fake ``SimpleNamespace`` buffers/params -- no GPU and
no live Megatron classes required.

The monkey-patched ``zero_grad_buffer`` / ``_ParamAndGradBuffer.reset``
wrappers themselves are intentionally out of scope here: they are closures
built inside ``patch_grad_buffer_ownership()``, which patches real Megatron
classes, so exercising them needs an actual (or end-to-end) Megatron
environment rather than a unit test.
"""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.core.fusions import grad_first_write
from primus.backends.megatron.patches.turbo import grad_buffer_ownership_patches as gbo

grad_ownership = pytest.importorskip(
    "primus_turbo.pytorch.core.grad_ownership",
    reason="Primus-Turbo is an optional dependency",
)


def _reset():
    gbo._state = {"owned": frozenset(), "seen": set(), "logged": False}
    gbo._POISON = False
    grad_ownership._written = set()
    grad_ownership._skipped = set()
    grad_ownership._previous = frozenset()
    grad_ownership._ever_recorded = False
    grad_ownership._first_write = set()
    grad_ownership._previous_first_write = frozenset()
    grad_ownership._step_begun = False
    grad_ownership._held = {}
    grad_ownership._writes_per_step = 1
    grad_first_write._ownership = None
    grad_first_write.start_step()


@pytest.fixture(autouse=True)
def _clean_state():
    """Reset both this module's and grad_ownership's module-level state
    around every test."""
    _reset()
    yield
    _reset()


# Producers that replace main_grad on the first write of a step only (several microbatches).
needs_first_write = pytest.mark.skipif(
    not hasattr(grad_ownership, "first_write_slices"),
    reason="this Primus-Turbo has no first-write producers",
)


# Producers that run several microbatches' wgrads as one (PRIMUS_TURBO_WGRAD_ACCUM_MERGE).
needs_merged_writes = pytest.mark.skipif(
    not hasattr(grad_ownership, "merge_writes"),
    reason="this Primus-Turbo has no merged wgrad",
)


def _slice_of(tensor: torch.Tensor):
    return (tensor.data_ptr(), tensor.numel(), tensor.dtype)


class _FakeParam:
    """A hashable (identity-based, like ``nn.Parameter``) stand-in for a
    ``param_index_map`` key. ``types.SimpleNamespace`` is *not* usable here:
    it defines value-based ``__eq__`` without ``__hash__``, which makes
    instances unhashable and breaks use as a dict key."""

    def __init__(self, main_grad):
        self.main_grad = main_grad


def _fake_param(main_grad):
    return _FakeParam(main_grad)


class TestOwnedSlices:
    def test_returns_nothing_when_owned_set_is_empty(self):
        grad = torch.zeros(30, dtype=torch.float32)
        param = _fake_param(grad[10:20])
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})

        assert gbo._owned_slices(buffer) == []

    def test_matches_a_slice_by_exact_address_dtype_and_numel(self):
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad = grad[10:20]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert gbo._owned_slices(buffer) == [(10, 20, _slice_of(main_grad))]

    def test_excludes_a_param_whose_key_is_not_in_the_owned_set(self):
        """A param may match address/dtype/numel exactly, but if its
        (data_ptr, numel) key was never recorded as a beta=0 write, it must
        not be treated as owned."""
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad = grad[10:20]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({(0xDEAD, 10, torch.float32)})  # unrelated key

        assert gbo._owned_slices(buffer) == []

    def test_excludes_dtype_mismatch(self):
        grad = torch.zeros(30, dtype=torch.float32)
        # main_grad lives elsewhere and merely has the same numel; dtype differs.
        main_grad = torch.zeros(10, dtype=torch.bfloat16)
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert gbo._owned_slices(buffer) == []

    def test_dtype_is_part_of_the_exact_ownership_key(self):
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad = grad[10:20]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({(main_grad.data_ptr(), main_grad.numel(), torch.int32)})

        assert gbo._owned_slices(buffer) == []

    def test_excludes_numel_mismatch(self):
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad = grad[10:15]  # 5 elements, but the index map claims [10, 20) = 10
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert gbo._owned_slices(buffer) == []

    def test_excludes_non_contiguous_main_grad(self):
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad = grad[0:20:2]  # 10 elements, starts at offset 0, but strided
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (0, 10, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert not main_grad.is_contiguous()
        assert gbo._owned_slices(buffer) == []

    def test_excludes_address_mismatch_against_the_index_maps_claimed_start(self):
        """``main_grad`` is a real, contiguous, correctly-sized, correctly-typed
        view into the buffer -- just not at the offset the index map claims for
        this param. Must not be honoured."""
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad = grad[5:15]  # real slice of the buffer, but not at claimed [10, 20)
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert gbo._owned_slices(buffer) == []

    def test_raises_on_overlapping_owned_slices(self):
        grad = torch.zeros(30, dtype=torch.float32)
        main_grad_a = grad[0:10]
        main_grad_b = grad[5:15]
        param_a = _fake_param(main_grad_a)
        param_b = _fake_param(main_grad_b)
        buffer = SimpleNamespace(
            grad_data=grad,
            param_index_map={param_a: (0, 10, 0), param_b: (5, 15, 0)},
        )
        gbo._state["owned"] = frozenset({_slice_of(main_grad_a), _slice_of(main_grad_b)})

        with pytest.raises(RuntimeError, match="overlapping"):
            gbo._owned_slices(buffer)


class TestResetComplement:
    def test_declines_and_returns_false_when_nothing_is_owned(self):
        grad = torch.full((30,), 7.0, dtype=torch.float32)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={})

        assert gbo._reset_complement(buffer) is False
        # Declining must not have touched the buffer at all.
        assert torch.equal(grad, torch.full((30,), 7.0, dtype=torch.float32))

    def test_zeroes_the_complement_and_leaves_owned_slices_untouched(self):
        grad = torch.full((30,), 7.0, dtype=torch.float32)
        main_grad = grad[10:20]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (10, 20, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert gbo._reset_complement(buffer) is True

        assert torch.equal(grad[0:10], torch.zeros(10))
        assert torch.equal(grad[10:20], torch.full((10,), 7.0))  # owned: untouched
        assert torch.equal(grad[20:30], torch.zeros(10))

    def test_zeroes_only_the_tail_when_the_owned_slice_starts_at_zero(self):
        """Sanity check for the tail branch: when the owned slice already
        starts at offset 0, only the trailing complement should be zeroed."""
        grad = torch.full((10,), 3.0, dtype=torch.float32)
        main_grad = grad[0:4]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (0, 4, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        gbo._reset_complement(buffer)

        assert torch.equal(grad[0:4], torch.full((4,), 3.0))
        assert torch.equal(grad[4:10], torch.zeros(6))

    def test_clears_extra_main_grads_when_optimized_reset_skips_owned_slice(self):
        grad = torch.full((10,), 3.0, dtype=torch.float32)
        main_grad = grad[0:4]
        extra_grad = torch.full((4,), 9.0, dtype=torch.float32)
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(
            grad_data=grad,
            param_index_map={param: (0, 4, 0)},
            extra_main_grads=[extra_grad],
        )
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        assert gbo._reset_complement(buffer) is True

        assert torch.equal(main_grad, torch.full((4,), 3.0))
        assert torch.equal(extra_grad, torch.zeros(4))

    def test_records_skipped_slices_with_grad_ownership(self):
        grad = torch.zeros(20, dtype=torch.float32)
        main_grad = grad[0:10]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (0, 10, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        gbo._reset_complement(buffer)

        assert _slice_of(main_grad) in grad_ownership._skipped
        # ... and with the Primus-side writers that only add: they clear such a slice first
        assert grad_first_write._left == {_slice_of(main_grad)}

    def test_poison_mode_fills_owned_slices_with_nan_instead_of_preserving_them(self):
        gbo._POISON = True
        grad = torch.full((20,), 7.0, dtype=torch.float32)
        main_grad = grad[0:10]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (0, 10, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        gbo._reset_complement(buffer)

        assert torch.isnan(grad[0:10]).all(), "poison mode must overwrite the skipped region with NaN"
        assert torch.equal(grad[10:20], torch.zeros(10)), "the real complement clear must be unaffected"

    def test_begin_step_discards_an_uncommunicated_warmup_cleanup(self):
        """An extra zero after synthetic warmup may skip from the warmup log,
        then rotate again before any backward or collective. The next rotation
        must abandon that unconsumed reset instead of leaking it into training.

        Missing producers are still rejected by the pre-collective validation
        tests below, before stale gradients can be communicated.
        """
        grad = torch.zeros(20, dtype=torch.float32)
        main_grad = grad[0:10]
        param = _fake_param(main_grad)
        buffer = SimpleNamespace(grad_data=grad, param_index_map={param: (0, 10, 0)})
        gbo._state["owned"] = frozenset({_slice_of(main_grad)})

        gbo._reset_complement(buffer)  # predicts + skips zeroing main_grad's slice

        assert grad_ownership.begin_step() == frozenset()
        assert grad_ownership._skipped == set()


class TestPreCollectiveValidation:
    def test_rejects_bucket_group_before_reducing_a_stale_skipped_slice(self):
        main_grad = torch.empty(8)
        param = _fake_param(main_grad)
        bucket_group = SimpleNamespace(buckets=[SimpleNamespace(params_list=[param])])
        grad_ownership.note_skipped([_slice_of(main_grad)])

        with pytest.raises(RuntimeError, match="left unzeroed"):
            gbo._validate_bucket_group_overwrites(bucket_group, grad_ownership)

    def test_accepts_bucket_group_after_current_iteration_overwrite(self):
        main_grad = torch.empty(8)
        param = _fake_param(main_grad)
        bucket_group = SimpleNamespace(buckets=[SimpleNamespace(params={param})])
        grad_ownership.note_skipped([_slice_of(main_grad)])
        grad_ownership.record_overwrite(main_grad)

        gbo._validate_bucket_group_overwrites(bucket_group, grad_ownership)

    @needs_merged_writes
    def test_runs_the_writes_held_for_this_bucket_group_only(self):
        mine, other, ran = torch.empty(8), torch.empty(8), []
        bucket_group = SimpleNamespace(buckets=[SimpleNamespace(params_list=[_fake_param(mine)])])
        gbo._rotate_ownership(grad_ownership, discard=False, writes_per_step=2)
        for main_grad in (mine, other):
            held = grad_ownership.merge_writes(main_grad, ("mb0",), lambda g, due: ran.append((g, due)), 2)
            assert held is None  # held back for the second microbatch

        gbo._flush_held_writes(bucket_group, grad_ownership)

        assert ran == [(mine, [("mb0",)])]
        # the other slice's write still merges with its second microbatch
        assert grad_ownership.merge_writes(other, ("mb1",), None, 2) == [("mb0",), ("mb1",)]

    def test_flush_is_a_no_op_for_a_turbo_without_merged_writes(self):
        bucket_group = SimpleNamespace(buckets=[SimpleNamespace(params_list=[_fake_param(torch.empty(8))])])

        gbo._flush_held_writes(bucket_group, SimpleNamespace())


class TestIsEnabled:
    def test_disabled_short_circuits_before_reading_args(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", True)
        monkeypatch.setattr(gbo, "get_args", lambda ctx: pytest.fail("must not read args when disabled"))

        assert gbo._is_enabled(ctx=None) is False

    def test_false_when_gradient_accumulation_fusion_is_off(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        monkeypatch.setattr(
            gbo,
            "get_args",
            lambda ctx: SimpleNamespace(gradient_accumulation_fusion=False),
        )
        monkeypatch.setattr(
            gbo,
            "is_primus_turbo_can_patch",
            lambda ctx: pytest.fail("must short-circuit before this"),
        )

        assert gbo._is_enabled(ctx=None) is False

    @pytest.mark.parametrize("graph_flag", ["enable_cuda_graph", "external_cuda_graph"])
    def test_false_for_cuda_graph_configuration(self, monkeypatch, graph_flag):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(gradient_accumulation_fusion=True)
        setattr(args, graph_flag, True)
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(
            gbo,
            "is_primus_turbo_can_patch",
            lambda ctx: pytest.fail("must short-circuit before Turbo patch check"),
        )

        assert gbo._is_enabled(ctx=None) is False

    @pytest.mark.parametrize("graph_impl", ["local", "transformer_engine"])
    @pytest.mark.parametrize("config_attr", [None, "model_cfg", "model_config", "model"])
    def test_false_for_model_level_cuda_graph_implementation(self, monkeypatch, graph_impl, config_attr):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(gradient_accumulation_fusion=True)
        if config_attr is None:
            args.cuda_graph_impl = graph_impl
        else:
            setattr(args, config_attr, SimpleNamespace(cuda_graph_impl=graph_impl))
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(
            gbo,
            "is_primus_turbo_can_patch",
            lambda ctx: pytest.fail("must short-circuit before Turbo patch check"),
        )

        assert gbo._is_enabled(ctx=None) is False

    @pytest.mark.parametrize("graph_impl", [None, "", "none", False])
    def test_disabled_cuda_graph_implementation_does_not_block_patch(self, monkeypatch, graph_impl):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(
            gradient_accumulation_fusion=True,
            model_cfg=SimpleNamespace(cuda_graph_impl=graph_impl),
        )
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)

        assert gbo._is_enabled(ctx=None) is True

    def test_false_when_turbo_cannot_patch(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        monkeypatch.setattr(
            gbo,
            "get_args",
            lambda ctx: SimpleNamespace(gradient_accumulation_fusion=True),
        )
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: False)

        assert gbo._is_enabled(ctx=None) is False

    def test_true_when_all_conditions_hold(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        monkeypatch.setattr(
            gbo,
            "get_args",
            lambda ctx: SimpleNamespace(gradient_accumulation_fusion=True),
        )
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)

        assert gbo._is_enabled(ctx=None) is True

    @pytest.mark.parametrize(
        "switch", ["turbo_grouped_gemm_wgrad_accum_fusion", "turbo_gemm_wgrad_accum_fusion"]
    )
    def test_true_with_only_a_turbo_wgrad_accum_fusion_switch(self, monkeypatch, switch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(gradient_accumulation_fusion=False, **{switch: True})
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)

        assert gbo._is_enabled(ctx=None) is True

    def test_true_with_only_the_grouped_first_write_pass(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(grad_accum_group=2, grad_accum_first_write=True)
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)

        assert gbo._is_enabled(ctx=None) is True
        args.grad_accum_group = 0  # no grouped pass: nothing records a claim
        assert gbo._is_enabled(ctx=None) is False
        args.grad_accum_group, args.grad_accum_first_write = 2, False  # a grouped pass that only adds
        assert gbo._is_enabled(ctx=None) is False


class TestIsEnabledMXFP6FusedWgrad:
    """``mxfp6_fused_wgrad_accum`` is a second fused-wgrad producer the patch may trust."""

    def test_true_with_mxfp6_fused_wgrad_and_no_megatron_fusion(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        monkeypatch.setattr(
            gbo,
            "get_args",
            lambda ctx: SimpleNamespace(gradient_accumulation_fusion=False, mxfp6_fused_wgrad_accum=True),
        )
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)

        assert gbo._is_enabled(ctx=None) is True

    def test_false_when_neither_fused_wgrad_path_is_on(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        monkeypatch.setattr(
            gbo,
            "get_args",
            lambda ctx: SimpleNamespace(gradient_accumulation_fusion=False, mxfp6_fused_wgrad_accum=False),
        )
        monkeypatch.setattr(
            gbo, "is_primus_turbo_can_patch", lambda ctx: pytest.fail("must short-circuit before this")
        )

        assert gbo._is_enabled(ctx=None) is False

    def test_cuda_graphs_still_block_the_mxfp6_path(self, monkeypatch):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(
            gradient_accumulation_fusion=False, mxfp6_fused_wgrad_accum=True, enable_cuda_graph=True
        )
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(
            gbo, "is_primus_turbo_can_patch", lambda ctx: pytest.fail("must short-circuit before this")
        )

        assert gbo._is_enabled(ctx=None) is False


# The args that switch a fused-wgrad producer on, next to the grouped hook's (``grad_accum_group``,
# ``grad_accum_first_write``): an MXFP6 local-spec linear, and the AdaLN modulation linear, which stores beta=0
# (and records the slice) only on Turbo's AdaLN GEMM and adds into main_grad on torch.
_MXFP6_LINEAR = {"mxfp6_fused_wgrad_accum": True}
_ADALN_ON_TURBO = {"adaln_wgrad_main_grad": True, "adaln_gemm_backend": "turbo"}
_ADALN_ON_TORCH = {"adaln_wgrad_main_grad": True, "adaln_gemm_backend": "hipblaslt"}
_ADALN_BACKEND_ONLY = {"adaln_wgrad_main_grad": False, "adaln_gemm_backend": "turbo"}

# (grad_accum_group, grad_accum_first_write) -> whether the grouped hook alone records a claim
_GROUPED_MODES = {
    "no grouped pass": ({}, False),
    "group, the pass only adds": ({"grad_accum_group": 2, "grad_accum_first_write": False}, False),
    "group and first write": ({"grad_accum_group": 2, "grad_accum_first_write": True}, True),
    "first write without a group": ({"grad_accum_group": 0, "grad_accum_first_write": True}, False),
    "a group of one, first write": ({"grad_accum_group": 1, "grad_accum_first_write": True}, False),
}


class TestIsEnabledAdaLNWithGroupedAccum:
    """The AdaLN modulation linear's fused wgrad beside the grouped hook's ``grad_accum_group`` /
    ``grad_accum_first_write``: it is trusted as an MXFP6 linear is, in every grouped mode, and only on Turbo's
    AdaLN GEMM. Without a producer of its own, only the grouped first-write pass enables the patch."""

    @staticmethod
    def _enabled(monkeypatch, **args):
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(gradient_accumulation_fusion=False, **args)
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(gbo, "is_primus_turbo_can_patch", lambda ctx: True)
        return gbo._is_enabled(ctx=None)

    @pytest.mark.parametrize("mode", _GROUPED_MODES)
    @pytest.mark.parametrize(
        "producer", [_MXFP6_LINEAR, _ADALN_ON_TURBO], ids=["mxfp6_linear", "adaln_on_turbo"]
    )
    def test_a_fused_wgrad_producer_enables_the_patch_in_every_grouped_mode(
        self, monkeypatch, producer, mode
    ):
        grouped, _records_a_claim = _GROUPED_MODES[mode]

        assert self._enabled(monkeypatch, **producer, **grouped) is True

    @pytest.mark.parametrize("mode", _GROUPED_MODES)
    @pytest.mark.parametrize(
        "no_producer",
        [{}, _ADALN_ON_TORCH, _ADALN_BACKEND_ONLY, {"mxfp6_fused_wgrad_accum": False}],
        ids=["keys_unset", "adaln_on_torch", "adaln_backend_only", "mxfp6_off"],
    )
    def test_without_a_producer_only_the_grouped_first_write_pass_enables_it(
        self, monkeypatch, no_producer, mode
    ):
        grouped, records_a_claim = _GROUPED_MODES[mode]

        assert self._enabled(monkeypatch, **no_producer, **grouped) is records_a_claim

    @pytest.mark.parametrize("mode", _GROUPED_MODES)
    @pytest.mark.parametrize(
        "producer", [_MXFP6_LINEAR, _ADALN_ON_TURBO], ids=["mxfp6_linear", "adaln_on_turbo"]
    )
    def test_cuda_graphs_still_block_a_producer_in_every_grouped_mode(self, monkeypatch, producer, mode):
        grouped, _records_a_claim = _GROUPED_MODES[mode]
        monkeypatch.setattr(gbo, "_DISABLED", False)
        args = SimpleNamespace(
            gradient_accumulation_fusion=False, enable_cuda_graph=True, **producer, **grouped
        )
        monkeypatch.setattr(gbo, "get_args", lambda ctx: args)
        monkeypatch.setattr(
            gbo, "is_primus_turbo_can_patch", lambda ctx: pytest.fail("must short-circuit before this")
        )

        assert gbo._is_enabled(ctx=None) is False


class TestOwnershipRotation:
    def test_pipeline_warmup_writes_are_discarded_before_iteration_zero(self):
        warmup_grad = torch.empty(8)
        grad_ownership.record_overwrite(warmup_grad)

        assert gbo._rotate_ownership(grad_ownership, discard=True) == frozenset()
        # The discard also empties the producer's current log, so the first
        # real iteration cannot inherit the synthetic warmup claim.
        assert gbo._rotate_ownership(grad_ownership, discard=False) == frozenset()

    def test_real_iteration_rotation_preserves_completed_overwrites(self):
        grad = torch.empty(8)
        grad_ownership.record_overwrite(grad)

        assert gbo._rotate_ownership(grad_ownership, discard=False) == frozenset({_slice_of(grad)})

    @needs_first_write
    def test_discard_keeps_first_write_slices_when_asked(self):
        every_write, first_write = torch.empty(8), torch.empty(8)
        grad_ownership.record_overwrite(every_write)
        grad_ownership.record_overwrite(first_write, first_write=True)

        owned = gbo._rotate_ownership(grad_ownership, discard=True, keep_first_write=True)

        assert owned == frozenset({_slice_of(first_write)})

    @needs_first_write
    def test_discard_drops_first_write_slices_unless_asked(self):
        grad = torch.empty(8)
        grad_ownership.record_overwrite(grad, first_write=True)

        assert gbo._rotate_ownership(grad_ownership, discard=True) == frozenset()

    def test_discard_drops_everything_from_a_turbo_without_first_write_slices(self):
        older_turbo = SimpleNamespace(begin_step=lambda: frozenset({(4096, 8, torch.float32)}))

        assert gbo._rotate_ownership(older_turbo, discard=True, keep_first_write=True) == frozenset()

    def test_announces_the_microbatch_count_only_to_a_turbo_that_merges_writes(self):
        calls = []
        merging = SimpleNamespace(begin_step=lambda **kw: calls.append(kw) or frozenset(), merge_writes=None)
        older_turbo = SimpleNamespace(begin_step=frozenset)  # takes no writes_per_step

        gbo._rotate_ownership(merging, discard=False, writes_per_step=2)
        gbo._rotate_ownership(merging, discard=False, writes_per_step=1)
        gbo._rotate_ownership(older_turbo, discard=False, writes_per_step=2)

        assert calls == [{"writes_per_step": 2}, {}]

    @needs_first_write
    def test_a_first_write_is_due_once_per_begun_step(self):
        grad = torch.empty(8)
        assert not grad_ownership.first_write_due(grad)  # no consumer has begun a step

        for _step in range(2):
            gbo._rotate_ownership(grad_ownership, discard=False)
            assert grad_ownership.first_write_due(grad)
            grad_ownership.record_overwrite(grad, first_write=True)
            assert not grad_ownership.first_write_due(grad)  # later microbatches accumulate


class TestCurrentStepEligibility:
    def test_discards_pipeline_warmup_without_reading_schedule(self, monkeypatch):
        monkeypatch.setattr(
            gbo,
            "_get_num_microbatches",
            lambda: pytest.fail("warmup must short-circuit before schedule lookup"),
        )

        assert gbo._discard_ownership_for_step(SimpleNamespace(curr_iteration=-1)) is True

    @pytest.mark.parametrize("num_microbatches", [0, 2, 8])
    def test_discards_previous_ownership_for_current_multi_microbatch_step(
        self, monkeypatch, num_microbatches
    ):
        monkeypatch.setattr(gbo, "_get_num_microbatches", lambda: num_microbatches)

        assert gbo._discard_ownership_for_step(SimpleNamespace(curr_iteration=3)) is True

    def test_accepts_previous_ownership_only_for_current_single_microbatch_step(self, monkeypatch):
        monkeypatch.setattr(gbo, "_get_num_microbatches", lambda: 1)

        assert gbo._discard_ownership_for_step(SimpleNamespace(curr_iteration=3)) is False

    def test_discards_when_current_schedule_cannot_be_established(self, monkeypatch):
        def unavailable():
            raise RuntimeError("calculator is not initialized")

        monkeypatch.setattr(gbo, "_get_num_microbatches", unavailable)

        assert gbo._discard_ownership_for_step(SimpleNamespace(curr_iteration=3)) is True
        assert gbo._writes_per_step(SimpleNamespace(curr_iteration=3)) == 1

    @pytest.mark.parametrize(
        "curr_iteration, num_microbatches, writes", [(3, 2, 2), (3, 8, 8), (3, 1, 1), (3, 0, 1), (-1, 2, 1)]
    )
    def test_writes_per_step_is_the_microbatch_count_of_a_real_iteration(
        self, monkeypatch, curr_iteration, num_microbatches, writes
    ):
        monkeypatch.setattr(gbo, "_get_num_microbatches", lambda: num_microbatches)

        assert gbo._writes_per_step(SimpleNamespace(curr_iteration=curr_iteration)) == writes


class TestFirstWriteSwitch:
    def test_stays_off_with_a_turbo_without_first_write_producers(self, monkeypatch):
        import primus_turbo.pytorch.core as core

        older_turbo = SimpleNamespace(begin_step=frozenset, record_overwrite=None)
        monkeypatch.setattr(core, "grad_ownership", older_turbo)

        assert grad_first_write.enable() is False
        assert not grad_first_write.enabled()

    @needs_first_write
    def test_turns_on_with_first_write_producers(self):
        assert grad_first_write.enable() is True
        assert grad_first_write.enabled()
