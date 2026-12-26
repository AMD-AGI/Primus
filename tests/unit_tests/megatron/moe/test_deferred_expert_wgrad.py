###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fused_grouped_gemm_delay_wgrad`` against today's fused grouped MLP, bit for bit.

Two ``PrimusGroupedMLP`` with the same weights and the same non-zero ``main_grad``, fused wgrad
accumulation on, run the same micro-batches: today's path (``backward``) and the deferred one
(the combined-1F1B ``mlp`` node's ``backward`` then ``backward_dw``, through the patch's own
wrappers). ``grad_x``, ``grad_probs`` and both weights' ``main_grad`` must be equal bitwise, the
wgrad must not have run when ``backward`` returns, and the DDP-style grad-ready hooks must fire
once per weight per micro-batch in today's order, after the wgrad.
"""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires a GPU (Primus-Turbo's fused grouped MLP)", allow_module_level=True)

from megatron.core.num_microbatches_calculator import (  # noqa: E402
    reconfigure_num_microbatches_calculator,
)
from megatron.training import global_vars  # noqa: E402
from primus_turbo.pytorch.core.utils import is_gfx950  # noqa: E402

import primus.backends.megatron.core.transformer.experts as experts_mod  # noqa: E402
from primus.backends.megatron.core.extensions.primus_turbo import (  # noqa: E402
    primus_turbo_fp8_autocast,
)
from primus.backends.megatron.patches.moe_patches import (  # noqa: E402
    deferred_expert_wgrad_patches as patch_mod,
)
from tests.unit_tests.megatron.moe.test_fused_grouped_gemm import (  # noqa: F401,E402
    TEGroupedMLPSubmodules,
    _build_config,
    _copy_weights,
    _make_args,
    _make_inputs,
    _quant_config,
    pg_collection,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the fused grouped MLP requires gfx950"
)

_GROUP_LENS = {"aligned": (256, 128, 384, 128), "ragged": (203, 77, 411, 41)}


def _build(config, pg_collection, monkeypatch, **extra):
    args = _make_args(fused=True)
    args.turbo_grouped_gemm_wgrad_accum_fusion = True
    for name, value in extra.items():
        setattr(args, name, value)
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    from primus.backends.megatron.core.extensions.primus_turbo import (
        PrimusTurboColumnParallelGroupedLinear,
        PrimusTurboRowParallelGroupedLinear,
    )

    submodules = TEGroupedMLPSubmodules(
        linear_fc1=PrimusTurboColumnParallelGroupedLinear,
        linear_fc2=PrimusTurboRowParallelGroupedLinear,
    )
    return experts_mod.PrimusGroupedMLP(4, config, submodules, pg_collection=pg_collection)


def _attach_main_grad_and_hooks(mlp, fired, deferral=None):
    """DDP's buffer (pre-filled, non-zero) and its grad-ready hook on each weight's AccumulateGrad."""
    keep = []
    for name, linear in (("fc1", mlp.linear_fc1), ("fc2", mlp.linear_fc2)):
        w = linear.weights
        g = torch.Generator(device="cuda").manual_seed(7 if name == "fc1" else 8)
        w.main_grad = torch.randn(w.shape, generator=g, device="cuda", dtype=torch.float32)
        w.grad_added_to_main_grad = False

        def hook(*unused, name=name, w=w):
            # Megatron's hook body: add unless already in main_grad, then drop param.grad.
            if w.grad is not None and not w.grad_added_to_main_grad:
                w.main_grad.add_(w.grad.data)
            w.grad = None
            fired.append(name)

        if deferral is not None:
            hook = patch_mod.hold_while_pending(hook, deferral)
        grad_acc = w.expand_as(w).grad_fn.next_functions[0][0]
        grad_acc.register_hook(hook)
        keep.append(grad_acc)
    return keep


class _MlpNode:
    """The combined-1F1B ``mlp`` node as the patch sees it: name, bwd_dw_callables, stream."""

    def __init__(self, experts):
        self.name = "mlp"
        self.bwd_dw_callables = [SimpleNamespace(experts=experts)]
        self.stream = torch.cuda.current_stream()
        self.output = None

    def backward(self, grad):
        self.output.backward(grad)

    def backward_dw(self):
        pass


_NodeBackward = patch_mod.wrap_node_backward(_MlpNode.backward)
_NodeBackwardDW = patch_mod.wrap_node_backward_dw(_MlpNode.backward_dw)


def _bits(t):
    return t.detach().contiguous().view(torch.uint8)


@pytest.mark.parametrize("group_lens_name", sorted(_GROUP_LENS))
@pytest.mark.parametrize("num_microbatches", [1, 2])
def test_deferred_wgrad_bitwise(pg_collection, monkeypatch, group_lens_name, num_microbatches):
    group_lens = _GROUP_LENS[group_lens_name]
    config = _build_config("tensorwise")
    reconfigure_num_microbatches_calculator(
        rank=0,
        rampup_batch_size=None,
        global_batch_size=num_microbatches,
        micro_batch_size=1,
        data_parallel_size=1,
    )
    ref = _build(config, pg_collection, monkeypatch)
    new = _build(config, pg_collection, monkeypatch)
    _copy_weights(new, ref)
    new.enable_wgrad_deferral()
    assert ref.wgrad_deferral is None and new.wgrad_deferral is not None

    ref_fired, new_fired = [], []
    keep = _attach_main_grad_and_hooks(ref, ref_fired)
    keep += _attach_main_grad_and_hooks(new, new_fired, new.wgrad_deferral)
    for a, b in ((ref.linear_fc1, new.linear_fc1), (ref.linear_fc2, new.linear_fc2)):
        assert torch.equal(a.weights.main_grad, b.weights.main_grad)

    node = _MlpNode(new)
    with primus_turbo_fp8_autocast(
        enabled=False, enabled_turbo=True, turbo_quant_config=_quant_config("tensorwise")
    ):
        for mb in range(num_microbatches):
            x, probs, grad_out, tpe = _make_inputs(group_lens, seed=100 + mb)
            runs = {}
            for label, mlp in (("ref", ref), ("new", new)):
                xi = x.clone().requires_grad_(True)
                pi = probs.clone().requires_grad_(True)
                out, _ = mlp(xi, tpe, pi)
                runs[label] = (xi, pi, out)
            runs["ref"][2].backward(grad_out)

            before = [b.weights.main_grad.clone() for b in (new.linear_fc1, new.linear_fc2)]
            fired_before = len(new_fired)
            node.output = runs["new"][2]
            _NodeBackward(node, grad_out)
            # backward returned: dgrads are there, the wgrad and its hooks are not.
            assert new.wgrad_deferral.pending
            assert len(new_fired) == fired_before
            for b, m in zip(before, (new.linear_fc1, new.linear_fc2)):
                assert torch.equal(b, m.weights.main_grad)
            _NodeBackwardDW(node)
            assert not new.wgrad_deferral.pending

            for name, a, b in (
                ("grad_x", runs["ref"][0].grad, runs["new"][0].grad),
                ("grad_probs", runs["ref"][1].grad, runs["new"][1].grad),
                ("fc1 main_grad", ref.linear_fc1.weights.main_grad, new.linear_fc1.weights.main_grad),
                ("fc2 main_grad", ref.linear_fc2.weights.main_grad, new.linear_fc2.weights.main_grad),
            ):
                assert b is not None and torch.isfinite(b).all(), f"mb{mb} {name}: missing or non-finite"
                assert torch.equal(_bits(a), _bits(b)), f"mb{mb} {name}: not bitwise equal"
            assert ref_fired == new_fired, (ref_fired, new_fired)
            assert len(ref_fired) == 2 * (mb + 1) and sorted(ref_fired[-2:]) == ["fc1", "fc2"]
    del keep


@pytest.mark.parametrize(
    "delay,overlap,deferred",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_constructor_turns_deferral_on_from_the_option(pg_collection, monkeypatch, delay, overlap, deferred):
    """PrimusGroupedMLP builds the deferral only with turbo_fused_grouped_gemm_delay_wgrad on the combined-1F1B
    path (overlap_moe_expert_parallel_comm), and its forward then takes the deferred-wgrad op."""
    from primus.backends.megatron.core.transformer import deferred_expert_wgrad

    config = _build_config("tensorwise")
    config.overlap_moe_expert_parallel_comm = overlap
    reconfigure_num_microbatches_calculator(
        rank=0, rampup_batch_size=None, global_batch_size=1, micro_batch_size=1, data_parallel_size=1
    )
    mlp = _build(config, pg_collection, monkeypatch, turbo_fused_grouped_gemm_delay_wgrad=delay)
    assert (mlp.wgrad_deferral is not None) == deferred
    keep = _attach_main_grad_and_hooks(mlp, [], mlp.wgrad_deferral)
    calls = []
    original = deferred_expert_wgrad.grouped_mlp_fp8_deferred_wgrad

    def spy(*a, **kw):
        calls.append(1)
        return original(*a, **kw)

    monkeypatch.setattr(deferred_expert_wgrad, "grouped_mlp_fp8_deferred_wgrad", spy)
    x, probs, _, tpe = _make_inputs(_GROUP_LENS["ragged"], seed=3)
    with primus_turbo_fp8_autocast(
        enabled=False, enabled_turbo=True, turbo_quant_config=_quant_config("tensorwise")
    ):
        mlp(x.clone().requires_grad_(True), tpe, probs.clone().requires_grad_(True))
    assert bool(calls) == deferred
    del keep


def test_unarmed_backward_is_todays(pg_collection, monkeypatch):
    """Outside the mlp node's backward (deferral not armed) the experts run today's backward."""
    config = _build_config("tensorwise")
    reconfigure_num_microbatches_calculator(
        rank=0, rampup_batch_size=None, global_batch_size=1, micro_batch_size=1, data_parallel_size=1
    )
    ref = _build(config, pg_collection, monkeypatch)
    new = _build(config, pg_collection, monkeypatch)
    _copy_weights(new, ref)
    new.enable_wgrad_deferral()
    fired = []
    keep = _attach_main_grad_and_hooks(ref, [])
    keep += _attach_main_grad_and_hooks(new, fired, new.wgrad_deferral)
    x, probs, grad_out, tpe = _make_inputs(_GROUP_LENS["ragged"], seed=5)
    with primus_turbo_fp8_autocast(
        enabled=False, enabled_turbo=True, turbo_quant_config=_quant_config("tensorwise")
    ):
        for mlp in (ref, new):
            out, _ = mlp(x.clone().requires_grad_(True), tpe, probs.clone().requires_grad_(True))
            out.backward(grad_out)
    assert not new.wgrad_deferral.pending and sorted(fired) == ["fc1", "fc2"]
    for a, b in ((ref.linear_fc1, new.linear_fc1), (ref.linear_fc2, new.linear_fc2)):
        assert torch.equal(a.weights.main_grad, b.weights.main_grad)
    del keep


def test_validate():
    v = patch_mod.validate_turbo_fused_grouped_gemm_delay_wgrad
    v(SimpleNamespace(turbo_fused_grouped_gemm_delay_wgrad=False))
    v(
        SimpleNamespace(
            turbo_fused_grouped_gemm_delay_wgrad=True,
            turbo_fused_grouped_gemm=True,
            overlap_moe_expert_parallel_comm=True,
            fp8="hybrid",
            fp8_recipe="tensorwise",
        )
    )
    with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm"):
        v(SimpleNamespace(turbo_fused_grouped_gemm_delay_wgrad=True, turbo_fused_grouped_gemm=True))
