###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the output-layer weight-gradient deferral (stand-ins for Megatron, no device).

The stand-ins follow the code read at Megatron-LM 4b4acac: the output layer's autograd function
(tensor_parallel/layers.py:525-753), the DDP backward hook (distributed_data_parallel.py:468-501),
the schedule's end (schedules.py:2396-2459) and the DDP entry (distributed_data_parallel.py:569-579).
The module under test is loaded by path, so the tests need torch only.
"""
import importlib.util
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.join(
    HERE,
    "..",
    "..",
    "..",
    "..",
    "primus",
    "backends",
    "megatron",
    "core",
    "pipeline_parallel",
    "output_wgrad_deferral.py",
)
S, B, H, V, MB = 6, 4, 24, 96, 8  # sequence, batch, hidden, vocabulary, micro-batches


class ColumnParallelLinear(torch.nn.Module):
    """Megatron's class, the parts read: a bias-free weight [V, H] and _forward_impl."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(11)
        self.weight = torch.nn.Parameter((torch.randn(V, H, generator=g) * 0.05).to(torch.bfloat16))

    def _forward_impl(self, input, weight, **kw):
        return TodayLinear.apply(input, weight)

    def forward(self, x):
        return self._forward_impl(
            input=x,
            weight=self.weight,
            bias=None,
            gradient_accumulation_fusion=False,
            allreduce_dgrad=False,
            sequence_parallel=False,
            grad_output_buffer=None,
            wgrad_deferral_limit=None,
            tp_group=None,
            gtp_remat_size=1,
        )


class TodayLinear(torch.autograd.Function):
    """Today's path without gradient-accumulation fusion (layers.py:627, :639-641, :725)."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return torch.matmul(x, weight.t())

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad_input = grad_output.matmul(weight)
        go, xi = grad_output.contiguous(), x.contiguous()
        go, xi = go.view(-1, go.shape[-1]), xi.view(-1, xi.shape[-1])
        return grad_input, go.t().matmul(xi)


class BucketGroup:
    def __init__(self, name, params, events):
        self.name, self.params, self.events = name, set(params), events

    def start_grad_sync(self):
        self.events.append("reduce:" + self.name)


def find_layer(module):
    while module is not None and getattr(module, "output_layer", None) is None:
        module = getattr(module, "module", None)
    return None if module is None else module.output_layer


class DDP:
    """Megatron's DistributedDataParallel, the parts read."""

    def __init__(self, module, events):
        self.module = module
        self.events = events
        self.grad_pointers = []
        layer = find_layer(module)
        expert = torch.nn.Parameter(torch.zeros(3))
        self.bucket_groups = [BucketGroup("dense", [layer.weight] if layer is not None else [], events)]
        self.expert_parallel_bucket_groups = [BucketGroup("expert", [expert], events)]
        self.param_to_bucket_group = {
            p: g for g in self.bucket_groups + self.expert_parallel_bucket_groups for p in g.params
        }
        if layer is not None:
            w = layer.weight
            w.main_grad = torch.zeros(w.shape, dtype=torch.bfloat16)
            w.grad_added_to_main_grad = False

            def hook(*unused):  # distributed_data_parallel.py:468-501
                self.grad_pointers.append(w.grad.data_ptr() if w.grad is not None else None)
                if w.grad is not None and not w.grad_added_to_main_grad:
                    w.main_grad.add_(w.grad.data)
                w.grad = None

            w.register_post_accumulate_grad_hook(hook)

    def zero_grad_buffer(self):
        layer = find_layer(self.module)
        if layer is not None:
            layer.weight.main_grad.zero_()
            layer.weight.grad_added_to_main_grad = False

    def start_grad_sync(self, *unused):
        for g in self.bucket_groups + self.expert_parallel_bucket_groups:
            g.start_grad_sync()

    def finish_grad_sync(self, force_all_reduce=False):
        self.events.append("finish")


@pytest.fixture
def env(monkeypatch):
    def build(check_steps=0, keep_last=0, last_stage=True):
        nmb = types.ModuleType("megatron.core.num_microbatches_calculator")
        nmb.get_num_microbatches = lambda: MB
        layers = types.ModuleType("megatron.core.tensor_parallel.layers")
        layers.ColumnParallelLinear, layers.HAVE_TE = ColumnParallelLinear, False
        tp = types.ModuleType("megatron.core.tensor_parallel")
        tp.layers = layers
        for name, mod in (
            ("megatron", types.ModuleType("megatron")),
            ("megatron.core", types.ModuleType("megatron.core")),
            ("megatron.core.num_microbatches_calculator", nmb),
            ("megatron.core.tensor_parallel", tp),
            ("megatron.core.tensor_parallel.layers", layers),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        spec = importlib.util.spec_from_file_location("output_wgrad_deferral_under_test", IMPL)
        impl = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, impl)
        spec.loader.exec_module(impl)
        impl.STATE.enabled, impl.STATE.check_steps, impl.STATE.keep_last = True, check_steps, keep_last
        impl.STATE.rank = 0

        class PatchedDDP(DDP):
            pass

        PatchedDDP.__init__ = impl.make_ddp_init(DDP.__init__)
        PatchedDDP.start_grad_sync = impl.make_ddp_start_grad_sync(DDP.start_grad_sync)
        PatchedDDP.finish_grad_sync = impl.make_ddp_finish_grad_sync(DDP.finish_grad_sync)
        monkeypatch.setattr(
            BucketGroup, "start_grad_sync", impl.make_group_start_grad_sync(BucketGroup.start_grad_sync)
        )
        inner = torch.nn.Module()
        if last_stage:
            inner.output_layer = ColumnParallelLinear()
        wrapper = torch.nn.Module()  # Float16Module-like nesting: DDP.module.module.output_layer
        wrapper.module = inner
        events = []
        return impl, PatchedDDP(wrapper, events), inner, events

    return build


def micro_batches(seed):
    g = torch.Generator().manual_seed(seed)
    return [
        (
            (torch.randn(S, B, H, generator=g)).to(torch.bfloat16),
            torch.randn(S, B, V, generator=g).to(torch.bfloat16) * 0.01,
        )
        for _ in range(MB)
    ]


def run_step(layer, data):
    """Eight forwards and backwards through the output layer; returns the input gradients."""
    dgrads = []
    for x, upstream in data:
        x = x.clone().requires_grad_(True)
        out = layer(x)
        out.backward(upstream)  # upstream: the loss's gradient with respect to the logits
        dgrads.append(x.grad.clone())
    return dgrads


def today(seed):
    layer = ColumnParallelLinear()
    holder = torch.nn.Module()
    holder.output_layer = layer
    DDP(holder, [])
    dgrads = run_step(layer, micro_batches(seed))
    return layer.weight.main_grad.clone(), dgrads


def bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("keep_last", [0, 1, 3, 8, 20])
def test_gradient_is_bit_identical_and_the_expert_reduce_is_issued_first(env, keep_last):
    impl, ddp, inner, events = env(keep_last=keep_last)
    layer = inner.output_layer
    for step, seed in enumerate((1, 2, 3), start=1):
        ref_grad, ref_dgrads = today(seed)
        ddp.zero_grad_buffer()
        dgrads = run_step(layer, micro_batches(seed))
        site = impl.STATE.sites[0]
        want = MB if keep_last in (0, 8, 20) else keep_last
        assert len(site.kept) == want
        kept = sum(t.numel() * t.element_size() for pair in site.kept for t in pair)
        assert kept == want * (S * B * V + S * B * H) * 2  # what is kept, in bytes
        if want == MB:
            assert int(layer.weight.main_grad.abs().sum()) == 0  # nothing accumulated yet
        del events[:]
        ddp.start_grad_sync()
        ddp.finish_grad_sync()
        assert events == ["reduce:expert", "reduce:dense", "finish"]  # expert first, dense after the drain
        assert torch.equal(bits(layer.weight.main_grad), bits(ref_grad))  # bit-identical accumulated gradient
        assert all(
            torch.equal(bits(a), bits(b)) for a, b in zip(dgrads, ref_dgrads)
        )  # input gradients untouched
        assert not site.kept and site.backwards == 0 and impl.STATE.step == step + 1


def test_reordering_is_not_bit_identical_but_within_the_stated_bound():
    """Why only "all" or "the last k" are offered: another order rounds differently."""
    data = micro_batches(5)
    spec = importlib.util.spec_from_file_location("output_wgrad_deferral_arith", IMPL)
    impl = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = impl
    try:
        spec.loader.exec_module(impl)
    finally:
        del sys.modules[spec.name]
    prods = [impl.weight_gradient(go, x) for x, go in data]
    a = torch.zeros(V, H, dtype=torch.bfloat16)
    for p in prods:
        a.add_(p)
    b = torch.zeros(V, H, dtype=torch.bfloat16)
    for p in prods[3:] + prods[:3]:  # the first three deferred instead of the last
        b.add_(p)
    assert not torch.equal(bits(a), bits(b))
    bound = (MB - 1) * 2.0**-8 * sum(p.float().abs() for p in prods)
    assert bool(((a.float() - b.float()).abs() <= bound).all())
    assert impl.should_defer(7, 8, 1) and not impl.should_defer(6, 8, 1) and impl.should_defer(0, 8, 0)
    assert [impl.should_defer(i, 8, 3) for i in range(8)] == [False] * 5 + [True] * 3


def test_self_check_passes_for_its_steps_and_then_stops(env, capsys):
    impl, ddp, inner, events = env(check_steps=2)
    layer = inner.output_layer
    site = impl.STATE.sites[0]
    for step in (1, 2, 3):
        ddp.zero_grad_buffer()
        run_step(layer, micro_batches(step))
        assert (site.ref is not None) == (step <= 2)  # today's accumulator is built beside, then not
        ddp.start_grad_sync()
        ddp.finish_grad_sync()
        assert site.ref is None and impl.STATE.step == step + 1
        assert torch.equal(bits(layer.weight.main_grad), bits(today(step)[0]))
    assert "step=" not in capsys.readouterr().out  # nothing is printed per step


def test_self_check_fails_on_a_planted_change(env):
    impl, ddp, inner, events = env(check_steps=8)
    layer = inner.output_layer
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(4))
    grad_output, _ = impl.STATE.sites[0].kept[5]
    grad_output[2, 1, 17] += 0.5  # a kept operand changed between its backward and the drain
    with pytest.raises(RuntimeError) as err:
        ddp.start_grad_sync()
    msg = str(err.value)
    assert "MISMATCH" in msg and "output_layer.weight.main_grad" in msg and "first_differing_element=" in msg
    assert "max_abs_difference=" in msg


def test_fallback_drains_before_the_dense_reduce(env):
    impl, ddp, inner, events = env()
    layer = inner.output_layer
    ref_grad, _ = today(6)
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(6))
    DDP.start_grad_sync(ddp)  # someone bypassed the DDP-level entry: dense first
    assert events == ["reduce:dense", "reduce:expert"]
    assert torch.equal(bits(layer.weight.main_grad), bits(ref_grad))  # still complete
    assert not impl.STATE.sites[0].kept
    ddp.finish_grad_sync()


def test_finishing_with_products_still_kept_is_refused(env):
    impl, ddp, inner, events = env()
    ddp.zero_grad_buffer()
    run_step(inner.output_layer, micro_batches(7))
    with pytest.raises(RuntimeError, match="still kept"):
        ddp.finish_grad_sync()


def test_evaluation_and_a_stage_without_an_output_layer_take_megatron_s_path(env):
    impl, ddp, inner, events = env()
    layer = inner.output_layer
    x = micro_batches(8)[0][0]
    with torch.no_grad():
        out = layer(x)
    assert torch.equal(bits(out), bits(torch.matmul(x, layer.weight.t()))) and not impl.STATE.sites[0].kept
    impl2, ddp2, inner2, events2 = env(last_stage=False)
    assert impl2.STATE.sites == []
    ddp2.start_grad_sync()
    assert events2 == ["reduce:dense", "reduce:expert"]  # Megatron's own order, untouched


def test_unsupported_layer_forms_are_refused(env):
    impl, ddp, inner, events = env()
    layer = inner.output_layer
    x = micro_batches(9)[0][0].requires_grad_(True)
    with pytest.raises(RuntimeError, match="deferred only for a bias-free"):
        layer._forward_impl(
            input=x, weight=layer.weight, bias=torch.zeros(V), gradient_accumulation_fusion=False
        )
    with pytest.raises(RuntimeError, match="deferred only for a bias-free"):
        layer._forward_impl(input=x, weight=layer.weight, gradient_accumulation_fusion=True)


def test_no_allocation_and_no_value_asked_of_the_device_on_the_path(env, monkeypatch):
    """One preallocated product output and one preallocated placeholder, which the accumulator
    takes without a copy; no value is asked of the device while a step runs."""
    impl, ddp, inner, events = env()
    layer = inner.output_layer
    site = impl.STATE.sites[0]
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(21))
    ddp.start_grad_sync()
    ddp.finish_grad_sync()
    product, placeholder = site.product, site.placeholder
    assert product is not None and placeholder is not None
    assert set(ddp.grad_pointers) == {placeholder.data_ptr()}  # taken as the gradient, not copied

    def refuse(*a, **k):
        raise AssertionError("a value was asked of the device inside a step")

    for name in ("item", "__bool__", "tolist", "__float__", "__int__"):
        monkeypatch.setattr(torch.Tensor, name, refuse)
    got = {}
    for seed in (22, 23):
        ddp.zero_grad_buffer()
        run_step(layer, micro_batches(seed))
        ddp.start_grad_sync()
        ddp.finish_grad_sync()
        assert site.product is product and site.placeholder is placeholder  # the same two tensors every step
        got[seed] = layer.weight.main_grad.clone()
    monkeypatch.undo()
    for seed, grad in got.items():
        assert torch.equal(
            bits(grad), bits(today(seed)[0])
        )  # still bit-identical with the preallocated output
