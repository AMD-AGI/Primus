###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the output-layer weight-gradient deferral (stand-ins for Megatron, no device).

The stand-ins follow Megatron-LM's output layer autograd function
(``LinearWithGradAccumulationAndAsyncCommunication``), the DDP backward hook
(``DistributedDataParallel._make_backward_post_hook``), the end of the pipeline schedule and the
DDP's ``zero_grad_buffer`` / ``start_grad_sync`` / ``finish_grad_sync``. The module under test is
loaded by path, so the tests need torch and Primus's logger only.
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
        return DefaultLinear.apply(input, weight)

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


class DefaultLinear(torch.autograd.Function):
    """The default path without gradient-accumulation fusion."""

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

            def hook(*unused):  # the DDP's backward post-hook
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
    def build(check_steps=0, keep_last=0, last_stage=True, finish_starts_the_reduces=False):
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
        impl.STATE.reset(enabled=True, check_steps=check_steps, keep_last=keep_last)
        impl.STATE.rank = 0

        class PatchedDDP(DDP):
            if finish_starts_the_reduces:
                # as when the reduces were not started before the finish (no overlap)
                def finish_grad_sync(self, force_all_reduce=False):
                    for g in self.bucket_groups + self.expert_parallel_bucket_groups:
                        g.start_grad_sync()
                    self.events.append("finish")

        PatchedDDP.__init__ = impl.make_ddp_init(DDP.__init__)
        PatchedDDP.zero_grad_buffer = impl.make_ddp_zero_grad_buffer(DDP.zero_grad_buffer)
        PatchedDDP.start_grad_sync = impl.make_ddp_start_grad_sync(DDP.start_grad_sync)
        PatchedDDP.finish_grad_sync = impl.make_ddp_finish_grad_sync(PatchedDDP.finish_grad_sync)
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
    """Forwards and backwards through the output layer; returns the input gradients."""
    dgrads = []
    for x, upstream in data:
        x = x.clone().requires_grad_(True)
        out = layer(x)
        out.backward(upstream)  # upstream: the loss's gradient with respect to the logits
        dgrads.append(x.grad.clone())
    return dgrads


def default_path(seed):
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
        ref_grad, ref_dgrads = default_path(seed)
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
        assert not site.kept and site.drained and site.step == step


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


@pytest.mark.parametrize("check_steps", [1, 2])
def test_self_check_covers_exactly_its_steps(env, capsys, check_steps):
    impl, ddp, inner, events = env(check_steps=check_steps)
    layer = inner.output_layer
    site = impl.STATE.sites[0]
    for step in (1, 2, 3):
        ddp.zero_grad_buffer()
        run_step(layer, micro_batches(step))
        assert (site.ref is not None) == (step <= check_steps)  # the default accumulator is built beside
        ddp.start_grad_sync()
        ddp.finish_grad_sync()
        assert site.ref is None and site.step == step
        assert torch.equal(bits(layer.weight.main_grad), bits(default_path(step)[0]))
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
    ref_grad, _ = default_path(6)
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(6))
    DDP.start_grad_sync(ddp)  # someone bypassed the DDP-level entry: dense first
    assert events == ["reduce:dense", "reduce:expert"]
    assert torch.equal(bits(layer.weight.main_grad), bits(ref_grad))  # still complete
    assert not impl.STATE.sites[0].kept
    ddp.finish_grad_sync()


@pytest.mark.parametrize("check_steps", [0, 2])
def test_safety_net_and_the_stage_entry_in_one_step_count_one_step(env, check_steps):
    """The bucket group's safety net drains, then the stage's own entry runs: the second drain
    does nothing, the step is counted once and the self-check window does not shift."""
    impl, ddp, inner, events = env(check_steps=check_steps)
    layer = inner.output_layer
    site = impl.STATE.sites[0]
    for step in (1, 2, 3):
        ddp.zero_grad_buffer()
        run_step(layer, micro_batches(step))
        assert (site.ref is not None) == (step <= check_steps)
        ddp.bucket_groups[0].start_grad_sync()  # e.g. a backward hook started the dense reduce
        assert not site.kept and site.drained
        ddp.start_grad_sync()  # no reference accumulator is left: it must not be asked for
        ddp.finish_grad_sync()
        assert site.step == step
        assert torch.equal(bits(layer.weight.main_grad), bits(default_path(step)[0]))


def test_finish_that_starts_the_reduces_reaches_the_safety_net(env):
    """finish_grad_sync runs the wrapped method first: when that is what starts the dense
    reduce, the safety net adds the products there and nothing is refused."""
    impl, ddp, inner, events = env(finish_starts_the_reduces=True)
    layer = inner.output_layer
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(12))
    ddp.finish_grad_sync()  # the stage's start_grad_sync never ran
    assert events == ["reduce:dense", "reduce:expert", "finish"]
    assert not impl.STATE.sites[0].kept
    assert torch.equal(bits(layer.weight.main_grad), bits(default_path(12)[0]))


def test_finishing_with_products_still_kept_is_refused(env):
    impl, ddp, inner, events = env()
    ddp.zero_grad_buffer()
    run_step(inner.output_layer, micro_batches(7))
    with pytest.raises(RuntimeError, match="still kept"):
        ddp.finish_grad_sync()  # this finish starts no reduce: the products were never added


@pytest.mark.parametrize("keep_last", [0, 3])
def test_operands_of_an_abandoned_backward_are_dropped_not_added(env, keep_last):
    """A step that ran backwards and never started its reductions (a failed or retried step):
    when the gradient buffers are zeroed for the next attempt its kept operands are dropped,
    the micro-batch count restarts and the step is not counted."""
    impl, ddp, inner, events = env(keep_last=keep_last, check_steps=1)
    layer = inner.output_layer
    site = impl.STATE.sites[0]
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(40)[:5])  # five of eight backwards, then the step is abandoned
    assert site.backwards == 5 and (len(site.kept) == 5 if keep_last == 0 else len(site.kept) == 0)
    ddp.zero_grad_buffer()  # the retry
    assert not site.kept and site.backwards == 0 and site.ref is None and site.step == 1
    run_step(layer, micro_batches(41))
    assert len(site.kept) == (MB if keep_last == 0 else keep_last)  # the last k, counted from zero again
    ddp.start_grad_sync()  # still step 1: the self-check runs and passes
    ddp.finish_grad_sync()
    assert torch.equal(bits(layer.weight.main_grad), bits(default_path(41)[0]))
    assert site.step == 1 and site.drained


def test_a_step_whose_zeroing_was_not_seen_still_starts_clean(env):
    """Without the zero_grad_buffer wrapper (another caller zeroes main_grad itself) the first
    backward after a drain begins the next step."""
    impl, ddp, inner, events = env(check_steps=1)
    layer = inner.output_layer
    site = impl.STATE.sites[0]
    for step in (1, 2, 3):
        DDP.zero_grad_buffer(ddp)  # not the wrapped one
        run_step(layer, micro_batches(50 + step))
        assert site.step == step and (site.ref is not None) == (step == 1)
        ddp.start_grad_sync()
        ddp.finish_grad_sync()
        assert torch.equal(bits(layer.weight.main_grad), bits(default_path(50 + step)[0]))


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


def test_switched_off_everything_passes_through(env):
    """STATE.enabled is the off switch: the wrappers stay installed and do nothing."""
    impl, ddp, inner, events = env()
    layer = inner.output_layer
    impl.STATE.enabled = False
    ddp.zero_grad_buffer()
    run_step(layer, micro_batches(60))
    assert not impl.STATE.sites[0].kept  # the layer took Megatron's path: the hook added each product
    ddp.start_grad_sync()
    ddp.finish_grad_sync()
    assert events == ["reduce:dense", "reduce:expert", "finish"]
    assert torch.equal(bits(layer.weight.main_grad), bits(default_path(60)[0]))
    impl.STATE.reset(enabled=True)  # a new training in the same process: no site of the old model
    assert impl.STATE.sites == [] and impl.STATE.check_steps == 0 and impl.STATE.keep_last == 0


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
    """One preallocated product output and one preallocated placeholder of zeros, which the
    accumulator takes without a copy; no value is asked of the device while a step runs."""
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
        assert torch.equal(bits(grad), bits(default_path(seed)[0]))  # still bit-identical
    assert int(torch.count_nonzero(placeholder)) == 0  # the placeholder is zeros and stays zeros
