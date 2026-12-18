###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_parallel.flat_optimizer`` without spawning: the key and its refusals, the Turbo signature probe, and
``FlatAdamW`` on a one-rank gloo group with a hand-made gradient (what the engine leaves after a backward): ``overlap`` and
``fused`` (with the torch stand-in for ``flat_adamw_``) are bit-equal to ``torch.optim.AdamW(fused=True)`` plus the post
hook for three steps with a gradient scale and a dropped step, the launch order is last bucket first with each bucket's
all-gather before the next bucket's Adam kernel, and the torch ``state_dict`` loads between the kinds in both directions.
The two-rank engine runs are ``test_flat_optim_cpu.py``."""

import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    flat_buckets,
    flat_optim,
)
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (  # noqa: E402
    apply_flat,
    flat_of,
)
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.flat_optim_worker import (  # noqa: E402
    _bits,
    reference_flat_adamw_,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_flat_buckets_unit import (  # noqa: E402
    _Net,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

BUCKET_MB = 0.0003  # 157 elements: every 128-element run is its own bucket
HYPER = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


@pytest.fixture(scope="module")
def group():
    if dist.is_initialized():  # left by another module: tear it down, so these tests never skip
        dist.destroy_process_group()
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    yield dist.group.WORLD
    dist.destroy_process_group()


def _load(**parallel):
    options.load({"primus_diffusion_parallel": parallel})
    options.validate()


# --------------------------------------------------------------------------------------------- the key and its refusals
def test_the_key_defaults_to_stock_takes_the_three_values_and_refuses_anything_else():
    _load(sharding="zero1_flat")
    assert flat_buckets.flat_optimizer_from_options() == "stock"
    for value in ("stock", "overlap", "fused", "Fused", " overlap "):
        options.reset_for_tests()
        _load(sharding="zero1_flat", flat_optimizer=value)
        assert flat_buckets.flat_optimizer_from_options() == value.strip().lower()
    options.reset_for_tests()
    _load(sharding="zero1_flat", flat_optimizer="eager")
    with pytest.raises(
        ValueError, match=r"flat_optimizer must be one of \('stock', 'overlap', 'fused'\), got 'eager'"
    ):
        flat_buckets.flat_optimizer_from_options()
    with pytest.raises(ValueError, match="flat_optimizer must be one of"):
        ddp.validate_sharding("zero1_flat", 2, 1, 1, False)


@pytest.mark.parametrize("mode", ["overlap", "fused"])
@pytest.mark.parametrize("sharding", ["zero3", "zero2", "zero1", "ddp"])
def test_overlap_and_fused_are_refused_without_zero1_flat(sharding, mode):
    _load(sharding=sharding, flat_optimizer=mode)
    with pytest.raises(
        ValueError, match=rf"flat_optimizer: {mode} .*needs .*sharding: zero1_flat \(got {sharding}\)"
    ):
        ddp.validate_sharding(sharding, 2, 1, 1, False)


@pytest.mark.parametrize("mode", ["overlap", "fused"])
def test_zero1_flat_accepts_overlap_and_fused_and_the_other_shardings_accept_stock(mode):
    _load(sharding="zero1_flat", flat_optimizer=mode)
    ddp.validate_sharding("zero1_flat", 2, 1, 1, False)
    for sharding in ("zero3", "zero2", "ddp"):
        options.reset_for_tests()
        _load(sharding=sharding, flat_optimizer="stock")
        ddp.validate_sharding(sharding, 1, 1, 1, False)


def test_the_engine_refuses_overlap_and_fused_without_flat_buckets():
    for mode in ("overlap", "fused"):
        options.reset_for_tests()
        # one process: no data-parallel group, no flat buckets
        _load(sharding="zero1_flat", flat_optimizer=mode)
        eng = DiffusersEngine(tm.tiny_wan(0), EngineConfig(optimizer_impl="fused"))
        with pytest.raises(ValueError, match=rf"flat_optimizer: {mode} steps the zero1_flat master buckets"):
            eng.initialize()


# ------------------------------------------------------------------------------------------------ the Turbo probe
def _fake_turbo(monkeypatch, **ops_attrs):
    top = types.ModuleType("primus_turbo")
    pytorch = types.ModuleType("primus_turbo.pytorch")
    ops = types.ModuleType("primus_turbo.pytorch.ops")
    for k, v in ops_attrs.items():
        setattr(ops, k, v)
    pytorch.ops, top.pytorch = ops, pytorch
    for name, mod in (
        ("primus_turbo", top),
        ("primus_turbo.pytorch", pytorch),
        ("primus_turbo.pytorch.ops", ops),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def test_the_turbo_probe_returns_an_op_with_the_expected_signature(monkeypatch):
    _fake_turbo(monkeypatch, flat_adamw_=reference_flat_adamw_)
    assert flat_optim.turbo_flat_adamw() is reference_flat_adamw_


def test_the_turbo_probe_refuses_a_turbo_without_the_op_with_another_signature_or_without_import(monkeypatch):
    _fake_turbo(monkeypatch)
    with pytest.raises(ValueError, match="does not have"):
        flat_optim.turbo_flat_adamw()

    def older(master_fp32, exp_avg, exp_avg_sq, grad_bf16, out_bf16, step, lr):
        pass

    _fake_turbo(monkeypatch, flat_adamw_=older)
    with pytest.raises(ValueError, match="this wiring calls it with"):
        flat_optim.turbo_flat_adamw()

    def renamed(
        master, exp_avg, exp_avg_sq, grad, out, step, lr, b1, b2, eps, wd, grad_scale=None, found_inf=None
    ):
        pass

    _fake_turbo(monkeypatch, flat_adamw_=renamed)
    with pytest.raises(ValueError, match="this wiring calls it with"):
        flat_optim.turbo_flat_adamw()

    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.ops"):
        monkeypatch.setitem(sys.modules, name, None)  # an import that fails
    with pytest.raises(ValueError, match="did not import"):
        flat_optim.turbo_flat_adamw()


# ----------------------------------------------------------------------------------------------------- FlatAdamW
def _build(group, mode, op=reference_flat_adamw_):
    """The net on flat buckets built under ``flat_optimizer: mode`` and its optimizer (stock: the fused AdamW with the
    step post hook, the others: FlatAdamW)."""
    options.reset_for_tests()
    _load(sharding="zero1_flat", flat_optimizer=mode)
    torch.manual_seed(0)
    net = _Net()
    apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=BUCKET_MB)
    flat = flat_of(net)
    params = flat.master_params()
    if mode == "stock":
        opt = torch.optim.AdamW(params, fused=True, **HYPER)
        flat.attach_optimizer(opt)
    else:
        opt = flat_optim.FlatAdamW(flat, params, mode=mode, adamw_op=op, **HYPER)
        flat.attach_optimizer(opt, post_hook=False)
    return net, flat, opt


def _grads(steps, flat, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [
        [(torch.randn(b.shard, generator=g) * 0.1).to(torch.bfloat16) for b in flat.buckets]
        for _ in range(steps)
    ]


def _feed(flat, grad):
    """What the engine leaves after a backward: the bf16 shard gradient (the reduce-scatter output) and, unless the step
    is fused, its fp32 copy as ``master.grad``."""
    for b, g in zip(flat.buckets, grad):
        b.shard_buf.copy_(g)
        if not flat.fused_step:
            b.grad32.copy_(b.shard_buf.float())
            b.master.grad = b.grad32


def _state(flat, opt):
    return [
        {
            "master": b.master.clone(),
            "exp_avg": opt.state[b.master]["exp_avg"].clone(),
            "exp_avg_sq": opt.state[b.master]["exp_avg_sq"].clone(),
            "step": opt.state[b.master]["step"].clone(),
            "param_buf": b.param_buf.clone(),
        }
        for b in flat.buckets
    ]


def _equal(a, b, label):
    for i, (x, y) in enumerate(zip(a, b)):
        for k in x:
            assert torch.equal(_bits(x[k]), _bits(y[k])), (label, i, k)


#: (grad_scale, found_inf) per step: a scale, a dropped step with a scale, and plain
SCALES = [(torch.tensor(3.0), None), (torch.tensor(2.0), torch.tensor(1.0)), (None, torch.tensor(0.0))]


def _run(group, mode, steps=3, calls=None):
    net, flat, opt = _build(group, mode)
    grads = _grads(steps, flat)
    out = []
    for s in range(steps):
        _feed(flat, grads[s])
        opt.grad_scale, opt.found_inf = SCALES[s % len(SCALES)]
        if calls is not None:
            calls.clear()
        opt.step()
        flat.wait_param_sync()
        out.append(_state(flat, opt))
    return flat, opt, out


@pytest.mark.parametrize("mode", ["overlap", "fused"])
def test_flat_adamw_is_bit_equal_to_the_stock_fused_adamw_with_a_scale_and_a_dropped_step(group, mode):
    _f0, _o0, ref = _run(group, "stock")
    _f1, _o1, got = _run(group, mode)
    for s, (a, b) in enumerate(zip(ref, got)):
        _equal(a, b, (mode, s))
    # the dropped step (step 2) left the Adam count where it was: 1 after step 1, 1 after the dropped step, 2 after step 3
    assert [float(st[0]["step"]) for st in got] == [1.0, 1.0, 2.0]


def _events(flat, mode):
    """Patch the Adam kernel and the all-gather launch to record their order."""
    events = []
    by_master = {b.master.data_ptr(): b.index for b in flat.buckets}
    by_param = {b.param_buf.data_ptr(): b.index for b in flat.buckets}
    real_ag, real_adam = dist.all_gather_into_tensor, torch._fused_adamw_

    def ag(out, inp, group=None, async_op=False, **k):
        events.append(("ag", by_param[out.data_ptr()]))
        return real_ag(out, inp, group=group, async_op=async_op, **k)

    def adam(params, *a, **k):
        events.extend(("adam", by_master[p.data_ptr()]) for p in params)
        return real_adam(params, *a, **k)

    return events, ag, adam, real_ag, real_adam


@pytest.mark.parametrize("mode", ["overlap", "fused"])
def test_the_buckets_go_last_to_first_and_each_all_gather_is_launched_before_the_next_adam_kernel(
    group, monkeypatch, mode
):
    net, flat, opt = _build(group, mode)
    n = len(flat.buckets)
    assert n >= 4
    events, ag, adam, _a, _b = _events(flat, mode)
    if mode == "fused":
        inner = opt._op

        def op_spy(master, *a, **k):
            events.append(
                ("adam", next(b.index for b in flat.buckets if b.master.data_ptr() == master.data_ptr()))
            )
            return inner(master, *a, **k)

        monkeypatch.setattr(opt, "_op", op_spy)
    else:
        monkeypatch.setattr(torch, "_fused_adamw_", adam)
    monkeypatch.setattr(dist, "all_gather_into_tensor", ag)
    _feed(flat, _grads(1, flat)[0])
    opt.step()
    assert events == [(kind, b) for b in range(n - 1, -1, -1) for kind in ("adam", "ag")], events
    assert flat.stats["ag"] == n


def test_fused_allocates_no_fp32_gradient_store_gathers_in_place_and_the_stock_path_is_unchanged(group):
    _net, flat, opt = _build(group, "fused")
    assert flat.fused_step and flat._inplace and flat._grad32_store is None
    assert all(b.grad32 is None and b.master.grad is None for b in flat.buckets)
    assert "no fp32 gradient shard" in flat.describe()
    for mode in ("stock", "overlap"):
        _net, flat, opt = _build(group, mode)
        assert not flat.fused_step and not flat._inplace and flat._grad32_store is not None
        assert all(b.grad32 is not None and b.master.grad is b.grad32 for b in flat.buckets)
    # overlap steps the stock fp32 gradient: the same memory as stock
    assert "fp32 gradient shard" in flat.describe()


def test_post_bucket_without_the_master_copy_needs_the_in_place_gather(group):
    _net, flat, _opt = _build(group, "stock")
    with pytest.raises(RuntimeError, match="needs the in-place gather"):
        flat.post_bucket(flat.buckets[0], copy_master=False)


def test_the_flat_buckets_and_the_optimizer_must_be_built_under_the_same_key(group):
    _net, flat, _opt = _build(group, "overlap")
    with pytest.raises(ValueError, match="does not match the flat buckets"):
        flat_optim.FlatAdamW(
            flat, flat.master_params(), mode="fused", adamw_op=reference_flat_adamw_, **HYPER
        )
    _net, flat, _opt = _build(group, "fused")
    with pytest.raises(ValueError, match="does not match the flat buckets"):
        flat_optim.FlatAdamW(flat, flat.master_params(), mode="overlap", **HYPER)
    with pytest.raises(ValueError, match="mode must be 'overlap' or 'fused'"):
        flat_optim.FlatAdamW(flat, flat.master_params(), mode="stock", **HYPER)
    with pytest.raises(ValueError, match="amsgrad or maximize"):
        flat_optim.FlatAdamW(
            flat, flat.master_params(), mode="fused", adamw_op=reference_flat_adamw_, amsgrad=True, **HYPER
        )


def test_a_tensor_lr_is_refused(group):
    _net, flat, opt = _build(group, "overlap")
    _feed(flat, _grads(1, flat)[0])
    opt.param_groups[0]["lr"] = torch.tensor(1e-2)
    with pytest.raises(ValueError, match="float lr"):
        opt.step()


@pytest.mark.parametrize(
    "writer,reader", [("stock", "overlap"), ("overlap", "stock"), ("stock", "fused"), ("fused", "stock")]
)
def test_the_torch_state_dict_loads_between_the_kinds_in_both_directions_and_the_next_step_is_bit_equal(
    group, writer, reader
):
    wflat, wopt, _ = _run(group, writer, steps=2)
    sd = wopt.state_dict()
    # the dict is live tensors: take what the next step starts from
    sd = {
        "state": {i: {k: v.clone() for k, v in st.items()} for i, st in sd["state"].items()},
        "param_groups": [dict(g) for g in sd["param_groups"]],
    }
    masters = [b.master.clone() for b in wflat.buckets]
    # the writer's third step
    grad = _grads(3, wflat)[2]
    _feed(wflat, grad)
    wopt.grad_scale, wopt.found_inf = SCALES[2]
    wopt.step()
    wflat.wait_param_sync()
    want = _state(wflat, wopt)
    # a fresh reader loads the state and the masters, then takes the same step
    rnet, rflat, ropt = _build(group, reader)
    assert sorted(sd) == ["param_groups", "state"] and sorted(sd["param_groups"][0]) == sorted(
        ropt.state_dict()["param_groups"][0]
    )
    ropt.load_state_dict(sd)
    for b, m in zip(rflat.buckets, masters):
        b.master.copy_(m)
    rflat.sync_params_from_masters()
    _feed(rflat, grad)
    ropt.grad_scale, ropt.found_inf = SCALES[2]
    ropt.step()
    rflat.wait_param_sync()
    _equal(want, _state(rflat, ropt), (writer, reader))
