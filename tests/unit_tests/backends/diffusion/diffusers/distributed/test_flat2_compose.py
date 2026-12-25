###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The four ``zero1_flat`` follow-up keys together, on a one-rank gloo group (CPU):

* ``flat_small_grad_bytes`` (the small gradients are copied in with one batched copy per bucket),
* ``flat_fused_wgrad`` (Turbo's ops write the weight gradients into their views; fake Turbo with the ops' schemas),
* ``all_gather_backend: rccl_sdma`` with ``sdma_modules`` (the in-place copy-engine all-gather; fake symmetric pool),
* ``flat_optimizer: fused`` (``FlatAdamW`` calling ``flat_adamw_``; its torch stand-in).

Every subset of the keys that matters builds and takes three steps (a gradient scale, a dropped step, a plain step) and
ends bit-equal to the all-off run: the loss, the gradient buckets, the reduce-scatter outputs (read before the step), the masters, both Adam
moments, the step counts and ``param_buf``. Each key off with the others on, and each key alone, also takes the structure
of its step's own path (what that step's tests check): the held small gradients, the fused views, the symmetric-pool
buckets and the twin group, the in-place gather, the missing fp32 gradient store. The side-stream launch of the copy-engine gather
is checked with the fused step that writes the chunk itself (``copy_master=False``)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    flat_optim,
)
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (  # noqa: E402
    apply_flat,
    flat_of,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.fake_symm_mem import (  # noqa: E402
    FakeSymm,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.flat_optim_worker import (  # noqa: E402
    _bits,
    reference_flat_adamw_,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_flat_fused_wgrad import (  # noqa: E402
    _Net,
    _x,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_flat_sdma import (  # noqa: E402
    _FakeCuda,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_wgrad_turbo as fake,
)

PARALLEL = "primus_diffusion_parallel"
BUCKET_MB = 0.0003  # 157 elements: every wrap unit is a bucket of its own
HYPER = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
KEYS = ("small", "wgrad", "sdma", "opt")
STEPS = 3
#: (grad_scale, found_inf) per step: a scale, a dropped step with a scale, and plain
SCALES = [(torch.tensor(3.0), None), (torch.tensor(2.0), torch.tensor(1.0)), (None, torch.tensor(0.0))]
N_BLOCKS = 3  # the tiny net's units: each has one MXFP6 linear and one adaLN-style modulation linear (6 fused weights)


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


@pytest.fixture
def stack(monkeypatch):
    """The fake Turbo with the ``main_grad`` ops and the fake symmetric pool, for the whole test."""
    fake.install(monkeypatch)
    with FakeSymm().install() as symm:
        yield symm


def _parallel(on):
    """The ``primus_diffusion_parallel`` section of the recipe with the keys in ``on`` (all four keys on)."""
    section = {"sharding": "zero1_flat"}
    if "small" in on:
        section["flat_small_grad_bytes"] = 1048576
    if "wgrad" in on:
        section["flat_fused_wgrad"] = True
    if "sdma" in on:
        section.update(all_gather_backend="rccl_sdma", sdma_modules=["blocks"])
    if "opt" in on:
        section["flat_optimizer"] = "fused"
    return section


def _load(on):
    options.reset_for_tests()
    options.load({PARALLEL: _parallel(on)})
    options.validate()


def _build(group, on):
    """The model on flat buckets and its optimizer, as the trainer and the engine build them for the keys ``on``."""
    _load(on)
    ddp.validate_sharding("zero1_flat", 2, 1, 1, False)
    fake.reset()
    torch.manual_seed(0)
    net = _Net()
    apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=BUCKET_MB)
    flat = flat_of(net)
    if "opt" in on:
        opt = flat_optim.FlatAdamW(
            flat, flat.master_params(), mode="fused", adamw_op=reference_flat_adamw_, **HYPER
        )
        flat.attach_optimizer(opt, post_hook=False)
    else:
        opt = torch.optim.AdamW(flat.master_params(), fused=True, **HYPER)
        flat.attach_optimizer(opt)
    return net, flat, opt


def _snapshot(flat, opt, loss, rs_out):
    return {
        "loss": loss.detach().clone(),
        "grad_buf": [b.grad_buf.clone() for b in flat.buckets],
        "rs_out": rs_out,
        "master": [b.master.clone() for b in flat.buckets],
        "exp_avg": [opt.state[b.master]["exp_avg"].clone() for b in flat.buckets],
        "exp_avg_sq": [opt.state[b.master]["exp_avg_sq"].clone() for b in flat.buckets],
        "step": [opt.state[b.master]["step"].clone() for b in flat.buckets],
        "param_buf": [b.param_buf.clone() for b in flat.buckets],
    }


def _run(group, on, steps=STEPS):
    """``steps`` engine-style steps: zero_grad, forward, backward, finish_grad_sync, the optimizer step with the engine's
    ``grad_scale`` / ``found_inf`` attributes, the gather waited. Returns the net, the manager, and the per-step state.
    """
    net, flat, opt = _build(group, on)
    out = []
    for s in range(steps):
        flat.zero_grad()
        loss = net(_x(seed=s + 1)).float().square().mean()
        loss.backward()
        # every parameter's gradient reached its bucket and none was left in ``.grad``, whichever keys are on (a weight
        # whose post-accumulate-grad hook is gone keeps its gradient in ``.grad`` and the bucket view
        # of ``finish_grad_sync`` is zeroed: a silent zero gradient)
        assert all(i.has_grad for i in flat.params), [i.name for i in flat.params if not i.has_grad]
        assert all(i.param.grad is None for i in flat.params), [
            i.name for i in flat.params if i.param.grad is not None
        ]
        flat.finish_grad_sync()
        # ... and the block weights' bucket views are not zero (gate (b); the toy net has no adaLN-zero gate)
        assert all(bool(i.view.abs().amax() > 0) for i in flat.params if len(i.shape) == 2), [
            i.name for i in flat.params if len(i.shape) == 2 and not bool(i.view.abs().amax() > 0)
        ]
        # the reduce-scatter output, before the step: ``shard_buf`` is also the staging buffer of the out-of-place gather
        # (the cast master overwrites it), which the in-place gathers (the copy-engine one and the fused step's) do not do
        rs_out = [b.shard_buf.clone() for b in flat.buckets]
        opt.grad_scale, opt.found_inf = SCALES[s % len(SCALES)]
        opt.step()
        flat.wait_param_sync()
        out.append(_snapshot(flat, opt, loss, rs_out))
    return net, flat, out


def _equal(want, got, label):
    assert len(want) == len(got)
    for s, (a, b) in enumerate(zip(want, got)):
        for k in a:
            xs, ys = (a[k], b[k]) if isinstance(a[k], list) else ([a[k]], [b[k]])
            for i, (x, y) in enumerate(zip(xs, ys)):
                assert torch.equal(_bits(x), _bits(y)), (label, "step", s + 1, k, i)


@pytest.fixture
def reference(group, stack):
    """The all-off run : the result every subset must reproduce."""
    _net, flat, snaps = _run(group, set())
    assert not flat.fused_wgrad and not flat.fused_step and not flat._inplace and flat._sdma_buckets == 0
    return snaps


def _structure(flat, symm, on, steps=STEPS):
    """What the step's own path leaves on the manager, for the keys ``on`` (and what it does not when the key is off)."""
    infos = flat.params
    # the small gradients of the buckets are held and copied in as one batch
    assert any(i.small for i in infos) == ("small" in on)
    assert ("copied in one batch per bucket" in flat.describe()) == ("small" in on)
    # the six weights of the MXFP6 / modulation linears are Turbo-written views; nothing else is
    fused = {i.name for i in infos if i.fused}
    assert flat.fused_wgrad == ("wgrad" in on)
    assert fused == (
        {f"blocks.{u}.{k}.weight" for u in range(N_BLOCKS) for k in ("lin", "mod")}
        if "wgrad" in on
        else set()
    )
    assert fake.STORES == ([6 * steps, 0] if "wgrad" in on else [0, 0])
    assert all(hasattr(i.param, "main_grad") == i.fused for i in infos)
    # the buckets of the units gather on the twin group from the symmetric pool; one rendezvous each
    unit_buckets = {b.index for b in flat.buckets if all(i.name.startswith("blocks.") for i in b.infos)}
    assert len(unit_buckets) == N_BLOCKS
    assert flat._sdma_buckets == (N_BLOCKS if "sdma" in on else 0)
    assert len(symm.rendezvoused) == flat._sdma_buckets
    twin = symm.twin(flat.dp_group) if "sdma" in on else None
    for b in flat.buckets:
        assert (flat._ag_group[b.index] is twin) == ("sdma" in on and b.index in unit_buckets)
    assert ("copy-engine all-gather on" in flat.describe()) == ("sdma" in on)
    # the fused step has no fp32 gradient store; the gather is in place for it and for the copy-engine buckets
    assert flat.fused_step == ("opt" in on)
    assert (flat._grad32_store is None) == ("opt" in on)
    assert flat._inplace == bool({"sdma", "opt"} & on)
    assert ("no fp32 gradient shard" in flat.describe()) == ("opt" in on)


SUBSETS = (
    [frozenset(KEYS)]  # all four
    + [frozenset(KEYS) - {k} for k in KEYS]  # each key off, the others on
    + [frozenset({k}) for k in KEYS]  # each key alone: the step's own path
    + [frozenset({"wgrad", "opt"}), frozenset({"sdma", "opt"}), frozenset({"small", "wgrad"})]
)


@pytest.mark.parametrize("on", SUBSETS, ids=lambda s: "+".join(sorted(s)) or "none")
def test_every_subset_builds_and_ends_bit_equal_to_the_all_off_run_with_the_structure_of_its_keys(
    group, stack, reference, on
):
    _net, flat, snaps = _run(group, set(on))
    _equal(reference, snaps, "+".join(sorted(on)))
    _structure(flat, stack, set(on))
    # the dropped step (step 2) left the Adam count where it was: 1 after step 1, 1 after the dropped step, 2 after step 3
    assert [float(s["step"][0]) for s in snaps] == [1.0, 1.0, 2.0]
    assert all(torch.isfinite(s["loss"]) for s in snaps)


def test_the_all_off_run_is_the_c0_flat_path_with_no_key_wired(group, stack):
    _net, flat, _snaps = _run(group, set())
    _structure(flat, stack, set())


def test_a_weight_whose_grad_hook_is_gone_leaves_its_gradient_in_dot_grad_and_finish_grad_sync_refuses(
    group, stack
):
    """The defect a 2-GPU gate looks for (``model.to(device)`` after the build drops the hooks of the tensor-subclass weights):
    the gradient stays in ``param.grad``. A ``finish_grad_sync`` that zeroed the bucket view of a parameter that got no arrival
    would let the optimizer train on zero, so the loss of the first steps would not move; it raises instead. The checks of
    ``_run`` (every ``has_grad``, no ``.grad`` left, non-zero views) see the lost hook first."""
    _net, flat, _opt = _build(group, set())
    lost = flat.params[0]
    flat._grad_handles[0].remove()
    flat.zero_grad()
    net_out = _net(_x(seed=1)).float().square().mean()
    net_out.backward()
    assert not lost.has_grad
    assert lost.param.grad is not None  # what the gate counts as params_holding_grad
    assert all(i.has_grad for i in flat.params[1:])
    with pytest.raises(RuntimeError, match="hook never took"):
        flat.finish_grad_sync()


def test_the_recipe_with_all_four_keys_passes_the_setup_rules_and_a_gradient_accumulation_above_one_is_refused(
    group, stack
):
    _load(set(KEYS))
    ddp.validate_sharding("zero1_flat", 2, 1, 1, False, 1)
    with pytest.raises(ValueError, match="gradient accumulation.*gradient_accumulation_steps is 2"):
        ddp.validate_sharding("zero1_flat", 2, 1, 1, False, 2)
    # the key pair of the copy-engine gather still has to be complete when the other keys are on
    options.reset_for_tests()
    options.load({PARALLEL: {**_parallel(set(KEYS)), "sdma_modules": None}})
    with pytest.raises(ValueError, match="rccl_sdma needs primus_diffusion_parallel.sdma_modules"):
        ddp.validate_sharding("zero1_flat", 2, 1, 1, False)


@pytest.mark.parametrize("sharding", ["zero3", "zero2", "zero1", "ddp"])
def test_the_recipe_keys_are_refused_on_the_other_shardings(sharding, stack):
    """flat_small_grad_bytes, flat_fused_wgrad and flat_optimizer need ``zero1_flat``; so does the copy-engine gather of the
    flat buckets for ``ddp`` and ``zero1`` (``zero3`` / ``zero2`` take it for the FSDP2 units, which is the FSDP2 path).
    """
    options.reset_for_tests()
    options.load({PARALLEL: {**_parallel(set(KEYS)), "sharding": sharding}})
    options.validate()
    with pytest.raises(ValueError):
        ddp.validate_sharding(sharding, 2, 1, 1, False)


def test_the_fused_step_writes_the_chunk_itself_and_its_gather_still_goes_through_the_side_stream(
    group, stack, monkeypatch
):
    """The copy-engine gather with the fused step: with ``copy_master=False`` no cast is made on the compute stream, but the twin-group gather is still launched
    inside the side stream, after ``side.wait_stream(compute)`` (the fused kernel wrote the chunk on the compute stream); the
    buckets on the data-parallel group gather in the current stream."""
    net, flat, opt = _build(group, set(KEYS))
    twin = stack.twin(group)
    cuda = _FakeCuda(monkeypatch)
    flat._ag_stream = cuda.side
    real = dist.all_gather_into_tensor

    def spy(out, inp, group=None, async_op=False, **kw):
        cuda.log.append(
            f"gather({'twin' if group is twin else 'dp'}, current={torch.cuda.current_stream().name})"
        )
        return real(out, inp, group=group, async_op=async_op, **kw)

    monkeypatch.setattr(dist, "all_gather_into_tensor", spy)
    selected = next(b for b in flat.buckets if flat._ag_group[b.index] is twin)
    other = next(b for b in flat.buckets if flat._ag_group[b.index] is not twin)
    flat.post_bucket(other, copy_master=False)
    assert cuda.log == ["gather(dp, current=compute)"]
    cuda.log.clear()
    flat.post_bucket(selected, copy_master=False)
    assert cuda.log == [
        "side.wait_stream(compute)",
        "enter(side)",
        "gather(twin, current=side)",
        "event1.record(side)",
        "exit(side)",
    ]
    selected.ag_work.wait()
    other.ag_work.wait()
    for b in flat.buckets:
        b.ag_work = None


def test_the_fused_step_through_the_side_stream_sends_every_bucket_once_in_forward_need_order(
    group, stack, monkeypatch
):
    """A whole ``FlatAdamW.step`` with the side stream attached: each bucket's Adam kernel, then its gather (twin group for
    the unit buckets), last bucket first; the compute stream never waits for a gather inside the step."""
    net, flat, opt = _build(group, set(KEYS))
    twin = stack.twin(group)
    cuda = _FakeCuda(monkeypatch)
    flat._ag_stream = cuda.side
    events = []
    by_param = {b.param_buf.data_ptr(): b.index for b in flat.buckets}
    by_master = {b.master.data_ptr(): b.index for b in flat.buckets}
    real = dist.all_gather_into_tensor
    inner = opt._op

    def ag(out, inp, group=None, async_op=False, **kw):
        events.append(("ag", by_param[out.data_ptr()], "twin" if group is twin else "dp"))
        return real(out, inp, group=group, async_op=async_op, **kw)

    def op(master, *a, **k):
        events.append(("adam", by_master[master.data_ptr()]))
        return inner(master, *a, **k)

    monkeypatch.setattr(dist, "all_gather_into_tensor", ag)
    monkeypatch.setattr(opt, "_op", op)
    flat.zero_grad()
    net(_x()).float().square().mean().backward()
    flat.finish_grad_sync()
    cuda.log.clear()
    opt.step()
    n = len(flat.buckets)
    unit = {b.index for b in flat.buckets if flat._ag_group[b.index] is twin}
    assert events == [
        e for b in range(n - 1, -1, -1) for e in (("adam", b), ("ag", b, "twin" if b in unit else "dp"))
    ]
    assert cuda.log.count("side.wait_stream(compute)") == len(unit)
    assert not any(
        line.startswith("compute.wait_event") for line in cuda.log
    )  # the waits come with the next forward
    flat.wait_param_sync()
