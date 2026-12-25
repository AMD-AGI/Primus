###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""The pre-quantized weight gather of ``zero1_flat`` (``mxfp6_prequant_gather``) together with the four follow-up keys
(``test_flat2_compose.py``: ``flat_small_grad_bytes``, ``flat_fused_wgrad``, the copy-engine all-gather, ``flat_optimizer: fused``),
on a one-rank gloo group (CPU) with the fake plane ops (``fixtures/fake_flat_planes.py``) and the fake ``main_grad`` Turbo
(``fixtures/fake_wgrad_turbo.py``).

Every subset of the four keys builds and takes three steps (a gradient scale, a dropped step, a plain step) and ends bit-equal to the run
with the pre-quantized gather alone: the loss, the gradient buckets, the reduce-scatter outputs, the masters, both Adam moments, the step counts and **the planes of every weight
bucket**. The model is built the engine's way: ``model.to(device)`` after the build (which swaps every pre-quantized weight and drops its
gradient hook), then ``rearm_grad_hooks``; the rewrapped weight must still be a fused site (``main_grad`` is its bucket view,
``grad_added_to_main_grad``), or the fused ops assert and the weight's gradient never reaches its bucket.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import sys  # noqa: E402

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    flat_optim,
    flat_prequant,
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
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_flat_sdma import (  # noqa: E402
    _FakeCuda,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_flat_planes as planes,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_wgrad_turbo as fake,
)

PARALLEL = "primus_diffusion_parallel"
PRECISION = "primus_diffusion_precision"
BUCKET_MB = 0.0003  # 157 elements: every wrap unit is a bucket of its own (a weight sub-bucket is one weight)
HYPER = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
KEYS = ("small", "wgrad", "sdma", "opt")
STEPS = 3
SCALES = [(torch.tensor(3.0), None), (torch.tensor(2.0), torch.tensor(1.0)), (None, torch.tensor(0.0))]
N_BLOCKS = 3
DIM = 256  # a pre-quantized weight is a multiple of 256 x 256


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
    """The fake Turbo with the ``main_grad`` ops, the fake plane ops and the fake symmetric pool, for the whole test."""
    fake.install(monkeypatch)
    monkeypatch.setattr(flat_prequant, "_OPS", planes.fake_ops())
    with FakeSymm().install() as symm:
        yield symm


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from primus.backends.diffusion.diffusers.quantization import turbo

        lp = sys.modules["primus_turbo.pytorch.core.low_precision"]
        backend = sys.modules["primus_turbo.pytorch.core.backend"]
        self.lin = turbo.Float6Linear(
            DIM, DIM, bias=False
        )  # the MXFP6 linear: a pre-quantized weight, gemm_fp6
        self.lin.config = SimpleNamespace(
            dgrad_format=lp.Format.E2M1_X2,
            wgrad_format=lp.Format.E2M1_X2,
            default_backend=backend.BackendType.FLYDSL_HYBRID,
        )
        self.mod = turbo.MainGradLinear(DIM, DIM)  # the adaLN modulation linear: bf16, linear_main_grad

    def forward(self, x):
        return self.lin(x) + self.mod(x)


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(4, DIM)  # plain: not fused
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(N_BLOCKS))
        self.head = torch.nn.Linear(DIM, 2)  # plain: not fused

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = torch.relu(block(x))
        return self.head(x)


def _x(n=8, seed=1):
    return torch.randn(n, 4, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _recipe(on, prequant=True):
    section = {"sharding": "zero1_flat"}
    if "small" in on:
        section["flat_small_grad_bytes"] = 1048576
    if "wgrad" in on:
        section["flat_fused_wgrad"] = True
    if "sdma" in on:
        section.update(all_gather_backend="rccl_sdma", sdma_modules=["blocks"])
    if "opt" in on:
        section["flat_optimizer"] = "fused"
    precision = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}
    if prequant:
        precision["mxfp6_prequant_gather"] = True
    return {PARALLEL: section, PRECISION: precision}


def _build(group, on):
    """The model on flat buckets and its optimizer, as the trainer and the engine build them: the build hooks, ``model.to``, the
    re-arming of the gradient hooks, then the optimizer."""
    options.reset_for_tests()
    options.load(_recipe(on))
    options.validate()
    ddp.validate_sharding("zero1_flat", 2, 1, 1, False)
    fake.reset()
    torch.manual_seed(0)
    net = _Net()
    apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=BUCKET_MB)
    flat = flat_of(net)
    net.to("cpu")
    flat.rearm_grad_hooks()
    if "opt" in on:
        opt = flat_optim.FlatAdamW(
            flat, flat.master_params(), mode="fused", adamw_op=reference_flat_adamw_, **HYPER
        )
        flat.attach_optimizer(opt, post_hook=False)
    else:
        opt = torch.optim.AdamW(flat.master_params(), fused=True, **HYPER)
        flat.attach_optimizer(opt)
    return net, flat, opt


def _planes(flat):
    return [{p: t.clone() for p, t in b.pq.planes.items()} if b.pq is not None else {} for b in flat.buckets]


def _snapshot(flat, opt, loss, rs_out):
    return {
        "loss": loss.detach().clone(),
        "grad_buf": [b.grad_buf.clone() for b in flat.buckets],
        "rs_out": rs_out,
        "master": [b.master.clone() for b in flat.buckets],
        "exp_avg": [opt.state[b.master]["exp_avg"].clone() for b in flat.buckets],
        "exp_avg_sq": [opt.state[b.master]["exp_avg_sq"].clone() for b in flat.buckets],
        "step": [opt.state[b.master]["step"].clone() for b in flat.buckets],
        "param_buf": [b.param_buf.clone() for b in flat.buckets if b.pq is None],
        "planes": [p for p in _planes(flat) if p],
    }


def _run(group, on, steps=STEPS):
    net, flat, opt = _build(group, on)
    out = []
    for s in range(steps):
        flat.zero_grad()
        loss = net(_x(seed=s + 1)).float().square().mean()
        loss.backward()
        # every parameter's gradient reached its bucket and none was left in ``.grad``: the pre-quantized weights too
        assert all(i.has_grad for i in flat.params), [i.name for i in flat.params if not i.has_grad]
        assert all(i.param.grad is None for i in flat.params), [
            i.name for i in flat.params if i.param.grad is not None
        ]
        flat.finish_grad_sync()
        assert all(bool(i.view.abs().amax() > 0) for i in flat.params if len(i.shape) == 2), [
            i.name for i in flat.params if len(i.shape) == 2 and not bool(i.view.abs().amax() > 0)
        ]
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
            if k == "planes":
                assert len(a[k]) == len(b[k]) and a[k], (label, "step", s + 1, "planes")
                for i, (pa, pb) in enumerate(zip(a[k], b[k])):
                    assert set(pa) == set(pb)
                    for name in pa:
                        assert torch.equal(pa[name], pb[name]), (label, "step", s + 1, "plane", name, i)
                continue
            xs, ys = (a[k], b[k]) if isinstance(a[k], list) else ([a[k]], [b[k]])
            for i, (x, y) in enumerate(zip(xs, ys)):
                assert torch.equal(_bits(x), _bits(y)), (label, "step", s + 1, k, i)


@pytest.fixture
def reference(group, stack):
    """The pre-quantized gather alone (the four follow-up keys off): the result every subset must reproduce."""
    _net, flat, snaps = _run(group, set())
    pq = [b for b in flat.buckets if b.pq is not None]
    assert len(pq) == N_BLOCKS and not flat.fused_wgrad and not flat.fused_step and not flat._inplace
    return snaps


def _structure(flat, symm, on, steps=STEPS):
    infos = flat.params
    pq_infos = [i for b in flat.buckets if b.pq is not None for i in b.infos]
    assert {i.name for i in pq_infos} == {f"blocks.{u}.lin.weight" for u in range(N_BLOCKS)}
    # the pre-quantized gather under every key set: the weights have no resident bf16 copy and are the plane weights over the planes
    assert all(b.param_buf is None for b in flat.buckets if b.pq is not None)
    assert all(isinstance(i.param, planes.FakePlaneWeight) for i in pq_infos)
    # the pre-quantized weights are fused sites of the rewrapped Parameter (not only the bf16 modulation weights)
    fused = {i.name for i in infos if i.fused}
    assert flat.fused_wgrad == ("wgrad" in on)
    assert fused == (
        {f"blocks.{u}.{k}.weight" for u in range(N_BLOCKS) for k in ("lin", "mod")}
        if "wgrad" in on
        else set()
    )
    assert fake.STORES == ([6 * steps, 0] if "wgrad" in on else [0, 0])
    for i in infos:
        assert hasattr(i.param, "main_grad") == i.fused
        if i.fused:
            assert i.param.main_grad is i.view and i.param.grad_added_to_main_grad is True
    # the copy-engine all-gather: the unit buckets, planes of the weight sub-buckets included, gather on the twin group from the symmetric pool
    unit_buckets = {b.index for b in flat.buckets if all(i.name.startswith("blocks.") for i in b.infos)}
    assert flat._sdma_buckets == (len(unit_buckets) if "sdma" in on else 0)
    want = sum(len(flat.symm_buffers(i)) for i in sorted(unit_buckets)) if "sdma" in on else 0
    assert len(symm.rendezvoused) == want
    twin = symm.twin(flat.dp_group) if "sdma" in on else None
    for b in flat.buckets:
        assert (flat._ag_group[b.index] is twin) == ("sdma" in on and b.index in unit_buckets)
    # the fused optimizer step: no fp32 gradient store; the weight buckets (no param_buf) write the kernel's bf16 output into one shared scratch
    assert flat.fused_step == ("opt" in on)
    assert (flat._grad32_store is None) == ("opt" in on)
    assert (flat._pq_scratch is not None) == ("opt" in on)
    assert "pre-quantized weight buckets" in flat.describe()


SUBSETS = (
    [frozenset(KEYS)]
    + [frozenset(KEYS) - {k} for k in KEYS]
    + [frozenset({k}) for k in KEYS]
    + [frozenset({"wgrad", "opt"}), frozenset({"sdma", "opt"}), frozenset({"small", "wgrad"})]
)


@pytest.mark.parametrize("on", SUBSETS, ids=lambda s: "+".join(sorted(s)) or "none")
def test_every_subset_of_the_flat_keys_ends_bit_equal_to_the_run_with_small_grads_alone(
    group, stack, reference, on
):
    _net, flat, snaps = _run(group, set(on))
    _equal(reference, snaps, "+".join(sorted(on)))
    _structure(flat, stack, set(on))
    assert [float(s["step"][0]) for s in snaps] == [1.0, 1.0, 2.0]
    assert all(torch.isfinite(s["loss"]) for s in snaps)


def test_the_run_with_small_grads_alone_is_structurally_the_prequant_path(group, stack):
    _net, flat, _snaps = _run(group, set())
    _structure(flat, stack, set())


def test_rearm_wires_the_fused_weight_again_even_when_the_weight_class_does_not_carry_main_grad(group, stack):
    """``rearm_grad_hooks`` sets ``main_grad`` (the bucket view) and ``grad_added_to_main_grad`` on the fresh Parameter itself, so a
    Turbo whose ``_rewrap`` does not copy them (the fake's here is made to forget them, in ``model.to`` too) still yields a fused
    site: the fused ops assert on a weight without them and its gradient would never reach its bucket."""
    net, flat, _opt = _build(group, {"wgrad"})
    pq = [i for b in flat.buckets if b.pq is not None for i in b.infos]
    assert pq and all(i.fused for i in pq)
    original = planes.FakePlaneWeight._rewrap

    def forgetful(self):
        return type(self)(self._planes, self._n, self._k, self._dtype, self._state)

    planes.FakePlaneWeight._rewrap = forgetful
    try:
        net.to("cpu")
        assert not any(hasattr(i.param, "main_grad") for i in pq)  # the swap took them away
        flat.rearm_grad_hooks()
    finally:
        planes.FakePlaneWeight._rewrap = original
    for i in pq:
        assert i.param.main_grad is i.view and i.param.grad_added_to_main_grad is True
    flat.zero_grad()
    net(_x()).float().square().mean().backward()
    assert all(i.has_grad and i.param.grad is None for i in flat.params)
    flat.finish_grad_sync()
    assert all(bool(i.view.abs().amax() > 0) for i in pq)


def test_the_plane_gathers_of_a_copy_engine_weight_bucket_go_out_of_the_side_stream(
    group, stack, monkeypatch
):
    """Copy-engine all-gather with the pre-quantized gather: the five plane gathers of a weight sub-bucket are launched inside the side stream, after
    ``side.wait_stream(compute)`` (the pack wrote the planes on the compute stream); the compute stream waits for them with the
    event of the handle, like the bf16 buckets' gathers."""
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
    weight = next(b for b in flat.buckets if b.pq is not None)
    assert flat._ag_group[weight.index] is twin
    flat.post_bucket(weight, copy_master=False)
    assert cuda.log == [
        "side.wait_stream(compute)",
        "enter(side)",
        *["gather(twin, current=side)"] * 5,
        "event1.record(side)",
        "exit(side)",
    ]
    cuda.log.clear()
    weight.ag_work.wait()
    assert cuda.log == ["compute.wait_event(event1)"]
    weight.ag_work = None
    # without the side stream the planes gather from the current stream, as before the merge
    flat._ag_stream = None
    cuda.log.clear()
    flat.post_bucket(weight, copy_master=False)
    assert cuda.log == ["gather(twin, current=compute)"] * 5
    weight.ag_work.wait()
    weight.ag_work = None


def test_the_fused_step_of_a_weight_bucket_writes_a_shared_scratch_and_packs_from_the_master(group, stack):
    """Fused optimizer step with the pre-quantized gather: a weight sub-bucket has no ``param_buf``, so ``chunk`` is a view of one scratch shared by those buckets; the pack
    reads the fp32 master, so what the scratch holds never reaches a plane."""
    _net, flat, opt = _build(group, {"opt"})
    weights = [b for b in flat.buckets if b.pq is not None]
    assert flat._pq_scratch.numel() == max(b.shard for b in weights)
    assert all(flat.chunk(b).data_ptr() == flat._pq_scratch.data_ptr() for b in weights)
    assert all(flat.chunk(b).numel() == b.shard for b in weights)
    flat.zero_grad()
    _net(_x()).float().square().mean().backward()
    flat.finish_grad_sync()
    opt.step()
    flat.wait_param_sync()
    for b in weights:
        for info in b.infos:  # the planes are the fake pack of the rounded master
            master = b.master[info.offset : info.offset + info.numel].view(info.shape).to(torch.bfloat16)
            want = planes.pack_planes(master)
            n, k = info.shape
            for plane, bytes_ in want.items():
                d = planes.DENSITY[plane]
                assert torch.equal(b.pq.planes[plane][info.offset // d : (info.offset + n * k) // d], bytes_)


def test_a_parameter_replaced_after_the_build_is_refused_at_the_first_step_and_again_after_a_resume(
    group, stack
):
    """A parameter object the model holds that the manager does not has no hook and gets a zero
    gradient; the lost-gradient check cannot see it (the new object never received one), the identity check does.
    """
    net, flat, _opt = _build(group, set())
    net.blocks[1].mod.weight = torch.nn.Parameter(net.blocks[1].mod.weight.detach().clone())
    flat.zero_grad()
    net(_x()).float().square().mean().backward()
    with pytest.raises(RuntimeError, match="no longer the model's parameters.*blocks.1.mod.weight"):
        flat.finish_grad_sync()
    # a model that was not touched passes, and a resume (sync_params_from_masters) re-enables the check
    net, flat, opt = _build(group, set())
    flat.zero_grad()
    net(_x()).float().square().mean().backward()
    flat.finish_grad_sync()
    opt.step()
    flat.sync_params_from_masters()
    net.blocks[0].lin.weight = torch.nn.Parameter(
        net.blocks[0].lin.weight.detach()
    )  # an assign=True style replacement
    flat.zero_grad()
    net(_x()).float().square().mean().backward()
    with pytest.raises(RuntimeError, match="no longer the model's parameters.*blocks.0.lin.weight"):
        flat.finish_grad_sync()


def test_chunk_of_a_pre_quantized_bucket_without_the_fused_step_names_the_missing_scratch(group, stack):
    """The scratch of the pre-quantized weight buckets exists only with ``flat_optimizer: fused``; asking for the bf16 shard of
    such a bucket without it is an error that says so, not an ``AttributeError`` on ``None``."""
    _net, flat, _opt = _build(group, set())
    weights = [b for b in flat.buckets if b.pq is not None]
    assert weights and flat._pq_scratch is None
    with pytest.raises(
        RuntimeError, match=f"bucket {weights[0].index} .*no resident bf16 copy.*flat_optimizer: fused"
    ):
        flat.chunk(weights[0])


def test_the_identity_check_warns_once_when_the_watched_model_is_gone(group, stack, caplog):
    """The check compares the manager's parameters with the model's through a weak reference; a model object that is gone
    cannot be compared, which is logged (once per build or resume) instead of passing silently."""
    import logging
    import weakref

    _net, flat, opt = _build(group, set())

    class Gone:
        pass

    gone = Gone()
    flat._base_ref = weakref.ref(gone)
    del gone
    flat._identity_checked = False
    with caplog.at_level(logging.WARNING, logger=flat_of.__module__):
        for _ in range(2):
            flat.zero_grad()
            _net(_x()).float().square().mean().backward()
            flat.finish_grad_sync()
            opt.step()
            flat.wait_param_sync()
    warned = [r for r in caplog.records if "watched at build is gone" in r.getMessage()]
    assert len(warned) == 1
