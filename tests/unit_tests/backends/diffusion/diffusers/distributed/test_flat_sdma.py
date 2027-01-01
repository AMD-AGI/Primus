###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``sharding: zero1_flat`` with ``all_gather_backend: rccl_sdma``: the bucket selection, the refusals, the build (the
selected buckets' ``param_buf`` from the symmetric pool, one rendezvous each, the attach line), and the in-place
``post_bucket`` on a one-rank gloo group with a fake symmetric pool (``fake_symm_mem.py``). The two-rank bitwise
comparison with the out-of-place path is ``test_flat_sdma_cpu.py``."""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    sdma_all_gather,
)
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (  # noqa: E402
    apply_flat,
    flat_of,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.fake_symm_mem import (  # noqa: E402
    FakeSymm,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_flat_buckets_unit import (  # noqa: E402
    _Net,
)

BUCKET_MB = 0.0003  # 157 elements: every 128-element run is its own bucket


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
def fake():
    with FakeSymm().install() as f:
        yield f


def _load(**parallel):
    options.load({"primus_diffusion_parallel": parallel})
    options.validate()


def _sdma(modules=("blocks",)):
    _load(all_gather_backend="rccl_sdma", sdma_modules=list(modules))


def _build(group, bucket_mb=BUCKET_MB):
    torch.manual_seed(0)
    net = _Net()
    init = {n: p.detach().clone() for n, p in net.named_parameters()}
    apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=bucket_mb)
    return net, flat_of(net), init


def _step(flat, opt, delta=0.25):
    """What the engine does after a backward: the shard gradient, one optimizer step (the post-step hook gathers)."""
    for b in flat.buckets:
        b.grad32.fill_(delta)
        b.master.grad = b.grad32
    opt.step()
    flat.wait_param_sync()


# ----------------------------------------------------------------------------------------- select_buckets
BUCKETS = [
    (0, ["head.weight", "head.bias"]),
    (1, ["blocks.2.weight", "blocks.2.bias"]),
    (2, ["blocks.1.weight", "blocks.1.bias"]),
    (3, ["embed.weight", "embed.bias"]),
]


def test_a_bucket_is_selected_when_every_parameter_in_it_lies_under_a_prefix():
    assert sdma_all_gather.select_buckets(BUCKETS, ("blocks",)) == [1, 2]
    assert sdma_all_gather.select_buckets(BUCKETS, ("blocks.1", "head")) == [0, 2]
    assert sdma_all_gather.select_buckets(BUCKETS, ("head.weight", "head.bias")) == [0]


def test_a_prefix_is_a_module_path_not_a_string_prefix():
    # "block" is not under "blocks.1": matching is by dotted path, as select_units does
    with pytest.raises(ValueError, match="matches no parameter of any flat bucket"):
        sdma_all_gather.select_buckets(BUCKETS, ("block",))


def test_sdma_modules_matching_no_bucket_is_refused_and_so_is_a_partial_typo():
    with pytest.raises(ValueError, match=r"\['nope'\] matches no parameter of any flat bucket"):
        sdma_all_gather.select_buckets(BUCKETS, ("nope",))
    with pytest.raises(ValueError, match=r"\['nope'\] matches no parameter"):
        sdma_all_gather.select_buckets(BUCKETS, ("blocks", "nope"))
    with pytest.raises(ValueError, match="selects no flat bucket"):
        sdma_all_gather.select_buckets([], ())


def test_a_bucket_that_mixes_selected_and_other_parameters_is_refused_with_the_remedy():
    mixed = [(0, ["head.weight", "blocks.2.weight"]), (1, ["blocks.1.weight"])]
    with pytest.raises(ValueError, match=r"bucket\(s\) \[0\].*flat_bucket_size_mb"):
        sdma_all_gather.select_buckets(mixed, ("blocks",))


# --------------------------------------------------------------------------------------------- the key pair
def test_the_key_pair_is_checked_at_setup_and_the_bucket_match_at_the_build():
    _load(sharding="zero1_flat", all_gather_backend="rccl_sdma")
    with pytest.raises(ValueError, match="rccl_sdma needs primus_diffusion_parallel.sdma_modules"):
        ddp.validate_sharding("zero1_flat", 2, 1, 1, False)
    options.reset_for_tests()
    _load(sharding="zero1_flat", sdma_modules=["blocks"])
    with pytest.raises(ValueError, match="would be ignored"):
        ddp.validate_sharding("zero1_flat", 2, 1, 1, False)
    options.reset_for_tests()
    _load(sharding="zero1_flat", all_gather_backend="rccl_sdma", sdma_modules=["no_such_module"])
    ddp.validate_sharding("zero1_flat", 2, 1, 1, False)  # the buckets do not exist yet: no refusal here


def test_a_build_whose_sdma_modules_match_no_bucket_is_refused_before_anything_is_allocated(group, fake):
    _sdma(["no_such_module"])
    with pytest.raises(ValueError, match="matches no parameter of any flat bucket"):
        _build(group)
    assert fake.pooled == set() and fake.rendezvoused == []


def test_a_build_with_a_mixed_bucket_is_refused_before_anything_is_allocated(group, fake):
    _sdma(["blocks"])
    with pytest.raises(ValueError, match="flat_bucket_size_mb"):
        _build(group, bucket_mb=1.0)  # one bucket holds everything: blocks and the rest
    assert fake.pooled == set() and fake.rendezvoused == []


# ----------------------------------------------------------------------------------------------- the build
def test_the_selected_buckets_come_from_the_pool_and_are_rendezvoused_once_with_the_twin(group, fake, caplog):
    _sdma(["blocks"])
    with caplog.at_level(logging.INFO, logger=sdma_all_gather.__name__):
        net, flat, init = _build(group)
    twin = fake.twin(group)
    chosen = {b.index for b in flat.buckets if all(i.name.startswith("blocks.") for i in b.infos)}
    assert len(chosen) == 3 and len(chosen) < len(flat.buckets)
    # the pool: exactly the selected buckets' param_buf, nothing else (not the grad buffers, not the other buckets)
    assert fake.pooled == {flat.buckets[i].param_buf.data_ptr() for i in chosen}
    # one rendezvous per selected buffer, on the twin group, in bucket order, at build (before any step)
    assert fake.rendezvoused == [
        (flat.buckets[i].param_buf.data_ptr(), flat.buckets[i].padded, twin.group_name)
        for i in sorted(chosen)
    ]
    assert fake.backend_calls == ["NCCL"]
    assert flat._inplace and flat._sdma_buckets == len(chosen)
    assert [g is twin for g in flat._ag_group] == [b.index in chosen for b in flat.buckets]
    # the build gathered in place on the right groups, and the weights are still the rounded initial values
    for info in flat.params:
        assert torch.equal(info.param.data, init[info.name].to(torch.bfloat16))
    line = [r.getMessage() for r in caplog.records if "zero1_flat/SDMA" in r.getMessage()]
    assert len(line) == 1 and f"attached to {len(chosen)} of {len(flat.buckets)} buckets" in line[0], line
    assert f"copy-engine all-gather on {len(chosen)} buckets" in flat.describe()


def test_without_the_backend_nothing_is_attached_and_the_gather_stays_out_of_place(group, fake, monkeypatch):
    _load()
    net, flat, _ = _build(group)
    assert not flat._inplace and flat._sdma_buckets == 0 and all(g is group for g in flat._ag_group)
    assert fake.pooled == set() and fake.rendezvoused == [] and fake.backend_calls == []
    assert "copy-engine" not in flat.describe()
    calls = []
    real = dist.all_gather_into_tensor
    monkeypatch.setattr(
        dist,
        "all_gather_into_tensor",
        lambda out, inp, *a, **kw: calls.append((out, inp)) or real(out, inp, *a, **kw),
    )
    flat.post_step()
    flat.wait_param_sync()
    assert len(calls) == len(flat.buckets)
    for (out, inp), b in zip(calls, reversed(flat.buckets)):  # the shard goes through shard_buf
        assert out.data_ptr() == b.param_buf.data_ptr() and inp.data_ptr() == b.shard_buf.data_ptr()


# ------------------------------------------------------------------------------------------------ in place
def _spy(monkeypatch):
    calls = []
    real = dist.all_gather_into_tensor

    def spy(out, inp, group=None, async_op=False, **kw):
        calls.append((out, inp, group))
        return real(out, inp, group=group, async_op=async_op, **kw)

    monkeypatch.setattr(dist, "all_gather_into_tensor", spy)
    return calls


def test_post_bucket_writes_the_rank_chunk_in_place_and_gathers_it_on_the_buckets_group(
    group, fake, monkeypatch
):
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    twin = fake.twin(group)
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-3)
    flat.attach_optimizer(opt)
    calls = _spy(monkeypatch)
    for b in flat.buckets:
        b.master.add_(0.25)
        b.grad32.zero_()
        b.master.grad = b.grad32
    versions = [i.param._version for i in flat.params]
    opt.step()  # the post-step hook: post_bucket of every bucket, last bucket first
    assert flat.stats["ag"] == len(flat.buckets) and all(b.ag_work is not None for b in flat.buckets)
    assert len(calls) == len(flat.buckets)
    for (out, inp, grp), b in zip(calls, reversed(flat.buckets)):
        assert out.data_ptr() == b.param_buf.data_ptr()
        assert inp.data_ptr() == out.data_ptr() + flat.dp_rank * b.shard * 2 and inp.numel() == b.shard
        selected = all(i.name.startswith("blocks.") for i in b.infos)
        assert grp is (twin if selected else group), b.index
    flat.wait_param_sync()
    # no autograd version bump on the parameters: a forward / backward after the step cannot trip the saved-tensor check
    assert [i.param._version for i in flat.params] == versions
    masters = flat.full_masters()
    for info in flat.params:
        assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16))


def test_a_training_step_after_an_in_place_step_has_no_inplace_modification_error(group, fake):
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-3)
    flat.attach_optimizer(opt)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    for step in range(3):
        flat.zero_grad()
        net(x * (step + 1)).float().square().mean().backward()  # raises on a saved tensor modified in place
        flat.finish_grad_sync()
        opt.step()
    flat.wait_param_sync()
    masters = flat.full_masters()
    for info in flat.params:
        assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16))


def test_the_in_place_path_equals_the_out_of_place_path_over_three_steps_on_one_rank(group, fake):
    def run(sdma):
        options.reset_for_tests()
        components.load_all()
        if sdma:
            _sdma(["blocks"])
        else:
            _load()
        net, flat, _ = _build(group)
        opt = torch.optim.AdamW(flat.master_params(), lr=1e-3, weight_decay=0.1)
        flat.attach_optimizer(opt)
        x = torch.randn(3, 4, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
        seen = []
        for step in range(3):
            flat.zero_grad()
            net(x * (step + 1)).float().square().mean().backward()
            flat.finish_grad_sync()
            opt.step()
            flat.wait_param_sync()
            seen.append([(b.param_buf.clone(), b.master.clone()) for b in flat.buckets])
        return flat, seen

    flat_in, seen_in = run(True)
    flat_out, seen_out = run(False)
    assert flat_in._inplace and not flat_out._inplace
    for step, (a, b) in enumerate(zip(seen_in, seen_out)):
        for k, ((pa, ma), (pb, mb)) in enumerate(zip(a, b)):
            assert torch.equal(pa, pb), (step, k)
            assert torch.equal(ma, mb), (step, k)


def test_a_dropped_step_regathers_the_same_bytes_in_place(group, fake):
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    before = [b.param_buf.clone() for b in flat.buckets]
    flat.sync_params_from_masters()  # the masters are unchanged: the cast and the gather reproduce the weights
    for b, old in zip(flat.buckets, before):
        assert torch.equal(b.param_buf, old)
    assert all(b.ag_work is None for b in flat.buckets)


def test_the_post_bucket_waits_for_the_reduce_scatter_and_the_last_gather_first(group, fake):
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    order = []

    class _Work:
        def __init__(self, name):
            self.name = name

        def wait(self):
            order.append(self.name)

    b = flat.buckets[0]
    b.rs_work, b.ag_work = _Work("rs"), _Work("ag")
    flat.post_bucket(b)
    assert order == ["rs", "ag"] and b.rs_work is None
    flat.wait_param_sync()


# ------------------------------------------------------------------------------------ the side stream
class _FakeCuda:
    """The stream calls of the side-stream launch, recorded in order, on a CPU-only torch."""

    def __init__(self, monkeypatch):
        self.log = []
        self.inside = []
        log, inside = self.log, self.inside

        class Stream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                log.append(f"{self.name}.wait_stream({other.name})")

            def wait_event(self, event):
                log.append(f"{self.name}.wait_event({event.name})")

        class Event:
            n = 0

            def __init__(self):
                Event.n += 1
                self.name = f"event{Event.n}"

            def record(self, stream):
                log.append(f"{self.name}.record({stream.name})")

        self.compute, self.side = Stream("compute"), Stream("side")
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda *a, **k: inside[-1] if inside else self.compute
        )
        monkeypatch.setattr(torch.cuda, "Event", Event)

        class _On:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                inside.append(self.stream)
                log.append(f"enter({self.stream.name})")

            def __exit__(self, *exc):
                log.append(f"exit({self.stream.name})")
                inside.pop()

        monkeypatch.setattr(torch.cuda, "stream", _On)


def test_the_twin_group_gathers_launch_inside_the_side_stream_and_the_handle_waits_the_compute_stream(
    group, fake, monkeypatch
):
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    twin = fake.twin(group)
    cuda = _FakeCuda(monkeypatch)
    flat._ag_stream = cuda.side
    real = dist.all_gather_into_tensor

    def spy(out, inp, group=None, async_op=False, **kw):
        cuda.log.append(
            "gather(%s, current=%s)" % ("twin" if group is twin else "dp", torch.cuda.current_stream().name)
        )
        return real(out, inp, group=group, async_op=async_op, **kw)

    monkeypatch.setattr(dist, "all_gather_into_tensor", spy)
    selected = next(b for b in flat.buckets if all(i.name.startswith("blocks.") for i in b.infos))
    other = next(b for b in flat.buckets if b.index != selected.index and flat._ag_group[b.index] is group)
    flat.post_bucket(other)  # the data-parallel group: the current stream, no side stream
    assert cuda.log == ["gather(dp, current=compute)"] and not isinstance(other.ag_work, type(None))
    cuda.log.clear()
    flat.post_bucket(selected)
    assert cuda.log == [
        "side.wait_stream(compute)",  # the chunk was written on the compute stream
        "enter(side)",
        "gather(twin, current=side)",
        "event1.record(side)",
        "exit(side)",
    ]
    cuda.log.clear()
    work = selected.ag_work.work
    selected.ag_work.work = SimpleNamespace(wait=lambda: cuda.log.append("work.wait") or work.wait())
    selected.ag_work.wait()  # the Work, then the compute stream waits for the side stream up to the launch
    assert cuda.log == ["work.wait", "compute.wait_event(event1)"]
    other.ag_work.wait()
    for b in flat.buckets:
        b.ag_work = None


def test_without_a_side_stream_the_twin_gather_launches_in_the_current_stream(group, fake, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # the no-GPU path: no stream to give
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    assert flat._ag_stream is None  # a CPU-only torch has no stream to give
    cuda = _FakeCuda(monkeypatch)
    flat.post_step()
    assert cuda.log == []
    flat.wait_param_sync()


def test_the_attach_hands_the_manager_a_high_priority_stream_when_there_is_a_gpu(group, fake, monkeypatch):
    made = []
    _FakeCuda(monkeypatch)  # the build's first gathers already launch in the stream

    class _Stream:
        name = "made"

        def __init__(self, priority=0):
            made.append(priority)

        def wait_stream(self, other):
            pass

        def wait_event(self, event):
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    _sdma(["blocks"])
    net, flat, _ = _build(group)
    assert made == [sdma_all_gather.GATHER_STREAM_PRIORITY] == [-1]
    assert isinstance(flat._ag_stream, _Stream)
    flat.wait_param_sync()
