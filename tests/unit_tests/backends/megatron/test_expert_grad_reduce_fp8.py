###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_grad_reduce_fp8`` on the CPU: the 8-bit reduce-scatter against the BFloat16 one
(gloo, 4 and 8 processes), the expert-only routing of ``start_grad_sync``, and the refusals."""

import importlib.util
import os
import socket
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..", "..")


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


impl = _load(
    "expert_grad_reduce_fp8_under_test",
    "primus",
    "backends",
    "megatron",
    "core",
    "distributed",
    "expert_grad_reduce_fp8.py",
)

# |relative error| of one FP8 rounding: half an ulp at the top of a binade.
REL = {"e4m3": 2.0**-4, "e5m2": 2.0**-3}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _grads(world, numel, seed):
    g = torch.Generator().manual_seed(seed)
    # Gradient-like: mostly small, heavy-tailed, a few zero blocks, BFloat16 as the buffer holds.
    out = []
    for _ in range(world):
        x = torch.randn(numel, generator=g) * torch.exp(torch.randn(numel, generator=g) * 2) * 1e-4
        x[: numel // 16] = 0
        out.append(x.to(torch.bfloat16))
    return out


def _worker(rank, world, port, numel, fmt, block, average, queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        grad = _grads(world, numel, seed=7)[rank].clone()
        chunk = numel // world
        shard = grad[rank * chunk : (rank + 1) * chunk]
        impl.reduce_scatter_fp8(
            shard, grad, dist.group.WORLD, average=average, dtype=impl.FORMATS[fmt], block=block
        ).wait()
        queue.put((rank, shard.float().numpy()))  # plain bytes: no shared-memory handle to outlive the worker
    finally:
        dist.destroy_process_group()


def _run(world, numel, fmt, block, average):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(r, world, port, numel, fmt, block, average, queue))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    # Eight cold spawned interpreters can take a while to import torch on a loaded CI host.
    shards = dict(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    return torch.cat([torch.from_numpy(shards[r]) for r in range(world)])


@pytest.mark.parametrize(
    "world,fmt,block,average",
    [(8, "e4m3", 1024, True), (8, "e5m2", 1024, False), (4, "e4m3", 0, True), (4, "e4m3", 96, False)],
)
def test_fp8_reduce_scatter_equals_bf16_within_fp8_rounding(world, fmt, block, average):
    numel = world * 5000  # chunks not a multiple of the block: the tail path runs
    got = _run(world, numel, fmt, block, average).float()

    grads = [g.float() for g in _grads(world, numel, seed=7)]
    exact = torch.stack(grads).sum(0) / (world if average else 1)
    bf16 = exact.to(torch.bfloat16).float()  # what the native reduce-scatter yields (FP32 sum, BF16 shard)

    # Bound: each term is off by at most REL * its block's amax; then the BFloat16 rounding of the shard.
    width = block or numel // world
    chunk = numel // world
    bound = torch.zeros(numel)
    for g in grads:
        for start in range(0, numel, chunk):
            for lo in range(start, start + chunk, width):
                hi = min(lo + width, start + chunk)
                bound[lo:hi] += REL[fmt] * g[lo:hi].abs().max()
    bound = bound / (world if average else 1) + exact.abs() * 2.0**-8
    assert torch.all((got - exact).abs() <= bound * 1.001), (got - exact).abs().max()
    # And it is a useful approximation of the BFloat16 result, not just within a loose bound.
    rel = (got - bf16).norm() / bf16.norm()
    assert rel < {"e4m3": 0.05, "e5m2": 0.1}[fmt], rel
    assert torch.all(got[: numel // 16] == 0)  # zero on every rank stays exactly zero


def test_quantize_roundtrip_and_nonfinite():
    x = torch.tensor([0.0, 1.0, -3.0, 2.5, 0.0, 0.0, 0.0, 0.0, 1.0, float("inf"), 2.0, 3.0])
    q = torch.empty(12, dtype=torch.float8_e4m3fn)
    inv = torch.empty(3)
    impl.quantize_into(x, q, inv, torch.float8_e4m3fn, 4)
    out = torch.empty(12)
    impl.dequantize_sum_into(out, q.view(1, -1), inv.view(1, -1), 4, 1)
    assert torch.allclose(out[:4], x[:4], rtol=2**-4)
    assert torch.all(out[4:8] == 0)  # an all-zero block stays zero (scale 1)
    assert torch.isnan(out[8:]).all()  # a block holding an Inf turns NaN, as the step's norm reports
    assert q.float()[1:4].abs().max() == 448  # the block's amax maps to the format's maximum


def test_tiny_block_maximum_keeps_zeros_finite():
    """A block whose maximum is tiny but not zero would get an infinite scale (fmax / amax), and
    its zeros would turn NaN (0 * inf): the scale is capped at the largest finite FP32."""
    x = torch.tensor([0.0, 1e-38, 0.0, -5e-39])
    q = torch.empty(4, dtype=torch.float8_e4m3fn)
    inv = torch.empty(1)
    impl.quantize_into(x, q, inv, torch.float8_e4m3fn, 4)
    assert torch.isfinite(inv).all() and torch.isfinite(q.float()).all()
    out = torch.empty(4)
    impl.dequantize_sum_into(out, q.view(1, -1), inv.view(1, -1), 4, 1)
    assert torch.isfinite(out).all() and out[0] == 0 and out[2] == 0


class _Group:
    def size(self):
        return 2


class _Param:
    def __init__(self, allreduce):
        self.allreduce = allreduce


def _bucket_group(expert, ranks=2, **cfg):
    params = [_Param(allreduce=not expert)]
    grad = torch.arange(8, dtype=torch.bfloat16)
    bucket = SimpleNamespace(
        params_list=params, params_with_extra_main_grads=[], grad_data=grad, gradient_scaling_factor=0.5
    )
    config = dict(
        check_for_nan_in_grad=False,
        check_for_large_grads=False,
        average_in_collective=False,
        overlap_grad_reduce=True,
        use_distributed_optimizer=True,
        num_distributed_optimizer_instances=1,
    )
    config.update(cfg)
    return SimpleNamespace(
        params=set(params),
        buckets=[bucket],
        ddp_config=SimpleNamespace(**config),
        is_first_batch=False,
        grad_reduce_handle=None,
        cached_grad_buffer_shard_list=[None],
        intra_distributed_optimizer_instance_size=ranks,
        intra_distributed_optimizer_instance_rank=0,
        intra_distributed_optimizer_instance_group=_Group(),
    )


@pytest.fixture
def megatron_shard_buffer(monkeypatch):
    """``make_start_grad_sync`` imports Megatron's shard_buffer; a stand-in when Megatron is absent."""
    if "megatron.core.distributed.param_and_grad_buffer" in sys.modules:
        return
    fake = SimpleNamespace(
        shard_buffer=lambda buf, n: [
            buf[i * (buf.numel() // n) : (i + 1) * (buf.numel() // n)] for i in range(n)
        ]
    )
    for name in ("megatron", "megatron.core", "megatron.core.distributed"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "megatron.core.distributed.param_and_grad_buffer", fake)


def test_start_grad_sync_routes_only_expert_groups(monkeypatch, megatron_shard_buffer):
    calls = []
    original = lambda self, force_all_reduce=False: calls.append(("native", force_all_reduce))  # noqa: E731
    monkeypatch.setattr(impl.STATE, "enabled", True)
    monkeypatch.setattr(
        impl,
        "reduce_scatter_fp8",
        lambda shard, grad, group, average: calls.append(("fp8", average)) or impl._Handle(None),
    )
    wrapped = impl.make_start_grad_sync(original)

    dense = _bucket_group(expert=False)
    wrapped(dense)
    assert calls == [("native", False)]

    expert = _bucket_group(expert=True, average_in_collective=True)
    wrapped(expert, force_all_reduce=True)  # forced all-reduce stays native
    assert calls[-1] == ("native", True)
    wrapped(expert)
    assert calls[-1] == ("fp8", True)
    assert expert.grad_reduce_handle is not None
    assert torch.equal(
        expert.buckets[0].grad_data.float(), torch.arange(8) * 0.5
    )  # scaled before the collective

    monkeypatch.setattr(impl.STATE, "all_buckets", True)  # tests only: the dense groups too
    wrapped(_bucket_group(expert=False))
    assert calls[-1] == ("fp8", False)

    monkeypatch.setattr(impl.STATE, "enabled", False)
    other = _bucket_group(expert=True)
    wrapped(other)
    assert calls[-1] == ("native", False)


@pytest.mark.parametrize(
    "ranks,cfg",
    [
        (1, {}),  # one rank: Megatron's reduce-scatter moves nothing, FP8 would only round
        (2, dict(use_distributed_optimizer=False)),
        (2, dict(num_distributed_optimizer_instances=2)),
    ],
)
def test_start_grad_sync_keeps_megatron_path(monkeypatch, megatron_shard_buffer, ranks, cfg):
    calls = []
    monkeypatch.setattr(impl.STATE, "enabled", True)
    monkeypatch.setattr(impl, "reduce_scatter_fp8", lambda *a, **k: pytest.fail("8-bit path taken"))
    wrapped = impl.make_start_grad_sync(lambda self, force_all_reduce=False: calls.append("native"))
    wrapped(_bucket_group(expert=True, ranks=ranks, **cfg))
    assert calls == ["native"]


def test_start_grad_sync_without_extra_main_grads_attribute(monkeypatch, megatron_shard_buffer):
    """Megatron-LM pins without ``params_with_extra_main_grads`` / ``params_list`` on the bucket."""
    monkeypatch.setattr(impl.STATE, "enabled", True)
    calls = []
    monkeypatch.setattr(impl, "reduce_scatter_fp8", lambda *a, **k: calls.append("fp8") or impl._Handle(None))
    bg = _bucket_group(expert=True)
    for bucket in bg.buckets:
        del bucket.params_with_extra_main_grads, bucket.params_list
    impl.make_start_grad_sync(lambda *a, **k: pytest.fail("native path taken"))(bg)
    assert calls == ["fp8"]


def test_overlap_off_waits_and_clears_handle(monkeypatch, megatron_shard_buffer):
    monkeypatch.setattr(impl.STATE, "enabled", True)
    waited = []
    handle = SimpleNamespace(wait=lambda: waited.append(1))
    monkeypatch.setattr(impl, "reduce_scatter_fp8", lambda *a, **k: handle)
    bg = _bucket_group(expert=True, overlap_grad_reduce=False)
    impl.make_start_grad_sync(lambda *a, **k: None)(bg)
    assert waited == [1] and bg.grad_reduce_handle is None


# --- refusals (the patch module loaded by path: importing the package imports every patch) ---
patches_mod = None


@pytest.fixture
def patches(monkeypatch):
    global patches_mod
    if patches_mod is None:
        pytest.importorskip("primus.core.patches")
        patches_mod = _load(
            "expert_grad_reduce_fp8_patches_under_test",
            "primus",
            "backends",
            "megatron",
            "patches",
            "parallelism",
            "expert_grad_reduce_fp8_patches.py",
        )
    return patches_mod


GOOD = dict(expert_grad_reduce_fp8=True, num_experts=128, use_distributed_optimizer=True)


def test_accepts_good_and_off(patches):
    patches.validate_expert_grad_reduce_fp8(SimpleNamespace(**GOOD))
    patches.validate_expert_grad_reduce_fp8(SimpleNamespace(expert_grad_reduce_fp8=False))


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(num_experts=None), "a model with experts"),
        (dict(use_distributed_optimizer=False), "the distributed optimizer"),
        (dict(num_distributed_optimizer_instances=2), "one optimizer instance"),
        (
            dict(ddp_reduce_scatter_with_fp32_accumulation=True),
            "no ddp_reduce_scatter_with_fp32_accumulation",
        ),
        (dict(use_torch_fsdp2=True), "no FSDP"),
        (dict(expert_grad_reduce_fp8_format="e3m4"), "expert_grad_reduce_fp8_format must be"),
        (dict(expert_grad_reduce_fp8_block=6), "expert_grad_reduce_fp8_block must be"),
        (dict(expert_grad_reduce_fp8_block=0), "expert_grad_reduce_fp8_block must be"),
        (dict(expert_grad_reduce_fp8_block=8), "expert_grad_reduce_fp8_block must be"),
        (dict(expert_grad_reduce_fp8_block=1000), "expert_grad_reduce_fp8_block must be"),
    ],
)
def test_refusals(patches, change, message):
    with pytest.raises(ValueError, match=message):
        patches.validate_expert_grad_reduce_fp8(SimpleNamespace(**{**GOOD, **change}))


def test_copy_engine_patch_passes_expert_groups_through(monkeypatch):
    """With MEGATRON_GRAD_REDUCE_BACKEND=rccl_sdma the copy-engine wrapper sits outside this one:
    it must hand the expert groups this option takes to the inner start_grad_sync."""
    grad_patches = pytest.importorskip(
        "primus.backends.megatron.patches.parallelism.rccl_sdma_grad_reduce_scatter_patches"
    )
    monkeypatch.setitem(sys.modules, "primus.backends.megatron.core.distributed.expert_grad_reduce_fp8", impl)
    monkeypatch.setattr(impl.STATE, "enabled", True)
    bg = _bucket_group(expert=True, use_distributed_optimizer=True, num_distributed_optimizer_instances=1)
    assert grad_patches._expert_grad_reduce_fp8_takes(bg)
    assert not grad_patches._expert_grad_reduce_fp8_takes(_bucket_group(expert=False))
    monkeypatch.setattr(impl.STATE, "enabled", False)
    assert not grad_patches._expert_grad_reduce_fp8_takes(bg)


def test_patch_installs_wrapper_once_and_turns_off(patches, monkeypatch):
    """The registered patch: wraps _ParamAndGradBucketGroup.start_grad_sync once, sets the state
    from the arguments, switches it off in a later training of the same process, and stops the run
    on a refused configuration."""
    pytest.importorskip("primus.backends.megatron.core.distributed")
    from primus.backends.megatron.core.distributed import (
        expert_grad_reduce_fp8 as real_impl,
    )

    def native(self, force_all_reduce=False):
        return "native"

    group_cls = type("_ParamAndGradBucketGroup", (), {"start_grad_sync": native})
    pgb = SimpleNamespace(_ParamAndGradBucketGroup=group_cls, shard_buffer=lambda buf, n: None)
    megatron = SimpleNamespace()
    for name, module in (
        ("megatron", megatron),
        ("megatron.core", SimpleNamespace(distributed=None)),
        ("megatron.core.distributed", SimpleNamespace(param_and_grad_buffer=pgb)),
        ("megatron.core.distributed.param_and_grad_buffer", pgb),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(real_impl, "STATE", real_impl._State())
    monkeypatch.setattr(patches, "get_args", lambda ctx: ctx)

    args = SimpleNamespace(**GOOD, expert_grad_reduce_fp8_format="e5m2", expert_grad_reduce_fp8_block=128)
    patches._install(args)
    wrapped = group_cls.start_grad_sync
    assert wrapped._primus_expert_grad_reduce_fp8 and wrapped.__wrapped__ is native
    assert real_impl.STATE.enabled and real_impl.STATE.block == 128
    assert real_impl.STATE.dtype == torch.float8_e5m2 and not real_impl.STATE.all_buckets
    patches._install(args)  # a second training: not wrapped twice
    assert group_cls.start_grad_sync is wrapped

    patches._install(SimpleNamespace(expert_grad_reduce_fp8=False))  # a later training, option off
    assert not real_impl.STATE.enabled

    with pytest.raises(SystemExit, match="expert_grad_reduce_fp8 requires"):
        patches.patch_expert_grad_reduce_fp8(SimpleNamespace(**{**GOOD, "use_distributed_optimizer": False}))
    assert not real_impl.STATE.enabled
