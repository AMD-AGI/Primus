###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DDP head buckets.

* The ramp is built by Megatron's own layout functions (core_v0.19: ``DistributedOptimizer.
  _compute_per_buffer_param_layout`` and ``_compute_default_per_buffer_param_layout``): every parameter lands
  in exactly one bucket, the first-forward buckets follow the ramp, the remainder lands at the tail, and
  Megatron's ``compute_full_param_layout`` picks the patched function up (CPU).
* With virtual pipeline stages and ``align_param_gather``, the interleaved schedule's ``param_sync_func`` after
  the early dispatch: Megatron's bucket ``start_param_sync`` asserts; the patched one skips the outstanding
  gathers, which the forward pre-hook then waits (CPU, mocked collectives).
* On one GPU, a DDP model with the distributed (precision-aware) optimizer trains to bitwise identical
  parameters with the ramp and the after-optimizer gathers on as with both off.
* Every data-parallel rank dispatches the same after-step gathers (CPU rule; 2-GPU torchrun repro).
"""

import contextlib
import warnings
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches import ddp_head_bucket_patches as P
from primus.backends.megatron.patches.ddp_head_bucket_patches import (
    _HeadRampBucketSize,
    close_after,
    dispatch_param_gathers,
    head_cuts,
    quiet_next_dispatched_warning,
    skip_dispatched_after_step,
)

# ------------------------------------------------------------------------------------------------------------
# Ramp arithmetic
# ------------------------------------------------------------------------------------------------------------


def test_head_cuts_ramp():
    assert head_cuts(10_000, 64, 2.0, 1000) == [64, 192, 448, 960]
    assert head_cuts(100, 64, 2.0, 1000) == [64]  # stops inside the total
    assert head_cuts(10_000, 2000, 2.0, 1000) == []  # a head at or above bucket_size: no ramp


def _walk_sizes(numels, decide):
    closes = []
    for i in range(len(numels)):
        if decide(i):
            closes.append(i)
    sizes, prev = [], -1
    for c in closes:
        sizes.append(sum(numels[len(numels) - 1 - j] for j in range(prev + 1, c + 1)))
        prev = c
    if prev != len(numels) - 1:
        sizes.append(sum(numels[: len(numels) - 1 - prev]))
    return sizes


def test_close_after_ramp_then_full_buckets_remainder_at_tail():
    numels = [10] * 100  # forward order, 1000 elements
    decide, cuts = close_after(numels, head=20, ramp=2.0, bucket_size=200)
    assert cuts == [20, 60, 140, 300, 500, 700, 900]  # ramp (160 < bucket_size still ramps), then every 200
    sizes = _walk_sizes(numels, decide)
    assert sum(sizes) == 1000
    # Walk order: the 100 remainder at the tail first, then full buckets, then the ramp 160, 80, 40, 20 ending
    # at the first-forward parameter.
    assert sizes == [100, 200, 200, 200, 160, 80, 40, 20]


def test_stand_in_counts_calls():
    s = _HeadRampBucketSize(lambda i: i == 0, 2)
    assert (7 >= s) is True and (7 >= s) is False
    with pytest.raises(AssertionError):
        _ = 9 >= s


# ------------------------------------------------------------------------------------------------------------
# Megatron's layout functions (CPU)
# ------------------------------------------------------------------------------------------------------------

_NUMELS = [1000] * 100  # forward order
_HEAD, _RAMP, _BUCKET = 2000, 2.0, 20_000
# Cuts at 2000, 6000, 14000, 30000 (ramp), then 50000, 70000, 90000. Walk order (Megatron's bucket order): the
# 10000-element remainder, three full buckets, then the ramp 16000 .. 2000. In parameters of 1000 elements:
_EXPECTED = [10, 20, 20, 20, 16, 8, 4, 2]


def _params():
    return [torch.nn.Parameter(torch.empty(n)) for n in _NUMELS]


def _layouts():
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    cfg = DistributedDataParallelConfig(use_distributed_optimizer=True)
    distopt = DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"].__func__
    return {
        "distopt": (distopt, lambda f, ps, bs: f(ps, bs, 8, cfg)),
        "default": (pgb._compute_default_per_buffer_param_layout, lambda f, ps, bs: f(ps, bs)),
    }


def _bucket_of(layout, p):
    return layout.param_index_map[p][2]


def _params_per_bucket(layout):
    counts = [0] * len(layout.bucket_indices)
    for _, _, b in layout.param_index_map.values():
        counts[b] += 1
    return counts


@pytest.mark.parametrize("which", ["distopt", "default"])
def test_megatron_layout_ramp(which):
    pytest.importorskip("megatron.core")
    compute, call = _layouts()[which]
    params = _params()
    ref = call(compute, params, _BUCKET)
    got = call(P.ramped_layout(compute, _HEAD, _RAMP, which), params, _BUCKET)
    assert _params_per_bucket(got) == _EXPECTED
    assert (
        _params_per_bucket(ref) == [20] * 5
    )  # Megatron: full buckets from the tail, the head bucket is the rest
    # Every parameter in exactly one bucket, buckets in walk order, the first-forward parameter in the last
    # one.
    assert set(got.param_index_map) == set(params)
    ids = [_bucket_of(got, p) for p in reversed(params)]
    assert ids == sorted(ids) and ids[-1] == len(_EXPECTED) - 1
    # Off: the same layout as Megatron's.
    off = call(P.ramped_layout(compute, 0, _RAMP, which), params, _BUCKET)
    assert off.bucket_indices == ref.bucket_indices and off.param_index_map == ref.param_index_map
    single = call(P.ramped_layout(compute, _HEAD, _RAMP, which), params, None)
    assert len(single.bucket_indices) == 1


def test_patch_reaches_compute_full_param_layout(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    monkeypatch.setattr(
        DistributedOptimizer,
        "_compute_per_buffer_param_layout",
        DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"],
    )
    monkeypatch.setattr(
        pgb, "_compute_default_per_buffer_param_layout", pgb._compute_default_per_buffer_param_layout
    )
    ctx = SimpleNamespace(
        extra={
            "module_config": SimpleNamespace(
                params=SimpleNamespace(ddp_head_bucket_size=_HEAD, ddp_head_bucket_ramp=_RAMP)
            )
        }
    )
    P.patch_ddp_head_bucket(ctx)
    P.patch_ddp_head_bucket(ctx)  # idempotent: wrapped once
    assert isinstance(DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"], staticmethod)
    params = _params()
    full = DistributedOptimizer.compute_full_param_layout(
        params, _BUCKET, 8, DistributedDataParallelConfig(use_distributed_optimizer=True)
    )
    (layout,) = full.layouts.values()
    assert _params_per_bucket(layout) == _EXPECTED


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(ddp_param_gather_after_optimizer=-1, overlap_param_gather=False), "overlap_param_gather"),
        (
            dict(ddp_param_gather_after_optimizer=-1, overlap_param_gather_with_optimizer_step=True),
            "use one",
        ),
        (dict(ddp_param_gather_after_optimizer=-1, warmup_train_steps=2), "warmup_train_steps"),
        (dict(ddp_param_gather_after_optimizer=-1, qk_clip=True), "qk_clip"),
        (dict(ddp_param_gather_after_optimizer=-2), "-1 .all., 0 .off."),
    ],
)
def test_gather_after_optimizer_refuses(kw, match):
    base = dict(
        ddp_param_gather_after_optimizer=0,
        overlap_param_gather=True,
        overlap_param_gather_with_optimizer_step=False,
        warmup_train_steps=0,
        qk_clip=False,
    )
    base.update(kw)
    ctx = SimpleNamespace(extra={"module_config": SimpleNamespace(params=SimpleNamespace(**base))})
    with pytest.raises(ValueError, match=match):
        P._gather_after_optimizer_enabled(ctx)


def _ramp_ctx(ramp):
    params = SimpleNamespace(ddp_head_bucket_size=_HEAD, ddp_head_bucket_ramp=ramp)
    return SimpleNamespace(extra={"module_config": SimpleNamespace(params=params)})


@pytest.mark.parametrize("ramp", [0.5, 1.0])
def test_patch_ramp_must_exceed_one(ramp):
    pytest.importorskip("megatron.core")
    with pytest.raises(ValueError, match="ramp"):
        P.patch_ddp_head_bucket(_ramp_ctx(ramp))


def test_patch_null_ramp_uses_the_default(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    monkeypatch.setattr(
        DistributedOptimizer,
        "_compute_per_buffer_param_layout",
        DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"],
    )
    monkeypatch.setattr(
        pgb, "_compute_default_per_buffer_param_layout", pgb._compute_default_per_buffer_param_layout
    )
    P.patch_ddp_head_bucket(_ramp_ctx(None))  # a null YAML value must not raise


# ------------------------------------------------------------------------------------------------------------
# Virtual pipeline stages: the interleaved schedule's param_sync_func after the early dispatch (CPU)
# ------------------------------------------------------------------------------------------------------------


class _Handle:
    def __init__(self, log):
        self.log = log
        self.waited = False

    def wait(self):
        self.waited = True
        self.log.append(("wait", self))


def _vpp_chunks(monkeypatch, pgb, n_chunks=2, groups_per_chunk=2):
    """Model chunks as the interleaved schedule sees them: Megatron's DDP.start_param_sync over real
    ``_ParamAndGradBucketGroup`` objects (no buckets), with the coalesced all-gather mocked."""
    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel,
    )

    log = []

    @contextlib.contextmanager
    def coalescing_manager(group, async_ops=False):
        h = _Handle(log)
        log.append(("all_gather", h))
        yield h

    monkeypatch.setattr(pgb, "_coalescing_manager", coalescing_manager)
    ddp_config = SimpleNamespace(
        use_distributed_optimizer=True, overlap_param_gather=True, align_param_gather=True
    )
    chunks = []
    for _ in range(n_chunks):
        groups = []
        for _ in range(groups_per_chunk):
            g = pgb._ParamAndGradBucketGroup.__new__(pgb._ParamAndGradBucketGroup)
            g.ddp_config = ddp_config
            g.buckets, g.cached_param_buffer_shard_list = [], []
            g.intra_distributed_optimizer_instance_group = None
            g.intra_distributed_optimizer_instance_size = 2
            g.intra_distributed_optimizer_instance_rank = 0
            g.param_gather_handle, g.param_gather_dispatched = None, False
            g.next_param_gather_bucket_group = None
            g._post_param_sync = lambda: None
            groups.append(g)
        # Forward order is the reverse of the registration order; each group chains to the next forward one.
        for prev, nxt in zip(reversed(groups), list(reversed(groups))[1:]):
            prev.next_param_gather_bucket_group = nxt
        chunk = SimpleNamespace(
            bucket_groups=groups,
            expert_parallel_bucket_groups=[],
            overlap_param_gather_with_optimizer_step=False,
            ddp_config=ddp_config,
        )
        chunk._start_bucket_group_param_sync = lambda bg, force_sync, c=chunk: (
            DistributedDataParallel._start_bucket_group_param_sync(c, bg, force_sync)
        )
        chunk.start_param_sync = lambda *unused, c=chunk, **kw: DistributedDataParallel.start_param_sync(
            c, **kw
        )
        chunks.append(chunk)
    return chunks, log


def _end_of_optimizer_step(chunks):
    """finish_grad_sync clears the dispatch flags before the step; the patch dispatches after it."""
    for c in chunks:
        for g in c.bucket_groups:
            g.param_gather_dispatched = False
    dispatch_param_gathers([g for c in chunks for g in reversed(c.bucket_groups)])


def _interleaved_schedule_start(chunks):
    """schedules.forward_backward_pipelining_with_interleaving: param_sync_func[0] and [1] before any forward."""
    param_sync_func = [c.start_param_sync for c in chunks]  # training.py, align_param_gather
    param_sync_func[0]()
    param_sync_func[1]()


def test_vpp_align_param_gather_asserts_without_the_skip(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    chunks, _ = _vpp_chunks(monkeypatch, pgb)
    _end_of_optimizer_step(chunks)
    with pytest.raises(AssertionError):
        _interleaved_schedule_start(chunks)


def test_vpp_align_param_gather_skips_the_early_dispatched_groups(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    cls = pgb._ParamAndGradBucketGroup
    monkeypatch.setattr(cls, "start_param_sync", skip_dispatched_after_step(cls.start_param_sync))
    monkeypatch.setattr(cls, "finish_param_sync", quiet_next_dispatched_warning(cls.finish_param_sync))
    chunks, log = _vpp_chunks(monkeypatch, pgb)
    groups = [g for c in chunks for g in c.bucket_groups]
    for step in range(3):
        _end_of_optimizer_step(chunks)
        early = {g: g.param_gather_handle for g in groups}
        assert len(log) == len(groups)  # one all-gather per group
        _interleaved_schedule_start(chunks)
        assert len(log) == len(groups)  # nothing dispatched twice
        assert all(g.param_gather_handle is early[g] for g in groups)
        # The forward pre-hooks (align_param_gather: no chaining) wait on exactly those gathers.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for c in chunks:
                for g in reversed(c.bucket_groups):
                    g.finish_param_sync(skip_next_bucket_dispatch=True)
        assert all(h.waited for h in early.values()) and all(g.param_gather_handle is None for g in groups)
        log.clear()

    # A group this patch did not dispatch still goes through Megatron's dispatch (and its assert).
    g = groups[0]
    g.param_gather_dispatched = False
    g._primus_dispatched_after_step = False
    g.start_param_sync()
    assert len(log) == 1
    with pytest.raises(AssertionError):
        g.start_param_sync()
    # A forced sync waits on an early gather instead of skipping it.
    g.param_gather_handle.wait = lambda: log.append("forced wait")
    g._primus_dispatched_after_step = True
    g.start_param_sync(force_sync=True)
    assert log[-1] == "forced wait" and g.param_gather_handle is None


def test_next_dispatched_warning_scoped_to_early_groups(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    cls = pgb._ParamAndGradBucketGroup
    monkeypatch.setattr(cls, "start_param_sync", skip_dispatched_after_step(cls.start_param_sync))
    monkeypatch.setattr(cls, "finish_param_sync", quiet_next_dispatched_warning(cls.finish_param_sync))
    (chunk,), _ = _vpp_chunks(monkeypatch, pgb, n_chunks=1)
    first, second = reversed(chunk.bucket_groups)  # forward order
    # The patch dispatched both early: no warning when the first group's wait finds the next one dispatched.
    dispatch_param_gathers([first, second])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first.finish_param_sync()
    second.finish_param_sync()
    # Megatron dispatched the next group itself (e.g. a forward order that differs from registration): it warns.
    first.param_gather_dispatched = second.param_gather_dispatched = False
    second._primus_dispatched_after_step = False
    first.start_param_sync()
    second.start_param_sync()
    with pytest.warns(UserWarning, match="already been"):
        first.finish_param_sync()


# ------------------------------------------------------------------------------------------------------------
# The patched optimizer step (CPU, mocked collectives)
# ------------------------------------------------------------------------------------------------------------


def _patched_step(monkeypatch, pgb, stub, n=-1):
    """``DistributedOptimizer.step_with_ready_grads`` replaced by ``stub`` and then patched; the class
    attributes are restored after the test."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    cls = pgb._ParamAndGradBucketGroup
    for name in ("start_param_sync", "finish_param_sync"):
        monkeypatch.setattr(cls, name, cls.__dict__[name])
    monkeypatch.setattr(DistributedOptimizer, "step_with_ready_grads", stub)
    args = SimpleNamespace(ddp_param_gather_after_optimizer=n, overlap_param_gather=True)
    P.patch_param_gather_after_step(SimpleNamespace(extra={"module_config": SimpleNamespace(params=args)}))
    return DistributedOptimizer.step_with_ready_grads


def _optimizer(monkeypatch, pgb, chunks, **config):
    """An optimizer that owns every bucket group of ``chunks`` (one stand-in bucket each; the all-gather
    itself is a no-op)."""
    monkeypatch.setattr(pgb, "dist_all_gather_func", lambda *a, **k: None)
    buckets = []
    for c in chunks:
        for g in c.bucket_groups:
            g.buckets = [SimpleNamespace(param_data=torch.zeros(2))]
            g.cached_param_buffer_shard_list = [None]
            buckets += g.buckets
    ddp_config = dict(
        overlap_param_gather=True, use_megatron_fsdp=False, reuse_grad_buf_for_mxfp8_param_ag=False
    )
    ddp_config.update(config.pop("ddp_config", {}))
    return SimpleNamespace(
        model_chunks=chunks,
        buffers=[SimpleNamespace(buckets=buckets)],
        ddp_config=SimpleNamespace(**ddp_config),
        is_stub_optimizer=config.pop("is_stub_optimizer", False),
    )


def test_dispatch_waits_a_stale_gather(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    (chunk,), log = _vpp_chunks(monkeypatch, pgb, n_chunks=1, groups_per_chunk=1)
    (g,) = chunk.bucket_groups
    old = g.param_gather_handle = _Handle(log)
    g.param_gather_dispatched = False
    post = []
    g._post_param_sync = lambda: post.append(1)
    stale = P._STALE[0]
    dispatch_param_gathers([g])
    assert old.waited and len(post) == 1 and P._STALE[0] == stale + 1
    assert g.param_gather_dispatched and g.param_gather_handle is not old


def test_step_drains_a_stale_gather_before_the_optimizer(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    (chunk,), log = _vpp_chunks(monkeypatch, pgb, n_chunks=1)
    opt = _optimizer(monkeypatch, pgb, [chunk])
    first, second = reversed(chunk.bucket_groups)  # forward order
    old = first.param_gather_handle = _Handle(log)  # nothing waited on it
    post = []
    first._post_param_sync = lambda: post.append(1)
    for g in chunk.bucket_groups:
        g.param_gather_dispatched = False  # finish_grad_sync
    seen = []

    def stub(self):
        # The optimizer writes the params here: the old gather must be complete by now.
        seen.append((old.waited, first.param_gather_handle, list(log)))
        return True

    step = _patched_step(monkeypatch, pgb, stub)
    stale = P._STALE[0]
    assert step(opt) is True
    waited, handle_at_step, log_at_step = seen[0]
    assert waited and handle_at_step is None and log_at_step == [("wait", old)]
    assert len(post) == 1 and P._STALE[0] == stale + 1  # drained once; the dispatch guard found nothing
    assert first.param_gather_dispatched and second.param_gather_dispatched
    assert first.param_gather_handle is not old and second.param_gather_handle is not None


def test_step_without_a_success_dispatches_nothing_new(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    (chunk,), log = _vpp_chunks(monkeypatch, pgb, n_chunks=1)
    opt = _optimizer(monkeypatch, pgb, [chunk])
    step = _patched_step(monkeypatch, pgb, lambda self: False)
    assert step(opt) is False
    assert not any(kind == "all_gather" for kind, _ in log)


def test_step_refuses_reuse_grad_buf_for_mxfp8_param_ag(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    (chunk,), _ = _vpp_chunks(monkeypatch, pgb, n_chunks=1)
    opt = _optimizer(monkeypatch, pgb, [chunk], ddp_config=dict(reuse_grad_buf_for_mxfp8_param_ag=True))
    step = _patched_step(monkeypatch, pgb, lambda self: pytest.fail("the step must not run"))
    with pytest.raises(RuntimeError, match="mxfp8"):
        step(opt)


@pytest.mark.parametrize(
    "config", [dict(ddp_config=dict(use_megatron_fsdp=True)), dict(is_stub_optimizer=True)]
)
def test_step_passes_through_for_fsdp_and_stub_optimizers(monkeypatch, config):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    (chunk,), log = _vpp_chunks(monkeypatch, pgb, n_chunks=1)
    opt = _optimizer(monkeypatch, pgb, [chunk], **config)
    sentinel = object()
    step = _patched_step(monkeypatch, pgb, lambda self: sentinel)
    monkeypatch.setattr(P, "dispatch_param_gathers", lambda gs: pytest.fail("no dispatch expected"))
    assert step(opt) is sentinel
    assert not log


def test_forward_groups_per_model_chunk(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import param_and_grad_buffer as pgb

    chunks, _ = _vpp_chunks(monkeypatch, pgb, n_chunks=2, groups_per_chunk=2)
    opt = _optimizer(monkeypatch, pgb, chunks)
    got = P.forward_groups(opt, 1)
    assert got == [list(reversed(c.bucket_groups))[0] for c in chunks]  # one group per chunk, forward order
    assert P.forward_groups(opt, -1) == [g for c in chunks for g in reversed(c.bucket_groups)]


# ------------------------------------------------------------------------------------------------------------
# Real DDP + distributed optimizer (1 GPU): bitwise identical training
# ------------------------------------------------------------------------------------------------------------


def _train(monkeypatch, on, steps=4):
    from megatron.core.distributed import (
        DistributedDataParallel,
        DistributedDataParallelConfig,
    )
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.transformer import TransformerConfig

    monkeypatch.setattr(
        DistributedOptimizer,
        "_compute_per_buffer_param_layout",
        DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"],
    )
    monkeypatch.setattr(
        pgb, "_compute_default_per_buffer_param_layout", pgb._compute_default_per_buffer_param_layout
    )
    monkeypatch.setattr(
        DistributedOptimizer, "step_with_ready_grads", DistributedOptimizer.step_with_ready_grads
    )
    # patch_param_gather_after_step assigns these on the class directly.
    for name in ("start_param_sync", "finish_param_sync"):
        monkeypatch.setattr(pgb._ParamAndGradBucketGroup, name, pgb._ParamAndGradBucketGroup.__dict__[name])
    dispatched = []
    if on:
        args = SimpleNamespace(
            ddp_head_bucket_size=500,
            ddp_head_bucket_ramp=2.0,
            ddp_param_gather_after_optimizer=-1,
            overlap_param_gather=True,
        )
        ctx = SimpleNamespace(extra={"module_config": SimpleNamespace(params=args)})
        P.patch_ddp_head_bucket(ctx)
        assert P._gather_after_optimizer_enabled(ctx)
        P.patch_param_gather_after_step(ctx)
        orig_dispatch = P.dispatch_param_gathers
        monkeypatch.setattr(
            P, "dispatch_param_gathers", lambda gs: (dispatched.append(len(gs)), orig_dispatch(gs))
        )

    torch.manual_seed(0)
    layers = [torch.nn.Linear(32, 32, bias=True) for _ in range(8)]
    module = torch.nn.Sequential(*layers).to(device="cuda", dtype=torch.bfloat16)
    ddp_config = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        bucket_size=4000,
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, module
    )
    opt = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-2,
            bf16=True,
            use_distributed_optimizer=True,
            use_precision_aware_optimizer=True,
            main_params_dtype=torch.float32,
            main_grads_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
        ),
        [model],
    )
    bucket_sizes = [sum(p.numel() for p in b.params_list) for buf in model.buffers for b in buf.buckets]
    g = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(steps):
        model.zero_grad_buffer()
        opt.zero_grad()
        x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16, generator=g)
        model(x).float().pow(2).mean().backward()
        model.finish_grad_sync()
        ok, _, _ = opt.step()
        assert ok
    model(torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16))  # the last step's gathers land
    torch.cuda.synchronize()
    return [p.detach().clone() for p in module.parameters()], bucket_sizes, dispatched


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_ddp_distopt_training_bitwise(monkeypatch, init_parallel_state):
    pytest.importorskip("transformer_engine")
    with monkeypatch.context() as m:
        ref, ref_buckets, _ = _train(m, on=False)
    stale = P._STALE[0]
    with monkeypatch.context() as m:
        got, got_buckets, dispatched = _train(m, on=True)
    assert P._STALE[0] == stale  # every early gather was consumed by the next forward
    # 8 layers of 32*32 + 32 = 1056 elements, buckets of 4000: Megatron's first-forward bucket is the
    # remainder; with a 500-element head and ramp 2 (cuts at 500, 1500, 3500, then every 4000) the first layer
    # has a bucket of its own and the remainder moves to the tail.
    assert len(got_buckets) > len(ref_buckets) and sum(got_buckets) == sum(ref_buckets) == 8 * 1056
    assert got_buckets[-1] == 1056 and ref_buckets[-1] != 1056
    assert dispatched and all(n > 0 for n in dispatched)  # the after-step dispatches ran
    for r, g_ in zip(ref, got):
        assert torch.equal(r, g_)


# ------------------------------------------------------------------------------------------------------------
# Data parallel: every rank dispatches the same gathers
# ------------------------------------------------------------------------------------------------------------


def test_forward_groups_rank_invariant():
    """Which bucket groups an optimizer gathers after its step must not depend on the rank: under the
    distributed optimizer ``model_param_gbuf_map`` holds only the params with a local shard, so a group whose
    params all sit in another rank's shard is still this optimizer's (the DP 8 hang)."""

    class _G:
        def __init__(self, buckets, params):
            self.buckets, self.params = buckets, set(params)

    b_dense, b_tiny, b_expert = object(), object(), object()
    p_dense, p_tiny, p_expert = torch.zeros(4), torch.zeros(1), torch.zeros(2)
    dense, tiny, expert = _G([b_dense], [p_dense]), _G([b_tiny], [p_tiny]), _G([b_expert], [p_expert])
    chunk = SimpleNamespace(bucket_groups=[dense, tiny], expert_parallel_bucket_groups=[expert])
    opt = SimpleNamespace(
        model_chunks=[chunk],
        buffers=[SimpleNamespace(buckets=[b_dense, b_tiny])],
        model_param_gbuf_map={p_dense: (0, None, 0)},  # this rank owns no shard of the tiny group
    )
    assert P.forward_groups(opt, -1) == [tiny, dense]  # forward order, the tiny group kept
    assert P.forward_groups(opt, 1) == [tiny]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_ddp_distopt_dp2_dispatch_and_bitwise():
    """2-GPU torchrun repro: with the ramp and ``ddp_param_gather_after_optimizer -1`` every DP rank dispatches
    the same after-step gathers and the parameters match the unpatched run bitwise (60 s NCCL timeout)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("transformer_engine")
    from tests.utils import isolated_torchrun_env

    root = Path(__file__).resolve().parents[4]
    worker = Path(__file__).with_name("ddp_head_bucket_dp2_worker.py")
    env = isolated_torchrun_env()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "third_party" / "Megatron-LM"), env.get("PYTHONPATH", "")]
    )
    # Only pick two GPUs when the environment has not already selected devices: ROCm aborts when
    # HIP_VISIBLE_DEVICES (set by CI runners and schedulers) and CUDA_VISIBLE_DEVICES disagree.
    if not any(k in env for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        env["CUDA_VISIBLE_DEVICES"] = "0,1"
    torchrun = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2"]
    proc = subprocess.run(
        torchrun + [str(worker), "--timeout-s", "60"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "[dp2] PASS" in out, out[-6000:]
