###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2-process gloo (CPU, fp32) runs of ``primus_diffusion_parallel.sharding`` on the tiny Wan.

Cases (``run(case=...)``):

* ``equivalence``: ddp / zero1 / zero2 / zero3 each train 10 steps; the data-parallel mean loss of every step equals
  the single-process run's (``rtol 1e-5``) and the final parameters agree. The single-process reference runs in the
  same process on a one-rank layout without a device mesh (no hook wraps), one optimizer step on the mean of the
  per-sample gradients.
* ``accumulation``: DDP with ``grad_accum=4`` and ``engine.no_sync()`` on the non-final micro-batches makes one
  gradient all-reduce per step (counted by a comm hook) and trains like one micro-batch of 4x the size.
* ``ddp_ac_skip``: DDP with ``activation_checkpointing`` and ``activation_checkpointing_skip_last_blocks: 1`` trains 3
  steps with the data-parallel mean loss equal to the single-process run's (``rtol 1e-5``).
* ``ddp_options``: DDP with the hygiene defaults (``gradient_as_bucket_view``, ``parameters_as_bucket_view`` for zero1)
  gives bit-identical losses and weights to the previous DDP (those kwargs dropped) and equals the single-process run;
  a tiny ``ddp_bucket_cap_mb`` splits the reduce into several buckets without changing the result.
* ``ddp_bf16_hook``: ``reduce_dtype: bfloat16`` makes every DDP gradient bucket go through ``bf16_compress_hook``.
* ``zero1_resume``: a zero1 checkpoint at step 5 (consolidated on rank 0, written synchronously) restores exactly:
  steps 6-10 of a fresh engine are bit-equal to the uninterrupted run.
"""

import contextlib
import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _loss,
    _sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

LR = 1e-3
STEPS = 10
BF16_LOSS_RTOL = 1e-3  # bf16 gradient rounding: close, not identical (CPU noise margin; the bf16 mean is asserted exactly elsewhere)
VARIANTS = (("ddp", "torch"), ("ddp", "auto"), ("zero1", "torch"), ("zero2", "torch"), ("zero3", "torch"))


def run(rank, world, port, case, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        pm = build_mesh(resolve_dims(world), "cpu")
        try:
            {
                "equivalence": _equivalence,
                "accumulation": _accumulation,
                "zero1_resume": _zero1_resume,
                "ddp_ac_skip": _ddp_ac_skip,
                "ddp_options": _ddp_options,
                "ddp_bf16_hook": _ddp_bf16_hook,
                "ddp_bf16_matrix": _ddp_bf16_matrix,
                "ddp_engine_to_guard": _ddp_engine_to_guard,
            }[case](rank, world, pm, result_dir)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _engine(sharding, impl, pm, mesh_on=True, parallel_extra=None):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    options.load(
        {
            "primus_diffusion_parallel": {"sharding": sharding, **(parallel_extra or {})},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    # without a device mesh no hook wraps; the engine still wants a layout when it runs on several ranks
    set_parallel_mesh(pm if mesh_on else ParallelMesh(ParallelDims(), None))
    torch.manual_seed(0)
    model = tm.TinyWan(**dict(tm.WAN_CONFIG, num_attention_heads=2))
    cfg = EngineConfig(lr=LR, max_grad_norm=0.05, device="cpu", optimizer_impl=impl)
    engine = DiffusersEngine(model, cfg)
    engine.initialize()
    return engine


def _full(p):
    return (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone()


def _params(engine):
    return {n: _full(p) for n, p in engine.module.named_parameters()}


def _equivalence(rank, world, pm, result_dir):
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.optim import ZeroRedundancyOptimizer

    from primus.backends.diffusion.diffusers.distributed.ddp import ddp_of

    ref = _engine("zero3", "torch", pm, mesh_on=False)  # no device mesh: a plain single-process engine
    assert not ref._is_ddp() and not ref._is_fsdp()
    ref_losses = []
    for step in range(STEPS):
        ref.optimizer_zero_grad()
        mean = 0.0
        for d in range(world):  # the reference sees every data-parallel rank's sample
            out = ref.forward_backward_batch(_sample(step * world + d), _loss, loss_scale=1.0 / world)
            mean += out["loss"] / world
        ref.optimizer_step()
        ref_losses.append(mean)
    ref_params = _params(ref)

    for sharding, impl in VARIANTS:
        engine = _engine(sharding, impl, pm)
        if sharding in ("ddp", "zero1"):
            assert engine._is_ddp() and not engine._is_fsdp(), sharding
            assert ddp_of(engine.module) is not None
            assert not any(hasattr(p, "full_tensor") for p in engine.module.parameters()), "DTensor under DDP"
            assert isinstance(engine.optimizer, ZeroRedundancyOptimizer) == (sharding == "zero1")
        else:
            assert isinstance(engine._base_model(), FSDPModule) and not engine._is_ddp(), sharding
        losses = []
        for step in range(STEPS):
            engine.optimizer_zero_grad()
            out = engine.forward_backward_batch(_sample(step * world + rank), _loss)
            engine.optimizer_step()
            losses.append(out["loss"])
        for step, (a, b) in enumerate(zip(losses, ref_losses)):
            assert abs(a - b) <= 1e-5 * abs(b), (sharding, impl, step, a, b)
        got = _params(engine)
        bad = [
            (n, float((got[n] - ref_params[n]).abs().max()))
            for n in got
            if not torch.allclose(got[n], ref_params[n], rtol=1e-4, atol=1e-5)
        ]
        assert not bad, (sharding, impl, bad[:3])
        if sharding in ("ddp", "zero1"):  # replicas are identical across ranks
            for n, t in got.items():
                other = t.clone()
                dist.broadcast(other, src=0)
                assert torch.equal(other, t), (sharding, n)
        dist.barrier()


def _cat(samples):
    first = samples[0]
    if torch.is_tensor(first):
        return torch.cat(samples, dim=0)
    if isinstance(first, dict):
        return {k: _cat([s[k] for s in samples]) for k in first}
    return first


class _Counter:
    def __init__(self):
        self.calls = 0


def _count_allreduces(engine):
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    from primus.backends.diffusion.diffusers.distributed.ddp import ddp_of

    counter = _Counter()

    def hook(state, bucket):
        counter.calls += 1
        return default_hooks.allreduce_hook(state, bucket)

    ddp_of(engine.module).register_comm_hook(None, hook)
    return counter


def _accumulation(rank, world, pm, result_dir):
    accum, steps = 4, 3

    def sample(i):
        return _sample(i)

    # variant 1: grad_accum = 4 micro-batches, no_sync on the first three (the loop's contract)
    engine = _engine("ddp", "torch", pm)
    counter = _count_allreduces(engine)
    accum_losses = []
    for step in range(steps):
        engine.optimizer_zero_grad()
        loss = 0.0
        for micro in range(accum):
            ctx = engine.no_sync() if micro < accum - 1 else contextlib.nullcontext()
            with ctx:
                out = engine.forward_backward_batch(
                    sample((step * accum + micro) * world + rank), _loss, loss_scale=1.0 / accum
                )
            loss += out["loss"] / accum
        engine.optimizer_step()
        accum_losses.append(loss)
    assert counter.calls == steps, counter.calls  # one bucket, one all-reduce per step (not per micro-batch)
    accum_params = _params(engine)

    # control: without no_sync every micro-batch reduces (the counter counts)
    engine_all = _engine("ddp", "torch", pm)
    counter_all = _count_allreduces(engine_all)
    engine_all.optimizer_zero_grad()
    for micro in range(accum):
        engine_all.forward_backward_batch(sample(micro * world + rank), _loss, loss_scale=1.0 / accum)
    assert counter_all.calls == accum, counter_all.calls

    # variant 2: grad_accum = 1 at 4x the micro-batch (the same samples, concatenated)
    big = _engine("ddp", "torch", pm)
    counter_big = _count_allreduces(big)
    big_losses = []
    for step in range(steps):
        big.optimizer_zero_grad()
        batch = _cat([sample((step * accum + m) * world + rank) for m in range(accum)])
        out = big.forward_backward_batch(batch, _loss)
        big.optimizer_step()
        big_losses.append(out["loss"])
    assert counter_big.calls == steps
    # the accumulated loss is the mean of this rank's micro-batch losses; compare it with the dp mean of the 4x
    # batch loss: reduce the accumulated value the same way
    for step, (a, b) in enumerate(zip(accum_losses, big_losses)):
        t = torch.tensor([a], dtype=torch.float64)
        dist.all_reduce(t)
        assert abs(float(t) / world - b) <= 1e-5 * abs(b), (step, float(t) / world, b)
    big_params = _params(big)
    for n, t in accum_params.items():
        assert torch.allclose(t, big_params[n], rtol=1e-4, atol=1e-5), n


def _train(engine, rank, world, first, last):
    losses = []
    for step in range(first, last):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * world + rank), _loss)
        engine.optimizer_step()
        engine.lr_scheduler_step()
        losses.append(out["loss"])
    return losses


def _zero1_resume(rank, world, pm, result_dir):
    path = os.path.join(result_dir, "ckpt")
    straight = _engine("zero1", "torch", pm)
    straight_losses = _train(straight, rank, world, 0, STEPS)
    straight_params = _params(straight)

    first = _engine("zero1", "torch", pm)
    assert first._is_zero1()
    _train(first, rank, world, 0, 5)
    try:
        first.save_checkpoint(path, global_step=5, async_save=True)
        raise AssertionError("zero1 must refuse an async save")
    except ValueError as exc:
        assert "zero1" in str(exc)
    first.save_checkpoint(path, global_step=5)  # synchronous: consolidate, rank 0 writes
    assert os.path.exists(os.path.join(path, "COMPLETE"))
    assert os.path.exists(os.path.join(path, first.ZERO1_FILE))

    second = _engine("zero1", "torch", pm)
    # a different starting point: the load must restore everything, not rely on the same init
    with torch.no_grad():
        for p in second.module.parameters():
            p.add_(1.0)
    meta = second.load_checkpoint(path)
    assert meta["global_step"] == 5
    losses = _train(second, rank, world, 5, STEPS)
    assert losses == straight_losses[5:], (losses, straight_losses[5:])
    got = _params(second)
    assert all(torch.equal(got[n], straight_params[n]) for n in got)


def _ddp_ac_skip(rank, world, pm, result_dir):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    steps = 3
    ref = _engine("zero3", "torch", pm, mesh_on=False)
    ref_losses = []
    for step in range(steps):
        ref.optimizer_zero_grad()
        mean = 0.0
        for d in range(world):
            out = ref.forward_backward_batch(_sample(step * world + d), _loss, loss_scale=1.0 / world)
            mean += out["loss"] / world
        ref.optimizer_step()
        ref_losses.append(mean)

    engine = _engine(
        "ddp",
        "torch",
        pm,
        parallel_extra={"activation_checkpointing": True, "activation_checkpointing_skip_last_blocks": 1},
    )
    assert engine._is_ddp()
    units = [m for m in engine.module.modules() if isinstance(m, CheckpointWrapper)]
    n_blocks = len(engine._base_model().activation_checkpoint_units())
    assert n_blocks >= 2 and len(units) == n_blocks - 1, (len(units), n_blocks)
    for step in range(steps):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * world + rank), _loss)
        engine.optimizer_step()
        assert abs(out["loss"] - ref_losses[step]) <= 1e-5 * abs(ref_losses[step]), (
            step,
            out["loss"],
            ref_losses[step],
        )


@contextlib.contextmanager
def _previous_ddp():
    """``DistributedDataParallel`` as it was built before the hygiene change: no bucket-view kwargs (DDP and ZeroRedundancyOptimizer)."""
    import torch.nn.parallel as nnp

    from primus.backends.diffusion.diffusers.distributed import ddp as ddp_mod

    real = nnp.DistributedDataParallel

    class Previous(real):
        def __init__(self, *a, **k):
            k.pop("gradient_as_bucket_view")
            k.pop("bucket_cap_mb", None)  # unset in the defaults: not passed at all
            super().__init__(*a, **k)

    import torch.distributed.optim as dopt

    real_zero = dopt.ZeroRedundancyOptimizer

    class PreviousZero(real_zero):
        def __init__(self, *a, **k):
            k["parameters_as_bucket_view"] = False  # the previous zero1: per-parameter broadcast
            super().__init__(*a, **k)

    nnp.DistributedDataParallel = Previous
    dopt.ZeroRedundancyOptimizer = PreviousZero
    try:
        yield ddp_mod
    finally:
        nnp.DistributedDataParallel = real
        dopt.ZeroRedundancyOptimizer = real_zero


def _run_steps(engine, rank, world, steps):
    out_losses = []
    for step in range(steps):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * world + rank), _loss)
        engine.optimizer_step()
        out_losses.append(out["loss"])
    return out_losses


def _ddp_options(rank, world, pm, result_dir):
    from primus.backends.diffusion.diffusers.distributed.ddp import ddp_of

    steps = 5
    for sharding in ("ddp", "zero1"):
        with _previous_ddp():
            old = _engine(sharding, "torch", pm)
            old_losses = _run_steps(old, rank, world, steps)
            old_params = _params(old)
        new = _engine(sharding, "torch", pm)
        assert ddp_of(new.module).gradient_as_bucket_view is True
        assert getattr(new.optimizer, "parameters_as_bucket_view", None) == (
            True if sharding == "zero1" else None
        )
        new_losses = _run_steps(new, rank, world, steps)
        assert new_losses == old_losses, (sharding, new_losses, old_losses)
        new_params = _params(new)
        assert all(torch.equal(new_params[n], old_params[n]) for n in new_params), sharding

        small = _engine(sharding, "torch", pm, parallel_extra={"ddp_bucket_cap_mb": 0.001})
        counter = _count_allreduces(small)
        small_losses = _run_steps(small, rank, world, steps)
        assert counter.calls > steps, (sharding, counter.calls)  # more than one bucket per step
        for a, b in zip(small_losses, old_losses):
            assert abs(a - b) <= 1e-5 * abs(b), (sharding, a, b)
        sp = _params(small)
        assert all(torch.allclose(sp[n], old_params[n], rtol=1e-4, atol=1e-5) for n in sp), sharding


def _ddp_bf16_hook(rank, world, pm, result_dir):
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    steps = 4
    seen = []
    real = default_hooks.bf16_compress_hook

    def spy(state, bucket):
        seen.append(bucket.buffer().dtype)
        return real(state, bucket)

    default_hooks.bf16_compress_hook = spy
    try:
        engine = _engine("ddp", "torch", pm, parallel_extra={"reduce_dtype": "bfloat16"})
        bf16_losses = _run_steps(engine, rank, world, steps)
    finally:
        default_hooks.bf16_compress_hook = real
    assert len(seen) == steps and set(seen) == {torch.float32}, seen
    assert all(p.grad is None or p.grad.dtype == torch.float32 for p in engine.module.parameters())
    ref = _engine("ddp", "torch", pm)  # default reduce_dtype: fp32 all-reduce, bf16 hook not registered
    ref_losses = _run_steps(ref, rank, world, steps)
    for a, b in zip(bf16_losses, ref_losses):
        assert abs(a - b) <= BF16_LOSS_RTOL * abs(b), (a, b)  # bf16 gradient rounding: close, not identical


def _spy_bf16_hook(seen):
    """Replace torch's ``bf16_compress_hook`` by a spy that records the bucket dtypes; returns the restore function."""
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    real = default_hooks.bf16_compress_hook

    def spy(state, bucket):
        seen.append(bucket.buffer().dtype)
        return real(state, bucket)

    default_hooks.bf16_compress_hook = spy

    def restore():
        default_hooks.bf16_compress_hook = real

    return restore


def _bf16_mean(local_grads, world):
    """The bf16 hook by hand, in torch's order (``_compress_hook``): each gradient is cast to bf16, then divided by the
    world size in bf16; the parts are summed in bf16. Valid at any world size."""
    total = None
    for g in local_grads:
        part = g.to(torch.bfloat16).div_(world)
        total = part if total is None else total + part
    return total.to(torch.float32)


def _gather_local(grad):
    out = [torch.zeros_like(grad) for _ in range(dist.get_world_size())]
    dist.all_gather(out, grad.contiguous())
    return out


def _ddp_bf16_matrix(rank, world, pm, result_dir):
    """The bf16 hook with zero1 and with gradient accumulation (``no_sync``): one reduce per step, fp32 buckets and
    gradients, and the reduced gradient equals the bf16 mean of the ranks' fp32 local gradients computed by hand.
    """
    extra = {"reduce_dtype": "bfloat16"}
    accum = 3
    for sharding in ("ddp", "zero1"):
        # reduced gradients of one step of `accum` micro-batches, no_sync on all but the last
        seen = []
        restore = _spy_bf16_hook(seen)
        try:
            engine = _engine(sharding, "torch", pm, parallel_extra=extra)
            engine.optimizer_zero_grad()
            for micro in range(accum):
                ctx = engine.no_sync() if micro < accum - 1 else contextlib.nullcontext()
                with ctx:
                    engine.forward_backward_batch(
                        _sample(micro * world + rank), _loss, loss_scale=1.0 / accum
                    )
        finally:
            restore()
        assert seen == [torch.float32], (
            sharding,
            seen,
        )  # one bucket, one bf16 reduce per step (not per micro-batch)
        reduced = {
            n: p.grad.detach().clone() for n, p in engine.module.named_parameters() if p.grad is not None
        }
        assert reduced and all(g.dtype == torch.float32 for g in reduced.values()), sharding

        # reference: the same micro-batches with no reduce at all (every micro-batch under no_sync): local fp32 grads
        ref = _engine(sharding, "torch", pm)
        ref.optimizer_zero_grad()
        for micro in range(accum):
            with ref.no_sync():
                ref.forward_backward_batch(_sample(micro * world + rank), _loss, loss_scale=1.0 / accum)
        for n, p in ref.module.named_parameters():
            if p.grad is None:
                continue
            expected = _bf16_mean(_gather_local(p.grad.detach().clone()), world)
            assert torch.equal(reduced[n], expected), (sharding, n, (reduced[n] - expected).abs().max())

        # optimizer step on the reduced grads, then a few more steps: every rank keeps identical weights (zero1
        # broadcasts each partition's update) and the loss stays close to the fp32-reduce run
        engine.optimizer_step()
        for n, t in _params(engine).items():
            gathered = _gather_local(t)
            assert all(torch.equal(gathered[0], g) for g in gathered), (sharding, n)

    # training: zero1 + bf16 hook is called once per step and tracks the zero1 fp32-reduce run
    seen = []
    restore = _spy_bf16_hook(seen)
    try:
        bf16 = _engine("zero1", "torch", pm, parallel_extra=extra)
        bf16_losses = _run_steps(bf16, rank, world, 4)
    finally:
        restore()
    assert seen == [torch.float32] * 4, seen
    fp32 = _engine("zero1", "torch", pm)
    fp32_losses = _run_steps(fp32, rank, world, 4)
    for a, b in zip(bf16_losses, fp32_losses):
        assert abs(a - b) <= BF16_LOSS_RTOL * abs(b), (a, b)


def _ddp_engine_to_guard(rank, world, pm, result_dir):
    """``DiffusersEngine.to`` (a device move rebinds ``param.data``) is refused under ddp / zero1; zero1 also refuses
    trainable parameters of mixed dtypes (the flat per-rank bucket assumes one)."""
    import pytest

    for sharding in ("ddp", "zero1"):
        engine = _engine(sharding, "torch", pm)
        before = {n: p.data_ptr() for n, p in engine.module.named_parameters()}
        with pytest.raises(NotImplementedError, match=f"sharding {sharding}"):
            engine.to("cpu")
        with pytest.raises(NotImplementedError, match="not supported"):
            engine.to("cpu", model=True, optimizer=False, grad=False)
        assert {n: p.data_ptr() for n, p in engine.module.named_parameters()} == before  # nothing was moved
        engine.to("cpu", model=False, optimizer=True, grad=False)  # optimizer-state-only moves stay allowed

    # the move must reach the state that exists: zero1's lives in ``optimizer.optim``, not in ``optimizer.state``
    # (device "meta" differs from the cpu run, so a no-op move is visible)
    for sharding in ("ddp", "zero1"):
        engine = _engine(sharding, "torch", pm)
        _run_steps(engine, rank, world, 1)
        inner = getattr(engine.optimizer, "optim", engine.optimizer)
        tensors = [v for st in inner.state.values() for v in st.values() if torch.is_tensor(v)]
        assert tensors and all(t.device.type == "cpu" for t in tensors), sharding
        engine.to("meta", model=False, optimizer=True, grad=False)
        assert all(
            v.device.type == "meta" for st in inner.state.values() for v in st.values() if torch.is_tensor(v)
        ), sharding

    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig

    for sharding, raises in (("ddp", False), ("zero1", True)):
        options.load(
            {
                "primus_diffusion_parallel": {"sharding": sharding},
                "primus_diffusion_attention": {"backend": "sdpa"},
            }
        )
        set_parallel_mesh(pm)
        model = tm.TinyWan(**dict(tm.WAN_CONFIG, num_attention_heads=2))
        first = next(model.parameters())
        first.data = first.data.to(torch.bfloat16)
        engine = DiffusersEngine(model, EngineConfig(lr=LR, device="cpu", optimizer_impl="torch"))
        if raises:
            with pytest.raises(ValueError, match="one dtype"):
                engine.initialize()
        else:
            engine.initialize()
