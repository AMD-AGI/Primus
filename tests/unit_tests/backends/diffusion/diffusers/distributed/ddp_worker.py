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
