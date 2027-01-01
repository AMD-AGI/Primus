###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""2-process gloo (CPU) runs of ``sharding: zero1_flat`` with ``all_gather_backend: rccl_sdma`` on a tiny Flux, with a fake
symmetric-memory pool (``fake_symm_mem.py``: the pool, the rendezvous and the zero-CTA twin are stand-ins, the gather is
the real gloo ``all_gather_into_tensor``). Cases (``run(case=...)``); rank 0 prints ``RES`` lines:

* ``bitwise``: three training steps of the in-place path (every bucket gathers in place, the wrap units' buckets from the
  pool on the twin group) against three steps of today's out-of-place path (the shard goes through ``shard_buf``), from the
  same initial weights on the same data: the losses, the gradient norms, every bucket's ``param_buf`` and every master
  shard are bit-equal after every step. The collectives are checked on the way: every all-gather's input is the rank's
  chunk of the output (rank 1's chunk is not the start of the buffer), selected buckets gather on the twin group and the
  others on the data-parallel group, one rendezvous per selected buffer at build and none later, one all-gather per
  bucket per step. No "modified by an inplace operation" error: the steps run forward and backward after the in-place
  copies.
* ``initsync``: ranks that start from different weights have identical resident weights after the build with the pool.
"""

import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import flat_worker
from tests.unit_tests.backends.diffusion.diffusers.distributed.fake_symm_mem import (
    FakeSymm,
)

SDMA = {
    "all_gather_backend": "rccl_sdma",
    "sdma_modules": ["single_transformer_blocks", "transformer_blocks"],
}
# the smallest cap: every run (one wrap unit, or one top-level module) is a bucket of its own, so no bucket mixes a selected
# unit with the root or tail parameters (the default cap packs the tail with the last tiny unit)
LAYOUT = {"flat_bucket_size_mb": 0.0001}
STEPS = 3


def run(rank, world, port, case, result_dir, arg=None):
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
            {"bitwise": _bitwise, "initsync": _initsync}[case](rank, world, pm, result_dir, arg)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spy_all_gathers():
    """Wrap ``dist.all_gather_into_tensor``; returns the list the calls are appended to."""
    calls = []
    real = dist.all_gather_into_tensor

    def spy(out, inp, group=None, async_op=False, **kwargs):
        calls.append((out.data_ptr(), inp.data_ptr(), inp.numel(), group))
        return real(out, inp, group=group, async_op=async_op, **kwargs)

    dist.all_gather_into_tensor = spy
    return calls, lambda: setattr(dist, "all_gather_into_tensor", real)


def _steps(eng, rank, world):
    """Three steps; per step the loss, the gradient norm and a copy of every bucket's ``param_buf`` and master shard."""
    flat = eng._flat()
    states = []
    for step in range(STEPS):
        loss, gn = flat_worker._train_step(eng, rank, world, step)
        flat.wait_param_sync()
        states.append(
            (
                float(loss),
                float(gn),
                [b.param_buf.clone() for b in flat.buckets],
                [b.master.clone() for b in flat.buckets],
            )
        )
    return states


def _bitwise(rank, world, pm, result_dir, arg):
    # today's out-of-place path: no backend, no pool
    ref_eng = flat_worker._engine(pm, parallel_extra=LAYOUT)
    assert not ref_eng._flat()._inplace and ref_eng._flat()._sdma_buckets == 0
    ref = _steps(ref_eng, rank, world)
    del ref_eng

    fake = FakeSymm()
    with fake.install():
        calls, restore = _spy_all_gathers()
        try:
            eng = flat_worker._engine(pm, parallel_extra={**SDMA, **LAYOUT})
            flat = eng._flat()
            twin = fake.twin(pm.dp_group)
            n = len(flat.buckets)
            chosen = {b.index for b in flat.buckets if b.param_buf.data_ptr() in fake.pooled}
            assert flat._inplace and flat._sdma_buckets == len(chosen) and 0 < len(chosen) < n, (
                flat._sdma_buckets,
                n,
            )
            # the pool holds the selected buckets' param_buf and nothing else; one rendezvous each, on the twin, at build
            assert fake.pooled == {flat.buckets[i].param_buf.data_ptr() for i in chosen}
            assert [r[0] for r in fake.rendezvoused] == [
                flat.buckets[i].param_buf.data_ptr() for i in sorted(chosen)
            ]
            assert all(r[2] == twin.group_name for r in fake.rendezvoused)
            assert [g is twin for g in flat._ag_group] == [b.index in chosen for b in flat.buckets]
            build_calls = len(calls)
            assert build_calls == n  # the build's own gather: one per bucket, in place
            states = _steps(eng, rank, world)
            assert len(fake.rendezvoused) == len(chosen)  # none after the build
            step_calls = calls[build_calls:]
            assert (
                len(step_calls) == STEPS * n
                and flat.stats["ag"] == STEPS * n
                and flat.stats["rs"] == STEPS * n
            )
            for k, (out, inp, numel, grp) in enumerate(step_calls):
                b = flat.buckets[n - 1 - (k % n)]  # the last bucket first, every step
                assert out == b.param_buf.data_ptr(), k
                assert (
                    inp == out + flat.dp_rank * b.shard * 2 and numel == b.shard
                ), k  # the rank's chunk, in place
                assert inp != b.shard_buf.data_ptr()
                assert grp is (twin if b.index in chosen else pm.dp_group), k
        finally:
            restore()

    for step, ((l0, g0, p0, m0), (l1, g1, p1, m1)) in enumerate(zip(ref, states)):
        assert l0 == l1 and g0 == g1, (step, l0, l1, g0, g1)
        for k, (a, b) in enumerate(zip(p0, p1)):
            assert torch.equal(a, b), (step, k, "param_buf")
        for k, (a, b) in enumerate(zip(m0, m1)):
            assert torch.equal(a, b), (step, k, "master")
    flat_worker.say(
        rank,
        f"bitwise world={world} buckets={n} sdma_buckets={len(chosen)} steps={STEPS}",
        "losses/grad norms/param_buf/masters bit-equal to the out-of-place path",
        f"rendezvous={len(fake.rendezvoused)} ag={flat.stats['ag']}",
    )
    dist.barrier()


def _initsync(rank, world, pm, result_dir, arg):
    own = flat_worker._init_state(rank)
    name = next(iter(own))
    differs = not flat_worker._same_on_all_ranks(own[name])
    if rank != 0:
        assert differs, "the ranks must start from different weights for this case to mean anything"
    fake = FakeSymm()
    with fake.install():
        eng = flat_worker._engine(pm, init_seed=rank, parallel_extra={**SDMA, **LAYOUT})
        flat = eng._flat()
        assert flat._inplace and flat.stats == {"rs": 0, "ag": 0, "waits": 0}
        assert all(b.ag_work is None for b in flat.buckets)
        masters = flat.full_masters()
        for info in flat.params:
            assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16)), info.name
            assert flat_worker._same_on_all_ranks(info.param.data), info.name
        loss, gn = flat_worker._train_step(eng, rank, world, 0)
        assert torch.isfinite(torch.as_tensor(float(loss))) and gn == gn
    flat_worker.say(
        rank, f"initsync_sdma world={world}: identical resident weights after the in-place build gather"
    )
    dist.barrier()
