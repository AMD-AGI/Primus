###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_local_adamw_fsdp_cpu.py`` (gloo, CPU, 2 ranks): ``LocalShardAdamW`` on real FSDP2 DTensors.

The model has a 7-row weight (uneven 4 + 3 shards) and a 1-row bias (rank 1 holds an EMPTY shard), so the
local-shard update is exercised on uneven and empty shards. References: ``torch.optim.AdamW(fused=True)`` on the same
DTensors (DTensor dispatch; independent of our code) and the native ``LocalShardAdamW`` (read-only import; skipped
when the native package cannot be imported). Params and every Adam state tensor must be bitwise equal after 5 steps,
with no clipping and with clipping (local clip helper versus ``clip_grad_norm_``).
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
from primus.backends.diffusion.diffusers.engine.local_adamw import (
    LocalShardAdamW,
    clip_grads_with_norm_local_,
)

KW = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(5, 7), torch.nn.Linear(7, 1), torch.nn.Linear(1, 5)]
        )

    def forward(self, x):
        for b in self.blocks:
            x = torch.tanh(b(x))
        return x.pow(2).mean()

    def fsdp_wrap_units(self):
        return list(self.blocks)


def _build(mesh):
    torch.manual_seed(0)
    m = Toy()
    pmesh = SimpleNamespace(fsdp_mesh=mesh, dims=SimpleNamespace(cp=1), dp_size=dist.get_world_size())
    apply_fsdp(m, pmesh)
    return m


def _train(m, opt, steps, clip):
    for i in range(steps):
        g = torch.Generator().manual_seed(7 + i + 31 * dist.get_rank())
        opt.zero_grad(set_to_none=True)
        m(torch.randn(3, 5, generator=g) * 3).backward()
        params = [p for p in m.parameters() if p.grad is not None]
        if clip == "local":
            norm = torch.nn.utils.get_total_norm([p.grad for p in params], 2.0, foreach=True).full_tensor()
            clip_grads_with_norm_local_(params, 0.01, norm)
        elif clip == "torch":
            torch.nn.utils.clip_grad_norm_(params, 0.01)
        opt.step()


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _assert_same(pa, oa, pb, ob, what):
    for p, q in zip(pa, pb):
        assert torch.equal(_local(p), _local(q)), f"{what}: parameter differs"
        for k in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(_local(oa.state[p][k]), _local(ob.state[q][k])), f"{what}: state {k} differs"


def run(rank, world, port, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run(result_dir)
    finally:
        dist.destroy_process_group()


def _run(result_dir):
    from torch.distributed.tensor import DTensor

    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    try:
        from primus.backends.diffusion.optim.flux_local_adamw import (
            LocalShardAdamW as NativeLocalShardAdamW,
        )
    except ImportError:
        NativeLocalShardAdamW = None
    checked = []
    for clip_ours, clip_ref in ((None, None), ("local", "torch")):
        ours, ref = _build(mesh), _build(mesh)
        assert all(isinstance(p, DTensor) for p in ours.parameters())
        oa = LocalShardAdamW(ours.parameters(), **KW)
        ob = torch.optim.AdamW(ref.parameters(), fused=True, **KW)
        _train(ours, oa, 5, clip_ours)
        _train(ref, ob, 5, clip_ref)
        _assert_same(
            list(ours.parameters()), oa, list(ref.parameters()), ob, f"vs torch fused clip={clip_ours}"
        )
        checked.append(f"torch-fused clip={clip_ours}")
        if NativeLocalShardAdamW is not None:
            nat = _build(mesh)
            on = NativeLocalShardAdamW(nat.parameters(), **KW)
            _train(nat, on, 5, clip_ours)
            _assert_same(
                list(ours.parameters()), oa, list(nat.parameters()), on, f"vs native clip={clip_ours}"
            )
            checked.append(f"native clip={clip_ours}")
    # the shards really were uneven / empty on some rank
    m = _build(mesh)
    all_rows = [None] * dist.get_world_size()
    dist.all_gather_object(all_rows, [p.to_local().shape[0] for p in m.parameters()])
    assert any(0 in r for r in all_rows), f"no empty shard on any rank: {all_rows}"
    assert len({r[0] for r in all_rows}) > 1, f"shards are even: {all_rows}"
    with open(os.path.join(result_dir, f"rank{dist.get_rank()}.txt"), "w") as f:
        f.write(";".join(checked))
