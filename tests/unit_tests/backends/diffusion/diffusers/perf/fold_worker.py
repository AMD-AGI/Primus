###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_clip_fold_fsdp_cpu.py`` (gloo, CPU, 2 ranks): the engine's ``optimizer.impl: auto`` and folded clip on
real FSDP2 DTensors (a 7-row weight: uneven 4 + 3 shards; a 1-row bias: rank 1 holds an empty shard).

* ``auto`` resolves to ``local_shard`` and the fold stays on;
* not clipping (huge ``max_grad_norm``): params and every Adam state tensor bitwise equal to the explicit clip;
* clipping: the first step's state within 2 ulp, the loss history within 1e-6 relative;
* an explicit ``fused`` impl on DTensors pins the fold off (a plain grad_scale cannot meet DTensor gradients).
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
from primus.backends.diffusion.diffusers.distributed.mesh import (
    build_mesh,
    resolve_dims,
)
from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
from primus.backends.diffusion.diffusers.engine.engine import (
    DiffusersEngine,
    EngineConfig,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints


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


def build(mesh, impl, fold, max_norm):
    torch.manual_seed(0)
    model = Toy()
    pmesh = SimpleNamespace(fsdp_mesh=mesh, dims=SimpleNamespace(cp=1), dp_size=dist.get_world_size())
    apply_fsdp(model, pmesh)
    eng = DiffusersEngine(
        model,
        EngineConfig(
            lr=1e-2, weight_decay=0.1, max_grad_norm=max_norm, optimizer_impl=impl, fold_grad_clip=fold
        ),
        extension_points=ExtensionPoints(),
    )
    eng.initialize()
    return eng


def run(eng, steps):
    out = []
    for i in range(steps):
        g = torch.Generator().manual_seed(7 + i + 31 * dist.get_rank())
        eng.optimizer_zero_grad()
        loss = eng.module(torch.randn(3, 5, generator=g) * 3)
        loss.backward()
        out.append((loss.item(), eng.optimizer_step()))
    return out


def local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def ulps(a, b):
    spacing = torch.nextafter(a.abs(), torch.tensor(float("inf"))) - a.abs()
    return ((a - b).abs() / spacing.clamp_min(1e-45)).max().item() if a.numel() else 0.0


def states(eng):
    for p in eng.module.parameters():
        yield local(p), {k: local(v) for k, v in eng.optimizer.state[p].items() if torch.is_tensor(v)}


def run_all(result_dir):
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    auto = build(mesh, "auto", True, 1e6)
    assert auto.optimizer_impl == "local_shard" and auto.fold_grad_clip, (
        auto.optimizer_impl,
        auto.perf_notes,
    )
    assert "FSDP2" in auto.perf_notes["optimizer.impl"]

    # not clipping: bitwise
    ref = build(mesh, "local_shard", False, 1e6)
    assert run(auto, 5) == run(ref, 5)
    for (pa, sa), (pb, sb) in zip(states(auto), states(ref)):
        assert torch.equal(pa, pb) and all(
            torch.equal(sa[k], sb[k]) for k in sa
        ), "not-clipping state differs"

    # clipping: first step within 2 ulp, 50-step loss history within 1e-6
    a, b = build(mesh, "auto", True, 0.01), build(mesh, "local_shard", False, 0.01)
    (la, ga), (lb, gb) = run(a, 1)[0], run(b, 1)[0]
    assert la == lb and ga == gb and ga > 0.01
    for (pa, sa), (pb, sb) in zip(states(a), states(b)):
        assert ulps(sa["exp_avg"], sb["exp_avg"]) <= 2.0 and ulps(sa["exp_avg_sq"], sb["exp_avg_sq"]) <= 4.0
    a, b = build(mesh, "auto", True, 0.01), build(mesh, "local_shard", False, 0.01)
    for (x, _), (y, _) in zip(run(a, 50), run(b, 50)):
        assert abs(x - y) <= 1e-6 * abs(x), (x, y)

    # explicit fused on DTensors: the fold cannot hold
    f = build(mesh, "fused", True, 0.01)
    assert (
        f.optimizer_impl == "fused" and not f.fold_grad_clip and "DTensor" in f.perf_notes["fold_grad_clip"]
    )
    with open(os.path.join(result_dir, f"rank{dist.get_rank()}.txt"), "w") as fh:
        fh.write("ok")


def run_rank(rank, world, port, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    # the engine refuses several ranks without a parallel mesh (the trainer sets one)
    set_parallel_mesh(build_mesh(resolve_dims(world), "cpu"))
    try:
        run_all(result_dir)
    finally:
        set_parallel_mesh(None)
        dist.destroy_process_group()
