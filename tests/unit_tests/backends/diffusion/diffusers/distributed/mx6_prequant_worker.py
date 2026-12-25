###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_mx6_prequant_fsdp_cpu.py`` (gloo, CPU, 2 ranks): FSDP2 with ``MXFP6ShardWeight`` weights.

The Turbo packers are replaced by ``fixtures/fake_mxfp6_prequant.py`` (the packs are the shard's bf16 bytes), so what is
checked is the Primus wiring on real FSDP2: the five bf16-viewed all-gather inputs, the gathered buffers' free /
re-allocation (``out=`` refill after a reshard), the unsharded parameter as a wrapper with a plain gradient, the shards
through the optimizer, the checkpoint views and the pickle. Reference: the same model in one process with the parameters rounded
to bf16 for the forward, which is what FSDP2's bf16 gather does; the fp32 master weights must be equal after 3 AdamW steps.
"""

import os
import pickle
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_shard as shard_mod,
)
from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
    MXFP6ShardWeight,
    register_unit,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_mxfp6_prequant as fake,
)

SEEN = []  # the type of each prequantized weight at the time the module used it


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(32, 64, bias=False)
        self.lin2 = nn.Linear(64, 32, bias=False)
        self.scale = nn.Parameter(torch.ones(32))  # not wrapped: gathered in bf16 next to the packed weights

    def forward(self, x):
        SEEN.append(type(self.lin1.weight).__name__)
        return x + self.lin2(torch.tanh(self.lin1(x))) * self.scale


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x.float().pow(2).mean()

    def fsdp_wrap_units(self):
        return list(self.blocks)


def _build(wrap: bool, grouped: bool = False):
    torch.manual_seed(0)
    net = Net()
    if wrap:
        for block in net.blocks:
            for lin in (block.lin1, block.lin2):
                lin.weight = nn.Parameter(MXFP6ShardWeight(lin.weight.detach()))
            if grouped:
                register_unit([block.lin1, block.lin2], "block")
    return net


def _data(step):
    g = torch.Generator().manual_seed(100 + step)
    return (torch.randn(4, 32, generator=g)).to(torch.bfloat16)


KW = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=True)


def _reference(steps):
    net = _build(False)
    opt = torch.optim.AdamW(net.parameters(), **KW)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        params = {k: v.to(torch.bfloat16) for k, v in net.named_parameters()}
        loss = torch.func.functional_call(net, params, (_data(step),))
        loss.backward()
        opt.step()
    return {k: v.detach().clone() for k, v in net.named_parameters()}


def run(rank, world, port, reshard, grouped=False):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run(reshard, grouped)
    finally:
        dist.destroy_process_group()


def _run(reshard, grouped=False):
    shard_mod._TURBO = fake.fake_ops()
    fake.FakeUnitShardPacker.instances.clear()
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    steps = 3
    want = _reference(steps)
    SEEN.clear()  # the reference run used plain weights

    net = _build(True, grouped)
    pmesh = SimpleNamespace(fsdp_mesh=mesh, dims=SimpleNamespace(cp=1), dp_size=dist.get_world_size())
    apply_fsdp(net, pmesh, autocast_dtype=torch.bfloat16, reshard_after_forward=reshard, bf16_all_gather=True)

    local = net.blocks[0].lin1.weight.to_local()
    assert type(local) is MXFP6ShardWeight and tuple(local.shape) == (32, 32), (type(local), local.shape)
    assert (
        type(net.blocks[0].scale.to_local()) is torch.Tensor
    )  # the unwrapped parameter keeps the plain path

    opt = torch.optim.AdamW(net.parameters(), **KW)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        net(_data(step)).backward()
        grad = net.blocks[0].lin1.weight.grad
        assert (
            grad is not None and type(grad.to_local()) is torch.Tensor
        )  # a plain gradient for the wrapped shard
        opt.step()
    assert set(SEEN) == {"FakeGatheredWeight"}, set(
        SEEN
    )  # the module used the gathered weight, never the shard

    # a grouped unit packs once per all-gather of the unit (forward, and the backward's when the unit was resharded), its
    # members one by one otherwise
    unit_calls = [p.calls for p in fake.FakeUnitShardPacker.instances]
    if grouped:
        assert unit_calls == [steps * (2 if reshard else 1)] * 2, unit_calls
    else:
        assert unit_calls == [], unit_calls

    state = net.state_dict()
    for name, ref in want.items():
        got = state[name].full_tensor()
        assert torch.equal(got, ref), f"{name}: max abs diff {(got - ref).abs().max().item()}"

    # a checkpoint stores the plain shard; the optimizer state tensors are wrapped shards that also pickle plain
    local = net.blocks[1].lin2.weight.to_local()
    restored = pickle.loads(pickle.dumps(local))
    assert type(restored) is torch.Tensor and torch.equal(restored, local._tensor)
    exp_avg = opt.state[net.blocks[1].lin2.weight]["exp_avg"].to_local()
    assert type(pickle.loads(pickle.dumps(exp_avg))) is torch.Tensor

    # a load writes into a view of the wrapped shard
    with torch.no_grad():
        view = local[:4]
        assert type(view) is MXFP6ShardWeight
        before = local._tensor.clone()
        view.copy_(torch.zeros_like(view._tensor))
    assert torch.equal(local._tensor[:4], torch.zeros(4, 64)) and torch.equal(local._tensor[4:], before[4:])
