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

With ``a6w4`` (``"k_major"`` or ``"rank_major"``) the weights are ``MXFP6A6W4ShardWeight`` and the fake is
``fixtures/fake_mxfp6_a6w4_prequant.py``: four payloads, the dgrad slabs as ``AllGatherInput(dim=1)`` records (K-major) or
stacked rank-major (a torch without the records: ``AllGatherInput`` is switched off in the shard module). The fake gathered
weight checks at every use that its dgrad planes are the transpose of its forward planes, which is what FSDP2's copy-out of
the records and Turbo's regroup have to produce.

With ``one_pass`` the A6W4 weights are packed as uint8 payloads (shards of 32 rows allowed) and the build hook of the one-pass copy-out
(``MXFP6A6W4CopyOutBuildHook``) installs the fake function (``fakes.FakeCopyOut``: torch's bytes, and a call counter) on the param groups
of the real FSDP2 modules after ``apply_fsdp``: the run must give the same masters as the bf16 payloads, and the function must run on every
gather of an A6W4 group (``calls`` equals the packer's calls of one weight per group), with no fallback. With ``hsdp`` the mesh is
``(2, world / 2)``: the shard group is its last dimension.
"""

import os
import pickle
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_gather as gather,
)
from primus.backends.diffusion.diffusers.distributed import (
    mx6_prequant_shard as shard_mod,
)
from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (
    MXFP6A6W4ShardWeight,
    MXFP6ShardWeight,
    register_unit,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (
    fake_mxfp6_a6w4_prequant as fake4,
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


def _build(wrap: bool, grouped: bool = False, a6w4: str = None):
    torch.manual_seed(0)
    net = Net()
    if wrap:
        cls = MXFP6A6W4ShardWeight if a6w4 else MXFP6ShardWeight
        for block in net.blocks:
            for lin in (block.lin1, block.lin2):
                lin.weight = nn.Parameter(cls(lin.weight.detach()))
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


def run(rank, world, port, reshard, grouped=False, a6w4=None, one_pass=False, hsdp=False):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        _run(reshard, grouped, a6w4, one_pass, hsdp)
    finally:
        dist.destroy_process_group()


def _run(reshard, grouped=False, a6w4=None, one_pass=False, hsdp=False):
    shard_mod._TURBO = (fake4 if a6w4 else fake).fake_ops()
    fake.FakeUnitShardPacker.instances.clear()
    fake4.FakeA6W4ShardPacker.instances.clear()
    fake4.FakeA6W4GatheredWeight.layouts.clear()
    fake4.FakeCopyOut.instances.clear()
    if a6w4 == "rank_major":
        shard_mod.AllGatherInput = None  # a torch whose FSDP2 cannot gather along dim 1
    elif a6w4:
        assert shard_mod.AllGatherInput is not None, "this torch has no AllGatherInput records"
    if hsdp:  # FSDP2 wants the dimensions named for a 2-D (HSDP) mesh: replicas x shards
        mesh = init_device_mesh(
            "cpu", (2, dist.get_world_size() // 2), mesh_dim_names=("dp_replicate", "dp_shard")
        )
    else:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    steps = 3
    want = _reference(steps)
    SEEN.clear()  # the reference run used plain weights

    net = _build(True, grouped, a6w4)
    lins = [lin for block in net.blocks for lin in (block.lin1, block.lin2)]
    for (
        lin
    ) in lins:  # what the conversion decides, per weight: the packers built at the first all-gather read it
        shard_mod.set_one_pass_copy_out(lin, one_pass)
    pmesh = SimpleNamespace(fsdp_mesh=mesh, dims=SimpleNamespace(cp=1), dp_size=dist.get_world_size())
    apply_fsdp(net, pmesh, autocast_dtype=torch.bfloat16, reshard_after_forward=reshard, bf16_all_gather=True)
    if one_pass:
        gather.MXFP6A6W4CopyOutBuildHook().apply(net, None)
        assert all(
            shard_mod.one_pass_copy_out_of(lin) for lin in lins
        )  # every A6W4 group took the function: the payload format stays

    local = net.blocks[0].lin1.weight.to_local()
    shard_cls = MXFP6A6W4ShardWeight if a6w4 else MXFP6ShardWeight
    assert type(local) is shard_cls and tuple(local.shape) == (32, 32), (type(local), local.shape)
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
    gathered_name = "FakeA6W4GatheredWeight" if a6w4 else "FakeGatheredWeight"
    assert set(SEEN) == {gathered_name}, set(SEEN)  # the module used the gathered weight, never the shard

    # a grouped unit packs once per all-gather of the unit (forward, and the backward's when the unit was resharded), its
    # members one by one otherwise
    unit_calls = [p.calls for p in fake.FakeUnitShardPacker.instances]
    if grouped:
        assert unit_calls == [steps * (2 if reshard else 1)] * 2, unit_calls
    else:
        assert unit_calls == [], unit_calls
    if (
        a6w4
    ):  # the A6W4 weights pack one by one, once per all-gather of their unit, and are gathered in the layout asked for
        calls = [p.calls for p in fake4.FakeA6W4ShardPacker.instances]
        assert calls == [steps * (2 if reshard else 1)] * 4, calls
        assert set(fake4.FakeA6W4GatheredWeight.layouts) == {a6w4}, fake4.FakeA6W4GatheredWeight.layouts
        assert {p.one_pass_copy_out for p in fake4.FakeA6W4ShardPacker.instances} == {one_pass}
        assert {p.keyword_passed for p in fake4.FakeA6W4ShardPacker.instances} == {
            one_pass
        }  # the keyword only when it is on
    if one_pass:
        # one function serves both A6W4 groups, and runs on every gather of them (forward, and the backward's when the unit was resharded)
        (copy_out,) = fake4.FakeCopyOut.instances
        gathers = steps * (2 if reshard else 1)
        assert (copy_out.calls, copy_out.fallback_calls, copy_out.layouts_distrusted) == (
            2 * gathers,
            0,
            0,
        ), vars(copy_out)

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
        assert type(view) is shard_cls
        before = local._tensor.clone()
        view.copy_(torch.zeros_like(view._tensor))
    assert torch.equal(local._tensor[:4], torch.zeros(4, 64)) and torch.equal(local._tensor[4:], before[4:])
