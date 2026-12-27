###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``TpAcrossHeadsRMSNorm`` on gloo (world 2 and 4, tp 2 and 4): equivalence with ``nn.RMSNorm`` on the full tensor
(fp32 and bf16, forward and backward), placement and state_dict key, one all-reduce per direction, an all-reduce-free
mutant that must fail, and the ``N % tp`` refusal."""

import os
import socket

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

N = 64
B, S = 2, 7


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _reference(x_full, w_full, dtype):
    ref = torch.nn.RMSNorm(N, eps=1e-6)
    ref.weight.data.copy_(w_full)
    x = x_full.clone().to(dtype).requires_grad_(True)
    y = ref(x)
    return x, y, ref


def _worker(rank, world, port, tp, case):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard
        from torch.distributed.tensor.debug import CommDebugMode

        from primus.backends.diffusion.diffusers.distributed import tp_norm

        mesh = init_device_mesh("cpu", (world // tp, tp), mesh_dim_names=("dp", "tp"))
        tp_mesh = mesh["tp"]
        tr = tp_mesh.get_local_rank()
        c = N // tp
        sl = slice(tr * c, (tr + 1) * c)

        if case == "refuse":
            with pytest.raises(ValueError, match="not divisible"):
                tp_norm.install_tp_rms_norm(torch.nn.RMSNorm(N + 1), tp_mesh)
            return

        g = torch.Generator().manual_seed(1234)
        x_full = torch.randn(B, S, N, generator=g)
        w_full = torch.rand(N, generator=g) + 0.5
        gy_full = torch.randn(B, S, N, generator=g)

        for dtype, rtol, atol, grtol in (
            (torch.float32, 1e-6, 1e-7, 1e-5),
            (torch.bfloat16, 1e-2, 1e-2, 5e-2),
        ):
            xr, yr, ref = _reference(x_full, w_full, dtype)
            yr.backward(gy_full.to(dtype))

            norm = torch.nn.RMSNorm(N, eps=1e-6)
            norm.weight.data.copy_(w_full)
            keys = list(norm.state_dict().keys())
            tp_norm.install_tp_rms_norm(norm, tp_mesh)
            assert list(norm.state_dict().keys()) == keys == ["weight"]
            assert isinstance(norm.weight, DTensor) and norm.weight.placements == (Shard(0),)
            assert norm.weight.device_mesh == tp_mesh

            x = x_full.to(dtype)[..., sl].clone().requires_grad_(True)
            with CommDebugMode() as fwd:
                y = norm(x)
            assert fwd.get_total_counts() == 1, fwd.get_comm_counts()
            assert fwd.get_comm_counts()[torch.ops.c10d_functional.all_reduce] == 1
            torch.testing.assert_close(y, yr.detach()[..., sl], rtol=rtol, atol=atol)

            with CommDebugMode() as bwd:
                y.backward(gy_full.to(dtype)[..., sl])
            assert bwd.get_total_counts() == 1, bwd.get_comm_counts()
            assert bwd.get_comm_counts()[torch.ops.c10d_functional.all_reduce] == 1
            torch.testing.assert_close(
                x.grad, xr.grad[..., sl], rtol=grtol, atol=atol if dtype == torch.float32 else 1e-1
            )
            wg = norm.weight.grad
            assert isinstance(wg, DTensor)
            wg_full = wg.full_tensor()
            torch.testing.assert_close(
                wg_full, ref.weight.grad, rtol=grtol, atol=1e-6 if dtype == torch.float32 else 1e-1
            )

        if case == "mutant":
            # all-reduce removed: the local mean of squares is wrong, so (a) must fail whenever tp > 1
            class _NoReduce(tp_norm.TpAcrossHeadsRMSNorm):
                def forward(self, x):
                    x32 = x.float()
                    ms = x32.pow(2).sum(-1, keepdim=True) / self._full_dim
                    return (x32 * torch.rsqrt(ms + self.eps) * self.weight.to_local().float()).to(x.dtype)

            norm.__class__ = _NoReduce
            xm = x_full[..., sl].clone()
            _, yr32, _ = _reference(x_full, w_full, torch.float32)
            ym = norm(xm)
            assert not torch.allclose(ym, yr32.detach()[..., sl], rtol=1e-6, atol=1e-7)
    finally:
        dist.destroy_process_group()


def _spawn(world, tp, case="equiv"):
    mp.spawn(_worker, args=(world, _free_port(), tp, case), nprocs=world, join=True)


@pytest.mark.parametrize("world,tp", [(2, 2), (4, 2), (4, 4)])
def test_tp_norm_matches_full_rmsnorm_forward_backward_placement_and_one_allreduce_per_direction(world, tp):
    _spawn(world, tp)


@pytest.mark.parametrize("world,tp", [(2, 2), (4, 4)])
def test_tp_norm_mutant_without_the_all_reduce_fails_equivalence(world, tp):
    _spawn(world, tp, "mutant")


def test_tp_norm_install_refuses_width_not_divisible_by_tp():
    _spawn(2, 2, "refuse")
