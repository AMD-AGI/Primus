###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from datetime import timedelta
from unittest import skipUnless

import torch
import torch.distributed as dist

from primus.backends.diffusion.models.wan.wan_dit import WanModel


def test_per_video_timestep_matches_explicit_per_token_conditioning():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = WanModel(
            in_dim=2,
            out_dim=2,
            dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=2,
            freq_dim=32,
            text_dim=32,
            text_len=5,
        )
        # Wan initializes the output projection to zero, which would hide errors.
        torch.nn.init.normal_(model.head.head.weight, std=0.1)
        x = [torch.randn(2, 2, 4, 4) for _ in range(2)]
        context = [torch.randn(5, 32) for _ in range(2)]
        t = torch.tensor([23.0, 98.0], requires_grad=True)
        seq_len = 8

        def run(timesteps):
            output = torch.stack(model(x=x, t=timesteps, context=context, seq_len=seq_len))
            gradients = torch.autograd.grad(output.square().mean(), [t, *model.parameters()])
            return output, gradients

        per_token = run(t[:, None].repeat(1, seq_len))
        projected_shapes = []
        hook = model.time_projection.register_forward_pre_hook(
            lambda module, args: projected_shapes.append(tuple(args[0].shape))
        )
        try:
            per_video = run(t)
        finally:
            hook.remove()

        assert projected_shapes == [(2, 1, model.dim)]
        torch.testing.assert_close(per_video, per_token, atol=2e-6, rtol=1e-4)


def _check_sp_timestep(rank, store_path):
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, 2)
    dist.init_process_group("gloo", rank=rank, world_size=2, store=store, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(123)
        model = WanModel(
            in_dim=2,
            out_dim=2,
            dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=1,
            freq_dim=32,
            text_dim=32,
            text_len=5,
        )
        torch.nn.init.normal_(model.head.head.weight, std=0.1)
        x = [torch.randn(2, 2, 4, 4, requires_grad=True) for _ in range(2)]
        context = [torch.randn(5, 32) for _ in range(2)]
        t = torch.tensor([23.0, 98.0], requires_grad=True)
        target = torch.randn(2, 2, 2, 4, 4)

        def run(timesteps, seq_len):
            output = torch.stack(
                model(x=x, t=timesteps, context=context, seq_len=seq_len, sp_group=dist.group.WORLD)
            )
            gradients = torch.autograd.grad((output - target).square().mean(), [t, *x, *model.parameters()])
            return output, gradients

        conditioning = []

        def capture_conditioning(module, args, kwargs):
            conditioning.append(kwargs["e"].detach())

        # Nine tokens require a tenth, zero-conditioned token on the last rank.
        for seq_len, expected_rows in ((8, 1), (9, 5)):
            reference = run(t[:, None].repeat(1, seq_len), seq_len)
            conditioning.clear()
            hook = model.blocks[0].register_forward_pre_hook(capture_conditioning, with_kwargs=True)
            try:
                actual = run(t, seq_len)
            finally:
                hook.remove()
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-4)
            assert conditioning[0].shape == (2, expected_rows, 6, model.dim)
            if seq_len == 9 and rank == 1:
                assert torch.count_nonzero(conditioning[0][:, -1]) == 0
    finally:
        dist.destroy_process_group()


@skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required for CPU sequence parallelism")
def test_per_video_timestep_sequence_parallel(tmp_path):
    torch.multiprocessing.spawn(_check_sp_timestep, args=(str(tmp_path / "store"),), nprocs=2)
