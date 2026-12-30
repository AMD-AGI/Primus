###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

from datetime import timedelta
from unittest import skipUnless
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from primus.backends.diffusion.models.wan.wan_dit import (
    WanModel,
    _local_time_conditioning,
)


def _make_model(dtype=torch.float32, layers=2):
    model = WanModel(
        in_dim=2,
        out_dim=2,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=layers,
        freq_dim=32,
        text_dim=32,
        text_len=5,
    )
    # Wan initializes the output projection to zero, which would hide errors.
    torch.nn.init.normal_(model.head.head.weight, std=0.1)
    model.to(dtype=dtype)
    model.time_embedding.float()
    model.time_projection.float()
    return model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_per_video_timestep_matches_explicit_per_token_conditioning(dtype, checkpoint):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = _make_model(dtype)
        model.gradient_checkpointing = checkpoint
        # The clips have 8 and 4 tokens. Include ordinary sequence padding.
        x = [torch.randn(2, frames, 4, 4, dtype=dtype) for frames in (2, 1)]
        context = [torch.randn(5, 32, dtype=dtype) for _ in x]
        t = torch.tensor([23.0, 98.0], requires_grad=True)
        seq_len = 9

        def run(timesteps):
            outputs = model(x=x, t=timesteps, context=context, seq_len=seq_len)
            loss = sum(out.float().square().mean() for out in outputs)
            return outputs, torch.autograd.grad(loss, [t, *model.parameters()])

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
        atol, rtol = (2e-6, 1e-4) if dtype == torch.float32 else (1e-3, 0.04)
        torch.testing.assert_close(per_video, per_token, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_time_gradient_reduction_in_fp32(dtype):
    x = torch.empty(1, 8, 1, dtype=dtype)
    embedding = torch.ones(1, 1, 1, requires_grad=True)
    local = _local_time_conditioning(embedding, x, 8)
    # The sum over tokens overflows FP16, and BF16 loses the unit increment.
    weights = torch.tensor([16384] * 7 + [1], dtype=dtype).view_as(local)
    (grad,) = torch.autograd.grad(local, embedding, weights)
    assert grad.item() == 7 * 16384 + 1
    assert _local_time_conditioning(embedding.detach(), x, 8).size(1) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_inference_broadcasts_one_row(dtype):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        model = _make_model(dtype).eval()
        x = [torch.randn(2, 2, 4, 4, dtype=dtype)]
        context = [torch.randn(5, 32, dtype=dtype)]
        t = torch.tensor([23.0])
        expected = model(x=x, t=t[:, None].repeat(1, 8), context=context, seq_len=8)
        shapes = []
        hook = model.blocks[0].register_forward_pre_hook(
            lambda module, args, kwargs: shapes.append(kwargs["e"].shape), with_kwargs=True
        )
        try:
            output = model(x=x, t=t, context=context, seq_len=8)
        finally:
            hook.remove()
        assert shapes == [(1, 1, 6, model.dim)]
        torch.testing.assert_close(output, expected)


def _check_sp_timestep(rank, store_path, dtype):
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, 2)
    dist.init_process_group("gloo", rank=rank, world_size=2, store=store, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(123)
        model = _make_model(dtype, layers=1)
        x = [torch.randn(2, 2, 4, 4, dtype=dtype, requires_grad=True) for _ in range(2)]
        context = [torch.randn(5, 32, dtype=dtype) for _ in range(2)]
        atol, rtol = (2e-6, 1e-4) if dtype == torch.float32 else (1e-3, 0.04)
        t = torch.tensor([23.0, 98.0], requires_grad=True)
        target = torch.randn(2, 2, 2, 4, 4)

        # Some Gloo builds implement only the equal-split tensor collective.
        native_all_to_all = dist.all_to_all

        def exchange(outputs, inputs, group):
            try:
                return native_all_to_all(outputs, inputs, group=group)
            except RuntimeError as error:
                if "Backend gloo does not support alltoall" not in str(error):
                    raise
            send = torch.stack(inputs)
            received = torch.empty_like(send)
            dist.all_to_all_single(received, send, group=group)
            for dst, src in zip(outputs, received.unbind()):
                dst.copy_(src)

        @patch.object(dist, "all_to_all", exchange)
        def run(timesteps, seq_len, group=dist.group.WORLD):
            output = torch.stack(model(x=x, t=timesteps, context=context, seq_len=seq_len, sp_group=group))
            gradients = torch.autograd.grad((output - target).square().mean(), [t, *x, *model.parameters()])
            return output, gradients

        conditioning = []

        def capture_conditioning(module, args, kwargs):
            conditioning.append(kwargs["e"].detach())

        # Nine tokens require a tenth, zero-conditioned token on the last rank.
        for seq_len in (8, 9):
            reference = run(t[:, None].repeat(1, seq_len), seq_len)
            conditioning.clear()
            hook = model.blocks[0].register_forward_pre_hook(capture_conditioning, with_kwargs=True)
            try:
                actual = run(t, seq_len)
            finally:
                hook.remove()
            torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
            padded = seq_len == 9 and rank == 1
            expected_rows = (seq_len + 1) // 2 if padded or dtype != torch.float32 else 1
            assert conditioning[0].shape == (2, expected_rows, 6, model.dim)
            if seq_len == 8:
                # The scaled split/gather pair reconstructs the full timestep gradient.
                output, grads = run(t[:, None].repeat(1, seq_len), seq_len, group=None)
                torch.testing.assert_close(actual[0], output, atol=atol, rtol=rtol)
                torch.testing.assert_close(actual[1][0], grads[0], atol=atol, rtol=rtol)
            if padded:
                assert torch.count_nonzero(conditioning[0][:, -1]) == 0
    finally:
        dist.destroy_process_group()


@skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required for CPU sequence parallelism")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_per_video_timestep_sequence_parallel(tmp_path, dtype):
    torch.multiprocessing.spawn(_check_sp_timestep, args=(str(tmp_path / "store"), dtype), nprocs=2)
