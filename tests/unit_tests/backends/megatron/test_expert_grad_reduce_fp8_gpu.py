###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_grad_reduce_fp8`` on one GPU: the fused quantize and sum kernels against the PyTorch
reference (eight ranks emulated in one process), and the whole path through a one-rank group."""

import importlib.util
import os

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "expert_grad_reduce_fp8_gpu_under_test",
    os.path.join(
        HERE,
        "..",
        "..",
        "..",
        "..",
        "primus",
        "backends",
        "megatron",
        "core",
        "distributed",
        "expert_grad_reduce_fp8.py",
    ),
)
impl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(impl)


def _grads(world, numel, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for _ in range(world):
        x = torch.randn(numel, generator=g, device="cuda") * torch.exp(
            torch.randn(numel, generator=g, device="cuda") * 2
        )
        x[: numel // 16] = 0
        out.append((x * 1e-4).to(torch.bfloat16))
    return out


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
@pytest.mark.parametrize("block", [1024, 128])
def test_fused_kernels_match_reference(fmt, block):
    world, chunk = 8, 3 * 4096 + 260  # a tail block
    dtype = impl.FORMATS[fmt]
    grads = _grads(world, world * chunk)
    record = impl.record_bytes(chunk, block)
    soff = impl.scale_offset(chunk)
    sends = []
    for g in grads:  # rank i's send buffer, fused
        send = torch.empty((world, record), dtype=torch.uint8, device="cuda")
        impl.quantize_fused(g, send, world, chunk, dtype, block)
        sends.append(send)
    for i, g in enumerate(grads):  # the reference quantize of the same rank
        ref = torch.empty((world, record), dtype=torch.uint8, device="cuda")
        for j in range(world):
            impl.quantize_into(
                g[j * chunk : (j + 1) * chunk],
                ref[j, :chunk].view(dtype),
                ref[j, soff:].view(torch.float32),
                dtype,
                block,
            )
        scales, ref_scales = sends[i][:, soff:].view(torch.float32), ref[:, soff:].view(torch.float32)
        torch.testing.assert_close(scales, ref_scales, rtol=1e-6, atol=0)
        # The fused codes against the exact scaled values: within one code step (2^-3 relative for
        # e4m3, 2^-2 for e5m2, or the smallest subnormal). The device's FP32 -> FP8 conversion and
        # PyTorch's may round a value near a tie to neighbouring codes, so the fused codes are not
        # compared with the reference's bit for bit; the rounding must stay unbiased.
        a = sends[i][:, :chunk].view(dtype).float()
        exact = torch.stack([g[j * chunk : (j + 1) * chunk].float() for j in range(world)])
        exact = exact / scales.repeat_interleave(block, dim=1)[:, :chunk]
        ulp = {"e4m3": 2.0**-3, "e5m2": 2.0**-2}[fmt]
        sub = {"e4m3": 2.0**-9, "e5m2": 2.0**-16}[fmt]
        err = (a - exact).abs() - (ulp * exact.abs() + sub) * 1.01
        assert (err <= 0).all(), (a[err > 0][:6], exact[err > 0][:6])
        assert abs(((a - exact) * exact.sign()).sum() / exact.abs().sum()) < 2e-3  # no shrink toward zero
    for r in range(world):  # rank r receives row r of every rank's send buffer
        recv = torch.stack([sends[i][r] for i in range(world)])
        got = torch.empty(chunk, dtype=torch.bfloat16, device="cuda")
        impl.sum_fused(recv, got, world, chunk, dtype, block, world)
        ref = torch.empty(chunk, dtype=torch.bfloat16, device="cuda")
        impl.dequantize_sum_into(
            ref, recv[:, :chunk].view(dtype), recv[:, soff:].view(torch.float32), block, world
        )
        torch.testing.assert_close(got.float(), ref.float(), rtol=2**-7, atol=1e-12)
        exact = torch.stack([g[r * chunk : (r + 1) * chunk].float() for g in grads]).sum(0) / world
        rel = ((got.float() - exact).norm() / exact.norm()).item()
        assert rel < {"e4m3": 0.05, "e5m2": 0.1}[fmt], rel


def test_fused_nonfinite_block_is_nan():
    chunk, block = 2048, 1024
    g = torch.ones(chunk, dtype=torch.bfloat16, device="cuda")
    g[5] = float("inf")
    send = torch.empty((1, chunk + 8), dtype=torch.uint8, device="cuda")
    impl.quantize_fused(g, send, 1, chunk, torch.float8_e4m3fn, block)
    out = torch.empty(chunk, dtype=torch.bfloat16, device="cuda")
    impl.sum_fused(send, out, 1, chunk, torch.float8_e4m3fn, block, 1)
    assert torch.isnan(out[:block]).all() and torch.all(out[block:] == 1)


def test_one_rank_group_end_to_end(monkeypatch):
    """The streamed path (quantize stream, all-to-all, sum stream, handle) through a one-rank
    group. In training a one-rank group keeps Megatron's path; this drives the kernels directly."""
    import socket

    import torch.distributed as dist

    created = not dist.is_initialized()
    if created:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    monkeypatch.setattr(impl, "STATE", impl._State())
    impl.STATE.reset(enabled=True)
    try:
        grad = _grads(1, 1 << 20)[0]
        before = grad.clone()
        shard = torch.zeros_like(grad)  # a separate output: a skipped sum would leave it zero
        handle = impl.reduce_scatter_fp8(shard, grad, dist.group.WORLD, average=False)
        handle.wait()
        torch.cuda.synchronize()
        assert torch.equal(grad, before)
        rel = ((shard.float() - grad.float()).norm() / grad.float().norm()).item()
        assert 0 < rel < 0.05, rel
    finally:
        if created:
            dist.destroy_process_group()


def test_fused_tiny_block_maximum_keeps_zeros_finite():
    chunk, block = 2048, 1024
    g = torch.zeros(chunk, dtype=torch.float32, device="cuda")
    g[3] = 1e-38  # the block's maximum: fmax / amax would overflow FP32
    send = torch.empty((1, chunk + 8), dtype=torch.uint8, device="cuda")
    impl.quantize_fused(g, send, 1, chunk, torch.float8_e4m3fn, block)
    assert torch.isfinite(send[0, chunk:].view(torch.float32)).all()
    out = torch.empty(chunk, dtype=torch.float32, device="cuda")
    impl.sum_fused(send, out, 1, chunk, torch.float8_e4m3fn, block, 1)
    assert torch.isfinite(out).all() and torch.all(out[:3] == 0)
