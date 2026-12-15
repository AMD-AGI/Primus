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
    record = chunk + 4 * impl.num_scales(chunk, block)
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
                ref[j, chunk:].view(torch.float32),
                dtype,
                block,
            )
        scales, ref_scales = sends[i][:, chunk:].view(torch.float32), ref[:, chunk:].view(torch.float32)
        torch.testing.assert_close(scales, ref_scales, rtol=1e-6, atol=0)
        # The codes against the exact scaled values: within one rounding (half a code, 2^-4 relative
        # for e4m3 and 2^-3 for e5m2, or half the smallest subnormal), and the rounding unbiased.
        a, b = sends[i][:, :chunk].view(dtype).float(), ref[:, :chunk].view(dtype).float()
        exact = torch.stack([g[j * chunk : (j + 1) * chunk].float() for j in range(world)])
        exact = exact / scales.repeat_interleave(block, dim=1)[:, :chunk]
        half_ulp = {"e4m3": 2.0**-4, "e5m2": 2.0**-3}[fmt]
        sub = {"e4m3": 2.0**-10, "e5m2": 2.0**-17}[fmt]
        err = (a - exact).abs() - (half_ulp * exact.abs() + sub) * 1.01
        mism = a != b
        print(
            f"QUANT_DIAG {fmt} block={block} rank={i}: codes differing from the reference {mism.float().mean().item():.2e}, "
            f"pairs {list(zip(a[mism][:6].tolist(), b[mism][:6].tolist(), exact[mism][:6].tolist()))}, "
            f"bias fused {((a - exact).sum() / exact.abs().sum()).item():.2e}, reference {((b - exact).sum() / exact.abs().sum()).item():.2e}"
        )
        assert (err <= 0).all(), (a[err > 0][:6], exact[err > 0][:6])
        assert abs(((a - exact) * exact.sign()).sum() / exact.abs().sum()) < 2e-3  # no shrink toward zero
    for r in range(world):  # rank r receives row r of every rank's send buffer
        recv = torch.stack([sends[i][r] for i in range(world)])
        got = torch.empty(chunk, dtype=torch.bfloat16, device="cuda")
        impl.sum_fused(recv, got, world, chunk, dtype, block, world)
        ref = torch.empty(chunk, dtype=torch.bfloat16, device="cuda")
        impl.dequantize_sum_into(
            ref, recv[:, :chunk].view(dtype), recv[:, chunk:].view(torch.float32), block, world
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


def test_one_rank_group_end_to_end():
    import torch.distributed as dist

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29731")
        dist.init_process_group("nccl", rank=0, world_size=1)
    impl.STATE.reset(enabled=True)
    grad = _grads(1, 1 << 20)[0]
    want = grad.float().clone()
    handle = impl.reduce_scatter_fp8(grad, grad, dist.group.WORLD, average=False)
    handle.wait()
    rel = ((grad.float() - want).norm() / want.norm()).item()
    assert rel < 0.05, rel


def test_bucket_kernel_time():
    """The quantize and the sum of one GPT-OSS-120B PP1 expert bucket (796262400 elements, group 8):
    printed, so the run's log tells what they add beside the backward."""
    world, numel, block = 8, 796262400, 1024
    chunk = numel // world
    dtype = torch.float8_e4m3fn
    grad = torch.randn(numel, device="cuda", dtype=torch.bfloat16)
    record = chunk + 4 * impl.num_scales(chunk, block)
    send = torch.empty((world, record), dtype=torch.uint8, device="cuda")
    shard = torch.empty(chunk, dtype=torch.bfloat16, device="cuda")
    for _ in range(2):
        impl.quantize_fused(grad, send, world, chunk, dtype, block)
        impl.sum_fused(send, shard, world, chunk, dtype, block, world)
    times = {}
    for name, fn in (
        ("quantize", lambda: impl.quantize_fused(grad, send, world, chunk, dtype, block)),
        ("sum", lambda: impl.sum_fused(send, shard, world, chunk, dtype, block, world)),
    ):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            fn()
        end.record()
        torch.cuda.synchronize()
        times[name] = start.elapsed_time(end) / 10
    print(
        f"BUCKET_KERNEL_MS quantize={times['quantize']:.3f} sum={times['sum']:.3f} "
        f"wire_bytes_bf16={2 * numel} wire_bytes_fp8={world * record}"
    )
