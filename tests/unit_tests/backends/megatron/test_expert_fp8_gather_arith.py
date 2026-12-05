###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU unit tests of the 8-bit expert gather's arithmetic against a reference quantize.

The module under test and the reference are loaded by path, so the tests need torch only.
"""
import importlib.util
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.join(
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
    "expert_fp8_gather.py",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


refquant = _load("_expert_fp8_refquant", os.path.join(HERE, "_expert_fp8_refquant.py"))


def load_impl(name="expert_fp8_gather_under_test"):
    mod = _load(name, IMPL)
    mod.quantize_with_partials = refquant.quantize_with_partials
    return mod


impl = load_impl()
SHAPES = [("fc2", (4, 24, 40), 128, 128), ("fc1", (4, 48, 40), 128, 0)]  # bucket order: fc2 then fc1


def make_bucket(seed, ranks, dtype=torch.float32, scale=0.02):
    g = torch.Generator().manual_seed(seed)
    n = sum(a * b * c for _, (a, b, c), _, _ in SHAPES)
    padded = -(-n // ranks) * ranks
    master = torch.zeros(padded, dtype=torch.float32)
    master[:n] = torch.randn(n, generator=g) * scale
    ranges, off = [], 0
    for _, (a, b, c), _, _ in SHAPES:
        ranges.append((off, off + a * b * c))
        off += a * b * c
    return master, ranges, padded


def new_path(master, ranges, padded, ranks, source="bf16", group_max=True):
    """What the ranks do: returns (gathered uint8 buffer, [scale_inv per tensor])."""
    bf16 = master.to(torch.bfloat16)
    src = bf16 if source == "bf16" else master
    shard = padded // ranks
    local = torch.stack(
        [
            torch.stack(
                [
                    impl.local_abs_max(src[lo:hi])
                    for lo, hi in impl.shard_ranges(ranges, r * shard, (r + 1) * shard)
                ]
            )
            for r in range(ranks)
        ]
    )
    gmax = local.amax(dim=0).contiguous()
    u8 = torch.zeros(padded, dtype=torch.uint8)
    for r in range(ranks):
        for i, (lo, hi) in enumerate(impl.shard_ranges(ranges, r * shard, (r + 1) * shard)):
            m = gmax[i] if group_max else local[r][i]
            impl.quantize_range_into(src[lo:hi], m, u8[lo:hi])
    return u8, [impl.scale_inv_from_group_max(gmax[i]) for i in range(len(ranges))]


def whole(master, ranges):
    bf16 = master.to(torch.bfloat16)
    out = []
    for (name, shape, pl, pp), (lo, hi) in zip(SHAPES, ranges):
        out.append(refquant.quantize_whole(bf16[lo:hi].view(shape), pl, pp))
    return out


def placed(u8, ranges):
    return [
        impl.place_padded(u8[lo:hi], shape, pl, pp) for (name, shape, pl, pp), (lo, hi) in zip(SHAPES, ranges)
    ]


@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_identity_conditions_2_and_5(ranks, seed):
    """gather(quantize(shard, group max)) placed == quantize(gather(shards)), data and scale_inv."""
    master, ranges, padded = make_bucket(seed, ranks)
    u8, sinv = new_path(master, ranges, padded, ranks)
    for (ref, ref_sinv), new, s in zip(whole(master, ranges), placed(u8, ranges), sinv):
        assert new.shape == ref.shape
        assert impl.first_difference(new, ref) is None
        assert torch.equal(s.reshape(1).view(torch.int32), ref_sinv.reshape(1).view(torch.int32))


def test_a_rank_may_hold_none_of_a_tensor():
    master, ranges, padded = make_bucket(3, 4)
    shard = padded // 4
    held = [impl.shard_ranges(ranges, r * shard, (r + 1) * shard) for r in range(4)]
    assert any(lo == hi for per_rank in held for lo, hi in per_rank)  # the case exists in this layout
    for i, (start, end) in enumerate(ranges):  # the ranks' parts tile each tensor
        parts = sorted((lo, hi) for per_rank in held for lo, hi in [per_rank[i]] if hi > lo)
        assert parts[0][0] == start and parts[-1][1] == end
        assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))


def test_condition_1_fp32_master_differs():
    """Negative control: quantizing the FP32 master instead of its BFloat16 cast changes bytes."""
    master, ranges, padded = make_bucket(4, 4)
    u8, _ = new_path(master, ranges, padded, 4, source="fp32")
    assert any(
        impl.first_difference(n, r) is not None
        for (r, _), n in zip(whole(master, ranges), placed(u8, ranges))
    )


def test_condition_2_local_maximum_differs():
    """Negative control: each rank scaling by its own maximum changes bytes."""
    master, ranges, padded = make_bucket(5, 4)
    master[ranges[1][1] - 3] = 1.5  # one large element in the last rank's part
    u8, _ = new_path(master, ranges, padded, 4, group_max=False)
    assert any(
        impl.first_difference(n, r) is not None
        for (r, _), n in zip(whole(master, ranges), placed(u8, ranges))
    )
    u8, _ = new_path(master, ranges, padded, 4)
    assert all(
        impl.first_difference(n, r) is None for (r, _), n in zip(whole(master, ranges), placed(u8, ranges))
    )


def test_condition_3_scale_inv_comes_from_the_partials():
    """scale_inv is what the kernel's scale launch returns for the group maximum, also for a
    rank that holds nothing; equal bits to the whole-tensor quantize's scale_inv."""
    for value in (0.0, 1e-20, 0.0371, 1.0, 448.0, 3.0e38):
        m = torch.tensor(value, dtype=torch.bfloat16).to(torch.float32)
        s = impl.scale_inv_from_group_max(m)
        _, ref = refquant.scale_of(m)
        assert torch.equal(s.reshape(1).view(torch.int32), ref.reshape(1).view(torch.int32))


def test_condition_4_local_maximum_semantics():
    x = torch.tensor([0.5, -3.25, 2.0], dtype=torch.bfloat16)
    assert float(impl.local_abs_max(x)) == 3.25  # sign cleared
    # decided on the device without asking it for a value: a range with a NaN gives 0
    assert (
        float(impl.local_abs_max(torch.tensor([0.5, -3.25, float("nan"), 2.0], dtype=torch.bfloat16))) == 0.0
    )
    assert impl.local_abs_max(x).dim() == 0 and impl.local_abs_max(x).dtype == torch.float32
    assert float(impl.local_abs_max(x[:0])) == 0.0  # accumulator starts at 0
    assert float(impl.local_abs_max(torch.tensor([float("nan")] * 3, dtype=torch.bfloat16))) == 0.0
    assert float(impl.local_abs_max(torch.tensor([1.0, float("-inf")], dtype=torch.bfloat16))) == float("inf")
    g = torch.Generator().manual_seed(7)
    y = (torch.randn(5000, generator=g) * 0.02).to(torch.bfloat16)
    assert torch.equal(
        impl.local_abs_max(y), refquant.amax_bits(y)
    )  # the packed kernel's bit-pattern maximum
    assert torch.equal(impl.local_abs_max(y), refquant.amax_scalar(y))  # the scalar kernel's fmaxf chain
    assert impl.local_abs_max(y).dtype == torch.float32


@pytest.mark.parametrize("n", [0, 1, 15, 2047, 2048, 2049, 3 * 2048 + 5])
def test_range_quantize_row_split(n):
    """The 2-D row view plus tail gives the bytes of one flat cast, for any length."""
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(n, generator=g) * 0.02).to(torch.bfloat16)
    m = torch.tensor(0.11, dtype=torch.float32)
    out = torch.full((n,), 255, dtype=torch.uint8)
    impl.quantize_range_into(x, m, out)
    ref, _ = refquant.quantize_with_partials(x, m.reshape(1))
    assert torch.equal(out, ref.view(torch.uint8))


def test_place_padded_layout():
    u8 = torch.arange(4 * 3 * 5, dtype=torch.uint8) + 1
    out = impl.place_padded(u8, (4, 3, 5), 8, 4)
    assert out.shape == (4, 4, 8)
    assert torch.equal(out[:, :3, :5].reshape(-1), u8)
    assert int(out[:, 3:, :].sum()) == 0 and int(out[:, :, 5:].sum()) == 0
    assert impl.place_padded(u8, (4, 3, 5), 0, 0).shape == (4, 3, 5)
    # the real layer: hidden 2880 pads to 2944 on fc1's last dim and on both of fc2's
    assert tuple(
        impl.place_padded(torch.zeros(1 * 2880 * 2880, dtype=torch.uint8), (1, 2880, 2880), 128, 128).shape
    ) == (1, 2944, 2944)


def test_the_flag_beside_the_local_maximum():
    """One reduction gives the maximum and whether the range holds a non-finite value."""
    fin = torch.tensor([0.5, -3.25, 2.0], dtype=torch.bfloat16)
    cases = [
        (fin, 3.25, 0.0),
        (fin[:0], 0.0, 0.0),
        (torch.tensor([0.5, float("nan"), 2.0], dtype=torch.bfloat16), 0.0, 1.0),
        (torch.tensor([1.0, float("-inf")], dtype=torch.bfloat16), float("inf"), 1.0),
        (torch.tensor([float("inf"), float("nan")], dtype=torch.bfloat16), 0.0, 1.0),
    ]
    for x, want_max, want_flag in cases:
        amax, flag = impl.local_abs_max_and_flag(x)
        assert amax.dim() == 0 and flag.dim() == 0 and amax.dtype == flag.dtype == torch.float32
        assert float(amax) == want_max and float(flag) == want_flag
        assert impl.read_flag(flag) == bool(want_flag)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a device")
def test_the_flag_beside_the_local_maximum_on_a_device():
    """The device's reduction must propagate a NaN and an infinity as the CPU's does: the
    fall-back to the BFloat16 gather rests on it."""
    g = torch.Generator().manual_seed(3)
    base = (torch.randn(1 << 16, generator=g) * 0.02).to(torch.bfloat16)
    for value, want_flag in ((None, 0.0), (float("nan"), 1.0), (float("inf"), 1.0), (float("-inf"), 1.0)):
        x = base.clone()
        if value is not None:
            x[12345] = value
        amax, flag = impl.local_abs_max_and_flag(x.cuda())
        assert amax.is_cuda and flag.is_cuda and float(flag) == want_flag
        if value is None:
            assert torch.equal(amax.cpu(), impl.local_abs_max(base))


@pytest.mark.parametrize("n", [0, 1, 15, 2047, 2048, 2049, 3 * 2048 + 5])
def test_range_quantize_returns_the_kernel_s_scale_inv(n):
    """The scale_inv a rank takes from its own quantize call is the one a rank that holds
    nothing of the tensor takes from the dummy launch: the same bits, whatever the range."""
    g = torch.Generator().manual_seed(n + 100)
    x = (torch.randn(n, generator=g) * 0.02).to(torch.bfloat16)
    m = torch.tensor(0.0371, dtype=torch.bfloat16).to(torch.float32)
    got = impl.quantize_range_into(x, m, torch.zeros(n, dtype=torch.uint8))
    if n == 0:
        assert got is None
    else:
        want = impl.scale_inv_from_group_max(m)
        assert torch.equal(got.reshape(1).view(torch.int32), want.reshape(1).view(torch.int32))


def test_first_difference():
    a = torch.zeros(10, dtype=torch.uint8)
    b = a.clone()
    assert impl.first_difference(a, b) is None
    b[6] = 1
    assert impl.first_difference(a, b) == 6
