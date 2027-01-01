###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch

from primus.backends.megatron.patches.param_remainder_ckpt_patches import (
    get_main_param_and_optimizer_states,
    join_param_remainder,
    set_main_param_and_optimizer_states,
    split_param_remainder,
)


def _masters(n=4096, seed=0):
    """FP32 masters with every low-half pattern at the rounding boundary (0x7fff, the tie 0x8000, 0xffff), of
    both signs, and a few non-finite values."""
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64).to(torch.int32)
    edges = torch.tensor([0, 0x7FFF, 0x8000, 0xFFFF], dtype=torch.int32)
    bits[:8] = (bits[:8] & ~0xFFFF) | edges.repeat(2)
    bits[1] |= -(1 << 31)
    master = bits.view(torch.float32).clone()
    master[8:12] = torch.tensor([0.0, -0.0, float("inf"), -float("inf")])
    return master


def _reference_split(master):
    params, remainders = [], []
    for b in master.view(torch.int32).tolist():
        b &= 0xFFFFFFFF
        low = b & 0xFFFF
        high = ((b >> 16) + (1 if low & 0x8000 else 0)) & 0xFFFF
        params.append(high - 0x10000 if high & 0x8000 else high)
        remainders.append(low - 0x10000 if low & 0x8000 else low)
    as_int16 = lambda v: torch.tensor(v, dtype=torch.int16)
    return as_int16(params).view(torch.bfloat16), as_int16(remainders)


def test_split_is_te_encoding_and_join_inverts_it():
    master = _masters()
    param, remainder = split_param_remainder(master)
    ref_param, ref_remainder = _reference_split(master)
    assert torch.equal(param.view(torch.int16), ref_param.view(torch.int16))
    assert torch.equal(remainder, ref_remainder)
    assert torch.equal(join_param_remainder(param, remainder).view(torch.int32), master.view(torch.int32))


def test_split_rounds_to_nearest_with_ties_away_from_zero():
    master = _masters()
    param, _ = split_param_remainder(master)
    finite = master.isfinite() & param.float().isfinite()
    master, param = master[finite], param[finite]
    err = (master.double() - param.double()).abs()
    ulp = (param.float().view(torch.int32) + (1 << 16)).view(torch.float32).double() - param.double()
    assert bool((err <= ulp.abs() / 2).all())


class _FakeAdam:
    store_param_remainders = True

    def __init__(self, shards):
        self.param_groups = [{"params": shards}]


class _FakeDistributedOptimizer:
    def __init__(self, model_params, shards, precision_aware=True):
        self.config = type(
            "Config", (), {"use_precision_aware_optimizer_no_fp8_or_ds_fp8": precision_aware}
        )()
        self.optimizer = _FakeAdam(shards)
        self.model_param_group_index_map = {p: (0, i) for i, p in enumerate(model_params)}
        self.remainders = {}
        self.stale_fp32_master = torch.zeros(3)
        self.received = None

    def original_get(self, model_param):
        group_index, order = self.model_param_group_index_map[model_param]
        shard = self.optimizer.param_groups[group_index]["params"][order]
        if shard.dtype == torch.bfloat16:
            param = self.remainders[order]
        else:
            param = self.stale_fp32_master
        return {"param": param, "exp_avg": torch.ones(shard.numel())}

    def original_set(self, model_param, tensors):
        self.received = tensors


def _bf16_and_fp32_optimizer(precision_aware=True):
    master = _masters(64)
    bf16_shard, remainder = split_param_remainder(master)
    fp32_shard = torch.tensor([1.5, -2.25, 3.0])
    model_params = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    optimizer = _FakeDistributedOptimizer(model_params, [bf16_shard, fp32_shard], precision_aware)
    optimizer.remainders[0] = remainder
    return optimizer, model_params, master


def test_save_holds_the_fp32_master_and_the_fp32_param_itself():
    optimizer, (bf16_param, fp32_param), master = _bf16_and_fp32_optimizer()
    get = lambda p: get_main_param_and_optimizer_states(optimizer, p, type(optimizer).original_get)

    saved = get(bf16_param)
    assert saved["param"].dtype == torch.float32
    assert torch.equal(saved["param"].view(torch.int32), master.view(torch.int32))
    assert torch.equal(saved["exp_avg"], torch.ones(master.numel()))
    assert torch.equal(get(fp32_param)["param"], torch.tensor([1.5, -2.25, 3.0]))


def test_load_splits_the_master_into_shard_and_remainder():
    optimizer, (bf16_param, fp32_param), master = _bf16_and_fp32_optimizer()
    bf16_shard, fp32_shard = optimizer.optimizer.param_groups[0]["params"]
    new_master = master.flip(0)
    set_ = lambda p, t: set_main_param_and_optimizer_states(optimizer, p, t, type(optimizer).original_set)

    set_(bf16_param, {"param": new_master, "exp_avg": torch.zeros(new_master.numel())})
    ref_param, ref_remainder = _reference_split(new_master)
    assert torch.equal(bf16_shard.view(torch.int16), ref_param.view(torch.int16))
    assert torch.equal(optimizer.received["param"], ref_remainder)
    assert "exp_avg" in optimizer.received

    set_(fp32_param, {"param": torch.tensor([7.0, 8.0, 9.0]), "exp_avg": torch.zeros(3)})
    assert torch.equal(fp32_shard, torch.tensor([7.0, 8.0, 9.0]))
    assert "param" not in optimizer.received and "exp_avg" in optimizer.received


def test_load_passes_a_remainder_checkpoint_through():
    optimizer, (bf16_param, _), _ = _bf16_and_fp32_optimizer()
    bf16_shard = optimizer.optimizer.param_groups[0]["params"][0]
    before = bf16_shard.clone()
    remainder = torch.arange(bf16_shard.numel(), dtype=torch.int16)

    set_main_param_and_optimizer_states(
        optimizer, bf16_param, {"param": remainder}, type(optimizer).original_set
    )

    assert optimizer.received["param"] is remainder
    assert torch.equal(bf16_shard.view(torch.int16), before.view(torch.int16))


@pytest.mark.parametrize("precision_aware", [False, True])
def test_other_optimizers_take_megatron_path(precision_aware):
    optimizer, (bf16_param, _), _ = _bf16_and_fp32_optimizer(precision_aware)
    if precision_aware:
        optimizer.optimizer.store_param_remainders = False
    remainder = optimizer.remainders[0]

    saved = get_main_param_and_optimizer_states(optimizer, bf16_param, type(optimizer).original_get)
    assert saved["param"] is remainder
    tensors = {"param": torch.zeros(3)}
    set_main_param_and_optimizer_states(optimizer, bf16_param, tensors, type(optimizer).original_set)
    assert optimizer.received is tensors
