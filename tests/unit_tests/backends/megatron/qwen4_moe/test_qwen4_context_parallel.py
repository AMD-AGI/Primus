###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Qwen4-MoE context parallelism (all-gather layout) and dynamic batching.

The GPU tests launch ``run_qwen4_cp.py`` under torchrun. ``QWEN4_HF_CHECKPOINT`` enables the
truncated real-checkpoint acceptance run (CP4, 32K packed tokens).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_qwen4_cp.py"


def _cu(lengths, total):
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    if cu[-1] < total:
        cu.append(total)
    return torch.tensor(cu, dtype=torch.int32)


def test_ple_layer_ids_are_one_based():
    from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_transformer_config import (
        Qwen4MoeTransformerConfig,
    )

    cfg = Qwen4MoeTransformerConfig(
        num_layers=4, hidden_size=64, num_attention_heads=4, ple_layer_ids=[2], num_moe_experts=4
    )
    # HF ple_layer_ids=[2] puts the table at model.language_model.layers.1.ple.*
    assert cfg.ple_layer_indices == [1]
    assert cfg.layer_types == ["linear_attention"] * 3 + ["full_attention"]


def test_dist_checkpoint_keys_heterogeneous_layers_individually():
    from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_transformer_config import (
        Qwen4MoeTransformerConfig,
    )

    cfg = Qwen4MoeTransformerConfig(
        num_layers=4, hidden_size=64, num_attention_heads=4, ple_layer_ids=[2], num_moe_experts=4
    )
    assert cfg.hetereogenous_dist_checkpoint is True


def test_check_contiguous_shard():
    from primus.backends.megatron.core.transformer.qwen4_moe.context_parallel import check_contiguous_shard

    cu = _cu([30, 50], 96)
    check_contiguous_shard(cu, 24, 4)
    check_contiguous_shard(cu, 24, 4, cu.tolist())
    with pytest.raises(ValueError, match="allgather-cp"):
        check_contiguous_shard(cu, 20, 4)
    with pytest.raises(ValueError, match="packed THD"):
        check_contiguous_shard(None, 24, 4)


def test_global_positions_slice_the_packed_stream():
    from primus.backends.megatron.core.transformer.qwen4_moe.context_parallel import global_positions
    from primus.backends.megatron.core.transformer.qwen4_moe.qsa_indexer import packed_positions

    cu = _cu([30, 5, 41], 96)
    full = packed_positions(cu, 96, cu.device)
    parts = [global_positions(cu, 24, r, 4) for r in range(4)]
    assert torch.equal(torch.cat(parts), full)
    assert int(parts[1][0]) == 24 and int(parts[1][6]) == 0


def test_qsa_block_form_cp_slices_match_full():
    from primus.backends.megatron.core.transformer.qwen4_moe.attention import qsa_block_form
    from primus.backends.megatron.core.transformer.qwen4_moe.qsa_indexer import packed_positions

    torch.manual_seed(0)
    total, cp, r, budget = 128, 4, 4, 12
    cu = _cu([37, 3, 50, 21], total)
    pos = packed_positions(cu, total, cu.device)
    start = torch.arange(total) - pos
    sel = start.unsqueeze(1) + (torch.rand(total, budget) * (pos + 1).unsqueeze(1)).long()
    sel[torch.rand(total, budget) < 0.2] = -1
    sel = sel.to(torch.int32)
    full = qsa_block_form(sel, pos, cu, r)
    s = total // cp
    for rank in range(cp):
        rows = slice(rank * s, (rank + 1) * s)
        part = qsa_block_form(sel[rows], pos[rows], cu, r, q_offset=rank * s, total=total)
        for i, (a, b) in enumerate(zip(full, part)):
            expect = a if i >= 5 else a[rows]
            assert torch.equal(expect, b), f"rank {rank} field {i}"


def _gpus() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _torchrun(nproc: int, *args: str) -> dict:
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", str(RUNNER), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=dict(os.environ))
    lines = [l for l in proc.stdout.splitlines() if l.startswith("QWEN4_CP_RESULT ")]
    if not lines:
        raise AssertionError(f"no result (rc={proc.returncode})\n{proc.stdout[-4000:]}\n{proc.stderr[-8000:]}")
    res = json.loads(lines[-1].split(" ", 1)[1])
    print(json.dumps(res, indent=1))
    return res


@pytest.mark.parametrize("cp", [2, 4, 8])
def test_tiny_model_cp_and_dynamic_batching(cp):
    if _gpus() < cp:
        pytest.skip(f"needs {cp} GPUs")
    res = _torchrun(cp, "--mode", "tiny")
    assert res["pass_batching"], res
    assert res["pass_cp"], res


@pytest.mark.skipif(not os.environ.get("QWEN4_HF_CHECKPOINT"), reason="QWEN4_HF_CHECKPOINT not set")
def test_checkpoint_cp4_thd_32k():
    if _gpus() < 4:
        pytest.skip("needs 4 GPUs")
    res = _torchrun(4, "--mode", "ckpt", "--layers", os.environ.get("QWEN4_TEST_LAYERS", "4"), "--tokens", "32768")
    assert res["pass_batching"], res
    assert res["pass_cp"], res
