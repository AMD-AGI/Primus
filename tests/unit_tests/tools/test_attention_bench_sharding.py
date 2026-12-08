###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Every rank of the attention benchmark gets an even share of the runs."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from primus.tools.benchmark import attention_bench


def _run_as(monkeypatch, rank: int, world: int) -> list[dict]:
    measured = []

    def fake_profile(**kwargs):
        measured.append(kwargs)
        return SimpleNamespace(fwd_tflops=1.0, fwd_time_s=1.0, bwd_tflops=1.0, bwd_time_s=1.0)

    monkeypatch.setattr(attention_bench, "get_rank_world", lambda: (rank, world))
    monkeypatch.setattr(attention_bench, "get_current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(attention_bench, "resolve_backend", lambda _backend: ["flash"])
    monkeypatch.setattr(attention_bench, "profile_one", fake_profile)
    monkeypatch.setattr(attention_bench, "_result_gather_group", lambda: None)
    monkeypatch.setattr(attention_bench, "gather_all_results", lambda rows: rows)
    args = SimpleNamespace(dtype="bf16", report_csv_path="/dev/null")
    attention_bench.run_attention_benchmark(args)
    return measured


def test_default_shapes_keep_all_eight_ranks_busy(monkeypatch):
    shares = [len(_run_as(monkeypatch, rank, 8)) for rank in range(8)]

    # 6 shapes x 8 batch sizes = 48 runs: 6 each, none idle.
    assert shares == [6] * 8


def test_each_run_is_measured_exactly_once(monkeypatch):
    seen = Counter()
    for rank in range(8):
        for run in _run_as(monkeypatch, rank, 8):
            seen[(run["seq_len"], run["num_head_q"], run["num_head_kv"], run["batch_size"])] += 1

    assert sum(seen.values()) == 48
    # Llama2_7B and mistral_8x7B share a shape, so that key counts twice.
    assert max(seen.values()) <= 2


@pytest.mark.parametrize("world", [1, 3])
def test_any_world_size_covers_every_run(monkeypatch, world):
    total = sum(len(_run_as(monkeypatch, rank, world)) for rank in range(world))

    assert total == 48
