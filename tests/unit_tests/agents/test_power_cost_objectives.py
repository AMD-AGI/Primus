###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Perf/W and perf/W/$ objectives: cost model, cap sweep, per-objective cap choice."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("primus.agents.tuning_agent.evaluator")

from primus.agents.tuning_agent.config import load_config  # noqa: E402
from primus.agents.tuning_agent.evaluator import (  # noqa: E402
    EvalResult,
    _apply_power_policy,
    _build_perf_cmd,
    _parse_metrics,
)
from primus.agents.tuning_agent.history import History, best_by_objective  # noqa: E402
from primus.agents.tuning_agent.legality import TrialConfig  # noqa: E402
from primus.core.projection.power import (  # noqa: E402
    CostModel,
    IterationBreakdown,
    PowerConfig,
    WorkloadFootprint,
    project_power,
)


def _trial() -> TrialConfig:
    return TrialConfig(
        tp=1,
        pp=1,
        ep=8,
        cp=1,
        mbs=2,
        gbs=32,
        vpp=None,
        pp_schedule="auto",
        enable_zero_bubble=None,
        recompute_granularity=None,
        recompute_num_layers=0,
        cross_entropy_loss_fusion=None,
        use_torch_fsdp2=None,
        use_distributed_optimizer=None,
        use_turbo_deepep=None,
        sync_free_stage=None,
        target_ep_size=None,
        fp8=None,
        overlap_grad_reduce=True,
    )


COST = {"gpu_capex_usd": 30000.0, "amortization_years": 4, "electricity_usd_per_kwh": 0.12, "pue": 1.25}


def test_cost_model_hourly_split():
    m = CostModel.from_dict(COST)
    hw = 30000.0 / (4 * 8760)
    assert m.hardware_per_gpu_hour_usd == pytest.approx(hw)
    assert m.per_gpu_hour_usd(1000.0) == pytest.approx(hw + 1.0 * 1.25 * 0.12)
    eff = m.metrics(10000.0, 1000.0)
    assert eff["tokens_per_joule"] == pytest.approx(10.0)
    assert eff["tokens_per_dollar"] == pytest.approx(10000.0 * 3600 / m.per_gpu_hour_usd(1000.0))
    assert eff["perf_per_watt_per_dollar"] == pytest.approx(10.0 / m.per_gpu_hour_usd(1000.0))
    assert 0 < eff["energy_share"] < 1


def test_cost_model_unconfigured_and_rental_price():
    assert CostModel().metrics(100.0, 500.0)["tokens_per_dollar"] is None
    assert CostModel.from_dict({"gpu_hour_usd": 2.0}).hardware_per_gpu_hour_usd == 2.0
    with pytest.raises(ValueError):
        CostModel.from_dict({"gpu_price": 1})


def _sweep_stdout(capsys, cost=None):
    bd = IterationBreakdown(
        iteration_ms=1000.0, compute_span_ms=900.0, bubble_ms=50.0, exposed_comm_ms=60.0, optimizer_ms=40.0
    )
    fp = WorkloadFootprint(matrix_utilization=0.75, matrix_hbm_utilization=0.5)
    cfg = PowerConfig.from_dict({"cost": cost or {}})
    rep = project_power(
        bd, 8 * 4096 * 4, 16, 2, 8, gpu_arch="mi355x", config=cfg, footprint=fp, cap_sweep_w=[700, 1000, 1400]
    )
    capsys.readouterr()
    print("Iteration Time: 1000.000 ms")
    print("Tokens/s/GPU: 8,192")
    rep.print()
    return capsys.readouterr().out, rep


def test_cap_sweep_rows_monotone_and_parsed(capsys):
    out, rep = _sweep_stdout(capsys, COST)
    caps = [r["cap_w"] for r in rep.cap_sweep]
    assert caps == [700.0, 1000.0, 1400.0]
    tps = [r["tokens_per_s_per_gpu"] for r in rep.cap_sweep]
    watts = [r["avg_power_w"] for r in rep.cap_sweep]
    assert tps == sorted(tps) and watts == sorted(watts)
    assert "Cost/GPU-hour:" in out
    parsed = _parse_metrics(out)["cap_sweep"]
    assert [p["cap_w"] for p in parsed] == caps
    assert parsed[0]["tokens_per_s_per_gpu"] == pytest.approx(tps[0], rel=1e-3)


def _agent_cfg(objective, caps=(700, 1000, 1400), cost=COST, cap=None):
    return SimpleNamespace(
        target_cluster=SimpleNamespace(
            num_nodes=2,
            gpus_per_node=8,
            gpu_arch="mi355x",
            hardware_config=None,
            gpu_clock_mhz=None,
            power_cap_w=cap,
            power_config=None,
            power_cap_mode=None,
            power_cap_candidates_w=list(caps),
            cost=dict(cost or {}),
            power_enabled=True,
        ),
        benchmark_host=SimpleNamespace(has_gpu=False, benchmark_gpus=0),
        optimization=SimpleNamespace(objective=objective, power_policy="throttle"),
    )


def test_perf_cmd_passes_candidates_below_cluster_cap(tmp_path):
    cmd = _build_perf_cmd(
        tmp_path / "t.yaml", _trial(), _agent_cfg("perf_per_watt_per_dollar", cap=1000), "simulate", Path(".")
    )
    i = cmd.index("--power-cap-sweep-w")
    assert cmd[i + 1 : i + 3] == ["700", "1000"] and "1400" not in cmd


def _result_from(out: str) -> EvalResult:
    r = EvalResult(legal=True)
    for k, v in _parse_metrics(out).items():
        setattr(r, k, v)
    return r


def test_each_objective_picks_its_own_cap(capsys):
    out, _ = _sweep_stdout(capsys)
    r = _apply_power_policy(_result_from(out), _agent_cfg("tokens_per_dollar"))
    choice = r.power_cap_choice_w
    # Throughput always wants the highest cap; tokens/J never prefers a higher one.
    assert choice["capped_tokens_per_s_per_gpu"] == 1400.0
    assert choice["tokens_per_joule_per_gpu"] <= choice["tokens_per_dollar"] <= 1400.0
    assert r.tokens_per_dollar and r.perf_per_watt_per_dollar and r.gpu_hour_usd


def test_ties_go_to_the_cap_drawing_less_power():
    from primus.agents.tuning_agent.evaluator import _best_row

    rows = [
        {"cap_w": 1000.0, "tps": 100.0, "avg_power_w": 980.0},
        {"cap_w": 900.0, "tps": 100.004, "avg_power_w": 890.0},
        {"cap_w": 800.0, "tps": 90.0, "avg_power_w": 800.0},
    ]
    assert _best_row(rows, "tps")["cap_w"] == 900.0
    rows[1]["tps"] = 99.0
    assert _best_row(rows, "tps")["cap_w"] == 1000.0


def test_best_by_objective_and_config_aliases(tmp_path, capsys):
    out, _ = _sweep_stdout(capsys)
    h = History(path=tmp_path / "trials.jsonl")
    r = _apply_power_policy(_result_from(out), _agent_cfg("tokens_per_dollar"))
    h.add(_trial().as_dict(), r)
    best = best_by_objective(h)
    assert set(best) == {
        "capped_tokens_per_s_per_gpu",
        "tokens_per_joule_per_gpu",
        "tokens_per_dollar",
        "perf_per_watt_per_dollar",
    }
    assert best["capped_tokens_per_s_per_gpu"]["cap_w"] == 1400.0

    tc = tmp_path / "tc.yaml"
    tc.write_text(
        "target_cluster:\n  name: c\n  gpu_arch: mi355x\n  power_cap_candidates_w: [800, 1200]\n"
        "cost:\n  gpu_hour_usd: 2.5\noptimization:\n  objective: perf_per_watt_per_dollar\n"
    )
    cfg = load_config(tc, tmp_path / "w.yaml")
    assert cfg.optimization.objective == "perf_per_watt_per_dollar"
    assert cfg.target_cluster.power_enabled and cfg.target_cluster.power_cap_candidates_w == [800.0, 1200.0]

    tc.write_text(
        "target_cluster:\n  name: c\n  power_cap_w: 900\noptimization:\n  objective: perf_per_dollar\n"
    )
    with pytest.raises(ValueError, match="cost"):
        load_config(tc, tmp_path / "w.yaml")
