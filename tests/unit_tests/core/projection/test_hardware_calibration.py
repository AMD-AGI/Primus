###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for benchmark-mode hardware calibration.

CPU tests pin the pieces that need no GPU: workload GEMM extraction through
the profiler tree, GEMM selection, the clock inversion, the memory-clock
arithmetic, sysfs parsing, reporting, and the artifact round trip.  The GPU
tests (skipped without one) run the real GEMM timing, STREAM kernels, and the
end-to-end calibration on device 0.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

from primus.core.projection.hardware_calibration import (
    PAYLOAD_KEY,
    SKIP_ENV,
    calibration_skip_reason,
    format_calibration_report,
    gather_rank_summaries,
)
from primus.core.projection.hardware_calibration.compute_clock import (
    back_calculate_compute_clock,
    mfma_bound_clock_mhz,
    solve_clock_mhz,
)
from primus.core.projection.hardware_calibration.device_info import (
    ClockReading,
    ClockSampler,
    SysfsClockReader,
    read_dpm_table,
    resolve_profile_key,
    run_until_settled,
)
from primus.core.projection.hardware_calibration.gemm_shapes import (
    REFERENCE_GEMM,
    GemmShape,
    RecordingGEMMBackend,
    collect_workload_gemms,
    select_calibration_gemms,
)
from primus.core.projection.hardware_calibration.stream_bandwidth import (
    STREAM_DERATE_ENV,
    STREAM_WORKLOAD_DERATE,
    analyze_memory_clock,
    derive_model_hbm_bandwidth,
)
from primus.core.projection.simulation_backends.base import (
    HBM_BANDWIDTH_ENV,
    hbm_bandwidth_override_gbps,
    resolve_hbm_bytes_per_ms,
    set_calibrated_hbm_bandwidth,
    set_hbm_bandwidth_override,
)
from primus.core.projection.training_config import (
    ModelConfig,
    ModelParallelConfig,
    RuntimeConfig,
    TrainingConfig,
)

HIDDEN = 1024
FFN = 4096
VOCAB = 32000
SEQ = 2048
NUM_EXPERTS = 8


pytestmark = pytest.mark.gpus(1)


def _training_config(moe: bool = False, tp: int = 1) -> TrainingConfig:
    model = dict(
        num_layers=2,
        hidden_size=HIDDEN,
        padded_vocab_size=VOCAB,
        ffn_hidden_size=FFN,
        num_attention_heads=16,
        kv_channels=64,
        num_query_groups=16,
        group_query_attention=False,
        swiglu=True,
        multi_latent_attention=False,
        use_flash_attn=True,
    )
    if moe:
        model.update(num_experts=NUM_EXPERTS, moe_ffn_hidden_size=FFN, moe_router_topk=2, moe_pattern=[1, 1])
    else:
        model.update(num_experts=None, moe_pattern=[0, 0])
    return TrainingConfig(
        model_config=ModelConfig(**model),
        runtime_config=RuntimeConfig(
            global_batch_size=8, micro_batch_size=1, sequence_length=SEQ, data_parallel_size=1
        ),
        model_parallel_config=ModelParallelConfig(tensor_model_parallel_size=tp),
    )


# ---------------------------------------------------------------------------
# Workload GEMM extraction and selection
# ---------------------------------------------------------------------------


def test_recording_backend_counts_shapes_and_ignores_degenerate():
    rec = RecordingGEMMBackend()
    rec.simulate_gemm(8, 16, 32, "bf16")
    rec.simulate_gemm(8, 16, 32, "fp8")
    rec.simulate_gemm(0, 16, 32)
    result = rec.simulate_gemm(4, 4, 4, batch=3)
    assert rec.shapes == {
        GemmShape(8, 16, 32): 1,
        GemmShape(8, 16, 32, dtype="fp8"): 1,
        GemmShape(4, 4, 4, 3): 1,
    }
    assert rec.dtypes["bf16"] == 2 and rec.dtypes["fp8"] == 1
    assert result.forward_time_ms > 0


def test_fp8_workload_records_fp8_gemms():
    cfg = _training_config()
    cfg.model_config.fp8 = "hybrid"
    shapes, dtypes = collect_workload_gemms(cfg)
    assert "fp8" in dtypes
    assert GemmShape(SEQ, FFN, HIDDEN, dtype="fp8") in shapes


def test_gemm_bytes_follow_dtype():
    assert GemmShape(1024, 1024, 1024).nbytes == 3 * 2 * 1024**2
    # fp8 inputs, bf16 output.
    assert GemmShape(1024, 1024, 1024, dtype="fp8").nbytes == (2 * 1 + 2) * 1024**2


def test_dense_workload_gemms_match_swiglu_mlp_and_output_layer():
    shapes, dtypes = collect_workload_gemms(_training_config())
    tokens = SEQ
    # MLP: gate/up fwd, down fwd, and their wgrads.
    assert GemmShape(tokens, FFN, HIDDEN) in shapes
    assert GemmShape(tokens, HIDDEN, FFN) in shapes
    assert GemmShape(HIDDEN, FFN, tokens) in shapes
    # Vocab projection.
    assert GemmShape(tokens, VOCAB, HIDDEN) in shapes
    assert set(dtypes) == {"bf16"}


def test_workload_gemms_follow_tensor_parallel_split():
    tp1, _ = collect_workload_gemms(_training_config(tp=1))
    tp2, _ = collect_workload_gemms(_training_config(tp=2))
    # The simulator's profilers give each TP rank half the tokens of every GEMM.
    assert GemmShape(SEQ, FFN, HIDDEN) in tp1 and GemmShape(SEQ, FFN, HIDDEN) not in tp2
    assert GemmShape(SEQ // 2, FFN, HIDDEN) in tp2
    assert GemmShape(SEQ // 2, HIDDEN, FFN) in tp2
    assert GemmShape(SEQ // 2, VOCAB, HIDDEN) in tp2


def test_moe_workload_records_expert_gemms():
    moe, _ = collect_workload_gemms(_training_config(moe=True))
    expert_tokens = SEQ * 2 // NUM_EXPERTS  # top-2 routing, balanced
    assert GemmShape(expert_tokens, FFN, HIDDEN) in moe
    assert GemmShape(expert_tokens, HIDDEN, FFN) in moe
    assert GemmShape(SEQ, NUM_EXPERTS, HIDDEN) in moe  # router
    assert GemmShape(SEQ, FFN, HIDDEN) not in moe, "every layer is MoE, so no dense MLP GEMM"


def test_select_ranks_by_total_flops_and_filters():
    big = GemmShape(4096, 4096, 4096)
    frequent = GemmShape(2048, 4096, 4096)
    tiny = GemmShape(64, 64, 64)
    huge = GemmShape(65536, 65536, 1024)
    selected = select_calibration_gemms({big: 1, frequent: 3, tiny: 1000, huge: 1}, max_gemms=4)
    assert [s for s, _ in selected] == [frequent, big]


def test_select_respects_max_gemms():
    counts = {GemmShape(4096 + i, 4096, 4096): 1 for i in range(10)}
    assert len(select_calibration_gemms(counts, max_gemms=3)) == 3


def test_select_falls_back_to_reference_gemm():
    assert select_calibration_gemms({}) == [(REFERENCE_GEMM, 1)]
    assert select_calibration_gemms({GemmShape(32, 32, 32): 5}) == [(REFERENCE_GEMM, 1)]
    fp8_tiny = {GemmShape(32, 32, 32, dtype="fp8"): 5}
    assert select_calibration_gemms(fp8_tiny) == [(GemmShape(8192, 8192, 8192, dtype="fp8"), 1)]


# ---------------------------------------------------------------------------
# Compute-clock back-calculation
# ---------------------------------------------------------------------------


def _cycle_model(cycles_per_flop: float = 1.0 / 2048 / 304):
    """Ideal model: time = flops x cycles_per_flop / clock."""

    def predict(clock_mhz, shape):
        return shape.flops * cycles_per_flop / (clock_mhz * 1e6) * 1e3

    return predict


@pytest.mark.parametrize("true_mhz", [800.0, 1500.0, 2100.0])
def test_solve_clock_recovers_true_clock(true_mhz):
    shape = GemmShape(8192, 8192, 8192)
    predict = _cycle_model()
    mhz, clamped = solve_clock_mhz(lambda f: predict(f, shape), predict(true_mhz, shape))
    assert not clamped
    assert mhz == pytest.approx(true_mhz, abs=1.0)


def test_solve_clock_clamps_outside_search_range():
    predict = lambda f: 1000.0 / f  # noqa: E731
    assert solve_clock_mhz(predict, 1e-6, lo_mhz=100, hi_mhz=4000) == (4000.0, True)
    assert solve_clock_mhz(predict, 1e6, lo_mhz=100, hi_mhz=4000) == (100.0, True)


def test_mfma_bound_matches_mi300x_peak():
    # 1307.4 TF over 1 s on 304 CUs x 2048 FLOP/clk is exactly 2100 MHz.
    flops = 304 * 2048 * 2.1e9
    assert mfma_bound_clock_mhz(flops, 1000.0, "gfx942", 304) == pytest.approx(2100.0)
    assert mfma_bound_clock_mhz(flops, 1000.0, "gfx1100", 304) is None
    # fp8 runs at twice the bf16 rate: 2614.9 TF on MI300X is also 2100 MHz.
    assert mfma_bound_clock_mhz(2 * flops, 1000.0, "gfx942", 304, "fp8") == pytest.approx(2100.0)
    assert mfma_bound_clock_mhz(flops, 1000.0, "gfx942", 304, "mx4") is None
    # MXFP4 on MI355X: 10.1 PF = 256 CU x 2.4 GHz x 16384.
    assert mfma_bound_clock_mhz(256 * 16384 * 2.4e9, 1000.0, "gfx950", 256, "mx4") == pytest.approx(2400.0)


@pytest.mark.parametrize(
    "workload, arch, candidates",
    [
        ("bf16", "gfx942", ["bf16"]),
        ("fp16", "gfx942", ["fp16"]),
        ("fp8", "gfx942", ["fp8", "bf16"]),
        ("mx8", "gfx942", ["fp8", "bf16"]),
        ("mx4", "gfx942", ["fp8", "bf16"]),
        ("mx8", "gfx950", ["mx8", "fp8", "bf16"]),
        ("fp4", "gfx950", ["mx4", "fp8", "bf16"]),
        ("mx4", "gfx1250", ["mx4", "fp8", "bf16"]),
        ("mx6", "gfx950", ["fp8", "bf16"]),
        ("int8", "gfx950", ["bf16"]),
    ],
)
def test_gemm_dtype_candidates(workload, arch, candidates):
    from primus.core.projection.hardware_calibration.compute_clock import (
        gemm_dtype_candidates,
    )

    assert gemm_dtype_candidates(workload, arch) == candidates


def test_aggregate_mfma_bound_mixes_dtypes():
    bf16 = GemmShape(8192, 8192, 8192)
    fp8 = GemmShape(8192, 8192, 8192, dtype="fp8")
    # Both at 100 % MFMA use and 1500 MHz: fp8 takes half the bf16 time.
    bf16_ms = bf16.flops / (304 * 2048 * 1.5e9) * 1e3
    result = back_calculate_compute_clock([(bf16, 1, bf16_ms), (fp8, 1, bf16_ms / 2)], "gfx942", 304, None)
    assert result["mfma_bound_clock_mhz"] == pytest.approx(1500.0)
    assert [row["dtype"] for row in result["gemms"]] == ["bf16", "fp8"]


def test_mx_gemms_skip_origami_and_use_live_sclk():
    predict = _cycle_model(1.0 / 4096 / 256)
    mx4 = GemmShape(8192, 8192, 8192, dtype="mx4")
    bf16 = GemmShape(8192, 8192, 8192)
    only_mx = back_calculate_compute_clock([(mx4, 1, 1.0)], "gfx950", 256, predict, live_sclk_mhz=1850.0)
    assert only_mx["gemms"][0]["origami_clock_mhz"] is None
    assert only_mx["gemms"][0]["mfma_bound_clock_mhz"] is not None
    assert only_mx["method"] == "live-sclk" and only_mx["effective_clock_mhz"] == 1850.0
    # With a modelled GEMM alongside, Origami inverts that one only.
    mixed = back_calculate_compute_clock(
        [(mx4, 5, 1.0), (bf16, 1, predict(1600.0, bf16))], "gfx950", 256, predict, live_sclk_mhz=1850.0
    )
    assert mixed["method"] == "origami-inversion"
    assert mixed["effective_clock_mhz"] == pytest.approx(1600.0, abs=1.0)


def test_live_sclk_used_when_origami_is_unavailable():
    shape = GemmShape(8192, 8192, 8192)
    result = back_calculate_compute_clock([(shape, 1, 2.0)], "gfx1250", 256, None, live_sclk_mhz=1700.0)
    assert result["method"] == "live-sclk" and result["effective_clock_mhz"] == 1700.0


def _matrix_loop(clock_mhz=1500.0, utilisation=0.9, num_cus=100, rate=1000.0, time_ms=100.0):
    flops = clock_mhz * 1e6 * utilisation * num_cus * rate * time_ms / 1e3
    return {
        "dtype": "bf16",
        "waves_per_cu": 16,
        "iterations": 1000,
        "flops": flops,
        "achieved_tflops": flops / (time_ms / 1e3) / 1e12,
        "settle": {"settled": True, "settle_s": 0.5},
        "trials": 5,
        "time_ms": time_ms,
        "clock_mhz": clock_mhz,
        "min_wave_mhz": clock_mhz - 10,
        "max_wave_mhz": clock_mhz + 10,
        "realtime_counter_mhz": 100.0,
    }


def test_matrix_loop_clock_is_the_fallback_after_live_sclk():
    shape = GemmShape(8192, 8192, 8192)
    rates = {"bf16": 1000.0}
    loop = _matrix_loop()
    result = back_calculate_compute_clock(
        [(shape, 1, 2.0)], "gfx-test", 100, None, matrix_rates=rates, matrix_loop=loop
    )
    assert result["method"] == "matrix-loop-cycle-counter" and result["effective_clock_mhz"] == 1500.0
    # The rate clock is the cycle-counter clock times the loop's matrix-core utilisation.
    assert result["matrix_loop"]["rate_clock_mhz"] == pytest.approx(1350.0)
    live = back_calculate_compute_clock(
        [(shape, 1, 2.0)], "gfx-test", 100, None, live_sclk_mhz=1450.0, matrix_loop=_matrix_loop()
    )
    assert live["method"] == "live-sclk" and live["matrix_loop"]["rate_clock_mhz"] is None
    failed = back_calculate_compute_clock(
        [(shape, 1, 2.0)], "gfx-test", 100, None, matrix_rates=rates, matrix_loop={"error": "boom"}
    )
    assert failed["method"] == "mfma-peak-lower-bound"


def test_matrix_loop_clock_from_counters():
    import torch

    from primus.core.projection.hardware_calibration.matrix_core_loop import (
        _clock_from_counters,
    )

    # Two waves over a 10 ms kernel with a 100 MHz real-time counter: 1500 and 1520 MHz.
    times = torch.tensor([[0, 15_000_000, 0, 1_000_000], [5, 5 + 7_600_000, 500_000, 1_000_000]])
    clock = _clock_from_counters(times.flatten(), kernel_ms=10.0)
    assert clock["realtime_counter_mhz"] == pytest.approx(100.0)
    assert (clock["min_wave_mhz"], clock["max_wave_mhz"]) == pytest.approx((1500.0, 1520.0))


def test_matrix_loop_settles_on_its_own_counter():
    from primus.core.projection.hardware_calibration.matrix_core_loop import (
        _settle_on_counter,
    )

    clocks = iter([1900.0, 1800.0, 1700.0, 1702.0, 1701.0, 1700.0])
    settle = _settle_on_counter(lambda: next(clocks), min_s=0.0, max_s=60.0)
    assert settle["settled"] and settle["settled_mhz"] == 1701.0 and settle["signal"] == "cycle-counter"
    never = _settle_on_counter(iter([1000.0, 2000.0] * 10).__next__, min_s=0.0, max_s=0.0)
    assert never["settled"] is False


def test_matrix_loop_runs_only_with_flydsl_on_a_supported_arch(monkeypatch):
    from primus.core.projection.hardware_calibration import (
        calibration,
        matrix_core_loop,
    )

    assert "no matrix-core loop" in matrix_core_loop.matrix_loop_unavailable_reason("gfx942")
    monkeypatch.setattr(matrix_core_loop.importlib.util, "find_spec", lambda name: None)
    assert matrix_core_loop.matrix_loop_unavailable_reason("gfx1250") == "flydsl is not installed"
    assert calibration._run_matrix_loop(None, _unknown_device(), None) is None


def test_matrix_loop_failure_is_recorded_not_raised(monkeypatch):
    from primus.core.projection.hardware_calibration import calibration

    def boom(*args, **kwargs):
        raise RuntimeError("no kernel")

    monkeypatch.setattr(calibration, "matrix_loop_unavailable_reason", lambda arch, dtype="bf16": None)
    monkeypatch.setattr(calibration, "run_matrix_core_loop", boom)
    assert calibration._run_matrix_loop(None, _unknown_device(), None) == {"error": "RuntimeError: no kernel"}


def test_matrix_loop_variants():
    from primus.core.projection.hardware_calibration import matrix_core_loop

    # mx8 is the 16x16x128 scaled FP8 WMMA: 4x the K of the 16x16x32 bf16 one
    assert set(matrix_core_loop.LOOP_DTYPES) == {"bf16", "mx8"}
    assert matrix_core_loop.FLOPS_PER_WMMA["mx8"] == 4 * matrix_core_loop.FLOPS_PER_WMMA["bf16"] == 65536
    assert "no fp4 matrix-core loop" in matrix_core_loop.matrix_loop_unavailable_reason("gfx1250", "fp4")
    assert "no matrix-core loop" in matrix_core_loop.matrix_loop_unavailable_reason("gfx942", "mx8")
    with pytest.raises(ValueError, match="no fp4 matrix-core loop"):
        matrix_core_loop.run_matrix_core_loop(None, 1, dtype="fp4")


def test_run_matrix_loop_passes_the_variant(monkeypatch):
    from primus.core.projection.hardware_calibration import calibration

    seen = []

    def fake(device, num_cus, sampler=None, min_settle_s=0.0, dtype="bf16"):
        seen.append((dtype, min_settle_s))
        return {"dtype": dtype}

    monkeypatch.setattr(calibration, "matrix_loop_unavailable_reason", lambda arch, dtype="bf16": None)
    monkeypatch.setattr(calibration, "run_matrix_core_loop", fake)
    assert (
        calibration._run_matrix_loop(None, _unknown_device(), None, dtype="mx8", min_settle_s=1.0)["dtype"]
        == "mx8"
    )
    assert calibration._run_matrix_loop(None, _unknown_device(), None)["dtype"] == "bf16"
    assert seen == [("mx8", 1.0), ("bf16", calibration.DEFAULT_MIN_SETTLE_S)]


def _fake_timer(monkeypatch, failing):
    from primus.core.projection.hardware_calibration import calibration

    timed = []

    def fake_time(shape, device, **kwargs):
        timed.append(shape.dtype)
        if shape.dtype in failing:
            raise failing[shape.dtype]
        return 1.0, {"settled": True}

    monkeypatch.setattr(calibration, "time_gemm_ms", fake_time)
    return calibration, timed


def test_workload_gemm_falls_back_to_bf16_when_fp8_unavailable(monkeypatch):
    calibration, timed = _fake_timer(monkeypatch, {"fp8": RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")})
    measured, ms, _, note = calibration._time_workload_gemm(
        GemmShape(4096, 4096, 4096, dtype="mx8"), None, "gfx942"
    )
    assert timed == ["fp8", "bf16"]
    assert measured.dtype == "bf16" and ms == 1.0
    assert note == "mx8 GEMMs timed as bf16 (fp8 unavailable: RuntimeError)"


def test_workload_gemm_falls_back_from_native_mx_to_fp8(monkeypatch):
    calibration, timed = _fake_timer(monkeypatch, {"mx4": NotImplementedError("only on gfx950")})
    measured, _, _, note = calibration._time_workload_gemm(
        GemmShape(4096, 4096, 4096, dtype="mx4"), None, "gfx1250"
    )
    assert timed == ["mx4", "fp8"]
    assert measured.dtype == "fp8"
    assert note == "mx4 GEMMs timed as fp8 (mx4 unavailable: NotImplementedError)"


def test_workload_gemm_runs_native_mx(monkeypatch):
    calibration, timed = _fake_timer(monkeypatch, {})
    measured, _, _, note = calibration._time_workload_gemm(GemmShape(64, 64, 64, dtype="fp4"), None, "gfx950")
    assert measured.dtype == "mx4" and note is None
    measured, _, _, note = calibration._time_workload_gemm(GemmShape(64, 64, 64, dtype="mx8"), None, "gfx942")
    assert measured.dtype == "fp8" and note == "mx8 GEMMs timed as fp8"


def test_back_calculate_with_origami_style_predictor():
    predict = _cycle_model()
    true_mhz = 1600.0
    shapes = [(GemmShape(8192, 8192, 8192), 2), (GemmShape(4096, 14336, 4096), 3)]
    measurements = [(s, c, predict(true_mhz, s)) for s, c in shapes]
    result = back_calculate_compute_clock(measurements, "gfx942", 304, predict)
    assert result["method"] == "origami-inversion"
    assert result["effective_clock_mhz"] == pytest.approx(true_mhz, abs=1.0)
    for row in result["gemms"]:
        assert row["origami_clock_mhz"] == pytest.approx(true_mhz, abs=1.0)
        # The ideal model runs at 100 % MFMA use, so both estimates agree.
        assert row["mfma_bound_clock_mhz"] == pytest.approx(true_mhz, rel=1e-6)


def test_back_calculate_without_origami_reports_lower_bound():
    shape = GemmShape(8192, 8192, 8192)
    measured_ms = _cycle_model()(1000.0, shape) * 2  # 50 % MFMA use at 2 GHz
    result = back_calculate_compute_clock([(shape, 1, measured_ms)], "gfx942", 304, None)
    assert result["method"] == "mfma-peak-lower-bound"
    assert result["effective_clock_mhz"] == pytest.approx(500.0)
    assert result["gemms"][0]["origami_clock_mhz"] is None


@pytest.mark.skipif(importlib.util.find_spec("origami") is None, reason="origami is not installed")
def test_origami_predictor_is_monotonic_in_clock():
    from primus.core.projection.hardware_calibration.compute_clock import (
        make_origami_predictor,
    )

    predict = make_origami_predictor("mi300x", 304)
    assert predict is not None
    shape = GemmShape(8192, 8192, 8192)
    times = [predict(mhz, shape) for mhz in (1000, 1500, 2000, 2500)]
    assert times == sorted(times, reverse=True)


def test_origami_predictor_unknown_profile_is_none():
    from primus.core.projection.hardware_calibration.compute_clock import (
        make_origami_predictor,
    )

    assert make_origami_predictor("not-a-gpu", 304) is None


# ---------------------------------------------------------------------------
# Device identification and sysfs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arch,cus,vram_gib,expected",
    [
        ("gfx942:sramecc+:xnack-", 304, 192, "mi300x"),
        ("gfx942", 304, 256, "mi325x"),
        ("gfx942", 228, 128, "mi300a"),
        ("gfx950", 256, 288, "mi355x"),
        ("gfx1100", 48, 24, None),
    ],
)
def test_resolve_profile_key(arch, cus, vram_gib, expected):
    assert resolve_profile_key(arch, cus, vram_gib * 1024**3) == expected


def test_read_dpm_table_levels_and_current(tmp_path):
    sclk = tmp_path / "pp_dpm_sclk"
    sclk.write_text("S: 1532Mhz *\n1: 500Mhz \n2: 2100Mhz \n")
    assert read_dpm_table(str(sclk)) == ([500, 2100], 1532)

    mclk = tmp_path / "pp_dpm_mclk"
    mclk.write_text("0: 900Mhz \n1: 1300Mhz *\n2: 1500Mhz \n")
    assert read_dpm_table(str(mclk)) == ([900, 1300, 1500], 1300)

    mid_transition = tmp_path / "pp_dpm_mclk_none"
    mid_transition.write_text("0: 900Mhz \n1: 1300Mhz \n")
    assert read_dpm_table(str(mid_transition)) == ([900, 1300], None)

    assert read_dpm_table(str(tmp_path / "missing")) == ([], None)


# ---------------------------------------------------------------------------
# Live clocks: steady-state wait and window-only sampling
# ---------------------------------------------------------------------------


class _ScriptedReader:
    """Replays a list of (sclk, mclk) readings, repeating the last one."""

    source = "fake"

    def __init__(self, values):
        self._values = list(values)
        self.reads = 0

    def read(self):
        sclk, mclk = self._values[min(self.reads, len(self._values) - 1)]
        self.reads += 1
        return ClockReading(sclk_mhz=sclk, mclk_mhz=mclk, xcd_sclks_mhz=[int(sclk), int(sclk) - 40])

    def close(self):
        pass


def _short_step():
    import time

    time.sleep(0.002)


def test_settle_waits_past_boost_until_clock_is_stable():
    # Boost at 2100, a power-management dip, then steady near 1500.
    reader = _ScriptedReader([(2100, 900)] * 3 + [(800, 900)] * 3 + [(1500, 900)] * 50)
    out = run_until_settled(_short_step, reader, "sclk", min_s=0.0, window_s=0.02, max_s=5.0)
    assert out["settled"] is True
    assert out["settled_mhz"] == pytest.approx(1500.0)
    assert reader.reads >= 6 + 5


def test_settle_tracks_mclk_for_memory_bound_work():
    ramp = [(2000, mclk) for mclk in (900, 1100, 1300, 1450)] + [(2000, 1500)] * 50
    out = run_until_settled(_short_step, _ScriptedReader(ramp), "mclk", min_s=0.0, window_s=0.02)
    assert out["settled"] is True
    assert out["settled_mhz"] == pytest.approx(1500.0)


def test_settle_gives_up_and_flags_unstable_clock():
    flapping = [(1000, 900), (2000, 900)] * 100_000
    out = run_until_settled(lambda: None, _ScriptedReader(flapping), "sclk", min_s=0.0, max_s=0.05)
    assert out["settled"] is False


def test_settle_without_reader_runs_for_min_duration():
    calls = []
    out = run_until_settled(lambda: calls.append(1), None, "sclk", min_s=0.02)
    assert out["settled"] is None
    assert out["settle_s"] >= 0.02 and calls


def test_sampler_keeps_only_readings_inside_window():
    import time

    reader = _ScriptedReader([(1500, 1300)])
    with ClockSampler(reader, interval_s=0.001) as sampler:
        time.sleep(0.05)
        assert sampler.readings == []
        with sampler.window():
            time.sleep(0.05)
    summary = sampler.summary()
    assert summary["source"] == "fake"
    assert summary["sclk"]["median_mhz"] == 1500.0
    assert summary["sclk"]["per_xcd_median_mhz"] == [1500.0, 1460.0]
    assert summary["mclk"]["median_mhz"] == 1300.0


def test_sysfs_reader_reports_live_level_not_ceiling(tmp_path):
    (tmp_path / "pp_dpm_sclk").write_text("S: 1532Mhz *\n1: 500Mhz \n2: 2100Mhz \n")
    (tmp_path / "pp_dpm_mclk").write_text("0: 900Mhz \n1: 1300Mhz *\n2: 1500Mhz \n")
    reading = SysfsClockReader(str(tmp_path)).read()
    assert (reading.sclk_mhz, reading.mclk_mhz) == (1532.0, 1300.0)


def test_amdsmi_reader_averages_xcds_and_drops_invalid(monkeypatch):
    from primus.core.projection.hardware_calibration import device_info

    fake = SimpleNamespace(
        amdsmi_init=lambda: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: ["h0", "h1"],
        amdsmi_get_gpu_device_bdf=lambda h: {"h0": "0000:83:00.0", "h1": "0000:93:00.0"}[h],
        amdsmi_get_gpu_metrics_info=lambda h: {
            "current_gfxclks": [1500, 1460, "N/A", 65535],
            "current_uclk": 1500,
        },
    )
    monkeypatch.setattr(device_info, "_import_amdsmi", lambda: fake)
    reading = device_info.AmdSmiClockReader("0000:83:00.0").read()
    assert reading.xcd_sclks_mhz == [1500, 1460]
    assert reading.sclk_mhz == pytest.approx(1480.0)
    assert reading.mclk_mhz == 1500.0
    with pytest.raises(RuntimeError):
        device_info.AmdSmiClockReader("0000:ff:00.0")


def test_amdsmi_reader_falls_back_to_per_aid_uclk(monkeypatch):
    """Parts that report UCLK per AID leave current_uclk at "N/A"; the mean of the valid AIDs is used."""
    from primus.core.projection.hardware_calibration import device_info

    fake = SimpleNamespace(
        amdsmi_init=lambda: None,
        amdsmi_shut_down=lambda: None,
        amdsmi_get_processor_handles=lambda: ["h0"],
        amdsmi_get_gpu_device_bdf=lambda h: "0000:01:00.0",
        amdsmi_get_gpu_metrics_info=lambda h: {
            "current_gfxclks": [1500, 1460],
            "current_uclk": "N/A",
            "current_uclk_aid": [1000, 1200, 65535],
        },
    )
    monkeypatch.setattr(device_info, "_import_amdsmi", lambda: fake)
    reading = device_info.AmdSmiClockReader("0000:01:00.0").read()
    assert reading.mclk_mhz == pytest.approx(1100.0)


# ---------------------------------------------------------------------------
# Clock model from a registered (e.g. out-of-tree) GEMM backend
# ---------------------------------------------------------------------------

_FAKE_RATES = {"bf16": 1000.0, "fp8": 2000.0}


def _fake_backend_factory(known_profiles=("fake-arch",), hbm_gbps=1234.0):
    from primus.core.projection.simulation_backends.base import (
        GEMMSimulationBackend,
        SimulationResult,
    )

    class FakeBackend(GEMMSimulationBackend):
        def __init__(self, gpu_arch=None, gpu_clock_mhz=None, n_cu_override=None, **_):
            if gpu_arch not in known_profiles:
                raise ValueError(f"unknown profile {gpu_arch}")
            self.clock = gpu_clock_mhz or 1000
            self.n_cu = n_cu_override

        def name(self):
            return "fake"

        def is_available(self):
            return True

        @property
        def hbm_bandwidth_gbps(self):
            return hbm_gbps

        def matrix_flops_per_cu_per_clk(self):
            return dict(_FAKE_RATES)

        def simulate_gemm(self, m, n, k, dtype="bf16", trans_a=False, trans_b=False, batch=1):
            flops = 2.0 * m * n * k * batch
            ms = flops / (self.n_cu * _FAKE_RATES["bf16"] * self.clock * 1e6) * 1e3
            return SimulationResult(forward_time_ms=ms)

    return FakeBackend


def _unknown_device(**kw):
    from primus.core.projection.hardware_calibration.device_info import DeviceInfo

    fields = dict(
        index=0,
        name="test device",
        gcn_arch="gfx1250",
        num_cus=100,
        total_memory_bytes=1,
        profile_key=None,
        peak_hbm_gbps=None,
        max_sclk_mhz=None,
        max_mclk_mhz=None,
    )
    fields.update(kw)
    return DeviceInfo(**fields)


@pytest.fixture
def fake_backend(monkeypatch):
    from primus.core.projection.simulation_backends import base

    monkeypatch.setitem(base._GEMM_BACKEND_REGISTRY, "fake", _fake_backend_factory())
    return "fake"


def test_backend_predictor_inverts_to_the_true_clock(fake_backend):
    from primus.core.projection.hardware_calibration.compute_clock import (
        make_backend_predictor,
    )

    predict, backend = make_backend_predictor(fake_backend, "fake-arch", 100)
    assert backend.hbm_bandwidth_gbps == 1234.0
    shape = GemmShape(8192, 8192, 8192)
    measured_ms = predict(1700.0, shape)
    result = back_calculate_compute_clock(
        [(shape, 1, measured_ms)], "gfx1250", 100, predict, matrix_rates=_FAKE_RATES, model="fake"
    )
    assert result["method"] == "model-inversion" and result["model"] == "fake"
    assert result["effective_clock_mhz"] == pytest.approx(1700.0, abs=1.0)
    # The backend's matrix rates give the lower bound on an arch with no built-in table.
    assert result["mfma_bound_clock_mhz"] == pytest.approx(1700.0, abs=1.0)


def test_backend_predictor_unknown_backend_or_profile_is_none(fake_backend):
    from primus.core.projection.hardware_calibration.compute_clock import (
        make_backend_predictor,
    )

    assert make_backend_predictor("not-registered", "fake-arch", 100) == (None, None)
    assert make_backend_predictor(fake_backend, "other-arch", 100) == (None, None)


def test_clock_model_uses_gpu_arch_only_on_an_unrecognised_device(fake_backend):
    from primus.core.projection.hardware_calibration.calibration import _clock_model

    model = _clock_model(_unknown_device(), gemm_backend=fake_backend, gpu_arch="Fake-Arch")
    assert (model["name"], model["profile_key"], model["profile_source"]) == (
        "fake",
        "fake-arch",
        "--gpu-arch",
    )
    assert model["peak_hbm_gbps"] == 1234.0 and model["matrix_rates"] == _FAKE_RATES
    # A recognised device keeps its own profile: --gpu-arch names the projection target, not the bench GPU.
    known = _unknown_device(gcn_arch="gfx942", profile_key="mi300x", peak_hbm_gbps=5300.0)
    model = _clock_model(known, gemm_backend=fake_backend, gpu_arch="fake-arch")
    assert model["profile_key"] == "mi300x" and model["profile_source"] == "device"
    assert model["name"] != "fake" and model["peak_hbm_gbps"] == 5300.0
    # Nothing to model with: no profile at all.
    model = _clock_model(_unknown_device(), gemm_backend=fake_backend, gpu_arch=None)
    assert model["predictor"] is None and model["peak_hbm_gbps"] is None


def test_report_names_a_non_origami_clock_model():
    from primus.core.projection.hardware_calibration.calibration import _model_label

    comp = {"model": "fake", "model_profile_key": "fake-arch", "model_profile_source": "--gpu-arch"}
    assert _model_label(comp) == "fake (fake-arch from --gpu-arch)"
    assert _model_label({"model": "origami", "model_profile_source": "device"}) == "Origami"


# ---------------------------------------------------------------------------
# Memory-clock arithmetic
# ---------------------------------------------------------------------------


def test_analyze_memory_clock_mi325x():
    out = analyze_memory_clock(4800.0, peak_gbps=6000.0, max_mclk_mhz=1500, observed_mclk_mhz=1300.0)
    assert out["efficiency_vs_peak"] == pytest.approx(0.8)
    assert out["bytes_per_mclk_cycle"] == pytest.approx(4000.0)
    assert out["min_mclk_mhz_at_full_efficiency"] == pytest.approx(1200.0)
    assert out["efficiency_at_observed_mclk"] == pytest.approx(4800.0 / 5200.0)


def test_analyze_memory_clock_without_spec():
    out = analyze_memory_clock(4800.0, peak_gbps=None, max_mclk_mhz=None, observed_mclk_mhz=None)
    assert out["efficiency_vs_peak"] is None
    assert out["min_mclk_mhz_at_full_efficiency"] is None


# ---------------------------------------------------------------------------
# STREAM -> model HBM bandwidth
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_hbm_override(monkeypatch):
    monkeypatch.delenv(HBM_BANDWIDTH_ENV, raising=False)
    monkeypatch.delenv(STREAM_DERATE_ENV, raising=False)
    set_hbm_bandwidth_override(None)
    set_calibrated_hbm_bandwidth(None)
    yield
    set_hbm_bandwidth_override(None)
    set_calibrated_hbm_bandwidth(None)


def test_model_bandwidth_reproduces_mi325x_spec_peak(clean_hbm_override):
    # Llama-3-8B layer on MI325X: STREAM 4761 GB/s, memory-bound kernels at 72 % of it.
    out = derive_model_hbm_bandwidth(4761.0)
    assert out["stream_derate"] == STREAM_WORKLOAD_DERATE == 0.72
    assert out["workload_bandwidth_gbps"] == pytest.approx(3427.9, abs=0.1)
    assert out["model_hbm_bandwidth_gbps"] == pytest.approx(6000.0, rel=0.01)


def test_stream_derate_env_override_and_validation(clean_hbm_override, monkeypatch):
    monkeypatch.setenv(STREAM_DERATE_ENV, "0.5")
    assert derive_model_hbm_bandwidth(4000.0)["workload_bandwidth_gbps"] == pytest.approx(2000.0)
    for bad in ("1.5", "0", "abc"):
        monkeypatch.setenv(STREAM_DERATE_ENV, bad)
        with pytest.raises(ValueError, match=STREAM_DERATE_ENV):
            derive_model_hbm_bandwidth(4000.0)


def test_bad_stream_derate_fails_before_measuring(clean_hbm_override, monkeypatch):
    from primus.core.projection.hardware_calibration import calibration

    monkeypatch.setenv(STREAM_DERATE_ENV, "abc")
    monkeypatch.setattr(calibration, "_measure", lambda *a, **k: pytest.fail("measured with a bad derate"))
    with pytest.raises(ValueError, match=STREAM_DERATE_ENV):
        calibration.run_hardware_calibration(None, device_index=0)


def test_calibrated_bandwidth_uses_slowest_healthy_rank(clean_hbm_override, monkeypatch):
    from primus.core.projection.hardware_calibration import (
        calibrated_model_hbm_bandwidth_gbps,
    )

    assert calibrated_model_hbm_bandwidth_gbps(None) is None
    assert calibrated_model_hbm_bandwidth_gbps({"error": "OOM"}) is None
    payload = _payload(bw=4900.0)
    own = payload["memory"]["model_hbm_bandwidth_gbps"]
    assert calibrated_model_hbm_bandwidth_gbps(payload) == pytest.approx(own)
    payload["per_rank"] = [
        {"rank": 0, "sustained_bandwidth_gbps": 4900.0},
        {"rank": 1, "sustained_bandwidth_gbps": 4800.0},
        {"rank": 2, "error": "RuntimeError: boom"},
    ]
    slowest = derive_model_hbm_bandwidth(4800.0)["model_hbm_bandwidth_gbps"]
    assert calibrated_model_hbm_bandwidth_gbps(payload) == pytest.approx(slowest)
    # A derate set when a saved bench is loaded applies to its STREAM result.
    monkeypatch.setenv(STREAM_DERATE_ENV, "0.36")
    assert calibrated_model_hbm_bandwidth_gbps(payload) == pytest.approx(slowest / 2)


def test_hbm_override_replaces_backend_profile_peak(clean_hbm_override, monkeypatch):
    from primus.core.projection.simulation_backends.origami_backend import (
        OrigamiGEMMBackend,
    )

    backend = OrigamiGEMMBackend(gpu_arch="mi325x")
    assert backend.hbm_bandwidth_gbps == 6000.0
    set_hbm_bandwidth_override(7100.0)
    assert backend.hbm_bandwidth_gbps == 7100.0
    assert resolve_hbm_bytes_per_ms(backend) == pytest.approx(7100.0 * 1e6)
    set_hbm_bandwidth_override(None)
    monkeypatch.setenv(HBM_BANDWIDTH_ENV, "6500")
    assert backend.hbm_bandwidth_gbps == 6500.0
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            set_hbm_bandwidth_override(bad)


@pytest.mark.parametrize("bad", ["0", "-5", "nan", "inf", "fast"])
def test_invalid_hbm_env_is_ignored(clean_hbm_override, monkeypatch, bad):
    from primus.core.projection.simulation_backends.origami_backend import (
        OrigamiGEMMBackend,
    )

    monkeypatch.setenv(HBM_BANDWIDTH_ENV, bad)
    with pytest.warns(UserWarning, match=HBM_BANDWIDTH_ENV):
        assert hbm_bandwidth_override_gbps() is None
    with pytest.warns(UserWarning):
        assert OrigamiGEMMBackend(gpu_arch="mi325x").hbm_bandwidth_gbps == 6000.0


def test_hbm_override_reaches_sdpa_backend(clean_hbm_override):
    from primus.core.projection.simulation_backends import sdpa_simulator

    sdpa = sdpa_simulator.SDPASimulator.__new__(sdpa_simulator.SDPASimulator)
    sdpa._hw = sdpa_simulator._get_hardware_spec("mi325x")
    assert sdpa.hbm_bandwidth_gbps == 6000.0
    set_hbm_bandwidth_override(7100.0)
    assert sdpa.hbm_bandwidth_gbps == 7100.0


def test_projection_applies_calibration_unless_overridden(clean_hbm_override):
    from primus.core.projection.performance_projection import projection

    payload = _payload(bw=4900.0)
    calibrated = payload["memory"]["model_hbm_bandwidth_gbps"]
    projection._apply_calibrated_hbm_bandwidth(payload, rank=0)
    assert hbm_bandwidth_override_gbps() == pytest.approx(calibrated)

    # The calibrated value is not mistaken for a user override by a later run.
    assert projection.user_hbm_bandwidth_gbps() is None

    set_hbm_bandwidth_override(7100.0)
    projection._apply_calibrated_hbm_bandwidth(payload, rank=0)
    assert hbm_bandwidth_override_gbps() == 7100.0

    set_hbm_bandwidth_override(None)
    set_calibrated_hbm_bandwidth(None)
    projection._apply_calibrated_hbm_bandwidth({"error": "OOM"}, rank=0)
    assert hbm_bandwidth_override_gbps() is None


def test_loaded_calibration_reused_unless_skipped(clean_hbm_override, monkeypatch, capsys):
    from primus.core.projection.performance_projection import projection

    payload = _payload(bw=4900.0)
    projection._apply_loaded_calibration(payload, SimpleNamespace(skip_hw_calibration=True), True)
    assert hbm_bandwidth_override_gbps() is None
    assert "Calibration recorded with the loaded bench" in capsys.readouterr().out

    monkeypatch.setenv(SKIP_ENV, "1")
    projection._apply_loaded_calibration(payload, SimpleNamespace(), False)
    assert hbm_bandwidth_override_gbps() is None

    monkeypatch.delenv(SKIP_ENV)
    projection._apply_loaded_calibration(payload, SimpleNamespace(), False)
    assert hbm_bandwidth_override_gbps() == pytest.approx(payload["memory"]["model_hbm_bandwidth_gbps"])

    # A bad derate at load time keeps the profile bandwidth instead of crashing.
    set_calibrated_hbm_bandwidth(None)
    monkeypatch.setenv(STREAM_DERATE_ENV, "2")
    projection._apply_loaded_calibration(payload, SimpleNamespace(), True)
    assert hbm_bandwidth_override_gbps() is None
    assert "not using the calibrated HBM bandwidth" in capsys.readouterr().out


def test_cli_resets_overrides_before_loading_config(clean_hbm_override, tmp_path):
    from primus.core.projection.performance_projection import projection

    set_calibrated_hbm_bandwidth(5000.0)
    args = SimpleNamespace(config=str(tmp_path / "config.yaml"), hbm_bandwidth_gbps=7100.0)
    (tmp_path / "config.yaml").write_text("")
    try:
        projection.launch_projection_from_cli(args, [])
    except Exception:
        pass  # only the overrides set before the config is parsed matter here
    assert projection.user_hbm_bandwidth_gbps() == 7100.0
    set_hbm_bandwidth_override(None)
    assert hbm_bandwidth_override_gbps() is None


# ---------------------------------------------------------------------------
# Skip logic, reporting, gathering, artifact
# ---------------------------------------------------------------------------


def test_skip_reason_env_and_args(monkeypatch):
    monkeypatch.setenv(SKIP_ENV, "1")
    assert calibration_skip_reason() == f"{SKIP_ENV}=1"
    monkeypatch.delenv(SKIP_ENV)
    assert calibration_skip_reason(SimpleNamespace(skip_hw_calibration=True)) == "--skip-hw-calibration"
    assert calibration_skip_reason(SimpleNamespace(profile_only=True)) == "--profile-only"


def _payload(clock=1600.0, bw=4900.0):
    gemm = {
        **GemmShape(8192, 14336, 4096).to_dict(),
        "occurrences": 3,
        "measured_ms": 1.18,
        "achieved_tflops": 813.0,
        "mfma_bound_clock_mhz": 1306.0,
        "origami_clock_mhz": clock,
        "origami_clamped": False,
    }
    return {
        "device": {"index": 0, "name": "AMD", "profile_key": "mi325x", "gcn_arch": "gfx942", "num_cus": 304},
        "compute": {
            "gemms": [gemm],
            "effective_clock_mhz": clock,
            "mfma_bound_clock_mhz": 1306.0,
            "clamped": False,
            "method": "origami-inversion",
            "shape_source": "workload",
            "measured_dtype": "bf16",
            "max_sclk_mhz": 2100,
            "clock_source": "amdsmi",
            "all_settled": True,
            "observed_sclk": {
                "per_xcd_median_mhz": [1540.0, 1520.0],
                "median_mhz": 1530.0,
                "mean_mhz": 1500.0,
                "min_mhz": 900.0,
                "max_mhz": 1540.0,
                "num_samples": 50,
            },
        },
        "memory": {
            "stream": {
                "array_mib": 1024,
                "dtype": "fp32",
                "trials": 50,
                "settle": {"signal": "mclk", "settled": True, "settle_s": 0.8, "settled_mhz": 1300.0},
                "kernels": {k: {"best_gbps": bw} for k in ("copy", "scale", "add", "triad")},
            },
            "sustained_bandwidth_gbps": bw,
            "max_mclk_mhz": 1500,
            "clock_source": "amdsmi",
            "observed_mclk": {"median_mhz": 1300.0},
            **derive_model_hbm_bandwidth(bw),
            **analyze_memory_clock(bw, 6000.0, 1500, 1300.0),
        },
    }


def test_report_contains_headline_numbers(clean_hbm_override):
    report = format_calibration_report(_payload())
    assert "Effective compute clock: 1600 MHz (Origami inversion, 76% of 2100 MHz max)" in report
    assert "--gpu-clock-mhz 1600" in report
    assert "Sustained HBM bandwidth: 4900 GB/s (82% of 6000 GB/s peak)" in report
    assert "Workload HBM bandwidth:  3528 GB/s (STREAM x 0.72 derate" in report
    assert "--hbm-bandwidth-gbps 6233" in report
    assert "Observed SCLK (amdsmi, mean of all XCDs, during timed GEMMs): median 1530 MHz" in report
    assert "per-XCD medians: 1540, 1520 MHz" in report
    assert "Origami-inverted clock is +4.6% vs observed" in report
    assert "Observed MCLK (amdsmi, during timed STREAM, settled after 0.8s): median 1300 MHz" in report
    assert "WARNING" not in report


def test_clock_hint_only_for_a_real_clock():
    payload = _payload()
    payload["compute"]["method"] = "mfma-peak-lower-bound"
    assert "--gpu-clock-mhz" not in format_calibration_report(payload)
    payload["compute"]["method"] = "live-sclk"
    assert "--gpu-clock-mhz 1600" in format_calibration_report(payload)


def test_report_shows_both_matrix_loop_clocks():
    payload = _payload(clock=1500.0)
    loop = _matrix_loop()
    loop.update(rate_clock_mhz=1350.0, observed_sclk={"median_mhz": 1480.0})
    payload["compute"].update(method="matrix-loop-cycle-counter", matrix_loop=loop)
    report = format_calibration_report(payload)
    assert "Effective compute clock: 1500 MHz (shader-cycle counter in the matrix-core loop" in report
    assert "--gpu-clock-mhz 1500" in report
    assert "Matrix-core loop (bf16 WMMA, 16 waves/CU, settled after 0.5s)" in report
    assert (
        "clock from shader-cycle counter: 1500 MHz (waves 1490-1510; real-time counter 100.0 MHz)" in report
    )
    assert "clock from matrix-core rate:     1350 MHz (90% matrix-core utilisation" in report
    assert "observed SCLK during the loop: median 1480 MHz (+1.4% cycle counter vs observed)" in report
    loop["rate_clock_mhz"] = None
    assert "n/a (no FLOPs/CU/clock rate for this part)" in format_calibration_report(payload)
    payload["compute"]["matrix_loop"] = {"error": "RuntimeError: no kernel"}
    assert "Matrix-core loop failed: RuntimeError: no kernel" in format_calibration_report(payload)


def test_report_shows_the_mx8_loop_rate():
    payload = _payload(clock=1500.0)
    bf16 = _matrix_loop()
    bf16.update(flops_per_cu_per_clk=900.0)
    mx8 = _matrix_loop(rate=2600.0)
    mx8.update(dtype="mx8", flops_per_cu_per_clk=2340.0, rate_clock_mhz=None)
    payload["compute"].update(method="matrix-loop-cycle-counter", matrix_loop=bf16, matrix_loop_mx8=mx8)
    report = format_calibration_report(payload)
    assert "sustained bf16 rate: 900 FLOPs/CU/clock at the cycle-counter clock" in report
    assert "Matrix-core loop (mx8 WMMA, 16 waves/CU" in report
    assert "sustained mx8 rate: 2340 FLOPs/CU/clock at the cycle-counter clock" in report


def test_report_shows_gemm_dtype_and_fallback_note():
    payload = _payload()
    payload["compute"]["gemms"][0]["dtype"] = "fp8"
    payload["compute"]["measured_dtype"] = "fp8"
    payload["compute"]["dtype_notes"] = ["mx8 GEMMs timed as fp8"]
    report = format_calibration_report(payload)
    assert "Compute clock from 1 GEMM(s), fp8," in report
    row = next(line.split() for line in report.splitlines() if line.split()[:3] == ["8192", "14336", "4096"])
    assert row[3:6] == ["1", "fp8", "3"]  # batch, dtype, count
    assert "note: mx8 GEMMs timed as fp8" in report


def test_report_warns_when_clocks_never_settled():
    payload = _payload()
    payload["compute"]["all_settled"] = False
    payload["memory"]["stream"]["settle"] = {"signal": "mclk", "settled": False, "settle_s": 5.0}
    report = format_calibration_report(payload)
    assert "SCLK did not settle" in report
    assert "MCLK did not settle" in report


def test_report_lists_every_rank():
    payload = _payload()
    payload["per_rank"] = [
        {
            "rank": 0,
            "effective_clock_mhz": 1600.0,
            "observed_sclk_median_mhz": 1530.0,
            "sustained_bandwidth_gbps": 4900.0,
        },
        {"rank": 1, "error": "RuntimeError: boom"},
    ]
    report = format_calibration_report(payload)
    assert "Per GPU (2 ranks)" in report
    assert "failed: RuntimeError: boom" in report


def test_report_for_failed_rank():
    assert "Calibration failed on this rank: OOM" in format_calibration_report({"error": "OOM"})


def test_gather_is_noop_without_distributed():
    payload = _payload()
    assert gather_rank_summaries(payload) is payload
    assert "per_rank" not in payload


def test_run_hardware_calibration_helper_returns_error_payload(monkeypatch):
    from primus.core.projection.performance_projection import projection

    monkeypatch.setattr(
        "primus.core.projection.hardware_calibration.calibration_skip_reason", lambda args=None: None
    )

    def boom(_config, **_kwargs):
        raise RuntimeError("no device")

    monkeypatch.setattr("primus.core.projection.hardware_calibration.run_hardware_calibration", boom)
    out = projection._run_hardware_calibration(_training_config(), "megatron", 0, SimpleNamespace())
    assert out == {"error": "RuntimeError: no device"}


def test_run_hardware_calibration_helper_passes_the_gemm_model_args(monkeypatch):
    from primus.core.projection.performance_projection import projection

    monkeypatch.setattr(
        "primus.core.projection.hardware_calibration.calibration_skip_reason", lambda args=None: None
    )
    seen = {}

    def record(_config, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr("primus.core.projection.hardware_calibration.run_hardware_calibration", record)
    args = SimpleNamespace(gemm_backend="fake", gpu_arch="fake-arch")
    projection._run_hardware_calibration(_training_config(), "megatron", 0, args)
    assert seen == {"gemm_backend": "fake", "gpu_arch": "fake-arch"}


def test_run_hardware_calibration_helper_skips_jax_backends(monkeypatch):
    from primus.core.projection.performance_projection import projection

    monkeypatch.setattr(
        "primus.core.projection.hardware_calibration.calibration_skip_reason", lambda args=None: None
    )
    assert projection._run_hardware_calibration(_training_config(), "maxtext", 0, SimpleNamespace()) is None


def test_artifact_round_trip_keeps_calibration(tmp_path):
    from primus.core.projection.performance_projection.projection import (
        _load_profiling_results,
        _save_profiling_results,
    )

    payload = _payload()
    path = tmp_path / "bench.json"
    _save_profiling_results({0: {"type": "dense"}, PAYLOAD_KEY: payload}, {}, str(path))
    loaded, _ = _load_profiling_results(str(path))
    assert loaded[PAYLOAD_KEY]["compute"]["effective_clock_mhz"] == payload["compute"]["effective_clock_mhz"]
    assert (
        loaded[PAYLOAD_KEY]["memory"]["sustained_bandwidth_gbps"]
        == payload["memory"]["sustained_bandwidth_gbps"]
    )


# ---------------------------------------------------------------------------
# On-GPU
# ---------------------------------------------------------------------------


def _has_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except ImportError:
        return False


requires_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs a GPU")


@requires_gpu
def test_stream_reports_positive_bandwidth_per_kernel():
    import torch

    from primus.core.projection.hardware_calibration.stream_bandwidth import run_stream

    result = run_stream(torch.device("cuda", 0), array_mib=256, trials=3, min_settle_s=0.0)
    assert set(result["kernels"]) == {"copy", "scale", "add", "triad"}
    for kernel in result["kernels"].values():
        assert kernel["best_gbps"] > 0
        assert kernel["best_gbps"] >= kernel["mean_gbps"]


@requires_gpu
def test_time_gemm_is_positive_and_scales_with_work():
    import torch

    from primus.core.projection.hardware_calibration.compute_clock import time_gemm_ms

    device = torch.device("cuda", 0)
    small, _ = time_gemm_ms(GemmShape(2048, 2048, 2048), device, trials=3, min_settle_s=0.0)
    large, _ = time_gemm_ms(GemmShape(4096, 4096, 4096), device, trials=3, min_settle_s=0.0)
    batched, _ = time_gemm_ms(GemmShape(1024, 1024, 1024, batch=4), device, trials=3, min_settle_s=0.0)
    assert 0 < small < large
    assert batched > 0


@requires_gpu
def test_time_gemm_runs_fp8_faster_than_bf16():
    import torch

    from primus.core.projection.hardware_calibration.compute_clock import time_gemm_ms

    device = torch.device("cuda", 0)
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] not in ("gfx942", "gfx950"):
        pytest.skip("fp8 matrix cores need gfx942 / gfx950")
    bf16, _ = time_gemm_ms(GemmShape(8192, 8192, 8192), device, trials=3, min_settle_s=0.0)
    fp8, _ = time_gemm_ms(GemmShape(8192, 8192, 8192, dtype="fp8"), device, trials=3, min_settle_s=0.0)
    batched, _ = time_gemm_ms(
        GemmShape(2048, 2048, 2048, batch=2, dtype="fp8"), device, trials=3, min_settle_s=0.0
    )
    assert 0 < fp8 < bf16
    assert batched > 0


@requires_gpu
def test_mx_gemms_run_natively_or_fall_back_to_fp8():
    import torch

    from primus.core.projection.hardware_calibration import calibration

    device = torch.device("cuda", 0)
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch not in ("gfx942", "gfx950"):
        pytest.skip("fp8 matrix cores need gfx942 / gfx950")
    kw = dict(trials=3, min_settle_s=0.0)
    for dtype in ("mx8", "mx4"):
        # Claim MX support so parts without it exercise the real fallback.
        shape = GemmShape(8192, 8192, 8192, batch=1 if dtype == "mx8" else 2, dtype=dtype)
        measured, ms, _, note = calibration._time_workload_gemm(shape, device, "gfx950", **kw)
        assert ms > 0
        if arch == "gfx950":
            assert measured.dtype == dtype and note is None
        else:
            assert measured.dtype == "fp8" and f"{dtype} unavailable" in note


@requires_gpu
def test_matrix_loop_cycle_counter_clock_is_plausible():
    import torch

    from primus.core.projection.hardware_calibration.matrix_core_loop import (
        matrix_loop_unavailable_reason,
        run_matrix_core_loop,
    )

    props = torch.cuda.get_device_properties(0)
    reason = matrix_loop_unavailable_reason(props.gcnArchName.split(":")[0])
    if reason:
        pytest.skip(reason)
    loop = run_matrix_core_loop(
        torch.device("cuda", 0),
        props.multi_processor_count,
        min_settle_s=0.0,
        trials=3,
        target_kernel_ms=20.0,
    )
    assert loop["achieved_tflops"] > 0 and loop["realtime_counter_mhz"] > 0
    assert 100 < loop["min_wave_mhz"] <= loop["clock_mhz"] <= loop["max_wave_mhz"] < 4000


@requires_gpu
def test_end_to_end_calibration_leaves_no_memory_behind():
    import torch

    from primus.core.projection.hardware_calibration import run_hardware_calibration

    torch.cuda.set_device(0)
    before = torch.cuda.memory_allocated(0)
    payload = run_hardware_calibration(_training_config(), device_index=0, max_gemms=2, stream_array_mib=256)
    assert torch.cuda.memory_allocated(0) == before
    assert torch.cuda.max_memory_allocated(0) == before

    compute = payload["compute"]
    assert compute["shape_source"] == "workload"
    assert 1 <= len(compute["gemms"]) <= 2
    assert compute["effective_clock_mhz"] is None or compute["effective_clock_mhz"] > 0
    assert payload["memory"]["sustained_bandwidth_gbps"] > 0
    assert "Sustained HBM bandwidth" in format_calibration_report(payload)
