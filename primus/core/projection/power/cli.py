###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus-cli projection power-fit`` and ``power-sample``."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import subprocess
import time


def add_power_projection_args(parser) -> None:
    """Power flags on the performance projection suites."""
    parser.add_argument(
        "--power-report",
        action="store_true",
        default=False,
        help=(
            "Add a power projection to the performance projection: per-GPU power under the\n"
            "power cap, the clock the cap forces, power-capped tokens/s, energy per token and\n"
            "node / cluster / facility power. Implied by --power-config or --power-cap-w.\n"
        ),
    )
    parser.add_argument(
        "--power-config",
        type=str,
        default=None,
        help=(
            "YAML with power settings: power.{gpu_arch, cap_w, cap_mode, model, profile,\n"
            "profile_files, footprint}, infrastructure.{...} and capacity.{facility_power_kw |\n"
            "it_power_kw, caps_w, max_nodes}. A fitted profile from 'power-fit' is also accepted.\n"
        ),
    )
    parser.add_argument(
        "--power-cap-w",
        type=float,
        default=None,
        help=(
            "Per-GPU board power cap in watts (the customer's power limit). Defaults to the\n"
            "GPU's published total board power. Also PRIMUS_POWER_CAP_W.\n"
        ),
    )
    parser.add_argument(
        "--power-cap-mode",
        type=str,
        default=None,
        choices=["instantaneous", "average"],
        help=(
            "How the cap is enforced: 'instantaneous' (default) caps every phase of the\n"
            "iteration; 'average' caps only the iteration-average power.\n"
        ),
    )
    parser.add_argument(
        "--power-cap-sweep-w",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Also solve the power model at each of these per-GPU caps (W) and print one\n"
            "'Cap Sweep' line per cap: tokens/s, average power, tokens/J and, with a cost:\n"
            "section in --power-config, cost per GPU-hour, tokens/$ and perf/W/$.\n"
        ),
    )


def add_power_fit_args(parser) -> None:
    parser.add_argument(
        "--telemetry",
        nargs="+",
        default=None,
        help="Telemetry logs: amd-smi / rocm-smi CSV, or JSON lines from 'power-sample'.",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help=(
            "Run records (the <out>.window.json files of 'power-sample') or manifests listing runs:\n"
            "each run is a log, its load window and the FLOP/s and HBM GB/s the workload achieved.\n"
            "The rates give the matrix and HBM activity a raw log lacks, so the fit can separate the\n"
            "terms. Use instead of --telemetry; see the power projection guide for the format.\n"
        ),
    )
    parser.add_argument(
        "--peak-tflops",
        nargs="+",
        default=None,
        metavar="PRECISION=TFLOPS",
        help="Published peak FLOP rate per precision for --runs, e.g. bf16=1307.4 fp8=2614.9.",
    )
    parser.add_argument(
        "--hbm-gbps", type=float, default=None, help="Published HBM bandwidth for --runs (GB/s)."
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="With --runs, keep every N-th sample of each GPU."
    )
    parser.add_argument(
        "--gpu-arch", type=str, default=None, help="Architecture the profile is for (e.g. mi355x)."
    )
    parser.add_argument("--out", type=str, required=True, help="Where to write the fitted profile YAML.")
    parser.add_argument(
        "--matrix-utilization",
        type=float,
        default=None,
        help="Matrix utilization (e.g. reported MFU) to assume when the log has no matrix column.",
    )
    parser.add_argument(
        "--tbp-w", type=float, default=None, help="Board power limit, if not the published TBP."
    )
    parser.add_argument(
        "--peak-clock-mhz", type=float, default=None, help="Peak engine clock, if not published."
    )
    parser.add_argument(
        "--fit-alpha",
        choices=["auto", "yes", "no"],
        default="auto",
        help="Fit the frequency exponent (auto: only if the clock varies in the log).",
    )
    parser.add_argument(
        "--fit-knee",
        choices=["auto", "yes", "no"],
        default="auto",
        help=(
            "Fit the clock below which power falls linearly with the clock (auto: only if busy\n"
            "samples reach low clocks).\n"
        ),
    )
    parser.add_argument(
        "--memory-speed-min",
        type=float,
        default=None,
        help=(
            "Rate of memory-bound work with the memory and fabric clocks at their lowest over the top\n"
            "(a copy timed at both). Used when the log has those clocks and they move. With --runs it\n"
            "is taken from copy runs at both settings when the manifest has them.\n"
        ),
    )
    window = parser.add_mutually_exclusive_group()
    window.add_argument(
        "--window",
        nargs=2,
        type=float,
        metavar=("START_UNIX", "END_UNIX"),
        default=None,
        help="Fit only samples inside the load window (Unix seconds).",
    )
    window.add_argument(
        "--window-file",
        type=str,
        default=None,
        help=(
            "JSON with the load window: start_unix/end_unix (written by 'power-sample'),\n"
            "benchmark_start_time_unix/benchmark_end_time_unix, or start/end.\n"
        ),
    )
    window.add_argument(
        "--auto-window",
        action="store_true",
        default=False,
        help="Use the span from the first to the last sample with GFX activity >= 50%%.",
    )
    parser.add_argument(
        "--trim-s",
        nargs=2,
        type=float,
        metavar=("HEAD_S", "TAIL_S"),
        default=None,
        help="Shrink the window by HEAD_S after the start (warmup) and TAIL_S before the end.",
    )
    parser.add_argument(
        "--max-gap-s",
        type=float,
        default=None,
        help="Largest gap between samples that still counts as continuous coverage (default 3 s).",
    )
    parser.add_argument(
        "--allow-invalid-window",
        action="store_true",
        default=False,
        help="Fit even when the window does not validate (gaps, partial coverage).",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Print the fit report as JSON.")


def _resolve_window(args, samples):
    from primus.core.projection.power.window import (
        MeasurementWindow,
        auto_window,
        load_window,
    )

    if getattr(args, "window", None):
        window = MeasurementWindow(args.window[0], args.window[1], source="--window")
    elif getattr(args, "window_file", None):
        window = load_window(args.window_file)
    elif getattr(args, "auto_window", False):
        window = auto_window(samples)
        if window is None:
            raise SystemExit("--auto-window needs timestamps and a GFX activity column in the telemetry.")
    else:
        return None
    if getattr(args, "trim_s", None):
        window = window.trimmed(*args.trim_s)
    return window


def _peak_tflops_table(args) -> dict:
    """Peak FLOP rate per precision: the architecture's published rates, then --peak-tflops."""
    table = {}
    arch = (getattr(args, "gpu_arch", None) or "").lower().strip()
    try:
        from primus.core.projection.simulation_backends import sdpa_simulator as hw

        spec = hw._HW_PROFILES.get(arch)
        if spec is not None:
            table = {
                "bf16": spec.peak_tflops_bf16,
                "fp16": spec.peak_tflops_fp16,
                "fp8": spec.peak_tflops_fp8,
            }
    except Exception:
        table = {}
    for item in getattr(args, "peak_tflops", None) or []:
        name, _, value = item.partition("=")
        if not value:
            raise SystemExit(f"--peak-tflops takes PRECISION=TFLOPS, got '{item}'")
        table[name.strip().lower()] = float(value)
    return table


def _load_run_samples(args, base):
    from primus.core.projection.power.runs import (
        describe_runs,
        load_runs,
        memory_speed_from_runs,
        run_samples,
    )

    try:
        runs, warnings = load_runs(
            args.runs,
            base,
            peak_tflops=_peak_tflops_table(args),
            hbm_gbps=getattr(args, "hbm_gbps", None),
            stride=getattr(args, "stride", 1) or 1,
        )
    except ValueError as e:
        raise SystemExit(f"[Primus:Power] {e}")
    if not runs:
        raise SystemExit("[Primus:Power] No usable run: " + ("; ".join(warnings) or "nothing listed"))
    print(f"[Primus:Power] {describe_runs(runs)}")
    speed = getattr(args, "memory_speed_min", None)
    if speed is None:
        speed = memory_speed_from_runs(runs, base.tbp_w)
        if speed is not None:
            print(
                f"  memory-bound rate at the lowest memory clocks, from the copy runs: {speed:.3f} of the top"
            )
    return runs, run_samples(runs), warnings, speed


def run_power_fit(args) -> int:
    from primus.core.projection.power.specs import resolve_power_profile
    from primus.core.projection.power.telemetry import (
        fit_power_profile,
        load_telemetry_files,
        write_profile_yaml,
    )
    from primus.core.projection.power.window import (
        MAX_SAMPLE_GAP_S,
        measure_window,
        samples_in_window,
    )

    overrides = {}
    if args.tbp_w:
        overrides["tbp_w"] = args.tbp_w
    if args.peak_clock_mhz:
        overrides["peak_clock_mhz"] = args.peak_clock_mhz
    base = resolve_power_profile(args.gpu_arch, overrides=overrides or None)
    if base is None:
        raise SystemExit(
            f"No published spec for '{args.gpu_arch}'; pass --tbp-w and --peak-clock-mhz to fit a new profile."
        )
    if bool(args.telemetry) == bool(getattr(args, "runs", None)):
        raise SystemExit(
            "[Primus:Power] Give either --telemetry (raw logs) or --runs (logs with achieved rates)."
        )
    runs, run_warnings, speed_min = None, [], getattr(args, "memory_speed_min", None)
    if getattr(args, "runs", None):
        if args.window or args.window_file or args.auto_window:
            raise SystemExit("[Primus:Power] With --runs each run carries its own load window.")
        runs, samples, run_warnings, speed_min = _load_run_samples(args, base)
        window = None
    else:
        samples = load_telemetry_files(args.telemetry)
        window = _resolve_window(args, samples)
    measurement = None
    if window is not None:
        max_gap = args.max_gap_s if getattr(args, "max_gap_s", None) else MAX_SAMPLE_GAP_S
        measurement = measure_window(samples, window, max_gap_s=max_gap)
        if not measurement.valid and not args.allow_invalid_window:
            raise SystemExit(
                f"[Primus:Power] Load window did not validate ({', '.join(measurement.reasons)}); "
                f"fix the telemetry or pass --allow-invalid-window."
            )
        total = len(samples)
        samples = samples_in_window(samples, window)
        print(
            f"[Primus:Power] Load window {window.duration_s:.1f} s ({window.source}): {len(samples)}/{total} samples"
        )
        print(f"  {measurement.describe()}")
    elif runs is None and any(s.timestamp is not None for s in samples):
        print(
            "[Primus:Power] No load window given; fitting every sample, including warmup and idle tails. "
            "Use --window-file / --window / --auto-window to restrict the fit to the load."
        )
    choice = {"auto": None, "yes": True, "no": False}
    report = fit_power_profile(
        samples,
        base,
        matrix_utilization=args.matrix_utilization,
        fit_alpha=choice[args.fit_alpha],
        memory_speed_min=speed_min,
        fit_knee=choice[getattr(args, "fit_knee", "auto")],
    )
    report.warnings[:0] = run_warnings
    write_profile_yaml(report.profile, args.out, arch=args.gpu_arch or base.name)
    run_errors = _run_errors(runs, report) if runs else []
    if args.json:
        doc = report.as_dict()
        if measurement is not None:
            doc["measurement"] = measurement.as_dict()
        if run_errors:
            doc["runs"] = [
                {"label": label, "group": group, "measured_w": meas, "fitted_w": fit}
                for label, group, meas, fit in run_errors
            ]
        print(json.dumps(doc, indent=2))
    else:
        p = report.profile
        print(f"[Primus:Power] Fitted {report.num_samples} samples -> {args.out}")
        knee = f", clock knee {p.clock_knee:.2f} of peak" if p.clock_knee > 0 else ""
        if "min_clock_mhz" in report.fitted:
            knee += f", minimum clock {p.min_clock_fraction:.2f} of peak"
        print(f"  idle {p.idle_w:.1f} W, alpha {p.alpha:.2f}{knee}, coefficients {p.coefficients.as_dict()}")
        if run_errors:
            errs = sorted(abs(fit - meas) / meas for _, _, meas, fit in run_errors)
            worst = max(run_errors, key=lambda r: abs(r[3] - r[2]) / r[2])
            print(
                f"  per-run average power: mean error {100 * sum(errs) / len(errs):.1f}%, "
                f"worst {100 * errs[-1]:.1f}% ({worst[0]}: measured {worst[2]:.0f} W, fitted {worst[3]:.0f} W)"
            )
        if p.memory is not None:
            print(f"  memory clocks: {({k: round(v, 3) for k, v in p.memory.as_dict().items()})}")
        print(f"  RMSE {report.rmse_w:.1f} W, MAPE {report.mape * 100:.1f}%")
        print(f"  fitted: {', '.join(report.fitted)}; kept from base: {', '.join(report.kept) or '-'}")
        for w in report.warnings:
            print(f"  WARNING: {w}")
    return 0


def _run_errors(runs, report):
    """(label, group, measured W, fitted W) per run: mean over its GPUs."""
    out = []
    for r in runs:
        pairs = [v for d, v in report.devices.items() if d.startswith(r.label + ":")]
        if pairs:
            n = float(len(pairs))
            out.append((r.label, r.group, sum(p[0] for p in pairs) / n, sum(p[1] for p in pairs) / n))
    return out


def add_power_sample_args(parser) -> None:
    parser.add_argument("--device", type=int, nargs="+", default=[0], help="GPU indices to sample.")
    parser.add_argument(
        "--command",
        type=str,
        default=None,
        help="Workload to run while sampling; its start and end become the load window.",
    )
    parser.add_argument(
        "--duration-s", type=float, default=60.0, help="How long to sample when no --command is given."
    )
    parser.add_argument("--interval-ms", type=float, default=20.0, help="Sampling interval.")
    parser.add_argument(
        "--pre-roll-s",
        type=float,
        default=1.0,
        help="Sampling before and after the load so the window edges are bracketed by samples.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help=(
            "JSON-lines output for 'power-fit'; the run record (load window and, when given, the\n"
            "achieved rates) is written next to it as <out>.window.json for 'power-fit --runs'.\n"
        ),
    )
    parser.add_argument(
        "--tflops", type=float, default=None, help="FLOP/s the workload achieved per GPU, in TFLOP/s."
    )
    parser.add_argument(
        "--gbps", type=float, default=None, help="HBM traffic the workload achieved per GPU, in GB/s."
    )
    parser.add_argument(
        "--rates-file",
        type=str,
        default=None,
        help=(
            "JSON the workload writes with the rates it achieved (tflops, gbps, optionally per_gpu);\n"
            "read after --command ends. Use when the rates are only known after the run.\n"
        ),
    )
    parser.add_argument(
        "--precision", type=str, default=None, help="Precision of the matrix work (bf16, fp8, ...)."
    )
    parser.add_argument(
        "--limit-w", type=float, default=None, help="Per-GPU power limit in force during the run."
    )
    parser.add_argument("--label", type=str, default=None, help="Name of the run in fit reports.")
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        help="Campaign the run belongs to; 'power-fit --runs' gives every group the same weight.",
    )


def window_path_for(out: str) -> str:
    stem, _ = os.path.splitext(out)
    return f"{stem}.window.json"


def run_power_sample(args) -> int:
    from primus.core.projection.power.telemetry import make_telemetry_sampler
    from primus.core.projection.power.throttle import (
        ThrottleWindow,
        make_throttle_readers,
        summarize_shares,
    )
    from primus.core.projection.power.window import MeasurementWindow, measure_window

    interval_s = args.interval_ms / 1000.0
    samplers = [make_telemetry_sampler(d, interval_s=interval_s) for d in args.device]
    if any(s is None for s in samplers):
        raise SystemExit("amdsmi is not available on this host; record telemetry with amd-smi instead.")
    roll = max(args.pre_roll_s, 2.0 * interval_s)
    what = f"'{args.command}'" if args.command else f"{args.duration_s:.0f} s"
    print(f"[Primus:Power] Sampling GPU(s) {', '.join(map(str, args.device))} during {what} ...")
    returncode = 0
    # Throttle residency over the load window: how much of it the firmware held the clock down, and why.
    throttle = ThrottleWindow(make_throttle_readers(args.device))
    throttle_shares = []
    with contextlib.ExitStack() as stack:
        for s in samplers:
            stack.enter_context(s)
        time.sleep(roll)
        start = time.time()
        throttle.start()
        if args.command:
            argv = args.command if os.name == "nt" else shlex.split(args.command)
            returncode = subprocess.run(argv).returncode
        else:
            time.sleep(args.duration_s)
        throttle_shares = throttle.stop()
        end = time.time()
        time.sleep(roll)

    samples = [x for s in samplers for x in s.samples]
    with open(args.out, "w", encoding="utf-8") as f:
        for x in sorted(samples, key=lambda x: (x.timestamp or 0.0, x.device or "")):
            f.write(json.dumps(x.as_dict()) + "\n")
    window = MeasurementWindow(start, end, source="power-sample")
    measurement = measure_window(samples, window, expected_devices=len(args.device))
    doc = {
        **window.as_dict(),
        "telemetry": os.path.basename(args.out),
        "command": args.command,
        "returncode": returncode,
        "measurement": measurement.as_dict(),
    }
    rates = {}
    if getattr(args, "rates_file", None):
        try:
            with open(args.rates_file, "r", encoding="utf-8") as f:
                rates = {
                    k: v for k, v in json.load(f).items() if k in ("tflops", "gbps", "per_gpu", "precision")
                }
        except (OSError, ValueError) as e:
            print(f"  WARNING: cannot read --rates-file ({e}); the record carries no achieved rates")
    for key in ("tflops", "gbps", "precision", "limit_w", "label", "group"):
        if getattr(args, key, None) is not None:
            rates[key] = getattr(args, key)
    doc.update(rates)
    if throttle_shares:
        doc["throttle"] = {
            "summary": summarize_shares(throttle_shares),
            "devices": [s.as_dict() for s in throttle_shares],
        }
    window_path = window_path_for(args.out)
    with open(window_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"[Primus:Power] {len(samples)} samples -> {args.out}; window -> {window_path}")
    print(f"  {measurement.describe()}")
    for s in throttle_shares:
        print(f"  Throttle GPU {s.device}: {s.describe()}")
    if returncode:
        print(f"  WARNING: command exited with {returncode}")
    return returncode
