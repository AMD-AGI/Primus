###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import argparse as _argparse
import os
import tempfile


def _benchmarkable_frameworks() -> frozenset:
    """Frameworks whose trainer the bench can run to measure time and memory.

    Read off the bench-adapter registry rather than listed here, so registering
    a backend is the single step that makes it benchmarkable.  Every framework
    the projection can *read* (see ``primus.core.projection.frameworks``) can
    still be simulated, benchmarkable or not.
    """
    from primus.core.projection.bench_harness import available_bench_frameworks

    return frozenset(available_bench_frameworks())


def _experiment_framework(args) -> str:
    """Return the framework the experiment YAML names, defaulting to megatron."""
    from primus.backends.backend_aliases import resolve_backend_alias
    from primus.core.utils import yaml_utils

    try:
        exp = yaml_utils.parse_yaml_to_namespace(args.config)
        modules = getattr(exp, "modules", None)
        for module_name in ("pre_trainer", "post_trainer"):
            module = getattr(modules, module_name, None)
            framework = getattr(module, "framework", None) if module is not None else None
            if framework:
                return resolve_backend_alias(str(framework).lower().strip())
    except Exception:
        # The launchers parse the config properly a moment later and will report
        # anything wrong with it; this read only picks the backend path.
        pass
    return "megatron"


def _require_benchmarkable(framework: str, simulate_flag: str) -> None:
    benchmarkable = _benchmarkable_frameworks()
    if framework in benchmarkable:
        return
    raise NotImplementedError(
        f"Benchmark-anchored projection runs the trainer to measure layer time and "
        f"memory, and Primus has no bench harness for '{framework}' yet "
        f"(benchmarkable: {', '.join(sorted(benchmarkable))}). Project it "
        f"analytically instead with {simulate_flag}, or load a previously saved bench "
        "artifact with --load-benchmark."
    )


def _uses_compiled_step_bench(args, framework: str) -> bool:
    """MaxText benchmarks its compiled step unless the per-layer harness is asked for."""
    if framework not in ("maxtext", "jax"):
        return False
    if getattr(args, "profiling_mode", "benchmark") == "simulate":
        return False
    method = getattr(args, "bench_method", None) or os.getenv("PRIMUS_MAXTEXT_BENCH_METHOD", "step")
    return method == "step"


def run(args, overrides):
    """
    Entry point for the 'projection' subcommand.
    """
    if args.suite == "power-fit":
        from primus.core.projection.power.cli import run_power_fit

        return run_power_fit(args)
    if args.suite == "power-sample":
        from primus.core.projection.power.cli import run_power_sample

        return run_power_sample(args)

    framework = _experiment_framework(args)

    if args.suite == "both" and (
        (getattr(args, "projection_bound", None) or "expected") == "ceiling"
        or getattr(args, "headroom", False)
    ):
        # The both suite benchmarks, and the ceiling only splits simulated layer times.
        raise ValueError(
            "--bound ceiling / --headroom need `projection performance --profiling-mode simulate`"
        )
    if args.suite == "performance":
        from primus.core.projection.ceiling import parse_levers

        parse_levers(getattr(args, "ceiling_levers", None))

    if getattr(args, "op_bringup", "off") != "off":
        # The projection agent adds models for the ops this workload needs and
        # the projection does not price yet; the run below then picks them up.
        from primus.agents.projection_agent.cli import agent_from_args

        agent = agent_from_args(args, gpu_arch=getattr(args, "gpu_arch", None))
        agent.ensure_ops(args.config)

    if args.suite == "memory":
        # Benchmark / both modes need the backend on the import path
        # because they actually run the trainer.  Simulate stays import-free.
        # Default to benchmark: real-GPU anchored projection is what users
        # almost always want; simulate is an explicit opt-in for no-GPU hosts.
        memory_mode = getattr(args, "memory_mode", "benchmark") or "benchmark"
        if memory_mode in ("benchmark", "both"):
            # If only loading a previously saved artifact, no backend needed.
            load_path = getattr(args, "load_benchmark", None) or getattr(args, "compute_baseline", None)
            if not load_path:
                _require_benchmarkable(framework, "--memory-mode simulate")

                from primus.pretrain import setup_backend_path

                setup_backend_path(framework=framework, verbose=True)

        from primus.core.projection.memory_projection import launch_projection_from_cli

        launch_projection_from_cli(args, overrides)
    elif args.suite in ("performance", "both") and _uses_compiled_step_bench(args, framework):
        from primus.core.projection.performance_projection.compiled_step import launch

        launch(args, overrides)
    elif args.suite == "performance":
        profiling_mode = getattr(args, "profiling_mode", "benchmark")
        # When running purely from a saved artifact (--load-benchmark), the
        # bench is skipped entirely, so we don't need to import the backend.
        # Same for pure-simulation mode.
        load_benchmark_path = getattr(args, "load_benchmark", None)
        needs_backend = profiling_mode != "simulate" and not load_benchmark_path

        if needs_backend:
            _require_benchmarkable(framework, "--profiling-mode simulate")

            from primus.pretrain import setup_backend_path

            setup_backend_path(framework=framework, verbose=True)

        from primus.core.projection.performance_projection import (
            launch_projection_from_cli,
        )

        launch_projection_from_cli(args, overrides)
    elif args.suite == "both":
        # Run the perf bench once, save the artifact, then run memory
        # projection from the loaded artifact (no second bench).
        _require_benchmarkable(framework, "projection performance --profiling-mode simulate")

        from primus.core.projection.memory_projection.benchmark import (
            launch_projection_from_cli as memory_benchmark_launch,
        )
        from primus.core.projection.performance_projection import (
            launch_projection_from_cli as performance_launch,
        )
        from primus.pretrain import setup_backend_path

        setup_backend_path(framework=framework, verbose=True)

        # If the user did not pre-set --save-benchmark / --save-profiling
        # we allocate a temp file so the perf bench's artifact can be
        # consumed by the memory side.
        save_path = getattr(args, "save_benchmark", None) or getattr(args, "save_profiling", None)
        cleanup_save = False
        if not save_path:
            fd, save_path = tempfile.mkstemp(prefix="primus_projection_", suffix=".json")
            os.close(fd)
            cleanup_save = True
        # The perf launcher reads `save_profiling` (the historical name);
        # set both so deprecated and current callers pick it up.
        args.save_profiling = save_path
        args.save_benchmark = save_path

        try:
            performance_launch(args, overrides)

            # Now run the memory projection from the artifact.  Switch
            # args to "load" mode so the memory benchmark skips the bench.
            args.load_benchmark = save_path
            args.compute_baseline = save_path  # deprecated alias mirror
            memory_benchmark_launch(args, overrides)
        finally:
            if cleanup_save:
                try:
                    os.unlink(save_path)
                except OSError:
                    # Best-effort cleanup: ignore temp-file deletion failures
                    # to avoid masking projection/benchmark errors.
                    pass
    else:
        raise NotImplementedError(f"Unsupported projection suite: {args.suite}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-suite arg registration (factored out so the `both` subparser can
# reuse the exact same surface).
# ─────────────────────────────────────────────────────────────────────────────


def _add_memory_safety_margin_arg(parser):
    parser.add_argument(
        "--memory-safety-margin",
        type=float,
        required=False,
        default=0.05,
        help=(
            "Safety margin applied on top of the residual-overhead term when "
            "computing the upper-bound peak (used for OOM-fits decisions). "
            "Default: 0.05 (5%%)."
        ),
    )


def _add_pipeline_schedule_algorithm_arg(parser):
    parser.add_argument(
        "--pipeline-schedule-algorithm",
        type=str,
        required=False,
        default="auto",
        choices=[
            "auto",
            "zerobubble",
            "zerobubble-heuristic",
            "zbv-formatted",
            "zbv-greedy-half",
            "zbv-greedy-min",
            "seaailab-ilp",
            "all",
        ],
        help=(
            "Pipeline schedule for validation and (perf) simulation. "
            "Must not be combined with activation recompute — split-wgrad "
            "schedules pin inputs that recompute cannot free."
        ),
    )


def _add_memory_args(parser):
    _add_pipeline_schedule_algorithm_arg(parser)
    parser.add_argument(
        "--memory-mode",
        type=str,
        required=False,
        default="benchmark",
        choices=["simulate", "benchmark", "both"],
        help=(
            "Memory projection mode:\n"
            "  benchmark - (default) Run sub-node layer benchmark, capture per-rank\n"
            "              memory, and analytically extrapolate to target cluster.\n"
            "              OOM-accurate. Requires a ROCm GPU on the local host.\n"
            "  simulate  - Analytical only (no GPU). Opt in only when the host has\n"
            "              no GPU; cluster numbers will be analytical, not anchored.\n"
            "  both      - Run both and print a side-by-side comparison.\n"
        ),
    )
    _add_memory_safety_margin_arg(parser)


def _add_save_benchmark_arg(parser):
    """``--save-benchmark`` (with deprecated ``--save-profiling`` alias).

    The bench artifact (timing + memory) is shared between perf and
    memory projections; both subparsers accept the same save flag.
    """
    parser.add_argument(
        "--save-benchmark",
        type=str,
        required=False,
        default=None,
        help=(
            "Path to write the bench artifact JSON (timing + memory). "
            "The artifact is shareable: a single bench run can feed both "
            "perf and memory projections via --load-benchmark."
        ),
    )
    parser.add_argument(
        "--save-profiling",
        type=str,
        required=False,
        default=None,
        help=_argparse.SUPPRESS,  # deprecated alias for --save-benchmark
    )


def _add_load_benchmark_arg(parser, *, include_compute_baseline_alias: bool):
    """``--load-benchmark`` (skip bench, project from saved artifact).

    Memory subparser: accept ``--compute-baseline`` as a deprecated alias
    (same semantic — "load a saved bench artifact").

    Perf subparser: do NOT alias ``--compute-baseline`` — that flag has a
    different meaning on the perf side (the bg=1 hybrid baseline), and
    it is registered separately.
    """
    parser.add_argument(
        "--load-benchmark",
        type=str,
        required=False,
        default=None,
        help=(
            "Path to a previously saved bench artifact JSON. When provided, "
            "the bench is skipped and the projection runs directly from the "
            "loaded measurements."
        ),
    )
    if include_compute_baseline_alias:
        parser.add_argument(
            "--compute-baseline",
            type=str,
            required=False,
            default=None,
            help=_argparse.SUPPRESS,  # deprecated memory-side alias for --load-benchmark
        )


def _add_perf_compute_baseline_arg(parser):
    """Perf-side ``--compute-baseline`` (bg=1 hybrid baseline).

    Distinct semantic from ``--load-benchmark``: this is a *secondary*
    artifact used to source clean compute timings during EP-reduced
    benches.  Kept hidden from --help (internal/subprocess use).
    """
    parser.add_argument(
        "--compute-baseline",
        type=str,
        required=False,
        default=None,
        help=_argparse.SUPPRESS,
    )


def _add_hw_calibration_arg(parser):
    parser.add_argument(
        "--skip-hw-calibration",
        action="store_true",
        default=False,
        help=(
            "Benchmark mode measures each bench GPU's effective compute clock "
            "(back-calculated from the workload's largest GEMMs) and its STREAM "
            "memory bandwidth before the layer benchmark, and stores both in the "
            "bench artifact. This flag skips that step (a few seconds per GPU). "
            "Equivalent to PRIMUS_BENCH_SKIP_HW_CALIB=1."
        ),
    )


def _add_topology_args(parser):
    """``--target-nodes`` / ``--benchmark-gpus`` — shared between memory and perf."""
    parser.add_argument(
        "--target-nodes",
        type=int,
        required=False,
        default=None,
        help=(
            "Target number of nodes for projection. "
            "If not specified, defaults to the minimum nodes required by "
            "the parallelism config (TP × PP × CP / GPUs_per_node)."
        ),
    )
    parser.add_argument(
        "--benchmark-gpus",
        type=int,
        required=False,
        default=None,
        help=(
            "Number of GPUs to use for the underlying bench. When set lower "
            "than GPUS_PER_NODE, enables sub-node benchmarking with "
            "analytical upscaling. Defaults to GPUS_PER_NODE."
        ),
    )


def _add_performance_args(parser):
    """All the perf-specific knobs (profiling-mode, gpu-arch, schedules, etc.)."""
    parser.add_argument(
        "--hardware-config",
        type=str,
        required=False,
        default=None,
        help=(
            "Path to YAML file with hardware configuration for collective communication modeling. "
            "If not provided, uses default cluster parameters.\n\n"
        ),
    )
    parser.add_argument(
        "--profiling-mode",
        type=str,
        required=False,
        default="benchmark",
        choices=["benchmark", "simulate", "both"],
        help=(
            "Profiling mode for layer timing:\n"
            "  benchmark  - Run actual GPU benchmarks (default, requires GPU)\n"
            "  simulate   - Use simulation backends (origami for GEMM,\n"
            "               analytical model for SDPA). No GPU required.\n"
            "  both       - Run both benchmark and simulation, report side-by-side\n"
        ),
    )
    try:
        from primus.core.projection.simulation_backends.factory import (
            list_available_gemm_backends,
        )

        _gemm_backend_choices = list(list_available_gemm_backends())
    except Exception:
        _gemm_backend_choices = ["origami"]
    parser.add_argument(
        "--gemm-backend",
        type=str,
        required=False,
        default=None,
        choices=_gemm_backend_choices,
        help=(
            "GEMM simulation backend (only used when --profiling-mode is 'simulate' or 'both').\n"
            "  origami  - Open-source GEMM performance model (default)\n"
            "Choices are discovered at runtime from registered backends "
            "(built-in + 'primus.gemm_backends' entry points + "
            "PRIMUS_GEMM_BACKEND_PLUGINS).\n"
        ),
    )
    parser.add_argument(
        "--gpu-arch",
        type=str,
        required=False,
        default=None,
        help=(
            "Target GPU architecture for simulation (e.g. 'mi300x', 'gfx942', 'mi355x', 'gfx950').\n"
            "If not specified, auto-detected or uses PRIMUS_GPU_ARCH env var.\n"
        ),
    )
    parser.add_argument(
        "--kernel-report",
        type=str,
        required=False,
        default=None,
        help=(
            "Write every kernel one training iteration runs, as simulate mode priced it, to this JSON\n"
            "file (primus.kernel_report). Defaults to PRIMUS_KERNEL_REPORT.\n"
        ),
    )
    parser.add_argument(
        "--kernel-calibration",
        type=str,
        required=False,
        default=None,
        help=(
            "A primus.kernel_calibration JSON built from a profile of the same stack: per-op factors and\n"
            "the engine's own kernels, applied in simulate mode. Defaults to PRIMUS_KERNEL_CALIBRATION.\n"
        ),
    )
    parser.add_argument(
        "--kernel-speedups",
        type=str,
        required=False,
        default=None,
        help=(
            "A primus.kernel_speedups JSON of measured kernel speedups (per op, optionally per shape),\n"
            "applied in simulate mode. Defaults to PRIMUS_KERNEL_SPEEDUPS.\n"
        ),
    )
    parser.add_argument(
        "--gpu-clock-mhz",
        type=int,
        required=False,
        default=None,
        help=(
            "Override the GPU compute clock frequency in MHz for simulation.\n"
            "If not specified, uses the default from the hardware profile for the\n"
            "given --gpu-arch (e.g. 2100 MHz for MI300X/MI325X).\n"
            "Can also be set via the PRIMUS_GPU_CLOCK_MHZ env var.\n"
            "Example: --gpu-clock-mhz 1500\n"
        ),
    )
    parser.add_argument(
        "--hbm-bandwidth-gbps",
        type=float,
        required=False,
        default=None,
        help=(
            "Override the HBM bandwidth (GB/s) the memory-bound terms are priced at.\n"
            "Peak-referenced: the profilers still apply their own sustained fractions.\n"
            "Benchmark mode otherwise uses the bench GPUs' STREAM result, derated\n"
            "(PRIMUS_HBM_STREAM_DERATE, default 0.72); simulation mode uses the\n"
            "--gpu-arch profile peak. Can also be set via PRIMUS_HBM_BANDWIDTH_GBPS.\n"
            "The benchmark-mode report prints the value to reuse here.\n"
        ),
    )
    parser.add_argument(
        "--hbm-counter-profile",
        type=str,
        required=False,
        default=None,
        help=(
            "rocprofv3 counter profile of the workload: a directory holding the\n"
            "output of one run with --pmc FETCH_SIZE and one with --pmc WRITE_SIZE\n"
            "(each with --kernel-trace --output-format csv). Benchmark mode then takes the\n"
            "workload HBM bandwidth from the bytes its memory-bound kernels moved\n"
            "instead of the fixed STREAM derate. Also PRIMUS_HBM_COUNTER_PROFILE.\n"
        ),
    )
    _add_pipeline_schedule_algorithm_arg(parser)
    # Projection-specific overrides.
    parser.add_argument(
        "--target-num-nodes",
        type=int,
        required=False,
        default=None,
        help="Target number of nodes for multinode projection (alias for --target-nodes).",
    )
    parser.add_argument(
        "--target-ep-size",
        type=int,
        required=False,
        default=None,
        help="Override expert_model_parallel_size for projection target.",
    )
    parser.add_argument(
        "--enable-zero-bubble",
        action="store_true",
        default=False,
        help="Enable zero-bubble pipeline scheduling.",
    )
    parser.add_argument(
        "--enable-deepep",
        action="store_true",
        default=False,
        help="Enable DeepEP (async All-to-All overlap with compute).",
    )
    parser.add_argument(
        "--sync-free-stage",
        type=int,
        required=False,
        default=0,
        help="SyncFree MoE stage (0=off, 1=fused router, 2=+DeepEP+grouped, 3=+fused act). Auto-enables DeepEP.",
    )
    parser.add_argument(
        "--num-virtual-stages-per-pipeline-rank",
        type=int,
        required=False,
        default=None,
        help="Override virtual_pipeline_model_parallel_size (VPP) for projection.",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        required=False,
        default=None,
        help="Override micro_batch_size for projection.",
    )
    parser.add_argument(
        "--global-batch-size",
        type=int,
        required=False,
        default=None,
        help="Override global_batch_size for projection.",
    )
    parser.add_argument(
        "--profile-only",
        action="store_true",
        default=False,
        help=_argparse.SUPPRESS,
    )
    _add_compiled_step_args(parser)
    _add_ceiling_args(parser)

    from primus.core.projection.power.cli import add_power_projection_args

    add_power_projection_args(parser)


def _add_compiled_step_args(parser):
    """Knobs of the MaxText compiled-step bench (see ``compiled_step.py``)."""
    parser.add_argument(
        "--bench-method",
        type=str,
        default=None,
        choices=["step", "layer"],
        help=(
            "MaxText only. 'step' (default) times the real compiled training step on one node at "
            "two reduced depths; 'layer' times one decoder layer with the per-layer harness."
        ),
    )
    parser.add_argument(
        "--bench-depths",
        type=int,
        nargs=2,
        default=None,
        help="Decoder depths for the compiled-step bench (default: auto).",
    )
    parser.add_argument(
        "--bench-steps", type=int, default=None, help="Training steps per bench run (default 8)."
    )
    parser.add_argument("--bench-dir", type=str, default=None, help="Where bench logs are written.")
    parser.add_argument(
        "--target-nodes-list",
        type=int,
        nargs="+",
        default=None,
        help="Project to several node counts from one bench.",
    )
    parser.add_argument(
        "--dcn-overlap",
        type=str,
        default="allreduce",
        choices=["allreduce", "none", "layer", "calibrated"],
        help="How scale-out traffic overlaps compute: expose the data-parallel gradient all-reduces and hide the rest per layer ('allreduce'), hide everything per layer ('layer'), nothing ('none'), or "
        "charge the exposed time measured by the overlap microbenchmark ('calibrated'; needs --fabric-calibration).",
    )
    parser.add_argument(
        "--dcn-anchor",
        type=str,
        default=None,
        metavar="NODES:STEP_S",
        help="Measured step time (s) of one multi-node run of the same config, e.g. 2:5.43. Its excess over the "
        "single-node projection is scaled to other node counts with the ring factor 2(N-1)/N.",
    )
    parser.add_argument(
        "--fabric-calibration",
        type=str,
        default=None,
        help="DCN collective microbenchmark log/JSON whose measured bus bandwidths price the scale-out traffic.",
    )


def _add_ceiling_args(parser):
    parser.add_argument(
        "--bound",
        dest="projection_bound",
        type=str,
        default="expected",
        choices=["expected", "ceiling"],
        help=(
            "Projection bound (simulate mode only):\n"
            "  expected - what today's stack achieves (default)\n"
            "  ceiling  - same deployment with --ceiling-levers at their physical best;\n"
            "             kernels stay Origami's. A measurement above it is a modelling gap.\n"
        ),
    )
    parser.add_argument(
        "--ceiling-levers",
        type=str,
        default=None,
        help=(
            "Comma-separated levers the ceiling removes (default: all):\n"
            "  overlap - TP/A2A/grad-reduce/FSDP comm hidden behind compute, PP sends free\n"
            "  fusion  - norm/residual, MoE permute/activation/quant, mixer gate passes fused\n"
            "  launch  - zero kernel-launch latency and pipeline bubbles\n"
        ),
    )
    parser.add_argument(
        "--headroom",
        action="store_true",
        default=False,
        help="Also print expected vs ceiling with each lever's gain and a stacked waterfall.",
    )
    parser.add_argument(
        "--headroom-measured",
        type=float,
        default=None,
        help="Measured tokens/s/GPU to place against the expected and ceiling bounds in the headroom report.",
    )


def register_subcommand(subparsers):
    """
    Register the 'projection' subcommand to the main CLI parser.

    Examples::

        # Memory projection (analytical, default)
        primus projection memory --config exp.yaml

        # Memory projection (benchmark-anchored, OOM-accurate)
        primus projection memory --config exp.yaml --memory-mode benchmark \\
            --benchmark-gpus 8 --target-nodes 32

        # Performance projection (single-node benchmarking only)
        primus projection performance --config exp.yaml

        # Performance projection with multinode scaling to 4 nodes
        primus projection performance --config exp.yaml --target-nodes 4

        # One bench, both projections (perf + OOM-accurate memory)
        primus projection both --config exp.yaml --benchmark-gpus 8 \\
            --target-nodes 32

        # Performance under a 1000 W per-GPU power cap
        primus projection performance --config exp.yaml --target-nodes 4 \\
            --power-cap-w 1000

        # Calibrate the power model to telemetry
        primus projection power-fit --telemetry amdsmi.csv --gpu-arch mi355x \\
            --out mi355x_power.yaml

        # ... or to several benchmark runs, each with the rate it achieved
        primus projection power-fit --runs kernels.yaml capped.yaml --gpu-arch mi355x \\
            --out mi355x_power.yaml

    Args:
        subparsers: argparse subparsers object from main.py

    Returns:
        parser: The parser for this subcommand
    """

    parser = subparsers.add_parser(
        "projection",
        help="Pre-training performance / memory projection tool",
        description="Primus projection entry point.",
    )
    suite_parsers = parser.add_subparsers(dest="suite", required=True)
    from primus.core.launcher.parser import add_pretrain_parser

    # ---------- memory ----------
    memory = suite_parsers.add_parser("memory", help="Memory projection (per-GPU memory analysis).")
    add_pretrain_parser(memory)
    _add_memory_args(memory)
    _add_topology_args(memory)
    _add_hw_calibration_arg(memory)
    _add_save_benchmark_arg(memory)
    _add_load_benchmark_arg(memory, include_compute_baseline_alias=True)

    # ---------- performance ----------
    performance = suite_parsers.add_parser(
        "performance", help="Performance projection with optional multinode scaling."
    )
    add_pretrain_parser(performance)
    _add_topology_args(performance)
    _add_performance_args(performance)
    _add_hw_calibration_arg(performance)
    _add_save_benchmark_arg(performance)
    # ``--load-benchmark`` skips the bench entirely and runs the perf
    # projection from a saved artifact (timing + reduction info come from
    # the artifact's metadata).  Memory's deprecated ``--compute-baseline``
    # alias is NOT registered here, since perf has its own (bg=1 hybrid)
    # ``--compute-baseline`` flag with different semantics.
    _add_load_benchmark_arg(performance, include_compute_baseline_alias=False)
    _add_perf_compute_baseline_arg(performance)

    # ---------- both ----------
    both = suite_parsers.add_parser(
        "both",
        help=(
            "Run a single bench and produce both performance and memory "
            "projections from it. Recommended for cluster-sizing workflows."
        ),
    )
    add_pretrain_parser(both)
    _add_topology_args(both)
    _add_performance_args(both)
    _add_hw_calibration_arg(both)
    # `both` always runs perf-bench + benchmark-anchored memory projection;
    # --memory-mode is meaningless here, so we only expose the safety
    # margin from the memory side.
    _add_memory_safety_margin_arg(both)
    _add_save_benchmark_arg(both)
    # `both` registers --compute-baseline for the perf bg=1 baseline only;
    # it should NOT be a memory-load alias here because the orchestrator
    # always runs a fresh bench.
    _add_perf_compute_baseline_arg(both)

    from primus.agents.projection_agent.cli import add_op_bringup_args

    for suite in (memory, performance, both):
        add_op_bringup_args(suite, default="off")

    # ---------- power ----------
    from primus.core.projection.power.cli import (
        add_power_fit_args,
        add_power_sample_args,
    )

    power_fit = suite_parsers.add_parser(
        "power-fit",
        help="Fit a GPU power profile to measured telemetry (amd-smi / rocm-smi logs).",
    )
    add_power_fit_args(power_fit)
    power_sample = suite_parsers.add_parser(
        "power-sample",
        help="Record power / clock / activity telemetry from a local GPU for power-fit.",
    )
    add_power_sample_args(power_sample)

    parser.set_defaults(func=run)
    return parser
