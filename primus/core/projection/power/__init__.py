###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Power projection: per-GPU power under a cap, node/cluster power, capacity planning.

Entry points:

* :func:`project_power` -- power on top of a performance projection result.
* :func:`fit_power_profile` / :func:`load_telemetry` -- calibrate the model to
  measured telemetry.
* :func:`load_runs` / :func:`run_samples` -- telemetry of several workloads
  with the rates each achieved, which gives the fit the matrix and memory
  activity that a raw log lacks.
* :func:`measure_window` -- validated GPU power and energy over a load window.
* :class:`ThrottleWindow` -- share of a load window the firmware throttled each
  GPU, by reason (power limit, temperature).
* :func:`solve_group` -- a group of GPUs that differ in clocked power and
  cooling, coupled as a synchronous step or as independent replicas.
* :func:`capacity_plan` -- cluster throughput under a facility power budget.
* :class:`CostModel` / :func:`cap_sweep` -- cost per GPU-hour, tokens/$ and
  perf/W/$ across candidate power caps.
"""

from primus.core.projection.power.cost import CostModel, cap_sweep
from primus.core.projection.power.fleet import (
    FleetConfig,
    GPUUnit,
    GroupSolution,
    ThermalPath,
    clocked_factors,
    fit_thermal_path,
    fit_thermal_transient,
    solve_group,
    units_from_spread,
)
from primus.core.projection.power.footprint import (
    IterationBreakdown,
    OpRecorder,
    WorkloadFootprint,
    build_iteration_phases,
)
from primus.core.projection.power.infrastructure import (
    InfraConfig,
    capacity_plan,
    cluster_power,
)
from primus.core.projection.power.model import (
    ParametricPowerModel,
    Phase,
    PowerSolution,
)
from primus.core.projection.power.projector import (
    PowerConfig,
    PowerReport,
    project_power,
)
from primus.core.projection.power.registry import (
    available_power_models,
    get_power_model,
    register_power_model,
)
from primus.core.projection.power.runs import (
    TelemetryRun,
    load_runs,
    memory_speed_from_runs,
    run_samples,
)
from primus.core.projection.power.specs import (
    GPUPowerProfile,
    MemoryThrottle,
    public_archs,
    resolve_power_profile,
)
from primus.core.projection.power.telemetry import (
    TelemetrySample,
    fit_memory_policy,
    fit_power_profile,
    load_telemetry,
    load_telemetry_files,
    make_telemetry_sampler,
)
from primus.core.projection.power.throttle import (
    ThrottleCounters,
    ThrottleShares,
    ThrottleWindow,
    make_throttle_readers,
    throttle_shares,
)
from primus.core.projection.power.window import (
    MeasurementWindow,
    WindowMeasurement,
    measure_window,
)

__all__ = [
    "CostModel",
    "FleetConfig",
    "GPUPowerProfile",
    "GPUUnit",
    "GroupSolution",
    "ThermalPath",
    "ThrottleCounters",
    "ThrottleShares",
    "ThrottleWindow",
    "clocked_factors",
    "fit_thermal_path",
    "fit_thermal_transient",
    "make_throttle_readers",
    "solve_group",
    "throttle_shares",
    "units_from_spread",
    "InfraConfig",
    "IterationBreakdown",
    "MeasurementWindow",
    "MemoryThrottle",
    "WindowMeasurement",
    "OpRecorder",
    "ParametricPowerModel",
    "Phase",
    "PowerConfig",
    "PowerReport",
    "PowerSolution",
    "TelemetrySample",
    "WorkloadFootprint",
    "available_power_models",
    "build_iteration_phases",
    "cap_sweep",
    "capacity_plan",
    "cluster_power",
    "fit_memory_policy",
    "fit_power_profile",
    "get_power_model",
    "load_runs",
    "load_telemetry",
    "load_telemetry_files",
    "make_telemetry_sampler",
    "memory_speed_from_runs",
    "run_samples",
    "TelemetryRun",
    "measure_window",
    "project_power",
    "public_archs",
    "register_power_model",
    "resolve_power_profile",
]
