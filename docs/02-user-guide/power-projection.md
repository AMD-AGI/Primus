# Power projection

The power projection answers three questions on top of a performance projection:

1. **How much power does this configuration draw?** Per GPU, per node, per cluster and at the facility.
2. **What does the customer's power limit cost?** When a GPU hits its board power cap, it lowers its clock. The projection solves for that clock and reports the throughput the configuration actually keeps.
3. **How big a cluster fits a power budget?** For a fixed facility or IT budget, it compares per-GPU caps: a lower cap is slower per GPU but fits more GPUs.

The tuning agent uses the same numbers. Under a power cap, it ranks configurations by the power-capped throughput instead of the uncapped one, because the fastest uncapped configuration is often the one the cap throttles hardest.

The built-in model uses only published datasheet numbers. Measured or fitted profiles are loaded from outside the repository (see [Calibrating to telemetry](#calibrating-to-telemetry)).

## Table of contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Calibrating to telemetry](#calibrating-to-telemetry)
- [GPU-to-GPU variation, temperature and throttling](#gpu-to-gpu-variation-temperature-and-throttling)
- [Infrastructure and capacity planning](#infrastructure-and-capacity-planning)
- [Tuning agent under a power cap](#tuning-agent-under-a-power-cap)
- [Reference](#reference)
- [Assumptions and limitations](#assumptions-and-limitations)

---

## Quick start

```bash
# Power at the default cap (the GPU's published total board power)
primus-cli projection performance --config exp.yaml --profiling-mode simulate \
    --gpu-arch mi355x --target-nodes 4 --power-report

# Under a customer's 1000 W per-GPU limit
primus-cli projection performance --config exp.yaml --profiling-mode simulate \
    --gpu-arch mi355x --target-nodes 4 --power-cap-w 1000

# With infrastructure and a capacity plan under a 5 MW facility budget
primus-cli projection performance --config exp.yaml --profiling-mode simulate \
    --gpu-arch mi355x --target-nodes 4 \
    --power-config examples/hardware_configs/power_config_example.yaml
```

Example output (simulate mode, Llama 3 8B, 2 nodes, 1000 W cap):

```text
Power Projection
   GPU: mi355x (TBP 1400 W, peak clock 2400 MHz, profile: public-spec)
   Workload footprint (simulation): matrix util 0.68, HBM util 0.08, clock-bound share 1.00, non-matrix share 0.15
   Phases (per GPU, per iteration):
     matrix         409.96 ms ->     430.11 ms  clock  95.3%   1000.0 W [capped]
     vector          72.35 ms ->      72.35 ms  clock 100.0%    728.0 W
     comm             8.19 ms ->       8.19 ms  clock 100.0%    495.6 W
     optimizer        9.61 ms ->       9.61 ms  clock 100.0%    781.2 W
   Uncapped Avg Power/GPU: 1027.4 W (peak phase 1096.6 W)
   Power Cap/GPU: 1000 W (instantaneous)
   Avg Power/GPU: 950.2 W (peak phase 1000.0 W)
   Effective Clock: 2307 MHz
   Power-Capped Step Time: 520.258 ms (slowdown 1.040x)
   Power-Capped Throughput: 15,746 tokens/s per GPU
   Energy/Token (GPU): 0.0603 J
   Tokens/J/GPU: 16.571
   Node Power: 9.94 kW | Cluster IT Power: 21.4 kW (2 nodes, 1 switches) | Facility Power: 27.8 kW (PUE 1.30)
   Power Feasible: yes
```

These watt numbers come from the uncalibrated public-spec profile. Treat them as relative (which configuration draws more, and which one the cap throttles) until the profile is fitted to telemetry.

---

## How it works

### Phases of an iteration

The performance projection already knows where an iteration's time goes. The power projection splits that time into phases with different power behavior:

| Phase | Time from the performance projection | Activity |
|-------|--------------------------------------|----------|
| `matrix` | Compute span minus bubbles, GEMM / attention share | Matrix utilization and HBM traffic from the workload footprint |
| `vector` | Compute span minus bubbles, non-matrix share | Memory-bound elementwise work |
| `comm` | Exposed communication (critical path) | Links busy, compute mostly idle |
| `optimizer` | Optimizer step | Memory-bound |
| `bubble` | Pipeline bubble (when the pipeline is simulated) | Idle |

Communication hidden under compute keeps the links active during the `matrix` and `vector` phases.

### Workload footprint

In simulate mode, the projection records every GEMM and attention kernel it prices and derives three ratios:

- **Matrix utilization**: achieved FLOP/s divided by peak FLOP/s.
- **HBM utilization**: bytes moved over time, divided by peak bandwidth.
- **Clock-bound share**: the roofline share of kernel time that is compute-bound, which is the part that slows down when the clock drops.

In benchmark mode (no recorder), documented defaults typical of dense transformer training are used; override them under `power.footprint` in `--power-config`.

### GPU power model

For a phase at relative clock `s = f / f_peak`, board power is modeled as:

```text
P(s) = P_idle + s^alpha * (C_busy * busy + C_matrix * matrix) + (C_hbm * hbm + C_link * link) / stretch
```

- `P_idle` is the power with nothing running.
- The clocked term scales as `s^alpha`. This single exponent stands in for both the frequency and the voltage dependence of dynamic power.
- A profile may set `clock_knee`, a clock as a fraction of the peak. Below it the clocked term falls linearly with the clock, `knee^alpha * s / knee`, because the supply voltage stops falling there and only the frequency is left. With one exponent over the whole range the model draws too little power at low clocks, so it places the lowest power a workload can reach too low. The default, 0, keeps one exponent; a [fit](#calibrating-to-telemetry) sets the knee when the telemetry reaches low clocks.
- Memory and link power do not scale with the compute clock. When a lower clock stretches a phase, the same bytes move over a longer time, so their average power drops.

The built-in profiles use only published numbers: total board power (TBP), peak engine clock and peak HBM bandwidth. The coefficients are anchored so that a GPU running a large, well-tuned GEMM stream (busy 1.0, matrix 0.75, HBM 0.5, link 0.5) at its peak clock draws exactly TBP. Idle power (15% of TBP), `alpha` (2.5) and the split of the dynamic headroom are generic defaults, not measurements. [Calibrate](#calibrating-to-telemetry) them for real numbers.

### Power cap

The firmware lowers the clock until board power fits under the cap. A phase's duration stretches as:

```text
t(s) = t0 * (clock_bound_share * s0 / s + (1 - clock_bound_share))
```

Here `s0` is the clock the performance projection's times were computed at: `--gpu-clock-mhz`, or the benchmark GPU's measured effective clock, else the peak.

Two control assumptions are available through `--power-cap-mode`:

- `instantaneous` (the default) caps every phase separately. Power limits act on millisecond windows, so a GEMM-heavy phase throttles even if the iteration average is under the cap.
- `average` uses one clock for the whole iteration, chosen so that the time-averaged power fits.

The cap defaults to the GPU's published TBP. Override it with `--power-cap-w`, `power.cap_w` or `PRIMUS_POWER_CAP_W`. If even the minimum clock cannot meet the cap, the report says `Power Feasible: no`.

### Memory and fabric clocks under a cap

A power limiter can lower the memory and fabric clocks along with the core clock. The core clock alone does little for memory-bound work: a copy draws most of its power on the memory side, so its rate barely changes with the core clock and its power stops falling well above the lowest caps. A profile with a `memory_throttle` section models these clocks as one *memory level* per workload, from 1 (top) to 0 (lowest):

```text
t(s, level) = t0 * (b * s0 / s + m / speed(level) + 1 - b - m)
P(s, level) = P(s) - (1 - level) * (idle_drop_w + busy_drop_w * busy + hbm_drop * C_hbm * hbm')
level       = min(1, hbm_activity / hbm_activity_ref) * clamp((cap / TBP - cap_low_fraction) / (1 - cap_low_fraction))
```

- `b` is the clock-bound share of the phase and `m` its memory-bound share: the rest of the phase times its HBM activity, unless the phase sets `memory_sensitivity`.
- `speed(level)` runs linearly from `speed_min` at level 0 to 1 at the top, so a copy at level 0 runs at `speed_min` of its rate.
- The level applies only while the limiter binds. A workload that keeps the memory busy holds the top level at the default limit and gives it up as the cap falls; a compute-bound workload drops to the lowest level as soon as it is limited, and the watts saved go to its core clock.
- There is one level per workload, set by its time-averaged HBM activity, because these clocks move slower than phases change. If the core clock cannot hold the cap at that level, the level drops further.

```yaml
gpu_power_profiles:
  mi355x:
    # ... idle_w, alpha, coefficients ...
    memory_throttle:
      speed_min: 0.8          # rate of memory-bound work at the lowest level over the top
      idle_drop_w: 20.0       # board power saved at the lowest level, GPU idle
      busy_drop_w: 0.0        # further saving per unit of busy activity
      hbm_drop: 0.5           # share of the HBM term saved at equal traffic
      hbm_activity_ref: 0.7   # average HBM activity that keeps the top level at the default limit
      cap_low_fraction: 0.5   # cap, as a fraction of TBP, at which the level reaches 0
```

The numbers above are placeholders; [fit them](#memory-and-fabric-clocks-in-the-fit). A profile without the section keeps the level at 1, which is the model of the previous two sections. The solution reports the level as `memory_level`.

---

## Calibrating to telemetry

### 1. Record telemetry

On a node running the workload (or a sweep of workloads at different power caps):

```bash
# Built-in sampler (amdsmi Python bindings): runs the workload and records its load window
primus-cli projection power-sample --device 0 1 2 3 4 5 6 7 \
    --command "bash run_pretrain.sh" --out run.jsonl     # also writes run.window.json

# Or any amd-smi / rocm-smi CSV log with power, clock and activity columns
amd-smi metric --power --clock --usage --csv --watch 1 > run.csv
```

The parser recognizes common amd-smi and rocm-smi column names (socket power, GFX clock, GFX activity, UMC activity, and so on), skips limit, cap and temperature columns, and converts percentages to fractions. Timestamps may be epoch seconds, milliseconds, microseconds, nanoseconds or ISO-8601. When several logs are given (one per host), GPU ids are prefixed with the file name so that each host's GPU 0 stays separate.

### Load window and validity

Telemetry usually runs longer than the load: it includes warmup, idle gaps and teardown. Within the load window, each GPU's power is interpolated at the window edges and integrated with the trapezoid rule, giving per-GPU average power and GPU energy. The measurement is valid only when every GPU's trace covers the whole window. Otherwise the values are withheld and the reasons are listed:

| Reason | Meaning |
|--------|---------|
| `invalid_window` | The window's end is not after its start. |
| `no_samples` / `missing_timestamps` | There is nothing to integrate. |
| `window_not_covered` | A GPU has no sample at or before the start, or at or after the end. |
| `sample_gap_exceeds_max` | Consecutive samples of a GPU are more than 3 s apart (`--max-gap-s`). |
| `device_count_mismatch` | The number of GPUs in the log differs from the number sampled. |

`power-sample --command` records the window around the command, with `--pre-roll-s` of sampling on either side so both edges have a sample. It writes the window and the verdict to `<out>.window.json` and prints a line like this illustrative one:

```text
  Power Valid: yes | 8 GPU(s), 612.4 s | Avg Power/GPU: 1186.2 W | GPU Energy: 5811431.0 J
```

Energy and power cover GPU board power only. They exclude host, network, cooling and facility power.

### 2. Fit a profile

```bash
primus-cli projection power-fit --telemetry run.jsonl --window-file run.window.json \
    --trim-s 60 5 --gpu-arch mi355x --out mi355x_power.yaml
```

Choose the load window with one of:

- `--window-file` (from `power-sample`, or any JSON with `start_unix`/`end_unix` or `benchmark_start_time_unix`/`benchmark_end_time_unix`)
- `--window START END` (Unix seconds)
- `--auto-window` (from the first to the last sample with GFX activity of at least 50%)

`--trim-s HEAD TAIL` drops warmup and teardown from the window. A window that fails validation stops the fit unless you pass `--allow-invalid-window`. Without a window, every sample is fitted and the command prints a warning. To pin idle power, fit a separate log that includes an idle period.

The fit solves non-negative least squares for idle power and the activity coefficients. When the clock varies by more than 5% across the samples, it also fits `alpha` by grid search, and `clock_knee` when busy samples reach below about 40% of the peak clock (`--fit-knee`). Logging at several power caps or clock limits gives the clock variation. Without a matrix-utilization column, pass the MFU the training log reported with `--matrix-utilization`, or the busy and matrix terms are fitted as one.

### Fitting from runs with known rates

A firmware log says how busy a GPU was. It does not say how much of that time went to matrix arithmetic, or how much memory traffic the workload moved, and those two activities are what separate the terms of the model. One `--matrix-utilization` for the whole log is enough for a single training job. A calibration from several benchmarks needs more, and the benchmarks already have it: each one prints the FLOP/s or the bytes/s it achieved.

`power-fit --runs` takes a list of *runs*. A run is a log, the load window inside it, and the rates the workload achieved over that window. The rates, divided by the published peak rates, give the matrix and HBM activity of every sample:

```text
matrix = busy * tflops / (peak_tflops * clock / peak_clock)
hbm    = busy * gbps / hbm_gbps
```

`power-sample` writes a run record next to its log when you give it the rates:

```bash
# The benchmark writes {"tflops": ..., "gbps": ...} when it ends
primus-cli projection power-sample --device 0 1 2 3 --command "python gemm_bench.py --out rates.json" \
    --rates-file rates.json --precision bf16 --out gemm.jsonl     # writes gemm.window.json

primus-cli projection power-fit --runs gemm.window.json copy.window.json idle.window.json \
    --gpu-arch mi355x --out mi355x_power.yaml
```

For logs recorded some other way, describe the runs in a manifest (JSON or YAML). One firmware log can serve many runs:

```yaml
peak_tflops: {bf16: 1000.0, fp8: 2000.0}   # published peaks; default: the architecture's
hbm_gbps: 5000
telemetry: firmware.csv                    # default log of the runs below
runs:
  - {label: gemm, window: [1796178903.8, 1796178913.8], tflops: 600.0, precision: bf16}
  - {label: copy, window: [1796178950.0, 1796178960.0], gbps: 3000.0}
  - {label: idle, window: [1796178990.0, 1796179000.0], idle: true}
  - {label: gemm-700W, window: [1796179100.0, 1796179110.0], tflops: 450.0, precision: bf16, limit_w: 700}
  - {record: other_host/mix.window.json}   # a record file with its own log
```

| Key | Meaning |
|-----|---------|
| `telemetry` | Log or logs of the run. A record defaults to the log next to it (`<name>.jsonl`, `.samples.jsonl` or `.csv`). |
| `window`, or `start_unix` / `end_unix` | Load window in Unix seconds; `trim_s: [head, tail]` shrinks it. |
| `tflops`, `gbps` | Achieved FLOP/s (TFLOP/s) and HBM traffic (GB/s) per GPU. `idle: true` marks a run with neither. |
| `per_gpu` | Rates per GPU id of the log, `{"0": {tflops: ..., gbps: ...}}`, when the GPUs of a run differ. |
| `precision` or `peak_tflops` | Which published peak the FLOP rate is measured against. |
| `limit_w` | Power limit in force, when the log has no limit column. Default: TBP. |
| `devices` | GPU ids of the log to use. |
| `group` | Campaign the run belongs to. |
| `stride` | Keep every N-th sample (also `--stride`). |

Every group has the same total weight in the fit, whatever its number of runs or samples. The runs of one manifest form one group unless they name their own, so keep one manifest per campaign: the kernel sweep at the default limit, the runs under clock limits, the runs under lowered caps. Without this, the campaign with the most settings decides the fit. A record passed on its own is its own group. Runs that failed (`returncode`) or whose record marks the power measurement invalid are skipped with a warning.

A useful set of runs covers the corners of the model: an idle GPU, a large GEMM, a thin GEMM, a copy and a mix of GEMM and copy, each at the default limit and at several lower clocks. Clock limits give the lower clocks on hosts where the power cap cannot be changed. The command prints the mean and the worst error of per-run average power; `--json` lists every run.

### Memory and fabric clocks in the fit

When the log has the memory and fabric clocks (`uclk` / `fclk` columns, or a `memory_level` column from 0 to 1) and they move, `power-fit` also writes the `memory_throttle` section:

- **Power.** The three drop terms are fitted with the other coefficients. The log has to include both ends: the clocks at their lowest setting and at the top. Clock limits that hold them low give that without a power cap.
- **Level.** The activity reference is fitted to the GPUs that sat at their power limit, one workload per GPU and log (per run with `--runs`), and needs workloads that differ in HBM activity (for example a copy, a large GEMM and a mix of the two). The cap at which the level reaches 0 is fitted only when the log has runs under lowered caps (a power-limit column or a run's `limit_w` gives the cap); otherwise it keeps the base value, 0.5 by default.
- **Rate.** Power telemetry cannot tell how much slower memory-bound work runs at the lowest level. Time a copy at both levels and pass the ratio with `--memory-speed-min`. With `--runs` the ratio is taken from the copy runs themselves, when the manifest has unlimited copies at both settings and about the same core clock.
- **Logs without the two clocks.** Runs from a host that does not log them can still join the fit, as long as other runs do. A GPU that sat at its power limit gets the level the fitted policy gives for its cap and HBM activity; one below its limit gets the top level.
- **States set by hand.** A limiter moves the two clocks together. Samples with one clock low and the other at the top (possible with clock limits) are left out, with a count in the warnings: one level cannot describe them, and including them degrades the fit.

### 3. Use the profile

Fitted and other private profiles do not belong in this repository. Point the projection at them instead:

```bash
export PRIMUS_POWER_PROFILE_DIR=/secure/power_profiles   # directories of *.yaml, os.pathsep-separated
# or
primus-cli projection performance ... --power-config mi355x_power.yaml
```

The resolution order is: public spec, then profiles from `PRIMUS_POWER_PROFILE_DIR` and `power.profile_files`, then inline `power.profile` overrides. Profiles may also describe GPUs without a public spec, as long as they give `tbp_w` and `peak_clock_mhz`:

```yaml
gpu_power_profiles:
  my-gpu:
    tbp_w: 1000
    peak_clock_mhz: 2000
    idle_w: 150
    alpha: 2.2
    coefficients: {busy_w: 160, matrix_w: 480, hbm_w: 170, link_w: 40}
    aliases: [gfx9xx]
```

### Custom power models

A different model can be plugged in without editing Primus. Either call `register_power_model(name, factory)`, or expose a factory in the `primus.power_models` entry-point group and select it with `power.model: <name>`. The factory takes `(profile, config)` and returns an object with `solve(phases, cap_w, cap_mode, base_clock_fraction)` and `phase_power_w(phase, s, s0)`.

---

## GPU-to-GPU variation, temperature and throttling

GPUs of one model are not identical. At the same power limit and load, one GPU holds a higher clock than its
neighbour because its silicon needs less power per unit of clock, because it idles lower, or because it sits in
cooler air. A training step and a tensor-parallel server advance at the pace of their slowest GPU, so the spread
matters more than the mean.

### Per-GPU terms

Each GPU `g` of a group has its own power curve and its own thermal path:

```text
P_g(s) = (P_idle + d_g) + k_g * phi(s) * (clocked activity) + (unclocked activity) / stretch
P_g,avg <= (T_limit - T_inlet,g) / R_g          # what the cooling of that slot can carry
```

- `k_g` (`clocked_factor`) scales the clocked power; `d_g` (`idle_offset_w`) shifts the idle power. The reference GPU
  (the one the projected times describe) has `k = 1`, `d = 0`.
- The thermal path turns a temperature limit into a limit on the GPU's **average** power. It is applied on top of
  the cap: the cap limits every phase, the temperature limits the average.
- `coupling: synchronous` (training, tensor parallelism): every GPU is solved with its own curve, the group's
  iteration time is the slowest GPU's, and the faster GPUs wait at their busy-wait power. `coupling: independent`
  (single-GPU replicas): the rate is the mean of the GPUs' rates.

```yaml
power:
  fleet:
    coupling: synchronous        # or "independent"
    group_size: 8                # GPUs that advance together (default: all GPUs of the job)
    clocked_power_spread: 0.03   # std of log(k_g) over GPUs; the group is built from its expected order statistics
    thermal: {inlet_c: 35, resistance_c_per_w: 0.06, limit_c: 100}
    # Measured GPUs instead of a spread, any one of:
    units:
      - {name: gpu0, clocked_factor: 0.97}
      - {name: gpu1, clocked_factor: 1.04, thermal: {inlet_c: 48, resistance_c_per_w: 0.06, limit_c: 100}}
    unit_clocks_mhz: {gpu0: 2000, gpu1: 1920}   # clocks the GPUs held under the same binding limit and load
    unit_idle_w: {gpu0: 100, gpu1: 115}         # with the clocks: each GPU's idle power
    from_calibration: true       # the per-GPU clocks measured by the benchmark's hardware calibration
    reference: median            # GPU the projected times describe: median, slowest, or a GPU name
```

With `from_calibration: true`, benchmark mode needs no extra measurement: its hardware calibration already times
the workload's GEMMs on every benchmark GPU, and the clock each GPU held under that load gives its `k_g`. The
report then adds one line per group with the slowest GPU, the group's slowdown against the reference GPU, and the
number of GPUs limited by temperature rather than by the cap.

The numbers in the example are placeholders. Measure them: `clocked_factors()` turns clocks under a common limit
into `k_g`; `fit_thermal_path()` fits `R_g` and the effective inlet temperature from steady (power, temperature)
points, and `fit_thermal_transient()` from a heating curve.

### Throttle telemetry

The firmware accumulates, per GPU, the time each throttle was active: the power limit (PPT), the socket, regulator
(VR) and HBM temperature limits, and PROCHOT. These counters are readable without root. `power-sample` reads them
at both ends of the load window and reports the share of the window each throttle held the clock down
(illustrative values):

```text
  Throttle GPU 3: Throttled: power limit 97% | thermal 0% | 81 C
  Throttle GPU 5: Throttled: power limit 64% | thermal 31% | clamped to the clock floor 4% | 99 C
```

- **Power limit** and **socket temperature** are regulated: the clock settles where power or temperature meets the
  limit. The model covers both, the first with the cap and the second with the thermal path.
- **VR temperature and PROCHOT** are protective: the clock is clamped to its floor and released with a long
  hysteresis. A run that shows them is not in a steady state the model describes; fix the cooling or lower the cap
  until they disappear. `ThrottleShares.state()` returns `clamped`, `thermal`, `power` or `none`.

The shares also tell which regime a measured run was in, which is what a fit needs to know: a sample taken while
the socket temperature limit was active does not lie on the power-limit curve.

### Memory bandwidth from hardware counters

Benchmark mode measures the GPU's sustained STREAM bandwidth and derates it by a fixed factor to the bandwidth the
workload's memory-bound kernels reach. With a hardware-counter profile of the workload, the factor is measured
instead. Collect the bytes read and written by every kernel dispatch with `rocprofv3` (no root needed), one
counter per run because a GPU may not be able to collect both at once:

```bash
for c in FETCH_SIZE WRITE_SIZE; do
  rocprofv3 --pmc $c --kernel-trace --output-format csv -d prof/$c -- <workload command>
done
python -m primus.core.projection.hardware_calibration.counter_bandwidth prof --stream-gbps 3000

primus-cli projection performance ... --hbm-counter-profile prof     # or PRIMUS_HBM_COUNTER_PROFILE=prof
```

For every kernel and problem size, the bytes per dispatch (read plus write) are divided by the time per dispatch.
Kernels that move at least 256 MiB per dispatch at 40% or more of the best kernel's bandwidth count as
memory-bound; the workload bandwidth is their total bytes over their total time. Benchmark mode uses the smaller
of this and the benchmark GPU's own STREAM result. When profiling the training run itself is not practical,
`python -m primus.core.projection.hardware_calibration.layer_kernels --only layer` runs the memory-bound kernels
of a transformer layer (RMSNorm, residual add, SwiGLU, RoPE, layout copy, precision cast) at the model's
activation size as a stand-in workload. The framework in the profiled process must be built against the same
ROCm as the profiler; a wheel that bundles its own ROCm runtime fails at profiler start-up.

---

## Infrastructure and capacity planning

### Node and cluster power

The `infrastructure:` block of `--power-config` adds what sits around the GPUs:

- **Per node:** host CPUs, other host power (DRAM, storage, fans, BMC), scale-out and front-end NICs, an optional per-node share of scale-up switches, and PSU losses.
- **Per cluster:** scale-out switches for a two-tier non-blocking leaf/spine fabric, sized from the NIC count and the switch radix.
- **Facility:** IT power times PUE, plus racks needed when `rack_power_kw` is given.

The defaults are generic placeholders in the range of public datasheets for current server CPUs, NICs and switches. Replace them with the real bill of materials.

### Capacity plan

With `capacity.facility_power_kw` (or `it_power_kw`), the projection evaluates each per-GPU cap in `capacity.caps_w`. For each cap it reports the largest node count that fits the budget (nodes are provisioned at the cap), the cluster throughput, the running power, and tokens per kWh:

```text
   Capacity plan (fixed power budget):
       cap W   tok/s/GPU   avg W  nodes   GPUs   cluster tok/s  run MW      tok/kWh
        1400      16,381    1027    268   2144      35,119,796   3.890   32,501,382
        1200      16,381    1027    304   2432      39,837,381   4.411   32,509,530
        1000      15,746     950    351   2808      44,214,898   4.794   33,199,542
         800      14,220     786    416   3328      47,325,524   4.927   34,577,916
   Best cap under budget: 800 W/GPU -> 47,325,524 tokens/s
```

In this example (Llama 3 8B, 5 MW facility, uncalibrated public-spec profile), capping at 800 W loses 13% per GPU but fits 55% more nodes, for 35% more cluster throughput.

Per-GPU throughput is assumed independent of cluster size (weak scaling at fixed parallelism). Re-run the projection at the chosen node count to confirm.

---

## Tuning agent under a power cap

Add the cap to the target-cluster YAML:

```yaml
target_cluster:
  gpu_arch: mi355x
  power_cap_w: 1000
  power_cap_mode: instantaneous          # optional
  power_config: examples/hardware_configs/power_config_example.yaml   # optional

optimization:
  objective: capped_tokens_per_s_per_gpu # the default when a power cap is set
  power_policy: throttle                 # or "reject"
```

Every performance evaluation then runs with `--power-report` and the cap. Each trial records:

- `capped_tokens_per_s_per_gpu`
- `avg_power_w`, plus `uncapped_avg_power_w` and `uncapped_peak_power_w`
- `power_slowdown`
- `energy_per_token_j` and `tokens_per_joule_per_gpu`
- `facility_power_kw` and `power_feasible`

The LLM sees the cap, the policy and these fields in the cluster blob, the trial history and each result.

There are two policies:

- `throttle` (the default) keeps every configuration and ranks it by the throughput left after throttling. This is what the GPUs will actually do.
- `reject` also drops configurations whose hottest phase would exceed `power_cap_w` at full clock. Use it when the customer requires the job to run unthrottled.

Under either policy, a configuration that cannot meet the cap even at the minimum clock is illegal.

Objectives where lower is better are minimized: `energy_per_token_j`, `avg_power_w`, `iteration_ms`, `capped_iteration_ms` and `memory_per_gpu_gb`. See [`target_cluster_mi355x_4nodes_power_capped.yaml`](https://github.com/AMD-AGI/Primus/blob/main/examples/megatron/guides/tuning_agent/target_cluster_mi355x_4nodes_power_capped.yaml).

### Perf, perf/W and perf/W/$

The agent can also tune for efficiency, with the power cap as one more knob:

```yaml
target_cluster:
  gpu_arch: mi355x
  power_config: my_fitted_profile.yaml
  power_cap_candidates_w: [800, 1000, 1200, 1400]   # caps the agent may pick (<= power_cap_w)

cost:                          # your prices; there are no built-in GPU prices
  gpu_hour_usd: 2.0            # hardware cost per GPU-hour, or:
  # gpu_capex_usd: ...         #   price per GPU, amortized over
  # amortization_years: 4      #   this many years at
  # utilization: 1.0           #   this utilization, plus
  # capex_overhead: 0.0        #   node / network / facility share of capex
  electricity_usd_per_kwh: 0.10
  pue: 1.3

optimization:
  objective: perf_per_watt_per_dollar   # perf | perf_per_watt | perf_per_dollar | perf_per_watt_per_dollar
```

The objectives map to these result fields:

| Objective | Field | Meaning |
|-----------|-------|---------|
| `perf` | `capped_tokens_per_s_per_gpu` | Tokens/s per GPU under the cap. |
| `perf_per_watt` | `tokens_per_joule_per_gpu` | Tokens/s per W of average board power. |
| `perf_per_dollar` | `tokens_per_dollar` | Tokens per dollar of GPU-hour cost (hardware plus energy at PUE). |
| `perf_per_watt_per_dollar` | `perf_per_watt_per_dollar` | Tokens/J per $/GPU-hour. |

Each trial runs one performance projection and solves the power model at every candidate cap (`--power-cap-sweep-w`), which is cheap. For each objective, the trial keeps the cap that scores best and records it in `power_cap_choice_w`, so the same trial can be the throughput winner at one cap and the perf/W winner at another. The per-cap rows are saved in `cap_sweep`. The final report adds a **BEST PER OBJECTIVE** table, also written to `summary.json` as `best_by_objective`.

The perf/W optimum depends on the calibrated profile. With a high frequency exponent, lowering the cap saves more power than it costs throughput. With a near-linear exponent and a large idle share, it does not. Fit the profile on your own telemetry before trusting the chosen cap.

---

## Reference

### Options

| Option | Description |
|--------|-------------|
| `--power-report` | Add the power projection to `projection performance` / `both`. Implied by `--power-config` and `--power-cap-w`. |
| `--power-config` | Power YAML (`power`, `infrastructure`, `capacity`), or a fitted profile file. |
| `--power-cap-w` | Per-GPU board power cap in W. Default: published TBP. Also `PRIMUS_POWER_CAP_W`. |
| `--power-cap-mode` | `instantaneous` (default) or `average`. |
| `--power-cap-sweep-w` | Also solve power at these per-GPU caps (W); prints one `Cap Sweep` row per cap. With a `cost:` section in `--power-config`, the rows and the report add cost per GPU-hour, tokens/$ and perf/W/$. |
| `projection power-fit` | Fit a profile to telemetry: `--telemetry` (raw logs) or `--runs` (run records and manifests, with `--peak-tflops`, `--hbm-gbps`, `--stride`), `--gpu-arch`, `--out`, `--matrix-utilization`, `--tbp-w`, `--peak-clock-mhz`, `--fit-alpha {auto,yes,no}`, `--fit-knee {auto,yes,no}`, `--memory-speed-min`, `--json`, plus, with `--telemetry`, the load window: `--window` / `--window-file` / `--auto-window`, `--trim-s`, `--max-gap-s`, `--allow-invalid-window`. |
| `projection power-sample` | Record telemetry from local GPUs: `--device` (one or more), `--command` or `--duration-s`, `--interval-ms`, `--pre-roll-s`, `--out` (plus the run record `<out>.window.json`), and what the workload achieved for `power-fit --runs`: `--tflops`, `--gbps` or `--rates-file`, `--precision`, `--limit-w`, `--label`, `--group`. |
| `PRIMUS_POWER_PROFILE_DIR` | Directories of private profile YAMLs. |

### Result dictionary

When enabled, the multinode projection result gains a `power` entry with the profile, footprint, time breakdown, per-phase solution, capped throughput, energy per token, the cluster roll-up and the capacity plan.

---

## Assumptions and limitations

1. **Uncalibrated defaults.** Without a fitted profile, absolute watts are only as good as the anchoring assumption (reference load = TBP). Rankings between configurations are more robust than absolute values.
2. **One exponent and one knee for clock and voltage.** `alpha` above `clock_knee` and a linear law below it cannot capture every operating region of a real part. Fit them on telemetry that covers the clock range you care about: runs at one power limit do not determine `alpha`, and runs that stay above 40% of the peak clock do not show the knee.
3. **Steady state only.** With `power.fleet.thermal`, temperature limits the average power a GPU can hold; temperature-dependent leakage, protective throttles (VR temperature, PROCHOT), power-excursion handling and clock ramp times are not modeled.
4. **Same phases on every GPU.** Every GPU in the job is assumed to run the same phases; pipeline stages with different loads are averaged out. Part-to-part variation is modeled only when `power.fleet` is set, and its per-GPU terms scale the clocked and idle power, not the memory or link terms. A clock spread between GPUs is converted to power with `alpha` alone, which holds above the knee.
5. **Footprint in benchmark mode.** Without the simulation recorder, workload activity comes from defaults unless `power.footprint` overrides it.
6. **Memory and fabric clocks.** Without a `memory_throttle` section the model has no memory clock: under low caps it keeps memory-bound work at full rate and calls caps unreachable that a limiter does hold. With it, the level is one number per workload and falls linearly with the cap, whereas a limiter moves the two clocks separately and in steps; decode under mild caps comes out a few percent slow.

## Related documentation

- [Projection](./projection.md)
- [Tuning agent](./tuning-agent.md)
