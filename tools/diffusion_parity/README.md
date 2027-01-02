# Curve gate (parity_gate.py)

The per-model parity gate, decided on stored curves instead of two live runs. CPU only, standard library.

| Criterion | Rule | Where |
|---|---|---|
| `blocks` | fp32 block forward/backward relative error <= 1e-4 | `tensor_parity()`; number stored in the candidate's `metadata.parity.block_fp32_rel_err` |
| `cosine` | full-model bf16 cosine > 0.9999 | `metadata.parity.full_bf16_cosine` |
| `loss` | mean per-step relative difference <= 1 % over all steps, and over the final 10 % (no drift) | curves |
| `time` | median step time within +-2 % (+-1 % MLPerf Flux: `--time-tol 0.01`), steps after the first 10 | curves |
| `memory` | peak torch-allocated GiB within +-5 % | curves |

A criterion with no data is `NOT RUN`, never `PASS` (`--strict` turns it into a failure). A length mismatch fails; it is
not compared on a prefix. Curves of a different model, config hash or hardware are refused (exit 2).

```
python -m diffusion_parity.curves_from_runs --run-dir <run>/r1 --run-dir <run>/r2 --run-dir <run>/r3 \
    --model wan2.1-14b --hardware "8x AMD Instinct MI355X" --label "..." --out cand.json
python -m diffusion_parity.parity_gate --reference reference_curves/<name>.json --candidate cand.json
```

(run from `tools/`). `--run-dir` reads a run directory (`out/run_summary.json`, `log.txt`,
`wrapper_meta.txt`; several directories give the per-step median, i.e. the median of three runs).
`--losses-jsonl` reads the step-callback `losses_*.jsonl` files as a loss-only curve.

## Stored curves

No reference curve is checked in: a reference is produced from real runs with `curves_from_runs.py` and stored as
`reference_curves/<model>_<config>_<steps>step.json`. A short curve should say so in `metadata.label`; it proves the
tool and the format, not convergence. The unit tests build their curves synthetically.

## Tests

From the repository root: `pytest tools/diffusion_parity/tests -m "not gpu"` runs the CPU tests, and
`pytest tools/diffusion_parity/tests -m gpu --require-gpu` the GPU tests. `--require-gpu` turns a missing GPU into a
failure. A test that needs the real Wan weights skips when they are not on the machine, with or without the option.

## Intended use (no CI job runs it yet)

1. Per migrated model, one 1000-step fixed-seed run on the reference stack (BF16 path first) is stored as
   `reference_curves/<model>_<config>_1000step.json`, with commit, config hash and hardware in the metadata; the native
   and the AutoModel references are separate files (the gate runs against both).
2. A periodic job (not part of CI today) would run the same config on the same node type, three runs, converts them with `curves_from_runs.py`
   and calls `parity_gate.py`; PASS/FAIL and the numbers go into a report. A deliberate change of recipe
   replaces the reference file in its own commit.
3. Low-precision paths use the loss criterion only; the time and memory criteria apply to BF16.

# Lockstep, census and perturbation tools: check codes

`wan_trajectory.py` / `wan_own_sampler.py` (lockstep runs), `wan_census.py` (gradient census) and `analyze_lockstep.py`
(reads their output) print short codes next to each check. Naming: **H** is the diffusers path (the variant id `hf` in
`metrics.jsonl` and `--variants`), **N** the native Wan (`native_sdpa`), **N~** the native model with a one-ulp random
perturbation of its weights (`native_perturbed`, the noise floor of the comparison), **N'** the native model with the
efficient SDPA kernel (`native_sdpa_eff`, informative). `K` is the number of steps. `analyze_lockstep.py` options:
`--r1` a lockstep run directory, `--r2` a repeat of that run (checked on identical samples, code F0), `--r4` a baseline
run evaluated the same way, `--census` a census directory, `--perturb BASELINE PERTURBED`, `--own-sampler`.

| Code | Meaning and rule |
|---|---|
| H1 | hard precondition of a lockstep run: every variant sees identical inputs (an input mismatch aborts the run) |
| H2 | hard precondition: identical learning rate in every variant |
| H3 | hard precondition: step-1 forward agreement of H with each native variant: step-1 loss relative difference <= 2e-3, and output cosine >= 0.9999 (0.9995 to 0.9999: noted and judged with the census; below 0.9995: fail) |
| H4 | hard precondition: finite losses and no skipped step. A failed H1, H2 or H4 gives verdict `STOP`, a failed H3 `FAIL-EARLY` |
| T0 | the step-1 forward check behind H3: forward of H and each native variant on the first batch with the step-1 draw, before any update (output cosine, worst block relative error) |
| D0 | own-sampler lockstep gate: before every step, H's timestep, noise, noised latent, target and loss weight are bit-equal (fp32) to each native variant's own draw; one mismatch aborts the run (`FAIL-D0`) |
| P1 / P2 / P3 | base drift rules on the loss trajectory of H against N: mean relative difference <= 1 %, absolute mean offset <= 0.5 %, max relative difference <= 5 % |
| S1 | strict rule: mean relative difference H vs N <= 3 x max(the same for N~ vs N, or for a run against its repeat, 1e-3) |
| S2 | strict rule: the evaluation-loss change over K steps of H and N differ by <= 3 x the same difference for N~ vs N, plus 1e-4 of N's initial evaluation loss |
| S3 | strict rule judged outside the lockstep analysis: the census gradient check (M2, M2t) |
| F0 | a run against its own repeat on identical samples: the run-to-run floor (`--r2`); different samples are refused |
| A1 | perturbation check precondition: H is bit-identical to the baseline run's H (steps and evaluation losses) |
| A2 | perturbation check precondition: H1, H2 and H4 hold, each new N~ variant is a proper perturbation (A2a: element-wise statistics of the change) and its initial evaluation loss differs from N's by 0 < rel <= 1e-3 (A2b) |
| A3 | perturbation check precondition: all evaluation-loss changes are finite and the spread of the N~ cloud is greater than 0 |
| M1 | census, math equivalence: H and N in fp32 (no autocast, TF32 off) agree: loss relative difference <= 1e-5, output cosine >= 0.999999, per-block relative difference <= 1e-4, per-tensor gradient cosine >= 0.9999, global gradient relative difference <= 1e-3; worst case over all draws. The per-tensor check uses the cosine and does not see a scaled gradient, so the worst per-tensor relative error and its tensor are printed next to the verdict (information only); a pass rule on it with a calibrated threshold is a later step |
| M2 | census, bf16 gradient accuracy of H and N against the N fp32 reference (relative error, descent retained `ds`, forward per-block error); the factors in `wan_census.M2` are reference values only, the verdict is M2t |
| M2t | census verdict: one-sided t test of the per-draw difference `Delta = ds_H - ds_N` (margin 0.02, tail guard -0.10, Holm family level 0.05): `PASS`, `LESS ACCURATE` or `INCONCLUSIVE` |
| M3 | census noise floors: the relative differences between repeated and perturbed runs of the same model, the scale against which M1 and M2 are read |
| PERTURB | `--perturb`: the evaluation-loss change of H must lie within the cloud of N~ variants (two-sided t, `WITHIN FLOOR` or `H-SPECIFIC`; `INVALID` when a precondition fails; `--perturb-fallback` uses two new seeds (cloud n = 4)) |

The census rules for a value that is not finite and for a gradient that is zero:
- **M1 fails on a non-finite metric.** If any of its five metrics (loss, output cosine, per-block error, per-tensor gradient cosine, global gradient error) is `nan` or infinite in any draw, M1 fails and lists `draw <label>: <metric> is not finite`; the worst case keeps the non-finite value, it does not drop it.
- **M1 fails on a gradient that is zero in one run.** A tensor whose gradient is exactly zero in one run and not in the other gets the cosine 0 and fails the cosine rule; it is the per-tensor pick unless another tensor is not finite or has a lower cosine.
- **A gradient absent from one run stops the comparison.** A parameter whose `.grad` is `None` in one run and set in the other is left out of the first run's gradients, and the comparison raises `gradient name sets differ` instead of computing a cosine.
- **A gradient that is zero in both runs is left out of the pick.** It has no direction to compare (its cosine is undefined), so it never stands for the worst tensor.
- **M2t does not fail on a non-finite draw.** It counts the draw as a guard hit and leaves it out of the t test, so the verdict can be `PASS with tail flag`: read the guard hits next to the verdict.

Verdict words of the lockstep analysis: `PASS` / `PASS-STRICT` (P and S rules hold), `PASS-BASE only` (P rules hold),
`FAIL-DRIFT`, `INCONCLUSIVE (floor >= 0.5%)`, `STOP`, `FAIL-EARLY`, `FAIL-D0`.

## EP band gate

`ep_band_gate.py` judges expert-parallel trainer runs against the run-to-run band of two identical EP1 runs instead of a
fixed first-step 1e-3 grad-norm gate (see the module docstring and the "Expert parallelism" section of
`primus/backends/diffusion/diffusers/README.md`). Tests: `tools/diffusion_parity/tests/test_ep_band_gate.py`.
