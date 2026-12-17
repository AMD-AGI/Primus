###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Route the diffusion recipe's run tracking to MLflow.

AutoModel already ships the machinery -- ``MLflowConfig.build`` starts or resumes
the run, logs the config and installs a FAILED excepthook, and
``RecipeConfig.mlflow`` exposes a typed ``mlflow:`` block. The LLM and VLM recipes
use it; the diffusion recipe does not. This patch calls what is already there and
adds the three things upstream has no opinion about:

* **Provenance** -- the environment Primus runs in (ROCm/RCCL versions, the
  parallelism knobs, the node list). Upstream logs the recipe config; it does not
  know what a training image is.
* **A KILLED handler** -- the FAILED excepthook comes from ``MLflowConfig.build``,
  but the SIGTERM path is wired per-recipe and diffusion has no such wiring.
* **End-of-run artifacts** -- logs, profiler traces, TraceLens reports and the run
  summary. Uploaded after the train loop returns, so nothing is in the timed
  region. Ported from the Megatron path; see the ``_TRACE_PATTERNS`` comment.

Gated on ``primus_mlflow.enable``, false by default: a Primus run must not start
contacting a tracking server because this module exists. The gate is the patch
``condition`` rather than an early return, so a disabled run reads as "skipped" in
the run log instead of "✓ Applied" -- which would claim a run was tracked when
nothing was.

**Why the loop is wrapped rather than split across two phases.**
``AutoModelPretrainTrainer`` dispatches ``run_patches`` for ``before_train`` only,
so teardown in an ``after_train`` patch would register and never fire. Wrapping
``run_train_validation_loop`` keeps setup and teardown together and puts teardown
in a ``finally``, which is what makes the status reporting honest.
``torch_profiler_patches`` wraps the same method for the same reason.

**Two config blocks, deliberately.** ``mlflow:`` is AutoModel-native, consumed by
``RecipeConfig.mlflow`` (experiment, tracking URI, tags, resume); it must reach
AutoModel, so it is *not* a ``primus_`` section and may hold only ``MLflowConfig``
fields -- an unknown key there is a ``TypeError`` at config build.
``primus_mlflow:`` holds what AutoModel has no concept of (the gate, the per-step
policy, the environment allow-list) and is stripped before AutoModel sees it.
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from primus.backends.automodel import options
from primus.core.patches import PatchContext, register_patch
from primus.tools.metrics.automodel_log import (
    compute_averages,
    find_tflops_per_sample,
    parse_line,
    parse_log_file,
)
from primus.tools.metrics.schema import (
    PERF_ITERATION_TIME_MS,
    PERF_MAX_MEMORY_ALLOCATED_GB,
    PERF_SAMPLES_PER_SEC_PER_GPU,
    PERF_THROUGHPUT_TFLOPS_PER_GPU,
    TFLOPS_CONVENTION_MODEL,
    TFLOPS_CONVENTION_TAG,
    series_name,
)

logger = logging.getLogger(__name__)

_SECTION = "primus_mlflow"
_INSTALLED_FLAG = "_primus_mlflow_installed"

# Experiment directory of the latest install(); logs and traces are found relative
# to it at teardown. Module-level for the same reason torch_profiler keeps one: the
# wrapper closes over the function, not the patch context, which is gone by then.
_exp_root: Optional[str] = None

options.declare(
    _SECTION,
    "enable",
    "per_step",
    # No "env_allowlist": collect_env_params' `exact` REPLACES the base list rather
    # than extending it, so exposing it would let a config silently drop provenance
    # or widen what ships to a tracking server. _extra can only ever add.
    "env_allowlist_extra",
    "upload_logs",
    "upload_traces",
    "upload_tracelens_report",
    "tracelens_ranks",
    "tracelens_output_format",
    "upload_max_bytes",
    "summary",
    "logged_model_name",
    "heartbeat_seconds",
)

# Environment captured as run params. An allow-list, not a deny-list: a deny-list
# fails open on every variable nobody thought of. Exact names first, then prefixes
# for the families whose members vary by run.
_DEFAULT_ENV_EXACT: Sequence[str] = (
    "ROCM_VERSION",
    "ROCM_PATH",
    "AMDGPU_TARGETS",
    "PYTORCH_ROCM_ARCH",
    "WORLD_SIZE",
    "RANK",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_NODELIST",
    "SLURM_NNODES",
    "OMP_NUM_THREADS",
    "PRIMUS_IMAGE_DIGEST",
)

_DEFAULT_ENV_PREFIXES: Sequence[str] = (
    "PRIMUS_",
    "HIP_",
    "HSA_",
    "ROCR_",
    "NCCL_",
    "RCCL_",
    "ROCPROFILER_",
    "TORCHINDUCTOR_",
    "GPU_MAX_",
)

# Value-side backstop: the allow-list is the control, this catches an allowed
# name given a credential-shaped value anyway. Matches as a SUBSTRING on
# purpose -- APIKEY and ACCESSTOKEN carry no separator, so word boundaries
# would pass them. The cost is over-matching (AUTHOR contains AUTH), which
# drops a provenance field: visible in the UI, unlike a published credential.
_SECRETISH_NAME = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.IGNORECASE)

# Entropy alone cannot separate secrets from provenance: a config path scores 4.42
# bits/char against a real Databricks PAT's 4.13, so any threshold catching the
# token eats the path too. Entropy is therefore only consulted for values shaped
# like an opaque token -- one unbroken run of token characters. Excluding "/", ":"
# and "." keeps paths, URIs and versions out of the check: structure is the tell.
_ENTROPY_MIN_LEN = 20
# Built from _ENTROPY_MIN_LEN rather than repeating it: with the length spelled
# twice, the regex silently wins and the named constant stops being a control --
# lowering it changes nothing, which is the worst kind of knob.
_OPAQUE_TOKEN = re.compile(r"^[A-Za-z0-9+=_\-]{%d,}$" % _ENTROPY_MIN_LEN)

# Digests score above the entropy floor, so without an exemption every commit
# hash is dropped. Hex-shaped ALONE cannot be that exemption: a session token
# or HMAC is lowercase hex just as often, so a value-only rule publishes
# exactly those. The NAME has to agree. Losing a commit SHA is a small, visible
# loss; publishing a token is neither, so the ambiguous case drops.
_DIGEST = re.compile(r"^[0-9a-f]{7,64}$")
_DIGEST_NAME = re.compile(r"(COMMIT|DIGEST|SHA|HASH|REVISION|_REV$|BUILD_ID)", re.IGNORECASE)

# A FLOOR, not a ceiling: a value at or above this is treated as a secret, so
# raising this number loosens the filter.
_ENTROPY_MIN_BITS = 3.5


def _shannon_entropy(value: str) -> float:
    """Bits per character. Only meaningful here for dense, unstructured values."""
    if not value:
        return 0.0
    counts: Dict[str, int] = {}
    for char in value:
        counts[char] = counts.get(char, 0) + 1
    length = len(value)
    return -sum((n / length) * math.log2(n / length) for n in counts.values())


def _looks_like_secret(name: str, value: str) -> bool:
    """Whether to drop an otherwise-allowed variable.

    Two independent reasons: the name reads like a credential, or the value is
    an opaque high-entropy token that is not a digest. Structured values --
    paths, URIs, device lists, node ranges, versions -- never reach the entropy
    test, which is what stops the backstop eating the provenance it exists to
    protect.

    The digest exemption needs the NAME to agree, not just the value: hex alone
    describes a session token as well as it describes a commit hash.
    """
    if _SECRETISH_NAME.search(name):
        return True
    if len(value) < _ENTROPY_MIN_LEN or not _OPAQUE_TOKEN.match(value):
        return False
    if _DIGEST.match(value) and _DIGEST_NAME.search(name):
        return False
    return _shannon_entropy(value) >= _ENTROPY_MIN_BITS


def _allowed(name: str, exact: Iterable[str], prefixes: Iterable[str]) -> bool:
    return name in set(exact) or any(name.startswith(p) for p in prefixes)


def collect_env_params(
    environ: Optional[Mapping[str, str]] = None,
    extra_names: Optional[Sequence[str]] = None,
    exact: Optional[Sequence[str]] = None,
    prefixes: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Environment variables to log, as ``env__<NAME>`` params.

    Pure and dependency-free on purpose: this is the function that decides what
    leaves the machine, so it must be testable without torch, MLflow, a GPU or a
    tracking server. ``environ`` defaults to ``os.environ``.
    """
    environ = os.environ if environ is None else environ
    exact = list(_DEFAULT_ENV_EXACT if exact is None else exact) + list(extra_names or [])
    prefixes = list(_DEFAULT_ENV_PREFIXES if prefixes is None else prefixes)

    out: Dict[str, str] = {}
    for name, value in environ.items():
        if not _allowed(name, exact, prefixes):
            continue
        text = str(value)
        if _looks_like_secret(name, text):
            logger.debug("[PrimusMLflow] dropping %s: matched the secret backstop", name)
            continue
        out[f"env__{name}"] = text
    return out


def _derive_precision(recipe: Any) -> Dict[str, str]:
    """What precision this run actually used, from the resolved feature gates.

    Not from the filename (not logged, and overridable), the experiment path (a
    convention, so an FP8 run without the override lands in bf16), or
    ``compute_dtype`` -- that stays bfloat16 on an FP8 run because Turbo swaps
    nn.Linear internals while the surrounding compute stays bf16, leaving all
    three dtype fields identical across a BF16/FP8 pair.

    Most-aggressive first: a run with mxfp4 and fp8 both on is doing mxfp4.
    """
    turbo_mxfp4 = options.flag("primus_turbo.mxfp4_linear", False)
    te_mxfp4 = options.flag("primus_te.mxfp4_linear", False)
    fp8_linear = options.flag("primus_turbo.fp8_linear", False)
    granularity = options.get("primus_turbo.fp8_linear_granularity", None)
    fmt = options.get("primus_turbo.fp8_linear_format", None)

    if turbo_mxfp4 or te_mxfp4:
        precision, detail = "mxfp4", "mxfp4_linear"
    elif fp8_linear:
        # granularity mx_blockwise is how MXFP8 is reached through the same gate.
        precision = "mxfp8" if str(granularity) == "mx_blockwise" else "fp8"
        detail = "/".join(str(x) for x in (precision, granularity, fmt) if x)
    else:
        # No low-precision linear gate: the run is whatever compute_dtype says.
        base = str(_cfg_get(recipe, "model.compute_dtype") or "")
        precision = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(base, base or "unknown")
        detail = precision

    out = {"precision": precision, "precision_detail": detail}
    if options.flag("primus_turbo.fp8_attention", False):
        # A separate, independently settable gate from the linears, so it gets
        # its own field rather than being folded into the headline.
        out["precision_attention"] = "fp8"
    return out


def _primus_section_params() -> Dict[str, str]:
    """Every resolved ``primus_*`` feature gate, as run params.

    ``_start_run`` logs ``recipe.cfg.to_dict()``, the config AFTER
    ``strip_primus_keys`` removed every ``primus_*`` section -- so without this an
    FP8 run and a BF16 run log identical inputs, and a stale config running with
    every fusion silently off still looks like a real number. ``primus__`` (double
    underscore) matches the ``env__``/``pkg__`` convention and cannot collide with
    AutoModel's flattened config keys.
    """
    params: Dict[str, str] = {}
    try:
        sections = getattr(options, "_sections", None) or {}
        for section in sorted(sections):
            values = sections[section] or {}
            if not isinstance(values, Mapping):
                params[f"primus__{section}"] = str(values)
                continue
            for key in sorted(values):
                value = values[key]
                if value is None:
                    continue
                params[f"primus__{section}.{key}"] = str(value)
    except Exception as exc:  # pragma: no cover
        logger.debug("[PrimusMLflow] could not collect primus_* sections: %s", exc)
    return params


def _provenance_params() -> Dict[str, str]:
    """Versions and pins worth having on every run.

    Best-effort by construction: a missing optional package must not stop a
    training run from being tracked, so every probe is independently guarded.
    """
    params: Dict[str, str] = {}

    def _record(key: str, fn: Any) -> None:
        try:
            value = fn()
        except Exception:  # pragma: no cover - probe failures are not interesting
            return
        if value:
            params[key] = str(value)

    def _version(pkg: str) -> Any:
        from importlib import metadata

        return metadata.version(pkg)

    _record("pkg__nemo_automodel", lambda: _version("nemo_automodel"))
    _record("pkg__primus_turbo", lambda: _version("primus-turbo"))
    _record("pkg__mlflow", lambda: _version("mlflow"))

    def _torch_bits() -> str:
        import torch

        return torch.__version__

    _record("pkg__torch", _torch_bits)

    def _gpu_name() -> str:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""

    _record("gpu__name", _gpu_name)
    return params


def _cfg_get(recipe: Any, key: str) -> Any:
    """One resolved config value, or None when the recipe cannot answer."""
    try:
        return recipe.cfg.get(key, None)
    except Exception:
        return None


def _logged_model_name(recipe: Any) -> Optional[str]:
    """What to call this run's model in the experiment's Models column.

    Explicit config wins. Otherwise derive it from the transformer class the
    pipeline spec names, which is the one field that always identifies the
    architecture: FluxTransformer2DModel -> Flux, WanTransformer3DModel -> Wan.
    """
    configured = options.get(f"{_SECTION}.logged_model_name", None)
    if configured:
        return str(configured)
    cls_name = _cfg_get(recipe, "model.pipeline_spec.transformer_cls")
    if not cls_name:
        return None
    for suffix in ("Transformer2DModel", "Transformer3DModel", "Transformer", "Model"):
        if str(cls_name).endswith(suffix):
            return str(cls_name)[: -len(suffix)] or None
    return str(cls_name)


def _link_logged_model(recipe: Any, run: Any) -> None:
    """Populate the experiment's Models column for this run.

    That column reads the run's *outputs*, so two calls are needed and the second
    matters: ``create_external_model`` leaves ``run.outputs.model_outputs`` empty,
    and ``log_outputs`` creates the edge the column follows. "External" is honest
    -- these runs are ``mode: pretrain`` with checkpointing off, so no weights
    exist; the entity is a label carrying architecture and precision.
    """
    name = _logged_model_name(recipe)
    if not name:
        return
    try:
        import mlflow
        from mlflow.entities import LoggedModelOutput
        from mlflow.tracking import MlflowClient

        params = {
            param: str(value)
            for key, param in (
                ("model.pretrained_model_name_or_path", "variant"),
                ("model.compute_dtype", "precision"),
            )
            for value in (_cfg_get(recipe, key),)
            if value
        }

        # Reuse the entity rather than minting one per run, which would add
        # another identical "Flux" to the experiment's Models page every time.
        client = MlflowClient()
        existing = None
        try:
            models = client.search_logged_models([run.info.experiment_id])
            existing = next((m for m in models if m.name == name), None)
        except Exception as exc:
            logger.debug("[PrimusMLflow] logged-model lookup failed, creating a new one: %s", exc)
        if existing is not None:
            client.log_outputs(run.info.run_id, models=[LoggedModelOutput(existing.model_id, step=0)])
            logger.info("[PrimusMLflow] linked existing logged model %s (%s)", name, existing.model_id)
            return

        logged = mlflow.create_external_model(
            name=name,
            source_run_id=run.info.run_id,
            experiment_id=run.info.experiment_id,
            model_type=str(_cfg_get(recipe, "model.pipeline_spec.transformer_cls") or "") or None,
            params=params or None,
        )
        client.log_outputs(run.info.run_id, models=[LoggedModelOutput(logged.model_id, step=0)])
        logger.info("[PrimusMLflow] created logged model %s (%s)", name, logged.model_id)
    except Exception as exc:
        # A label is not worth failing a tracked run over.
        logger.warning("[PrimusMLflow] could not link a logged model: %s", exc)


def _install_killed_handler() -> None:
    """Report SIGTERM as KILLED rather than FINISHED.

    ``MLflowConfig.build`` covers uncaught exceptions with its FAILED excepthook.
    SIGTERM is not covered: MLflow's atexit handler ends the run FINISHED, making
    a cancelled job and a clean one look identical. The LLM and VLM recipes call
    ``end_mlflow_active_run_as_killed`` from their own signal handling; diffusion
    has none. Chains the previous handler so other cleanup still runs.
    """
    import signal

    try:
        from nemo_automodel.components.loggers.mlflow_utils import (
            end_mlflow_active_run_as_killed,
        )
    except Exception:  # pragma: no cover - upstream layout changed
        logger.warning("[PrimusMLflow] no end_mlflow_active_run_as_killed; SIGTERM will report FINISHED")
        return

    previous = signal.getsignal(signal.SIGTERM)
    if getattr(previous, "_primus_mlflow_killed_handler", False):
        return

    def _handler(signum: int, frame: Any) -> None:
        # Recording the status is best-effort; terminating is not. This
        # handler is installed on rank 0 only, so anything that swallows the
        # SIGTERM leaves rank 0 running after every other rank has gone.
        #
        # BaseException, not Exception, and deliberately so: the only job that
        # matters here is reaching the re-raise below. A second signal arriving
        # mid-handler raises KeyboardInterrupt, which `except Exception` would
        # let past -- and the process would then survive the SIGTERM it was
        # sent. Nothing is swallowed that is not immediately re-raised as the
        # original signal.
        try:
            end_mlflow_active_run_as_killed()
        except BaseException as exc:  # noqa: BLE001 - see above
            logger.warning("[PrimusMLflow] could not record KILLED: %s", exc)
        if callable(previous):
            previous(signum, frame)
            return
        if previous == signal.SIG_IGN:
            return
        # SIG_DFL is not callable, and it is what SIGTERM carries unless something
        # else installed a handler -- the normal torchrun case. Returning here
        # would SWALLOW the signal: this handler is installed on rank 0 only, so a
        # scancel or docker stop would reap every other rank and leave rank 0
        # training until the collective times out. Restore the default and
        # re-raise so the process actually dies.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    _handler._primus_mlflow_killed_handler = True  # type: ignore[attr-defined]
    try:
        signal.signal(signal.SIGTERM, _handler)
    except ValueError:  # pragma: no cover - not on the main thread
        logger.debug("[PrimusMLflow] could not install SIGTERM handler off the main thread")


def _start_run(recipe: Any) -> Any:
    """Start or resume the MLflow run and log the inputs. Returns the run, or None.

    Returns None on every non-rank-0 process, because ``MLflowConfig.build``
    does; downstream ``mlflow.log_*`` calls then no-op naturally since those
    processes have no active run.
    """
    config = getattr(recipe.cfg, "mlflow", None)
    if config is None:
        logger.warning(
            "[PrimusMLflow] primus_mlflow.enable is true but the config has no `mlflow:` block; "
            "nothing will be tracked. Add one with the MLflowConfig fields."
        )
        return None

    import time as _time

    checkpoint_dir = recipe.cfg.get("checkpoint.checkpoint_dir", None)
    run_config = recipe.cfg.to_dict() if hasattr(recipe.cfg, "to_dict") else None
    _t0 = _time.perf_counter()
    run = config.build(checkpoint_dir=checkpoint_dir, run_config=run_config)
    _t_build = _time.perf_counter() - _t0
    if run is None:
        return None

    import mlflow

    params = collect_env_params(extra_names=options.get(f"{_SECTION}.env_allowlist_extra", []) or [])
    params.update(_provenance_params())
    params.update(_primus_section_params())

    # Precision as a TAG as well as a param: tags are what the MLflow UI
    # filters and columns on, e.g. `tags.precision = 'fp8'`
    precision = _derive_precision(recipe)
    params.update({f"primus__{k}": v for k, v in precision.items()})
    try:
        mlflow.set_tags(precision)
    except Exception as exc:
        logger.warning("[PrimusMLflow] could not set precision tags: %s", exc)
    _t2 = _time.perf_counter()
    try:
        mlflow.log_params(params)
    except Exception as exc:
        # Losing provenance is bad; losing the run because provenance failed to
        # upload is worse.
        logger.warning("[PrimusMLflow] failed to log environment params: %s", exc)
    _t_params = _time.perf_counter() - _t2

    _t1 = _time.perf_counter()
    _link_logged_model(recipe, run)
    _t_link = _time.perf_counter() - _t1
    _install_killed_handler()
    # Startup is paid on rank 0 while the others wait at the first collective, so it
    # lands in the warmup step time. Logged so the split is visible, not inferred.
    logger.info(
        "[PrimusMLflow] startup %.2fs (build %.2fs, params %.2fs, model-link %.2fs)",
        _t_build + _t_params + _t_link,
        _t_build,
        _t_params,
        _t_link,
    )
    logger.info("[PrimusMLflow] tracking run %s (%d env/provenance params)", run.info.run_id, len(params))
    return run


def _finish_run(status: str) -> None:
    """End the active run with an explicit status.

    MLflow's atexit handler defaults to FINISHED, so a run that ended badly is
    indistinguishable from one that did not unless the status is set here. That
    distinction is the whole point of tracking: evidence that says a crashed run
    succeeded is worse than no evidence.
    """
    try:
        import mlflow
    except ImportError:  # pragma: no cover
        return

    if mlflow.active_run() is None:
        return
    try:
        mlflow.end_run(status=status)
    except Exception as exc:  # pragma: no cover
        logger.warning("[PrimusMLflow] failed to end run as %s: %s", status, exc)


# ---------------------------------------------------------------------------
# End-of-run artifacts
#
# Ported from, not shared with, the Megatron equivalent: importing that module
# runs ``primus/backends/megatron/__init__.py``, which registers the Megatron
# adapter, trainers and patches as a side effect. Shapes deliberately mirror it.
# ---------------------------------------------------------------------------

_TRACE_PATTERNS: Sequence[str] = ("*.pt.trace.json", "*.pt.trace.json.gz")

# Rank extraction from a trace filename. The first pattern is AutoModel's own --
# torch_profiler writes ``rank0.pt.trace.json``, no separator before the digit,
# which none of the Megatron patterns match. The rest resolve other tooling.
_RANK_PATTERNS: Sequence[Any] = (
    re.compile(r"(?:^|[^A-Za-z0-9])rank(\d+)\."),
    re.compile(r"rank_(\d+)[_.]"),
    re.compile(r"rank\[(\d+)\]"),
)

# Traces from a multinode run reach gigabytes, and they are uploaded from one
# process at the end of a job. Cap the total rather than discovering the limit
# as a timeout. Megatron's version has no cap; this is an addition, not a port.
_DEFAULT_UPLOAD_MAX_BYTES = 2 * 1024**3

# [TRAIN]/[PERF] parsing, the warm-up window and the throughput aggregate all come
# from primus.tools.metrics.automodel_log, the one implementation every reader of
# these logs shares. A second one here would fail silently -- two publishers
# disagreeing about one run's throughput -- and the easy ways to differ are the
# warm-up window (it counts windows, not steps) and the aggregate (harmonic mean).


def _extract_rank(filename: str) -> Optional[int]:
    """Rank encoded in a trace filename, or None when it carries no rank."""
    for pattern in _RANK_PATTERNS:
        match = pattern.search(filename)
        if match:
            return int(match.group(1))
    return None


def _normalize_ranks(raw: Any) -> Optional[Sequence[int]]:
    """Rank filter as a sorted list, ``None`` for "every rank", ``[]`` for none.

    Tolerates the string form a YAML or CLI override can produce. An unparseable
    value disables the filter rather than silently uploading nothing, because
    "all traces" is the recoverable mistake and "no traces" is not.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        import ast

        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            logger.warning("[PrimusMLflow] could not parse tracelens_ranks %r; uploading all ranks", raw)
            return None
    # A bare scalar means that one rank. Falling through to "all ranks" here
    # would invert the intent of `tracelens_ranks: 0` and upload the gigabytes
    # the config comment warns about -- the narrowest possible request read as
    # the widest.
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        logger.warning("[PrimusMLflow] tracelens_ranks is not a list; uploading all ranks")
        return None

    ranks = []
    for item in raw:
        if isinstance(item, bool):
            continue
        try:
            value = int(item)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            ranks.append(value)

    # Asked for ranks, parsed none of them: that is an unparseable filter, not a
    # request for nothing, and returning [] here would upload zero traces -- the
    # outcome this function exists to avoid. An explicitly empty list still means
    # none, because that one is deliberate.
    if raw and not ranks:
        logger.warning("[PrimusMLflow] no usable rank in tracelens_ranks %r; uploading all ranks", raw)
        return None
    return sorted(set(ranks))


def _find_files(root: Optional[str], patterns: Sequence[str]) -> list:
    """Files under ``root`` matching any glob pattern, de-duplicated and sorted."""
    import glob as globmod

    if not root or not os.path.isdir(root):
        return []
    found = []
    escaped = globmod.escape(root)
    for pattern in patterns:
        found.extend(globmod.glob(os.path.join(escaped, "**", pattern), recursive=True))
    return sorted(set(found))


def _filter_by_rank(files: Sequence[str], ranks: Optional[Sequence[int]]) -> list:
    """Keep only traces whose filename names a rank in ``ranks``."""
    if ranks is None:
        return list(files)
    if not ranks:
        return []
    wanted = set(ranks)
    return [f for f in files if _extract_rank(os.path.basename(f)) in wanted]


def _cap_total_size(files: Sequence[str], max_bytes: int, smallest_first: bool = True) -> tuple:
    """Split ``files`` into (kept, dropped) so the kept total stays under the cap.

    ``smallest_first`` suits traces, which are interchangeable per rank, so one
    enormous trace cannot starve every other rank. It is INVERTED for logs: rank
    0's log is both the biggest and the only one carrying the [TRAIN] and [PERF]
    lines and the patch results, so smallest-first would drop precisely the file
    worth keeping. Callers pass False for those.

    Returns the dropped list too because the caller logs it: a silent truncation
    reads as "this is everything" when it is not.
    """
    if max_bytes <= 0:
        return list(files), []

    def _size(path: str) -> int:
        try:
            return os.path.getsize(path)
        except OSError:
            return 0

    kept, dropped, total = [], [], 0
    for path in sorted(files, key=_size, reverse=not smallest_first):
        size = _size(path)
        if total + size > max_bytes and kept:
            dropped.append(path)
            continue
        kept.append(path)
        total += size
    return sorted(kept), sorted(dropped)


# The timestamp every Primus log line carries, e.g. "[20261217 09:42:41]".
# Matched on bytes: these files are read in binary so a decode error in one line
# cannot stop the copy.
_LOG_LINE_TIME = re.compile(rb"^\[(\d{4})(\d{2})(\d{2}) (\d{2}):(\d{2}):(\d{2})\]")


def _process_start_epoch() -> Optional[float]:
    """This process's start, floored to the second, or None if it cannot be read.

    Floored because the log carries whole seconds: a line written a fraction
    after start would otherwise compare as earlier and be dropped.

    None rather than an approximation. An anchor later than the run's own first
    lines drops them, and the empty result is indistinguishable from a run that
    logged nothing; the caller uploads in full instead.
    """
    try:
        with open("/proc/self/stat", "rb") as handle:
            # The comm field can contain spaces and parentheses; everything
            # after the final ")" is positional.
            fields = handle.read().rsplit(b")", 1)[1].split()
        start_ticks = int(fields[19])  # field 22, less the first two
        with open("/proc/stat", "rb") as handle:
            for line in handle:
                if line.startswith(b"btime"):
                    boot = int(line.split()[1])
                    break
            else:
                return None
        started = boot + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None
    # A nonsense anchor would empty every log, so refuse it.
    if not (0 < started <= _time_now()):
        return None
    return float(int(started))


def _time_now() -> float:
    import time

    return time.time()


def _line_epoch(match: Any) -> float:
    """Epoch for a matched log timestamp, read as local time, as it is written."""
    import datetime

    year, month, day, hour, minute, second = (int(g) for g in match.groups())
    return datetime.datetime(year, month, day, hour, minute, second).timestamp()


def _copy_lines_since(src_path: str, dest_path: str, since: float) -> bool:
    """Copy lines logged at or after ``since``. False if no timestamp was found.

    A line that carries no timestamp inherits the previous line's verdict, so a
    multi-line record (a traceback) travels with the header that dated it.
    """
    saw_timestamp = False
    # True, not False: a rotated sibling starts at a 10 MB byte boundary rather
    # than a record boundary, so its first lines can be the tail of a traceback
    # with no timestamp of their own. Keeping them matches the policy everywhere
    # else here -- degrade over-inclusive, never toward empty.
    keep = True
    with open(src_path, "rb") as src, open(dest_path, "wb") as out:
        for raw in src:
            match = _LOG_LINE_TIME.match(raw)
            if match:
                saw_timestamp = True
                try:
                    keep = _line_epoch(match) >= since
                except ValueError:  # pragma: no cover - impossible date in a log
                    keep = True
            if keep:
                out.write(raw)
    return saw_timestamp


def _trim_logs_to_this_run(files: Sequence[str], logs_dir: str) -> tuple:
    """Copy each log's THIS-RUN lines into a temp tree. Returns (files, base).

    An uploaded log must describe the run it is attached to: logs are appended
    across runs in one workspace, so uploading whole would mix days of earlier
    ones into an artifact a reader assumes is this one's.

    Selected per line, by the timestamp each line carries. Ranks other than 0
    do all their logging during startup, so nothing taken at train-loop entry
    can bound them; the line is the unit that can be attributed.

    Degrades toward over-inclusive, never toward empty: an undatable file is
    copied whole and any failure falls back to the originals. Rank directories
    are preserved, so the artifact tree is unchanged.
    """
    if not files:
        return list(files), logs_dir

    import shutil
    import tempfile

    base = None
    try:
        # Inside the try: this runs before the summary is published, so an
        # exception escaping here would cost the perf/* metrics as well as the
        # logs, which is the opposite of best-effort.
        since = _process_start_epoch()
        if since is None:
            logger.warning("[PrimusMLflow] could not determine this run's start; uploading logs in full")
            return list(files), logs_dir

        emptied = []
        trimmed = []
        for path in files:
            if base is None:
                # Lazily: a run with nothing to trim must not leave an empty
                # /tmp/primus-mlflow-logs-* behind, since the cleanup downstream
                # only fires on a temp tree that reached the caller.
                base = tempfile.mkdtemp(prefix="primus-mlflow-logs-")
            dest = os.path.join(base, os.path.relpath(path, logs_dir))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if not _copy_lines_since(path, dest, since):
                # Nothing datable in it: an unrecognised format, or a file of
                # continuation lines. Keep all of it rather than none.
                shutil.copyfile(path, dest)
            elif os.path.getsize(dest) == 0 and os.path.getsize(path) > 0:
                # Every line predates this run. Legitimate for, say, an
                # error.log on a run that raised nothing -- but it is also what
                # a bad anchor looks like, so say which files rather than
                # letting an empty artifact pass in silence.
                emptied.append(os.path.relpath(path, logs_dir))
            trimmed.append(dest)
        if base is None:
            return list(files), logs_dir
        if emptied:
            logger.info(
                "[PrimusMLflow] %d log(s) had no lines from this run: %s",
                len(emptied),
                ", ".join(sorted(emptied)),
            )
        return trimmed, base
    except Exception as exc:
        logger.warning("[PrimusMLflow] could not trim logs to this run, uploading in full: %s", exc)
        # Falling back to the originals orphans whatever was copied so far: the
        # caller only ever cleans up a base it was handed.
        if base is not None:
            shutil.rmtree(base, ignore_errors=True)
        return list(files), logs_dir


def _upload_files(mlflow: Any, files: Sequence[str], base_dir: str, artifact_path: str) -> int:
    """Upload each file, preserving its path under ``base_dir``. Returns the count.

    Per-file try/except: one unreadable trace must not cost the other nineteen.
    """
    uploaded = 0
    for path in files:
        try:
            rel_dir = os.path.dirname(os.path.relpath(path, base_dir))
            subpath = os.path.join(artifact_path, rel_dir) if rel_dir else artifact_path
            mlflow.log_artifact(path, artifact_path=subpath)
            uploaded += 1
        except Exception as exc:
            logger.warning("[PrimusMLflow] failed to upload %s: %s", path, exc)
    return uploaded


# The summary reads ONE file per rank, from this run only. info.log and
# debug.log carry byte-identical [TRAIN] lines, so a "*.log" glob would count
# every step twice. info.*.log picks up loguru's rotated siblings: rotation
# MOVES content, so the siblings are disjoint and merging them cannot
# double-count.
_SUMMARY_LOG_PATTERNS: Sequence[str] = ("info.log", "info.*.log")

# Per-step series names, DERIVED from the summary names so the two cannot drift
# apart or collide. A shared key would make series and summary indistinguishable
# at read time, so a reader asking for a run's headline figure could get
# whichever step landed last.
_STEP_ITERATION_TIME_MS = series_name(PERF_ITERATION_TIME_MS)
_STEP_SAMPLES_PER_SEC_PER_GPU = series_name(PERF_SAMPLES_PER_SEC_PER_GPU)
_STEP_MAX_MEMORY_ALLOCATED_GB = series_name(PERF_MAX_MEMORY_ALLOCATED_GB)

# Byte offset of each summary log at train-loop entry, for the [TRAIN] lines.
# Keyed by (st_dev, st_ino), not by path -- see _sizes_of_logs.
_log_offsets: Dict[tuple, int] = {}

# Byte offset at patch-install time, which is EARLIER, for the one [PERF] line: the
# trainer emits it from AutoModelPretrainTrainer.train() BEFORE calling
# run_train_validation_loop, so searching from the loop-entry offset starts past it
# and the summary silently loses its TFLOP/s. Install time still bounds the read to
# this run, so a run with emit_model_tflops off reports no TFLOP/s rather than
# inheriting the previous run's.
_perf_offsets: Dict[tuple, int] = {}

# Wall clock when the patch installed; anchors the trace/report "this run only"
# filter. See _written_since_install.
_install_wall: float = 0.0


# Offsets serve the summary only. The uploaded logs are selected per line
# instead; see _trim_logs_to_this_run.
def _sizes_of_logs(
    exp_root: Optional[str], patterns: Sequence[str] = _SUMMARY_LOG_PATTERNS
) -> Dict[tuple, int]:
    """Current length of each log, keyed by ``(device, inode)``.

    By identity, not name, because the name does not survive the run: Primus's
    file sinks rotate at 10 MB (``add_file_sink``'s default) and loguru rotates
    by RENAMING the full file to ``info.<timestamp>.log``, opening a fresh
    ``info.log``. The inode follows the content across that rename.

    A file that appears later is absent here and reads from offset 0, which is
    correct: all of it belongs to this run.
    """
    sizes: Dict[tuple, int] = {}
    for path in _find_files(os.path.join(exp_root or "", "logs"), patterns):
        try:
            stat = os.stat(path)
            sizes[(stat.st_dev, stat.st_ino)] = stat.st_size
        except OSError as exc:
            logger.debug("[PrimusMLflow] could not size %s: %s", path, exc)
    return sizes


def _offset_for(path: str, offsets: Mapping[tuple, int]) -> int:
    """This run's start offset in ``path``, tolerating rotation.

    Two guards, both for the same failure: a stale offset that seeks past EOF
    reads nothing and publishes NO metrics at all, with no warning -- and it is
    the long runs, the ones worth measuring, that rotate. So the lookup is by
    inode (which survives loguru's rename) and the result is clamped to the
    file's current size (so a fresh post-rotation ``info.log``, which is shorter
    than its predecessor, is read from the start rather than skipped).
    """
    try:
        stat = os.stat(path)
    except OSError:
        return 0
    return max(0, min(offsets.get((stat.st_dev, stat.st_ino), 0), stat.st_size))


def _snapshot_perf_offsets(exp_root: Optional[str]) -> None:
    """Record log lengths at install time, for the [PERF] search. See _perf_offsets."""
    global _perf_offsets, _install_wall
    import time as _time

    _perf_offsets = _sizes_of_logs(exp_root)
    # Anchor for the "this run only" filter on traces and TraceLens reports.
    # Backdated a little: a file written in the same second this ran would
    # otherwise be ambiguous against a whole-second mtime.
    _install_wall = _time.time() - 2.0


def _written_since_install(files: Sequence[str]) -> list:
    """Keep only files written by THIS run.

    exp_root is reused between runs and the profiler overwrites
    ``rank{N}.pt.trace.json`` in place, so a run that ends before the profiler's
    active window completes finds the PREVIOUS run's trace sitting there and
    uploads it as its own. Logs avoid this with byte offsets; a trace is a blob,
    so mtime is what there is. Without an anchor, nothing is filtered.
    """
    if not _install_wall:
        return list(files)
    kept = []
    for path in files:
        try:
            if os.path.getmtime(path) >= _install_wall:
                kept.append(path)
        except OSError:
            continue
    return kept


def _snapshot_log_offsets(exp_root: Optional[str]) -> None:
    """Record log lengths at train-loop entry, so the summary skips earlier runs' [TRAIN] lines."""
    global _log_offsets
    _log_offsets = _sizes_of_logs(exp_root)


def _summarise_from_logs(
    log_files: Sequence[str],
    offsets: Optional[Mapping[tuple, int]] = None,
    perf_offsets: Optional[Mapping[tuple, int]] = None,
) -> Dict[str, float]:
    """Run summary derived from the training log after the run has finished.

    A log parse rather than a per-step hook: nothing here may add a sync to the
    step, and it reads the same source ``auto_benchmark`` parses, so the two
    cannot disagree. Inherits that parser's precision floor: a
    ``samples_per_sec_per_gpu`` logged at ``%.2f`` quantises to a relative error
    that grows as throughput falls, which bounds how tight a regression
    threshold on this number can be. Work it out for the run in hand.

    TFLOP/s per GPU is read from the ``[PERF]`` line the trainer emits
    (``primus_perf.emit_model_tflops``, on by default); this never emits one. With
    the option off, or no FLOPs formula, it reports none rather than a wrong one.
    """
    offsets = offsets or {}
    perf_offsets = perf_offsets or {}
    records: list = []
    tflops_per_sample: Optional[float] = None
    for path in log_files:
        try:
            file_records, _ = parse_log_file(path, _offset_for(path, offsets))
        except OSError as exc:
            logger.debug("[PrimusMLflow] could not read %s: %s", path, exc)
            continue
        records.extend(file_records)
        if tflops_per_sample is None:
            try:
                # The install-time offset, not the loop-entry one: the [PERF]
                # line is already written by the time the loop starts.
                tflops_per_sample = find_tflops_per_sample(path, _offset_for(path, perf_offsets))
            except OSError as exc:
                logger.debug("[PrimusMLflow] could not read %s for [PERF]: %s", path, exc)

    if not records:
        return {}

    stats = compute_averages(records, tflops_per_sample=tflops_per_sample)

    # The first record is reported on its own, not folded into the averages: the
    # optimizer state is not allocated yet, so it distorts step time and
    # *understates* peak memory -- the opposite of what a peak is for.
    summary: Dict[str, float] = {
        "perf/logged_steps": float(len(records)),
        "perf/warmup_iteration_time_ms": records[0]["step_time_s"] * 1000.0,
        "perf/warmup_memory_allocated_gb": records[0]["mem_gb"],
    }

    # Fewer windows than the shared warm-up skip: the warm-up metrics above are
    # still worth having, but there is no steady state to average. Say so with
    # summary_records=0 rather than publishing a number built on warm-up.
    if stats is None:
        summary["perf/summary_records"] = 0.0
        return _finite_only(summary)

    summary["perf/summary_records"] = float(stats["count"])
    summary[PERF_ITERATION_TIME_MS] = stats["step_time_ms"]
    summary[PERF_MAX_MEMORY_ALLOCATED_GB] = stats["mem_gb"]
    # Both are None when any post-warm-up window was non-finite or non-positive:
    # a stalled window is not silently dropped from the mean. Omit rather than
    # publish a hole.
    if stats["samples_gpu"] is not None:
        summary[PERF_SAMPLES_PER_SEC_PER_GPU] = stats["samples_gpu"]
    if stats["tflops_gpu"] is not None:
        summary[PERF_THROUGHPUT_TFLOPS_PER_GPU] = stats["tflops_gpu"]
    return _finite_only(summary)


def _finite_only(summary: Dict[str, float]) -> Dict[str, float]:
    """Drop non-finite metrics, naming them.

    MLflow rejects a whole batch containing one nan, so a single diverged window
    would cost every perf/* metric rather than the one it spoiled. The shared
    aggregates return None where they can, but the mean step time and the peak
    memory are straight arithmetic over the windows and carry nan through.

    Dropped rather than recomputed over the finite windows: which to exclude is
    ``compute_averages``' decision, and a second opinion here is how two
    publishers start disagreeing about one run.
    """
    bad = [key for key, value in summary.items() if not math.isfinite(value)]
    if not bad:
        return summary
    logger.warning(
        "[PrimusMLflow] omitting non-finite metric(s) from the run summary: %s; "
        "the run has at least one diverged or stalled window",
        ", ".join(sorted(bad)),
    )
    return {key: value for key, value in summary.items() if key not in set(bad)}


def _trace_dir(exp_root: Optional[str]) -> Optional[str]:
    """Where ``torch_profiler`` writes traces, asked of the profiler itself.

    Resolving the path here independently would mean two definitions of the same
    directory that drift apart the first time either changes.
    """
    try:
        from primus.backends.automodel.profiling import torch_profiler

        out_dir = torch_profiler.resolve_output_dir(
            options.string("primus_profiler.output_dir", "diffusion_profile"), exp_root
        )
    except Exception as exc:
        logger.debug("[PrimusMLflow] could not resolve the profiler output dir: %s", exc)
        return None
    tag = options.string("primus_profiler.tag", "run")
    return os.path.join(out_dir, tag)


def _upload_artifacts(exp_root: Optional[str]) -> None:
    """Attach logs, traces, TraceLens reports and the run summary to the run.

    Called after the train loop returns, so no upload can inflate a step time.

    Each step is independently guarded and the whole body is best-effort: a
    tracking server having a bad day must not fail a finished training run. The
    per-step guards are not re-wrapping what ``run_patches`` already catches --
    they keep a partial upload from discarding the parts that did succeed.
    """
    logs_dir = os.path.join(exp_root or "", "logs")
    max_bytes = options.integer(f"{_SECTION}.upload_max_bytes", _DEFAULT_UPLOAD_MAX_BYTES)
    ranks = _normalize_ranks(options.get(f"{_SECTION}.tracelens_ranks", None))

    # Work out what there is to send *before* importing MLflow, so a run with nothing
    # to upload -- and the unit tests, which have no MLflow -- never reach for it.
    # The summary takes one file per rank; the upload below takes "*.log" on purpose,
    # since every level is worth keeping and only the summary must not double-count.
    summary = (
        _summarise_from_logs(_find_files(logs_dir, _SUMMARY_LOG_PATTERNS), _log_offsets, _perf_offsets)
        if options.flag(f"{_SECTION}.summary", True)
        else {}
    )

    def capped(found: Sequence[str], kind: str, smallest_first: bool = True) -> list:
        kept, dropped = _cap_total_size(found, max_bytes, smallest_first)
        if dropped:
            logger.warning(
                "[PrimusMLflow] %s upload capped at %d bytes: %d file(s) omitted",
                kind,
                max_bytes,
                len(dropped),
            )
        return kept

    # Logs default ON, unlike traces and TraceLens reports: the log is where the
    # [TRAIN] lines, patch results and warnings live, and it is a few MB per rank
    # against hundreds for a trace. The size cap still applies.
    log_files: list = []
    log_base = logs_dir
    if options.flag(f"{_SECTION}.upload_logs", True):
        # Trim BEFORE capping, so the cap measures the bytes actually uploaded.
        # Capping first measures whatever an earlier run left in the same
        # workspace and can drop a small this-run slice that was never near the
        # limit. Largest first, because rank 0's log is the big one and the only
        # one worth having if the cap does bite.
        trimmed, log_base = _trim_logs_to_this_run(_find_files(logs_dir, ("*.log",)), logs_dir)
        log_files = capped(trimmed, "log", smallest_first=False)

    trace_dir = None
    trace_files: list = []
    if options.flag(f"{_SECTION}.upload_traces", False):
        trace_dir = _trace_dir(exp_root)
        found = _written_since_install(_find_files(trace_dir, _TRACE_PATTERNS))
        trace_files = capped(_filter_by_rank(found, ranks), "trace")

    want_tracelens = options.flag(f"{_SECTION}.upload_tracelens_report", False)
    if not (summary or log_files or trace_files or want_tracelens):
        return

    import mlflow

    if summary:
        try:
            mlflow.log_metrics(summary)
            # A TFLOP/s figure is meaningless without its basis: model and hardware
            # FLOPs differ by roughly a third under the activation checkpointing
            # these configs enable. Tagged only when a value was published.
            if PERF_THROUGHPUT_TFLOPS_PER_GPU in summary:
                mlflow.set_tag(TFLOPS_CONVENTION_TAG, TFLOPS_CONVENTION_MODEL)
            logger.info("[PrimusMLflow] logged run summary over %d steps", int(summary["perf/logged_steps"]))
        except Exception as exc:
            logger.warning("[PrimusMLflow] failed to log the run summary: %s", exc)

    try:
        if log_files:
            logger.info(
                "[PrimusMLflow] uploaded %d log file(s)", _upload_files(mlflow, log_files, log_base, "logs")
            )
    finally:
        # Unconditional on having uploaded anything: the cap can drop every
        # trimmed file, and the temp tree would then be orphaned. Guarded on the
        # path instead -- log_base is the originals' directory when trimming was
        # skipped or failed, and deleting that would take the run's logs with it.
        if log_base != logs_dir:
            import shutil

            shutil.rmtree(log_base, ignore_errors=True)

    if trace_files and trace_dir:
        logger.info(
            "[PrimusMLflow] uploaded %d trace file(s)",
            _upload_files(mlflow, trace_files, trace_dir, "traces"),
        )

    if want_tracelens:
        _upload_tracelens(mlflow, exp_root, ranks)


def _strip_trace_suffix(name: str) -> str:
    """Trace filename without its ``.pt.trace.json[.gz]`` tail."""
    for suffix in (".pt.trace.json.gz", ".pt.trace.json", ".json.gz", ".json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _tracelens_format() -> str:
    """``csv`` or ``xlsx``, defaulting to csv and falling back to it.

    xlsx goes through openpyxl, and TraceLens does not raise when it is
    missing -- it PROMPTS. A training job has no terminal, so the read hits EOF
    and report generation dies on every rank. CSV needs no optional dependency.
    """
    fmt = options.string(f"{_SECTION}.tracelens_output_format", "csv").strip().lower()
    if fmt not in ("xlsx", "csv"):
        logger.warning("[PrimusMLflow] unsupported tracelens_output_format %r; using csv", fmt)
        return "csv"
    if fmt == "xlsx":
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            logger.warning(
                "[PrimusMLflow] tracelens_output_format=xlsx needs openpyxl; writing CSV. "
                "Install openpyxl in the image for xlsx."
            )
            return "csv"
    return fmt


def _upload_tracelens(mlflow: Any, exp_root: Optional[str], ranks: Optional[Sequence[int]]) -> None:
    """Generate TraceLens reports for the selected ranks and upload them.

    TraceLens is an optional extra, not a Primus dependency, so a missing import
    is an expected outcome and not an error. Unlike the Megatron path this does
    not pip-install anything: a training job that reaches for the network at
    teardown is a job that hangs at teardown.
    """
    trace_dir = _trace_dir(exp_root)
    found = _written_since_install(_find_files(trace_dir, _TRACE_PATTERNS))
    traces = _filter_by_rank(found, ranks)
    if not traces:
        logger.info("[PrimusMLflow] no traces from this run to analyse; skipping TraceLens")
        return

    try:
        from TraceLens.Reporting import generate_perf_report_pytorch
    except ImportError:
        logger.warning(
            "[PrimusMLflow] upload_tracelens_report is on but TraceLens is not installed; "
            "skipping. Install it in the image rather than at run time."
        )
        return

    reports_dir = os.path.join(exp_root or ".", "tracelens_reports")
    os.makedirs(reports_dir, exist_ok=True)
    fmt = _tracelens_format()

    produced = []
    for trace in traces:
        name = _strip_trace_suffix(os.path.basename(trace))
        try:
            if fmt == "xlsx":
                out = os.path.join(reports_dir, f"{name}_analysis.xlsx")
                generate_perf_report_pytorch(trace, output_xlsx_path=out)
                produced.extend(_written_since_install([out] if os.path.exists(out) else []))
            else:
                out = os.path.join(reports_dir, name)
                os.makedirs(out, exist_ok=True)
                generate_perf_report_pytorch(trace, output_csvs_dir=out)
                produced.extend(_written_since_install(_find_files(out, ("*.csv",))))
        except Exception as exc:
            logger.warning("[PrimusMLflow] TraceLens failed on %s: %s", name, exc)

    # trace_checks.json sits beside the report and says what the analysis could
    # not see, e.g. "with_stack=False". A few KB; not worth leaving behind.
    extra = _written_since_install(_find_files(reports_dir, ("*.json",)))
    produced.extend(f for f in extra if f not in produced)

    kept, dropped = _cap_total_size(
        produced, options.integer(f"{_SECTION}.upload_max_bytes", _DEFAULT_UPLOAD_MAX_BYTES)
    )
    if dropped:
        logger.warning("[PrimusMLflow] TraceLens upload capped: %d file(s) omitted", len(dropped))
    if kept:
        logger.info(
            "[PrimusMLflow] uploaded %d TraceLens report file(s)",
            _upload_files(mlflow, kept, reports_dir, "trace_analysis"),
        )


def install(exp_root: Optional[str] = None) -> bool:
    """Wrap the diffusion train loop so the run is tracked end to end.

    ``exp_root`` is the experiment directory; logs and traces are found relative
    to it at teardown. Idempotent: a second call with the wrapper already in
    place is a no-op, so two jobs in one process do not nest wrappers.
    """
    global _exp_root
    from nemo_automodel.recipes.diffusion.train import TrainDiffusionRecipe

    _exp_root = exp_root
    # Before the trainer emits its [PERF] line, which it does ahead of the loop.
    _snapshot_perf_offsets(_exp_root)
    if getattr(TrainDiffusionRecipe, _INSTALLED_FLAG, False):
        return True

    original = TrainDiffusionRecipe.run_train_validation_loop

    def patched_loop(self: Any) -> Any:
        run = None
        # Before anything writes to the log: everything already in it belongs to
        # an earlier run and must not reach this run's summary.
        _snapshot_log_offsets(_exp_root)
        try:
            run = _start_run(self)
        except Exception as exc:
            # Tracking is observability. It does not get to end a training run.
            logger.warning("[PrimusMLflow] setup failed, continuing untracked: %s", exc)
            # config.build() may already have started the run before whatever
            # failed next. Leaving it open means MLflow's atexit closes it
            # FINISHED -- an empty run claiming success, which is worse evidence
            # than no run at all.
            _finish_run("FAILED")
            return original(self)

        if run is None:
            return original(self)

        # Only after a run exists: capture with nowhere to send is pure cost.
        _start_per_step(getattr(getattr(run, "info", None), "run_id", None))

        try:
            result = original(self)
        except BaseException:
            # FAILED covers the excepthook's blind spots: an exception caught by a
            # caller never reaches sys.excepthook, and KeyboardInterrupt would land
            # as FINISHED. Artifacts upload here too, which is mostly about the
            # logs -- a crash before the profiler's active window completes leaves
            # no trace from this run, and the mtime filter correctly declines to
            # publish the previous run's in its place.
            _finalize(_exp_root, "FAILED")
            raise
        _finalize(_exp_root, "FINISHED")
        return result

    TrainDiffusionRecipe.run_train_validation_loop = patched_loop
    setattr(TrainDiffusionRecipe, _INSTALLED_FLAG, True)
    return True


# ---------------------------------------------------------------------------
# Per-step metrics, default off.
#
# The cost is blocking I/O, not a GPU sync -- the recipe already calls .item()
# every log window for its [TRAIN] line. The hazard is that mlflow.log_metrics is
# an HTTPS POST to another region, and any blocking call on rank 0 holds every
# other rank at the next collective. So: capture host-side values, queue them,
# let a daemon thread do the network. Nothing in the training loop ever waits.
_per_step_queue: Any = None
_per_step_thread: Any = None
_PER_STEP_STOP = object()


def _per_step_worker(queue_obj: Any, run_id: str) -> None:
    """Drain the queue onto the tracking server. Runs off the training thread.

    Takes an explicit ``run_id`` and uses ``MlflowClient``, not the fluent
    ``mlflow.log_metrics``: ``mlflow._active_run_stack`` is a
    ``ThreadLocalVariable``, so the run started on the training thread is
    invisible here and ``mlflow.active_run()`` returns None. Doing it the fluent
    way dropped every metric silently -- the run still finished FINISHED with its
    summary attached, and the per-step series simply never appeared.
    """
    import time

    # A bad tracking URI or credential raises here, at client construction.
    # Drain and discard rather than exit: the producer side stays non-blocking,
    # teardown's sentinel is still consumed, and the cause reaches the log.
    try:
        from mlflow.entities import Metric
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
    except Exception as exc:
        logger.warning(
            "[PrimusMLflow] per-step flusher could not reach the tracking server, "
            "dropping per-step metrics and heartbeats: %s",
            exc,
        )
        while True:
            if queue_obj.get() is _PER_STEP_STOP:
                queue_obj.task_done()
                return
            queue_obj.task_done()

    while True:
        item = queue_obj.get()
        step = None
        try:
            if item is _PER_STEP_STOP:
                return
            metrics, step = item
            stamp = int(time.time() * 1000)
            client.log_batch(run_id, metrics=[Metric(k, v, stamp, step) for k, v in metrics.items()])
        except Exception as exc:  # pragma: no cover - telemetry must not kill a run
            logger.debug("[PrimusMLflow] per-step flush failed at step %s: %s", step, exc)
        finally:
            queue_obj.task_done()


def _enqueue_per_step(metrics: Dict[str, float], step: int) -> None:
    if _per_step_queue is None:
        return
    try:
        _per_step_queue.put_nowait((metrics, step))
    except Exception:  # pragma: no cover - a full queue drops telemetry, not the run
        logger.debug("[PrimusMLflow] per-step queue full; dropped step %s", step)


class _TrainLineHandler(logging.Handler):
    """Mirror the recipe's own [TRAIN] line to MLflow as it is emitted.

    Hooking the log record reaches loss, lr and grad_norm, which live in a local
    dict the recipe never exposes; patching its metric helpers would reach only
    throughput and memory. By the time the record exists every value is already a
    Python float -- the recipe called ``.item()`` for its own line -- so there is
    no tensor to synchronise. Rank filtering is free: the recipe emits this under
    ``is_main``, so only rank 0 produces one.
    """

    def emit(self, record: Any) -> None:
        try:
            # Reject on the UNFORMATTED template first. getMessage() runs
            # %-formatting, and this handler sees every record in the process --
            # thousands of inductor and dynamo ones during torch.compile, so
            # formatting them all is a measurable cost on the warmup step. The
            # marker is in the format string itself, so this check needs none.
            if "[TRAIN]" not in str(record.msg):
                return
            message = record.getMessage()
            if "[TRAIN]" not in message:  # formatted-in marker, be strict
                return
            # Same parser the summary uses, so the live series and the run
            # summary cannot disagree about what a line said.
            found = parse_line(message)
            if found is None:
                return
            # Recorded whatever per_step says: it is what lets the heartbeat tell
            # "alive but wedged" from "alive and training". A timer cannot -- a
            # daemon thread ticks on happily while training deadlocks.
            global _previous_step_seen, _previous_step_wall
            import time as _time

            _previous_step_seen = found["step"]
            _previous_step_wall = _time.time()
            if not options.flag(f"{_SECTION}.per_step", False):
                return
            # EVERY field goes through the finite filter, lr and step time
            # included: the log pattern admits nan/inf for all of them, and one
            # non-finite value makes MLflow reject the whole batch -- losing the
            # good fields of exactly the diverged run worth looking at.
            metrics = {}
            for key, field in (
                ("train/lr", "lr"),
                (_STEP_ITERATION_TIME_MS, "step_time_ms"),
                ("train/loss", "loss"),
                ("train/avg_loss", "avg_loss"),
                ("train/grad_norm", "grad_norm"),
                (_STEP_SAMPLES_PER_SEC_PER_GPU, "samples_gpu"),
                (_STEP_MAX_MEMORY_ALLOCATED_GB, "mem_gb"),
            ):
                value = found[field]
                if value is not None and math.isfinite(value):
                    metrics[key] = value
            if not metrics:
                return
            _enqueue_per_step(metrics, found["step"])
        except Exception:  # pragma: no cover
            # A logging handler that raises breaks logging itself, which would
            # take the training run's own output with it. Telemetry is never
            # worth that.
            pass


_train_line_handler: Optional[logging.Handler] = None

# Previous training step observed, and when. Read by the heartbeat.
_previous_step_seen: int = -1
_previous_step_wall: float = 0.0
_heartbeat_thread: Any = None
_heartbeat_stop: Any = None
_DEFAULT_HEARTBEAT_SECONDS = 60.0


def _install_train_line_handler() -> None:
    """Attach the live monitor to the root logger. Idempotent."""
    global _train_line_handler

    if _train_line_handler is not None:
        return
    handler = _TrainLineHandler()
    handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(handler)
    _train_line_handler = handler


def _remove_train_line_handler() -> None:
    global _train_line_handler

    if _train_line_handler is None:
        return
    try:
        logging.getLogger().removeHandler(_train_line_handler)
    except Exception:  # pragma: no cover
        pass
    _train_line_handler = None


def _heartbeat_loop(stop_event: Any, interval: float, started: float) -> None:
    """Emit liveness independently of the training loop.

    A wedged run never exits, so no status handler reports it. Here
    ``heartbeat_unixtime`` advances while ``previous_step`` stands still, and a
    hard kill stops both. ``seconds_since_previous_step`` is that signal as one
    number: on a wedged run the other two share an x-coordinate and collapse to a
    point on MLflow's step axis, so the climb only shows on the time axis. Before
    the first [TRAIN] line it measures from ``started``, so a long compile reads
    as elapsed time rather than from an unset timestamp.
    """
    import time

    while not stop_event.wait(interval):
        now = time.time()
        _enqueue_per_step(
            {
                "primus/heartbeat_unixtime": now,
                "primus/previous_step": float(_previous_step_seen),
                "primus/seconds_since_previous_step": now - (_previous_step_wall or started),
            },
            max(_previous_step_seen, 0),
        )


def _start_heartbeat() -> None:
    """Timer-based liveness, armed on every tracked run.

    Not conditional on ``per_step``: that stream stops identically whether the
    process was hard-killed or is wedged on a collective, and only a timer off the
    training thread tells those apart -- a wedged run never exits, so nothing else
    reports it while it holds its GPUs. At the 60s default this is a rounding
    error on an already-async path; ``heartbeat_seconds: 0`` turns it off.
    """
    global _heartbeat_thread, _heartbeat_stop

    interval = float(options.get(f"{_SECTION}.heartbeat_seconds", _DEFAULT_HEARTBEAT_SECONDS) or 0)
    if interval <= 0:
        return
    import threading
    import time

    _heartbeat_stop = threading.Event()
    _heartbeat_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(_heartbeat_stop, interval, time.time()),
        name="primus-mlflow-heartbeat",
        daemon=True,
    )
    _heartbeat_thread.start()
    logger.info("[PrimusMLflow] heartbeat every %.0fs", interval)


def _stop_heartbeat() -> None:
    global _heartbeat_thread, _heartbeat_stop

    if _heartbeat_stop is not None:
        _heartbeat_stop.set()
    if _heartbeat_thread is not None:
        _heartbeat_thread.join(timeout=5)
    _heartbeat_thread = None
    _heartbeat_stop = None


def _start_per_step(run_id: Optional[str]) -> None:
    """Arm the metric queue, its flusher and the liveness signals.

    Armed when EITHER per_step or the heartbeat wants it, not per_step alone:
    liveness is wanted on every tracked run and rides the same queue. With both
    off nothing would consume the queue, yet the log handler would still test
    every record in the process -- so in that case arm nothing at all.

    ``run_id`` is read on the training thread and handed to the worker, because
    the worker cannot discover it for itself (see ``_per_step_worker``).
    """
    global _per_step_queue, _per_step_thread, _previous_step_seen, _previous_step_wall

    # Per run, not per process: two jobs in one process must not share a
    # previous-step timestamp.
    _previous_step_seen = -1
    _previous_step_wall = 0.0

    try:
        # Inside the try: options.flag raises on a non-boolean, and a config
        # typo like `per_step: enabled` must not reach the training loop.
        # Tracking never ends a run.
        per_step = options.flag(f"{_SECTION}.per_step", False)
        heartbeat = float(options.get(f"{_SECTION}.heartbeat_seconds", _DEFAULT_HEARTBEAT_SECONDS) or 0)
        if not per_step and heartbeat <= 0:
            logger.debug("[PrimusMLflow] per-step and heartbeat both off; nothing armed")
            return
        if not run_id:
            logger.warning("[PrimusMLflow] per-step requested but no run id; continuing without it")
            return

        import queue as _queue
        import threading

        # Bounded: if the server stalls, telemetry is dropped rather than
        # allowed to grow without limit behind a training loop that cannot wait.
        _per_step_queue = _queue.Queue(maxsize=1024)
        _per_step_thread = threading.Thread(
            target=_per_step_worker,
            args=(_per_step_queue, run_id),
            name="primus-mlflow-perstep",
            daemon=True,
        )
        _per_step_thread.start()
        _install_train_line_handler()
        if per_step:
            logger.info(
                "[PrimusMLflow] per-step metrics on, flushed asynchronously at "
                "step_scheduler.log_remote_every_steps"
            )
        # Armed even with per_step off: the per-step stream cannot tell a wedged
        # run from a dead one, because both present as a stream that stopped.
        _start_heartbeat()
    except Exception as exc:
        logger.warning("[PrimusMLflow] per-step setup failed, continuing without it: %s", exc)
        # Drop the thread too, not just the queue: _stop_per_step returns early
        # on a None queue, so clearing one and not the other abandons a live
        # flusher that is never signalled and never joined.
        _stop_per_step(timeout=5.0)
        _per_step_queue = None
        _per_step_thread = None


def _stop_per_step(timeout: float = 30.0) -> None:
    """Drain and stop the flusher before the run ends.

    Outside the timed region, and bounded: a tracking server that has stopped
    answering must not hold a finished training job open.
    """
    global _per_step_queue, _per_step_thread

    _stop_heartbeat()
    _remove_train_line_handler()
    if _per_step_queue is None:
        return
    try:
        # Blocking, unlike the metric path: a full queue is exactly the stalled
        # -server case this teardown exists for, and dropping the sentinel there
        # abandons the flusher with a queue's worth of points still unsent.
        try:
            _per_step_queue.put(_PER_STEP_STOP, timeout=timeout)
        except Exception:
            logger.warning("[PrimusMLflow] per-step queue would not accept the stop sentinel")
        if _per_step_thread is not None:
            _per_step_thread.join(timeout=timeout)
            if _per_step_thread.is_alive():
                logger.warning(
                    "[PrimusMLflow] per-step flusher still busy after %.0fs; abandoning it", timeout
                )
        else:
            logger.debug("[PrimusMLflow] per-step flusher was never started")
    except Exception as exc:  # pragma: no cover
        logger.debug("[PrimusMLflow] per-step shutdown: %s", exc)
    finally:
        _per_step_queue = None
        _per_step_thread = None


def _finalize(exp_root: Optional[str], status: str) -> None:
    """Upload artifacts, then end the run with ``status``.

    Order matters: ``mlflow.log_artifact`` needs an active run, so uploading
    after ``end_run`` would silently attach nothing. The per-step flusher is
    drained first for the same reason.
    """
    _stop_per_step()
    try:
        _upload_artifacts(exp_root)
    except Exception as exc:
        logger.warning("[PrimusMLflow] artifact upload failed: %s", exc)
    _finish_run(status)


def _enabled(ctx: PatchContext) -> bool:
    return options.flag(f"{_SECTION}.enable", False)


@register_patch(
    "automodel.mlflow",
    backend="automodel",
    phase="before_train",
    description="Track the diffusion run in MLflow (primus_mlflow.enable)",
    condition=_enabled,
    # AFTER deferred_host_sync (60), and load-bearing: this wraps
    # run_train_validation_loop in a closure over `original`, and
    # deferred_host_sync REWRITES that method's source -- a rebuilt method cannot
    # see enclosing variables. Wrapping first makes the rewrite fail silently, so
    # the loop's host syncs stop being deferred and every tracked run pays for
    # them. torch_profiler (90) wraps outside both.
    priority=70,
)
def apply(ctx: PatchContext) -> None:
    install(exp_root=getattr(ctx.extra.get("primus_config"), "exp_root_path", None))
