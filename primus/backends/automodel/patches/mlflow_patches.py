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
adds the four things upstream has no opinion about:

* **Provenance** -- argv, Primus's commit and submodule pins, the repos beside
  it, the ROCm and RCCL versions actually linked, the filtered environment.
  Upstream logs the recipe config; it does not know what a training image is.
* **What actually installed** -- applied and failed patch ids. A gate set true
  whose patch then raised still reads true in the config, so the two are
  recorded separately.
* **A KILLED handler** -- ``MLflowConfig.build`` gives a FAILED excepthook, but
  the SIGTERM path is wired per-recipe and diffusion has none. It also says WHY,
  since a peer rank's crash and a cancellation arrive alike.
* **A ``perf/*`` run summary** -- mean step time, harmonic-mean samples/s/GPU
  and peak memory, parsed from the run's own log after the loop returns, so it
  costs the run nothing and cannot perturb what it measures.
* **End-of-run artifacts** -- the per-rank logs, the profiler traces and
  TraceLens reports built from them, uploaded from ``_finalize`` after the loop
  returns, so no upload can inflate a step time. Logs default on; traces and
  TraceLens cost real storage and are opt-in.

**Uploaded logs are redacted, which is a different gate from the param one.**
``_publishable`` screens params; nothing screens a file's CONTENTS.
``log_dict_aligned`` writes the whole resolved config after ``${VAR}``
substitution, so a ``tracking_uri: ${MLFLOW_TRACKING_URI}`` reaches the log with
the token in it. ``_copy_lines_since`` therefore passes every copied line
through ``redact_secrets``. A backstop, not a guarantee -- see
``primus/core/utils/log_redact.py``, which also says why it is separate from the
param-side ``secret_filter``.

Gated on ``primus_mlflow.enable``, false by default: a Primus run must not
start contacting a tracking server because this module exists. The gate is the
patch ``condition`` rather than an early return, so a disabled run reads as
"skipped" rather than "✓ Applied", which would claim a run was tracked when
nothing was. The gate on with no ``mlflow:`` block raises ``MLflowConfigError``
rather than falling back to untracked -- the same claim from the other
direction, since only the two ``*_mlflow`` module configs of twelve extend
``mlflow.yaml``.

**Why the loop is wrapped rather than split across two phases.**
``after_train`` does fire -- ``_run_trainer_lifecycle`` dispatches it for every
backend -- but only after ``trainer.train()`` RETURNS, so a teardown patch
there runs on exactly the runs that did not need it and is skipped on every
crash, OOM and cancellation, which are the runs whose status has to be right.
Wrapping ``run_train_validation_loop`` puts teardown on the exception path too.
``torch_profiler_patches`` wraps the same method for the same reason.

**Two config blocks, deliberately.** ``mlflow:`` is AutoModel-native, consumed
by ``RecipeConfig.mlflow``; it must reach AutoModel, so it is *not* a
``primus_`` section and may hold only ``MLflowConfig`` fields -- an unknown key
there is a ``TypeError`` at config build. ``primus_mlflow:`` holds what
AutoModel has no concept of (the gate, the summary policy, the environment
allow-list) and is stripped before AutoModel sees it.
"""

from __future__ import annotations

import ast
import datetime
import glob
import logging
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from importlib import metadata
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from primus.backends.automodel import options
from primus.backends.automodel.profiling.torch_profiler import LOOP_WRAPPED_FLAG
from primus.core.patches import PatchContext, patch_results, register_patch
from primus.core.utils.git_metadata import collect_git_metadata
from primus.core.utils.log_redact import redact_secrets
from primus.core.utils.secret_filter import looks_like_secret
from primus.tools.metrics.automodel_log import (
    compute_averages,
    find_tflops_per_sample,
    parse_log_file,
)
from primus.tools.metrics.schema import (
    PERF_THROUGHPUT_TFLOPS_PER_GPU,
    TFLOPS_CONVENTION_MODEL,
    TFLOPS_CONVENTION_TAG,
    canonical_metrics,
)

logger = logging.getLogger(__name__)

_SECTION = "primus_mlflow"
_INSTALLED_FLAG = "_primus_mlflow_installed"


class MLflowConfigError(RuntimeError):
    """The recipe asked to be tracked with a config that cannot track it.

    Its own type because ``patched_loop`` swallows everything else
    ``_start_run`` raises -- tracking is observability and does not end a
    training run -- but that rule is about a server being down or a network
    being slow, which are transient. This is deterministic, fails identically
    on every launch, and "continuing untracked" is the outcome the caller asked
    not to have.

    Raised at loop entry, the first point that can stop the job rather than the
    earliest the problem is visible (see ``apply``). No training step runs, but
    ``recipe.setup()`` has already cost its time.
    """


# Experiment directory of the latest install(); logs and traces are found relative
# to it at teardown. Module-level for the same reason torch_profiler keeps one: the
# wrapper closes over the function, not the patch context, which is gone by then.
_exp_root: Optional[str] = None

# Whether a tracked job is between its setup and its teardown. This is the
# per-JOB boundary, and the three candidates that are not:
#
#   the wrapper flag  -- per PROCESS, set once and never cleared.
#   exp_root          -- backwards for the marker clear. The marker directory
#                        is exp_root/logs/.primus_mlflow_failed/<run id>, so
#                        two jobs SHARE it exactly when they share an exp_root
#                        -- which is when an exp_root key says "skip". When
#                        exp_root differs the directories are already disjoint
#                        and the clear was never needed.
#   TORCHELASTIC_RUN_ID -- the literal string "none" under primus-cli.
#
# install() runs twice per job (before_train is dispatched twice) and both land
# before the loop; patched_loop clears this on the way out, whatever the
# outcome. So "not in progress" means a job that has not set up yet.
_job_in_progress: bool = False
# The SIGTERM handler this patch displaced, restored when the run ends.
_previous_sigterm: Any = None
# Where the previous job ended, or process start before any job has. Used to
# tell a marker written by a peer in THIS job from one left by an earlier job
# or an earlier process -- see _clear_peer_failure_markers.
#
# Process start is the right FIRST value and the wrong only value: two jobs in
# one process share a process start, so anchoring on it alone would let job
# 1's markers survive into job 2, which is the case the clear exists for.
# patched_loop's finally moves it as each job ends.
_job_boundary: float = time.time()

options.declare(
    _SECTION,
    "enable",
    # No "env_allowlist": collect_env_params' `exact` REPLACES the base list rather
    # than extending it, so exposing it would let a config silently drop provenance
    # or widen what ships to a tracking server. _extra can only ever add.
    "env_allowlist_extra",
    "summary",
    "logged_model_name",
    "upload_logs",
    "upload_traces",
    "upload_tracelens_report",
    "upload_ranks",
    "tracelens_output_format",
    "upload_max_bytes",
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
    # SUITE_GPU / _ROCM / _FRAMEWORK / _IMAGE_DIGEST / _SUBMODULE_PINS and the
    # rest of the record tools/auto_benchmark builds. Present only on runs it
    # launched; absent elsewhere, which is the correct answer there.
    "SUITE_",
)

# The allow-list above is the control. Values that survive it still go through
# the shared backstop in primus/core/utils/secret_filter.py, which drops an
# allowed name whose value looks like a credential. It drops the WHOLE value --
# it never rewrites one -- so an allowed name whose value is a path with one
# opaque component loses the path as well.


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
    # A bare string is one name, not a sequence of characters. YAML makes the
    # mistake easy -- `env_allowlist_extra: MY_VAR` without the list dashes is
    # valid YAML and gives a str -- and list() on it yields ['M','Y','_',...],
    # so the variable is silently never logged. Coerced rather than rejected,
    # because the intent is unambiguous.
    if isinstance(extra_names, str):
        extra_names = [extra_names]
    exact = list(_DEFAULT_ENV_EXACT if exact is None else exact) + list(extra_names or [])
    prefixes = list(_DEFAULT_ENV_PREFIXES if prefixes is None else prefixes)

    out: Dict[str, str] = {}
    for name, value in environ.items():
        if not _allowed(name, exact, prefixes):
            continue
        text = str(value)
        if looks_like_secret(name, text):
            # WARNING for the same reason _publishable warns: these drops
            # happen BEFORE the gate sees them, so they can never reach that
            # warning, and at debug a vanished SUITE_SUBMODULE_PINS or
            # PRIMUS_TOKENIZED_DATA_PATH leaves no operator-visible trace at
            # all. An absent param reads as "the run did not have one".
            logger.warning("[PrimusMLflow] not publishing env__%s: matched the secret backstop", name)
            continue
        out[f"env__{name}"] = text
    return out


def _derive_precision(recipe: Any) -> Dict[str, str]:
    """What precision this run actually used, from the resolved feature gates.

    Not from the filename (not logged, and overridable), the experiment path (a
    convention, so an FP8 run without the override lands in bf16), or
    ``compute_dtype`` -- Turbo swaps nn.Linear internals while the surrounding
    compute stays bf16, so all three dtype fields are identical across a
    BF16/FP8 pair.

    Most-aggressive first: a run with mxfp4 and fp8 both on is doing mxfp4.

    The two Transformer-Engine-versus-Turbo pairs resolve by different rules:

    * **Within mxfp4**, the quantization selector decides -- ``te_mxfp4_linear``
      registers precedence 30 against ``_fp4_common``'s 20 -- so the detail
      names the backend that actually installed. No shipped config turns mxfp4
      on, so the derivation and entity key are unit-tested while the kernels
      reporting through them have never run end to end.
    * **Within fp8**, nothing decides, because the combination is not meant to
      exist: ``fp8_linear.py`` says to leave ``model.transformer_engine_fp8``
      off with the swap, ``_common.py`` warns when both are set, and no shipped
      config sets both. Reading the Turbo gate first is a tie-break for a
      deterministic label, not a claim about which kernel wins.

    **Every low-precision gate has to be read here, including the ones that are
    not Primus's.** An unknown gate falls through to ``compute_dtype``, which
    is bfloat16 on every low-precision run -- so the output is not "unknown"
    but a confident, wrong "bf16". ``model.transformer_engine_fp8`` is
    AutoModel's own and spelled under ``model.`` rather than ``primus_*``, so
    it does not look like a gate.

    Wrong here is wrong three times: the ``precision`` params, the ``precision``
    TAG the UI filters on, and the logged-model entity keyed from this result,
    which would then claim a precision no run of it used.
    """
    # ASK the registry rather than re-deriving its order. Every low-precision
    # linear swap registers itself with a precedence and active_backend()
    # answers which one wins -- so a backend added later, or a precedence
    # changed later, is reflected here without this function being edited.
    # Hand-ordering it meant a fourth backend registered above 30 would fall
    # through to the compute_dtype branch and publish a confident, wrong
    # "bf16", which is the failure this function's own docstring warns about.
    backend = None
    try:
        from primus.backends.automodel.quantization import _common

        backend = _common.active_backend()
    except Exception as exc:
        # WARNING, not debug, and the level is the point. The predicates
        # active_backend() calls are options.flag, which RAISES on a
        # non-boolean -- so `primus_turbo.fp8_linear: maybe` lands here, leaves
        # backend as None, falls through to compute_dtype and publishes a
        # confident "bf16" for an FP8 config. At debug that is invisible, which
        # is the failure this whole function is written against. Matches the
        # unknown-backend branch below.
        logger.warning(
            "[PrimusMLflow] could not read the quantization registry (%s); the precision "
            "below is derived without it and may be wrong",
            exc,
        )

    # Read the way the quantizer reads them -- options.string strips, .upper()
    # normalises -- because fp8_linear.py validates against upper-case names,
    # so MX_BLOCKWISE is a working config that trained as MXFP8 and published
    # as fp8. Compared in upper, PUBLISHED in lower, so `tensorwise` and
    # `TENSORWISE` do not become two param values for one run.
    granularity = options.string("primus_turbo.fp8_linear_granularity", "").upper() or None
    fmt = options.string("primus_turbo.fp8_linear_format", "").upper() or None
    # AutoModel's own FP8, wired by the TE recipes. NOT in the registry -- it is
    # a model-level flag, not a linear swap -- so it stays a hand-written
    # branch, checked only after the registry has had its say.
    te_fp8 = bool(_cfg_get(recipe, "model.transformer_engine_fp8"))
    te_fp8_recipe = _cfg_get(recipe, "model.transformer_engine_fp8_recipe")

    # Compared against string literals rather than the modules' BACKEND_NAME
    # constants, because importing them pulls torch and Transformer Engine in
    # eagerly and this runs on every tracked run. The coupling is real, so it
    # is greppable: the three constants are te_mxfp4_linear.BACKEND_NAME,
    # _fp4_common.BACKEND_NAME and fp8_linear.BACKEND_NAME. A rename lands in
    # the warn branch below rather than silently mislabelling.
    name = backend.name if backend is not None else None
    if name == "te_mxfp4":
        precision, detail = "mxfp4", "mxfp4/transformer_engine"
    elif name == "turbo_mxfp4":
        precision, detail = "mxfp4", "mxfp4/turbo"
    elif name == "turbo_fp8":
        precision = "mxfp8" if granularity == "MX_BLOCKWISE" else "fp8"
        detail = "/".join(str(x).lower() for x in (precision, granularity, fmt) if x)
    elif name is not None:
        # Registered, requested, and not one this function knows. Reporting the
        # name beats reporting compute_dtype: "a precision we cannot label" is
        # recoverable by whoever reads it, "bf16" is not.
        precision, detail = name, name
        logger.warning(
            "[PrimusMLflow] quantization backend %r has no precision label here; "
            "publishing its name. Add a branch to _derive_precision.",
            name,
        )
    elif te_fp8:
        precision = "fp8"
        detail = "/".join(str(x).lower() for x in ("fp8", "transformer_engine", te_fp8_recipe) if x)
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
    ``strip_primus_keys`` removed every ``primus_*`` section -- so without this
    an FP8 run and a BF16 run log identical inputs, and a stale config running
    with every fusion off still looks like a real number. ``primus__`` matches
    the ``env__``/``pkg__`` convention and cannot collide with AutoModel's
    flattened keys.

    Primus's own settings, not the environment, so the allow-list does not
    apply; a token in a ``primus_*`` section is caught at the publish gate
    instead (see ``_publishable``). Returns raw values.

    These are the gates as CONFIGURED -- what actually installed is
    ``_patch_result_params``.
    """
    params: Dict[str, str] = {}
    try:
        sections = options.sections()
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


def _patch_result_params() -> Dict[str, str]:
    """Which patches actually installed, and which raised.

    Separate from the gate settings, which answer a different question and can
    disagree: a gate set true whose patch RAISED still reads true in
    ``_primus_section_params``, since ``run_patches`` logs the failure and the
    run carries on. ``deferred_host_sync`` is the live example, failing exactly
    that way when something wraps the loop before it.
    """
    params: Dict[str, str] = {}
    try:
        # This backend's phases only. patch_results() is process-wide and is
        # not reset between jobs by anything on this path -- a harness that
        # runs several can call reset_patch_results(), but nothing here does --
        # so a process that ran a Megatron module before this one still
        # holds its entries -- and publishing those would attribute another
        # job's patches to this run, the precise confusion these params exist
        # to prevent.
        for scope, outcome in sorted(patch_results().items()):
            if not scope.startswith("automodel/"):
                continue
            for kind in ("applied", "failed"):
                ids = outcome.get(kind) or []
                # "none" rather than omitting the key: an absent param reads as
                # "not recorded", and for failures that is the opposite of what
                # an empty list means.
                params[f"patches__{scope.replace('/', '__')}__{kind}"] = ",".join(ids) or "none"
    except Exception as exc:  # pragma: no cover
        logger.debug("[PrimusMLflow] could not collect patch results: %s", exc)
    return params


def _provenance_params() -> Dict[str, str]:
    """What it would take to reconstruct this run, as params.

    The question this answers is "a number here is disputed six weeks later --
    can the run be rebuilt?", which needs the code (commit and submodule pins),
    the stack (ROCm, RCCL, torch, AutoModel, Turbo) and the invocation.

    Best-effort by construction: a missing optional package must not stop a
    training run from being tracked, so every probe is independently guarded.
    """
    params: Dict[str, str] = {}

    def _record(key: str, fn: Any) -> None:
        """Run one probe and keep its answer, if it has one.

        A probe that RAISES is logged, because an absent param otherwise means
        two different things -- the field does not apply here, or the probe is
        broken -- and only one of them is worth anyone's time. Debug rather
        than warning: on an image without a given toolchain these are expected
        and routine.
        """
        try:
            value = fn()
        except Exception as exc:
            logger.debug("[PrimusMLflow] probe for %s failed: %s", key, exc)
            return
        if not value:
            return
        params[key] = str(value)

    def _version(pkg: str) -> Any:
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

    # ROCm and RCCL from the loaded torch rather than from the environment:
    # ROCM_VERSION describes the image, torch.version.hip describes what this
    # process actually linked against, and a rebuilt wheel makes them differ.
    def _hip_version() -> str:
        import torch

        return getattr(torch.version, "hip", "") or ""

    _record("stack__hip", _hip_version)

    def _rocm_version() -> str:
        # The image's own record, rather than ROCM_VERSION from the environment:
        # a stale exported value is worse than none, because it reads as
        # authoritative.
        #
        # Two layouts, because our images use both. The newer ones ship ROCm as
        # a Python wheel and have no /opt/rocm at all, so the file that older
        # images keep at /opt/rocm/.info/version simply does not exist there --
        # checking only the path reports nothing on exactly the images we run.
        try:
            return _version("rocm")
        except Exception as exc:
            logger.debug("[PrimusMLflow] no rocm wheel, falling back to /opt/rocm: %s", exc)
        for path in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
            try:
                with open(path, encoding="utf-8") as handle:
                    text = handle.read().strip()
            except OSError:
                continue
            if text:
                return text
        return ""

    _record("stack__rocm", _rocm_version)

    def _rccl_version() -> str:
        import torch

        # Same call for NCCL and RCCL -- the ROCm build reports the RCCL
        # version through it. Returns a tuple like (2, 20, 5).
        parts = torch.cuda.nccl.version()
        return ".".join(str(p) for p in parts)

    _record("stack__rccl", _rccl_version)

    # The invocation. Without it a reconstruction guesses at overrides, which is
    # exactly where a disputed run differs from the config on disk.
    _record("run__argv", lambda: " ".join(sys.argv))

    # Code identity: Primus's own commit/branch/dirty flag and every submodule
    # pin, plus the repos checked out beside it -- Primus-Turbo above all, whose
    # commit is what says whether a given optimization was actually in the
    # build. The collector's own default does that sweep, and it is the right
    # default: tools/auto_benchmark and the Megatron path both rely on it, and a
    # fourth provenance format is what makes a disputed regression
    # unreconstructible.
    #
    # Returned raw and screened at the publish gate, like every other source
    # here -- see _publishable. This matters for git metadata specifically: a
    # remote is the one provenance field that routinely carries a credential,
    # since an https remote cloned with a token embeds it, so these values must
    # not be published without passing the gate.
    try:
        for key, value in collect_git_metadata().items():
            if not value:
                continue
            params[key.replace("/", "__")] = str(value)
    except Exception as exc:  # pragma: no cover
        logger.debug("[PrimusMLflow] could not collect git metadata: %s", exc)

    return params


def _cfg_get(recipe: Any, key: str) -> Any:
    """One resolved config value, or None when the recipe cannot answer.

    A raise is logged rather than swallowed: None otherwise reads as "the
    config does not set this", which is what callers act on, and a recipe whose
    cfg is broken would look identical to one that simply left the key out.
    """
    try:
        return recipe.cfg.get(key, None)
    except Exception as exc:
        logger.debug("[PrimusMLflow] could not read %s from the recipe config: %s", key, exc)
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


# Params that identify a logged-model entity. A run adopts an existing entity
# only when all of these agree, so each one is something the Models page would
# otherwise report wrongly: the precision triplet describes what the run
# actually computed in, and variant says which checkpoint it started from.
_LOGGED_MODEL_KEY = ("precision", "precision_detail", "precision_attention", "variant")

# How many pages of logged models the lookup will walk before giving up and
# creating a new entity. Each page is a round trip on the startup path, with
# every other rank waiting at the first collective.
_LOGGED_MODEL_PAGES = 10


def _link_logged_model(
    recipe: Any,
    run: Any,
    precision: str,
    attention: Optional[str] = None,
    detail: Optional[str] = None,
) -> None:
    """Populate the experiment's Models column for this run.

    That column reads the run's *outputs*, so two calls are needed and the second
    matters: ``create_external_model`` leaves ``run.outputs.model_outputs`` empty,
    and ``log_outputs`` creates the edge the column follows. "External" is honest
    -- these runs are ``mode: pretrain`` with checkpointing off, so no weights
    exist; the entity is a label carrying architecture, precision and the
    checkpoint it started from.

    ``precision`` is the DERIVED value from ``_derive_precision``, not
    ``model.compute_dtype``: that field stays bfloat16 on an FP8 run, so taking
    it here would label every run bf16 whatever it actually ran.

    ``detail`` and ``attention`` are part of the KEY, not decoration.
    ``precision`` is "mxfp4" for BOTH the Transformer Engine and the Turbo swap
    -- different kernels, different numerics -- so keying on it alone shares
    one entity between them, and splitting only the label leaves the entity
    shared because the key decides reuse. ``fp8_attention`` is independent of
    the linears, so a run with FP8 attention and bf16 linears derives
    ``precision='bf16'`` and would adopt the plain-bf16 entity, which then
    claims bf16 for a run that did not use it throughout -- the failure
    ``_derive_precision`` describes for TE-FP8, by another route. Latent
    today, since no shipped config sets the gate, which is the reason to close
    it before one does.
    """
    name = _logged_model_name(recipe)
    if not name:
        return
    try:
        import mlflow
        from mlflow.entities import LoggedModelOutput
        from mlflow.tracking import MlflowClient

        # Through the same gate as everything else. This is a SECOND publisher
        # -- it reaches the server via create_external_model, not log_params --
        # and `variant` is a config path, which a private mirror can carry a
        # token in.
        raw: Dict[str, Any] = {"precision": precision}
        if detail and detail != precision:
            raw["precision_detail"] = detail
        if attention:
            raw["precision_attention"] = attention
        variant = _cfg_get(recipe, "model.pretrained_model_name_or_path")
        if variant:
            raw["variant"] = variant
        params = _publishable(raw)

        # model_type stays OUTSIDE the gate -- the only thing that does -- because
        # it is a class name read from the pipeline spec, structure rather than
        # a value a site supplies. Screened, it would always be dropped --
        # FluxTransformer2DModel and its siblings are unbroken alphanumeric
        # runs over the length floor that clear the entropy threshold, so every
        # tracked run would silently lose its architecture label.
        model_type = str(_cfg_get(recipe, "model.pipeline_spec.transformer_cls") or "") or None

        # Reuse the entity rather than minting one per run, which would add
        # another identical "Flux" to the experiment's Models page every time.
        # Keyed on name AND the full derived precision -- the linears and the
        # attention gate both -- because the entity carries them as params, so
        # matching on anything less makes a run adopt an entity describing a
        # precision it did not use, and the Models page then reports that.
        client = MlflowClient()
        existing = None
        try:
            # The filter is a NARROWING HINT, and the name is re-checked below
            # whether or not it was applied. logged_model_name is free text from
            # the config, and MLflow's filter grammar quotes string literals --
            # so a name carrying a quote builds a malformed filter, the except
            # here swallows the parse error, and a fresh external model is
            # minted every run: the duplicate entity this lookup exists to
            # prevent, reported only at debug. Matching client-side as well
            # makes correctness independent of what can be expressed in the
            # grammar, rather than resting on an escaping rule.
            quoteless = not any(ch in name for ch in "'\"\\")
            filter_string = f"name = '{name}'" if quoteless else None

            def _matches(model: Any) -> bool:
                """Same name, and every keyed param identical.

                Compared against `params` -- what this run would PUBLISH --
                because the stored params went through the same gate; comparing
                raw would miss any entity the gate had altered and mint a
                duplicate. `variant` is in the key because the entity carries
                it, or a run from checkpoint B adopts checkpoint A's. `.get` on
                both sides, so a param absent on both matches -- which is how a
                bf16 entity, carrying no precision_detail, keeps matching.
                """
                params_ = model.params or {}
                return model.name == name and all(
                    params_.get(key) == params.get(key) for key in _LOGGED_MODEL_KEY
                )

            # PAGED. search_logged_models returns a PagedList, which is a list
            # of ONE page -- so scanning it directly stops at the page
            # boundary, and a miss there mints a duplicate entity that is then
            # itself missed next run, compounding. The unfiltered path is where
            # that bites: a name carrying a quote cannot be expressed in the
            # filter grammar, so the search returns every logged model in the
            # experiment and the match may be pages deep.
            #
            # Bounded rather than exhaustive: an experiment with more entities
            # than this has a different problem, and this runs on the STARTUP
            # path -- rank 0 pays it while every other rank waits at the first
            # collective -- so an unbounded walk would show up as warmup time.
            token = None
            for _ in range(_LOGGED_MODEL_PAGES):
                page = client.search_logged_models(
                    [run.info.experiment_id], filter_string=filter_string, page_token=token
                )
                existing = next((m for m in page if _matches(m)), None)
                if existing is not None:
                    break
                token = getattr(page, "token", None)
                if not token:
                    break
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
            model_type=model_type,
            params=params or None,
        )
        client.log_outputs(run.info.run_id, models=[LoggedModelOutput(logged.model_id, step=0)])
        logger.info("[PrimusMLflow] created logged model %s (%s)", name, logged.model_id)
    except Exception as exc:
        # A label is not worth failing a tracked run over.
        logger.warning("[PrimusMLflow] could not link a logged model: %s", exc)


def _peer_failure_dir(exp_root: Optional[str]) -> Optional[str]:
    """Where ranks leave word that they died, or None when there are no peers.

    Keyed by ``TORCHELASTIC_RUN_ID``, which is NOT unique per launch here
    despite the name: under primus-cli it arrives as the literal ``"none"``,
    visible in the path ending ``.primus_mlflow_failed/none/``. Every run in a
    workspace therefore shares one directory, and a marker outliving its run
    would read as this run's. The clear at ``install()`` is what makes that
    safe, not the key -- which is kept only because it costs nothing and does
    separate runs wherever torchelastic supplies a real one.

    None when the variable is absent: the process was not started by torchrun
    and has no peers, so the mechanism is skipped rather than guessed at.
    """
    run_id = os.environ.get("TORCHELASTIC_RUN_ID")
    if not run_id:
        return None
    # Skipped rather than relative. Without an exp_root the markers would land
    # under the process's CWD, which is not guaranteed to be the same directory
    # on every rank -- so a peer would write where rank 0 never looks, and a
    # crash would leave a stray ./logs tree behind. Same handling as a missing
    # run id: declining is honest, guessing is not.
    if not exp_root:
        return None
    return os.path.join(exp_root, "logs", ".primus_mlflow_failed", run_id)


def _record_own_failure(exc: BaseException) -> None:
    """Record THIS rank's crash where rank 0 can find it.

    Rank 0 cannot see why a peer died: torchrun SIGTERMs the survivors as soon
    as one worker exits non-zero, so rank 0 gets a signal indistinguishable
    from a scancel. Torchelastic writes no per-rank error file either, unless
    the entrypoint is wrapped in ``@record``, which AutoModel's is not. So the
    dying rank leaves the note itself.

    Called from the loop wrapper rather than ``sys.excepthook``, which never
    fires here: ``primus/cli/main.py`` catches the training exception and
    raises ``SystemExit(1)``, and ``SystemExit`` does not invoke an excepthook.
    The wrapper's ``except BaseException`` is inside that dispatch, so it runs
    first and on every rank.

    Ordering makes the read reliable: this writes while the rank is still
    unwinding, and the agent signals the survivors only after it has exited.
    Best-effort -- a failure to record a failure must not replace the exception
    on its way out.

    A cancellation is not a rank failure, so KeyboardInterrupt and SystemExit
    write nothing: Ctrl-C raises on EVERY rank, and a marker from each would
    have rank 0 report ``peer_rank_failure`` naming ranks cancelled alongside
    it -- the one distinction these markers exist to draw, inverted. The caller
    still records the run FAILED; only the peer-facing note is withheld.
    """
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return
    directory = _peer_failure_dir(_exp_root)
    if directory is None:
        return
    rank = os.environ.get("RANK", "")
    try:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"rank_{rank}"), "w", encoding="utf-8") as handle:
            handle.write(f"{type(exc).__name__}: {exc}"[:500])
    except Exception as write_failure:  # pragma: no cover - never mask the real error
        logger.debug("[PrimusMLflow] could not record this rank's failure: %s", write_failure)


def _peer_failures(exp_root: Optional[str]) -> list:
    """Ranks other than this one that recorded a crash, as strings."""
    directory = _peer_failure_dir(exp_root)
    if directory is None:
        return []
    mine = os.environ.get("RANK", "")
    found = []
    # escape() the directory, like _find_files does, and for a worse failure.
    # exp_root ends in the user's own exp_name, which nothing validates -- an
    # experiment called flux-fp8-[bs32] makes the pattern match nothing, so a
    # peer's marker sits on disk unread and rank 0 reports killed_because =
    # external. That is a peer crash reported as a cancellation: the single
    # distinction this whole mechanism exists to draw, inverted by a bracket.
    for path in sorted(glob.glob(os.path.join(glob.escape(directory), "rank_*"))):
        rank = os.path.basename(path)[len("rank_") :]
        if rank != mine:
            found.append(rank)
    return found


def _clear_peer_failure_markers(exp_root: Optional[str], stale_only: bool = False) -> None:
    """Remove this run's marker directory. Safe to call when there is none.

    ``stale_only``, which ``install()`` passes, keeps markers written since
    ``_job_boundary``. Ranks do not start in lockstep, so a fast peer can crash
    and write its marker before rank 0 reaches ``install()``; an unconditional
    clear there erases it and rank 0 reports ``killed_because = external`` for
    what was a peer failure. The boundary still drops anything a PREVIOUS job
    left, which is what the clear is for: the directory is keyed on
    ``TORCHELASTIC_RUN_ID``, left as the literal "none" by primus-cli, so every
    run in a workspace shares it. Local clock against local files -- each node
    reads only its own markers.

    No disarm flag is needed WITHIN a process: this rank writes its marker on
    the way INTO ``_finalize`` and never after, and the signal handler clears
    markers without ever writing one.

    Across ranks it IS a race: rank 0 clears while a slower peer may still be
    in ``_record_own_failure``, whose ``makedirs(exist_ok=True)`` puts the
    directory back. No ordering can close that -- separate processes torn down
    concurrently, and rank 0 cannot wait inside a handler it has ~30s to leave.
    The clear at ``install()`` is what makes the residue harmless.
    """
    directory = _peer_failure_dir(exp_root)
    if not directory or not os.path.isdir(directory):
        return
    if not stale_only:
        shutil.rmtree(directory, ignore_errors=True)
        return

    for path in glob.glob(os.path.join(glob.escape(directory), "rank_*")):
        try:
            if os.path.getmtime(path) < _job_boundary:
                os.remove(path)
        except OSError as exc:  # pragma: no cover - raced with its writer
            logger.debug("[PrimusMLflow] could not drop stale marker %s: %s", path, exc)


def _tag_terminated_by(signum: int, deadline: Optional[float] = None) -> None:
    """Record what ended the run, before the run is closed.

    Must run BEFORE ``end_mlflow_active_run_as_killed``: once the run is ended
    there is no active run for ``set_tag`` to attach to.

    ``terminated_by`` alone cannot answer "who killed it" -- a scancel and a
    peer rank's OOM both arrive as SIGTERM. ``killed_because`` is what
    separates them, from the markers the dying rank left.

    ``deadline`` is a ``time.monotonic()`` stamp past which no further tag is
    attempted, checked BETWEEN calls -- bounding each one is the per-request
    timeout's job, and against an unreachable server these three calls would
    otherwise spend three timeouts in a row. Tags are evidence, not the run's
    status: abandoning them half-written costs a detail, overrunning the
    caller's budget costs the status itself.
    """

    def _out_of_time() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    try:
        import mlflow

        # The same guard _finish_run carries, for the same reason and one worse
        # consequence. mlflow's fluent set_tag resolves through
        # _get_or_start_run(), so calling it with no active run STARTS one --
        # and a SIGTERM arriving after the loop returned (a wall-clock limit
        # during teardown, a docker stop on a draining job) would mint an empty
        # run that end_mlflow_active_run_as_killed then marks KILLED. A ghost
        # run claiming a cancellation that never happened is worse evidence
        # than no run.
        if mlflow.active_run() is None:
            return

        mlflow.set_tag("primus/terminated_by", signal.Signals(signum).name)
        peers = _peer_failures(_exp_root)
        if _out_of_time():
            logger.warning("[PrimusMLflow] out of time to tag why the run was terminated")
            return
        if peers:
            mlflow.set_tag("primus/killed_because", "peer_rank_failure")
            # The ranks are the part worth the second call: "peer_rank_failure"
            # without them says a peer died, which the log already says, while
            # the list says WHICH -- and that is what points at the rank whose
            # traceback explains the run.
            if not _out_of_time():
                mlflow.set_tag("primus/failed_ranks", ",".join(peers))
            logger.warning("[PrimusMLflow] terminated after rank(s) %s failed", ",".join(peers))
        else:
            # No marker: either genuinely cancelled, or a peer died somewhere
            # this rank cannot see -- another node without shared storage, a
            # hard kill that ran no Python at all, or a crash before the peer
            # reached the loop wrapper. "external" claims only what is known,
            # rather than asserting a cancellation.
            mlflow.set_tag("primus/killed_because", "external")
    except Exception as exc:  # pragma: no cover - a tag is not worth a stall
        logger.debug("[PrimusMLflow] could not tag the terminating signal: %s", exc)


# How long the SIGTERM handler may spend talking to the tracking server, and
# how long any single request within that may take. Sized against the shortest
# grace period this runs under -- SLURM's default ~30s between SIGTERM and
# SIGKILL -- with room left for the handler being chained.
#
# Worst case is the budget, plus one in-flight tag request, plus the status
# call that is attempted unconditionally after the deadline check: 10 + 5 + 5,
# so ~20s of the ~30s.
#
# These bound a FAILURE, not normal operation: a reachable server answers these
# calls in milliseconds and never approaches either number.
_SIGTERM_BUDGET = 10.0
_SIGTERM_REQUEST_TIMEOUT = 5


def _install_killed_handler() -> None:
    """Report SIGTERM as KILLED rather than FINISHED.

    ``MLflowConfig.build`` covers uncaught exceptions with its FAILED excepthook.
    SIGTERM is not covered: MLflow's atexit handler ends the run FINISHED, making
    a cancelled job and a clean one look identical. The LLM and VLM recipes call
    ``end_mlflow_active_run_as_killed`` from their own signal handling; diffusion
    has none. Chains the previous handler so other cleanup still runs.

    **KILLED is wider than "someone cancelled it".** Measured on a 2-process
    torchrun: rank 1 raising exits 1, and rank 0 then receives SIGTERM rather
    than any exception, so a peer's OOM is recorded by rank 0 as KILLED. A
    scancel, a ``docker stop`` and a peer crash are indistinguishable in the
    status alone; ``primus/terminated_by`` says which signal, and the peer's
    traceback is in the run's logs.

    **Not covered:** a failure before the loop starts, since ``_start_run`` is
    called from ``patched_loop`` -- there is no run to mark, and none appears.
    """
    try:
        from nemo_automodel.components.loggers.mlflow_utils import (
            end_mlflow_active_run_as_killed,
        )
    except Exception:  # pragma: no cover - upstream layout changed
        logger.warning("[PrimusMLflow] no end_mlflow_active_run_as_killed; SIGTERM will report FINISHED")
        return

    global _previous_sigterm

    previous = signal.getsignal(signal.SIGTERM)
    if getattr(previous, "_primus_mlflow_killed_handler", False):
        return
    _previous_sigterm = previous

    def _terminate(signum: int, frame: Any) -> None:
        """Hand the signal on, so the process actually dies."""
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

    def _handler(signum: int, frame: Any) -> None:
        # Recording the status is best-effort; terminating is not, so the
        # termination is in a `finally` rather than guarded by a wide `except`.
        # A second signal arriving mid-handler raises KeyboardInterrupt, which
        # no `except Exception` would catch -- and the process would then
        # survive the SIGTERM it was sent. `finally` reaches the handoff for
        # every exception type without this frame having to enumerate them.
        #
        # Bound the network before touching it. What follows is up to four HTTP
        # calls, and MLflow's defaults are a 120s timeout with retries -- so an
        # unreachable tracking server blocks far past SLURM's ~30s grace, and
        # the process is SIGKILLed with _terminate never reached. That is the
        # swallowed-SIGTERM failure this handler exists to prevent, and the
        # reasoning below for declining the summary applies here too; the
        # difference is that the status is worth a bounded attempt.
        #
        # TWO bounds, because one does not hold. MLFLOW_HTTP_REQUEST_TIMEOUT is
        # per REQUEST: four calls at 5s each is 20s of a ~30s grace, and that
        # is before whatever the handler being chained below wants.
        # _SIGTERM_BUDGET is the aggregate -- checked between calls, it caps the
        # whole frame at the budget plus one in-flight request.
        #
        # Set, not setdefault: a site that exported 120s did so for ordinary
        # operation, which has no deadline. This frame does, so the bound has to
        # hold regardless of what the environment asks for everywhere else. It
        # is restored below because this frame is not guaranteed to end the
        # process: _terminate CHAINS, and a previous handler that returns leaves
        # the process running with MLflow clamped to a 5s no-retry client for
        # the rest of the job.
        previous_http = {
            name: os.environ.get(name)
            for name in ("MLFLOW_HTTP_REQUEST_TIMEOUT", "MLFLOW_HTTP_REQUEST_MAX_RETRIES")
        }
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = str(_SIGTERM_REQUEST_TIMEOUT)
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
        deadline = time.monotonic() + _SIGTERM_BUDGET
        try:
            # The tags get the budget; the status call is always attempted, and
            # bounded by the per-request timeout alone. Ordering on purpose: a
            # run marked KILLED with no tags still answers "did this finish?",
            # whereas tags on a run left RUNNING answer nothing -- so the one
            # call that cannot be skipped is the last one.
            _tag_terminated_by(signum, deadline)
            end_mlflow_active_run_as_killed()
        except Exception as exc:
            logger.warning("[PrimusMLflow] could not record KILLED: %s", exc)
        finally:
            # This path never reaches _finalize, which is where the markers are
            # normally removed, so clean them here or every cancelled run
            # leaves a directory behind. Deliberately AFTER the tag that reads
            # them, and before the handoff.
            #
            # NOT doing the perf/* summary here, unlike the FAILED path. The
            # argument for publishing on FAILED -- the completed steps are
            # worth recording -- applies just as well to a cancelled run, but
            # FAILED unwinds through ordinary Python with no deadline, whereas
            # this frame is running against a grace period (30s on SLURM) after
            # which SIGKILL arrives. A log parse plus a network call inside it
            # risks never reaching _terminate, which is the swallowed-SIGTERM
            # failure this handler exists to prevent. A cancelled run therefore
            # has its [TRAIN] lines only in its log.
            _clear_peer_failure_markers(_exp_root)
            # Chain FIRST, restore AFTER. The clamp has to cover the handler
            # being chained: that handler may talk to MLflow too, and with the
            # site values back in place it would do so at 120s with retries,
            # against what is left of a ~30s grace period. Restoring afterwards
            # still covers the case this restore exists for -- a previous
            # handler that returns, leaving the process running with MLflow
            # clamped to a 5s no-retry client for the rest of the job. When
            # _terminate does not return, the process is dying and the
            # environment no longer matters.
            try:
                _terminate(signum, frame)
            finally:
                for name, value in previous_http.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value

    _handler._primus_mlflow_killed_handler = True  # type: ignore[attr-defined]
    try:
        signal.signal(signal.SIGTERM, _handler)
    except ValueError:  # pragma: no cover - not on the main thread
        logger.debug("[PrimusMLflow] could not install SIGTERM handler off the main thread")


# Longest param value we will publish. Not a backend's limit -- this server
# stores a 457-char value from AutoModel's own config blob without complaint,
# and MLflow 3.x allows 6000. It is a bound on OUR unbounded fields: argv and
# the applied-patch list both grow with the run, and log_params is one batch,
# so a backend with a tighter cap would reject every env, git and gate param
# over one long value. Generous enough that nothing is truncated today.
_MAX_PARAM_CHARS = 2000


def _publishable(params: Mapping[str, Any]) -> Dict[str, str]:
    """Screen and bound everything on its way to the tracking server.

    The single exit, so a source added later is screened without anyone wiring
    it up. Per-source screening cannot offer that -- a credential reaches the
    server through whichever source nobody remembered, and
    ``--overrides mlflow.tracking_uri=https://user:<token>@host`` is redacted
    in the config blob and dropped from ``env__*`` only to be published whole
    as ``run__argv``.

    ``collect_env_params`` keeps its own filtering, which is what it promises
    any caller; screening twice is idempotent, and this gate only guarantees
    nothing is screened zero times.

    Tags go through here too, and are not derived constants whatever they look
    like: ``precision_detail`` embeds the TE recipe name verbatim, and
    ``precision`` is ``compute_dtype`` passed through unmapped for any dtype
    the map does not name. An exemption argued from a property the values do
    not have is how a single-exit invariant stops being one.

    Not covered: the resolved config, which AutoModel logs itself rather than
    through this dict (``redact_sensitive`` handles that one).
    """
    out: Dict[str, str] = {}
    for key, value in params.items():
        text = str(value)
        if looks_like_secret(key, text):
            # WARNING, not debug. This is the only notice that a field a
            # reconstruction may depend on is absent, and an absent param reads
            # as "the run did not have one" rather than "it was withheld".
            # run__argv is the case that matters: a command line carrying any
            # 20-character opaque run is dropped whole, and silently that looks
            # like the feature simply does not record invocations.
            #
            # Not every run, measured: the shipped recipes name models by
            # Hugging Face repo id (black-forest-labs/FLUX.1-schnell), which
            # has no such run, and a real tracked run published its argv
            # intact. It is a command line pointed at a HF CACHE path, a
            # hash-named directory or a separator-free experiment name that
            # loses it -- common enough to warn about, not the default.
            #
            # `variant` is a PARTIAL consolation and not a substitute. It
            # vouches for digests, so it keeps a Hugging Face cache path, whose
            # opaque component is hex. A local checkpoint directory named
            # wan22ti2v5bdiffusers0417 is not hex, so that run loses the
            # checkpoint from `variant` too and records none at all.
            logger.warning("[PrimusMLflow] not publishing %s: matched the secret backstop", key)
            continue
        if len(text) > _MAX_PARAM_CHARS:
            # Say so in the value: a silently shortened argv reads as the whole
            # command and would be reconstructed wrong.
            text = text[: _MAX_PARAM_CHARS - 12] + "...truncated"
            logger.debug("[PrimusMLflow] truncated %s to %d chars", key, _MAX_PARAM_CHARS)
        out[key] = text
    return out


def _serialise_config(cfg: Any) -> Optional[Dict[str, Any]]:
    """The run's config, as AutoModel's own MLflow path serialises it.

    ``to_yaml_dict`` rather than ``to_dict``, matching upstream's call in
    ``mlflow_utils``, for two things ``to_dict`` gets wrong. It renders
    ``_target_`` and ``*_fn`` as dotted paths where ``to_dict`` leaves the live
    object for the flattener to stringify -- a FUNCTION gives
    ``<function ... at 0x7f...>``, which differs between two byte-identical
    runs and breaks the comparison view. And ``redact_sensitive`` covers this
    blob, which matters because ``build()`` logs it without passing through
    ``looks_like_secret`` and it contains ``mlflow.tracking_uri``.

    Falls back to ``to_dict`` on an AutoModel too old to have it: a config
    logged imperfectly beats a run logged without one.
    """
    if hasattr(cfg, "to_yaml_dict"):
        try:
            return cfg.to_yaml_dict(use_orig_values=True, redact_sensitive=True)
        except Exception as exc:
            logger.warning("[PrimusMLflow] to_yaml_dict failed, falling back to to_dict: %s", exc)
    return cfg.to_dict() if hasattr(cfg, "to_dict") else None


def _loggable_params(params: Dict[str, str], run: Any, config: Any) -> Dict[str, str]:
    """Drop params the run already carries. Only matters on a resumed run.

    MLflow params are write-once and ``log_params`` is ONE batch, so a single
    rejected key fails the whole call: on a resume the launch-specific values
    that always differ -- MASTER_PORT, SLURM_JOB_ID, run__argv, the patch lists
    -- would cost every other param too, and the launch would record no
    provenance at all behind one warning.

    Not asked on a fresh run, where nothing can clash and this would be a
    network round trip rank 0 pays while every other rank waits at the first
    collective. If the lookup fails, send everything: a rejected batch loses
    provenance, refusing to send loses the same provenance and the diagnosis.
    """
    if not getattr(config, "resume", False):
        return params
    try:
        from mlflow.tracking import MlflowClient

        existing = MlflowClient().get_run(run.info.run_id).data.params or {}
    except Exception as exc:
        logger.warning("[PrimusMLflow] could not read the resumed run's params: %s", exc)
        return params

    fresh = {key: value for key, value in params.items() if key not in existing}
    dropped = len(params) - len(fresh)
    if dropped:
        logger.info(
            "[PrimusMLflow] resumed run: %d param(s) already recorded by an earlier launch, "
            "logging the remaining %d",
            dropped,
            len(fresh),
        )
    return fresh


def _start_run(recipe: Any) -> Any:
    """Start or resume the MLflow run and log the inputs. Returns the run, or None.

    Returns None on every non-rank-0 process, because ``MLflowConfig.build``
    does; downstream ``mlflow.log_*`` calls then no-op naturally since those
    processes have no active run.

    Raises ``MLflowConfigError`` when tracking was asked for and the config
    cannot provide it. That is the one failure here the caller does not
    swallow; everything else is best-effort and leaves the run untracked.
    """
    config = getattr(recipe.cfg, "mlflow", None)
    if config is None:
        # Raised, not warned. The gate is the patch `condition` precisely so a
        # disabled run reads as "skipped" rather than claiming it was tracked;
        # returning None here opens the inverse hole -- the run log prints
        # "✓ Applied: automodel.mlflow" and the experiment stays empty. Asking
        # for tracking on a config that cannot provide it is a configuration
        # error, and nothing downstream recovers from it.
        raise MLflowConfigError(
            "primus_mlflow.enable is true but this config has no `mlflow:` block, so there is "
            "nothing to track with. Use the module config's `*_mlflow` variant, which "
            "composes it with mlflow.yaml (a config carries an `mlflow:` block only when it "
            "tracks), or turn primus_mlflow.enable off."
        )

    checkpoint_dir = recipe.cfg.get("checkpoint.checkpoint_dir", None)
    run_config = _serialise_config(recipe.cfg)
    _t0 = time.perf_counter()
    run = config.build(checkpoint_dir=checkpoint_dir, run_config=run_config)
    _t_build = time.perf_counter() - _t0
    if run is None:
        return None

    # Before anything slow, not after it. config.build() has just created the
    # run on the server, and everything below -- provenance (over a second of
    # git), log_params, and _link_logged_model's paged search plus its create
    # and link calls -- happens with the run open. A SIGTERM in that window
    # (scancel, docker stop, a peer dying) would otherwise hit SIG_DFL: no
    # handler, no atexit, and the run is left RUNNING on the server for good.
    #
    # The handler only needs the run to exist, which it now does, so there is
    # nothing to gain by installing it later.
    _install_killed_handler()

    import mlflow

    # Timed separately from the upload below. Collection is not free --
    # _provenance_params shells out to git for Primus and every repo beside it,
    # measured at over a second on a populated workspace -- and folding it into
    # "params" or leaving it out entirely would understate a cost rank 0 pays
    # while every other rank waits at the first collective.
    _t3 = time.perf_counter()
    # Every source accumulates first; _publishable is the only way out. Adding
    # a source here needs no screening of its own -- that is the point.
    #
    # Each source is guarded separately, for the reason the precision block
    # below states: a run exists by now, so an exception here propagates to
    # patched_loop, which reads it as "setup failed", ends the run FAILED and
    # lets training carry on UNTRACKED -- a run reporting a failure that did
    # not happen, while the training it was meant to describe succeeds
    # elsewhere. One bad source should cost its own params and nothing else.
    # `env_allowlist_extra: 5` is the cheapest way to see it: list(5) raises.
    params: Dict[str, Any] = {}
    for source_name, collect in (
        (
            "env",
            lambda: collect_env_params(extra_names=options.get(f"{_SECTION}.env_allowlist_extra", []) or []),
        ),
        ("provenance", _provenance_params),
        ("primus sections", _primus_section_params),
        ("patch results", _patch_result_params),
    ):
        try:
            params.update(collect())
        except Exception as exc:
            logger.warning("[PrimusMLflow] %s params unavailable: %s", source_name, exc)

    # Precision as a TAG as well as a param: tags are what the MLflow UI
    # filters and columns on, e.g. `tags.precision = 'fp8'`
    # Guarded like every other step after the run exists, and for the same
    # reason: one failure should cost one field, not the run. options.flag
    # raises on a value that is neither true nor false, so a config carrying
    # `fp8_linear: enabled` would propagate out, be caught by patched_loop as
    # "setup failed", and mark a freshly created run FAILED while training
    # carried on untracked -- a run that reports a failure that did not happen.
    try:
        precision = _derive_precision(recipe)
    except Exception as exc:
        logger.warning("[PrimusMLflow] could not derive precision: %s", exc)
        precision = {}
    params.update({f"primus__{k}": v for k, v in precision.items()})

    # Last, so every param added above is screened and bounded.
    params = _publishable(params)
    _t_collect = time.perf_counter() - _t3

    try:
        if precision:
            # Through the gate, like the params. These are NOT derived
            # constants: precision_detail embeds transformer_engine_fp8_recipe
            # verbatim, and `precision` is compute_dtype passed straight
            # through whenever the dtype map has no entry for it, so a config
            # value reaches the server either way.
            mlflow.set_tags(_publishable(precision))
    except Exception as exc:
        logger.warning("[PrimusMLflow] could not set precision tags: %s", exc)
    _t2 = time.perf_counter()
    try:
        mlflow.log_params(_loggable_params(params, run, config))
    except Exception as exc:
        # Losing provenance is bad; losing the run because provenance failed to
        # upload is worse.
        logger.warning("[PrimusMLflow] failed to log environment params: %s", exc)
    _t_params = time.perf_counter() - _t2

    _t1 = time.perf_counter()
    # "unknown" rather than KeyError when the derivation above failed: the
    # entity is still worth creating, and a label saying it does not know its
    # precision is honest, where crashing here would cost the whole run.
    _link_logged_model(
        recipe,
        run,
        precision.get("precision", "unknown"),
        precision.get("precision_attention"),
        precision.get("precision_detail"),
    )
    _t_link = time.perf_counter() - _t1
    # Startup is paid on rank 0 while the others wait at the first collective, so it
    # lands in the warmup step time. Logged so the split is visible, not inferred.
    logger.info(
        "[PrimusMLflow] startup %.2fs (build %.2fs, collect %.2fs, upload %.2fs, model-link %.2fs)",
        _t_build + _t_collect + _t_params + _t_link,
        _t_build,
        _t_collect,
        _t_params,
        _t_link,
    )
    logger.info("[PrimusMLflow] tracking run %s (%d env/provenance params)", run.info.run_id, len(params))
    return run


def _finish_run(status: str) -> None:
    """End the active run with an explicit status.

    MLflow's atexit handler defaults to FINISHED, so a badly ended run is
    indistinguishable from a clean one unless the status is set here. Evidence
    that says a crashed run succeeded is worse than no evidence.

    The SIGTERM handler comes down with the run on every path, which is why
    that happens here rather than in ``_finalize``: ``_tracked_loop``'s
    setup-failure branch ends the run FAILED and then trains UNTRACKED without
    reaching ``_finalize``, and a handler left installed there would, on a
    later SIGTERM, clamp MLflow's timeouts, read the dead run's exp_root and
    clear the markers of a run that is still going.
    """
    try:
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
    finally:
        _uninstall_killed_handler()


def _find_files(root: Optional[str], patterns: Sequence[str]) -> list:
    """Files under ``root`` matching any glob pattern, de-duplicated and sorted."""
    if not root or not os.path.isdir(root):
        return []
    found = []
    escaped = glob.escape(root)
    for pattern in patterns:
        found.extend(glob.glob(os.path.join(escaped, "**", pattern), recursive=True))
    return sorted(set(found))


# The summary reads ONE file per rank, from this run only. info.log and
# debug.log carry byte-identical [TRAIN] lines, so a "*.log" glob would count
# every step twice. info.*.log picks up loguru's rotated siblings: rotation
# MOVES content, so the siblings are disjoint and merging them cannot
# double-count.
_SUMMARY_LOG_PATTERNS: Sequence[str] = ("info.log", "info.*.log")

# Byte offset of each summary log at train-loop entry, for the [TRAIN] lines.
# Keyed by (st_dev, st_ino), not by path -- see _sizes_of_logs.
_log_offsets: Dict[tuple, int] = {}

# Byte offset at patch-install time, which is EARLIER, for the one [PERF] line: the
# trainer emits it from AutoModelPretrainTrainer.train() BEFORE calling
# run_train_validation_loop, so searching from the loop-entry offset starts past it
# and the summary silently loses its TFLOP/s. Install time bounds the read to
# this run, so a run with emit_model_tflops off reports no TFLOP/s rather than
# inheriting the previous run's.
#
# "Install time" is the FIRST install OF THIS JOB. before_train is dispatched
# twice for this backend -- once by AutoModelPretrainTrainer and once by the
# runtime after init() -- and install() takes the snapshot only when no job is
# in progress, so the second pass does not move it. That is deliberate: the
# earlier offset leaves the widest margin ahead of [PERF], which train() emits
# later still.
#
# Keyed on a per-JOB flag, which two earlier keys were not. The wrapper flag
# lives on the recipe class and is never cleared, so a second job in one
# process kept the first job's offsets. exp_root is wrong in the other
# direction for its sibling, the marker clear -- see install().
#
# NOT detected if that ordering ever inverts. A [PERF] line sitting before this
# run's offset is indistinguishable from a previous run's in the same reused
# log, and there is no run-start anchor here to tell them apart -- so the
# symptom would be a summary quietly missing its TFLOP/s. Detecting it needs an
# anchor the log itself carries, such as a run-start timestamp, which this
# change does not add.
_perf_offsets: Dict[tuple, int] = {}


def _sizes_of_logs(
    exp_root: Optional[str], patterns: Sequence[str] = _SUMMARY_LOG_PATTERNS
) -> Dict[tuple, int]:
    """Current length of each log, keyed by ``(device, inode)``.

    By identity, not name: Primus's file sinks rotate at 10 MB and loguru
    rotates by RENAMING the full file to ``info.<timestamp>.log``, so the name
    does not survive the run but the inode follows the content.

    A file appearing later is absent here and reads from offset 0, correctly --
    all of it belongs to this run.
    """
    sizes: Dict[tuple, int] = {}
    if not exp_root:
        # Not a relative "logs": that resolves against the process CWD, and a
        # repository checkout has one. Sizing or parsing an unrelated tree is
        # worse than reporting nothing, so this declines like _peer_failure_dir.
        return {}
    for path in _find_files(os.path.join(exp_root, "logs"), patterns):
        try:
            stat = os.stat(path)
            sizes[(stat.st_dev, stat.st_ino)] = stat.st_size
        except OSError as exc:
            logger.debug("[PrimusMLflow] could not size %s: %s", path, exc)
    return sizes


def _offset_for(path: str, offsets: Mapping[tuple, int]) -> int:
    """This run's start offset in ``path``, tolerating rotation.

    Two guards against one failure: a stale offset seeking past EOF reads
    nothing and publishes NO metrics, silently -- and it is the long runs, the
    ones worth measuring, that rotate. So the lookup is by inode (which
    survives loguru's rename), and an offset beyond the current end is
    DISCARDED, not clamped to ``st_size`` -- clamping seeks to EOF, the very
    outcome the guard exists to prevent.

    That branch handles truncation in place (logrotate ``copytruncate``, or
    ``: > info.log`` mid-run), where the whole file belongs to this run.
    loguru's own rotation renames, so the fresh file gets a new inode and a 0
    offset from the lookup above.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return 0
    offset = offsets.get((stat.st_dev, stat.st_ino), 0)
    if offset > stat.st_size:
        logger.debug(
            "[PrimusMLflow] %s shrank below its recorded offset (%d > %d); reading from the start",
            path,
            offset,
            stat.st_size,
        )
        return 0
    return max(0, offset)


def _snapshot_perf_offsets(exp_root: Optional[str]) -> None:
    """Record log lengths at install time, for the [PERF] search. See _perf_offsets."""
    global _perf_offsets

    _perf_offsets = _sizes_of_logs(exp_root)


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
    cannot disagree. It inherits that parser's precision floor -- a
    ``samples_per_sec_per_gpu`` logged at ``%.2f`` quantises to a relative
    error that grows as throughput falls, bounding how tight a regression
    threshold can be.

    TFLOP/s per GPU is READ from the trainer's ``[PERF]`` line
    (``primus_perf.emit_model_tflops``, on by default); this module emits none
    itself. With the option off, or no FLOPs formula for the model, the metric
    is omitted rather than guessed.
    """
    offsets = offsets or {}
    perf_offsets = perf_offsets or {}
    records: list = []
    tflops_per_sample: Optional[float] = None
    # Which files actually yielded [TRAIN] records. parse_log_file de-duplicates
    # WITHIN a file; merging across files is only safe because exactly one rank
    # emits [TRAIN] -- verified on an 8-rank run, where rank 0 had every record
    # and the other seven had none. That is an invariant of the recipe's
    # logging, not of this module, so it is checked rather than assumed: if
    # upstream ever logs on every rank, logged_windows and summary_records would
    # multiply by world size while the means and the max stayed correct, which
    # is the kind of wrong number nobody notices.
    contributing: set = set()
    for path in log_files:
        try:
            file_records, _ = parse_log_file(path, _offset_for(path, offsets))
        except OSError as exc:
            logger.debug("[PrimusMLflow] could not read %s: %s", path, exc)
            continue
        if file_records:
            # By directory, not by file. _SUMMARY_LOG_PATTERNS matches info.log
            # AND info.*.log on purpose, because loguru rotates by renaming --
            # so one rank past 10 MB contributes several files that are
            # disjoint slices of the same stream. Counting files would warn on
            # every rotated run and name the same rank twice.
            contributing.add(os.path.dirname(path) or path)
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

    if len(contributing) > 1:
        logger.warning(
            "[PrimusMLflow] %d ranks carry [TRAIN] records (%s); the run summary assumes "
            "one and its window counts will be inflated by that factor",
            len(contributing),
            ", ".join(sorted(os.path.basename(d) or d for d in contributing)),
        )

    stats = compute_averages(records, tflops_per_sample=tflops_per_sample)

    # The first record is reported on its own, not folded into the averages: the
    # optimizer state is not allocated yet, so it distorts step time and
    # *understates* peak memory -- the opposite of what a peak is for.
    # WINDOWS, not steps. The recipe emits one [TRAIN] line every
    # log_remote_every_steps steps, so a 1000-step run logging every 10 has 100
    # records -- and a key called logged_steps would have the MLflow UI say the
    # run did a tenth of its steps. automodel_log is explicit that a record is a
    # window; the name has to be too. log_stride_steps carries the conversion,
    # from compute_averages' median gap between consecutive step numbers.
    summary: Dict[str, float] = {
        "perf/logged_windows": float(len(records)),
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
    stride = stats.get("stride")
    if stride:
        summary["perf/log_stride_steps"] = float(stride)
    # The record-key -> perf/* mapping is METRIC_SCHEMA's, not this module's.
    # canonical_metrics also omits a metric the run did not produce -- throughput
    # and TFLOP/s are None when any post-warm-up window was non-finite or
    # non-positive, since a stalled window is not silently dropped from the mean.
    summary.update(canonical_metrics("automodel", stats))
    return _finite_only(summary)


def _finite_only(summary: Dict[str, float]) -> Dict[str, float]:
    """Drop non-finite metrics, naming them.

    MLflow rejects a whole batch containing one nan, so one diverged window
    would cost every perf/* metric rather than the one it spoiled. The shared
    aggregates return None where they can, but mean step time and peak memory
    are straight arithmetic over the windows and carry nan through.

    Dropped rather than recomputed over the finite windows: which to exclude is
    ``compute_averages``' call, and a second opinion here is how two publishers
    start disagreeing about one run.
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


def _log_run_summary(exp_root: Optional[str]) -> None:
    """Attach the ``perf/*`` run summary to the run.

    Called after the train loop returns and parsed from the run's own log -- the
    same source ``auto_benchmark`` reads -- so it adds no per-step cost and
    cannot perturb what it measures.

    Best-effort: a tracking server having a bad day must not fail a finished
    training run.
    """
    if not options.flag(f"{_SECTION}.summary", True):
        return

    # Work out whether there is anything to send *before* importing MLflow, so a
    # run with nothing to report -- and the unit tests, which have no MLflow --
    # never reach for it. The glob takes the info.log stream only, which is what
    # stops info.log and debug.log counting the same [TRAIN] lines twice; its
    # rotated siblings are disjoint slices of that one stream, and merging
    # ACROSS ranks is safe for a separate reason checked in _summarise_from_logs.
    if not exp_root:
        logger.debug("[PrimusMLflow] no exp_root; skipping the run summary")
        return
    logs_dir = os.path.join(exp_root, "logs")
    summary = _summarise_from_logs(_find_files(logs_dir, _SUMMARY_LOG_PATTERNS), _log_offsets, _perf_offsets)
    if not summary:
        return

    import mlflow

    # The same guard _finish_run and _tag_terminated_by carry. log_metrics and
    # set_tag are fluent calls that resolve through _get_or_start_run(), so
    # publishing with no active run -- the loop ended it, or an upstream
    # excepthook closed it on the way through the FAILED path -- would mint a
    # ghost run, put this summary and the convention tag in it, and leave the
    # real run with nothing.
    if mlflow.active_run() is None:
        logger.warning("[PrimusMLflow] no active run at teardown; summary not published")
        return

    try:
        mlflow.log_metrics(summary)
        # A TFLOP/s figure is meaningless without its basis: model and hardware
        # FLOPs diverge whenever activation checkpointing is on, since recompute
        # costs real FLOPs that the model figure excludes. Whether it is on
        # varies -- the module configs here enable it, the FP8 experiment
        # configs turn it back off -- which is exactly why the convention has to
        # travel with the number rather than be inferred from the recipe. Tagged
        # only when a value was published.
        if PERF_THROUGHPUT_TFLOPS_PER_GPU in summary:
            mlflow.set_tag(TFLOPS_CONVENTION_TAG, TFLOPS_CONVENTION_MODEL)
        logger.info(
            "[PrimusMLflow] logged run summary over %d logging window(s)",
            int(summary["perf/logged_windows"]),
        )
    except Exception as exc:
        logger.warning("[PrimusMLflow] failed to log the run summary: %s", exc)


# ---------------------------------------------------------------------------
# End-of-run artifacts
#
# Ported from, not shared with, the Megatron equivalent: importing that module
# runs ``primus/backends/megatron/__init__.py``, which registers the Megatron
# adapter, trainers and patches as a side effect. Shapes deliberately mirror it.
# ---------------------------------------------------------------------------

_TRACE_PATTERNS: Sequence[str] = ("*.pt.trace.json", "*.pt.trace.json.gz")

# Every log level, which is NOT the summary's one-file-per-rank glob. The four
# sinks are nested supersets (debug contains info contains warning), so this
# uploads the same bytes about twice -- kept on purpose, so the artifact tree
# mirrors the run's own log directory, and because upload_max_bytes already
# handles size per run. Only the SUMMARY must avoid the duplication, since
# counting a [TRAIN] line twice changes a published number.
_UPLOAD_LOG_PATTERNS: Sequence[str] = ("*.log",)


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
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            logger.warning("[PrimusMLflow] could not parse upload_ranks %r; uploading all ranks", raw)
            return None
    # A bare scalar means that one rank. Falling through to "all ranks" here
    # would invert the intent of `upload_ranks: 0` and upload the gigabytes
    # the config comment warns about -- the narrowest possible request read as
    # the widest.
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        logger.warning("[PrimusMLflow] upload_ranks is not a list; uploading all ranks")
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
        logger.warning("[PrimusMLflow] no usable rank in upload_ranks %r; uploading all ranks", raw)
        return None
    return sorted(set(ranks))


def _filter_by_rank(files: Sequence[str], ranks: Optional[Sequence[int]]) -> list:
    """Keep only traces whose filename names a rank in ``ranks``."""
    if ranks is None:
        return list(files)
    if not ranks:
        return []
    wanted = set(ranks)
    return [f for f in files if _extract_rank(os.path.basename(f)) in wanted]


def _file_size(path: str) -> int:
    """Size in bytes, or 0 if it cannot be read.

    0 rather than raising, deliberately: the usual cause is a rotation between
    the glob and here, and 0 means the cap keeps it, so a transient stat
    failure never drops a real log. A file genuinely gone fails again at the
    copy, which skips it by name.
    """
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _cap_total_size(files: Sequence[str], max_bytes: int, smallest_first: bool = True) -> tuple:
    """Split ``files`` into (kept, dropped) so the kept total stays under the cap.

    ``smallest_first`` suits traces, which are interchangeable per rank. It is
    INVERTED for logs: rank 0's is the biggest AND the only one carrying the
    [TRAIN] and [PERF] lines, so smallest-first would drop the file worth
    keeping. For the nested sinks largest-first keeps debug.log over info.log,
    which is right -- debug already contains every line info would have.

    Returns the dropped list because the caller names it: a silent truncation
    reads as "this is everything".

    **Caps the TOTAL, not any single file.** The first file is kept whatever
    its size, so "never upload nothing" wins over the budget.
    """
    if max_bytes <= 0:
        return list(files), []

    sizes = {path: _file_size(path) for path in files}
    kept, dropped, total = [], [], 0
    for path in sorted(files, key=lambda p: sizes[p], reverse=not smallest_first):
        size = sizes[path]
        if total + size > max_bytes and kept:
            dropped.append(path)
            continue
        kept.append(path)
        total += size
    return sorted(kept), sorted(dropped)


# A line every rank writes into its OWN log at install, carrying that rank's
# process-start unix time. A cut taken from these compares a clock only with
# lines the same host wrote, which is what makes trimming safe on multinode.
#
# It CARRIES the time rather than being the cut point: the patch installs at
# before_train, while the config dump is already in the file -- exactly the
# lines the redaction exists for. And the cut is per RANK DIRECTORY (see
# _cut_for_directory), or a rotated sibling cuts itself at an earlier run's
# start and ships all of it.
#
# Written at INFO, so warning.log and error.log inherit their directory's.
# Emitted once per job; none at all when the start is unknown.
#
# Residual: two JOBS in one process share a process start, so the second cannot
# exclude the first's lines.
_RUN_MARKER_PREFIX = "[PrimusMLflow] ===== run marker: this run's log starts at unix time"
_RUN_MARKER_PREFIX_BYTES = _RUN_MARKER_PREFIX.encode("utf-8")
# How much older than our own start a directory's marker may be before it is
# called out as an earlier run's. Ranks of one job are spawned together, so
# their process starts differ by seconds; a previous run is minutes or more.
# This governs a WARNING only -- never what is uploaded or where it is cut --
# which is why a wall-clock comparison is acceptable here and nowhere else in
# this file.
_STALE_MARKER_GRACE = 600.0

# First window _marker_since reads from the end; larger than a log line, so the
# common case is one read.
_MARKER_SCAN_WINDOW = 64 * 1024
_RUN_MARKER_RE = re.compile(re.escape(_RUN_MARKER_PREFIX).encode("utf-8") + rb"\s+([0-9]+(?:\.[0-9]+)?)")


def _run_marker(started: float) -> str:
    """The marker line this rank writes into its own log at install."""
    return f"{_RUN_MARKER_PREFIX} {started:.0f} ====="


# The timestamp every Primus log line carries, e.g. "[20261217 09:42:41]".
# Matched on bytes: these files are read in binary so a decode error in one line
# cannot stop the copy. Still used for files that carry no marker.
#
# NOT always first on the line: core/utils/logger.py's master_file_sink_format
# leads with "(PrimusMaster  pid=..., ip=...) ", and those sinks land in
# exp_root/logs/master/, inside the tree _find_files globs. Anchored at ^\[ it
# matched nothing there, so every master line read as undatable and the file was
# copied whole -- a second run attaching the first run's master log, silently.
_LOG_LINE_TIME = re.compile(
    rb"^(?:\(PrimusMaster[^)]*\)\s*)?\[(\d{4})(\d{2})(\d{2}) (\d{2}):(\d{2}):(\d{2})\]"
)


def _last_marker_in(chunk: bytes) -> Optional[float]:
    """The time carried by the last marker in ``chunk``, or None.

    None covers "no marker" and "a torn one" alike, and the caller treats both
    the same way: it falls through to a forward pass over the whole file, which
    finds any earlier well-formed marker. So a prefix written without its
    digits costs a slower read, never a wrong cut.
    """
    at = chunk.rfind(_RUN_MARKER_PREFIX_BYTES)
    if at == -1:
        return None
    match = _RUN_MARKER_RE.search(chunk, at)
    return float(match.group(1)) if match else None


def _marker_since(path: str) -> Optional[float]:
    """Unix time carried by this file's own run marker, or None if it has none.

    The LAST marker in the file, because the file outlives the run: an earlier
    run in the same workspace left its own further up.

    An unreadable file reads as markerless rather than raising, so one bad file
    cannot cost the directory its cut; a peer normally carries the same marker.
    Residual: if the only marker-bearing file is the unreadable one, the
    directory falls back to an older sibling's and ships more than this run.
    """
    # The TAIL first, then one forward pass. The tail answers when the run
    # logged less than a window after before_train; anything busier falls
    # through to the forward pass, which is the cost floor either way. Doubling
    # the window instead re-reads from EOF each time, costing about three times
    # the file when its marker is near the START.
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            if end > _MARKER_SCAN_WINDOW:
                handle.seek(end - _MARKER_SCAN_WINDOW)
                found = _last_marker_in(handle.read(_MARKER_SCAN_WINDOW))
                if found is not None:
                    return found
            handle.seek(0)
            found = None
            for raw in handle:
                # Cheap substring test before the regex: nearly every line of
                # every uploaded log contains no marker.
                if _RUN_MARKER_PREFIX_BYTES in raw and _RUN_MARKER_RE.search(raw):
                    found = float(_RUN_MARKER_RE.search(raw).group(1))
            return found
    except OSError:
        return None
    return None


def _process_start_unixtime() -> Optional[float]:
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
    if not (0 < started <= time.time()):
        return None
    return float(int(started))


def _cut_for_directory(paths: Sequence[str]) -> Optional[float]:
    """The cut for one rank directory: the LATEST marker any of its files carries.

    Per DIRECTORY, not per file: ``*.log`` matches loguru's rotated siblings,
    and in a reused ``exp_root`` such a sibling holds an earlier run's marker
    and none of this run's -- read per file it would cut itself at that run's
    start and ship all of it. One host writes a rank directory, so the maximum
    crosses no clock.

    **No marker means NO cut.** ``install()`` writes one into this process's own
    directory, so a directory without one belongs to another process: the
    launcher master, which starts first, or a peer that died before
    ``before_train``. Cutting either at the uploader's clock empties it -- for
    the peer, the ``error.log`` of exactly the FAILED run it explains. Copied
    whole instead, which the caller announces.
    """
    markers = [m for m in (_marker_since(p) for p in paths) if m is not None]
    return max(markers) if markers else None


# Parsed timestamps, keyed on the matched text and the fold. Bounded because a
# long run has many distinct seconds; the bound costs a miss, never a wrong
# answer. Cleared at the start of each trim -- see _line_unixtime.
_UNIXTIME_CACHE: Dict[tuple, float] = {}
_UNIXTIME_CACHE_MAX = 100_000


def _line_unixtime(match: Any, fold: int = 0) -> float:
    """Unix time for a matched log timestamp, read as local time, as it is written.

    A local wall clock is ambiguous for one hour a year: a DST fall-back reading
    occurs twice, and a naive datetime resolves to the FIRST, so a line from the
    second can fall below a cut it postdates. ``fold=1`` selects the later
    reading, asked for only when the first says "drop" -- the one case it can
    change, since it moves a line only forward.

    Memoized on the parsed fields: a timestamp has one-second resolution, so
    consecutive lines share a key, and a wholly stale sibling takes the drop
    path on every line. Cleared per trim, because a conversion depends on local
    time and nothing should survive a ``TZ`` that changed underneath it.
    """
    key = (match.group(0), fold)
    hit = _UNIXTIME_CACHE.get(key)
    if hit is not None:
        return hit
    year, month, day, hour, minute, second = (int(g) for g in match.groups())
    value = datetime.datetime(year, month, day, hour, minute, second, fold=fold).timestamp()
    if len(_UNIXTIME_CACHE) < _UNIXTIME_CACHE_MAX:
        _UNIXTIME_CACHE[key] = value
    return value


def _copy_lines_since(src_path: str, dest_path: str, since: Optional[float]) -> bool:
    """Copy this run's lines into ``dest_path``, redacted. False if undatable.

    Lines are selected by the timestamp each carries, against ``since`` from
    ``_cut_for_directory``; ``None`` copies the file whole rather than emptying
    it. A line with no timestamp inherits the previous line's verdict, so a
    traceback travels with the header that dated it.

    **Every copied line goes through ``redact_secrets``.** The uploaded log is
    the one artifact bypassing the publish-time gate: ``_publishable`` screens
    params, nothing screens a file's contents, and ``log_dict_aligned`` writes
    the whole resolved config -- so a ``tracking_uri: ${MLFLOW_TRACKING_URI}``
    lands here with its credential substituted in.

    Decoded with ``surrogateescape`` and re-encoded the same way, so a line that
    is not valid UTF-8 round-trips rather than being mangled.
    """

    def _write(handle, raw: bytes) -> None:
        handle.write(
            redact_secrets(raw.decode("utf-8", "surrogateescape")).encode("utf-8", "surrogateescape")
        )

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
                if since is None:
                    keep = True
                else:
                    try:
                        keep = _line_unixtime(match) >= since
                        if not keep:
                            # Only now is the DST fold worth asking about: it
                            # can only move a line LATER, so it can only turn a
                            # drop into a keep. See _line_unixtime.
                            keep = _line_unixtime(match, fold=1) >= since
                    except ValueError:  # pragma: no cover - impossible date in a log
                        keep = True
            if keep:
                _write(out, raw)
    return saw_timestamp


def _trim_logs_to_this_run(files: Sequence[str], logs_dir: str, max_bytes: int = 0) -> tuple:
    """Copy each log's THIS-RUN lines into a temp tree. Returns (files, base).

    Logs are appended across runs in one workspace, so uploading whole would
    mix earlier ones into an artifact a reader takes for this run's.

    Selected per LINE, by each line's timestamp, against one cut per rank
    directory (``_cut_for_directory``). Not a byte offset: ranks other than 0
    log only during startup, so nothing taken at train-loop entry bounds them.

    Every degradation is toward over-inclusive -- an undatable file, or a
    markerless directory whose process start is also unreadable, is copied
    whole, and a mid-copy failure falls back to the originals. A file in a
    directory where SOME file carries a marker cannot be wrongly emptied, since
    one host wrote both. One emptied file is CORRECT: a rotated sibling trims
    to nothing, and the ``emptied`` warning cannot tell the two apart.

    **The fallback to the originals skips the redaction** -- the one path
    shipping something less screened, so its warning says so.
    """
    if not files:
        return list(files), logs_dir

    base = None
    try:
        # Inside the try: this runs before the summary is published, so an
        # escape here would cost the perf/* metrics too.
        # One cut per rank DIRECTORY -- see _cut_for_directory -- resolved
        # lazily. _cut_for_directory reads each file to the end, so computing
        # every directory up front would read every byte of every log before
        # the budget below has excluded anything.
        by_directory: Dict[str, list] = {}
        for path in files:
            by_directory.setdefault(os.path.dirname(path), []).append(path)
        cuts: Dict[str, Optional[float]] = {}

        def cut_for(directory: str) -> Optional[float]:
            if directory not in cuts:
                cuts[directory] = _cut_for_directory(by_directory[directory])
            return cuts[directory]

        # Ours, for the stale check below. Not an anchor: nothing is cut by it.
        ours = _process_start_unixtime()
        _UNIXTIME_CACHE.clear()

        emptied = []
        stale = []
        undated = []
        unanchored = []
        over_budget = []
        unreadable = []
        trimmed = []
        copied_bytes = 0
        # Largest original first, which is the order the log cap keeps in: a
        # trimmed file is never bigger than its original, so this copies what
        # the cap would most likely keep before it reaches the budget below.
        for path in sorted(files, key=_file_size, reverse=True):
            if max_bytes > 0 and copied_bytes >= max_bytes:
                # The /tmp tree is bounded, not just the upload. Trimming before
                # capping is right for measurement -- only a trimmed file has
                # the size the cap should judge -- but it means the COPY runs
                # before any limit applies, and a multinode run whose trimmed
                # slice is still tens of GB would otherwise fill /tmp, which is
                # often tmpfs. Past the budget the cap would drop these anyway.
                over_budget.append(os.path.relpath(path, logs_dir))
                continue
            if base is None:
                # Lazily: a run with nothing to trim must not leave an empty
                # /tmp/primus-mlflow-logs-* behind, since the cleanup downstream
                # only fires on a temp tree that reached the caller.
                base = tempfile.mkdtemp(prefix="primus-mlflow-logs-")
            dest = os.path.join(base, os.path.relpath(path, logs_dir))
            try:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                cut = cut_for(os.path.dirname(path))
                if cut is not None and ours is not None and ours - cut > _STALE_MARKER_GRACE:
                    # The directory carries a marker, so it is cut and looks
                    # trimmed -- but the marker is an earlier RUN's, which
                    # happens when this run does not write here at all (fewer
                    # ranks than last time, a renamed module directory). Its
                    # whole content then postdates that run's start and is
                    # attached to this one, and unlike the markerless case
                    # nothing else says so. Still redacted: this is
                    # attribution, not leakage.
                    stale.append(os.path.relpath(path, logs_dir))
                if cut is None:
                    # No marker, so no process of ours wrote here: the launcher
                    # master, or a peer that died before before_train. Copied
                    # whole, so it can carry an earlier run's lines in a reused
                    # exp_root, and that is said rather than left to look like
                    # an ordinary trim.
                    unanchored.append(os.path.relpath(path, logs_dir))
                datable = _copy_lines_since(path, dest, cut)
                size = os.path.getsize(dest)
            except Exception as exc:
                # Per FILE, so one bad file costs only itself. Under one try
                # for the whole loop, a rotation between the glob and the copy
                # -- a real window at teardown -- uploaded EVERY log unredacted.
                # Skipping fails closed and names the file.
                #
                # Exception, not OSError: redact_secrets runs per line inside
                # this block, so catching only OSError would route exactly the
                # redaction failures to the unredacted fallback.
                logger.warning("[PrimusMLflow] skipping %s, could not trim it: %s", path, exc)
                unreadable.append(os.path.relpath(path, logs_dir))
                continue
            if not datable:
                # Nothing datable: an unrecognised format, or continuation
                # lines. Already copied WHOLE (keep starts True), and not via
                # shutil.copyfile, which would hand back the one unredacted
                # file. Said out loud, because copied-whole can carry an
                # earlier run's lines and fires neither the emptied nor the
                # skipped warning. An EMPTY file is not this case: loguru opens
                # all four sinks at startup, so error.log is empty on a clean
                # run and would warn once per rank.
                if _file_size(path) > 0:
                    undated.append(os.path.relpath(path, logs_dir))
            elif size == 0 and _file_size(path) > 0:
                # Every line predates this run. Legitimate for, say, an
                # error.log on a run that raised nothing -- but it is also what
                # a bad anchor looks like, so say which files rather than
                # letting an empty artifact pass in silence.
                emptied.append(os.path.relpath(path, logs_dir))
            copied_bytes += size
            trimmed.append(dest)
        # Two separate lists, two separate warnings: a file left out for
        # budget and one that could not be read are different facts.
        if over_budget:
            logger.warning(
                "[PrimusMLflow] stopped trimming at %d bytes (%s.upload_max_bytes); %d log(s) not "
                "uploaded: %s",
                copied_bytes,
                _SECTION,
                len(over_budget),
                ", ".join(sorted(over_budget)),
            )
        if unreadable:
            logger.warning(
                "[PrimusMLflow] %d log(s) could not be trimmed and are not uploaded: %s",
                len(unreadable),
                ", ".join(sorted(unreadable)),
            )
        if stale:
            logger.warning(
                "[PrimusMLflow] %d log(s) carry only an earlier run's marker and are uploaded as "
                "trimmed to it, so they may belong to that run rather than this one: %s",
                len(stale),
                ", ".join(sorted(stale)),
            )
        if unanchored:
            logger.warning(
                "[PrimusMLflow] %d log(s) are written by a process that leaves no run marker and "
                "are uploaded whole, so they may include lines from an earlier run in this "
                "exp_root: %s",
                len(unanchored),
                ", ".join(sorted(unanchored)),
            )
        if undated:
            logger.warning(
                "[PrimusMLflow] %d log(s) carry no recognised timestamp and are uploaded whole, so "
                "they may include lines from an earlier run in this exp_root: %s",
                len(undated),
                ", ".join(sorted(undated)),
            )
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
        logger.warning(
            "[PrimusMLflow] could not trim logs to this run, uploading in full and unredacted: %s", exc
        )
        # Falling back orphans whatever was copied: the caller only cleans up
        # a base it was handed. What still reaches here, now every per-file
        # failure is skipped above, is a failure belonging to no single file --
        # realistically tempfile.mkdtemp, which raises before `base` is set, so
        # the cleanup below is defence rather than a tested path.
        if base is not None:
            shutil.rmtree(base, ignore_errors=True)
        return list(files), logs_dir


def _upload_files(mlflow: Any, files: Sequence[str], base_dir: str, artifact_path: str) -> int:
    """Upload each file, preserving its path under ``base_dir``. Returns the count.

    Per-file try/except: one unreadable trace must not cost the other nineteen.

    **Serial, which is sized for a single node.** One ``log_artifact`` is one
    round trip, and ``upload_max_bytes`` bounds bytes rather than file count, so
    the cost scales with ranks x sinks: negligible for one node, tens of seconds
    for a large multinode job against a remote artifact store, with the
    allocation still held. A thread pool would hide that latency, but it needs
    ``MlflowClient().log_artifact(run_id, ...)`` -- the fluent call resolves an
    active run from ambient state -- and has to keep this per-file isolation.
    Left for a follow-up with a measurement against a real server behind it.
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


# Wall clock when the patch installed; anchors the trace/report "this run only"
# filter. See _written_since_install.
_install_wall: float = 0.0


def _written_since_install(files: Sequence[str]) -> list:
    """Keep only files written by THIS run.

    exp_root is reused between runs and the profiler overwrites
    ``rank{N}.pt.trace.json`` in place, so a run that ends before the profiler's
    active window completes finds the PREVIOUS run's trace sitting there and
    uploads it as its own. Logs avoid this with per-line timestamps; a trace is
    a blob, so mtime is what there is. Without an anchor, nothing is filtered.

    An unreadable mtime DROPS the file -- the opposite direction from the size
    cap, because keeping it could upload a previous run's trace as this one's.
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
    """Attach logs, traces and TraceLens reports to the run.

    Called after the train loop returns, so no upload can inflate a step time.
    The ``perf/*`` summary is NOT published here -- ``_log_run_summary`` owns it
    and ``_finalize`` calls that first, so the two cannot disagree about the
    run's numbers or publish them twice.

    Each step is independently guarded and the whole body is best-effort: a
    tracking server having a bad day must not fail a finished training run. The
    per-step guards are not re-wrapping what ``run_patches`` already catches --
    they keep a partial upload from discarding the parts that did succeed.
    """
    max_bytes = options.integer(f"{_SECTION}.upload_max_bytes", _DEFAULT_UPLOAD_MAX_BYTES)
    # Governs traces AND the TraceLens report, so it is named for neither.
    ranks = _normalize_ranks(options.get(f"{_SECTION}.upload_ranks", None))

    # NOT os.path.join(exp_root or "", "logs"), which yields a RELATIVE "logs"
    # and resolves against the process CWD -- and a repository checkout has one.
    # That would trim, redact and upload an unrelated tree as this run's logs,
    # and the artifact would look entirely plausible. _sizes_of_logs and
    # _log_run_summary decline for the same reason; this is the third caller of
    # the same hazard, so it declines the same way.
    logs_dir = os.path.join(exp_root, "logs") if exp_root else None

    def capped(found: Sequence[str], kind: str, smallest_first: bool = True) -> list:
        kept, dropped = _cap_total_size(found, max_bytes, smallest_first)
        if dropped:
            # NAMED, not counted. mlflow.yaml promises "whatever is dropped is
            # named in a warning rather than omitted silently", and
            # _cap_total_size returns the list for this reason -- a 16-rank run
            # that hits the cap otherwise tells the operator nine files are
            # missing without saying which ranks, which is the question they
            # are about to ask.
            logger.warning(
                "[PrimusMLflow] %s upload capped at %d bytes: %d file(s) omitted: %s",
                kind,
                max_bytes,
                len(dropped),
                ", ".join(
                    sorted(os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d) for d in dropped)
                ),
            )
        return kept

    # Logs default ON, unlike traces and TraceLens reports: the log is where the
    # [TRAIN] lines, patch results and warnings live, and it is a few MB per rank
    # against hundreds for a trace. The size cap still applies.
    log_files: list = []
    log_base = logs_dir
    # All three read HERE, before the trim has anything to clean up.
    # options.flag raises on a non-boolean, and these were read after the temp
    # tree existed and before the try that removes it, so `upload_traces: maybe`
    # stranded a redacted copy of the logs in /tmp.
    want_logs = options.flag(f"{_SECTION}.upload_logs", True)
    want_traces = options.flag(f"{_SECTION}.upload_traces", False)
    # ``and exp_root`` because _upload_tracelens declines without one -- it
    # would otherwise create a reports directory in the process CWD.
    want_tracelens = bool(exp_root) and options.flag(f"{_SECTION}.upload_tracelens_report", False)

    # NOTHING TO DO still returns without importing mlflow, which is the point
    # of reading the flags first: a run that can do nothing says so without
    # warning about an inactive run on its way to finding out.
    if not (want_logs or want_traces or want_tracelens):
        return

    # But once there IS something to do, check for a run BEFORE trimming. The
    # trim redacts and stages up to upload_max_bytes into /tmp, which is often
    # tmpfs, with the GPUs still held -- all of it thrown away a moment later
    # if no run is active. The import is the same one the upload needs.
    import mlflow

    # The same guard _finish_run and _log_run_summary carry: log_artifact is a
    # fluent call resolving through _get_or_start_run(), so uploading with no
    # active run would mint a ghost run and attach this to it.
    if mlflow.active_run() is None:
        logger.warning("[PrimusMLflow] no active run at teardown; artifacts not uploaded")
        return

    if want_logs and not logs_dir:
        logger.debug("[PrimusMLflow] no exp_root; skipping the log upload")

    # The try opens BEFORE the trim, because the trim is the first thing that
    # can create a temp tree. Opening it after left the capping and the trace
    # block outside, so a raise there stranded a full redacted copy of the
    # run's logs in /tmp -- the leak this finally exists to prevent. Every exit
    # past this point, including the "nothing to upload" return, now goes
    # through it, which is why that return needs no cleanup of its own.
    try:
        if want_logs and logs_dir:
            # Trim BEFORE capping, so the cap measures the bytes actually
            # uploaded. Capping first measures whatever an earlier run left in
            # the same workspace and can drop a small this-run slice that was
            # never near the limit. Largest first, because rank 0's log is the
            # big one and the only one worth having if the cap does bite.
            trimmed, log_base = _trim_logs_to_this_run(
                _find_files(logs_dir, _UPLOAD_LOG_PATTERNS), logs_dir, max_bytes
            )
            log_files = capped(trimmed, "log", smallest_first=False)

        trace_dir = None
        trace_files: list = []
        if want_traces:
            trace_dir = _trace_dir(exp_root)
            found = _written_since_install(_find_files(trace_dir, _TRACE_PATTERNS))
            selected = _filter_by_rank(found, ranks)
            if ranks is not None and len(selected) < len(found):
                logger.info(
                    "[PrimusMLflow] %s.upload_ranks keeps %d of %d trace(s); omitted: %s",
                    _SECTION,
                    len(selected),
                    len(found),
                    ", ".join(sorted(os.path.basename(f) for f in found if f not in selected)),
                )
            trace_files = capped(selected, "trace")

        # want_tracelens was read above with the other two. Its ``and exp_root``
        # is what keeps _upload_tracelens from creating a reports directory in
        # the process CWD; it does not replace that function's own guard, and
        # deleting either as redundant re-opens a different hole.
        if not (log_files or trace_files or want_tracelens):
            return

        if log_files:
            logger.info(
                "[PrimusMLflow] uploaded %d log file(s)", _upload_files(mlflow, log_files, log_base, "logs")
            )
    finally:
        # For the EXCEPTION path: the block above can raise out of this
        # function and _finalize's except would swallow it, leaving the tree in
        # /tmp. Guarded on the PATH, not a flag -- log_base is the originals'
        # directory when trimming was skipped, and deleting that would take the
        # run's own logs.
        if log_base != logs_dir:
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
    for suffix in (".pt.trace.json", ".json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
        if name.endswith(suffix + ".gz"):
            # ".gz" is KEPT: stripping it maps rank0.pt.trace.json and
            # rank0.pt.trace.json.gz to one report name, so the second analysis
            # overwrites the first's output and both are uploaded.
            return name[: -len(suffix + ".gz")] + ".gz"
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
    # Declines without an exp_root, as _upload_artifacts does: "tracelens_reports"
    # would otherwise be relative to the process CWD, and a checkout is a CWD.
    # _trace_dir above stays relative by design -- it resolves the profiler's
    # own output directory and must agree with wherever the profiler wrote.
    # That path READS what another component placed; this one creates.
    if not exp_root:
        logger.debug("[PrimusMLflow] no exp_root; skipping TraceLens rather than writing into the CWD")
        return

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

    reports_dir = os.path.join(exp_root, "tracelens_reports")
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
    # Deduped on the way in: a duplicate is capped and uploaded twice. Only
    # this merge can collide, since _strip_trace_suffix keeps ".gz".
    produced.extend(f for f in extra if f not in produced)

    kept, dropped = _cap_total_size(
        produced, options.integer(f"{_SECTION}.upload_max_bytes", _DEFAULT_UPLOAD_MAX_BYTES)
    )
    if dropped:
        logger.warning(
            "[PrimusMLflow] TraceLens upload capped: %d file(s) omitted: %s",
            len(dropped),
            ", ".join(sorted(os.path.basename(d) for d in dropped)),
        )
    if kept:
        logger.info(
            "[PrimusMLflow] uploaded %d TraceLens report file(s)",
            _upload_files(mlflow, kept, reports_dir, "trace_analysis"),
        )


def install(exp_root: Optional[str] = None) -> bool:
    """Wrap the diffusion train loop so the run is tracked end to end.

    ``exp_root`` is the experiment directory; the run's logs are found relative
    to it at teardown. Idempotent: a second call with the wrapper in place is a
    no-op.

    The wrapper is on the CLASS and nothing unwraps it, so being installed does
    not mean the NEXT job wanted tracking -- ``patched_loop`` re-reads the gate.
    install() itself only runs with tracking on, ``_enabled`` being the
    patch condition.

    Two side effects besides wrapping, both per JOB: it records the log offsets
    the ``perf/*`` summary reads from, and on rank 0 empties the peer-failure
    marker directory so this run cannot inherit an earlier verdict. Both are
    keyed on ``_job_in_progress``, set here and cleared in ``patched_loop``'s
    ``finally``, so a job's two ``before_train`` dispatches land inside one job.

    Neither alternative key works: the wrapper flag is per PROCESS and never
    cleared, and ``exp_root`` is backwards for the marker clear -- two jobs
    share ``exp_root/logs/.primus_mlflow_failed/<run id>`` exactly when they
    share an exp_root.

    **Residual:** a job dying in ``recipe.setup()``, before the loop, never
    clears the flag, so a later job in the same process skips both side
    effects. Not reachable under primus-cli, where ``SystemExit(1)`` ends the
    process; a harness that swallows setup failures calls
    ``reset_job_state()``.
    """
    global _exp_root, _job_in_progress, _install_wall
    from nemo_automodel.recipes.diffusion.train import TrainDiffusionRecipe

    _exp_root = exp_root

    # Once per JOB. The second of a job's two before_train dispatches must not
    # move the perf offset -- taking the earlier one leaves the widest margin
    # ahead of the trainer's [PERF] line, which train() emits later still --
    # and must not re-clear markers. A second JOB needs both again, including
    # when it reuses the same exp_root, which is precisely when it would
    # otherwise read the first job's markers as its own.
    if not _job_in_progress:
        _job_in_progress = True
        _snapshot_perf_offsets(_exp_root)
        # Anchor for the "this run only" filter on traces and reports.
        # Backdated a little, or a file written in the same second is ambiguous
        # against a whole-second mtime. Kept out of _snapshot_perf_offsets,
        # which is about log BYTE OFFSETS.
        _install_wall = time.time() - 2.0
        # The RUN MARKER -- unrelated to the peer-failure markers cleared just
        # below, which are files in a directory rather than a line in a log.
        # Design in the _RUN_MARKER_PREFIX block; emitted on EVERY rank because
        # it has to land in the log of the host that wrote it. None at all when
        # the process start is unknown: an install-time marker would cut the
        # file at before_train and drop startup.
        _started = _process_start_unixtime()
        if _started is not None:
            logger.info(_run_marker(_started))
        else:
            logger.warning(
                "[PrimusMLflow] could not read this process's start; logs will be uploaded "
                "untrimmed (still redacted)"
            )
        if os.environ.get("RANK", "0") == "0":
            # stale_only: a peer that crashed before rank 0 got here has
            # already written its marker, and this run needs to read it.
            _clear_peer_failure_markers(_exp_root, stale_only=True)

    if getattr(TrainDiffusionRecipe, _INSTALLED_FLAG, False):
        return True

    # Start from an empty marker directory, because the previous run is not
    # guaranteed to have left one. Two ways it can survive: a peer writing its
    # marker while rank 0 was already clearing (separate processes, no ordering
    # available between them), and a hard kill that ran no cleanup on any rank.
    #
    # A leftover marker is not litter, it is a false report. The directory is
    # keyed on TORCHELASTIC_RUN_ID, which primus-cli leaves as the literal
    # string "none" rather than minting per launch -- so the next run in the
    # same workspace reads the SAME directory, finds a rank that died in a
    # previous job, and tags itself killed_because = peer_rank_failure. Clearing
    # on the way in makes "a marker exists" mean this run, without the directory
    # having to be unique.
    #
    # Rank 0 only, above. Every rank runs install(), and ranks do not start
    # together -- a late rank clearing the directory would erase a marker an
    # earlier one had already written. Rank 0 is also the only rank that reads
    # it.

    original = TrainDiffusionRecipe.run_train_validation_loop

    def patched_loop(self: Any) -> Any:
        global _job_in_progress, _job_boundary

        # Re-read the gate, do not trust the one that installed this wrapper.
        #
        # The wrapper is installed on the CLASS and never removed, and the flag
        # guarding install() is never cleared, so it outlives the job that asked
        # for it. A second job in the same process with enable:false therefore
        # arrives here with tracking off, and without this it would be tracked
        # anyway -- or, if its config carries no `mlflow:` block, die in
        # _start_run with a MLflowConfigError whose message says "enable is
        # true". Both break the off-by-default contract, the second loudly.
        #
        # Returning original(self) before _snapshot_log_offsets is deliberate:
        # _exp_root still holds the INSTALLING job's path, so touching it here
        # would read another job's logs. Nothing else in this wrapper is safe to
        # run for a job that did not ask for it.
        #
        # torch_profiler's wrapper does the same thing for the same reason.
        if not _tracking_on():
            return original(self)

        # At loop entry, which is NOT an empty log: this run has already written
        # its startup, including the [PERF] line, and an earlier run in the same
        # workspace may have written everything before that. Neither contains a
        # [TRAIN] record -- the loop is the only thing that emits those -- so
        # starting the summary's read here excludes both. [PERF] is the reason
        # _perf_offsets is taken separately, back at install time.
        _snapshot_log_offsets(_exp_root)
        try:
            return _tracked_loop(self, original)
        finally:
            # The job is over however it ended, so the NEXT install() is a new
            # job and must redo the per-job setup -- above all the marker
            # clear, which a second job sharing this exp_root depends on. In a
            # finally because every exit matters: FINISHED, FAILED, the
            # untracked path, and the config error that propagates.
            #
            # The boundary moves with it: markers this job's peers wrote are
            # now history, and the next job's install() must drop them.
            _job_in_progress = False
            _job_boundary = time.time()

    def _tracked_loop(self: Any, original: Any) -> Any:
        run = None
        try:
            run = _start_run(self)
        except MLflowConfigError:
            # The one failure that is NOT swallowed, and the only thing
            # separating it from the rest is that it cannot be recovered from
            # by continuing -- see MLflowConfigError. Nothing to finish either:
            # it is raised before config.build(), so no run was ever started.
            raise
        except Exception as exc:
            # Tracking is observability. It does not get to end a training run.
            logger.warning("[PrimusMLflow] setup failed, continuing untracked: %s", exc)
            # config.build() may already have started the run before whatever
            # failed next. Leaving it open means MLflow's atexit closes it
            # FINISHED -- an empty run claiming success, which is worse evidence
            # than no run at all.
            _finish_run("FAILED")
            run = None

        if run is None:
            # Untracked: every non-rank-0 process, and rank 0 when setup failed.
            # It still has to record its own crash. This is the ONLY place it
            # can -- see _record_own_failure.
            try:
                return original(self)
            except BaseException as exc:
                _record_own_failure(exc)
                raise

        try:
            result = original(self)
        except BaseException as exc:
            # FAILED covers what an excepthook cannot see: an exception caught by
            # a caller, and KeyboardInterrupt, which would otherwise land as
            # FINISHED. The summary is published here too -- a run that died
            # mid-training still has the steps it did complete worth recording.
            # The marker is written BEFORE _finalize, which clears the directory.
            _record_own_failure(exc)
            _finalize(_exp_root, "FAILED")
            raise
        _finalize(_exp_root, "FINISHED")
        return result

    # Declare the wrap, so a reversed 60/70 ordering fails loudly. Without it
    # deferred_host_sync's source rewrite simply cannot see `original` through
    # the closure and fails as a patch error the run carries on past -- the host
    # syncs quietly stop being deferred. With it, deferred_host_sync raises its
    # own explicit "must be installed first" error instead. The flag belongs to
    # the profiler but means "this method is already wrapped", which is exactly
    # what is true here; deferred_host_sync is its only reader.
    setattr(patched_loop, LOOP_WRAPPED_FLAG, True)
    TrainDiffusionRecipe.run_train_validation_loop = patched_loop
    setattr(TrainDiffusionRecipe, _INSTALLED_FLAG, True)
    return True


def reset_job_state() -> None:
    """Forget that a job is in progress.

    ``install()`` does its per-job setup once and ``patched_loop``'s
    ``finally`` clears the flag, so a job dying in ``recipe.setup()`` never
    clears it and the next job in the same process skips the perf-offset
    snapshot and the marker clear.

    Not reachable under primus-cli, where ``SystemExit(1)`` ends the process;
    a harness that swallows setup failures calls this between jobs.
    """
    global _job_in_progress

    _job_in_progress = False


def _uninstall_killed_handler() -> None:
    """Put the previous SIGTERM handler back. Safe to call when none was ours.

    The handler is per RUN, not per process: once the run has ended there is
    nothing for it to mark, and leaving it installed means a SIGTERM during
    teardown -- or in a later job in the same process -- still goes through a
    frame that clamps MLflow's HTTP timeouts and reads this run's exp_root.
    """
    global _previous_sigterm

    if _previous_sigterm is None:
        return
    try:
        current = signal.getsignal(signal.SIGTERM)
        # Only ours comes back out. Anything installed over the top belongs to
        # whoever put it there.
        if getattr(current, "_primus_mlflow_killed_handler", False):
            signal.signal(signal.SIGTERM, _previous_sigterm)
    except (ValueError, TypeError) as exc:  # pragma: no cover - off the main thread
        logger.debug("[PrimusMLflow] could not restore the previous SIGTERM handler: %s", exc)
    finally:
        _previous_sigterm = None


def _finalize(exp_root: Optional[str], status: str) -> None:
    """Log the run summary, upload the artifacts, then end the run with ``status``.

    Order matters twice. ``mlflow.log_metrics`` and ``mlflow.log_artifact`` both
    need an active run, so anything after ``end_run`` would silently record
    nothing -- which is why ``_finish_run`` is last. And the summary is
    published BEFORE the upload: the upload's log trim reads the same files the
    summary parses, and doing it the other way round would attach a log that
    stops just short of the summary's own "logged run summary over N windows"
    line, so the artifact would not show the work the metrics describe.

    Independently guarded. An artifact upload that fails must still let the run
    end with the right status, and a summary that fails must not cost the logs.
    """
    try:
        _log_run_summary(exp_root)
    except Exception as exc:
        logger.warning("[PrimusMLflow] run summary failed: %s", exc)
    try:
        _upload_artifacts(exp_root)
    except Exception as exc:
        logger.warning("[PrimusMLflow] artifact upload failed: %s", exc)
    _clear_peer_failure_markers(exp_root)
    _finish_run(status)


def _tracking_on() -> bool:
    """Whether tracking is on RIGHT NOW. Never raises, however bad the value is.

    Read twice, and both matter: as the patch condition, deciding whether to
    install, and inside the installed wrapper, deciding whether THIS job is
    tracked -- the wrapper outlives the job that installed it.

    Takes no context so the wrapper can call it; ``_enabled`` is the
    condition-shaped adapter and the only reason the two are separate.
    """
    try:
        return options.flag(f"{_SECTION}.enable", False)
    except Exception as exc:
        logger.warning(
            "[PrimusMLflow] %s.enable is not a boolean (%s); tracking is OFF for this run", _SECTION, exc
        )
        return False


def _enabled(ctx: PatchContext) -> bool:
    """Whether to install. Never raises, however bad the value is.

    A patch CONDITION is not an ordinary call site: ``run_patches`` evaluates
    ``applies_to`` OUTSIDE its per-patch try, so an exception here does not
    skip this patch, it aborts the whole backend's sweep with a traceback that
    never mentions patches -- ``primus_mlflow.enable: maybe`` taking FP8,
    attention and host-sync with it. Failing loudly on a bad value is right;
    failing loudly over there is not, so the value is reported and read as off,
    the safe reading for a feature that contacts a server when on.

    The reading is ``_tracking_on``, shared with the wrapper so the two cannot
    disagree about what "enabled" means.
    """
    return _tracking_on()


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
    """Install the wrapper. The missing-config check is NOT here, deliberately.

    This dispatch runs before ``recipe.setup()``, so a check here would fail
    minutes of construction earlier than ``_start_run`` does -- but the
    patch-runner contract makes that unworkable. ``run_patches`` catches
    ``Exception`` from ``apply`` and re-raises only under ``stop_on_error``,
    which ``AutoModelPretrainTrainer`` does not pass, so a raise here is logged
    as a failed patch and the launch carries on untracked: the outcome
    MLflowConfigError exists to prevent. Changing that would mean making every
    automodel patch fail the launch, which is not this patch's call.

    So the check stays at ``_start_run``, the first point that can stop the
    job. The cost is the setup time; the alternative is no failure at all.
    """
    install(exp_root=getattr(ctx.extra.get("primus_config"), "exp_root_path", None))
