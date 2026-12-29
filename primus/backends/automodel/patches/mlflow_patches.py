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

* **Provenance** -- what produced the run: argv, Primus's commit and submodule
  pins, the repos checked out beside it, the ROCm and RCCL versions actually
  linked, and the filtered environment. Upstream logs the recipe config; it does
  not know what a training image is.
* **What actually installed** -- the applied and failed patch ids. A gate set
  true whose patch then raised still reads true in the config, so the two are
  recorded separately.
* **A KILLED handler** -- the FAILED excepthook comes from ``MLflowConfig.build``,
  but the SIGTERM path is wired per-recipe and diffusion has no such wiring. It
  also says WHY, since a peer rank's crash and a cancellation arrive alike.
* **A ``perf/*`` run summary** -- mean step time, harmonic-mean samples/s/GPU and
  peak memory, parsed from the run's own log after the loop returns. Reading the
  log afterwards costs the run nothing and cannot perturb what it measures.

Gated on ``primus_mlflow.enable``, false by default: a Primus run must not start
contacting a tracking server because this module exists. The gate is the patch
``condition`` rather than an early return, so a disabled run reads as "skipped" in
the run log instead of "✓ Applied" -- which would claim a run was tracked when
nothing was. Turning the gate on for a config with no ``mlflow:`` block raises
``MLflowConfigError`` rather than falling back to untracked, which is the same
claim reached from the other direction: only the ``*_mlflow`` module configs
extend ``mlflow.yaml`` -- two of twelve -- so on the other ten the gate alone
tracks nothing.

**Why the loop is wrapped rather than split across two phases.** Not because
``after_train`` never fires -- ``_run_trainer_lifecycle`` does dispatch it for
every backend. It fires only after ``trainer.train()`` RETURNS, so a teardown
patch registered there runs on exactly the runs that did not need it and is
skipped on every crash, OOM and cancellation. Those are the runs whose status
has to be right. Wrapping ``run_train_validation_loop`` keeps setup and teardown
together and puts teardown on the exception path too.
``torch_profiler_patches`` wraps the same method for the same reason.

**Two config blocks, deliberately.** ``mlflow:`` is AutoModel-native, consumed by
``RecipeConfig.mlflow`` (experiment, tracking URI, tags, resume); it must reach
AutoModel, so it is *not* a ``primus_`` section and may hold only ``MLflowConfig``
fields -- an unknown key there is a ``TypeError`` at config build.
``primus_mlflow:`` holds what AutoModel has no concept of (the gate, the summary
policy, the environment allow-list) and is stripped before AutoModel sees it.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import shutil
import signal
import sys
import time
from importlib import metadata
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from primus.backends.automodel import options
from primus.backends.automodel.profiling.torch_profiler import LOOP_WRAPPED_FLAG
from primus.core.patches import PatchContext, patch_results, register_patch
from primus.core.utils.git_metadata import collect_git_metadata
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

    Its own type because ``patched_loop`` deliberately swallows everything else
    ``_start_run`` raises -- tracking is observability and does not get to end a
    training run -- and that rule is about a server being down or a network
    being slow, which are transient and leave the training itself fine. This is
    neither: it is deterministic, it fails identically on every launch, and
    "continuing untracked" is the exact outcome the caller asked not to have.

    Raised at loop entry, which is the first point that can stop the job rather
    than the earliest point the problem is visible -- see ``apply``. No training
    step runs, but ``recipe.setup()`` has already built the model and the
    dataloader, so the failure does cost that time.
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
    ``compute_dtype`` -- that stays bfloat16 on an FP8 run because Turbo swaps
    nn.Linear internals while the surrounding compute stays bf16, leaving all
    three dtype fields identical across a BF16/FP8 pair.

    Most-aggressive first: a run with mxfp4 and fp8 both on is doing mxfp4.

    There are TWO Transformer-Engine-versus-Turbo pairs here and they are
    resolved by different rules, so neither paragraph below applies to the
    other pair:

    * **Within mxfp4**, the quantization selector decides: ``te_mxfp4_linear``
      registers precedence 30 against ``_fp4_common``'s 20, so with both
      requested TE is the backend that installs, and the detail names it.
      Naming the other would name a gate that did not run.

      No shipped config turns mxfp4 on, so this branch is covered by unit
      tests and has never run end to end. Worth knowing before trusting an
      mxfp4 label from a hand-written config: the derivation and the entity
      key are tested, the kernels reporting through them are not.
    * **Within fp8**, nothing decides, because the combination is not meant to
      exist: ``fp8_linear.py`` says to leave ``model.transformer_engine_fp8``
      off with the swap, ``_common.py`` warns at runtime when both are set,
      and no shipped config sets both. The Turbo gate is read first purely so
      the label is deterministic -- a tie-break, not a finding about which
      kernel wins.

    **Every low-precision gate has to be read here, including the ones that are
    not Primus's.** A gate this does not know about falls through to the else
    and the run reports ``compute_dtype`` -- which is bfloat16 on every
    low-precision run, so the output is not "unknown" but a confident, wrong
    "bf16". ``model.transformer_engine_fp8`` is AutoModel's own, set by a
    shipped recipe, and was missed for exactly that reason: it is spelled under
    ``model.`` rather than ``primus_*``, so it did not look like a gate.

    Wrong here is wrong three times over: the ``precision`` params, the
    ``precision`` TAG that the MLflow UI filters on, and the logged-model
    entity, whose key is built from this result -- so a TE-FP8 run would adopt
    the bf16 entity and that entity would then claim a precision no run of it
    used.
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
    ``strip_primus_keys`` removed every ``primus_*`` section -- so without this an
    FP8 run and a BF16 run log identical inputs, and a stale config running with
    every fusion silently off still looks like a real number. ``primus__`` (double
    underscore) matches the ``env__``/``pkg__`` convention and cannot collide with
    AutoModel's flattened config keys.

    These are Primus's own settings rather than the environment, so the
    allow-list does not apply. A site that puts a token in a ``primus_*``
    section -- a tracking URI with embedded credentials is the realistic case
    -- is caught at the publish gate rather than here; see ``_publishable``.
    Returns raw values, so a caller using this for anything but publishing
    sees what the config actually holds.

    Note these are the gates as CONFIGURED. What actually installed is a
    separate question and a separate param set -- see ``_patch_result_params``.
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

    Separate from the gate settings because they answer different questions and
    can disagree. A gate set true whose patch then RAISED still reads true in
    ``_primus_section_params`` -- ``run_patches`` logs the failure and the run
    carries on -- so a config recorded from the gates alone reports a fusion as
    on when it never installed. ``deferred_host_sync`` is the live example: it
    fails exactly that way when something wraps the loop before it.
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

    ``detail`` is part of the KEY too, and that is the point rather than a
    nicety. ``precision`` is "mxfp4" for BOTH the Transformer Engine and the
    Turbo swap -- different kernels with different numerics -- so keying on it
    alone shares one entity between them. Note that splitting the detail string
    is not enough on its own: the label is then right while the entity is
    still shared, because the key is what decides reuse.

    ``attention`` is part of the KEY, not decoration. ``fp8_attention`` is a
    gate independent of the linears, so a run with FP8 attention and bf16
    linears derives ``precision='bf16'`` -- and keying on precision alone made
    it adopt the plain-bf16 entity, which then claimed bf16 for a run that did
    not use it throughout. That is the failure ``_derive_precision``'s own
    docstring describes for TE-FP8, reached by a different route. Latent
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
                because the stored params went through the same gate. A value
                the gate drops or truncates is not equal to its raw form, so
                comparing raw would miss the entity and mint a duplicate.

                `variant` is in the key because the entity carries it: without
                it a run from checkpoint B adopts checkpoint A's entity and the
                Models page reports the wrong checkpoint.

                `.get` on both sides, so a param absent here and absent there
                match -- which is how a bf16 entity, carrying no
                precision_detail, keeps matching.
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

    Keyed by ``TORCHELASTIC_RUN_ID``, and that key is NOT unique per launch
    here, which is worth stating plainly because the name suggests otherwise.
    torchrun mints a fresh id when it generates one, but under primus-cli the
    variable arrives as the literal string ``"none"`` -- measured, and visible
    in the path, which ends ``.primus_mlflow_failed/none/``. So every run in a
    workspace shares one directory, and a marker outliving its run would be
    read as this run's.

    What makes that safe is the clear at ``install()``, not the key: rank 0
    empties the directory on the way in, so "a marker exists" means this run.
    The key is kept because it costs nothing and does separate runs wherever
    torchelastic does supply a real one.

    None when the variable is absent, which means the process was not started
    by torchrun and therefore has no peers to be killed by. The mechanism is
    skipped entirely rather than guessing.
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
    unwinding, and the agent only signals the survivors after it has exited.

    Best-effort -- a failure to record a failure must not replace the exception
    on its way out.

    A cancellation is not a rank failure, so KeyboardInterrupt and SystemExit
    write nothing. Ctrl-C on an interactive torchrun raises KeyboardInterrupt
    on EVERY rank, and a marker from each has rank 0 report killed_because =
    peer_rank_failure naming ranks that were cancelled alongside it -- the one
    distinction these markers exist to draw, inverted.
    The run is still recorded FAILED by the caller; only the peer-facing note
    is withheld.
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

    ``stale_only`` keeps markers written since this process started, and is
    what ``install()`` passes. Ranks do not start in lockstep: a fast peer can
    crash and write its marker before rank 0 has reached ``install()`` at all,
    and an unconditional clear there erases it, leaving rank 0 to report
    ``killed_because = external`` for what was a peer failure. Comparing
    against ``_job_boundary`` keeps that marker while still dropping anything
    a PREVIOUS job left in the same directory, which is what the clear is for
    -- the directory is keyed on ``TORCHELASTIC_RUN_ID``, which primus-cli
    leaves as the literal string "none", so every run in a workspace shares it.

    This is a local clock comparison against local files, not a cross-host one:
    without shared storage each node reads only its own markers anyway, and
    with it the surviving window is the few seconds between a peer's crash and
    rank 0's install.

    No disarm flag is needed WITHIN a process: this rank writes its marker in
    ``_tracked_loop``, on the way INTO ``_finalize``, and never after it. The
    signal handler clears markers but never writes one -- a cancelled run has
    no failure of its own to record.

    Across ranks it is a race, and saying otherwise would overstate it. Rank 0
    clears here while a slower peer may still be in ``_record_own_failure``,
    whose ``makedirs(exist_ok=True)`` then puts the directory back with a
    marker in it. No ordering is available to close that: the peers are
    separate processes being torn down concurrently, and rank 0 cannot wait for
    them inside a signal handler it has ~30s to leave. What makes the residue
    harmless is the clear at ``install()`` -- the next run starts by removing
    this directory, so a late marker is dropped before anything reads it rather
    than being attributed to a run that had no peer failure at all.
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
    attempted. Each tag is a separate HTTP call, so a per-request timeout alone
    bounds each one and nothing in aggregate; against an unreachable server the
    three calls here would spend three timeouts in a row. Checked BETWEEN calls
    rather than inside one, which is the per-request timeout's job. Tags are
    evidence about the run, not the run's status -- abandoning them half-written
    costs a detail, whereas overrunning the caller's budget costs the status
    itself.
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

    **What KILLED actually means here, which is wider than "someone cancelled
    it".** Measured on a 2-process torchrun: rank 1 raising a RuntimeError exits
    1, and rank 0 then receives SIGTERM rather than any exception -- so a peer
    rank's OOM is recorded by rank 0, which owns the run, as KILLED. A scancel,
    a ``docker stop`` and a peer rank's crash are indistinguishable in the
    status alone. The ``primus/terminated_by`` tag says which signal ended it;
    the peer's own traceback is in the run's logs.

    **Not covered at all:** a failure before the loop starts -- a setup OOM, a
    bad config -- because ``_start_run`` is called from ``patched_loop``. There
    is no run to mark, and no run appears in the experiment.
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

    The single exit, so a source added later is screened without anyone
    wiring it up. Per-source screening cannot offer that: a credential reaches
    the server through whichever source nobody remembered, and
    ``--overrides mlflow.tracking_uri=https://user:<token>@host`` is redacted
    in the config blob and dropped from ``env__*`` only to be published whole
    as ``run__argv``.

    ``collect_env_params`` keeps its own filtering -- it is public, and the
    allow-list plus backstop is what it promises any caller. Screening twice is
    idempotent; this gate only guarantees nothing is screened zero times.

    Tags go through here too, for a reason worth recording: they were once
    exempted as "derived constants", and two of the three are not --
    ``precision_detail`` embeds the TE recipe name verbatim, and ``precision``
    is ``compute_dtype`` passed through unmapped for any dtype the map does
    not name. An exemption argued from a property the values do not have is
    how a single-exit invariant stops being one.

    Not covered, so the guarantee is not overread: the resolved config, which
    AutoModel logs itself rather than through this dict (``redact_sensitive``
    handles that one).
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
    ``mlflow_utils``. Two reasons, both of which ``to_dict`` gets wrong:

    * It renders ``_target_`` and ``*_fn`` as dotted path strings. ``to_dict``
      leaves the live object, so the flattener stringifies it -- a class gives
      a stable but unreadable ``<class 'torch.optim.adamw.AdamW'>``, and a
      FUNCTION gives ``<function ... at 0x7f...>``, which differs between two
      byte-identical runs and breaks the comparison view that is most of the
      reason to log a config at all.

    * ``redact_sensitive`` covers this blob. It is handed to ``build()``, which
      logs it without passing through ``looks_like_secret`` -- and it contains
      ``mlflow.tracking_uri``, exactly the credential-bearing-URI shape the
      value-side filter exists for.

    Falls back to ``to_dict`` on an AutoModel too old to have it, because a
    config logged imperfectly beats a run logged without one.
    """
    if hasattr(cfg, "to_yaml_dict"):
        try:
            return cfg.to_yaml_dict(use_orig_values=True, redact_sensitive=True)
        except Exception as exc:
            logger.warning("[PrimusMLflow] to_yaml_dict failed, falling back to to_dict: %s", exc)
    return cfg.to_dict() if hasattr(cfg, "to_dict") else None


def _loggable_params(params: Dict[str, str], run: Any, config: Any) -> Dict[str, str]:
    """Drop params the run already carries. Only matters on a resumed run.

    MLflow params are write-once and ``log_params`` is ONE batch: a single
    rejected key fails the whole call, so on a resume the launch-specific
    values that always differ -- MASTER_PORT, SLURM_JOB_ID, run__argv, the
    patch lists -- would cost every other param too. The run would resume with
    no provenance for the launch that resumed it, reported as one warning.

    Not asked on a fresh run: the run was just created, so nothing can clash,
    and this would be a network round trip on the startup path that rank 0 pays
    while every other rank waits at the first collective.

    If the lookup fails, send everything. A rejected batch loses provenance;
    refusing to send anything loses the same provenance and the diagnosis.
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

    MLflow's atexit handler defaults to FINISHED, so a run that ended badly is
    indistinguishable from one that did not unless the status is set here. That
    distinction is the whole point of tracking: evidence that says a crashed run
    succeeded is worse than no evidence.

    The SIGTERM handler comes down with the run, on every path, which is why
    that happens here rather than in ``_finalize``. ``_tracked_loop``'s
    setup-failure branch ends the run FAILED and then trains UNTRACKED, never
    reaching ``_finalize`` -- and a handler left installed there would, on a
    later SIGTERM, clamp MLflow's HTTP timeouts, read the dead run's exp_root
    and clear the peer-failure markers of a run that is still going.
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

    By identity, not name, because the name does not survive the run: Primus's
    file sinks rotate at 10 MB (``add_file_sink``'s default) and loguru rotates
    by RENAMING the full file to ``info.<timestamp>.log``, opening a fresh
    ``info.log``. The inode follows the content across that rename.

    A file that appears later is absent here and reads from offset 0, which is
    correct: all of it belongs to this run.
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

    Two guards, both for the same failure: a stale offset that seeks past EOF
    reads nothing and publishes NO metrics at all, with no warning -- and it is
    the long runs, the ones worth measuring, that rotate. So the lookup is by
    inode (which survives loguru's rename), and an offset beyond the file's
    current end is discarded rather than used.

    DISCARDED, not clamped to the size. Clamping to ``st_size`` seeks to EOF,
    which is the very outcome the guard exists to prevent -- it reads nothing
    and publishes an empty summary, silently. The case is a file that shrank
    while keeping its inode: logrotate with ``copytruncate``, or a ``: >
    info.log`` mid-run. loguru's own rotation renames, which gives the fresh
    file a NEW inode and a 0 offset by the lookup above, so this branch is not
    the one that handles loguru -- it handles truncation in place, and the
    whole file then belongs to this run.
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
    cannot disagree. Inherits that parser's precision floor: a
    ``samples_per_sec_per_gpu`` logged at ``%.2f`` quantises to a relative error
    that grows as throughput falls, which bounds how tight a regression
    threshold on this number can be. Work it out for the run in hand.

    TFLOP/s per GPU is READ from the ``[PERF]`` line the trainer emits
    (``primus_perf.emit_model_tflops``, on by default); this module never emits
    one itself, so it reports what the trainer measured or nothing. With the
    option off, or no FLOPs formula for the model, there is no line to read and
    the metric is omitted rather than guessed.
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


def install(exp_root: Optional[str] = None) -> bool:
    """Wrap the diffusion train loop so the run is tracked end to end.

    ``exp_root`` is the experiment directory; the run's logs are found relative
    to it at teardown. Idempotent: a second call with the wrapper already in
    place is a no-op, so two jobs in one process do not nest wrappers.

    The wrapper outlives the job that installed it -- it is on the CLASS, and
    nothing unwraps it -- so being installed does not mean the NEXT job wanted
    tracking. ``patched_loop`` re-reads the gate for that; see the comment
    there. install() itself only runs with tracking on, because ``_enabled`` is
    the patch condition.

    Has two side effects besides wrapping, and both are per JOB rather than
    per process: it records the log offsets the ``perf/*`` summary reads from,
    and on rank 0 it empties the peer-failure marker directory so this run
    cannot inherit an earlier one's verdict.

    Keyed on ``_job_in_progress``, which is set here and cleared in
    ``patched_loop``'s ``finally``. The boundary is the loop, so both of a
    job's two ``before_train`` dispatches land inside one job.

    Neither the wrapper flag nor ``exp_root`` can stand in for it. The wrapper
    flag is per PROCESS and never cleared, so a second job reads it as "already
    done". ``exp_root`` is backwards for the marker clear: the directory is
    ``exp_root/logs/.primus_mlflow_failed/<run id>``, so two jobs share it
    exactly when they share an exp_root -- the case where a key on exp_root
    says to skip.

    **Residual: a job that dies before the loop never clears the flag.** The
    order is install() -> ``recipe.setup()`` -> the loop, and setup builds the
    model and the dataloader, so a setup OOM skips ``patched_loop`` entirely
    and the flag stays set. A later job in the SAME process would then skip
    both side effects.

    Not reachable under primus-cli, which is why it is documented rather than
    engineered around: ``primus/cli/main.py`` catches the exception and raises
    ``SystemExit(1)``, so the process ends and there is no later job. It is
    reachable from a harness that swallows a setup failure and starts another
    job in-process. If one appears, give it a reset rather than widening the
    key -- both of the keys above failed by trying to infer the boundary.
    """
    global _exp_root, _job_in_progress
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

    ``install()`` does its per-job setup once and ``patched_loop``'s ``finally``
    clears the flag, so a job that dies in ``recipe.setup()`` -- before the loop
    -- never clears it, and the next job in the same process would skip the
    perf-offset snapshot and the marker clear.

    Not reachable under primus-cli, where ``primus/cli/main.py`` raises
    ``SystemExit(1)`` and the process ends. A harness that swallows a setup
    failure and starts another job in-process should call this between jobs.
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
    """Log the run summary, then end the run with ``status``.

    Order matters: ``mlflow.log_metrics`` needs an active run, so publishing
    after ``end_run`` would silently record nothing.
    """
    try:
        _log_run_summary(exp_root)
    except Exception as exc:
        logger.warning("[PrimusMLflow] run summary failed: %s", exc)
    _clear_peer_failure_markers(exp_root)
    _finish_run(status)


def _tracking_on() -> bool:
    """Whether tracking is on RIGHT NOW. Never raises, however bad the value is.

    Read at two different times and both matter: once as the patch condition,
    deciding whether to install, and again inside the installed wrapper, where
    it decides whether this job is tracked. The second read exists because the
    wrapper outlives the job that installed it -- see ``patched_loop``.

    Takes no context so the wrapper can call it. ``_enabled`` is the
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

    A patch CONDITION is not an ordinary call site. ``Patch.applies_to`` calls
    it unguarded, and ``run_patches`` evaluates applies_to OUTSIDE its
    per-patch try -- so an exception here does not skip this patch, it aborts
    the whole backend's sweep, with a traceback that never mentions patches.
    ``primus_mlflow.enable: maybe`` would take FP8, attention and host-sync
    with it.

    Failing loudly on a bad value is right; failing loudly over there is not.
    So the value is reported here and read as off, which is the safe reading
    for a feature that is off by default and contacts a server when on.

    The reading itself is ``_tracking_on``, shared with the wrapper so the two
    cannot drift into disagreeing about what "enabled" means.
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
    minutes of model and dataloader construction earlier than ``_start_run``
    does. What makes that unworkable is the patch-runner contract:
    ``run_patches`` catches ``Exception`` from ``apply`` and re-raises only
    under ``stop_on_error``, which ``AutoModelPretrainTrainer`` does not pass.
    A raise here is therefore logged as a failed patch and the launch carries
    on untracked -- the outcome MLflowConfigError exists to prevent -- and the
    only way to change that is to make every automodel patch fail the launch,
    which is not this patch's call to make.

    So the check stays at ``_start_run``, the first point that can actually
    stop the job. The cost is the setup time; the alternative is not an earlier
    failure but no failure at all.
    """
    install(exp_root=getattr(ctx.extra.get("primus_config"), "exp_root_path", None))
