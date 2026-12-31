###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Primus lifecycle wrapper (setup / init / train) around :class:`TrainerLoop` for ``impl: diffusers``."""

from __future__ import annotations

import inspect
import logging
import os
import sys
from typing import Any, Callable, NamedTuple

from primus.backends.diffusion.diffusers import options, registry
from primus.backends.diffusion.diffusers.args import (
    normalize_backend_args,
    validate_public_keys,
)
from primus.backends.diffusion.diffusers.attention import varlen
from primus.backends.diffusion.diffusers.compile.config import (
    check_moe_fullgraph as compile_check_moe_fullgraph,
)
from primus.backends.diffusion.diffusers.data import (  # noqa: F401  (declares its options)
    config as _data_config,
)
from primus.backends.diffusion.diffusers.data import lookahead
from primus.backends.diffusion.diffusers.distributed.ep import EpConfig, ep_degree
from primus.backends.diffusion.diffusers.distributed.ep import (
    validate_ep as ep_validate,
)
from primus.backends.diffusion.diffusers.distributed.ep import (
    validate_expert_backend as ep_validate_expert_backend,
)
from primus.backends.diffusion.diffusers.distributed.ep import (
    validate_router as ep_validate_router,
)
from primus.backends.diffusion.diffusers.distributed.pp import PpConfig, pp_degree
from primus.backends.diffusion.diffusers.distributed.pp import (
    validate_pp as pp_validate,
)
from primus.backends.diffusion.diffusers.distributed.slice_engine import slice_config
from primus.backends.diffusion.diffusers.distributed.tp import (
    tp_degree,
    tp_sequence_parallel,
)
from primus.backends.diffusion.diffusers.distributed.tp import (
    validate_tp as tp_validate,
)
from primus.backends.diffusion.diffusers.distributed.tp import (
    validate_tp_sequence_parallel as tp_validate_sequence_parallel,
)
from primus.backends.diffusion.diffusers.interface import (
    FLAG_REQUESTS,
    PrimusDiffusionModel,
    as_degree,
    as_flag,
)
from primus.backends.diffusion.diffusers.perf import policy as perf_policy
from primus.backends.diffusion.diffusers.protocols import extension_points
from primus.backends.diffusion.diffusers.resilience import config as resilience_config
from primus.backends.diffusion.diffusers.trainer.data_source import (
    build_data_source,
    provides_pairs,
)
from primus.core.base_module import BaseModule
from primus.core.trainer.base_trainer import BaseTrainer
from primus.core.utils.module_utils import log_rank_0

_LOG = logging.getLogger(__name__)

options.declare(
    "primus_diffusion_objective",
    "name",
    "profile",
    "timestep_draw",
    "timestep_scheme",
    "shift",
    "logit_mean",
    "logit_std",
    "weighting",
)

#: Sections the trainer loop does not read. They are validated (a typo still fails) but only matter to the code
#: that reads them; setting one in a trainer run logs a warning once.
_NO_TRAINER_CONSUMER = {
    "primus_diffusion_sampler": "the sampler is built by the RL / engine API (DiffusersEngine(sampler=...), "
    "samplers.factory.build_sampler); the trainer loop samples only for primus_diffusion_validation"
}


class KeyRefusal(NamedTuple):
    """One option key that setup refuses with some parallelism axes (and with LoRA), before any model is built.

    ``key`` is the option path, read by name: no model package is imported for it. ``family`` is the model family of
    the key; it selects the reason given for a tensor or pipeline refusal. ``axes`` are the ``parallelism`` keys that
    refuse it when their degree is above 1. ``on`` says whether the key is on (a reader may itself raise for a
    missing dependency). ``lora`` also refuses it with ``primus_diffusion_lora.rank > 0``, giving ``lora_why`` as the
    reason when it is set."""

    key: str
    family: str
    axes: "tuple[str, ...]"
    on: Callable[[], bool]
    lora: bool = False
    lora_why: str = ""


#: ``parallelism`` key -> (name used in the message, reason by key family). A family without a reason gets none.
_REFUSED_AXES = {
    "sp_size": ("context", {}),
    "tp_size": (
        "tensor",
        {
            "wan": "tensor parallelism shards the q/k/v weights these keys keep or fuse",
            "flux": "tensor parallelism shards the projection and MLP weights these keys fuse or hand to fused ops",
        },
    ),
    "pp_size": (
        "pipeline",
        {
            "wan": "pipeline stages run only a slice of the blocks and are not tested with them",
            "flux": "pipeline stages run only a slice of the blocks and are not tested with them",
        },
    ),
}

#: The Flux fused-op keys (``primus_diffusion_flux.<name>``), read by name: no Flux import for other models.
FLUX_FUSED_KEYS = (
    "fused_qkv",
    "fused_gelu",
    "fused_adaln",
    "fused_adaln_dual",
    "fused_qk_norm_rope",
    "fused_ln_modulate_bwd",
    "fused_mlp",
    "fused_single_mlp",
    "fused_gated_residual",
    "fused_bias_colsum",
    "joint_single_stream",
    "fused_attn_out_bias",
    "fused_linear1",
)


def wan_key_refusals() -> "tuple[KeyRefusal, ...]":
    """The Wan projection and fused-op keys and the Flux fused-op keys that setup refuses with a parallelism axis (and with
    LoRA), one row per key. The axes are read by name, like ``sp_size``. A refusal lifts only together with a CPU parity test
    of the key under that axis. (The name is the table's first family; the Flux rows joined it when their PRs merged, in place
    of a second check.)"""
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    all_axes = ("sp_size", "tp_size", "pp_size")
    return (
        KeyRefusal(
            "primus_diffusion_parallel.keep_qkv_outputs", "wan", all_axes, selective_ac.keep_qkv_option
        ),
        KeyRefusal(
            "primus_diffusion_wan.fused_qkv",
            "wan",
            all_axes,
            lambda: options.flag("primus_diffusion_wan.fused_qkv", False),
            lora=True,
            lora_why="a LoRA on the fused to_qkv is a different adapter and cannot be exported to diffusers LoRA names",
        ),
        *(
            KeyRefusal(
                f"primus_diffusion_wan.{name}",
                "wan",
                all_axes,
                lambda name=name: options.flag(f"primus_diffusion_wan.{name}", False),
                lora=True,
                lora_why="a LoRA wrapper replaces the patch embedding and proj_out modules the head/tail forward reads",
            )
            for name in ("patch_embed_linear", "compile_head_tail")
        ),
        # without AC or without the Turbo op the reader fails; context and pipeline parallelism are refused here (a stage
        # forward walks only its slice of ``model.blocks``, which may hold placeholders); tensor parallelism is refused at
        # build, on the DTensor weights (``ffn_down_fused.check_blocks``)
        KeyRefusal(
            "primus_diffusion_wan.ffn_down_fused",
            "wan",
            ("sp_size", "pp_size"),
            selective_ac.ffn_down_fused_option,
        ),
        *(
            KeyRefusal(
                f"primus_diffusion_flux.{name}",
                "flux",
                all_axes,
                lambda name=name: options.flag(f"primus_diffusion_flux.{name}", False),
                lora=True,
                lora_why=(
                    "a LoRA on the fused to_qkv is a different adapter and cannot be exported to diffusers LoRA names"
                    if name == "fused_qkv"
                    else ""
                ),
            )
            for name in FLUX_FUSED_KEYS
        ),
    )


def refuse_keys(
    rows: "tuple[KeyRefusal, ...]", parallelism: Any, lora_on: bool, pp_degree: "int | None" = None
) -> None:
    """Raise ``ValueError`` for the first key in ``rows`` that is on with LoRA or with a refused parallelism axis.

    ``pp_degree`` is the pipeline degree of the run when it is not ``parallelism.pp_size`` (``DiffusersTrainer._pipeline_degree``:
    a slice run has ``pp_size: 1`` and plays one rank of an emulated pipeline, which refuses what a real pipeline refuses).
    """
    for row in rows:
        if not row.on():
            continue
        if row.lora and lora_on:  # also refused by the build hook; this fails at setup
            raise ValueError(
                f"{row.key} is not supported with LoRA (primus_diffusion_lora.rank > 0)"
                + (f": {row.lora_why}" if row.lora_why else "")
            )
        for axis in row.axes:
            degree, where = int(parallelism.get(axis, 1) or 1), f"parallelism.{axis} > 1"
            if axis == "pp_size" and pp_degree is not None and pp_degree > degree:
                degree, where = (
                    pp_degree,
                    f"a slice run of a pipeline of {pp_degree}: primus_diffusion_pp.virtual",
                )
            if degree > 1:
                name, reasons = _REFUSED_AXES[axis]
                why = reasons.get(row.family)
                raise ValueError(
                    f"{row.key} is not supported with {name} parallelism ({where}) yet"
                    + (f": {why}" if why else "")
                )


def resolve_objective_name(stage: str, data_source_name: str) -> str:
    """The objective ``primus_diffusion_objective.name`` selects, checked against the stage, the options and the
    data source. ``sft`` and ``pretrain`` are flow matching; ``posttrain`` must name its objective explicitly;
    ``dpo`` needs a LoRA run (adapter-off reference) and a source that yields preference pairs."""
    from primus.backends.diffusion.diffusers.objectives.factory import (
        objective_names,
        objective_stages,
    )
    from primus.backends.diffusion.diffusers.objectives.profiles import (
        check_profile_name,
    )

    explicit = options.string("primus_diffusion_objective.name", "")
    if stage == "posttrain" and not explicit:
        raise ValueError(
            "stage: posttrain needs an explicit primus_diffusion_objective.name "
            f"({'|'.join(objective_names())}); use stage: sft for plain flow matching"
        )
    name = explicit or "flow_matching"
    if name not in objective_names():
        raise ValueError(
            f"primus_diffusion_objective.name {name!r} is unknown; choose from {objective_names()}"
        )
    if name != "dpo" and options.loaded_sections().get("primus_diffusion_dpo"):
        raise ValueError(
            f"primus_diffusion_dpo is set but the objective is {name!r}: it only applies to "
            "primus_diffusion_objective.name: dpo"
        )
    profile = options.string("primus_diffusion_objective.profile", "generic")
    check_profile_name(profile)  # an old name gets its rename hint before the objective check below
    if profile != "generic" and name != "flow_matching":
        raise ValueError(
            f"primus_diffusion_objective.profile {profile!r} applies to flow matching only (objective is {name!r})"
        )
    stages = objective_stages(name)
    if stage not in stages:
        raise ValueError(f"objective {name!r} needs stage: {' or '.join(stages)} (stage is {stage!r})")
    if name != "flux_mlperf" and options.flag("primus_diffusion_flux.noise_ahead", False):
        raise ValueError(
            "primus_diffusion_flux.noise_ahead is read by the flux_mlperf objective only "
            f"(the objective is {name!r}): turn it off or use primus_diffusion_objective.name: flux_mlperf"
        )
    if name == "flow_matching":
        return name
    if name == "dpo":
        if not provides_pairs(data_source_name):
            raise ValueError(
                f"objective dpo needs preference pairs but data.source {data_source_name!r} does not provide them "
                "(use data.source: preference_pairs with data.path and data.rejected_path)"
            )
        if options.string("primus_diffusion_dpo.reference", "lora_off") != "lora_off":
            raise ValueError(
                "the trainer supports only primus_diffusion_dpo.reference: lora_off: a frozen reference copy "
                "doubles the model memory and engine.add_frozen_role(name) refuses sharded models; lora_off "
                "needs no copy and is resume-safe (the base weights never change, so the reference after a "
                "restart is the same one). A frozen reference is for engine API callers"
            )
        if options.string("primus_diffusion_objective.weighting", "none") != "none":
            raise ValueError(
                "primus_diffusion_objective.weighting applies to flow matching only; the dpo objective "
                "would ignore it (leave it unset or none)"
            )
        if (options.integer("primus_diffusion_lora.rank", 0) or 0) <= 0:
            raise ValueError("objective dpo in the trainer needs LoRA (primus_diffusion_lora.rank > 0)")
    return name


def _load_kwargs(model_cls: Any, device: str) -> dict:
    """Keywords of ``model_cls.load`` beyond the config and the dtype: the run's device, for a class whose ``load``
    takes one (Flux builds its random init on it, so a gloo run on a GPU node stays on the CPU)."""
    return {"device": device} if "device" in inspect.signature(model_cls.load).parameters else {}


#: Metrics logged at full float precision (``%.9g`` round-trips a float32 and carries 9 digits of a float64), so an
#: equivalence check can compare two runs' step lines directly; the rest keep 5 significant digits.
_FULL_PRECISION_METRICS = frozenset({"loss", "grad_norm"})


def _fmt_metric(key: str, value: Any) -> str:
    return format(value, ".9g" if key in _FULL_PRECISION_METRICS else ".5g")


def assert_sharded(engine: Any, pmesh: Any) -> None:
    """A multi-rank run must have an FSDP-wrapped (``sharding: zero2 | zero3``), DDP-wrapped (``ddp | zero1``) or
    flat-bucket (``zero1_flat``) model: without it every rank trains its own unsynchronised replica while the logged
    loss (a data-parallel mean) still looks healthy. There is no opt-out: nothing else in the engine synchronises
    gradients. Any engine entry point other than this trainer must call it too."""
    if pmesh is None or pmesh.mesh is None:  # one rank
        return
    for probe in ("_is_ddp", "_is_flat"):  # these models synchronise their own gradients
        is_wrapped = getattr(engine, probe, None)
        if is_wrapped is not None and is_wrapped():
            return
    if not engine._is_fsdp():
        raise RuntimeError(
            f"world size {pmesh.dims.world_size} (dp_replicate={pmesh.dims.dp_replicate}, "
            f"dp_shard={pmesh.dims.dp_shard}, cp={pmesh.dims.cp}) needs an FSDP-wrapped model but the built "
            "model is not an FSDPModule or DDP-wrapped: the distributed component's build hook did not run, so the ranks "
            "would train unsynchronised replicas. Fix the distributed package."
        )


class DiffusersTrainer(BaseTrainer, BaseModule):
    """Builds the model, engine, objective and data source from the diffusers-path args and runs the loop."""

    _owns_process_group = False  # set by ``_build_parallel_mesh`` when it created the process group

    def __init__(self, backend_args: Any, *args, **kwargs):
        super().__init__(backend_args=backend_args, *args, **kwargs)
        # train_runtime's merge_namespace turned the mapping attributes into SimpleNamespaces
        self.backend_args = normalize_backend_args(self.backend_args)
        self.loop = None
        self.engine = None

    # ------------------------------------------------------------------ lifecycle
    def setup(self):
        from primus.backends.diffusion.diffusers import components, models
        from primus.backends.diffusion.diffusers.engine import EngineConfig

        models.load_all()
        components.load_all()  # attention, quantization, ... register their hooks
        options.validate()  # a misspelled primus_diffusion option fails here, not silently
        args = self.backend_args
        validate_public_keys(args.sections)  # after load_all: components have declared their public keys
        self.objective_name = resolve_objective_name(args.stage, args.sections["data"].get("source", "unset"))
        self.perf = self._resolve_perf_policy(
            args
        )  # before the option checks: it injects the compile default
        self._validate_run_options(args)
        # the engine options (optimizer.max_grad_norm / impl, lr_scheduler.type / warmup_steps) are checked when the
        # engine config is built; init() builds it only after the model weights are loaded, so build it here as well:
        # a bad value then fails before the load, not after it
        EngineConfig.from_sections(args.sections)
        from primus.backends.diffusion.diffusers.quantization.precision import Precision

        # after the perf policy: it may have injected a bf16 gather; for the model's class: the attention backend the run
        # uses with the key unset depends on it (Mochi runs SDPA)
        self.registration = registry.get_by_name(args.model["name"])
        Precision.from_options().validate_autocast_compat(self.registration.primus_cls)
        self._validate_sharding(args)
        self._validate_context_parallel(args)
        self._validate_tp(args)
        self._validate_pp(args)
        self._validate_ep(args)
        extension_points.validate_setup(self)  # callbacks refuse their bad options here (MLPerf mode)
        self.profile = self._resolve_profile()
        failed = {
            k: v
            for k, v in models.FAILED.items()
            if self.registration.primus_cls.__module__.startswith(f"{models.__name__}.{k}")
        }
        if failed:
            raise ImportError(f"model package for {args.model['name']!r} failed to import: {failed}")
        requests = {
            "cp": int(args.sections["parallelism"].get("sp_size", 1) or 1),
            "lora": (options.integer("primus_diffusion_lora.rank", 0) or 0) > 0,
            "tp": tp_degree(args.sections["parallelism"]),
            "pp": self._pipeline_degree(args),
            "ep": ep_degree(args.sections["parallelism"]),
            "ep_router": EpConfig.from_options().router,
        }
        # what the registered hooks need (precision -> fp8/mx, attention backend fp8 -> fp8); a bad value fails here
        for key, value in extension_points.capability_requests(None).items():
            if key in FLAG_REQUESTS:
                requests[key] = as_flag(requests.get(key)) or as_flag(value)
            else:
                requests[key] = max(as_degree(requests.get(key, 0)), as_degree(value))
        registry.validate_requests(self.registration.primus_cls, requests)
        # packed variable-length batches need Capabilities.varlen
        varlen.validate_model(self.registration.primus_cls)
        self.pmesh = self._build_parallel_mesh()

    def _resolve_perf_policy(self, args):
        """The perf policy's resolved defaults (``primus_diffusion_perf``): checked, made visible to the components
        through ``options`` (``performance`` only; explicit options are never overwritten) and logged once."""
        precision = options.string("primus_diffusion_precision.linear", "bf16").lower()
        registration = registry.get_by_name(args.model["name"])
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )
        from primus.backends.diffusion.diffusers.distributed.ddp import (
            FSDP_SHARDINGS,
            sharding_from_options,
        )

        sharding = sharding_from_options()
        fp8_attention = attention_turbo.installed_backend() == "fp8"
        facts = perf_policy.Facts(
            fsdp=self._world_size() > 1 and sharding in FSDP_SHARDINGS,
            sharding=sharding if self._world_size() > 1 else "zero3",
            cp=int(args.sections["parallelism"].get("sp_size", 1) or 1),
            tp=tp_degree(args.sections["parallelism"]),
            pp=self._pipeline_degree(args),
            ep=ep_degree(args.sections["parallelism"]),
            moe_router=bool(registry.capabilities_of(registration.primus_cls).ep),
            token_choice=EpConfig.from_options().router == "token_choice",
            quantized=precision != "bf16" or fp8_attention,
            quant_modes=perf_policy.quant_modes_from_options(),
            fp8_attention=fp8_attention,
            # every model subclasses PrimusDiffusionModel, whose fsdp_wrap_units raises: it is implemented if overridden
            has_wrap_units=registration.primus_cls.fsdp_wrap_units
            is not PrimusDiffusionModel.fsdp_wrap_units,
            spike_skip=(lambda c: c.spike_factor > 0 and c.spike_action == "skip")(
                resilience_config.ResilienceConfig.from_options()
            ),
            varlen=varlen.enabled(),
        )
        res = perf_policy.resolve(facts, args.sections)
        perf_policy.apply(res)
        if int(os.environ.get("RANK", "0")) == 0:  # once per run, not per rank
            for line in res.log_lines():
                log_rank_0(line)
            for key, why in res.pinned().items():
                _LOG.warning("perf policy: %s pinned to its conservative value: %s", key, why)
        return res

    @staticmethod
    def _pipeline_degree(args) -> int:
        """The pipeline degree the model and the perf policy are resolved for: ``parallelism.pp_size``, or the emulated pipeline's
        ``pp`` for a slice run (``primus_diffusion_pp.virtual``: the run is one rank of that pipeline)."""
        slice_cfg = slice_config()
        return slice_cfg.pp if slice_cfg is not None else pp_degree(args.sections["parallelism"])

    def _world_size(self) -> int:
        return int(getattr(self, "module_world_size", 0) or 0) or int(os.environ.get("WORLD_SIZE", "1"))

    def _resolve_profile(self):
        """The objective profile from ``primus_diffusion_objective``; a native profile needs a model that supports it."""
        from primus.backends.diffusion.diffusers.objectives.profiles import (
            resolve_profile,
        )

        g = "primus_diffusion_objective."
        profile = resolve_profile(
            options.string(g + "profile", "generic"),
            scheme=options.string(g + "timestep_scheme", "") or None,
            shift=options.number(g + "shift", None),
            logit_mean=options.number(g + "logit_mean", None),
            logit_std=options.number(g + "logit_std", None),
            weighting=options.string(g + "weighting", "") or None,
            timestep_draw=options.string(g + "timestep_draw", "") or None,
        )
        if profile.native:
            caps = getattr(self.registration.primus_cls, "capabilities", None)
            if not getattr(caps, "reference_objective_profiles", False):
                raise ValueError(
                    f"primus_diffusion_objective.profile {profile.name!r} reproduces the native Wan 2.1 T2V recipe "
                    f"and needs a Wan 2.1 T2V model; {self.registration.primus_cls.__name__} does not support it"
                )
        return profile

    def _apply_profile_to_model(self, model: Any) -> None:
        """Set the profile's model timestep scale. A checkpoint with a ``primus_wan.json`` sidecar restored its own
        scale on load; a scale that disagrees with the profile fails here instead of training on a wrong range.
        """
        if self.profile.native:
            cfg = model.config
            if cfg.in_channels != 16 or getattr(cfg, "image_dim", None) is not None:
                raise ValueError(
                    f"primus_diffusion_objective.profile {self.profile.name!r} is validated for Wan 2.1 T2V only "
                    f"(16 input channels, no image conditioning); the model has in_channels={cfg.in_channels}, "
                    f"image_dim={getattr(cfg, 'image_dim', None)}"
                )
        if not hasattr(model, "timestep_scale"):
            return
        expected = self.profile.timestep_scale
        if expected is None:
            expected = type(model).timestep_scale  # generic keeps the model's stock convention (sigma * 1000)
        if model.timestep_scale not in (expected, type(model).timestep_scale):  # stock scale: a plain start
            raise ValueError(
                f"the checkpoint was saved with timestep_scale {model.timestep_scale} (objective profile "
                f"{getattr(model, 'objective_profile', '?')!r}) but profile {self.profile.name!r} needs {expected}; "
                f"{self._sidecar_hint(model)}"
            )
        previous = getattr(model, "sidecar_objective_profile", None)
        previous = {"native_t2v": "wan_reference", "hf_default": "generic"}.get(previous, previous)
        if previous not in (None, self.profile.name):
            log_rank_0(
                f"[diffusers] warning: the checkpoint was trained with objective profile {previous!r} but "
                f"primus_diffusion_objective.profile is {self.profile.name!r}: the objective changes on this resume"
            )
        model.timestep_scale, model.objective_profile = expected, self.profile.name

    def _apply_sigma_window(self, model: Any) -> None:
        """A timestep-expert model (Wan 2.2 A14B) trains only inside its expert's noise range: the profile's sampler
        is restricted to ``model.sigma_window()``: truncated by default, clamped when the model's ``window_mode`` is
        ``clamp`` (AutoModel / PAM). Explicit sampler bounds are intersected with the window. Every rank reads the same model setting,
        so every rank draws inside the same window."""
        getter = getattr(model, "sigma_window", None)
        window = getter() if getter is not None else None
        if window is None:
            return
        import dataclasses

        from primus.backends.diffusion.diffusers.objectives.timesteps import (
            TimestepSampler,
        )

        sampler = self.profile.sampler
        if not isinstance(sampler, TimestepSampler):
            raise ValueError(
                f"{type(model).__name__} trains inside the sigma window {window} but profile {self.profile.name!r} "
                "draws from a fixed grid that has no window; use profile: generic"
            )
        lo, hi = max(float(window[0]), sampler.sigma_min), min(float(window[1]), sampler.sigma_max)
        if not lo < hi:
            raise ValueError(
                f"the sampler's sigma range [{sampler.sigma_min}, {sampler.sigma_max}] does not overlap the "
                f"{type(model).__name__} window {tuple(window)}: nothing to train"
            )
        mode = getattr(model, "window_mode", "truncate")
        sampler = dataclasses.replace(sampler, sigma_min=lo, sigma_max=hi, truncate=mode != "clamp")
        self.profile = dataclasses.replace(self.profile, sampler=sampler)
        log_rank_0(
            f"[diffusers] sigma window [{lo:.4f}, {hi:.4f}] ({type(model).__name__}, {mode} draw"
            + (
                ""
                if (lo, hi) == tuple(map(float, window))
                else f"; explicit sampler bounds intersected with {tuple(window)}"
            )
            + ")"
        )

    @staticmethod
    def _sidecar_hint(model: Any) -> str:
        if getattr(model, "objective_profile", None) == "native_amdb":
            return "profile native_amdb was removed; this checkpoint cannot be resumed (its timestep scale 1.0 is no longer supported)"
        return "set primus_diffusion_objective.profile to the one the checkpoint was trained with"

    def _validate_sharding(self, args) -> None:
        """``primus_diffusion_parallel.sharding`` against the layout and the checkpoint mode ."""
        from primus.backends.diffusion.diffusers.distributed import ddp, sdma_all_gather

        # the key pair fails here, before the model is built, not at the FSDP wrap
        sdma_all_gather.validate_options(
            sdma_all_gather.all_gather_backend_from_options(), sdma_all_gather.sdma_modules_from_options()
        )
        parallelism = args.sections["parallelism"]
        if (
            getattr(self, "objective_name", None) == "dpo"
            and self._world_size() > 1
            and ddp.sharding_from_options() in (*ddp.REPLICATED, *ddp.FLAT_SHARDINGS)
        ):
            raise ValueError(
                f"{ddp.KEY}: {ddp.sharding_from_options()} is refused with objective dpo (several forwards with "
                "gradient before one backward do not work through the DDP wrapper or the flat buckets); use "
                "sharding: zero2 or zero3"
            )
        if any(
            options.flag(f"primus_diffusion_wan.{name}", False)
            for name in ("patch_embed_linear", "compile_head_tail")
        ):  # read by name: no Wan import otherwise
            from primus.backends.diffusion.diffusers.models.wan import head_tail

            head_tail.check_sharding(ddp.sharding_from_options(), self._world_size())
        ddp.validate_sharding(
            ddp.sharding_from_options(),
            self._world_size(),
            int(parallelism.get("dp_replicate", 1) or 1),
            int(parallelism.get("sp_size", 1) or 1),
            resilience_config.ResilienceConfig.from_options().async_checkpoint,
            int((args.sections.get("training") or {}).get("gradient_accumulation_steps", 1) or 1),
        )
        if ddp.sharding_from_options() in ddp.FLAT_SHARDINGS:
            from primus.backends.diffusion.diffusers.distributed.flat_buckets import (
                refuse_model_parallel,
            )

            refuse_model_parallel(parallelism)  # tp_size / pp_size / ep_size, read by name

    def _validate_tp(self, args) -> None:
        """``parallelism.tp_size`` against sharding, CP, quantization, LoRA, compile and selective AC."""
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )
        from primus.backends.diffusion.diffusers.distributed import ddp

        parallelism = args.sections["parallelism"]
        precision = options.string("primus_diffusion_precision.linear", "bf16").lower()
        tp_validate(
            tp_degree(parallelism),
            ddp.sharding_from_options(),
            int(parallelism.get("sp_size", 1) or 1),
            lora=(options.integer("primus_diffusion_lora.rank", 0) or 0) > 0,
            quantized=precision != "bf16" or attention_turbo.installed_backend() == "fp8",
            sampling=(options.integer("primus_diffusion_validation.every_n_steps", 0) or 0) > 0,
        )
        if tp_sequence_parallel(
            parallelism
        ):  # opt-in; the refusals are listed in tp.validate_tp_sequence_parallel
            tp_validate_sequence_parallel(
                tp_degree(parallelism),
                int(parallelism.get("sp_size", 1) or 1),
                registry.get_by_name(args.model["name"]).primus_cls,
            )

    def _validate_pp(self, args) -> None:
        """``parallelism.pp_size`` against sharding, CP, TP, quantization, LoRA, compile, the objective and the
        gradient-accumulation micro-batches."""
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )
        from primus.backends.diffusion.diffusers.distributed import ddp

        parallelism = args.sections["parallelism"]
        precision = options.string("primus_diffusion_precision.linear", "bf16").lower()
        output_dir = args.sections["training"].get("output_dir")
        resume_from = None
        if output_dir and bool((args.sections.get("checkpoint") or {}).get("resume", True)):
            from primus.backends.diffusion.diffusers.trainer.loop import (
                latest_checkpoint,
            )

            resume_from = latest_checkpoint(str(output_dir))
        cp = int(parallelism.get("sp_size", 1) or 1)
        model = getattr(args, "model", None)
        pp_cp = False  # only a context-parallel run asks: the model's declaration lets pipeline stages run under CP
        if cp > 1 and model:
            pp_cp = bool(registry.capabilities_of(registry.get_by_name(model["name"]).primus_cls).pp_cp)
        pp_validate(
            pp_degree(parallelism),
            ddp.sharding_from_options(),
            cp,
            tp_degree(parallelism),
            lora=(options.integer("primus_diffusion_lora.rank", 0) or 0) > 0,
            quantized=precision != "bf16" or attention_turbo.installed_backend() == "fp8",
            grad_accum=int(args.sections["training"].get("gradient_accumulation_steps", 1) or 1),
            objective=getattr(self, "objective_name", "flow_matching"),
            data_source=str(args.sections.get("data", {}).get("source", "unset")),
            dp_replicate=int(parallelism.get("dp_replicate", 1) or 1),
            ep=ep_degree(parallelism),
            checkpoints=bool(int(args.sections["training"].get("save_steps", 0) or 0))
            or (
                bool(args.sections["training"].get("output_dir"))
                and self._final_save(args.sections.get("checkpoint"))
            )
            or (  # two chunks per rank (not the slice run) also refuse an export section
                "primus_diffusion_export" in options.loaded_sections()
                and PpConfig.from_options().virtual_stages > 1
            ),
            resume_from=resume_from,
            pp_cp=pp_cp,
        )

    def _validate_ep(self, args) -> None:
        """``parallelism.ep_size`` against sharding, CP, HSDP, quantization, LoRA, compile, the objective, the optimizer
        and the data shape contract (EP v1)."""
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )
        from primus.backends.diffusion.diffusers.distributed import ddp

        parallelism = args.sections["parallelism"]
        precision = options.string("primus_diffusion_precision.linear", "bf16").lower()
        model = getattr(args, "model", None)
        ep_validate_expert_backend()
        moe = False
        if model:  # the fp32 router applies to every model with an ep_plan(), at any ep_size
            moe = bool(registry.capabilities_of(registry.get_by_name(model["name"]).primus_cls).ep)
            ep_validate_router(moe)
        tp, pp = tp_degree(parallelism), pp_degree(parallelism)
        world = self._world_size()
        ep_validate(
            ep_degree(parallelism),
            ddp.sharding_from_options(),
            int(parallelism.get("dp_replicate", 1) or 1),
            int(parallelism.get("sp_size", 1) or 1),
            lora=(options.integer("primus_diffusion_lora.rank", 0) or 0) > 0,
            quantized=precision != "bf16" or attention_turbo.configured_backend() == "fp8",
            objective=getattr(self, "objective_name", "flow_matching"),
            optimizer_impl=str(args.sections.get("optimizer", {}).get("impl") or "").strip().lower(),
            # the fold: the dp x cp ranks of one stage and TP coordinate (the experts' world)
            world_size=world // (pp * tp) if world % (pp * tp) == 0 else None,
            tp=tp,
            pp=pp,
            moe=moe,
        )

    @staticmethod
    def _validate_context_parallel(args) -> None:
        """``parallelism.sp_size > 1`` needs the ``context_parallel`` build hook, which splits the sequence. Without
        it every rank of a context-parallel group runs the whole sequence, and FSDP (which divides by the data-parallel
        size only, because the gradients are meant to be partial sums) adds their identical gradients: ``sp_size`` times
        too large, with a loss that looks normal."""
        sp_size = int(args.sections["parallelism"].get("sp_size", 1) or 1)
        if sp_size > 1 and not any(h.name == "context_parallel" for h in extension_points.model_build_hooks):
            raise ValueError(
                f"parallelism.sp_size is {sp_size}, but this build has no context-parallel component (the "
                "'context_parallel' model build hook): the ranks of a context-parallel group would each run the whole "
                f"sequence and the gradients would come out {sp_size} times too large. Set parallelism.sp_size: 1"
            )

    @staticmethod
    def _validate_run_options(args) -> None:
        """Option combinations that fail here, at setup, rather than hours in (export) or silently (ignored)."""
        loaded = options.loaded_sections()
        if int(os.environ.get("RANK", "0")) == 0:  # one warning per run, not one per rank
            sampling = (options.integer("primus_diffusion_validation.every_n_steps", 0) or 0) > 0
            for section, why in _NO_TRAINER_CONSUMER.items():
                if loaded.get(section) and not (sampling and section == "primus_diffusion_sampler"):
                    log_rank_0(f"[diffusers] warning: {section} has no consumer in this run: {why}")
                    _LOG.warning("%s has no consumer in this run: %s", section, why)
            from primus.backends.diffusion.diffusers.distributed.fsdp import (
                SKIP_LAST_KEY,
            )

            skip_last = options.integer(SKIP_LAST_KEY, 0) or 0
            if skip_last > 0 and not options.flag(
                "primus_diffusion_parallel.activation_checkpointing", False
            ):
                log_rank_0(
                    f"[diffusers] warning: {SKIP_LAST_KEY} is {skip_last} but activation checkpointing is off, so "
                    "it has no effect; set primus_diffusion_parallel.activation_checkpointing: true or remove it"
                )
                _LOG.warning("%s is set without activation_checkpointing: no effect", SKIP_LAST_KEY)

        from primus.backends.diffusion.diffusers.distributed import fsdp as fsdp_options

        fsdp_options.param_dtype_from_options()  # raises on a value other than float32 | bfloat16
        lora_on = (options.integer("primus_diffusion_lora.rank", 0) or 0) > 0
        parallelism = args.sections["parallelism"]
        ring = parallelism.get("ring_degree", 1)
        if ring is None or int(ring) < 1:
            raise ValueError(f"parallelism.ring_degree must be >= 1 (1 = no ring attention), got {ring!r}")
        from primus.backends.diffusion.diffusers.attention import (
            turbo as attention_turbo,
        )

        attention_backend = attention_turbo.installed_backend() if int(ring) > 1 else None
        if attention_backend == "fp8":
            raise ValueError(
                "parallelism.ring_degree > 1 is not supported with primus_diffusion_attention.backend: fp8 "
                "(ring attention has no FP8 kernel); use Ulysses only (ring_degree: 1) or backend flash"
            )
        if attention_backend == "sdpa":
            raise ValueError(
                "parallelism.ring_degree > 1 needs primus_diffusion_attention.backend: flash, but the attention "
                "backend is sdpa (set explicitly, or chosen because Primus-Turbo cannot be used here); "
                "diffusers' native SDPA backend cannot run a ring attention call (no return_lse), so the first "
                "forward would fail. Use Ulysses only (ring_degree: 1), or install Primus-Turbo and set "
                "backend: flash"
            )
        from primus.backends.diffusion.diffusers.compile.config import (
            CompileConfig,
            check_context_parallel,
        )
        from primus.backends.diffusion.diffusers.distributed import selective_ac

        compile_config = CompileConfig.from_options()
        if compile_config.enable:
            check_context_parallel(int(parallelism.get("sp_size", 1) or 1))
            # refuses a compile mode with a keep key and LoRA (the hook needs Inductor options, which a mode excludes)
            selective_ac.kept_output_compile_kwargs(compile_config.compile_kwargs())
        selective_ac.keep_options()  # keep_* without activation_checkpointing (ignored by the hook) fails here
        pipeline = DiffusersTrainer._pipeline_degree(
            args
        )  # a slice run has pp_size 1 and the emulated degree here
        refuse_keys(wan_key_refusals(), parallelism, lora_on, pipeline)
        if options.string("primus_diffusion_flux.fused_qk_norm_rope_tables", "") and not options.flag(
            "primus_diffusion_flux.fused_qk_norm_rope", False
        ):  # read by name, like the keys below; only the main key reads the table dtype, so it would be ignored
            raise ValueError(
                "primus_diffusion_flux.fused_qk_norm_rope_tables is set but primus_diffusion_flux.fused_qk_norm_rope "
                "is off: the table dtype is only read with the key on (turn fused_qk_norm_rope on, or remove "
                "fused_qk_norm_rope_tables)"
            )
        if options.flag(
            "primus_diffusion_flux.fused_adaln", False
        ):  # read by name: no Flux import for other models; fused_adaln is the key with a dependency (fused_gelu)
            from primus.backends.diffusion.diffusers.models.flux import fused_ops

            fused_ops.check_keys_at_setup()
        # the two glue keys act through the MLP ops of the keys they need: without them no build hook applies and the key
        # would be ignored, so the combination is checked here, whenever either key is on
        if options.flag("primus_diffusion_flux.fused_gated_residual", False) or options.flag(
            "primus_diffusion_flux.fused_bias_colsum", False
        ):  # read by name: no Flux import otherwise
            from primus.backends.diffusion.diffusers.models.flux import fused_ops

            fused_ops.check_glue_keys()
        if options.flag(
            "primus_diffusion_flux.fused_linear1", False
        ):  # read by name: no Flux import otherwise
            from primus.backends.diffusion.diffusers.models.flux import fused_linear1

            fused_linear1.check_options()  # the keys it needs, the recipe it is wired for
        # packed variable-length batches: the v1 refusals (CP, PP/EP, compile, fp8, sources without a text mask)
        varlen.validate_options(args.sections, pipeline)
        from primus.backends.diffusion.diffusers.data.synthetic import validate_for_run

        validate_for_run(args.sections["data"])  # the synthetic_latents shape, or a stray synthetic mapping
        from primus.backends.diffusion.diffusers.data.encoders import (
            validate_for_run as validate_online,
        )

        validate_online(args.sections["data"])  # the online section, before the model is built
        # device_lookahead together with prefetch_to_device or a device-resident source
        lookahead.validate_options(args.sections["data"])
        lookahead.warn_prefetch_only()  # prefetch_to_device behind the copy-engine gathers, the key off
        if args.sections["data"].get("rejected_path") and not provides_pairs(
            args.sections["data"].get("source", "unset")
        ):
            raise ValueError(
                "data.rejected_path is only read by a preference-pair data source (data.source: preference_pairs)"
            )
        final_save = DiffusersTrainer._final_save(args.sections.get("checkpoint"))
        if not final_save and "primus_diffusion_export" in loaded:
            raise ValueError(
                "checkpoint.final_save: false skips the end-of-run save and export, but primus_diffusion_export "
                "is set: remove one of them"
            )
        if "primus_diffusion_export" in loaded:  # present, even empty: export with the defaults
            if not args.sections["training"].get("output_dir"):
                raise ValueError(
                    "primus_diffusion_export writes at the end of training and needs training.output_dir"
                )
            from primus.backends.diffusion.diffusers.export.config import ExportConfig

            cfg = ExportConfig.from_options()  # a bad dtype fails here
            if cfg.lora_only and not lora_on:
                raise ValueError(
                    "primus_diffusion_export.lora_only: true needs a LoRA run (primus_diffusion_lora.rank > 0)"
                )
            if lora_on and cfg.lora_only is False:
                raise ValueError(
                    "primus_diffusion_export.lora_only: false in a LoRA run would write the untrained base weights "
                    "(the adapter is not merged); leave lora_only unset to export the adapter, or train without LoRA "
                    "for full weights"
                )
        if options.flag("primus_diffusion_mlperf.enable", False):
            from primus.backends.diffusion.diffusers.distributed import (
                fsdp as fsdp_options,
            )

            if fsdp_options.param_dtype_from_options() != "float32":
                raise ValueError(
                    "primus_diffusion_parallel.param_dtype: bfloat16 is not allowed in MLPerf mode: the run keeps fp32 "
                    "master weights under bfloat16 autocast (param_dtype: float32, the default); bf16 storage runs "
                    "without autocast"
                )

    @staticmethod
    def _select_device_type() -> str:
        """``"cuda"`` or ``"cpu"``: the device of this run's mesh, model and data (``init`` and the data sources use this choice, not
        ``torch.cuda.is_available()`` again). A process group that already exists decides: ``gloo`` is the CPU (also with GPUs
        visible: a CPU-intended multi-process run on a GPU node), ``nccl`` is the GPU. With no group yet, a visible GPU is used.
        """
        import torch
        import torch.distributed as dist

        if dist.is_initialized() and dist.get_backend() == "gloo":
            if torch.cuda.is_available():
                log_rank_0(
                    "[diffusers] the process group is gloo: running on the CPU, "
                    f"the {torch.cuda.device_count()} visible GPU(s) are not used"
                )
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _build_parallel_mesh(self):
        """``([pp,] dp_replicate, dp_shard, ring, ulysses, tp)`` (``cp`` = ring x ulysses is a flattened name) from
        ``parallelism.{pp_size, dp_replicate, sp_size, ring_degree, tp_size}`` over the launched world
        (``tp_sequence_parallel`` rides along as a flag of the dims)."""
        import torch
        import torch.distributed as dist

        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        parallelism = self.backend_args.sections.get("parallelism") or {}
        world = self._world_size()
        dims = resolve_dims(
            world,
            dp_replicate=int(parallelism.get("dp_replicate", 1) or 1),
            cp=int(parallelism.get("sp_size", 1) or 1),
            cp_ring=int(parallelism.get("ring_degree", 1)),
            tp=tp_degree(parallelism),
            tp_sequence_parallel=tp_sequence_parallel(parallelism),
            pp=pp_degree(parallelism),
            ep=ep_degree(parallelism),
        )
        self.device_type = self._select_device_type()
        if world > 1 and not dist.is_initialized():
            local = int(os.environ.get("LOCAL_RANK", "0"))
            if self.device_type == "cuda":
                torch.cuda.set_device(local)
            timeout = resilience_config.collective_timeout()  # None: the torch default
            kw = {"timeout": timeout} if timeout else {}
            dist.init_process_group("nccl" if self.device_type == "cuda" else "gloo", **kw)
            self._owns_process_group = True  # ``cleanup`` destroys a group only when this trainer created it
        elif world > 1 and self.device_type == "cuda":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        pmesh = build_mesh(dims, self.device_type)
        set_parallel_mesh(pmesh)
        return pmesh

    def _meta_build_mode(self):
        """``"auto"`` / ``"meta"`` when the model is to be built on the meta device (``pp_size > 1`` and a model whose ``load``
        takes ``meta``; ``primus_diffusion_pp.build``: ``full`` keeps the whole-model build; at ``pp_size == 1`` only an explicit ``build: meta``
        opts in), else ``False``.
        """
        import inspect

        from primus.backends.diffusion.diffusers import options as _options
        from primus.backends.diffusion.diffusers.distributed.pp import build_mode

        if self.pmesh.dims.pp <= 1 and slice_config() is None:
            # without PP (and without a slice run, which builds like a pipeline stage) the default build is unchanged; ``build: meta`` is an opt-in (seeded per-module init, the same weights as any
            # pipeline layout, for pp=1 vs pp=N parity runs)
            if not (_options.explicit("primus_diffusion_pp.build") and build_mode() == "meta"):
                return False
            if "meta" not in inspect.signature(self.registration.primus_cls.load).parameters:
                raise ValueError(
                    f"primus_diffusion_pp.build: meta is not supported by {self.registration.primus_cls.__name__}.load"
                )
            return "meta"
        mode = build_mode()
        if mode == "full":
            return False
        if "meta" not in inspect.signature(self.registration.primus_cls.load).parameters:
            if mode == "meta":
                raise ValueError(
                    f"primus_diffusion_pp.build: meta is not supported by {self.registration.primus_cls.__name__}.load "
                    "(use build: auto or full)"
                )
            return False
        return mode

    def init(self):
        import torch

        from primus.backends.diffusion.diffusers.compile.hook import (
            moe_layers as compile_moe_layers,
        )
        from primus.backends.diffusion.diffusers.engine import (
            DiffusersEngine,
            EngineConfig,
        )
        from primus.backends.diffusion.diffusers.objectives.factory import (
            build_objective,
        )
        from primus.backends.diffusion.diffusers.quantization.precision import Precision
        from primus.backends.diffusion.diffusers.trainer.loop import TrainerLoop

        args = self.backend_args
        sections = args.sections
        training = sections["training"]
        device = self.device_type  # chosen with the mesh in setup()
        if device == "cuda":
            device = f"cuda:{torch.cuda.current_device()}"
        from primus.backends.diffusion.diffusers.distributed import fsdp as fsdp_options

        param_dtype = fsdp_options.param_dtype_from_options()
        # the device, for a model whose load takes one (see _load_kwargs)
        load_kwargs = _load_kwargs(self.registration.primus_cls, device)
        if self.pmesh.ep_mesh is not None and self.registration.primus_cls.capabilities.ep:
            ep_axis = self.pmesh.ep_mesh["ep"]  # this rank builds only its experts
            load_kwargs["ep_slice"] = (ep_axis.get_local_rank(), ep_axis.size())
        meta = self._meta_build_mode()
        if meta:
            load_kwargs["meta"] = meta
        # ``load`` may draw the random init from the global generators. A process starts with generators seeded at random,
        # per process and per rank: seed first, with the same seed on every rank, so the init is the same on every rank and
        # in every process
        torch.manual_seed(int(training.get("seed", 0)))
        model = self.registration.primus_cls.load(
            args.model["config"],
            torch_dtype=getattr(torch, param_dtype),  # fp32 masters unless param_dtype: bfloat16
            **load_kwargs,
        )
        # an explicit compile.fullgraph: true is refused for a model that has MoE layers: decided on the built model's ep_plan(), as the
        # compile hook does (the class capability would also refuse a Nucleus built without MoE layers); before FSDP and the hooks run
        compile_check_moe_fullgraph(bool(compile_moe_layers(model)))
        self._apply_profile_to_model(model)
        self._apply_sigma_window(model)
        cfg = EngineConfig.from_sections(sections, device=device)
        # primus_diffusion_precision.autocast_dtype: bf16 (default) computes in bf16 over fp32 master weights; fp32
        # turns autocast off (fp32 compute). With bf16 storage there is nothing to cast (no autocast, as AutoModel)
        cfg.autocast_dtype = (
            Precision.from_options().torch_autocast_dtype() if param_dtype == "float32" else None
        )
        cfg.param_dtype = param_dtype
        if param_dtype != "float32":
            log_rank_0(
                "[diffusers] param_dtype bfloat16: parameters, gradients and optimizer state are bf16 (no master weights, "
                "no autocast); a throughput / parity setting, not for convergence runs"
            )
        cfg.optimizer_impl = self.perf.value(
            perf_policy.K_IMPL
        )  # explicit optimizer.impl or the policy's (auto)
        cfg.fold_grad_clip = bool(self.perf.value(perf_policy.K_FOLD))
        torch.manual_seed(
            int(training.get("seed", 0))
        )  # same on every rank: LoRA init agrees across replicas
        if slice_config() is not None:
            from primus.backends.diffusion.diffusers.distributed.slice_engine import (
                SliceEngine,
            )

            self.engine = SliceEngine(model, cfg)
        elif self.pmesh.dims.pp > 1:
            from primus.backends.diffusion.diffusers.distributed.pp_virtual import (
                engine_class,
            )

            self.engine = engine_class(PpConfig.from_options())(model, cfg)
        else:
            self.engine = DiffusersEngine(model, cfg)
        self.engine.initialize()
        self._seed_forward_randomness(int(training.get("seed", 0)))
        self._decide_sync_free()
        self._record_engine_decisions()
        assert_sharded(self.engine, self.pmesh)
        objective = build_objective(
            self.objective_name,
            engine=self.engine,
            sampler=self.profile.sampler,
            weighting=self.profile.weighting,
            noise_dtype=self.profile.noise_dtype,
            sigma_first=self.profile.sigma_first,
            weight_grid=self.profile.weight_grid,
        )
        data = build_data_source(
            sections["data"].get("source", "unset"),
            model=self.engine.module,
            # every data-parallel rank reads its own slice; the ranks of a CP group read the same samples
            config={
                **sections["data"],
                "dp_rank": self.pmesh.dp_rank,
                "dp_size": self.pmesh.dp_size,
                "training_seed": int(
                    training.get("seed", 0)
                ),  # sources that draw per-run randomness (dropout)
                "device": device,  # where the engine runs: a source that places tensors follows it
            },
        )
        lookahead.check_source(data)  # device_lookahead needs a source that stages host batches
        if self.pmesh.dims.pp > 1 or slice_config() is not None:
            from primus.backends.diffusion.diffusers.distributed.pp import (
                check_single_shape,
            )

            check_single_shape(data)  # every rank reads the same index: all refuse alike, at setup
        if self.pmesh.dims.ep > 1:
            from primus.backends.diffusion.diffusers.distributed.ep import (
                check_single_shape as ep_check_single_shape,
            )

            ep_check_single_shape(data)  # the equal-split all-to-all: every EP rank runs the same local shape
        ckpt = sections.get("checkpoint") or {}
        retention = resilience_config.ResilienceConfig.from_options()
        self.loop = TrainerLoop(
            self.engine,
            objective,
            data,
            steps=int(training.get("steps", 100)),
            grad_accum=int(training.get("gradient_accumulation_steps", 1)),
            save_steps=int(training.get("save_steps", 0) or 0),
            output_dir=training.get("output_dir"),
            seed=int(training.get("seed", 0)) + self.pmesh.dp_rank,  # CP ranks share noise; DP ranks differ
            final_export=self._final_export(),
            keep_last_n=retention.keep_last_n,
            keep_every_n_steps=retention.keep_every_n_steps,
            final_save=self._final_save(sections.get("checkpoint")),
            log=lambda step, m: log_rank_0(
                f"[diffusers] step {step} " + " ".join(f"{k}={_fmt_metric(k, v)}" for k, v in m.items())
            ),
            sync_free=self.engine.config.sync_free,
            metrics_interval=options.integer("primus_diffusion_metrics.log_interval", 1) or 1,
            device_lookahead=lookahead.enabled(),
        )
        if (
            self.pmesh.dims.pp > 1 or slice_config() is not None
        ):  # the pipeline engine replays noise and loss on the last stage: it needs both
            if slice_config() is not None and not self.engine.owns_last_stage:
                if extension_points.guards_need_loss():
                    raise ValueError(
                        "a step guard reads the loss (primus_diffusion_resilience spike guard), and this slice does not own the last "
                        "stage, so it has no loss to give it: not supported yet"
                    )
            self.engine.bind_pipeline(objective, self.loop.generator, self.loop.grad_accum)
        self.loop.run_config = {"model": dict(args.model or {}), "stage": args.stage, **sections}
        self._resume = bool(ckpt.get("resume", True))

    def _seed_forward_randomness(self, seed: int) -> None:
        """Seed the process-wide generators for the steps. The init above used the same seed on every rank, so the
        weights and the LoRA adapters agree across replicas. What the forward pass draws from them during training
        (LoRA dropout, any module with dropout) must not: with one seed every data-parallel rank would draw the same
        masks. Each data-parallel rank gets its own stream; the ranks of a context-parallel group share ``dp_rank``,
        so they share it, as they share the noise. The loop checkpoints this stream with the noise generator.
        """
        import torch

        torch.manual_seed(int(seed) + 1_000_003 + self.pmesh.dp_rank)

    def _decide_sync_free(self) -> None:
        """``primus_diffusion_perf.sync_free`` against what the built engine can do (the resolved ``optimizer.impl`` may
        be ``torch`` after ``auto``). An explicit ``true`` that the engine cannot honour fails here; a policy default is
        pinned off with the reason."""
        eng, perf = self.engine, self.perf
        want = bool(perf.value(perf_policy.K_SYNC))
        if not want:
            return
        blockers = eng.sync_free_blockers()
        if blockers:
            reason = "; ".join(blockers)
            if perf.items[perf_policy.K_SYNC].source == "explicit":
                raise ValueError(f"{perf_policy.K_SYNC}: true is not safe here: {reason}")
            perf.set_runtime(perf_policy.K_SYNC, reason, value=False, pin=True)
            _LOG.warning("perf policy: %s pinned to its conservative value: %s", perf_policy.K_SYNC, reason)
            return
        eng.config.sync_free = True
        if resilience_config.ResilienceConfig.from_options().straggler_interval > 0:
            _LOG.warning(
                "sync_free: the straggler report gathers and reads a value every straggler_interval steps; those steps "
                "are not sync-free"
            )

    def _record_engine_decisions(self) -> None:
        """What the engine decided at build time (``optimizer.impl: auto``, a failed fold condition) goes into the
        resolved record that checkpoints and ``run_summary.json`` carry."""
        eng, perf = self.engine, self.perf
        notes = eng.perf_notes
        impl_note = notes.get("optimizer.impl", "")
        perf.set_runtime(
            perf_policy.K_IMPL,
            impl_note,
            value=eng.optimizer_impl,
            pin=bool(impl_note) and eng.optimizer_impl == "torch" and perf.policy == "performance",
        )
        if perf.value(perf_policy.K_FOLD) and not eng.fold_grad_clip:
            perf.set_runtime(
                perf_policy.K_FOLD, notes.get("fold_grad_clip", "not folded"), value=False, pin=True
            )
        eng.perf_record = perf.record()
        if int(os.environ.get("RANK", "0")) == 0:
            for key in (perf_policy.K_IMPL, perf_policy.K_FOLD):
                item = perf.items[key]
                if item.note:
                    log_rank_0(f"[diffusers]   {key} = {item.value!r} [{item.source}]  # {item.note}")

    @staticmethod
    def _final_save(ckpt) -> bool:
        """``checkpoint.final_save`` (default true), a real boolean."""
        value = (ckpt or {}).get("final_save", True)
        if not isinstance(value, bool):
            raise ValueError(f"checkpoint.final_save must be true or false, got {value!r}")
        return value

    def _final_export(self):
        """The end-of-training export primus_diffusion_export asks for (``None`` when the section is not set)."""
        if "primus_diffusion_export" not in options.loaded_sections():
            return None
        from primus.backends.diffusion.diffusers.export.writer import write_export

        def export(directory: str) -> None:
            path = write_export(self.engine, directory)
            if path:
                log_rank_0(f"[diffusers] exported weights to {path}")

        return export

    def train(self):
        """Run the loop. An exception that carries an integer ``exit_status`` (the persisting loss spike, whose
        status tells the restart wrapper that a relaunch cannot help) ends the process with that status instead of
        the interpreter's 1. The runtime lets a ``SystemExit`` pass without its error cleanup, so this method runs
        ``cleanup(on_error=True)`` itself first (the parallel mesh and the process group it created); a cleanup
        that fails is logged and does not change the status. Every other exception is raised as it was, and the
        runtime cleans up after it."""
        try:
            self._train()
        except Exception as exc:
            status = getattr(exc, "exit_status", None)
            if isinstance(status, int) and not isinstance(status, bool):
                _LOG.error("%s: ending the process with exit status %d", exc, status)
                try:
                    self.cleanup(on_error=True)
                except Exception as cleanup_exc:  # noqa: BLE001 - the exit status is what the wrapper reads
                    _LOG.warning("cleanup before exit status %d failed: %r", status, cleanup_exc)
                raise SystemExit(status) from exc
            raise

    def _train(self):
        mode = perf_policy.census_mode()
        if mode == "off":
            self.loop.run(resume=self._resume)
            return
        from primus.backends.diffusion.diffusers.sync_free import SyncCensus
        from primus.backends.diffusion.diffusers.sync_free.census import (
            GATE_EXCLUDED_TAGS,
        )

        with SyncCensus(mode=mode) as census:
            self.loop.census = census
            try:
                self.loop.run(resume=self._resume)
            finally:
                self.loop.census = None
                self._write_census(census)
        steady = census.steady_state()
        log_rank_0(
            f"[diffusers] {census.summary()}; steady-state violations (after step 1): {steady}; "
            f"gate (step 3 on, save/eval/rollback steps excluded): "
            f"{census.steady_state(skip=2, exclude_tags=GATE_EXCLUDED_TAGS)}"
        )

    def _write_census(self, census) -> None:
        """Every rank writes ``<output_dir>/sync_census_rank<r>.json`` at the train end, and on an exception (best effort,
        no collective). The ``train_end`` bucket is closed here when the loop did not get that far."""
        from primus.backends.diffusion.diffusers.sync_free.census import rank_world

        out = self.loop.output_dir
        if not out:
            return
        try:
            if "train_end" not in census.per_step:
                census.mark_train_end()
            rank, world = rank_world()
            census.write(out, rank=rank, world=world)
        except Exception as exc:  # noqa: BLE001 - writing the record must not mask the run's own outcome
            log_rank_0(f"[diffusers] could not write the sync census record: {type(exc).__name__}: {exc}")

    def run(self, *args, **kwargs):
        """BaseModule compatibility hook; TrainRuntime drives setup/init/train."""
        self.train()

    def cleanup(self, on_error: bool = False):
        """End and abort path (called by the runtime in both cases): the process-wide parallel mesh set by
        ``setup`` and the attention backend its build hook recorded must not leak into the next trainer or test of
        this process (the diffusers registry keeps the entries the hook rebound; the next build records and restores
        them). The process group is destroyed only when ``_build_parallel_mesh`` created it (a group the launcher or
        a test made stays), best effort."""
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        set_parallel_mesh(None)
        # a later trainer asks ``installed_backend()`` at setup, before its own build hook has run, and must get what its
        # options select, not this run's answer; nothing to forget when no build hook module was ever imported
        attention_turbo = sys.modules.get("primus.backends.diffusion.diffusers.attention.turbo")
        if attention_turbo is not None:
            attention_turbo.reset_installed()
        if self._owns_process_group:
            self._owns_process_group = False
            try:
                import torch.distributed as dist

                if dist.is_available() and dist.is_initialized():
                    dist.destroy_process_group()
            except Exception as exc:  # noqa: BLE001 - cleanup must not mask the run's own outcome
                log_rank_0(f"[diffusers] distributed cleanup failed: {type(exc).__name__}: {exc}")
