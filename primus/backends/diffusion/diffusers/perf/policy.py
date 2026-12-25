###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_perf.policy: performance | conservative``: one switch for the perf-safe defaults.

``conservative`` is today's behaviour, bit for bit: nothing is injected, every knob keeps the value the code had
before this section existed (fp32 gather, ``optimizer.impl: torch``, explicit clip, compile off, sync loop).

``performance`` resolves these defaults (each only when the user did not set the key: **an explicit option always
wins**):

=====================================  =====================================================================
knob                                   ``performance``
=====================================  =====================================================================
``parallel.bf16_all_gather``           ``blocks``: bf16 all-gather for the wrap units, the root stays fp32
``parallel.reshard_root_after_forward``  ``false`` (the root is not resharded)
``parallel.no_reshard_units``          ``[-1]`` (the last unit is not resharded)
``optimizer.impl``                     ``auto``: ``local_shard`` under FSDP2, else ``fused``
``perf.fold_grad_clip``                ``true``: the clip coefficient is the fused step's ``grad_scale``
``compile.enable``                     ``true`` for CP = 1 and FSDP (``COMPILE_DEFAULT_ON``); under PP
                                       ``true`` only for ``schedule: 1f1b`` (one chunk or interleaved) and ``dualpipev`` with ``defer_wgrad: true``
                                       (``COMPILE_PP_DEFAULT_ON``, ``COMPILE_PP_DEFAULT_SCHEDULES``); pinned off for the other schedules (``gpipe``,
                                       ``zbv``, ``dualpipev`` without ``defer_wgrad``: opt-in, an explicit ``true`` is honoured), when the run records its pipeline
                                       (``record_pipeline`` / ``record_actions``) and where an explicit ``true`` is refused (``zbv`` without
                                       ``defer_wgrad``, ``stage_metadata: dynamic``, a CUDA-graph ``mode`` / ``backend``, the slice run),
                                       for a model that declares MoE layers (opt-in elsewhere: an explicit ``true`` compiles the blocks with each MoE
                                       layer run eagerly) ``true`` under PP only for the token-choice router (any ``ep_size``, any expert backend) with
                                       one of the default-on schedules, ``fullgraph`` unset or false and no activation checkpointing (expert choice under
                                       PP is pinned off), and without
                                       PP (``COMPILE_MOE_DEFAULT_ON``) only for what the step-time check timed (token choice with ``expert_backend: grouped_mm``
                                       at ``ep_size`` 4, expert choice with the stock experts at ``ep_size`` 1, no activation checkpointing) and with
                                       ``fullgraph`` unset or false; any other ``ep_size`` or expert backend, activation checkpointing and an explicit
                                       ``compile.fullgraph: true`` are pinned off,
                                       under TP (``COMPILE_TP_DEFAULT_ON`` is False until the real-size compile checks; an explicit ``true`` is honoured),
                                       under ``parallel.sharding`` ``ddp`` / ``zero1`` (an explicit ``true`` is refused), with
                                       ``primus_diffusion_varlen.enable`` (an explicit ``true`` is refused),
                                       or when a quantized linear / fp8 attention is active unless every active mode has compile evidence (``COMPILE_EVIDENCE_MODES``: ``mxfp6`` only;
                                       explicit ``true`` still honoured)
``perf.sync_free``                     ``true`` (``SYNC_FREE_DEFAULT_ON``): the loop keeps the
                                       loss, the gradient norm and the finite check on the device and reads the metrics a step
                                       late; pinned off with ``optimizer.impl: torch`` (no ``found_inf`` gate), ``parallel.sharding`` ``ddp`` / ``zero1``, a spike guard
                                       whose action is ``skip`` (it needs the loss before the update), or while per-block
                                       compile is on (the default does not combine the two; an explicit ``sync_free: true`` wins)
=====================================  =====================================================================

``primus_diffusion_perf.sync_free: true`` enables the sync-free loop under either policy (an explicit option wins, also
next to per-block compile) and **fails at setup** when its safety condition does not hold; ``sync_census`` (``off`` | ``count`` | ``warn`` | ``error``)
counts the host syncs a run makes per step (``error`` sets ``torch.cuda.set_sync_debug_mode``).

Every default has a safety condition checked at setup (or, when it needs the model or the parameters, at build time:
the engine resolves ``optimizer.impl: auto`` and the fold). A condition that fails does not change numerics silently:
the item is **pinned** to its conservative value, the reason is logged, and it is recorded in the resolved record
(:meth:`ResolvedPerf.record`), which the trainer logs once, writes into ``run_summary.json`` (``perf_policy``) and into
every checkpoint's ``trainer_state.pt``.

The policy of a run without the key is ``conservative``. The example presets in ``examples/diffusion/configs/MI355X``
that set a policy: the three user presets (Wan 2.1 14B pretrain, Flux synthetic-pretrain, Wan 2.2 A14B pretrain) use ``performance``;
the measurement recipes (the Wan 14B 12,480 / 37,440 token, the Flux bench and the
Wan 2.2 A14B synthetic-480p29f examples) stay ``conservative``. The code default stays ``conservative``.
The record's ``sources`` field tells injected values from user values (``run_summary.options`` also lists injected ones).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_perf"
options.declare(
    SECTION,
    "policy",  # "performance" | "conservative"; unset: conservative
    "fold_grad_clip",  # override: fold the clip into the fused optimizer step (bool)
    "sync_free",  # the sync-free loop: device-resident step metrics, read one step late
    "sync_census",  # off | count | warn | error: count the host syncs per step (error: torch sync debug mode)
)

POLICIES = ("performance", "conservative")
DEFAULT_POLICY = "conservative"

#: The ``performance`` compile default (per-block compile for CP = 1 under FSDP). It assumes that the model's blocks
#: compile without graph breaks or recompiles. ``False`` makes ``performance`` resolve ``compile.enable`` to false.
COMPILE_DEFAULT_ON = True

#: The quantized linear modes whose per-block fullgraph compile has been run: ``mxfp6`` (Flux, MXFP6
#: forward + MXFP4 backward through Turbo's ``gemm_fp6``: every block compiled with fullgraph, no recompile, no graph break,
#: plus the single-block fullgraph test). The policy keys on the mode name only, so every mxfp6 variant takes the
#: compile default without a compile run of its own: ``mxfp6_backward: mxfp6`` (the same ``gemm_fp6`` function with
#: another ``Float6QuantConfig``), each ``mxfp6_backend``, ``mxfp6_fprop_weight: mxfp4`` (the A6W4 forward, another
#: ``Float6QuantConfig``), and any later variant of the mxfp6 linear. ``fp8`` / ``mxfp8`` / ``mxfp4`` linears, the fp8 attention
#: backend and a run that mixes ``mxfp6`` with one of them (``groups``) have no compile run on this backend, so the
#: ``performance`` compile default stays pinned off for them (an explicit ``enable: true`` is honoured).
COMPILE_EVIDENCE_MODES = frozenset({"mxfp6"})

#: The performance compile default under TP (parallelism.tp_size > 1). An explicit compile.enable: true works with TP (tested
#: on CPU with aot_eager and inductor, with and without activation checkpointing, and on GPU with tiny models and in one
#: real-size Wan 2.2 A14B configuration; see the evidence table of the TP guide); the policy default stays pinned off. Flipping
#: it needs the checks the guide lists as pending: the recompile count and a compile on/off step-time check at a real size. The
#: flip is then a one-line change.
COMPILE_TP_DEFAULT_ON = False

#: The ``performance`` compile default for a model with MoE layers (a model that declares an ``ep_plan()``) without pipeline parallelism: each
#: block compiles with its MoE layer run eagerly behind one graph break (``fullgraph: false``). It is scoped to what a compile on / off step-time
#: check on a reduced Nucleus timed (no pipeline parallelism, FSDP2 ``zero3`` with ``reshard_after_forward: false`` (what ``zero2`` does here),
#: bf16 autocast, no activation checkpointing, the foreach AdamW (``optimizer.impl: torch``), bf16 block gathers with ``router_dtype: model``, the
#: sync loop and the explicit clip, one AMD GPU node): the token-choice router with ``grouped_mm`` experts at ``ep_size`` 4 and the stock
#: expert-choice router (the model's own experts) at ``ep_size`` 1. Compile was faster than eager for both, within the loss and gradient-norm
#: bands. What the pin logic reads from the options and was not timed keeps the default off (:func:`_moe_compile_pin`; an explicit
#: ``enable: true`` still compiles): another ``ep_size`` (``COMPILE_MOE_TIMED_EP``), another expert backend, activation checkpointing, and an
#: explicit ``compile.fullgraph: true`` (refused for a model with MoE layers once compile is on). The default does not depend on these other
#: differences from the timed runs; they are covered without a step-time check: the model size and shapes, the gradient accumulation, resharding
#: after forward (``reshard_after_forward``, true by default; the check ran without it), the optimizer implementation (the policy resolves
#: ``auto``, which is ``local_shard`` under FSDP2; the check ran ``torch``), the folded clip (expert choice at ``ep_size`` 1
#: gets it from the policy; the check ran the explicit clip), the sync-free loop (the policy default keeps it off while compile is on, so the
#: default runs the sync loop the check ran; an explicit ``sync_free: true`` next to compile has no step-time check), the autocast dtype, the gather dtype and ``router_dtype`` (the
#: default float32 router pins the bf16 gather off; the check ran bf16 block gathers with ``router_dtype: model``), the attention backend and the
#: compile backend, mode and ``dynamic``. Under pipeline parallelism ``COMPILE_PP_DEFAULT_ON`` and the pipeline branch of
#: :func:`_moe_compile_pin` decide. ``False`` makes ``performance`` resolve ``compile.enable`` to false for such a model without pipeline parallelism.
COMPILE_MOE_DEFAULT_ON = True

#: The ``parallelism.ep_size`` the MoE compile step-time check timed, per router (``_moe_compile_pin``): token choice at 4, expert choice at 1.
COMPILE_MOE_TIMED_EP = {"token_choice": 4, "expert_choice": 1}

#: The ``performance`` compile default under pipeline parallelism (``parallelism.pp_size > 1``): on for ``COMPILE_PP_DEFAULT_SCHEDULES`` and
#: opt-in for the rest (an explicit ``compile.enable: true`` is honoured wherever it is not refused at setup). A compile on / off step-time
#: check on a reduced token-choice Nucleus under PP (``dualpipev`` with ``defer_wgrad`` and the interleaved 1F1B, one AMD GPU node) found
#: compile faster than eager on both, within the loss and gradient-norm bands (no activation checkpointing: a model with MoE layers keeps the
#: default off with it, ``_moe_compile_pin``). ``gpipe``, ``zbv`` and ``dualpipev`` without ``defer_wgrad``
#: have no such check and stay opt-in; ``zbv`` without ``defer_wgrad``, ``pp.stage_metadata: dynamic``, a CUDA-graph ``compile.mode`` or
#: ``compile.backend`` and the slice run stay pinned off whatever these values are. ``False`` makes ``performance`` resolve ``compile.enable`` to
#: false under PP.
COMPILE_PP_DEFAULT_ON = True

#: The ``primus_diffusion_pp.schedule`` values the compile default under PP applies to (the interleaved 1F1B is ``1f1b`` with
#: ``virtual_stages: 2``); ``dualpipev`` only with ``primus_diffusion_pp.defer_wgrad: true`` (:func:`_pp_compile_pin`).
COMPILE_PP_DEFAULT_SCHEDULES = ("1f1b", "dualpipev")

#: The ``performance`` sync-free default. It assumes that a run without a failed safety condition (see
#: ``_resolve_sync_free``) can keep its step metrics on the device and read them a step late. The default is pinned off while
#: per-block compile is on, because the loop has not been run together with compile; an explicit ``sync_free: true``
#: still wins. ``False`` makes ``performance`` resolve ``sync_free`` to false.
SYNC_FREE_DEFAULT_ON = True

CENSUS_MODES = ("off", "count", "warn", "error")

K_BF16 = "primus_diffusion_parallel.bf16_all_gather"
K_ROOT = "primus_diffusion_parallel.reshard_root_after_forward"
K_UNITS = "primus_diffusion_parallel.no_reshard_units"
K_IMPL = "optimizer.impl"
K_FOLD = f"{SECTION}.fold_grad_clip"
K_COMPILE = "primus_diffusion_compile.enable"
K_SYNC = f"{SECTION}.sync_free"
K_RESHARD = "primus_diffusion_parallel.reshard_after_forward"  # a pipeline run only (see ``resolve``)
EP_SECTION = "primus_diffusion_moe"  # declared by ``distributed/ep.py``

#: What the code did before this section existed: the value of every knob under ``conservative``.
LEGACY = {
    K_BF16: "off",
    K_ROOT: None,  # unset: same as reshard_after_forward
    K_UNITS: [],
    K_IMPL: "torch",
    K_FOLD: False,
    K_COMPILE: False,
    K_SYNC: False,
}


@dataclass(frozen=True)
class Item:
    value: Any
    source: str  #: "default" (the code's own) | "policy" (a performance default) | "explicit" | "pinned" | "placeholder"
    note: str = ""


@dataclass(frozen=True)
class Facts:
    """What the safety conditions look at (known at setup)."""

    fsdp: bool  #: an FSDP2 mesh is built (world size > 1 and ``sharding`` zero2 / zero3)
    cp: int = 1
    quantized: bool = False  #: a low-precision linear or attention backend reads the parameters directly
    quant_modes: Tuple[str, ...] = (
        ()
    )  #: the linear modes some linear may run in (``primus_diffusion_precision.linear`` and the ``groups`` modes), bf16 omitted
    fp8_attention: bool = False  #: ``primus_diffusion_attention.backend: fp8``
    has_wrap_units: bool = True  #: the model class has ``fsdp_wrap_units``
    spike_skip: bool = (
        False  #: a loss-spike guard with ``spike_action: skip`` is on (it needs the loss before the update)
    )
    sharding: str = (
        "zero3"  #: ``primus_diffusion_parallel.sharding`` on a multi-rank run (zero3, zero2, zero1, ddp, zero1_flat)
    )
    varlen: bool = False  #: ``primus_diffusion_varlen.enable``: packed variable-length batches
    tp: int = 1  #: ``parallelism.tp_size``
    pp: int = 1  #: ``parallelism.pp_size``
    ep: int = 1  #: ``parallelism.ep_size``
    moe_router: bool = (
        False  #: the model declares an ``ep_plan()``: the fp32 router applies at any ``ep_size``
    )
    token_choice: bool = (
        False  #: ``primus_diffusion_moe.router: token_choice`` (any ``ep_size``): data-dependent dispatch, router replay under AC
    )

    @property
    def moe_dispatch(self) -> bool:
        """The expert all-to-all / token-choice dispatch is in play (what ``ep > 1`` meant before token-choice at ``ep_size`` 1)."""
        return self.ep > 1 or self.token_choice

    @property
    def compile_evidence(self) -> bool:
        """Every linear mode of the run is in :data:`COMPILE_EVIDENCE_MODES`. The mode name is all that is compared, so
        a variant of an ``mxfp6`` linear counts without a compile run of its own (the run behind the mode is MXFP6
        forward with MXFP4 backward)."""
        return (
            bool(self.quant_modes)
            and not self.fp8_attention
            and set(self.quant_modes) <= COMPILE_EVIDENCE_MODES
        )


@dataclass
class ResolvedPerf:
    policy: str
    policy_source: str  #: "explicit" or "default"
    items: Dict[str, Item] = field(default_factory=dict)

    def value(self, key: str) -> Any:
        return self.items[key].value

    def pinned(self) -> Dict[str, str]:
        return {k: i.note for k, i in self.items.items() if i.source == "pinned"}

    def set_runtime(self, key: str, note: str, value: Any = None, pin: bool = False) -> None:
        """Record what the engine decided at build time (``optimizer.impl: auto``, a failed fold condition)."""
        old = self.items.get(key)
        self.items[key] = Item(
            old.value if value is None and old else value,
            "pinned" if pin else (old.source if old else "policy"),
            note,
        )

    def record(self) -> Dict[str, Any]:
        """The resolved effective values, JSON-ready: ``run_summary.json`` ``perf_policy`` and checkpoint metadata."""
        return {
            "policy": self.policy,
            "policy_source": self.policy_source,
            "values": {k: i.value for k, i in self.items.items()},
            "sources": {k: i.source for k, i in self.items.items()},
            "notes": {k: i.note for k, i in self.items.items() if i.note},
            "pinned": self.pinned(),
        }

    def log_lines(self) -> List[str]:
        lines = [f"[diffusers] perf policy: {self.policy} ({self.policy_source})"]
        for key, item in self.items.items():
            tail = f"  # {item.note}" if item.note else ""
            lines.append(f"[diffusers]   {key} = {item.value!r} [{item.source}]{tail}")
        return lines


def policy_from_options() -> "tuple[str, str]":
    """``(policy, source)``; raises on a value outside ``POLICIES``."""
    value = options.get(f"{SECTION}.policy")
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_POLICY, "default"
    text = str(value).strip().lower()
    if text not in POLICIES:
        raise ValueError(f"{SECTION}.policy must be one of {POLICIES}, got {value!r}")
    return text, "explicit"


def validate() -> None:
    """Fail at setup on a malformed ``primus_diffusion_perf`` section: an unknown policy, a non-boolean
    ``fold_grad_clip`` or ``sync_free``, an unknown ``sync_census`` mode."""
    policy_from_options()
    options.flag(K_FOLD)  # raises on a non-boolean
    options.flag(K_SYNC)
    census_mode()


def census_mode() -> str:
    mode = options.string(f"{SECTION}.sync_census", "off").lower()
    if mode not in CENSUS_MODES:
        raise ValueError(f"{SECTION}.sync_census must be one of {CENSUS_MODES}, got {mode!r}")
    return mode


def quant_modes_from_options() -> Tuple[str, ...]:
    """The linear modes some linear may run in: ``primus_diffusion_precision.linear`` and the modes of ``groups``
    (``bf16`` omitted), plus ``fp8`` when ``fprop_switch_step`` switches a forward to FP8 (the capability request of the
    precision section says the same). Read raw; the values are validated by the precision section, and an unknown one is
    never in :data:`COMPILE_EVIDENCE_MODES`."""
    modes = [options.string("primus_diffusion_precision.linear", "bf16").lower()]
    groups = options.get("primus_diffusion_precision.groups")
    if isinstance(groups, dict):
        modes += [str(m).strip().lower() for m in groups.values()]
    try:
        switch_step = options.integer("primus_diffusion_precision.fprop_switch_step", 0) or 0
    except ValueError:  # malformed: the precision section reports it at setup
        switch_step = 0
    if (
        switch_step > 0
        and options.string("primus_diffusion_precision.fprop_after_switch", "fp8").lower() == "fp8"
    ):
        modes.append("fp8")  # a forward that switches to FP8 has no compile run
    return tuple(dict.fromkeys(m for m in modes if m != "bf16"))


def _explicit(path: str, public: Optional[Dict[str, Any]] = None) -> Any:
    """The user's value of ``path`` or None. ``optimizer.impl`` lives in the public ``optimizer`` section."""
    if path == K_IMPL:
        value = (public or {}).get("optimizer", {}).get("impl")
        return None if value is None or str(value).strip() == "" else str(value).strip().lower()
    if not options.explicit(path):
        return None
    value = options.get(path)
    if path == K_ROOT and isinstance(value, str) and not value.strip():
        return None  # a blank root-reshard value is unset (the FSDP hook reads it the same way), not False
    return value


def resolve(facts: Facts, public_sections: Optional[Dict[str, Any]] = None) -> ResolvedPerf:
    """The effective value of every knob for the loaded options and ``facts``. Pure: nothing is injected here
    (:func:`apply` does that), so tests can compare the tables."""
    from primus.backends.diffusion.diffusers.distributed.ddp import FLAT_SHARDINGS
    from primus.backends.diffusion.diffusers.distributed import (  # noqa: F401  (declares primus_diffusion_moe)
        ep as _ep,
    )
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        bf16_gather_mode,
        no_reshard_units_from_options,
    )

    validate()
    policy, source = policy_from_options()
    perf = policy == "performance"
    res = ResolvedPerf(policy, source)
    items = res.items

    def knob(key, perf_value, legacy, normalise=lambda v: v, pin_reason=None):
        """An explicit value wins. Else, under ``performance``, the default ``perf_value`` unless ``pin_reason`` (a
        failed safety condition) says why the ``legacy`` value stays; under ``conservative`` the legacy value.
        """
        user = _explicit(key, public_sections)
        if user is not None:
            items[key] = Item(normalise(user), "explicit")
        elif not perf:
            items[key] = Item(legacy, "default")
        elif pin_reason:
            items[key] = Item(legacy, "pinned", pin_reason)
        else:
            items[key] = Item(perf_value, "policy")

    knob(
        K_BF16,
        "blocks",
        "off",
        bf16_gather_mode,
        pin_reason=(
            "primus_diffusion_precision.autocast_dtype is fp32: there is no autocast dtype to gather in"
            if options.string("primus_diffusion_precision.autocast_dtype", "bf16").lower() == "fp32"
            else (
                "a quantized linear / fp8 attention backend reads the parameters directly: the bf16 gather is not "
                "validated with it"
                if facts.quantized
                else (
                    f"the model's MoE router runs in fp32 ({EP_SECTION}.router_dtype float32): the router weight must be "
                    "gathered in fp32 (a bf16 gather would round it)"
                    if facts.moe_router
                    and options.string(f"{EP_SECTION}.router_dtype", "float32").lower() == "float32"
                    else None
                )
            )
        ),
    )
    knob(K_ROOT, False, LEGACY[K_ROOT], lambda v: options.flag(K_ROOT))
    knob(
        K_UNITS,
        [-1],
        LEGACY[K_UNITS],
        lambda v: sorted(no_reshard_units_from_options()),
        pin_reason=None if facts.has_wrap_units else "the model has no fsdp_wrap_units()",
    )
    if not facts.fsdp:  # the three FSDP knobs do nothing without FSDP: say so instead of pinning
        for key in (K_BF16, K_ROOT, K_UNITS):
            # an explicit value keeps its source and gets the note too
            if items[key].source in ("policy", "explicit"):
                inert = (
                    f"inert: sharding {facts.sharding} (DDP, no FSDP)"
                    if facts.sharding in ("ddp", "zero1")
                    else (
                        f"inert: sharding {facts.sharding} (flat buckets, no FSDP)"
                        if facts.sharding in FLAT_SHARDINGS
                        else "inert: no FSDP (single process)"
                    )
                )
                items[key] = Item(items[key].value, items[key].source, inert)

    knob(K_IMPL, "auto", LEGACY[K_IMPL])

    # the fold needs a fused-capable impl; an explicit `torch` impl cannot take it
    impl = items[K_IMPL].value
    if _explicit(K_FOLD) is not None:
        want = options.flag(K_FOLD)
        if want and facts.pp > 1:
            raise ValueError(
                f"{K_FOLD}: true is refused with parallelism.pp_size > 1: a pipeline run clips with the global norm "
                "(all-reduced over the stages) explicitly"
            )
        if want and facts.moe_dispatch:
            raise ValueError(
                f"{K_FOLD}: true is refused with parallelism.ep_size > 1 or router: token_choice: the folded clip is not validated with the "
                "expert parameters on a second mesh (the clip runs explicitly with the global norm)"
            )
        if want and impl == "torch":
            raise ValueError(
                f"{K_FOLD}: true needs optimizer.impl auto, local_shard or fused: the foreach AdamW (impl: torch) "
                "does not honour the fused kernel's grad_scale"
            )
        items[K_FOLD] = Item(want, "explicit")
    else:
        knob(
            K_FOLD,
            True,
            False,
            pin_reason=(
                f"parallelism.pp_size {facts.pp} > 1: a pipeline run clips with the global norm explicitly"
                if facts.pp > 1
                else (
                    f"parallelism.ep_size {facts.ep} > 1 or router: token_choice: the folded clip is not validated with expert parameters on a second mesh"
                    if facts.moe_dispatch
                    else (
                        "optimizer.impl is torch (foreach AdamW), which does not honour grad_scale"
                        if impl == "torch"
                        else None
                    )
                )
            ),
        )

    if _explicit(K_COMPILE) is not None:  # an explicit enable with CP > 1 still raises at setup, as before
        items[K_COMPILE] = Item(options.flag(K_COMPILE), "explicit")
    elif perf and not COMPILE_DEFAULT_ON:
        items[K_COMPILE] = Item(
            False,
            "policy",
            "default off: perf.policy.COMPILE_DEFAULT_ON is False",
        )
    else:
        reason = None
        if facts.cp > 1:
            reason = f"parallelism.sp_size {facts.cp} > 1: compile is refused with context parallelism"
        elif facts.pp > 1 and (pp_reason := _pp_compile_pin(facts)) is not None:
            reason = pp_reason
        elif facts.varlen:
            reason = (
                "primus_diffusion_varlen.enable: the per-forward varlen state and the host-built cu_seqlens are not "
                "traceable (an explicit primus_diffusion_compile.enable: true is refused at setup)"
            )
        elif facts.tp > 1 and not COMPILE_TP_DEFAULT_ON:
            reason = (
                f"parallelism.tp_size {facts.tp} > 1: the compile default stays off under TP "
                "(perf.policy.COMPILE_TP_DEFAULT_ON is False: the recompile count and the step time at a real size "
                "are not checked yet); set primus_diffusion_compile.enable: true explicitly to compile"
            )
        elif (facts.moe_dispatch or facts.moe_router) and (moe_reason := _moe_compile_pin(facts)) is not None:
            reason = moe_reason
        elif facts.sharding in ("ddp", "zero1"):
            reason = (
                f"sharding {facts.sharding}: compile is not validated with DDP (no compile evidence; "
                "an explicit primus_diffusion_compile.enable: true is refused at setup)"
            )
        elif not facts.has_wrap_units:
            reason = "the model has no fsdp_wrap_units() to compile"
        elif not facts.fsdp and facts.sharding not in FLAT_SHARDINGS:
            reason = (
                "single process (no FSDP): compile is off without FSDP (no single-process compile evidence); "
                "set primus_diffusion_compile.enable: true to force it"
            )
        elif facts.quantized and not facts.compile_evidence:
            reason = (
                "a quantized linear / fp8 attention backend is active "
                f"(modes {list(facts.quant_modes) or 'unknown'}{', fp8 attention' if facts.fp8_attention else ''}): "
                "per-block compile with fullgraph over those Turbo quantization ops has no run on this backend (only "
                f"{sorted(COMPILE_EVIDENCE_MODES)} has a compile run); set primus_diffusion_compile.enable: true "
                "explicitly to compile anyway"
            )
        knob(K_COMPILE, True, False, pin_reason=reason)

    items[K_SYNC] = _resolve_sync_free(facts, items[K_IMPL].value, perf, bool(items[K_COMPILE].value))
    if (
        facts.pp > 1
    ):  # a pipeline stage's weights stay gathered across the M micro-batches of a step, under either policy
        if _explicit(K_RESHARD) is not None:
            items[K_RESHARD] = Item(options.flag(K_RESHARD, True), "explicit")
        else:
            items[K_RESHARD] = Item(
                False,
                "policy",
                "pipeline parallelism: resharding after every micro-batch forward would all-gather the stage again M times",
            )
    return res


def _moe_compile_pin(facts: Facts) -> Optional[str]:
    """Why the compile default stays off for a model with MoE layers, or ``None`` when it may apply. The pin follows the model class, so a
    Nucleus built without MoE layers is pinned too. An explicit ``compile.enable: true`` is never pinned (the caller resolves it first).

    Under pipeline parallelism (``_pp_compile_pin`` returned ``None``: a default-on schedule) the token-choice router compiles at any ``ep_size``
    and with any expert backend, unless ``compile.fullgraph: true`` or activation checkpointing is set (the step-time check under pipeline
    parallelism ran without it); expert choice stays opt-in. Without pipeline parallelism (``COMPILE_MOE_DEFAULT_ON`` set) the run must be
    inside what the step-time check timed (see that constant) as far as the options tell.
    """
    opt_in = "; set primus_diffusion_compile.enable: true to compile"

    def ac_pin(scope: str) -> str:
        return (
            "primus_diffusion_parallel.activation_checkpointing is on for a model with MoE layers: compile with activation checkpointing "
            f"and an eagerly run MoE layer has no GPU run, and {scope}{opt_in}"
        )

    fullgraph_pin = (
        "primus_diffusion_compile.fullgraph: true is set and is refused for a model with MoE layers when compile is on, so the "
        "compile default stays off here; leave fullgraph unset or set it to false to compile (set "
        "primus_diffusion_compile.enable: true to get the refusal)"
    )
    if facts.pp > 1:
        if not facts.token_choice:
            return (
                f"a model that declares MoE layers (parallelism.ep_size {facts.ep}; the pin follows the model class, also for a Nucleus "
                "built without MoE layers): compile with each MoE layer run eagerly (one graph break per MoE block) is on by default "
                "only for router: token_choice under pipeline parallelism with schedule 1f1b or dualpipev with defer_wgrad: true; "
                f"here it is opt-in (expert choice under pipeline parallelism is not checked){opt_in}"
            )
        if _explicit_fullgraph_true():
            return fullgraph_pin
        if options.flag("primus_diffusion_parallel.activation_checkpointing", False):
            return ac_pin(
                "the compile default for a model with MoE layers under pipeline parallelism covers only what its step-time check timed "
                "(without activation checkpointing)"
            )
        return None
    if not COMPILE_MOE_DEFAULT_ON:
        return (
            f"a model that declares MoE layers (parallelism.ep_size {facts.ep}; the pin follows the model class, also for a Nucleus "
            "built without MoE layers): compile with each MoE layer run eagerly (one graph break per MoE block) is opt-in "
            f"(perf.policy.COMPILE_MOE_DEFAULT_ON is False){opt_in}"
        )
    if _explicit_fullgraph_true():
        return fullgraph_pin
    router = "token_choice" if facts.token_choice else "expert_choice"
    scope = "the compile default for a model with MoE layers without pipeline parallelism covers only what its step-time check timed"
    if options.flag("primus_diffusion_parallel.activation_checkpointing", False):
        return ac_pin(scope)
    if facts.ep != COMPILE_MOE_TIMED_EP[router]:
        return (
            f"parallelism.ep_size {facts.ep} with primus_diffusion_moe.router: {router}: {scope} ({router} at ep_size "
            f"{COMPILE_MOE_TIMED_EP[router]}){opt_in}"
        )
    backend = options.string(f"{EP_SECTION}.expert_backend", "").strip().lower()
    if router == "token_choice" and (backend or "loop") != "grouped_mm":
        return (
            f"primus_diffusion_moe.expert_backend is {backend or 'unset (loop, the token-choice default)'} with router: token_choice: "
            f"{scope} (token choice with grouped_mm){opt_in}"
        )
    if router == "expert_choice" and options.explicit(f"{EP_SECTION}.expert_backend"):
        return (
            f"primus_diffusion_moe.expert_backend: {backend} is set with router: expert_choice: {scope} (the model's own experts, "
            f"with the key unset){opt_in}"
        )
    return None


def _pp_compile_pin(facts: Facts) -> Optional[str]:
    """Why the compile default stays off under pipeline parallelism, or ``None`` when it may apply: the run is one a compiled pipeline
    supports (an explicit ``compile.enable: true`` there is refused at setup, a default must not be) and its schedule is one the default
    is on for (``COMPILE_PP_DEFAULT_ON`` set; ``1f1b``, one chunk or interleaved, and ``dualpipev`` with ``defer_wgrad: true``); a run
    that records its pipeline (``record_pipeline`` / ``record_actions``) keeps the default off, because the slice replay of a recording is
    bitwise only against an eager rank.
    """
    from primus.backends.diffusion.diffusers.compile.config import (
        CUDAGRAPH_BACKEND,
        CUDAGRAPH_MODES,
    )

    if options.explicit("primus_diffusion_pp.virtual"):
        return (
            f"parallelism.pp_size {facts.pp} > 1: the slice run (primus_diffusion_pp.virtual) refuses "
            "primus_diffusion_compile.enable: true"
        )
    schedule = options.string("primus_diffusion_pp.schedule", "1f1b").lower()
    if schedule == "zbv" and not options.flag("primus_diffusion_pp.defer_wgrad", False):
        return (
            "primus_diffusion_pp.schedule: zbv without primus_diffusion_pp.defer_wgrad: true: a compiled block's backward cannot be "
            "split into an input and a weight step, so the W steps would be empty (an explicit "
            "primus_diffusion_compile.enable: true is refused at setup)"
        )
    if options.string("primus_diffusion_pp.stage_metadata", "static").lower() == "dynamic":
        return (
            "primus_diffusion_pp.stage_metadata: dynamic refuses compile (torch would compile the blocks inside the metadata "
            "exchange; an explicit primus_diffusion_compile.enable: true is refused at setup)"
        )
    mode = options.string("primus_diffusion_compile.mode", "")
    if mode in CUDAGRAPH_MODES:
        return (
            f"primus_diffusion_compile.mode: {mode} captures CUDA graphs, which the pipeline refuses (an explicit "
            "primus_diffusion_compile.enable: true is refused at setup)"
        )
    if options.string("primus_diffusion_compile.backend", "") == CUDAGRAPH_BACKEND:
        return (
            f"primus_diffusion_compile.backend: {CUDAGRAPH_BACKEND} captures CUDA graphs, which the pipeline refuses (an explicit "
            "primus_diffusion_compile.enable: true is refused at setup)"
        )
    if not COMPILE_PP_DEFAULT_ON:
        return (
            f"parallelism.pp_size {facts.pp} > 1: compile under pipeline parallelism is opt-in "
            "(perf.policy.COMPILE_PP_DEFAULT_ON is False); set primus_diffusion_compile.enable: true to compile"
        )
    for key in ("record_pipeline", "record_actions"):
        if (
            options.explicit(f"primus_diffusion_pp.{key}")
            and options.string(f"primus_diffusion_pp.{key}", "").strip()
        ):
            return (
                f"primus_diffusion_pp.{key} is set: the slice run that replays this recording, or is compared with it, runs eagerly and "
                "its gradients are bitwise equal to the real rank's only if the real rank runs eagerly too, so the compile default stays off "
                "(set primus_diffusion_compile.enable: true to record a compiled pipeline)"
            )
    defer_wgrad = options.flag("primus_diffusion_pp.defer_wgrad", False)
    if schedule not in COMPILE_PP_DEFAULT_SCHEDULES or (schedule == "dualpipev" and not defer_wgrad):
        return (
            f"parallelism.pp_size {facts.pp} > 1 with primus_diffusion_pp.schedule: {schedule}"
            f"{' and no defer_wgrad: true' if schedule == 'dualpipev' else ''}: compile under pipeline parallelism is on by default only "
            "for schedule 1f1b (one chunk or interleaved) and dualpipev with primus_diffusion_pp.defer_wgrad: true, and opt-in for "
            "this schedule (no step-time check); set primus_diffusion_compile.enable: true to compile"
        )
    return None


def _explicit_fullgraph_true() -> bool:
    from primus.backends.diffusion.diffusers.compile.config import SECTION as COMPILE

    return options.explicit(f"{COMPILE}.fullgraph") and options.flag(f"{COMPILE}.fullgraph", True)


def _resolve_sync_free(facts: Facts, impl: str, perf: bool, compile_on: bool = False) -> Item:
    """The sync-free loop: an explicit value wins, but an explicit ``true`` whose safety condition fails is an error;
    the policy default turns it on only when ``SYNC_FREE_DEFAULT_ON`` is set, no condition fails and per-block compile
    is off (else pinned off: the default does not combine sync-free with compile; an explicit ``true`` does).
    """
    blockers = []
    if facts.pp > 1:
        blockers.append(
            "parallelism.pp_size > 1: the loss lives on the last pipeline stage and the schedule owns the step"
        )
    if facts.moe_dispatch:
        blockers.append(
            "parallelism.ep_size > 1 or primus_diffusion_moe.router: token_choice: the device-side gate is not validated with expert "
            "parameters on a second mesh, and the token-choice dispatch reads the expert counts on the host"
        )
    if impl == "torch":
        blockers.append(
            "optimizer.impl is torch (foreach AdamW), which does not honour the fused kernel's found_inf: a non-finite "
            "step could not be gated on the device"
        )
    if facts.sharding in ("ddp", "zero1"):
        blockers.append(
            f"sharding {facts.sharding}: sync-free is not validated with DDP / ZeroRedundancyOptimizer (the reducer "
            "and the zero1 partition step have no device-side found_inf gate evidence)"
        )
    if facts.spike_skip:
        blockers.append(
            "primus_diffusion_resilience.spike_action is skip: a skip needs the loss before the update, which a sync-free "
            "loop reads a step late (use spike_action: rollback, or leave the guard off)"
        )
    if _explicit(K_SYNC) is not None:
        if not options.flag(K_SYNC):
            return Item(False, "explicit")
        if blockers:
            raise ValueError(f"{K_SYNC}: true is not safe here: " + "; ".join(blockers))
        return Item(True, "explicit")
    if not perf:
        return Item(False, "default")
    if not SYNC_FREE_DEFAULT_ON:
        return Item(
            False,
            "policy",
            "default gated on the GPU sync census (perf.policy.SYNC_FREE_DEFAULT_ON is False)",
        )
    if blockers:
        return Item(False, "pinned", "; ".join(blockers))
    if compile_on:
        return Item(
            False,
            "pinned",
            "per-block compile is on: the sync-free loop has not been run together with compile; set "
            f"{K_SYNC}: true explicitly to use both",
        )
    return Item(True, "policy")


def apply(res: ResolvedPerf) -> None:
    """Make the resolved defaults visible to the code that reads ``options`` (explicit values are left alone).
    ``conservative`` injects nothing (a pipeline run's ``reshard_after_forward: false`` default excepted, which holds under
    either policy). ``optimizer.impl`` and the fold are read by the trainer from ``res``."""
    reshard = res.items.get(K_RESHARD)
    if reshard is not None and reshard.source == "policy":
        options.inject(K_RESHARD, reshard.value)
    if res.policy != "performance":
        return
    for key in (K_BF16, K_ROOT, K_UNITS, K_COMPILE):
        item = res.items[key]
        if item.source == "policy":
            options.inject(key, item.value)
