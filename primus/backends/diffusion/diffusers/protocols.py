###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Protocols between the components of the diffusers path.

Objectives, samplers, the engine, the weight exporter and the extension points are
structural protocols, so each lives in its own package and plugs in without importing the
others. Import-light: tensors appear only in annotations.

``Engine`` follows the method set veRL engines implement (veRL ``BaseEngine`` and VeRL-Omni
``DiffusersFSDPEngine``), so the RL plugin engine can wrap Primus's engine instead of
translating it, and every pretraining improvement reaches RL.
"""

from __future__ import annotations

import contextlib
import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

from primus.backends.diffusion.diffusers.interface import (
    FLAG_REQUESTS,
    Conditioning,
    PrimusDiffusionModel,
    as_degree,
    as_flag,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

Batch = Mapping[str, Any]
PredictFn = Callable[..., "torch.Tensor"]  # (latents, timestep, conditioning, guidance=None) -> output
#: ``loss_function(outputs, batch) -> (loss, metrics)``: model output first, as in veRL loss functions.
LossFn = Callable[[Any, Batch], Tuple["torch.Tensor", Dict[str, float]]]
Metrics = Dict[str, float]


# --------------------------------------------------------------------------- objectives
@dataclass
class LossOutput:
    loss: "torch.Tensor"
    metrics: Metrics = field(default_factory=dict)


@runtime_checkable
class Objective(Protocol):
    """Turns a batch and a model into a loss (flow matching, DPO, ...)."""

    def compute_loss(
        self,
        model: PrimusDiffusionModel,
        batch: Batch,
        *,
        generator: Optional["torch.Generator"] = None,
    ) -> LossOutput: ...


# --------------------------------------------------------------------------- samplers
@dataclass
class Trajectory:
    """A recorded denoising trajectory, enough to replay and recompute log-probabilities."""

    latents: List["torch.Tensor"]  #: x_0 (noise) ... x_T, length steps + 1
    timesteps: List["torch.Tensor"]  #: one per step
    log_probs: Optional[List["torch.Tensor"]] = None  #: per step, when the sampler is stochastic
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SamplerOutput:
    latents: "torch.Tensor"
    trajectory: Optional[Trajectory] = None


@runtime_checkable
class Sampler(Protocol):
    """ODE (deterministic) or SDE (stochastic, with per-step log-probabilities) sampler."""

    def sample(
        self,
        predict: PredictFn,
        noise: "torch.Tensor",
        conditioning: Conditioning,
        *,
        num_steps: int,
        negative_conditioning: Optional[Conditioning] = None,
        guidance_scale: Optional[float] = None,
        generator: Optional["torch.Generator"] = None,
        record_trajectory: bool = False,
    ) -> SamplerOutput: ...

    def replay_log_probs(
        self,
        predict: PredictFn,
        trajectory: Trajectory,
        conditioning: Conditioning,
        *,
        negative_conditioning: Optional[Conditioning] = None,
        guidance_scale: Optional[float] = None,
    ) -> "torch.Tensor":
        """Recompute per-step log-probabilities of a recorded trajectory under ``predict``."""
        ...


# --------------------------------------------------------------------------- engine
@runtime_checkable
class Engine(Protocol):
    """Training/RL engine: one object serves a flow-matching step and a FlowGRPO-style step.

    Mirrors veRL ``BaseEngine``. ``loss_function(outputs, batch)`` returns ``(loss, metrics)``;
    for pretraining Primus passes ``Objective``-backed loss functions, for RL the framework
    passes its own.
    """

    def initialize(self) -> None:
        """Build the model, optimizer and LR scheduler."""
        ...

    @property
    def is_param_offload_enabled(self) -> bool: ...

    @property
    def is_optimizer_offload_enabled(self) -> bool: ...

    def get_data_parallel_size(self) -> int: ...

    def get_data_parallel_rank(self) -> int: ...

    def get_data_parallel_group(self) -> Any: ...

    def is_mp_src_rank_with_outputs(self) -> bool:
        """True on the rank that holds outputs after model/context parallelism."""
        ...

    def train_mode(self, **kwargs: Any) -> AbstractContextManager: ...

    def eval_mode(self, **kwargs: Any) -> AbstractContextManager: ...

    def optimizer_zero_grad(self) -> None: ...

    def optimizer_step(self) -> float:
        """One optimizer update; returns the gradient norm."""
        ...

    def lr_scheduler_step(self) -> Any:
        """Advance the scheduler; returns the new learning rate(s)."""
        ...

    def forward_backward_batch(self, batch: Batch, loss_function: LossFn, forward_only: bool = False) -> Any:
        """Forward (and backward unless ``forward_only``) on a batch with the given loss."""
        ...

    def train_batch(self, batch: Batch, loss_function: LossFn) -> Mapping[str, Any]:
        """zero_grad, forward_backward, optimizer_step; metrics include ``grad_norm``."""
        ...

    def infer_batch(self, batch: Batch, loss_function: Optional[LossFn] = None) -> Any:
        """Forward only, no grad."""
        ...

    def compute_log_probs(
        self, trajectory: Trajectory, conditioning: Conditioning, **kwargs: Any
    ) -> "torch.Tensor":
        """Convenience for Primus-side callers. veRL computes log-probs through ``infer_batch`` with a loss
        function, which the RL wrapper uses; this is the same computation without the wrapper."""
        ...

    def disable_adapter(self) -> AbstractContextManager:
        """Context manager running the model with LoRA off (the reference policy); no-op for full-weight."""
        ...

    def get_per_tensor_param(
        self, **kwargs: Any
    ) -> Tuple[Iterator[Tuple[str, "torch.Tensor"]], Optional[dict]]:
        """Full tensors one at a time with diffusers names, plus an optional PEFT config."""
        ...

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True) -> None:
        """Offload / reload model, optimizer state and gradients."""
        ...

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs: Any,
    ) -> None: ...

    def load_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        del_local_after_load: bool = True,
        **kwargs: Any,
    ) -> None: ...


# --------------------------------------------------------------------------- export
@runtime_checkable
class WeightExporter(Protocol):
    """Exports weights with diffusers names (full tensors gathered layer by layer, or LoRA only)."""

    def export(
        self, model: PrimusDiffusionModel, *, lora_only: bool = False
    ) -> Iterator[Tuple[str, "torch.Tensor"]]: ...


# --------------------------------------------------------------------------- extension points
@runtime_checkable
class ModelBuildHook(Protocol):
    """Called by the trainer at model build, in ``order``, to transform the model.

    Attention, quantization and parallel wrapping register one each. A hook returns the
    (possibly wrapped) model. ``order`` fixes the sequence: the convention is attention
    (100) < quantization (200) < [LoRA, 250] < activation checkpointing (300) < FSDP wrapping (400).
    """

    name: str
    order: int

    def applies(self, model: PrimusDiffusionModel, config: Any) -> bool: ...

    def apply(self, model: PrimusDiffusionModel, config: Any) -> PrimusDiffusionModel: ...

    # Optional (not a protocol member, so hooks without it still satisfy the protocol):
    #     def capability_requests(self, config) -> Mapping[str, Any]
    # The model capabilities the hook needs under the current options (keys of ``registry.validate_requests``,
    # e.g. ``{"fp8": True}``); the trainer merges them from every registered hook at ``setup()``.


@runtime_checkable
class StateProvider(Protocol):
    """Contributes state to checkpoints (data-loader position, RNG, counters) under ``name``."""

    name: str

    def state_dict(self) -> Dict[str, Any]: ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


@runtime_checkable
class StepCallback(Protocol):
    """Observes the training loop. All methods are optional in spirit but required by the protocol;
    subclass ``BaseStepCallback`` for no-op defaults."""

    def on_train_begin(self, trainer: Any) -> None: ...

    def on_step_begin(self, trainer: Any, step: int) -> None: ...

    def on_step_end(self, trainer: Any, step: int, metrics: Metrics) -> None: ...

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None: ...

    def on_train_end(self, trainer: Any) -> None: ...


@runtime_checkable
class StepGuard(Protocol):
    """Decides, after a step's loss is known and before the optimizer update, whether to go on.

    ``check`` returns ``None`` (update as usual), ``"skip"`` (drop this step's gradients, no update),
    ``"rollback"`` (reload the latest complete checkpoint and continue from it) or ``"stop"`` (drop this step's
    gradients and end the run cleanly: the loop leaves, then the final save, export and ``on_train_end`` run as
    after the last step; used by stop-at-target runs; the data cursor in that final checkpoint is one step ahead of
    the last applied update, because the stopping step's batch was already read). ``loss`` is the logged (data-parallel mean) loss, identical
    on every rank, so every rank takes the same decision. A guard may raise to abort the run."""

    def check(self, trainer: Any, step: int, loss: float) -> Optional[str]: ...


class BaseStepCallback:
    """No-op defaults for :class:`StepCallback`."""

    def on_train_begin(self, trainer: Any) -> None:
        pass

    def on_step_begin(self, trainer: Any, step: int) -> None:
        pass

    def on_step_end(self, trainer: Any, step: int, metrics: Metrics) -> None:
        pass

    def on_checkpoint(self, trainer: Any, step: int, path: str) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass


#: The engine applies LoRA between the hooks below and above this order; no hook may sit on it.
LORA_SLOT = 250


# --------------------------------------------------------------------------- component registry
class ExtensionPoints:
    """What the trainer calls. PRs register components here instead of editing the trainer."""

    def __init__(self) -> None:
        self.model_build_hooks: List[ModelBuildHook] = []
        self.state_providers: Dict[str, StateProvider] = {}
        self.step_callbacks: List[StepCallback] = []
        self.step_guards: List[StepGuard] = []

    def add_model_build_hook(self, hook: ModelBuildHook) -> None:
        if hook.order == LORA_SLOT:
            raise ValueError(
                f"model build hook {hook.name!r}: order {LORA_SLOT} is the engine's LoRA slot (hooks run at "
                f"<= {LORA_SLOT - 1} before it and >= {LORA_SLOT + 1} after it)"
            )
        if any(h.name == hook.name for h in self.model_build_hooks):
            raise ValueError(f"model build hook {hook.name!r} is already registered")
        self.model_build_hooks.append(hook)
        self.model_build_hooks.sort(key=lambda h: h.order)

    def capability_requests(self, config: Any = None) -> Dict[str, Any]:
        """Merge ``hook.capability_requests(config)`` of every registered hook (flags OR, degrees max, booleans count as 0/1)."""
        merged: Dict[str, Any] = {}
        for hook in self.model_build_hooks:
            fn = getattr(hook, "capability_requests", None)
            for key, value in ((fn(config) if fn is not None else None) or {}).items():
                if value is None:
                    continue
                if key in FLAG_REQUESTS:
                    flag = as_flag(value)  # parsed first, so a bad string after a True one still raises
                    merged[key] = as_flag(merged.get(key, False)) or flag
                else:  # a degree (cp, tp, ep, pp, ...): the largest request wins; a boolean counts as 0 or 1
                    merged[key] = max(as_degree(merged.get(key, 0)), as_degree(value))
        return merged

    def add_state_provider(self, provider: StateProvider) -> None:
        if provider.name in self.state_providers:
            raise ValueError(f"state provider {provider.name!r} is already registered")
        self.state_providers[provider.name] = provider

    def add_step_callback(self, callback: StepCallback) -> None:
        """Callbacks run in ascending ``priority`` (attribute, default 100), registration order within a priority:
        resilience (50) before metrics (100), so the metrics and MLflow see the keys resilience adds."""
        self.step_callbacks.append(callback)
        self.step_callbacks.sort(key=lambda c: getattr(c, "priority", 100))

    def add_step_guard(self, guard: StepGuard) -> None:
        self.step_guards.append(guard)

    def guards_need_loss(self) -> bool:
        """True when a guard reads the loss (a guard without a ``needs_loss`` attribute is assumed to)."""
        return any(self._needs_loss(g) for g in self.step_guards)

    @staticmethod
    def _needs_loss(guard: Any) -> bool:
        flag = getattr(guard, "needs_loss", True)
        return bool(flag() if callable(flag) else flag)

    def check_step(
        self, trainer: Any, step: int, loss: float, *, needs_loss: Optional[bool] = None
    ) -> Optional[str]:
        """Ask every guard (all see the loss); ``"stop"`` outranks ``"rollback"``, which outranks ``"skip"``;
        ``None`` when all agree to go on.

        ``needs_loss`` selects guards: ``None`` asks all (the sync loop). The sync-free loop asks twice per step: before
        the update with ``needs_loss=False`` (guards that decide without the loss, e.g. stop-at-target; ``loss`` is NaN and
        must not be read) and, when the step's metrics reach the host one step late, with ``needs_loss=True`` and the
        real loss."""
        guards = [g for g in self.step_guards if needs_loss is None or self._needs_loss(g) == needs_loss]
        actions = {g.check(trainer, step, loss) for g in guards}
        for action in ("stop", "rollback", "skip"):
            if action in actions:
                return action
        return None

    def build_model(
        self,
        model: PrimusDiffusionModel,
        config: Any,
        *,
        min_order: Optional[int] = None,
        max_order: Optional[int] = None,
    ) -> PrimusDiffusionModel:
        """Run the applicable hooks whose ``order`` is in ``[min_order, max_order]`` (open ends allowed).

        The engine runs ``order <= 249`` (attention, quantization swaps: they need the plain model's
        names and capabilities), then applies LoRA (slot 250), then ``order >= 251`` (activation
        checkpointing, FSDP wrapping: they wrap the PEFT model)."""
        for hook in self.model_build_hooks:
            if (min_order is not None and hook.order < min_order) or (
                max_order is not None and hook.order > max_order
            ):
                continue
            if hook.applies(model, config):
                model = hook.apply(model, config)
        return model

    def collect_state(self) -> Dict[str, Dict[str, Any]]:
        return {name: p.state_dict() for name, p in self.state_providers.items()}

    def restore_state(self, state: Mapping[str, Mapping[str, Any]]) -> None:
        missing = sorted(set(state) - set(self.state_providers))
        if missing:
            raise KeyError(f"checkpoint has state for unregistered provider(s): {missing}")
        for name, provider_state in state.items():
            self.state_providers[name].load_state_dict(provider_state)

    def fire(self, event: str, *args: Any, **kwargs: Any) -> None:
        for cb in self.step_callbacks:
            getattr(cb, event)(*args, **kwargs)

    def fire_optional(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Like ``fire`` for events a callback may not implement (``on_train_abort``: the loop is leaving on an
        error; stop threads and close runs, never do collectives). A failing handler does not mask the error.
        """
        for cb in self.step_callbacks:
            handler = getattr(cb, event, None)
            if handler is not None:
                try:
                    handler(*args, **kwargs)
                except Exception:  # noqa: BLE001 - an abort handler must not mask the original error
                    logging.getLogger(__name__).debug("%s.%s failed", type(cb).__name__, event, exc_info=True)

    def fire_if_present(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Like ``fire`` for events a callback may not implement (``on_metrics``: the metrics of a step reached the host,
        which in a sync-free loop is later than ``on_step_end``). Unlike ``fire_optional`` an error propagates.
        """
        for cb in self.step_callbacks:
            handler = getattr(cb, event, None)
            if handler is not None:
                handler(*args, **kwargs)

    @contextlib.contextmanager
    def eval_scope(self, trainer: Any):
        """One evaluation pass (validation loss, validation sampling): enter, for the whole pass, the ``eval_scope(trainer)`` context
        manager of every callback that has one (an optional member, like ``on_setup``), in priority order, and leave them in the reverse
        order, also when the pass raises. A callback that keeps state evaluation must not change (delayed quantization scales) takes it
        before the pass and puts it back after. The scope is a pass and not a forward: an evaluation calls the model many times.
        """
        with contextlib.ExitStack() as stack:
            for cb in self.step_callbacks:
                scope = getattr(cb, "eval_scope", None)
                if scope is not None:
                    stack.enter_context(scope(trainer))
            yield

    @contextlib.contextmanager
    def precompile_scope(self, trainer: Any):
        """One warm-up pass in the forward of later steps (the A6W4 -> FP8 forward switch): enter the ``precompile_scope(trainer)`` context
        manager of every callback that has one (an optional member, like ``eval_scope``), in priority order, and leave them in the reverse order,
        also when the pass raises. Each yields whether it put the model in that forward; the scope yields ``True`` when any did, and the warm-up
        then runs its passes once more inside it, so the compiled graphs and kernels of those steps are built before the first step.
        """
        with contextlib.ExitStack() as stack:
            active = False
            for cb in self.step_callbacks:
                scope = getattr(cb, "precompile_scope", None)
                if scope is not None:
                    active = bool(stack.enter_context(scope(trainer))) or active
            yield active

    def validate_setup(self, trainer: Any) -> None:
        """Run ``on_setup(trainer)`` of every callback that has one; the trainer is to call it
        in ``setup()`` (before the model is built): a callback refuses a bad configuration here instead of at ``on_train_begin``. Errors propagate.
        """
        for cb in self.step_callbacks:
            handler = getattr(cb, "on_setup", None)
            if handler is not None:
                handler(trainer)

    def notify_rollback(self, restored_step: int) -> None:
        """Tell the guards the loop restored ``restored_step`` (they drop what they saw after it)."""
        for g in self.step_guards:
            handler = getattr(g, "on_rollback", None)
            if handler is not None:
                handler(restored_step)


#: The process-wide instance the trainer reads. Packages register at import time, so a feature joins
#: by being imported (see ``models/__init__.load_all`` and each package's ``register()``), never by
#: editing the trainer.
extension_points = ExtensionPoints()


def register_model_build_hook(hook: ModelBuildHook) -> ModelBuildHook:
    extension_points.add_model_build_hook(hook)
    return hook


def register_state_provider(provider: StateProvider) -> StateProvider:
    extension_points.add_state_provider(provider)
    return provider


def register_step_guard(guard: StepGuard) -> StepGuard:
    extension_points.add_step_guard(guard)
    return guard


def register_step_callback(callback: StepCallback) -> StepCallback:
    extension_points.add_step_callback(callback)
    return callback
