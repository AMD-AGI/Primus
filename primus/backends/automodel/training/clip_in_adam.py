###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Fold the gradient-clip scale into the fused AdamW step instead of multiplying every gradient.

WHY:
  AutoModel's ``_clip_grad_norm_impl`` ends with ``torch.nn.utils.clip_grads_with_norm_``, which on DTensor
  gradients launches one ``_foreach_mul_`` kernel per parameter, in the serial tail of the step;
  ``primus_train.fast_grad_clip`` makes that one fused multiply per device and dtype, but it is still a pass over
  every gradient. The fused AdamW kernels already read every gradient, so the multiply can ride along:
  ``torch._fused_adamw_`` takes a ``grad_scale`` tensor it divides the gradient by, and Primus's
  ``TritonFusedAdamW`` takes a ``clip_coef`` tensor it multiplies the gradient by.

WHAT (no AutoModel / torch fork):
  * wraps ``_clip_grad_norm_impl`` so that, while it runs, ``torch.nn.utils.clip_grads_with_norm_`` only RECORDS its
    calls; the returned total norm is unchanged, so the logged grad_norm is identical. Right after the call the
    recorded clip is either applied the usual way (with whatever ``clip_grads_with_norm_`` was bound, so
    ``primus_train.fast_grad_clip``'s fused multiply where that is on) or kept pending for one optimizer step (below);
  * the caller states which optimizers it steps after the clip (``steps_after_clip``). ``install()`` wraps
    ``TrainDiffusionRecipe.run_train_validation_loop``, whose iterations clip and then step exactly
    ``self.optimizer``, so that loop states it for every clip it makes. A clip made outside such a statement (another
    recipe, any other caller) gets the usual clip;
  * a global optimizer step pre-hook (``torch.optim.optimizer.register_optimizer_step_pre_hook``) runs before the step
    of EVERY torch optimizer: if a clip is pending, it hands the coefficient to that step when the optimizer is the one
    the clip was kept for (``grad_scale = 1 / coef`` on a fused ``torch.optim.AdamW``, ``clip_coef = coef`` on a
    ``TritonFusedAdamW``), and otherwise applies the clip the usual way first. A step post-hook clears the attribute
    again and drops the clip; a step that raises keeps it, so a retried step folds it again.

  The clip is kept pending only when the caller steps exactly one optimizer after it, that optimizer is either a
  ``torch.optim.AdamW`` with ``fused=True`` and no ``capturable`` / ``differentiable`` group, or a ``TritonFusedAdamW``
  whose groups all take its Triton path (no amsgrad, maximize, capturable, differentiable or tensor hyper-parameter),
  it has no ``grad_scale`` / ``found_inf`` / ``clip_coef`` of its own (no AMP grad scaler), no ``step`` of its own
  other than a pass-through wrapper of its class's (such as torch's LR schedulers install), the parameters it owns that
  have a gradient are exactly the clipped ones, every clipped gradient is fp32, and every recorded call used the same
  ``max_norm`` and the same total norm, a one-element tensor that is not a DTensor. Anything else (no statement of
  the optimizers, another optimizer, several optimizers, an optimizer outside ``torch.optim`` whose step the hooks do
  not see, an optimizer that also owns unclipped gradients, bf16 / fp16 gradients) gets the usual clip right after
  the norm, as without this patch, so no clip is lost; the first clip kept that way for each reason is logged once. A
  step called with a ``closure`` also gets the usual clip, since the closure recomputes the gradients (the hooks
  receive the step's positional arguments with the optimizer itself first, so a positional closure is the second). As
  a safeguard, a torch optimizer other than the stated one that steps while a clip is pending applies it first. A clip
  applied the usual way at a step is logged once per reason too. The setting is read at every clip, so a later job in
  the same process that turns it off gets the usual clip; ``uninstall()`` clears an attribute a failed step left
  behind. A pending clip that no step consumed (a skipped step) is dropped at the next clip call.

NUMERICS:
  The coefficient is torch's, ``min(1, max_norm / (total_norm + 1e-6))``, kept on the device (no host sync).
  ``TritonFusedAdamW`` multiplies each gradient by it in fp32, the coefficient rounded to fp32 first, as
  ``fast_grad_clip`` and torch's clip of fp32 gradients on the GPU do: the update is bit-identical to the usual clip
  followed by the step (AdamW's decoupled weight decay; ``primus/core/kernels/triton_adam.py``). torch's fused
  kernel divides the gradient by ``grad_scale`` in fp32 (``g / (1/c)`` against the usual ``g * c``: at most 1 fp32
  ulp apart). A non-finite norm behaves as torch's clip: a NaN norm gives a NaN coefficient and NaN updates, an
  infinite norm a zero coefficient (``g * 0``, or ``g / inf``, and NaN for an infinite gradient). One limit of the
  ``grad_scale`` path only: a finite total norm above ``max_norm`` times the largest fp32 value gives a coefficient
  whose fp32 reciprocal overflows, so the step sees zero gradients where the usual clip would leave them at about
  ``max_norm``. Telling the cases apart would need the norm on the host before every step, the sync this avoids; a
  norm that large means the run has already diverged. Between the clip call and the optimizer step ``p.grad`` holds
  the unclipped gradient, so code that reads the gradients there sees them unclipped.

  With ``primus_train.fast_grad_clip`` on as well, a folded clip skips its multiply, and a clip that is not folded is
  applied by it.

Settings (module config, ``primus_train:`` section):
  clip_in_adam: false   enable the fold (default off)
"""
from __future__ import annotations

import contextlib
import functools
import logging
import sys
import weakref

from primus.backends.automodel import options

logger = logging.getLogger(__name__)

_LOG_PREFIX = "[PrimusTrain-ClipInAdam]"
_MARKER = "_primus_clip_in_adam"
_LOOP_MARKER = "_primus_clip_in_adam_loop"
# Where TritonFusedAdamW lives; looked up in sys.modules, so that nothing is imported to check an optimizer: an
# instance exists only once its module was imported.
_TRITON_ADAMW_MODULE = "primus.backends.torchtitan.components.optimizer.triton_adamw"
# The attribute each foldable optimizer reads the clip from.
_GRAD_SCALE, _CLIP_COEF = "grad_scale", "clip_coef"

# One training process, one optimizer step at a time.
#   pending: the clip kept for one optimizer step (calls, coefficient, weakref to that optimizer), or None
#   step_optimizers: the caller's statement (steps_after_clip): a callable returning the optimizers it steps after a
#     clip, or None
#   folded: (weakref to the optimizer, attribute) this module set for its step, until that step ends
#   noted: the reasons already logged for a clip applied the usual way
_state: dict = {
    "pending": None,
    "step_optimizers": None,
    "folded": None,
    "handles": [],
    "utils": None,
    "impl": None,
    "loop": None,
    "reported": False,
    "noted": set(),
}


def is_enabled() -> bool:
    return options.flag("primus_train.clip_in_adam")


def _apply(calls) -> None:
    """The usual clip: torch's (or whatever ``clip_grads_with_norm_`` was) for every recorded call."""
    for clip, params, max_norm, total_norm, foreach in calls:
        clip(params, max_norm, total_norm, foreach)


def _flush() -> None:
    pending, _state["pending"] = _state["pending"], None
    if pending is not None:
        _apply(pending["calls"])


def _triton_adamw_cls():
    """``TritonFusedAdamW`` if its module is loaded, else None."""
    return getattr(sys.modules.get(_TRITON_ADAMW_MODULE), "TritonFusedAdamW", None)


def _fold_attr(optimizer):
    """The attribute through which ``optimizer``'s step takes the clip, or None if it cannot: ``grad_scale`` for a
    fused, non-capturable ``torch.optim.AdamW`` with torch's own step, ``clip_coef`` for a ``TritonFusedAdamW`` whose
    groups all take its Triton path; either with no grad scale of its own."""
    import torch

    triton_cls = _triton_adamw_cls()
    if triton_cls is not None and isinstance(optimizer, triton_cls):
        cls, attr = triton_cls, _CLIP_COEF
        groups_ok = all(cls._group_supported(g) for g in optimizer.param_groups)
    elif isinstance(optimizer, torch.optim.AdamW):
        cls, attr = torch.optim.AdamW, _GRAD_SCALE
        groups_ok = all(
            g.get("fused") and not g.get("capturable") and not g.get("differentiable")
            for g in optimizer.param_groups
        )
    else:
        return None
    own = _unwrap(cls.step)
    if _unwrap(type(optimizer).step) is not own:
        return None
    # a step set on the instance (what the caller actually calls) must be a pass-through wrapper of the class's, such
    # as the one torch's LR schedulers install; anything else may update the parameters without the hooked step
    own_step = vars(optimizer).get("step")
    if own_step is not None and _unwrap(own_step) is not own:
        return None
    if any(getattr(optimizer, name, None) is not None for name in ("grad_scale", "found_inf", "clip_coef")):
        return None
    return attr if groups_ok else None


def _foldable(optimizer) -> bool:
    """A fused, non-capturable ``torch.optim.AdamW`` or a ``TritonFusedAdamW`` on its Triton path, with its class's
    own step and no grad scale of its own."""
    return _fold_attr(optimizer) is not None


def _unwrap(fn):
    """Through ``functools.wraps`` wrappers and bound methods, to the function underneath."""
    while True:
        if getattr(fn, "__wrapped__", None) is not None:
            fn = fn.__wrapped__
        elif getattr(fn, "__func__", None) is not None:
            fn = fn.__func__
        else:
            return fn


def _clips_exactly_its_params(optimizer, params) -> bool:
    """The optimizer owns every clipped parameter, and every parameter it owns that has a gradient was clipped: the
    folded scale applies to the whole optimizer, so it must not reach a gradient the clip left alone."""
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    owned_ids = {id(p) for p in owned}
    clipped_ids = {id(p) for p in params}
    return clipped_ids <= owned_ids and all(p.grad is None or id(p) in clipped_ids for p in owned)


def _fp32_grads(params) -> bool:
    """Only fp32 gradients: the usual clip rounds a bf16 / fp16 ``g * c`` to the gradient's dtype before Adam reads it,
    while torch's fused kernel divides in fp32 without that rounding."""
    import torch

    return all(p.grad is None or p.grad.dtype == torch.float32 for p in params)


def _local_scalar(total_norm) -> bool:
    """A one-element tensor that is not a DTensor, as AutoModel's clip returns: the coefficient made from it is
    handed to the optimizer's kernels as it is."""
    import torch
    from torch.distributed.tensor import DTensor

    return (
        isinstance(total_norm, torch.Tensor)
        and not isinstance(total_norm, DTensor)
        and total_norm.numel() == 1
    )


@contextlib.contextmanager
def steps_after_clip(optimizers_fn):
    """Within this block, every clip is followed by a step of exactly the optimizers ``optimizers_fn()`` returns
    (called at each clip). Only clips made under such a statement can be folded."""
    previous = _state["step_optimizers"]
    _state["step_optimizers"] = optimizers_fn
    try:
        yield
    finally:
        _state["step_optimizers"] = previous


def _stated_optimizers():
    provider = _state["step_optimizers"]
    if provider is None:
        return None
    optimizers = provider()
    if optimizers is None:
        return None
    return list(optimizers) if isinstance(optimizers, (list, tuple)) else [optimizers]


def _fold_target(calls):
    """``(optimizer, "")`` to fold the clip into, or ``(None, why not)`` for the usual clip (module docstring)."""
    optimizers = _stated_optimizers()
    if optimizers is None:
        return None, "the clip was made outside a loop that states the optimizers it steps"
    if len(optimizers) != 1:
        return None, f"{len(optimizers)} optimizers step after the clip"
    optimizer = optimizers[0]
    name = type(optimizer).__name__
    if not _foldable(optimizer):
        return None, f"{name} is not a fused torch AdamW or a TritonFusedAdamW whose step can take the clip"
    _, _, max_norm, total_norm, _ = calls[0]
    if any(c[2] != max_norm or c[3] is not total_norm for c in calls):
        return None, "the clip's calls differ in max_norm or total norm"
    if not _local_scalar(total_norm):
        return None, "the total norm is not a one-element local tensor"
    params = [p for c in calls for p in c[1]]
    if not _fp32_grads(params):
        return None, "not every clipped gradient is fp32"
    if not _clips_exactly_its_params(optimizer, params):
        return None, f"{name} does not own exactly the clipped parameters that have a gradient"
    return optimizer, ""


def _note(reason: str) -> None:
    if reason in _state["noted"]:
        return
    _state["noted"].add(reason)
    logger.warning(
        "%s a gradient clip is applied the usual way, not folded into the optimizer step: %s. "
        "Further clips for this reason are not logged.",
        _LOG_PREFIX,
        reason,
    )


def wrap_clip_impl(original_impl, torch_module=None):
    """``_clip_grad_norm_impl`` with the final scaling recorded, then applied or kept pending. ``torch_module`` is
    injectable for tests."""
    import torch as _torch

    torch_mod = torch_module or _torch

    def wrapper(*args, **kwargs):
        # A clip no optimizer step consumed (the loop skipped the step) is dropped: its gradients were never used, and
        # applying it now would scale the next step's gradients with a stale coefficient. A scale a failed folded step
        # left on its optimizer goes with it.
        _state["pending"] = None
        _clear_folded()
        utils = torch_mod.nn.utils
        original_clip = utils.clip_grads_with_norm_
        calls = []

        def record(parameters, max_norm, total_norm, foreach=None):
            params = [parameters] if isinstance(parameters, torch_mod.Tensor) else list(parameters)
            calls.append((original_clip, params, max_norm, total_norm, foreach))

        utils.clip_grads_with_norm_ = record
        try:
            total = original_impl(*args, **kwargs)
        finally:
            utils.clip_grads_with_norm_ = original_clip
        # the setting is read per clip, so a later job in the same process that turns the fold off gets the usual
        # clip from the wrapper an earlier job installed
        target, reason = (None, "") if not (calls and is_enabled()) else _fold_target(calls)
        if target is None:
            if reason:
                _note(reason)
            _apply(calls)
        else:
            _, _, max_norm, total_norm, _ = calls[0]
            coef = torch_mod.clamp(max_norm / (total_norm + 1e-6), max=1.0)
            _state["pending"] = {"calls": calls, "coef": coef, "target": weakref.ref(target)}
        return total

    setattr(wrapper, _MARKER, True)
    return wrapper


def _clear_folded() -> None:
    """Clear the attribute this module set on an optimizer whose folded step raised (the only reference to it is
    here)."""
    folded, _state["folded"] = _state["folded"], None
    if folded is None:
        return
    ref, attr = folded
    optimizer = ref()
    if optimizer is not None:
        setattr(optimizer, attr, None)


def _closure(optimizer, args, kwargs):
    """The ``closure`` the step was called with, or None. torch's step hooks get the step's positional arguments as the
    wrapped step received them, the optimizer itself first (``Optimizer.profile_hook_step``)."""
    if args and args[0] is optimizer:
        args = args[1:]
    return args[0] if args else kwargs.get("closure")


def _pre_step(optimizer, args, kwargs):
    import torch

    # a step that raised left its attribute set: cleared before this step, whichever optimizer it is, so folding
    # another optimizer never overwrites the only reference to it
    _clear_folded()
    pending = _state["pending"]
    if pending is None:
        return None
    name = type(optimizer).__name__
    if pending["target"]() is not optimizer:
        attr, reason = None, f"{name} stepped while the clip was kept for another optimizer"
    elif _closure(optimizer, args, kwargs) is not None:
        attr, reason = None, "the optimizer step was called with a closure, which recomputes the gradients"
    else:
        attr = _fold_attr(optimizer)
        reason = f"{name} could no longer take the clip at its step"
    if attr is not None:
        # the clip stays pending until the step completes (_post_step): a step that raises and is retried folds it again
        coef = pending["coef"]
        if attr == _GRAD_SCALE:
            # fused Adam takes a float32 scale; it divides each gradient by it
            value = (1.0 / coef).to(dtype=torch.float32)
        else:
            # TritonFusedAdamW multiplies each gradient by it in fp32, as the usual clip of fp32 gradients does
            value = coef.to(dtype=torch.float32)
        setattr(optimizer, attr, value)
        _state["folded"] = (weakref.ref(optimizer), attr)
        if not _state["reported"]:
            _state["reported"] = True
            logger.info(
                "%s first gradient clip folded into the fused AdamW step (%s.%s)",
                _LOG_PREFIX,
                name,
                attr,
            )
    else:
        _note(reason)
        _flush()
    return None


def _post_step(optimizer, args, kwargs) -> None:
    folded = _state["folded"]
    if folded is not None and folded[0]() is optimizer:
        setattr(optimizer, folded[1], None)
        _state["folded"] = None
        pending = _state["pending"]
        if pending is not None and pending["target"]() is optimizer:
            _state["pending"] = None


def _optimizer_list(recipe):
    return getattr(recipe, "optimizer", None)


def wrap_loop(recipe_cls) -> bool:
    """Make ``recipe_cls.run_train_validation_loop`` state that each clip is followed by a step of
    ``self.optimizer`` (what the diffusion recipe's loop does). Idempotent; ``recipe_cls`` is injectable for tests.
    """
    loop = recipe_cls.run_train_validation_loop
    if getattr(loop, _LOOP_MARKER, False):
        return False

    @functools.wraps(loop)
    def run_train_validation_loop(self, *args, **kwargs):
        with steps_after_clip(lambda: _optimizer_list(self)):
            return loop(self, *args, **kwargs)

    setattr(run_train_validation_loop, _LOOP_MARKER, True)
    recipe_cls.run_train_validation_loop = run_train_validation_loop
    _state["loop"] = (recipe_cls, loop)
    return True


def install(utils_module=None, recipe_cls=None) -> bool:
    """Patch AutoModel's clip implementation and its diffusion recipe's loop, and register the global optimizer step
    hooks. Idempotent; ``utils_module`` and ``recipe_cls`` are injectable for tests."""
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    if utils_module is None:
        from nemo_automodel.components.training import utils as utils_module
    impl = utils_module._clip_grad_norm_impl
    if getattr(impl, _MARKER, False):
        return False
    if recipe_cls is None:
        from nemo_automodel.recipes.diffusion.train import (
            TrainDiffusionRecipe as recipe_cls,
        )
    utils_module._clip_grad_norm_impl = wrap_clip_impl(impl)
    _state.update(pending=None, folded=None, utils=utils_module, impl=impl)
    wrap_loop(recipe_cls)
    if not _state["handles"]:
        _state["handles"] = [
            register_optimizer_step_pre_hook(_pre_step),
            register_optimizer_step_post_hook(_post_step),
        ]
    fast = "; a clip that is not folded keeps primus_train.fast_grad_clip's multiply"
    logger.info(
        "%s gradient-clip scale folded into the fused AdamW step (torch's grad_scale, "
        "TritonFusedAdamW's clip_coef) when eligible%s",
        _LOG_PREFIX,
        fast if options.flag("primus_train.fast_grad_clip") else "",
    )
    return True


def uninstall() -> None:
    """Undo ``install()`` (tests, and a later job in the same process)."""
    _clear_folded()  # a folded step raised: do not leave its scale on an optimizer that may be reused
    for handle in _state["handles"]:
        handle.remove()
    if _state["utils"] is not None:
        _state["utils"]._clip_grad_norm_impl = _state["impl"]
    if _state["loop"] is not None:
        recipe_cls, loop = _state["loop"]
        recipe_cls.run_train_validation_loop = loop
    _state.update(
        pending=None,
        step_optimizers=None,
        folded=None,
        handles=[],
        utils=None,
        impl=None,
        loop=None,
        reported=False,
        noted=set(),
    )
