###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Shared activation-checkpointing application for diffusion parallelizers.

WHY THIS IS SHARED:
  Every diffusion model on this path wants the same three settings -- full,
  selective, off -- applied to whatever attributes hold its transformer blocks.
  Only those attribute names differ between models. Two bugs in this area are
  invisible at runtime, so they are decided once, here:

  - ``"selective"`` is a non-empty string and therefore truthy, so a bare
    ``if activation_checkpointing:`` followed by the full-AC branch silently makes
    ``selective`` and ``full`` the same thing.
  - ``"false"`` is *also* a non-empty string, so the same test enables
    checkpointing on a run configured to have none.

  The wrapping itself is AutoModel's: ``apply_full_layer_checkpointing_to_layers``
  and ``apply_selective_checkpointing_to_layers`` from
  ``nemo_automodel.components.distributed.activation_checkpointing``. This module
  only chooses which blocks to hand them.

WHY THERE IS A STRIDE:
  Off, selective and full are three points, and at long sequence lengths none of
  them is the right size. Peak activation memory is reached at the end of the
  forward pass, so checkpointing k of the N blocks sheds roughly k/N of it and
  costs roughly k/N of the recompute. A stride of n wraps block indices 0, n, 2n
  and so on, counted across all the block lists; 0 or 1 is plain full AC. It
  applies to full AC only: selective AC decides per operation inside every
  block, so a per-block stride would compose two granularities.

WHY SELECTIVE AC IS TOLD ABOUT PRIMUS-TURBO'S ATTENTION:
  AutoModel's selective policy keeps the outputs of the ops it lists (PyTorch's
  own attention ops, matmuls, collectives) and recomputes every other op. The
  attention overrides run Primus-Turbo's attention, a custom op it does not
  list, so without this the whole attention forward -- the costliest op in a
  long-sequence block -- would run again in the backward. Turbo's attention
  forward ops are added to the list; keeping their output costs one activation
  per kernel call (under ring context parallelism, one per ring step).

WHY FULL AC CAN KEEP THE SELF-ATTENTION OUTPUT (apply_keeping_self_attention):
  Under full AC each block's forward runs twice, and on long sequences
  self-attention is most of it. Selective checkpointing that saves only the
  self-attention op's outputs (the result and the softmax log-sum-exp) and
  recomputes everything else removes the second attention forward: the
  recompute rebuilds Q, K and V from the cheap projections and gets the saved
  outputs back at the attention op, so the backward sees the same tensors as
  under full AC. Saving the whole attention call instead, or leaving it out of
  the checkpoint, would also keep Q, K and V (four times the memory). Cross-
  attention (keys of another length, e.g. a text prompt) is cheap to recompute
  and its output is as large, so it is not kept. AutoModel's own selective
  policy keeps every matmul output as well, which is the memory this avoids.
"""
from __future__ import annotations

import contextlib
import functools
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Spellings that mean "off" but are truthy in Python. Some CLI and config paths
# forward the flag as a raw string.
AC_OFF_VALUES = frozenset({"false", "0", "off", "no", "none", ""})
# Spellings of full AC. Any other string is refused rather than taken as truthy.
AC_FULL_VALUES = frozenset({"true", "1", "on", "yes", "full"})

# What apply() did, for logging and for tests to assert against.
MODE_OFF = "off"
MODE_FULL = "full"
MODE_SELECTIVE = "selective"
MODE_NO_BLOCKS = "no-blocks"
MODE_KEEP_SELF_ATTENTION = "full-keep-self-attention"

# Primus-Turbo's attention forward ops, as ``torch.ops`` paths. They exist once
# Turbo is imported, which the attention overrides do when they install.
TURBO_ATTENTION_FORWARD_OPS = (
    "primus_turbo.attention_aiter_forward_impl.default",
    "primus_turbo.attention_triton_forward_impl.default",
)

# PyTorch's fused SDPA forwards, as ``torch.ops`` paths.
_SDPA_FORWARD_OPS = (
    "aten._scaled_dot_product_flash_attention",
    "aten._scaled_dot_product_flash_attention_for_cpu",
    "aten._scaled_dot_product_efficient_attention",
    "aten._scaled_dot_product_cudnn_attention",
    "aten._scaled_dot_product_fused_attention_overrideable",
)

# flash-attn's forwards, as ``torch.ops`` paths: diffusers' ``flash`` attention backend calls ``flash_attn_func``,
# which dispatches these custom ops (q, k and v in [b, s, h, d], packed [t, h, d] for varlen).
_FLASH_ATTN_FORWARD_OPS = (
    "flash_attn._flash_attn_forward",
    "flash_attn._flash_attn_varlen_forward",
)

# Attention forwards whose outputs apply_keeping_self_attention keeps. Each is one dispatcher op per call, which is
# what selective checkpointing can see: Primus-Turbo's attention (a custom op inside its autograd function),
# flash-attn's forwards and PyTorch's fused SDPA forwards. Ops missing from the running build are skipped.
ATTENTION_FORWARD_OPS = TURBO_ATTENTION_FORWARD_OPS + _FLASH_ATTN_FORWARD_OPS + _SDPA_FORWARD_OPS


def _resolve_op(dotted_path: str) -> Any:
    import torch

    obj = torch.ops
    try:
        for part in dotted_path.split("."):
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def save_attention_under_selective_ac(
    helpers: Any, names: Sequence[str] = TURBO_ATTENTION_FORWARD_OPS
) -> List[str]:
    """Add the registered ops among ``names`` to AutoModel's selective-AC save set.

    AutoModel's policy reads the set at call time, so this applies to blocks
    wrapped before or after it. Returns the names that are registered (empty
    when none is, or when ``helpers`` has no save set).
    """
    save_ops = getattr(helpers, "_SELECTIVE_AC_MUST_SAVE_OPS", None)
    if save_ops is None:
        return []
    found = {name: op for name in names if (op := _resolve_op(name)) is not None}
    if found:
        helpers._SELECTIVE_AC_MUST_SAVE_OPS = frozenset(save_ops) | frozenset(found.values())
    return sorted(found)


def upstream_helpers():
    """AutoModel's activation-checkpointing module, which does the wrapping."""
    from nemo_automodel.components.distributed import activation_checkpointing

    return activation_checkpointing


def normalize(value: Any) -> Any:
    """Map a string setting to False, True or ``"selective"``; leave other types alone.

    Deliberately does not coerce to bool: ``"selective"`` has to survive so the
    caller can still distinguish it from full AC. Case and surrounding whitespace
    are ignored, and any other string raises, so a typo such as ``"selectve"``
    cannot run full AC by being truthy.
    """
    if not isinstance(value, str):
        return value
    key = value.strip().lower()
    if key in AC_OFF_VALUES:
        return False
    if key in AC_FULL_VALUES:
        return True
    if key == MODE_SELECTIVE:
        return MODE_SELECTIVE
    raise ValueError(
        f"activation_checkpointing={value!r} is not recognised; use true, false, full or selective"
    )


def _check_stride(stride: Any) -> int:
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 0:
        raise ValueError(
            f"the activation-checkpointing stride must be 0 (every block) or a positive integer, got {stride!r}"
        )
    return stride


def _block_list(model: Any, name: str) -> Any:
    """The block list at ``name``, or None when any part of it is missing.

    ``name`` may be dotted to reach a list held by a container module, for
    example ``mode_blocks.image`` inside an ``nn.ModuleDict``, whose keys are
    attributes. Plain ``getattr`` per part rather than ``nn.Module.get_submodule``,
    which raises on a missing name and accepts only modules.
    """
    obj = model
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def apply(
    helpers: Any,
    model: Any,
    block_attrs: Sequence[str],
    value: Any,
    *,
    enable_compile: bool = False,
    stride: int = 0,
    log_prefix: str,
) -> Tuple[str, int]:
    """Apply activation checkpointing to the model's transformer blocks.

    Args:
        helpers: AutoModel's activation-checkpointing module (see
            ``upstream_helpers``), passed in so tests can record the calls.
        block_attrs: attributes holding block lists, in a stable order. All of
            them are covered, so a model with dual-stream and single-stream
            lists gets both. A dotted name reaches a list inside a container
            module; a name missing at any part is skipped.
        value: the raw ``activation_checkpointing`` setting.
        stride: with full AC, wrap only every nth block. 0 or 1 wraps every
            block. Refused with selective AC.
        log_prefix: the caller's log tag.

    Returns:
        ``(mode, count)``, where ``count`` is the number of blocks wrapped.
    """
    stride = _check_stride(stride)
    value = normalize(value)
    if not value:
        logger.info("%s activation checkpointing OFF", log_prefix)
        return MODE_OFF, 0

    block_lists = [found for attr in block_attrs if (found := _block_list(model, attr)) is not None]
    if not block_lists:
        logger.warning(
            "%s activation_checkpointing requested but the model has none of the block "
            "lists %s; nothing checkpointed.",
            log_prefix,
            ", ".join(block_attrs),
        )
        return MODE_NO_BLOCKS, 0

    layers = [block for block_list in block_lists for block in block_list]

    if helpers.is_selective_activation_checkpointing(value):
        if stride > 1:
            raise ValueError(
                "a block stride cannot be combined with selective activation "
                "checkpointing: selective AC decides per operation inside every "
                "block, so the two are different granularities. Use full AC with a "
                "stride, or selective AC on its own."
            )
        # has_kv_sharing=False: these are diffusion transformers, with no KV cache.
        helpers.apply_selective_checkpointing_to_layers(
            model, layers, False, enable_compile=bool(enable_compile)
        )
        saved = save_attention_under_selective_ac(helpers)
        logger.info(
            "%s wrapped %d blocks with SELECTIVE (partial) activation checkpointing; attention outputs kept: %s",
            log_prefix,
            len(layers),
            ", ".join(saved) if saved else "no Primus-Turbo attention op registered",
        )
        return MODE_SELECTIVE, len(layers)

    chosen = layers[::stride] if stride > 1 else layers
    helpers.apply_full_layer_checkpointing_to_layers(model, chosen)
    if stride > 1:
        logger.info(
            "%s wrapped %d of %d blocks with FULL activation checkpointing (every %d)",
            log_prefix,
            len(chosen),
            len(layers),
            stride,
        )
    else:
        logger.info("%s wrapped %d blocks with FULL activation checkpointing", log_prefix, len(chosen))
    return MODE_FULL, len(chosen)


def attention_forward_ops() -> frozenset:
    """Every overload of the ``ATTENTION_FORWARD_OPS`` the running build registers."""
    return resolve_ops(ATTENTION_FORWARD_OPS)


def resolve_ops(paths: Sequence[str]) -> frozenset:
    """The ops the running build registers among the given ``torch.ops`` paths.

    A path is "namespace.name" (every overload) or "namespace.name.overload" (that one).
    """
    import torch

    ops = set()
    for path in paths:
        namespace, name, *overload = path.split(".")
        try:
            packet = getattr(getattr(torch.ops, namespace), name)
            ops.update(getattr(packet, o) for o in (overload or packet.overloads()))
        except (AttributeError, RuntimeError):
            continue
    return frozenset(ops)


def is_self_attention(args: Sequence[Any]) -> bool:
    """Whether an attention forward's query and key have the same shape (self-attention).

    Holds for Turbo's ``[b, s, h, d]`` and SDPA's ``[b, h, s, d]`` alike; cross-attention keys come from another
    sequence (a text prompt), so their length differs. Grouped-query self-attention (fewer key heads) is not
    recognised and is recomputed as usual. A cross-attention whose key sequence has exactly the query's length
    (as many text tokens as video tokens) is also kept; that costs memory, not correctness.
    """
    if len(args) < 2:
        return False
    q, k = args[0], args[1]
    return hasattr(q, "shape") and hasattr(k, "shape") and tuple(q.shape) == tuple(k.shape)


def make_keep_self_attention_context_fn(
    helpers: Any, extra_ops: Sequence[str] = (), carry_compile_config: bool = False
):
    """A ``context_fn`` for non-reentrant checkpointing that keeps self-attention outputs and recomputes the rest.

    ``extra_ops`` are further ``torch.ops`` paths whose outputs are always kept. The op sets are resolved at the
    first checkpointed region, after the attention backend has registered its ops. If the first region keeps no
    attention output (an attention backend whose forward is not in ``ATTENTION_FORWARD_OPS``), a warning says so
    once: the run is then plain full activation checkpointing.

    With ``carry_compile_config``, the recompute runs with the compile config overrides the training thread had
    when the region was entered, and the first recompute that needed them says so once in the log. A region entered
    with grad off has no recompute, so nothing is read there (torch calls ``context_fn`` before its grad check).
    """
    import torch
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        create_selective_checkpoint_contexts,
    )

    helpers.ensure_profiler_ops_sac_ignored()
    helpers.ensure_fsdp_ops_sac_ignored()
    resolved = {}
    state = {"regions": 0, "attention_kept": False, "warned": False}

    def context_fn():
        if not resolved:  # once, at the first checkpointed region
            resolved["ops"] = attention_forward_ops()
            resolved["kept"] = resolve_ops(extra_ops)
        ops, kept = resolved["ops"], resolved["kept"]
        if state["regions"] == 1 and not state["attention_kept"] and not state["warned"]:
            state["warned"] = True
            logger.warning(
                "ac_keep_self_attention: the first checkpointed region kept no attention output, so attention is "
                "recomputed as under full activation checkpointing. The attention backend's forward is not one of "
                "%s.",
                ", ".join(ATTENTION_FORWARD_OPS),
            )
        state["regions"] += 1

        def policy(ctx, func, *args, **kwargs):
            if func in ops and is_self_attention(args):
                state["attention_kept"] = True
                return CheckpointPolicy.MUST_SAVE
            if func in kept:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        forward_ctx, recompute_ctx = create_selective_checkpoint_contexts(policy)
        if not carry_compile_config or not torch.is_grad_enabled():
            return forward_ctx, recompute_ctx
        return forward_ctx, _with_config_overrides(
            recompute_ctx, _compile_config_overrides(), on_carry=_report_first_carry(state)
        )

    return context_fn


def _report_first_carry(state: dict):
    """A callback that logs, once per ``context_fn``, the first recompute that carried compile config overrides."""

    def report(count: int) -> None:
        if not state.get("carry_reported"):
            state["carry_reported"] = True
            logger.info(
                "ac_keep_self_attention: the first recompute on another thread ran with %d compile config "
                "override(s) of the training thread",
                count,
            )

    return report


# torch.compile's config modules whose user overrides guards may read. Their overrides are per-thread (ContextVars):
# set on the training thread (Inductor itself sets some while compiling), unset on the autograd worker thread that
# runs the checkpoint recompute. A guard that reads one -- tracing a collective reads
# torch.compiler.config.compile_on_one_rank, which Ulysses CP's exchanges do -- then fails in the recompute, the block
# recompiles there, and under the policy above the new kernels' autotuning adds ops the forward did not run, which
# SAC rejects.
#
# Every override set on the thread is carried, including one equal to the entry's default: guards compare the raw
# override (an unset entry and one set to its default are different guard values), and torch leaves an entry set
# after a ``patch()`` exits (Inductor's pattern tracing patches ``compile_on_one_rank``, for one).
#
# Private PyTorch API, checked on torch 2.15 and 2.16.0a0 (ROCm builds): each config module's ``_config`` maps a name
# to an entry whose ``user_override`` is a ContextVar holding ``torch.utils._config_module._UNSET_SENTINEL`` until set,
# and ``alias`` names the entry an alias stores its value in. On a build whose overrides are plain attributes (shared
# by every thread) nothing needs carrying, and nothing is.
#
# Upstream: https://github.com/pytorch/pytorch/issues/186537. Remove once torch passes the config to the checkpoint
# recompute.
_COMPILE_CONFIG_MODULES = ("torch.compiler.config", "torch._dynamo.config", "torch._inductor.config")


@functools.lru_cache(maxsize=None)
def _compile_config_vars() -> Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...]:
    """``((module name, ((key, ContextVar), ...)), ...)`` for the compile config entries with a per-thread override.

    Built once: the entries are fixed when a config module is imported.
    """
    import contextvars
    import importlib

    out = []
    for name in _COMPILE_CONFIG_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        entries = []
        for key, entry in getattr(module, "_config", {}).items():
            var = getattr(entry, "user_override", None)
            # An alias stores its value in the entry it points to, which is read there.
            if isinstance(var, contextvars.ContextVar) and getattr(entry, "alias", None) is None:
                entries.append((key, var))
        if entries:
            out.append((name, tuple(entries)))
    return tuple(out)


def _compile_config_overrides() -> Dict[str, Dict[str, Any]]:
    """``{module name: {key: value}}`` for every compile config entry overridden on this thread."""
    from torch.utils._config_module import _UNSET_SENTINEL

    out = {}
    for name, entries in _compile_config_vars():
        values = {}
        for key, var in entries:
            value = var.get()
            if value is not _UNSET_SENTINEL:
                values[key] = value
        if values:
            out[name] = values
    return out


def _differs(current: Any, value: Any) -> bool:
    """Whether ``current`` (this thread's override) differs from ``value``; a comparison that fails counts as
    different, so the value is patched in."""
    if current is value:
        return False
    try:
        return bool(current != value)
    except Exception:  # noqa: BLE001 -- e.g. a value whose != has no truth value
        return True


class _with_config_overrides:
    """Enter ``inner`` with compile config overrides applied through each config module's ``patch()``.

    Entered on the thread that runs the recompute. Only entries whose value differs (``!=``) on that thread are
    patched, so on the training thread itself (a backward that runs there) this is just ``inner``, and an equal list
    or dict that is another object is not patched again. The patches and ``inner`` share one ``ExitStack``: if
    ``inner.__enter__`` raises, the patches are undone before the error propagates, and on exit ``inner`` exits
    first, then the patches, even if ``inner.__exit__`` raises. ``on_carry(count)`` is called once ``inner`` is
    entered, when ``count`` entries were patched; if it raises, ``inner`` and the patches are undone too.
    """

    def __init__(self, inner: Any, overrides: Dict[str, Dict[str, Any]], on_carry=None) -> None:
        self.inner, self.overrides, self.on_carry = inner, overrides, on_carry
        self._stack: Optional[contextlib.ExitStack] = None

    def __enter__(self):
        import importlib

        carried = 0
        with contextlib.ExitStack() as stack:
            for name, values in self.overrides.items():
                module = importlib.import_module(name)
                changes = {
                    key: value
                    for key, value in values.items()
                    if _differs(module._config[key].user_override.get(), value)
                }
                if changes:
                    stack.enter_context(module.patch(changes))
                    carried += len(changes)
            result = stack.enter_context(self.inner)
            # Still inside the stack: if on_carry raises, inner and the patches are undone before the error
            # propagates.
            if carried and self.on_carry is not None:
                self.on_carry(carried)
            self._stack = stack.pop_all()
        return result

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        return stack.__exit__(*exc) if stack is not None else False


# Inductor tunes a Triton kernel on its first launch (several configs, coordinate-descent tuning): it clones arguments,
# zeroes buffers and launches the kernel repeatedly. When that first launch falls inside a checkpointed region, those
# scratch ops pass through the selective-checkpoint dispatch mode: in the forward they shift its op counters, in the
# recompute (a kernel first launched there, e.g. after a recompile under CP) SAC finds ops the forward never ran and
# raises "<op> encountered during backward but not found in storage" on one rank, which the other ranks see as a
# collective timeout. Tuning is scratch work whose results are discarded, so while a selective-checkpoint mode is
# active it runs with the dispatch modes switched off. That hides it from every mode on the stack, a FLOP counter or
# memory tracker below SAC's included; with no selective-checkpoint mode active, tuning runs as before. The wrapper is
# installed on the class, so once a model has set it up it applies to every model in the process.
#
# Private PyTorch API, checked on torch 2.15 and 2.16.0a0 (ROCm builds): the CachingAutotuner methods below,
# ``torch.utils._python_dispatch._disable_current_modes`` and ``_get_current_dispatch_mode_stack``, and SAC's modes
# ``torch.utils.checkpoint._CachingTorchDispatchMode`` (forward) and ``_CachedTorchDispatchMode`` (recompute). A
# method missing from the running build is left alone; if none can be wrapped, apply_keeping_self_attention warns.
#
# Upstream: https://github.com/pytorch/pytorch/issues/211720. Remove once torch runs this tuning outside the dispatch
# modes.
_TUNING_METHODS = ("autotune_to_one_config", "coordinate_descent_tuning", "_combo_sequential_autotune")
_TUNING_MARKER = "_primus_tuning_outside_checkpoint"
# Methods replaced by install_tuning_outside_checkpoint, and what they were, for uninstall_tuning_outside_checkpoint.
_TUNING_ORIGINALS: Dict[str, Any] = {}
# Set by _install_for_context_parallelism (``global``) after its one warning that the tuning could not be wrapped.
_TUNING_WARNED = False


def install_tuning_outside_checkpoint() -> bool:
    """Run Inductor's runtime kernel tuning outside the dispatch modes while a selective checkpoint is active.

    Idempotent. Returns whether the tuning methods are wrapped after the call (False when the running build lacks the
    private API this relies on).
    """
    try:
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        from torch.utils._python_dispatch import (
            _disable_current_modes,
            _get_current_dispatch_mode_stack,
        )
        from torch.utils.checkpoint import (
            _CachedTorchDispatchMode,
            _CachingTorchDispatchMode,
        )
    except ImportError:
        return False
    sac_modes = (_CachingTorchDispatchMode, _CachedTorchDispatchMode)
    for name in _TUNING_METHODS:
        original = CachingAutotuner.__dict__.get(name)
        if original is None or getattr(original, _TUNING_MARKER, False):
            continue

        @functools.wraps(original)
        def wrapped(self, *args, _original=original, **kwargs):
            if not any(isinstance(mode, sac_modes) for mode in _get_current_dispatch_mode_stack()):
                return _original(self, *args, **kwargs)
            with _disable_current_modes():
                return _original(self, *args, **kwargs)

        setattr(wrapped, _TUNING_MARKER, True)
        _TUNING_ORIGINALS[name] = original
        setattr(CachingAutotuner, name, wrapped)
    return any(
        getattr(CachingAutotuner.__dict__.get(name), _TUNING_MARKER, False) for name in _TUNING_METHODS
    )


def uninstall_tuning_outside_checkpoint() -> None:
    """Undo install_tuning_outside_checkpoint (for tests)."""
    if not _TUNING_ORIGINALS:
        return
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    for name, original in list(_TUNING_ORIGINALS.items()):
        setattr(CachingAutotuner, name, original)
        del _TUNING_ORIGINALS[name]


def _install_for_context_parallelism(log_prefix: str) -> None:
    """The context-parallel part of apply_keeping_self_attention: wrap the tuning and say what is on."""
    global _TUNING_WARNED

    tuning = install_tuning_outside_checkpoint()
    if not tuning and not _TUNING_WARNED:
        _TUNING_WARNED = True
        logger.warning(
            "%s context parallelism: Inductor's runtime kernel tuning could not be moved outside the selective "
            "checkpoint (this PyTorch build lacks the private API it relies on); a kernel first tuned inside a "
            "recompute can make the checkpoint reject the backward",
            log_prefix,
        )
    logger.info(
        "%s context parallelism: each recompute runs with the training thread's compile config overrides%s",
        log_prefix,
        "; Inductor's runtime kernel tuning runs outside the selective checkpoint" if tuning else "",
    )


def apply_keeping_self_attention(
    helpers: Any,
    model: Any,
    block_attrs: Sequence[str],
    *,
    log_prefix: str,
    extra_ops: Sequence[str] = (),
    wrap_blocks: Optional[int] = None,
    setting: str = "wrap_blocks",
    enable_compile: bool = False,
) -> Tuple[str, int]:
    """Full activation checkpointing of every block (or of the first ``wrap_blocks`` blocks), keeping the
    self-attention outputs (see the module docstring) and those of ``extra_ops``.

    ``wrap_blocks``: ``None`` or 0 (the default) wraps every block, with the behaviour and log line of a build
    without the setting. A positive integer wraps only the first ``wrap_blocks`` blocks, counted over
    ``block_attrs`` in order, and logs ``wrapped N of M blocks``; the rest stay plain and keep all their
    activations. Anything else (a bool, a non-integer, a negative number, more than the number of blocks)
    raises ``ValueError`` naming ``setting`` before any block is touched. Callers that change the model before
    this call should check the value first with ``check_wrap_blocks``.

    The wrappers are plain ones, so AutoModel's per-layer compile compiles the block inside each (as under full
    AC) and the policy runs on the checkpoint around it: the compiled block still calls the attention op through
    the dispatcher, where the policy keeps its outputs in the forward and hands them back in the recompute.
    Marking the wrappers for compile-outside instead (AutoModel's selective-AC marker) runs the Wan blocks
    uncompiled: the checkpointed region does not trace as one graph.

    Under context parallelism (the model has a ``_parallel_config.context_parallel_config``) with ``enable_compile``
    (the blocks are compiled), each recompute also runs with the training thread's compile config overrides, and
    Inductor's runtime kernel tuning is moved outside the selective checkpoint, for the whole process (see the
    comments above ``_COMPILE_CONFIG_MODULES`` and ``_TUNING_METHODS``). Both are logged once. Without compile
    neither is needed: what they serve exists only in compiled blocks.
    """
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    wrap_blocks = _check_wrap_blocks_type(wrap_blocks, setting)
    block_lists = _keep_block_lists(model, block_attrs)
    if not block_lists:
        logger.warning(
            "%s activation checkpointing requested but the model has none of the block lists %s; "
            "nothing checkpointed%s.",
            log_prefix,
            ", ".join(block_attrs),
            f" ({setting}={wrap_blocks} not applied)" if wrap_blocks is not None else "",
        )
        return MODE_NO_BLOCKS, 0
    total = sum(len(block_list) for block_list in block_lists)
    wrap_blocks = check_wrap_blocks(model, block_attrs, wrap_blocks, setting=setting)
    # (list, index) of every block in order, cut to the ones to wrap
    targets = [(block_list, index) for block_list in block_lists for index in range(len(block_list))]
    if wrap_blocks is not None:
        targets = targets[:wrap_blocks]
    # Only for compiled blocks under context parallelism (diffusers has set the model's context-parallel config by
    # now): there the CP kernel's traced collectives put guards on the compile config into the blocks, and a
    # recompile in the recompute tunes new kernels inside it. Uncompiled blocks have no guards and tune nothing.
    parallel_config = getattr(model, "_parallel_config", None)
    carry = bool(enable_compile) and getattr(parallel_config, "context_parallel_config", None) is not None
    context_fn = make_keep_self_attention_context_fn(helpers, extra_ops, carry_compile_config=carry)
    if carry:
        _install_for_context_parallelism(log_prefix)
    for block_list, index in targets:
        block_list[index] = checkpoint_wrapper(
            block_list[index],
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            context_fn=context_fn,
            preserve_rng_state=True,
        )
    count = len(targets)
    logger.info(
        "%s wrapped %s blocks with FULL activation checkpointing that keeps the self-attention outputs%s",
        log_prefix,
        count if wrap_blocks is None else f"{count} of {total}",
        f" and those of {', '.join(extra_ops)}" if extra_ops else "",
    )
    return MODE_KEEP_SELF_ATTENTION, count


def _keep_block_lists(model: Any, block_attrs: Sequence[str]) -> List[Any]:
    return [getattr(model, attr) for attr in block_attrs if getattr(model, attr, None) is not None]


def _check_wrap_blocks_type(wrap_blocks: Any, setting: str) -> Optional[int]:
    """``None`` for unset or 0 (every block), else ``wrap_blocks`` checked to be a positive integer."""
    if wrap_blocks is None:
        return None
    if isinstance(wrap_blocks, bool) or not isinstance(wrap_blocks, int) or wrap_blocks < 0:
        raise ValueError(f"{setting} must be 0 (every block) or a positive integer, got {wrap_blocks!r}")
    return wrap_blocks or None


def check_wrap_blocks(
    model: Any, block_attrs: Sequence[str], wrap_blocks: Any, *, setting: str = "wrap_blocks"
) -> Optional[int]:
    """Check ``wrap_blocks`` for ``apply_keeping_self_attention`` on ``model`` without touching the model.

    Returns ``None`` for unset or 0 (every block), else the number of leading blocks to wrap. Raises
    ``ValueError`` naming ``setting`` for a bool, a non-integer, a negative number, or more than the blocks
    in ``block_attrs``. A model with none of the block lists passes (``apply_keeping_self_attention`` then
    wraps nothing and says so).
    """
    wrap_blocks = _check_wrap_blocks_type(wrap_blocks, setting)
    block_lists = _keep_block_lists(model, block_attrs)
    if wrap_blocks is None or not block_lists:
        return wrap_blocks
    total = sum(len(block_list) for block_list in block_lists)
    if wrap_blocks > total:
        raise ValueError(
            f"{setting} must be at most the number of blocks ({total}) when set, got {wrap_blocks!r}"
        )
    return wrap_blocks
