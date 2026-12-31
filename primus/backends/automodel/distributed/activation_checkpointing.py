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

import functools
import logging
from typing import Any, List, Optional, Sequence, Tuple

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


def _op_path_parts(path: str) -> List[str]:
    """``namespace``, ``name`` and the overload if any, from torch's ``"namespace::name[.overload]"`` (the form
    Primus-Turbo exports its keep lists in) or a ``torch.ops`` path ``"namespace.name[.overload]"``."""
    if "::" in path:
        namespace, rest = path.split("::", 1)
        return [namespace, *rest.split(".")]
    return path.split(".")


def _op_name(path: str) -> Tuple[str, ...]:
    """``(namespace, name)`` of an op name in either form, without its overload.

    Reuse-safe declarations match on this, so a declaration covers every overload of the op, including one added
    later."""
    return tuple(_op_path_parts(path)[:2])


def _resolve_op(path: str) -> Any:
    import torch

    obj = torch.ops
    try:
        for part in _op_path_parts(path):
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


def resolve_ops(paths: Sequence[str], *, warn_missing: bool = False) -> frozenset:
    """The ops the running build registers among the given op names.

    A name is ``"namespace::name"`` / ``"namespace.name"`` (every overload) or ``"namespace::name.overload"`` /
    ``"namespace.name.overload"`` (that one). A name that does not resolve is skipped; with ``warn_missing``, a
    warning names it (for a keep list, a missing name silently turns that keep off).
    """
    import torch

    ops = set()
    for path in paths:
        parts = _op_path_parts(path)
        try:
            if not 2 <= len(parts) <= 3:
                raise ValueError(path)
            namespace, name, *overload = parts
            packet = getattr(getattr(torch.ops, namespace), name)
            ops.update(getattr(packet, o) for o in (overload or packet.overloads()))
        except (AttributeError, RuntimeError, ValueError):
            if warn_missing:
                logger.warning(
                    "keep list: %r is not a registered torch op in this build; its output is recomputed, not kept",
                    path,
                )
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


def make_keep_self_attention_context_fn(helpers: Any, extra_ops: Sequence[str] = ()):
    """A ``context_fn`` for non-reentrant checkpointing that keeps self-attention outputs and recomputes the rest.

    ``extra_ops`` are further op names (see ``resolve_ops``) whose outputs are always kept. The op sets are resolved at the
    first checkpointed region, after the attention backend has registered its ops. If the first region keeps no
    attention output (an attention backend whose forward is not in ``ATTENTION_FORWARD_OPS``), a warning says so
    once: the run is then plain full activation checkpointing.
    """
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
            resolved["kept"] = resolve_ops(extra_ops, warn_missing=True)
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

        return create_selective_checkpoint_contexts(policy)

    return context_fn


# Inductor options under which a compiled block cannot overwrite a tensor the keep policy holds.
KEEP_SAFE_INDUCTOR_OPTIONS = {"inplace_buffers": False, "allow_buffer_reuse": False}
# whether _keep_safe_compile has logged, so the line appears at the first block it compiles, not at every block
_keep_safe_compile_logged = False
# whether _keep_safe_compile has warned about a backend other than "inductor" (once per process)
_keep_safe_backend_warned = False


def _keep_safe_compile(self: Any, *args: Any, **kwargs: Any) -> None:
    """``nn.Module.compile`` with ``KEEP_SAFE_INDUCTOR_OPTIONS`` added (see ``compile_keeping_outputs_intact``).

    Logs once per process, when it first adds the options: a run whose blocks should compile keep-safe and that
    lacks the line compiled them some other way (for example a wrapper compiled from outside). Warns once per process
    when a backend other than the string ``"inductor"`` gets no options: a callable that runs Inductor itself would
    compile the block with the reuse on."""
    global _keep_safe_compile_logged, _keep_safe_backend_warned
    backend = kwargs.get("backend", "inductor")
    if not (isinstance(backend, str) and backend == "inductor"):
        if not _keep_safe_backend_warned:
            _keep_safe_backend_warned = True
            logger.warning(
                "compiling %s with backend %r: the Inductor options %s that keep its kept outputs intact are added "
                "only for backend='inductor'; a backend that runs Inductor itself compiles it with the reuse on "
                "(warned once)",
                type(self).__name__,
                backend,
                KEEP_SAFE_INDUCTOR_OPTIONS,
            )
    else:
        options = dict(kwargs.get("options") or {})
        mode = kwargs.pop("mode", None)
        if mode is not None:  # torch.compile takes mode or options, not both: spell the mode out as options
            import torch

            options = {**torch._inductor.list_mode_options(mode), **options}
        kwargs["options"] = {**options, **KEEP_SAFE_INDUCTOR_OPTIONS}
        if not _keep_safe_compile_logged:
            _keep_safe_compile_logged = True
            logger.info(
                "compiling %s, and each later block that keeps an op not declared safe from buffer reuse, with "
                "Inductor options %s (logged once)",
                type(self).__name__,
                KEEP_SAFE_INDUCTOR_OPTIONS,
            )
    type(self).compile(self, *args, **kwargs)


def compile_keeping_outputs_intact(module: Any) -> None:
    """Make ``module.compile()`` pass ``KEEP_SAFE_INDUCTOR_OPTIONS`` to Inductor, for this module only.

    The keep policy holds the tensor a kept op returned inside the compiled block. When the block's backward
    does not need that tensor, it is an intermediate of the compiled forward: Inductor may write a fused
    kernel's result into it (``inplace_buffers``) or give its buffer to a later allocation
    (``allow_buffer_reuse``) while the policy still holds an alias, and the recompute then gets the overwritten
    values back. SAC's mutation check cannot see either, since Inductor's writes do not bump the tensor's
    version counter. A kept output the block's backward saves is never reused, so it is safe either way.

    AutoModel's per-layer compile calls ``compile()`` on the module inside each plain checkpoint wrapper, after
    the wrapping. Compile is lazy, so a config patch around that call would not reach Inductor; an instance
    ``compile`` that adds the options does, and leaves the process-wide Inductor config alone. It is a
    ``functools.partial`` over the module: a deep copy of the module compiles the copy, and the module still
    pickles (``torch.save`` of a whole model), which a bound method stored on the instance would not. A ``mode``
    is passed on as that mode's Inductor options; a backend other than Inductor gets no options, with a warning.
    """
    module.compile = functools.partial(_keep_safe_compile, module)


def trains_partly(model: Any) -> bool:
    """Whether only some of ``model``'s parameters train: it has LoRA adapters, or a frozen parameter.

    AutoModel freezes a LoRA model's base weights only after the blocks are wrapped, sharded and compiled, so when the
    keep policy is applied every parameter still asks for a gradient; the adapters' names (``lora_A``, ``lora_B``, as
    AutoModel itself looks them up) show it."""
    return any("lora_" in name or not param.requires_grad for name, param in model.named_parameters())


def apply_keeping_self_attention(
    helpers: Any,
    model: Any,
    block_attrs: Sequence[str],
    *,
    log_prefix: str,
    extra_ops: Sequence[str] = (),
    wrap_blocks: Optional[int] = None,
    setting: str = "wrap_blocks",
    reuse_safe_ops: Sequence[str] = (),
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

    The policy keeps an output by holding the tensor the compiled block's op returned. A kept output the
    block's backward does not need is an intermediate of the compiled forward, which Inductor's in-place and
    buffer reuse may overwrite while the policy still holds it: for a kept projection whose bias is added
    outside the op, the recompute then adds the bias twice. Whether that can happen depends on the block around
    the op, not on the op, so the code that builds the block declares it: ``reuse_safe_ops`` names the kept ops
    (``"namespace::name"``, one entry per op, which covers all its overloads) whose output, in these blocks, the
    backward saves or the block returns. Pass in ``extra_ops`` only the ops the blocks actually call. If any of
    them is not declared safe, each wrapped block compiles with both reuses off
    (``compile_keeping_outputs_intact``), so a kept op nobody vouched for is protected by default; when every
    one is, the blocks compile with Inductor's settings. Declarations for ops that are not kept are ignored. The
    self-attention outputs need no declaration: the attention backward saves them, as long as the compiler's
    ``activation_memory_budget`` stays at its default, which nothing in Primus changes (below it the partitioner
    may recompute an attention output instead of saving it, which leaves the kept one exposed). Other compiled code
    keeps Inductor's settings either way.

    All of this holds when every parameter trains. With LoRA or frozen weights (``trains_partly``) a block whose input
    needs no gradient, such as the first one, has no backward for what it computes before its first trained layer:
    nothing saves those outputs, the self-attention's included, so the wrapped blocks then compile keep-safe whatever
    is declared.

    Upstream issue: https://github.com/pytorch/pytorch/issues/201158. Remove the keep-safe compile once the torch
    version in use has the fix.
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
    safe_names = {_op_name(op) for op in reuse_safe_ops}
    exposed = [op for op in extra_ops if _op_name(op) not in safe_names]
    partly = trains_partly(model)
    context_fn = make_keep_self_attention_context_fn(helpers, extra_ops)
    for block_list, index in targets:
        if exposed or partly:
            compile_keeping_outputs_intact(block_list[index])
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
    if extra_ops or partly:
        reason = (
            "the model has LoRA adapters or frozen parameters, whose blocks may not save a kept output for the backward"
            if partly
            else f"{', '.join(exposed)} not declared safe from buffer reuse"
        )
        logger.info(
            "%s %s",
            log_prefix,
            (
                f"{reason}, so compile() on the wrapped blocks "
                "will turn Inductor's in-place and buffer reuse off for them (logged when the first one compiles), "
                "the process-wide config unchanged"
                if exposed or partly
                else "Inductor's settings unchanged for the wrapped blocks (every kept op is declared safe from "
                "buffer reuse)"
            ),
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
