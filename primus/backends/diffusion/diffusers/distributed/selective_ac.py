###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Full activation checkpointing that keeps chosen outputs (PyTorch selective checkpointing, one policy).

Every checkpointed block is still recomputed in the backward, except for the outputs this policy saves:

* ``keep_self_attention_outputs``: the output (and log-sum-exp) of each self-attention forward, so the recompute skips
  the attention forward, the largest op of a Wan block at video sequence lengths. Cross-attention (keys of another
  length, a text prompt) is cheap to recompute and not kept: query and key shapes must match.
* ``keep_ffn_up_outputs``: the output of each block's FFN up-projection (``model.ac_ffn_up_linears()``), so the
  recompute skips that GEMM.
* ``keep_qkv_outputs`` (Wan only): the outputs of each block's self-attention ``to_q`` / ``to_k`` / ``to_v``
  (``model.ac_qkv_linears()``), routed like the FFN up-projection, so the recompute skips the three projection GEMMs.
  The diffusers attention has three separate 5120-wide linears, so this keeps three outputs per block, or one
  (``to_qkv``) with ``primus_diffusion_wan.fused_qkv``; the first-forward report counts them per kind. Refused with
  context parallelism (``sp_size > 1``).

Everything else is ``PREFER_RECOMPUTE``, so the backward sees the same tensors as under full AC (keeping an output is
not approximating it). This is what AutoModel's ``primus_wan.ac_keep_self_attention`` / ``ac_keep_ffn_up`` do.

FFN-up keeping: each plain ``nn.Linear`` up-projection is routed through ``primus_diffusion::kept_linear`` (the
functional custom op of ``distributed/kept_linear.py``, copied from the AutoModel backend's so that this backend does not
import that package; no Turbo needed) and the policy saves the op's output by op identity (nothing thread-local). A custom op stays one dispatcher
call under ``torch.compile`` (Inductor emits a fallback kernel for it), so this also works under
``primus_diffusion_compile``.

``primus_diffusion_wan.ffn_down_fused`` (Wan only) replaces each block's FFN down-projection plus gated residual by
Turbo's ``primus_turbo::ffn_down_gated_residual`` and keeps its output, the next block's checkpoint input (same storage:
zero extra memory); the recompute then skips the down-projection GEMM. See ``models/wan/ffn_down_fused.py``.
"""

from __future__ import annotations

import logging
import os
import types
from typing import Any, Mapping, Optional, Sequence

from primus.backends.diffusion.diffusers import options

_LOG = logging.getLogger(__name__)

SECTION = "primus_diffusion_parallel"
KEEP_ATTENTION_KEY = f"{SECTION}.keep_self_attention_outputs"
KEEP_FFN_UP_KEY = f"{SECTION}.keep_ffn_up_outputs"
KEEP_QKV_KEY = f"{SECTION}.keep_qkv_outputs"
#: ``to_q`` / ``to_k`` / ``to_v`` of each block: kept outputs per checkpointed block for ``keep_qkv_outputs``
QKV_LINEARS_PER_BLOCK = 3
WAN_SECTION = "primus_diffusion_wan"
FFN_DOWN_FUSED_KEY = f"{WAN_SECTION}.ffn_down_fused"

#: attention forwards whose outputs are kept, as ``torch.ops`` paths: Primus-Turbo's aiter flash attention (a custom op
#: inside its autograd function; ``attention.backend: flash``), its Triton attention forward (the op the FP8 attention
#: runs, ``attention.backend: fp8``) and PyTorch's fused SDPA forwards. Ops missing from the running build are skipped.
ATTENTION_FORWARD_OPS = (
    "primus_turbo.attention_aiter_forward_impl",
    "primus_turbo.attention_triton_forward_impl",
    "aten._scaled_dot_product_flash_attention",
    "aten._scaled_dot_product_flash_attention_for_cpu",
    "aten._scaled_dot_product_efficient_attention",
    "aten._scaled_dot_product_cudnn_attention",
    "aten._scaled_dot_product_fused_attention_overrideable",
)
#: this backend's registered linear (``primus_diffusion::kept_linear``, ``distributed/kept_linear.py``, no Turbo): the output
#: of each routed FFN up-projection is kept by identity
KEPT_LINEAR_OPS = ("primus_diffusion.kept_linear",)
#: Primus-Turbo's gated-residual FFN down-projection (``ops.ffn_down_gated_residual``): its output is kept by identity
FFN_DOWN_OPS = ("primus_turbo.ffn_down_gated_residual",)


def _log(message: str) -> None:
    """Rank-0 log line (never fails the run)."""
    _LOG.info(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] {message}")
    except Exception:  # logging must never fail a training step
        _LOG.debug("rank-0 log line not written", exc_info=True)


def _warn(message: str) -> None:
    """Rank-0 warning (never fails the run)."""
    _LOG.warning(message)
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(f"[Primus:Diffusion] WARNING {message}")
    except Exception:  # noqa: BLE001
        pass


#: The options that keep an output of a checkpointed block, each with whether that output is one the block computes in the
#: middle of its compiled graph. Every option this module reads to keep an output is listed, so that a new one has to say
#: which it is (``test_kept_output_compile_options.py`` fails for an option read here and not listed). ``ffn_down_fused`` is
#: not in the middle: the output it keeps is the block's own output, which the compiled graph returns and never reuses. Setup
#: refuses ``ffn_down_fused`` with LoRA, so the two never meet in a run; with that refusal bypassed on a GPU, no kept output
#: was overwritten in the compiled block either.
KEEP_OPTIONS = {
    KEEP_ATTENTION_KEY: True,
    KEEP_FFN_UP_KEY: True,
    KEEP_QKV_KEY: True,
    FFN_DOWN_FUSED_KEY: False,
}
#: The keys that keep an output the block computes in the middle of its compiled graph: a compiled block can write over it,
#: so with LoRA it needs the Inductor options of :func:`kept_output_compile_kwargs`.
KEPT_OUTPUT_KEYS = tuple(key for key, in_the_middle in KEEP_OPTIONS.items() if in_the_middle)
LORA_RANK_KEY = "primus_diffusion_lora.rank"
#: Inductor settings that stop it from writing over a kept output, see :func:`kept_output_compile_kwargs`
KEPT_OUTPUT_INDUCTOR_OPTIONS = {"inplace_buffers": False, "allow_buffer_reuse": False}


def kept_output_compile_kwargs(kwargs: Mapping[str, Any], lora: bool = False, warn: bool = False) -> dict:
    """The ``torch.compile`` keyword arguments of a block (``CompileConfig.compile_kwargs()``), with the Inductor options that
    keep a kept output intact when a keep key and LoRA are both on; otherwise the arguments unchanged. LoRA is on when
    ``primus_diffusion_lora.rank`` is positive, or when the caller says so with ``lora`` (an engine built directly with
    ``EngineConfig(lora=...)`` has LoRA and no option).

    The checkpoint policy holds a kept output by reference, outside the compiled block. Where the backward does not need an
    output for itself, Inductor sees the buffer as free after its last use inside the block and writes over it (buffer reuse,
    in-place kernels); the recompute then runs on the overwritten tensor, with no error (PyTorch's version check does not see
    the write). That happens where the block's input needs no gradient (block 0) and the first layers have no trainable weight,
    which LoRA leaves them without. ``inplace_buffers: false`` and ``allow_buffer_reuse: false`` stop it, at the cost of a
    block's graph that reuses less memory. An option the caller already set is kept, and with ``warn`` a caller's value that
    brings the overwrite back (``allow_buffer_reuse: true`` or ``inplace_buffers: true``) is logged as a warning: the run
    goes on with it and its gradients can be wrong. Inductor options and a ``mode`` cannot both go to ``torch.compile``, so a
    ``mode`` is refused with the combination; another backend reuses no Inductor buffers.
    """
    kept = any(options.flag(key, False) for key in KEPT_OUTPUT_KEYS)
    has_lora = lora or (options.integer(LORA_RANK_KEY, 0) or 0) > 0
    if not (kept and has_lora) or kwargs.get("backend") != "inductor":
        return dict(kwargs)
    if kwargs.get("mode"):
        raise ValueError(
            f"primus_diffusion_compile.mode: {kwargs['mode']} is not supported with {' / '.join(KEPT_OUTPUT_KEYS)} and "
            f"LoRA ({LORA_RANK_KEY} > 0): the compiled block needs the Inductor options {sorted(KEPT_OUTPUT_INDUCTOR_OPTIONS)} "
            "to keep a kept output intact, and torch.compile takes a mode or options, not both. Leave the mode unset"
        )
    merged = dict(kwargs.get("options") or {})
    if warn:
        unsafe = [
            key
            for key, value in KEPT_OUTPUT_INDUCTOR_OPTIONS.items()
            if key in merged and merged[key] != value
        ]
        if unsafe:
            _warn(
                f"primus_diffusion_compile.options sets {', '.join(f'{key}: {merged[key]}' for key in unsafe)} next to "
                f"{' / '.join(key for key in KEPT_OUTPUT_KEYS if options.flag(key, False))} and LoRA: Inductor can write over a kept "
                "output, and the recompute then runs on the overwritten tensor, which gives wrong gradients without an error. "
                f"Leave {' / '.join(unsafe)} unset (they are turned off for this combination) or set them to false"
            )
    for key, value in KEPT_OUTPUT_INDUCTOR_OPTIONS.items():
        merged.setdefault(key, value)
    return {**kwargs, "options": merged}


def keep_options() -> "tuple[bool, bool]":
    """``(keep_self_attention_outputs, keep_ffn_up_outputs)``, both default off. Raises when either is set without
    ``primus_diffusion_parallel.activation_checkpointing`` (nothing would be checkpointed, so nothing kept).
    """
    attention = options.flag(KEEP_ATTENTION_KEY, False)
    ffn_up = options.flag(KEEP_FFN_UP_KEY, False)
    if (attention or ffn_up) and not options.flag(f"{SECTION}.activation_checkpointing", False):
        raise ValueError(
            f"{KEEP_ATTENTION_KEY} / {KEEP_FFN_UP_KEY} keep outputs of a checkpointed block: set "
            f"{SECTION}.activation_checkpointing: true"
        )
    return attention, ffn_up


def keep_qkv_option() -> bool:
    """``primus_diffusion_parallel.keep_qkv_outputs`` (default off). Raises without ``activation_checkpointing``
    (nothing would be checkpointed, so nothing kept). Separate from :func:`keep_options` so that function keeps its
    two-value contract."""
    if not options.flag(KEEP_QKV_KEY, False):
        return False
    if not options.flag(f"{SECTION}.activation_checkpointing", False):
        raise ValueError(
            f"{KEEP_QKV_KEY} keeps outputs of a checkpointed block: set {SECTION}.activation_checkpointing: true"
        )
    return True


_turbo_import_error: "Exception | None" = None


def _pin_device_before_import() -> None:
    """Select this rank's GPU before Primus-Turbo is imported, so the import cannot open a CUDA context on GPU 0 in
    every rank (the perf policy and the option validation import Turbo before ``_build_parallel_mesh`` calls
    ``torch.cuda.set_device``). Uses the launcher's ``LOCAL_RANK`` exactly like the trainer; without it (one process)
    device 0 is already this process's device. Never fails: a device that cannot be selected is left to the trainer.
    """
    local = os.environ.get("LOCAL_RANK")
    if local is None:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(int(local))
    except Exception:  # noqa: BLE001 - the trainer's own set_device reports a real problem
        pass


def _import_turbo_ops() -> None:
    import primus_turbo.pytorch.ops  # noqa: F401


def load_turbo_ops(strict: bool = True) -> bool:
    """Import ``primus_turbo.pytorch.ops`` (this registers its ``torch.ops.primus_turbo`` operators) and say whether it
    imported. Must run before the first checkpointed region: an op resolved earlier is silently missing.

    Only a missing ``primus_turbo`` package counts as "absent" (returns False, kept in :func:`turbo_import_error`).
    Any other import failure (ABI or undefined symbol, Triton mismatch, ``_C`` load error) means Turbo is installed but
    broken: it raises ``RuntimeError`` when a GPU is present and ``strict`` (a broken GPU image must not silently lose
    the kept ops or pin compile off). On a host without a GPU the import of Turbo itself fails with "No CUDA GPUs are
    available" (a ``RuntimeError``): that stays "absent" (returns False, error recorded), so CPU-only runs and tests
    work. ``strict=False`` (the attention-only keep, which uses Turbo only when its backend is selected) records and
    returns False on any failure."""
    global _turbo_import_error
    _pin_device_before_import()
    try:
        _import_turbo_ops()
    except ModuleNotFoundError as exc:
        # a missing dependency of Turbo (not primus_turbo itself) is a broken install
        if not (exc.name or "").startswith("primus_turbo"):
            return _broken_turbo(exc, strict)
        _turbo_import_error = exc
        return False
    except Exception as exc:  # noqa: BLE001 - ImportError (ABI, symbol), or a CPU-only host's RuntimeError
        return _broken_turbo(exc, strict)
    _turbo_import_error = None
    return True


def _broken_turbo(exc: Exception, strict: bool) -> bool:
    global _turbo_import_error
    _turbo_import_error = exc
    import torch

    if strict and torch.cuda.is_available():
        raise RuntimeError(
            f"import of primus_turbo.pytorch.ops failed on a GPU host ({type(exc).__name__}: {exc}): Primus-Turbo is "
            "installed but broken (ABI / symbol / Triton / _C load); the kept Turbo ops would silently be lost"
        ) from exc
    return False


def turbo_import_error() -> str:
    """Why the last :func:`load_turbo_ops` failed, for error messages ("" when it did not)."""
    exc = _turbo_import_error
    return f" (import of primus_turbo.pytorch.ops failed: {type(exc).__name__}: {exc})" if exc else ""


def ffn_down_fused_option() -> bool:
    """``primus_diffusion_wan.ffn_down_fused`` (default off). On, it needs activation checkpointing (the op exists to
    keep an output of a checkpointed block) and a Turbo that registers ``primus_turbo::ffn_down_gated_residual``;
    otherwise it raises (never a silent fallback). It is allowed under compile (a custom op)."""
    if not options.flag(FFN_DOWN_FUSED_KEY, False):
        return False
    if not options.flag(f"{SECTION}.activation_checkpointing", False):
        raise ValueError(
            f"{FFN_DOWN_FUSED_KEY} keeps the fused FFN-down output of a checkpointed block: set "
            f"{SECTION}.activation_checkpointing: true"
        )
    if not (load_turbo_ops() and resolve_ops(FFN_DOWN_OPS)):
        raise ValueError(
            f"{FFN_DOWN_FUSED_KEY} needs Primus-Turbo >= v0.8.0 with primus_turbo::ffn_down_gated_residual "
            f"(primus_turbo.pytorch.ops.ffn_down_gated_residual): not registered in this build{turbo_import_error()}"
        )
    return True


def resolve_ops(paths: Sequence[str]) -> frozenset:
    """Every overload of the given ``torch.ops`` paths (``namespace.name``) the running build registers."""
    import torch

    ops = set()
    for path in paths:
        namespace, name = path.split(".", 1)
        try:
            packet = getattr(getattr(torch.ops, namespace), name)
        except (AttributeError, RuntimeError):
            continue
        ops.update(getattr(packet, overload) for overload in packet.overloads())
    return frozenset(ops)


def is_self_attention(args: Sequence[Any]) -> bool:
    """Whether an attention forward's query and key have the same shape (``[b, s, h, d]`` Turbo and ``[b, h, s, d]``
    SDPA alike); cross-attention keys come from another sequence."""
    if len(args) < 2:
        return False
    q, k = args[0], args[1]
    return hasattr(q, "shape") and hasattr(k, "shape") and tuple(q.shape) == tuple(k.shape)


_kept_linear: Any = None  # distributed/kept_linear.py (registers the op), imported at the first route


def _routed_forward(self, x):
    """Instance ``forward`` of a routed linear (bound with ``types.MethodType``: a deepcopy computes with its own
    weights). The inputs are cast as ``nn.Linear`` sees them under autocast, then run through the kept op."""
    import torch

    return torch.ops.primus_diffusion.kept_linear(*_kept_linear._autocast(x, self.weight, self.bias))


def route_linears(linears: Sequence[Any]) -> int:
    """Route each plain ``nn.Linear`` (not a quantized / LoRA-wrapped one, not a DTensor-weight TP shard) through
    ``primus_diffusion::kept_linear`` so its output is a kept-by-identity op; returns how many are routed. The
    forward reads ``self.weight`` at call time (FSDP2's unsharded parameter, the same for the recompute).

    The op is this backend's own copy (``distributed/kept_linear.py``) of the AutoModel backend's
    (``primus/backends/automodel/models/wan/kept_linear.py``), imported here at the first route, so that a diffusers run
    does not import ``primus.backends.automodel`` (which registers the AutoModel adapter). It is not a kernel: a custom op
    whose forward is ``F.linear`` and whose backward is the linear's, so that the checkpoint policy can keep its output by
    name."""
    global _kept_linear
    import torch

    from primus.backends.diffusion.diffusers.distributed import kept_linear

    _kept_linear = kept_linear
    routed = 0
    for linear in linears:
        if getattr(linear, "_primus_ac_routed", False):
            routed += 1
        elif type(linear) is torch.nn.Linear and not _is_dtensor(linear.weight):
            # an instance attribute
            linear.forward = types.MethodType(_routed_forward, linear)
            linear._primus_ac_routed = True
            routed += 1
    return routed


def _is_dtensor(t: Any) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(t, DTensor)


class SelectiveContext:
    """The ``context_fn`` of the checkpoint wrappers: saves the chosen outputs and recomputes the rest. Op sets are
    resolved once, at the first checkpointed region, after the attention backend has registered its ops. ``blocks``
    (the number of wrapped blocks, set by the wrapping code) lets it report, once, what the first forward kept.
    """

    def __init__(
        self,
        keep_attention: bool,
        keep_ffn_up: bool,
        keep_ffn_down: bool = False,
        routed_ffn_up: bool = False,
        routed_qkv: bool = False,
        linear_kinds: Optional[dict] = None,
        qkv_per_block: int = QKV_LINEARS_PER_BLOCK,
    ):
        self.qkv_per_block = qkv_per_block  # kept qkv outputs per checkpointed block: 3, or 1 with fused qkv
        self.keep_attention = keep_attention
        self.keep_ffn_up = keep_ffn_up
        self.keep_ffn_down = keep_ffn_down
        self.routed_ffn_up = routed_ffn_up  # the up-projections run through kept_linear (kept by op identity)
        self.routed_qkv = routed_qkv  # self-attention to_q / to_k / to_v run through kept_linear
        # weight shape ``(out, in)`` -> "ffn_up" | "qkv": tells the two kinds of kept_linear apart in the policy (empty:
        # every kept_linear counts as an FFN up-projection)
        self.linear_kinds: dict = dict(linear_kinds or {})
        self.turbo_ops: "frozenset | None" = None
        self.blocks: "int | None" = None
        self.attention_ops: "frozenset | None" = None
        self.kept_linear_ops: frozenset = frozenset()
        self.ffn_down_ops: frozenset = frozenset()
        self.kept = {
            "attention": 0,
            "ffn_up": 0,
            "ffn_down": 0,
            "qkv": 0,
        }  # saved outputs of the first forward
        self.regions = 0
        self.reported = False

    @staticmethod
    def _resolve(paths: Sequence[str], strict: bool = True) -> frozenset:
        # Turbo registers its ops at import: before the first checkpointed region, never later
        load_turbo_ops(strict)
        return resolve_ops(paths)

    def _report_first_forward(self) -> None:
        self.reported = True
        _log(
            f"selective AC: the first forward kept {self.kept['attention']} self-attention output(s) and "
            f"{self.kept['ffn_up']} FFN-up output(s) and {self.kept['ffn_down']} FFN-down output(s)"
            + (f" and {self.kept['qkv']} qkv output(s)" if self.routed_qkv else "")
            + f" over {self.blocks} block(s) (0 for an enabled kind means the "
            "policy does not match the running ops: nothing is saved for it)"
        )
        # self-attention: at least one output per checkpointed block. Not exactly one: an attention that runs one SDPA
        # call per sample (Mochi-1) keeps one output per sample and block. Fewer means a block whose attention the
        # policy did not see (an op it does not know, or q and k of different shapes, as in grouped-query attention)
        if self.keep_attention and self.blocks is not None and self.kept["attention"] < self.blocks:
            _warn(
                f"selective AC: expected at least {self.blocks} kept attention output(s) (one per checkpointed block) "
                f"but the first training forward kept {self.kept['attention']}: the attention of some blocks is not "
                "seen by the policy, so it is recomputed"
            )
        # routed FFN-up and the fused FFN-down keep exactly one output per checkpointed block, qkv three (one when
        # fused): any other count is a miss
        for kind, enabled, per_block in (
            ("ffn_up", self.routed_ffn_up, 1),
            ("ffn_down", self.keep_ffn_down, 1),
            ("qkv", self.routed_qkv, self.qkv_per_block),
        ):
            if enabled and self.blocks is not None and self.kept[kind] != per_block * self.blocks:
                _warn(
                    f"selective AC: expected {per_block * self.blocks} kept {kind} output(s) ({per_block} per "
                    f"checkpointed block) but the first training forward kept {self.kept[kind]}: the kept op is not "
                    "reached by the blocks"
                )

    def __call__(self):
        import torch
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        if self.attention_ops is None:
            self.attention_ops = (
                self._resolve(ATTENTION_FORWARD_OPS, strict=False) if self.keep_attention else frozenset()
            )
            # the op is registered by importing kept_linear (done by route_linears): no Turbo import for this kind
            routed = self.routed_ffn_up or self.routed_qkv
            self.kept_linear_ops = resolve_ops(KEPT_LINEAR_OPS) if routed else frozenset()
            self.ffn_down_ops = self._resolve(FFN_DOWN_OPS) if self.keep_ffn_down else frozenset()
            if routed and not self.kept_linear_ops:
                raise RuntimeError(
                    f"{KEEP_FFN_UP_KEY} / {KEEP_QKV_KEY}: the kept linears are routed through kept_linear but "
                    "primus_diffusion::kept_linear is not registered: nothing would be kept"
                )
            if self.keep_ffn_down and not self.ffn_down_ops:
                raise RuntimeError(
                    f"{FFN_DOWN_FUSED_KEY}: primus_turbo::ffn_down_gated_residual is not registered: "
                    "nothing would be kept"
                )
        # a no_grad forward (rollout, reference, validation) is not a training forward
        grad = torch.is_grad_enabled()
        if grad:
            self.regions += 1
        if grad and not self.reported and self.blocks is not None and self.regions > self.blocks:
            self._report_first_forward()  # a block's region opens again: the first training forward is complete

        def policy(ctx, func, *args, **kwargs):
            counting = grad and not self.reported and not ctx.is_recompute
            if func in self.attention_ops and is_self_attention(args):
                if counting:
                    self.kept["attention"] += 1
                return CheckpointPolicy.MUST_SAVE
            # op identity only: every routed kept_linear is kept; the kind (for the report) is the weight's shape
            if func in self.kept_linear_ops:
                if counting:
                    shape = tuple(args[1].shape) if len(args) > 1 and hasattr(args[1], "shape") else None
                    self.kept[self.linear_kinds.get(shape, "ffn_up")] += 1
                return CheckpointPolicy.MUST_SAVE
            if func in self.ffn_down_ops:
                if counting:
                    self.kept["ffn_down"] += 1
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        return create_selective_checkpoint_contexts(policy)


def make_context_fn(
    keep_attention: bool,
    keep_ffn_up: bool,
    keep_ffn_down: bool = False,
    routed_ffn_up: bool = False,
    routed_qkv: bool = False,
    linear_kinds: Optional[dict] = None,
    qkv_per_block: int = QKV_LINEARS_PER_BLOCK,
) -> SelectiveContext:
    return SelectiveContext(
        keep_attention, keep_ffn_up, keep_ffn_down, routed_ffn_up, routed_qkv, linear_kinds, qkv_per_block
    )


def log_options(
    blocks: int,
    keep_attention: bool,
    keep_ffn_up: bool,
    keep_ffn_down: bool = False,
    keep_qkv: bool = False,
) -> None:
    """One rank-0 line at build time: how many blocks are checkpointed selectively and which outputs are kept."""
    _log(
        f"selective AC: {blocks} checkpointed block(s), keep_self_attention_outputs={keep_attention}, "
        f"keep_ffn_up_outputs={keep_ffn_up}, ffn_down_fused={keep_ffn_down}"
        + (f", keep_qkv_outputs={keep_qkv}" if keep_qkv else "")
    )


def _check_prefix_of_units(
    units: Optional[Sequence[Any]], items: Sequence[Any], what: str, owned: bool
) -> None:
    """The count-based slicing of :func:`prepare` assumes ``items`` are the first ``len(items)`` checkpoint units' own
    modules, in order (``owned``: each item is inside its unit; otherwise each item is the unit). Raise when not.
    """
    if units is None or not items:
        return
    ok = len(items) <= len(units)
    for item, unit in zip(items, units):
        ok = ok and (any(m is item for m in unit.modules()) if owned else item is unit)
    if not ok:
        raise ValueError(
            f"selective AC: the model's {what} are not the first checkpointed units, in the order of "
            "activation_checkpoint_units(); routing / fusing the first N of them would pick the wrong blocks"
        )


def prepare(
    model: Any,
    keep_attention: bool,
    keep_ffn_up: bool,
    keep_ffn_down: bool = False,
    checkpointed: Optional[int] = None,
    units: Optional[Sequence[Any]] = None,
    keep_qkv: bool = False,
) -> SelectiveContext:
    """Route or mark the model's FFN-up linears (``ac_ffn_up_linears()``), switch on the fused FFN-down block
    (``use_ffn_down_fused()``) when asked, and return the ``context_fn``.

    ``checkpointed``: how many leading blocks are checkpointed (``activation_checkpointing_skip_last_blocks`` leaves the
    rest unwrapped). Only those are routed / marked / fused: a skipped block has nothing to keep, so it keeps the stock
    forward (the kept_linear and fused-FFN-down backwards are slower than stock where nothing is recomputed). ``None``
    means all blocks. The model lists its FFN-up linears and blocks in the order of ``activation_checkpoint_units()``;
    ``units`` (the checkpointed units, when given) lets this function check that contract: the first ``checkpointed``
    linears / blocks must belong to the first units, in order, and a model that breaks it is refused.
    """
    routed_up = False
    routed_qkv = False
    qkv_per_block = QKV_LINEARS_PER_BLOCK
    kinds: dict = {}
    if checkpointed == 0:
        _log("selective AC: every block is skipped (no checkpointed block): nothing to route or fuse")
        return make_context_fn(keep_attention, False, False, False)
    if keep_ffn_up:
        getter = getattr(model, "ac_ffn_up_linears", None)
        if getter is None:
            raise ValueError(f"{KEEP_FFN_UP_KEY}: {type(model).__name__} has no ac_ffn_up_linears()")
        linears = list(getter())
        if checkpointed is not None:
            linears = linears[:checkpointed]
        _check_prefix_of_units(units, linears, "FFN up-projections (ac_ffn_up_linears())", owned=True)
        done = route_linears(linears)
        routed_up = True
        _log(
            f"selective AC: keeping the outputs of {done} of {len(linears)} FFN up-projections, "
            "routed through primus_diffusion::kept_linear"
        )
        if not done:
            if linears and all(_is_dtensor(getattr(m, "weight", None)) for m in linears):
                raise ValueError(
                    f"{KEEP_FFN_UP_KEY}: the FFN up-projection weights are DTensors (tensor parallelism); "
                    "keeping FFN-up outputs is not supported with tensor parallelism"
                )
            raise ValueError(f"{KEEP_FFN_UP_KEY}: none of the FFN up-projections is a plain nn.Linear")
        kinds[tuple(linears[0].weight.shape)] = "ffn_up"
    if keep_qkv:
        import torch

        getter = getattr(model, "ac_qkv_linears", None)
        if getter is None:
            raise ValueError(f"{KEEP_QKV_KEY}: {type(model).__name__} has no ac_qkv_linears()")
        linears = list(getter())
        per_block = int(getattr(model, "ac_qkv_linears_per_block", lambda: QKV_LINEARS_PER_BLOCK)())
        if checkpointed is not None:
            linears = linears[: per_block * checkpointed]
        # per_block linears per unit (3, or 1 for fused qkv), in order: the unit list is repeated to match
        _check_prefix_of_units(
            None if units is None else [u for u in units for _ in range(per_block)],
            linears,
            "self-attention q/k/v projections (ac_qkv_linears())",
            owned=True,
        )
        if linears and any(_is_dtensor(getattr(m, "weight", None)) for m in linears):
            raise ValueError(
                f"{KEEP_QKV_KEY}: the q/k/v projection weights are DTensors (tensor parallelism); "
                "keeping qkv outputs is not supported with tensor parallelism"
            )
        if linears and any(type(m) is not torch.nn.Linear for m in linears):
            raise ValueError(
                f"{KEEP_QKV_KEY}: a q/k/v projection is not a plain nn.Linear (quantized / LoRA)"
            )
        qkv_shape = tuple(linears[0].weight.shape) if linears else None
        if qkv_shape is not None and qkv_shape in kinds:
            raise ValueError(
                f"{KEEP_QKV_KEY} with {KEEP_FFN_UP_KEY}: the q/k/v and FFN up-projection weights have the same shape "
                f"{qkv_shape}, so the kept outputs cannot be counted per kind; keep one of them"
            )
        done = route_linears(linears)
        routed_qkv = True
        qkv_per_block = per_block
        _log(
            f"selective AC: keeping the outputs of {done} of {len(linears)} self-attention q/k/v projections, "
            "routed through primus_diffusion::kept_linear"
        )
        if qkv_shape is not None:
            kinds[qkv_shape] = "qkv"
    if keep_ffn_down:
        enable = getattr(model, "use_ffn_down_fused", None)
        if enable is None:
            raise ValueError(f"{FFN_DOWN_FUSED_KEY}: {type(model).__name__} has no use_ffn_down_fused()")
        _check_prefix_of_units(
            units, list(getattr(model, "blocks", []))[:checkpointed], "blocks", owned=False
        )
        blocks = enable() if checkpointed is None else enable(checkpointed)
        _log(
            f"selective AC: {blocks} block(s) run the fused FFN down-projection + gated residual (output kept)"
        )
    return make_context_fn(
        keep_attention, keep_ffn_up, keep_ffn_down, routed_up, routed_qkv, kinds, qkv_per_block=qkv_per_block
    )
