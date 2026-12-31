###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Variable-length (padding-free) text attention for Wan, Qwen-Image and Flux.

``primus_diffusion_varlen.enable: true`` makes a batch of different-length prompts behave like the samples run
alone: attention ignores the text padding (stock Wan and Flux attend to it; Qwen-Image does when no mask is given).
No model ``forward`` is copied and no kernel lives here:

* the data side (:mod:`data.packing`) puts a ``text_packing`` dict (real lengths, ``cu_seqlens``) in the batch's
  ``conditioning``; the engine moves it to the device with the rest of the batch;
* the model-build hook wraps ``predict`` (opens a per-forward :class:`VarlenState` from that dict) and wraps the
  attention processor of the cross-attention (Wan ``attn2``) and joint-attention (Flux, Qwen-Image) modules in
  :class:`VarlenProcessor`, which hands the stock processor a key-padding mask ``[B, 1, 1, kv_len]`` (Qwen-Image builds
  its own from ``encoder_hidden_states_mask``). With ``primus_diffusion_attention.backend: sdpa`` that is all: the mask
  goes to SDPA;
* with ``backend: flash`` the diffusers FLASH/AITER entries (already rebound to Primus-Turbo by the attention hook) are
  wrapped once more: a call whose mask is the key-padding mask of the active processor goes to Primus-Turbo's
  ``flash_attn_varlen_func`` (queries ``[B * Nq]`` with a fixed stride, keys gathered to the real rows, ``cu_seqlens``
  from the host) and every other call is passed on unchanged. ``fp8`` attention has no varlen kernel and is refused.

v1 refuses variable length with context, tensor, pipeline and expert parallelism, ``torch.compile`` (the policy pins
compile off), validation sampling and the fp8 attention backend; see :func:`validate_options` /
:func:`validate_model`.

Activation checkpointing: the block is recomputed inside ``backward()``, after ``predict`` returned, possibly on an
autograd device thread that does not see the caller's context variables. The per-forward state is therefore also
published on a :class:`StateHolder` shared by the model's processors (replaced by the next ``predict``, never cleared
between forward and backward); a processor uses it when the context variable is empty *and* the call runs inside a
backward (``torch._C._current_graph_task_id() != -1``), so a direct ``model(...)`` call stays a pass-through. One
forward must be followed by its backward before the next ``predict`` (gradient accumulation does that).

Image token counts must still be equal inside a batch (the data source buckets by shape); only the text is variable.
The Primus-Turbo kernel path is checked on a GPU by ``tests/unit_tests/backends/diffusion/diffusers/attention/test_varlen_gpu.py``,
which passes (see docs/04-technical-guides/diffusion-models/diffusers/varlen.md).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import re
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
from primus.backends.diffusion.diffusers.attention import turbo
from primus.backends.diffusion.diffusers.data.packing import (
    CONDITIONING_KEY,
    KeyLayout,
    TextPacking,
)

logger = logging.getLogger(__name__)

SECTION = "primus_diffusion_varlen"
options.declare(SECTION, "enable")

#: build-hook order: after the attention hook (100), which rebinds the diffusers backends this wraps, and before
#: quantization (200).
VARLEN_HOOK_ORDER = 110
OVERRIDE_MARK = "_primus_varlen_wrapped"

#: data sources that carry a text mask (every other source has no per-sample text length to pack)
SOURCES_WITH_TEXT_MASK = ("latents", "online", "synthetic_latents")

#: ``primus_diffusion_validation`` keys: validation sampling slices / concatenates the conditioning without the packing
VALIDATION_SECTION = "primus_diffusion_validation"

_UNSUPPORTED_PARALLELISM = re.compile(r"^(pp|ep|etp)(_size|_degree)?$|pipeline|expert", re.I)
_TENSOR_PARALLELISM = re.compile(r"^tp(_size|_degree)?$|tensor", re.I)


def enabled() -> bool:
    return options.flag(f"{SECTION}.enable", False)


# --------------------------------------------------------------------------- setup validation
def validate_options(sections: Dict[str, Any], pp_degree: Optional[int] = None) -> None:
    """Refuse the combinations v1 does not support (options only; called from the trainer's option checks).

    ``pp_degree`` is the pipeline degree of the run when it is not ``parallelism.pp_size``: a slice run has ``pp_size: 1`` and
    plays one rank of an emulated pipeline, which refuses what a real pipeline refuses."""
    if not enabled():
        return
    parallelism = sections.get("parallelism") or {}
    cp = int(parallelism.get("sp_size", 1) or 1)
    if cp > 1:
        raise ValueError(
            f"{SECTION}.enable is not supported with context parallelism (parallelism.sp_size {cp} > 1): the packed "
            "key layout is not split across a sequence-parallel group in v1. Use sp_size: 1"
        )
    for key, value in parallelism.items():
        try:
            degree = int(value)
        except (TypeError, ValueError):
            continue
        if _TENSOR_PARALLELISM.search(str(key)) and degree > 1:
            raise ValueError(
                f"{SECTION}.enable is not supported with tensor parallelism (parallelism.{key}: {value}) in v1: the "
                "gathered key layout has not been run on TP-local activations"
            )
        if _UNSUPPORTED_PARALLELISM.search(str(key)) and degree > 1:
            raise ValueError(
                f"{SECTION}.enable is not supported with pipeline or expert parallelism (parallelism.{key}: {value}) in v1"
            )
    if pp_degree is not None and pp_degree > 1:
        raise ValueError(
            f"{SECTION}.enable is not supported with pipeline or expert parallelism (a slice run of a pipeline of "
            f"{pp_degree}: primus_diffusion_pp.virtual) in v1"
        )
    if (options.integer(f"{VALIDATION_SECTION}.every_n_steps", 0) or 0) > 0:
        raise ValueError(
            f"{SECTION}.enable is not supported with {VALIDATION_SECTION}.every_n_steps > 0 in v1: validation sampling "
            "slices and concatenates the conditioning without the text packing (and conditioning_path conditionings "
            "carry none). Set every_n_steps: 0"
        )
    if options.explicit("primus_diffusion_compile.enable") and options.flag(
        "primus_diffusion_compile.enable"
    ):
        raise ValueError(
            f"{SECTION}.enable is not supported with torch.compile (primus_diffusion_compile.enable: true): the "
            "per-forward varlen state and the host-built cu_seqlens are not traceable in v1. Set it to false"
        )
    if turbo.configured_backend() == "fp8":
        raise ValueError(
            f"{SECTION}.enable is not supported with primus_diffusion_attention.backend: fp8: Primus-Turbo has no FP8 "
            "variable-length attention (flash_attn_varlen_func is bf16/fp16). Use backend flash or sdpa"
        )
    source = (sections.get("data") or {}).get("source", "unset")
    if source not in SOURCES_WITH_TEXT_MASK:
        raise ValueError(
            f"{SECTION}.enable needs a data source that provides a per-sample text mask {SOURCES_WITH_TEXT_MASK}; "
            f"data.source is {source!r} (flux_precomputed stores T5 encodings without a mask; preference_pairs "
            "concatenates the conditioning of two batches)"
        )


def validate_model(primus_cls: Any) -> None:
    """The model must declare ``Capabilities(varlen=True)``."""
    if not enabled():
        return
    caps = getattr(primus_cls, "capabilities", None)
    if not getattr(caps, "varlen", False):
        raise ValueError(
            f"{getattr(primus_cls, '__name__', primus_cls)} does not declare support for packed variable-length "
            f"batches (Capabilities.varlen); {SECTION}.enable cannot be used with it"
        )


# --------------------------------------------------------------------------- per-forward state
@dataclass(frozen=True)
class KeyPadding:
    """What one attention call needs to ignore the padded keys; built from host integers (no device-to-host read)."""

    mask: Any  #: bool ``[B, 1, 1, kv_len]``
    cu_seqlens_k: Any  #: int32 ``[B + 1]``
    gather_index: Any  #: int64 ``[sum of real keys]`` into the flattened ``[B * kv_len]`` keys
    max_seqlen_k: int
    batch: int
    kv_len: int


@dataclass
class VarlenState:
    """Opened by the wrapped ``predict`` for one forward pass."""

    packing: TextPacking
    text_len: int  #: width of the text region the model was given (``encoder_hidden_states.shape[1]``)
    device: Any = None
    #: the engine-moved ``text_packing["mask"]`` / ``["cu_seqlens"]`` (device tensors). When both are given, every
    #: layout's tensors are derived from them on the device (no per-forward host-to-device copy); otherwise they are
    #: built from the host lengths (one pageable copy per layout and forward).
    text_mask: Any = None
    cu_text: Any = None
    _cache: Dict[Tuple[int, int], KeyPadding] = field(default_factory=dict)

    def key_padding(self, layout: KeyLayout) -> KeyPadding:
        key = (layout.text_width, layout.extra)
        kp = self._cache.get(key)
        if kp is None:
            p, dev = self.packing, self.device
            if self.text_mask is not None and self.cu_text is not None:
                mask, cu_k, gather = p.key_tensors_on_device(layout, self.text_mask, self.cu_text)
            else:
                mask, cu_k, gather = (
                    p.key_mask(layout, dev),
                    p.cu_seqlens(layout, dev),
                    p.gather_index(layout, dev),
                )
            kp = KeyPadding(
                mask=mask[:, None, None, :],
                cu_seqlens_k=cu_k,
                gather_index=gather,
                max_seqlen_k=p.max_seqlen(layout),
                batch=p.batch,
                kv_len=layout.kv_len,
            )
            self._cache[key] = kp
        return kp


class StateHolder:
    """The latest :class:`VarlenState` of a model, shared by its :class:`VarlenProcessor`\\ s. Set by ``predict``,
    replaced by the next ``predict``, never cleared in between: the activation-checkpoint recompute reads it.
    """

    __slots__ = ("state",)

    def __init__(self):
        self.state: Optional[VarlenState] = None

    def __deepcopy__(self, memo):
        """A copy of the model (``copy.deepcopy``, as ``engine.add_frozen_role`` makes) has run no ``predict`` of its
        own: it gets an empty holder, not the original's last state (whose tensors a copy would also duplicate).
        ``deepcopy`` memoizes the result, so the copy's processors and the copy itself share the one new holder.
        """
        return StateHolder()


def _in_backward() -> bool:
    import torch

    return torch._C._current_graph_task_id() != -1


_STATE: "contextvars.ContextVar[Optional[VarlenState]]" = contextvars.ContextVar(
    "primus_varlen_state", default=None
)
#: ``(key padding, exact)`` of the attention call in progress; ``exact``: the call's mask is ``kp.mask`` itself (the
#: processor injected it) rather than one a model built (Qwen-Image)
_ACTIVE: "contextvars.ContextVar[Optional[Tuple[KeyPadding, bool]]]" = contextvars.ContextVar(
    "primus_varlen_active", default=None
)


@contextlib.contextmanager
def use_state(state: VarlenState):
    token = _STATE.set(state)
    try:
        yield state
    finally:
        _STATE.reset(token)


def current_state() -> Optional[VarlenState]:
    return _STATE.get()


# --------------------------------------------------------------------------- attention math
def masked_sdpa(q, k, v, mask, scale=None):
    """Reference attention: ``[B, S, H, D]`` tensors, boolean key mask broadcastable to ``[B, H, Sq, Skv]``."""
    import torch.nn.functional as F

    extra = {"enable_gqa": True} if k.shape[2] != q.shape[2] else {}
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=scale, **extra
    )
    return out.transpose(1, 2)


def _kernel_serves(q) -> bool:
    """The Primus-Turbo varlen kernel runs on CUDA/ROCm bf16/fp16 tensors; everything else uses masked SDPA."""
    import torch

    return bool(q.is_cuda and q.dtype in (torch.bfloat16, torch.float16))


def _turbo_varlen_kernel(deterministic: bool) -> Callable:
    """``(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=) -> out`` over Primus-Turbo's ``flash_attn_varlen_func``.
    ``cu_seqlens`` are cloned: the kernel saves them for backward and writes to them (a tensor shared by all layers
    would otherwise die in ``backward()`` on a version-counter mismatch; the AutoModel varlen helper documents it).
    """

    def kernel(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None):
        from primus_turbo.pytorch.ops import flash_attn_varlen_func

        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q.clone(),
            cu_k.clone(),
            max_q,
            max_k,
            softmax_scale=softmax_scale,
            causal=False,
            deterministic=deterministic,
        )

    return kernel


def _probe_turbo_varlen() -> None:
    from primus_turbo.pytorch.ops import flash_attn_varlen_func  # noqa: F401


_WARNED: set = set()


def _warn_once(reason: str) -> None:
    if reason not in _WARNED:
        _WARNED.add(reason)
        logger.warning(
            "[varlen] primus_diffusion_attention.backend: flash but the Primus-Turbo varlen kernel does not serve "
            "this call (%s): using masked SDPA (slower, materializes the mask)",
            reason,
        )


def varlen_attention(q, k, v, kp: KeyPadding, *, scale=None, deterministic: bool = False):
    """Attention of ``q`` ``[B, Nq, H, D]`` over the real keys of ``k``/``v`` ``[B, kv_len, H, D]``."""
    q, k, v = db._autocast_inputs(q, k, v)
    if not _kernel_serves(q):
        _warn_once(f"{q.device.type} {str(q.dtype).replace('torch.', '')} tensors")
        return masked_sdpa(q, k, v, kp.mask, scale)
    if k.shape[2] != q.shape[2]:
        _warn_once("grouped-query attention")
        return masked_sdpa(q, k, v, kp.mask, scale)
    b, nq, h, d = q.shape
    q_flat = q.reshape(b * nq, h, d)
    k_flat = k.reshape(b * kp.kv_len, h, d).index_select(0, kp.gather_index)
    v_flat = v.reshape(b * kp.kv_len, h, d).index_select(0, kp.gather_index)
    import torch

    cu_q = torch.arange(0, (b + 1) * nq, nq, dtype=torch.int32, device=q.device)
    out = _turbo_varlen_kernel(deterministic)(
        q_flat, k_flat, v_flat, cu_q, kp.cu_seqlens_k, nq, kp.max_seqlen_k, softmax_scale=scale
    )
    return out.reshape(b, nq, h, d)


def _is_key_padding(attn_mask, kp: KeyPadding, key, exact: bool = False) -> bool:
    """``exact``: the processor injected ``kp.mask``, so the call must carry that very object (a mask of the same
    shape from another source would silently get this batch's lengths). Otherwise (Qwen-Image builds its own mask
    from ``encoder_hidden_states_mask``) dtype and shape are checked."""
    import torch

    if exact and attn_mask is not kp.mask:
        return False
    return (
        attn_mask is not None
        and attn_mask.dtype == torch.bool
        and tuple(attn_mask.shape) == (kp.batch, 1, 1, kp.kv_len)
        and key.shape[0] == kp.batch
        and key.shape[1] == kp.kv_len
    )


# --------------------------------------------------------------------------- processor wrapper
class VarlenProcessor:
    """Wraps a diffusers attention processor. Without an open :class:`VarlenState` it is a pass-through.

    ``kind``: ``"cross"`` (Wan ``attn2``: keys are the text context) or ``"joint"`` (Flux double and single blocks,
    Qwen-Image: keys are ``[text | image]``). ``inject_mask`` is False for Qwen-Image, whose processor builds the
    joint mask itself and refuses an external one."""

    def __init__(self, inner, kind: str, inject_mask: bool = True, holder: Optional[StateHolder] = None):
        if kind not in ("cross", "joint"):
            raise ValueError(f"unknown varlen processor kind {kind!r}")
        self.inner, self.kind, self.inject_mask, self.holder = inner, kind, inject_mask, holder
        # diffusers filters the call's keyword arguments by ``inspect.signature(processor.__call__)``: advertise the
        # wrapped processor's signature (the real call goes through the class ``__call__`` below)
        self.__call__ = functools.wraps(inner.__call__)(lambda *a, **k: None)

    # diffusers sets these on the processor (set_attention_backend, enable_parallelism): forward them
    @property
    def _attention_backend(self):
        return getattr(self.inner, "_attention_backend", None)

    @_attention_backend.setter
    def _attention_backend(self, value):
        self.inner._attention_backend = value

    @property
    def _parallel_config(self):
        return getattr(self.inner, "_parallel_config", None)

    @_parallel_config.setter
    def _parallel_config(self, value):
        self.inner._parallel_config = value

    def _layout(self, hidden_states, encoder_hidden_states, state: VarlenState) -> KeyLayout:
        if self.kind == "cross":
            if encoder_hidden_states is None:
                raise ValueError("varlen cross-attention processor called without encoder_hidden_states")
            return KeyLayout(text_width=encoder_hidden_states.shape[1], extra=0)
        text = state.text_len
        if encoder_hidden_states is None:  # a single block: hidden_states is [text | image]
            kv_len = hidden_states.shape[1]
        else:
            if encoder_hidden_states.shape[1] != text:
                raise ValueError(
                    f"the text stream has {encoder_hidden_states.shape[1]} tokens but the batch's text width is {text}"
                )
            kv_len = text + hidden_states.shape[1]
        return KeyLayout(text_width=text, extra=kv_len - text)

    def __call__(self, attn, hidden_states, *args, **kwargs):
        state = _STATE.get()
        if state is None and self.holder is not None and self.holder.state is not None and _in_backward():
            state = self.holder.state  # the activation-checkpoint recompute inside backward()
        if state is None:
            return self.inner(attn, hidden_states, *args, **kwargs)
        encoder = args[0] if args else kwargs.get("encoder_hidden_states")
        kp = state.key_padding(self._layout(hidden_states, encoder, state))
        if self.inject_mask:
            if len(args) >= 2:
                if args[1] is not None:
                    raise ValueError("varlen: the attention call already carries an attention_mask")
                args = (args[0], kp.mask) + tuple(args[2:])
            else:
                if kwargs.get("attention_mask") is not None:
                    raise ValueError("varlen: the attention call already carries an attention_mask")
                kwargs["attention_mask"] = kp.mask
        elif min(state.packing.lengths) < state.text_len and kwargs.get("encoder_hidden_states_mask") is None:
            raise ValueError(
                "varlen: the batch has padded text but this processor got no encoder_hidden_states_mask, so the "
                "padding would be attended to (the conditioning adapter must pass the text mask)"
            )
        token = _ACTIVE.set((kp, self.inject_mask))
        try:
            return self.inner(attn, hidden_states, *args, **kwargs)
        finally:
            _ACTIVE.reset(token)


def attention_sites(model) -> List[Tuple[Any, str, bool]]:
    """``(attention module, kind, inject_mask)`` for the model's text-bearing attention layers."""
    blocks = getattr(model, "blocks", None)
    if blocks is not None and all(hasattr(b, "attn2") for b in blocks):  # Wan
        return [(b.attn2, "cross", True) for b in blocks]
    double = getattr(model, "transformer_blocks", None)
    if double is not None:
        qwen = hasattr(model, "txt_in") and not hasattr(model, "single_transformer_blocks")
        sites = [(b.attn, "joint", not qwen) for b in double]
        sites += [(b.attn, "joint", True) for b in getattr(model, "single_transformer_blocks", [])]
        return sites
    raise ValueError(f"no variable-length attention sites known for {type(model).__name__}")


# --------------------------------------------------------------------------- diffusers dispatch wrapper
def _wrap_backend(fn: Callable, deterministic: bool) -> Callable:
    def wrapped(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale=None,
        window_size=(-1, -1),
        return_lse: bool = False,
        _parallel_config=None,
        **extra,
    ):
        active = _ACTIVE.get()
        if (
            active is not None
            and _is_key_padding(attn_mask, active[0], key, active[1])
            and not dropout_p
            and not is_causal
            and not return_lse
            and _parallel_config is None
            and not extra
            and window_size in ((-1, -1), None)
        ):
            return varlen_attention(query, key, value, active[0], scale=scale, deterministic=deterministic)
        return fn(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            window_size=window_size,
            return_lse=return_lse,
            _parallel_config=_parallel_config,
            **extra,
        )

    setattr(wrapped, db.MARKER, getattr(fn, db.MARKER, None))
    wrapped._primus_orig_fn = getattr(
        fn, "_primus_orig_fn", fn
    )  # uninstalling the Turbo override restores the original
    wrapped._primus_varlen_inner = fn
    setattr(wrapped, OVERRIDE_MARK, True)
    return wrapped


def install_dispatch(deterministic: bool = False) -> int:
    """Wrap the Primus-Turbo-owned FLASH/AITER entries of diffusers' registry; returns how many were wrapped.

    Raises when an entry is not owned by the Primus-Turbo override (the attention hook did not run, or another override
    owns it): wrapping a stock backend would send the mask to a kernel that refuses it."""
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    reg = _AttentionBackendRegistry
    wrapped = 0
    for name_str, _ in db.TARGET_BACKENDS:
        name = getattr(AttentionBackendName, name_str, None)
        entry = reg._backends.get(name) if name is not None else None
        if entry is None:
            continue
        owner = getattr(entry, db.MARKER, None)
        if owner not in (db.OVERRIDE_FLASH,):
            raise RuntimeError(
                f"{SECTION}.enable with primus_diffusion_attention.backend: flash needs the Primus-Turbo flash override "
                f"on diffusers' {name_str} backend, which is owned by {owner!r}"
            )
        if getattr(entry, OVERRIDE_MARK, False):
            continue
        reg._backends[name] = _wrap_backend(entry, deterministic)
        wrapped += 1
    return wrapped


def uninstall_dispatch() -> int:
    """Unwrap what :func:`install_dispatch` wrapped (tests)."""
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    reg = _AttentionBackendRegistry
    restored = 0
    for name_str, _ in db.TARGET_BACKENDS:
        name = getattr(AttentionBackendName, name_str, None)
        entry = reg._backends.get(name) if name is not None else None
        if entry is not None and getattr(entry, OVERRIDE_MARK, False):
            reg._backends[name] = entry._primus_varlen_inner
            restored += 1
    return restored


# --------------------------------------------------------------------------- model-build hook
def _holder_of(model) -> StateHolder:
    holder = getattr(model, "_primus_varlen_holder", None)
    if holder is None:
        holder = StateHolder()
        model._primus_varlen_holder = holder
    return holder


def _device_tensor(packing: Mapping[str, Any], key: str, shape: Tuple[int, ...], device) -> Any:
    """The engine-moved tensor ``packing[key]`` when it can be used as is (right shape, on ``device``), else None."""
    import torch

    t = packing.get(key)
    if torch.is_tensor(t) and tuple(t.shape) == shape and t.device == device:
        return t
    return None


def wrap_predict(model, holder: Optional[StateHolder] = None) -> None:
    """Open a :class:`VarlenState` around every ``predict`` of ``model`` (idempotent) and publish it on ``holder``.

    The wrapper is a method bound to the model, and it calls the model's own ``predict`` function on ``self``: a copy of
    the model (``copy.deepcopy``, as ``engine.add_frozen_role`` makes) is re-bound to the copy by ``deepcopy``, so it runs
    its own weights and publishes on its own holder. A ``predict`` that is not a bound method of ``model`` is called as it
    is, so a copy of such a model still reaches the original."""
    inner = model.predict
    if getattr(inner, "_primus_varlen", False):
        return
    if holder is not None:
        model._primus_varlen_holder = holder
    _holder_of(model)  # the model carries a holder from here on (a copy of the model gets its own)
    func = getattr(inner, "__func__", None)
    own = func is not None and getattr(inner, "__self__", None) is model
    unbound, as_given = (func, None) if own else (None, inner)  # the closure must not hold the model itself

    def predict(self, latents, timestep, conditioning, guidance=None):
        packing = conditioning.get(CONDITIONING_KEY)
        if packing is None:
            raise ValueError(
                f"{SECTION}.enable is set but the batch has no conditioning[{CONDITIONING_KEY!r}]: the data source "
                "did not attach the text packing (it needs a text mask and a conditioning adapter)"
            )
        if conditioning.get("encoder_hidden_states_image") is not None:
            raise ValueError(
                f"{SECTION}.enable does not support image-to-video conditioning "
                "(conditioning['encoder_hidden_states_image']): the image context is prepended to the text keys"
            )
        text = conditioning["encoder_hidden_states"]
        tp = TextPacking.from_dict(packing)
        if tp.batch != latents.shape[0] or tp.batch != text.shape[0]:
            raise ValueError(
                f"{SECTION}: the text packing is for a batch of {tp.batch} but latents have batch "
                f"{latents.shape[0]} and the text {text.shape[0]} (the packing was built for another batch, e.g. a "
                "sliced or concatenated conditioning)"
            )
        if tp.text_len > text.shape[1]:
            raise ValueError(
                f"{SECTION}: the text packing was made for a text width of {tp.text_len} but the model got "
                f"{text.shape[1]} text tokens"
            )
        dev = text.device
        mask = _device_tensor(packing, "mask", (tp.batch, tp.text_len), dev)
        cu = _device_tensor(packing, "cu_seqlens", (tp.batch + 1,), dev)
        if mask is None or cu is None:
            if dev.type != "cpu":
                _warn_once_host_build()
            mask = cu = None
        state = VarlenState(tp, text_len=text.shape[1], device=dev, text_mask=mask, cu_text=cu)
        _holder_of(self).state = (
            state  # stays until the next predict: the checkpoint recompute in backward() reads it
        )
        with use_state(state):
            if unbound is not None:
                return unbound(self, latents, timestep, conditioning, guidance)
            return as_given(latents, timestep, conditioning, guidance)

    predict._primus_varlen = True
    model.predict = types.MethodType(predict, model)
    if not getattr(model, "_primus_varlen_guard", None):
        model._primus_varlen_guard = model.register_forward_pre_hook(_direct_call_guard)


def _has_checkpoint_wrappers(model) -> bool:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    return any(isinstance(m, CheckpointWrapper) for m in model.modules())


def _direct_call_guard(module, args) -> None:
    """Forward pre-hook: with activation checkpointing, a grad-enabled ``module(...)`` call outside ``predict`` after a
    ``predict`` would be recomputed in backward with that ``predict``'s stale state, so it is refused (no AC, or
    no_grad, or no ``predict`` yet: a pass-through). It reads the module and the holder from its own argument, so a
    deep copy of the model (a frozen role) is guarded by its own holder, not the original's."""
    import torch

    holder = getattr(module, "_primus_varlen_holder", None)
    if (
        holder is not None
        and holder.state is not None
        and _STATE.get() is None
        and torch.is_grad_enabled()
        and _has_checkpoint_wrappers(module)
    ):
        raise RuntimeError(
            f"{SECTION}: the model was called directly (not through predict) after a predict while activation "
            "checkpointing is on: its backward would recompute with the previous predict's text packing. Call "
            "model.predict(...) with a conditioning that carries the packing, or run the call under torch.no_grad()"
        )


def _warn_once_host_build() -> None:
    if "host" not in _WARNED:
        _WARNED.add("host")
        logger.warning(
            "[varlen] text_packing tensors are not on the model device (the batch did not pass through the "
            "engine's device move): the key tensors are built from host ints, one pageable copy per layout and forward"
        )


def semantics_note(model_name: str, qwen: bool, backend: str) -> str:
    if qwen:
        return (
            f"[varlen] {model_name}: same function as the stock pipeline (it already masks the text padding); "
            f"{'the gain is the flash route instead of masked SDPA' if backend == 'flash' else 'masked SDPA, no speedup expected'}"
        )
    return (
        f"[varlen] {model_name}: attention ignores the text padding that the stock model attends to, so this changes the "
        "model function vs the stock pipeline and released weights (never use it for MLPerf Flux); speed only with "
        f"backend flash (backend is {backend})"
    )


class VarlenBuildHook:
    """Model-build hook: installs the varlen processors and ``predict`` wrapper when ``enable`` is set."""

    name = "varlen"
    order = VARLEN_HOOK_ORDER

    def capability_requests(self, config: Any = None) -> dict:
        return (
            {}
        )  # the trainer checks Capabilities.varlen through validate_model, which gives the refusal message

    def applies(self, model: Any, config: Any) -> bool:
        return enabled()

    @staticmethod
    def _log_semantics(model: Any, backend: str) -> None:
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return
        except Exception:  # noqa: BLE001
            pass
        qwen = hasattr(model, "txt_in") and not hasattr(model, "single_transformer_blocks")
        qwen = qwen and getattr(model, "transformer_blocks", None) is not None
        logger.info(semantics_note(type(model).__name__, qwen, backend))

    def apply(self, model: Any, config: Any) -> Any:
        validate_model(type(model))
        # the attention hook (order 100) ran first: this is what it really installed
        backend = turbo.installed_backend()
        if backend == "fp8":
            raise ValueError(
                f"{SECTION}.enable is not supported with primus_diffusion_attention.backend: fp8"
            )
        sites = attention_sites(model)
        for module, kind, _ in sites:
            if kind == "cross" and getattr(module, "add_k_proj", None) is not None:
                raise ValueError(
                    f"{SECTION}.enable does not support image-to-video Wan ({type(model).__name__} has an image "
                    "cross-attention branch, add_k_proj): the image context is prepended to the text keys, so the "
                    "key layout would not match the text mask. Use a text-to-video checkpoint"
                )
        holder = _holder_of(model)
        for module, kind, inject in sites:
            if not isinstance(module.processor, VarlenProcessor):
                module.set_processor(VarlenProcessor(module.processor, kind, inject, holder))
        wrap_predict(model, holder)
        self._log_semantics(model, backend)
        if backend == "flash":
            _probe_turbo_varlen()  # fail at build, not at the first step
            install_dispatch(options.flag("primus_diffusion_attention.deterministic"))
        return model
