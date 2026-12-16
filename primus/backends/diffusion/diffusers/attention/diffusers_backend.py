###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A diffusers attention backend on Primus-Turbo, with backward, usable outside Primus.

Ported from ``primus/backends/automodel/attention/_backend_registry.py`` (same seam, no AutoModel
imports). diffusers routes every model's attention through ``_AttentionBackendRegistry``; rebinding the
FLASH / AITER backend *functions* runs a Primus-Turbo kernel while the backend name, its supported
arguments and its constraints stay as they are. A stock diffusers pipeline can therefore use it too
(RL rollouts and training share the kernels)::

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db
    db.install_turbo_attention("flash")           # then model.set_attention_backend("flash")

Calls the kernel cannot serve (additive mask, dropout, grouped-query heads, an unsupported dtype, tensors that are not
on a GPU, Ulysses context parallelism without ``flash_attn_usp_func``, and Ulysses with keys of another length than
the queries when the installed ``flash_attn_usp_func`` takes equal lengths only, see :func:`usp_accepts_kv_length`)
fall back, with a one-time warning, to torch SDPA: diffusers' native backend, which takes such calls. They do not go to
the original FLASH function, which raises on any mask. The FP8 mode has one more case: a key length that is not a
multiple of 64 runs the bf16 Primus-Turbo kernel (the FP8 kernel cannot take it), not torch SDPA. Under Ulysses context
parallelism the length that counts is the gathered one, the local length times the Ulysses degree (the FP8 kernel
block-scales the gathered sequence), and the bf16 kernel that runs then is Turbo's ``flash_attn_usp_func``.
Calls SDPA cannot express keep the original kernel: ``return_lse``, a sliding window, and a ring context-parallel
call (diffusers' native ring path asks for the log-sum-exp). The calls whose answer now comes from a different
kernel are the ones that ran on flash_attn (diffusers' FLASH backend) and now run on SDPA: a context-parallel call
without a CP kernel and without a ring, and a call with dropout or grouped-query heads. Masked calls raised before.

Import-light: torch, diffusers and Primus-Turbo are imported when installing or running.
"""
from __future__ import annotations

import inspect
import logging
from typing import Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Records which override owns a rebound registry entry. Shared across overrides
# on purpose: checking only for one's OWN marker is how an override ends up
# wrapping another override's wrapper.
MARKER = "_primus_attn_override"

# The backends the diffusion recipes select. FLASH accepts ``window_size``; AITER
# does not, which matters only for the fallback call into the original function.
TARGET_BACKENDS: Tuple[Tuple[str, bool], ...] = (("FLASH", True), ("AITER", False))

_warned: Set[str] = set()
_announced: Set[str] = set()

# Per-process attention call counts (``primus_diffusion_metrics.attention_calls``). Off by default: with counting off each
# call pays one boolean test. ``usp_fwd`` counts the calls served by the Primus-Turbo usp kernel (the activation-checkpoint
# recompute calls it again, so a full-AC block counts twice), ``usp_bwd`` the backward executions of those calls and
# ``fallback`` the calls that took a fallback (torch SDPA or the original kernel, any reason).
COUNT_KEYS: Tuple[str, ...] = ("usp_fwd", "usp_bwd", "fallback")
_counts: Dict[str, int] = dict.fromkeys(COUNT_KEYS, 0)
_counting = False


def _tracing() -> bool:
    """True while dynamo traces the call (an attention processor runs inside a compiled block). A traced call must not
    log, record a message or mark one as seen: a ``logging.Logger`` method is not traceable (``Unsupported`` under
    ``fullgraph=True``), and dynamo guards on every module-level container a traced call reads or writes. A message
    recorded in one would add a compiled entry each time its contents differ between two calls (a step callback that
    empties it does that every step), and a ``fullgraph=True`` run dies at the recompile limit. The once-only messages
    are therefore skipped there and, not being marked as seen, are logged by the first eager call."""
    import torch

    return torch.compiler.is_compiling()


def _once(seen: Set[str], level: int, key: str, msg: str, args: tuple) -> None:
    if _tracing():
        return
    if key not in seen:
        seen.add(key)
        logger.log(level, msg, *args)


def _warn_once(key: str, msg: str, *args) -> None:
    _once(_warned, logging.WARNING, key, msg, args)


def _info_once(key: str, msg: str, *args) -> None:
    _once(_announced, logging.INFO, key, msg, args)


def first_call_announced() -> bool:
    """Whether an eager attention call has logged its ``first call served`` message in this process. A run whose
    attention calls all run inside compiled blocks never does (see :func:`_tracing`)."""
    return bool(_announced)


def set_call_counting(enabled: bool) -> None:
    """Turn the attention call counting on or off (the metrics callback does this from the YAML option). Counts are kept."""
    global _counting
    _counting = bool(enabled)


def reset_call_counts() -> None:
    for key in COUNT_KEYS:
        _counts[key] = 0


def call_counts() -> Dict[str, int]:
    """A copy of the counts (see ``COUNT_KEYS``) since the last :func:`reset_call_counts`."""
    return dict(_counts)


def _count(key: str) -> None:
    """Count one call. Skipped while dynamo traces the call (a mutation of module state inside a compiled block would be
    replayed per graph run, not per call): a compiled call is not counted, so a missing count can only read low.
    """
    if _counting and not _tracing():
        _counts[key] += 1


def _count_usp_backward(grad) -> None:
    _count("usp_bwd")


def unsupported_reason(
    attn_mask,
    dropout_p: float,
    window_size,
    return_lse: bool,
    parallel_config,
    *,
    cp_capable: bool = False,
) -> Optional[str]:
    """Why the plain override path cannot serve this call, or None if it can.

    Correctness first: the overrides serve the plain, no-mask, dropout-free,
    single-output call, which is what the diffusion forwards use. Anything else
    falls back (torch SDPA where it can serve the call, else the original kernel;
    see ``make_override``). The calls that ran on flash_attn before and now run on
    SDPA are a context-parallel call without a CP kernel and without a ring, and a
    call with dropout or grouped-query heads; masked calls raised before.

    Context parallelism is served only by an override that brings a CP kernel
    (``cp_capable``); for the others a run raised to ``cp_size > 1`` takes the
    fallback, with a warning.
    """
    if parallel_config is not None and not cp_capable:
        return "context parallelism is active"
    if return_lse:
        return "return_lse was requested"
    if attn_mask is not None:
        return "an additive attn_mask was supplied"
    if dropout_p:
        return f"dropout_p={dropout_p} is nonzero"
    if window_size not in ((-1, -1), None):
        return f"a sliding window_size={window_size} was supplied"
    return None


def cp_unsupported_reason(
    query, is_causal: bool, parallel_config, key=None, *, unequal_kv: bool = False, length_multiple: int = 1
) -> Optional[str]:
    """Why a CP kernel cannot serve this context-parallel call, or None if it can.

    The CP kernels take diffusers' ulysses and ring groups as they are: the
    query arrives split along the sequence, its heads are exchanged inside the
    ulysses group and its keys travel around the ring. diffusers' variants for
    uneven splits (``ulysses_anything`` / ``ring_anything``) lay the tensors out
    differently, and a causal ring needs load balancing the kernels do not do,
    so those stay on the original path. The head exchange also needs the keys'
    heads to divide by the ulysses degree, like the queries'.

    Keys of another local length than the queries (Nucleus-Image: the image
    queries meet image + text keys) are served only when ``unequal_kv`` says the
    installed kernel takes them (:func:`usp_accepts_kv_length`), and then only
    with Ulysses alone (no ring) and, when the kernel scales the sequence in
    blocks (``length_multiple`` > 1, FP8), with both global lengths (local length
    times the Ulysses degree) a multiple of it. Otherwise they stay on the
    fallback (see ``make_override``), as before the kernel could take them.
    """
    cp = getattr(parallel_config, "context_parallel_config", None)
    if cp is None or getattr(cp, "_ulysses_mesh", None) is None or getattr(cp, "_ring_mesh", None) is None:
        return "the context-parallel config has no ulysses/ring meshes set up"
    if getattr(cp, "ulysses_anything", False) or getattr(cp, "ring_anything", False):
        return "ulysses_anything/ring_anything context parallelism is active"
    if is_causal:
        return "causal attention under context parallelism"
    shape = getattr(query, "shape", None)
    key_shape = getattr(key, "shape", None)
    degree = getattr(cp, "ulysses_degree", 1) or 1
    if shape is not None and len(shape) == 4 and shape[2] % degree:
        return f"{shape[2]} heads do not divide by the ulysses degree {degree}"
    if key_shape is not None and len(key_shape) == 4:
        if shape is not None and len(shape) == 4 and key_shape[1] != shape[1]:
            reason = (
                f"keys of length {key_shape[1]} meet queries of length {shape[1]} under context parallelism"
            )
            if not unequal_kv:
                return reason
            if (getattr(cp, "ring_degree", 1) or 1) > 1:
                return f"{reason} with a ring degree above 1 (the kernel takes different lengths with Ulysses only)"
            if length_multiple > 1:
                for name, local in (("query", shape[1]), ("key", key_shape[1])):
                    if (local * degree) % length_multiple:
                        return (
                            f"the global {name} length {local * degree} (local {local} x ulysses degree {degree}) "
                            f"is not a multiple of {length_multiple}, which the kernel's block scaling needs"
                        )
        if key_shape[2] % degree:
            return f"{key_shape[2]} key heads do not divide by the ulysses degree {degree}"
    return None


def _sdpa_can_serve(window_size, return_lse: bool, extra, parallel_config=None) -> bool:
    """Whether torch SDPA (diffusers' native backend) can take a call the Turbo kernel refused: it has no sliding
    window, returns no log-sum-exp and takes no other keyword, and diffusers' native backend cannot run a ring
    context-parallel call (the ring loop asks its forward op for the log-sum-exp, which that op refuses). Masks,
    dropout, grouped-query heads and Ulysses context parallelism are served by it."""
    cp = getattr(parallel_config, "context_parallel_config", None)
    if (getattr(cp, "ring_degree", 1) or 1) > 1:
        return False
    return not return_lse and not extra and window_size in ((-1, -1), None)


def _native_sdpa(query, key, value, *, attn_mask, dropout_p, is_causal, scale, parallel_config):
    """The call on diffusers' native attention backend (``torch.nn.functional.scaled_dot_product_attention``, and its
    context-parallel variants when ``parallel_config`` is set), looked up in the registry at call time."""
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    native = _AttentionBackendRegistry._backends[AttentionBackendName.NATIVE]
    return native(
        query=query,
        key=key,
        value=value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=key.shape[2] != query.shape[2],
        _parallel_config=parallel_config,
    )


def usp_accepts_kv_length() -> bool:
    """Whether the installed Primus-Turbo's ``flash_attn_usp_func`` takes keys of another length than the queries.

    Primus-Turbo exports no capability flag for this, so it is read from the signature of the helper the usp ops build
    their all-to-all from: a helper that takes a separate key / value length (``s_kv``) is the one whose op packs, exchanges
    and unpacks k and v at their own length (an older helper takes one ``s`` for q, k and v). The check only imports the
    helper module and inspects it; it never runs a kernel, and any failure reads as "no", which keeps the
    fallback for such calls. (Follow-up: a stable capability constant exported by Primus-Turbo.)
    """
    try:
        from primus_turbo.pytorch.ops.attention.usp import (
            attention_a2a_helper as helper,
        )

        return all(
            "s_kv" in inspect.signature(fn).parameters
            for fn in (helper.AttentionCPA2AHelper, helper.get_attention_cp_a2a_helper)
        )
    # any failure reads as "no": ImportError, AttributeError, a CUDA-less import raising RuntimeError, an uninspectable callable
    except Exception:  # noqa: BLE001
        return False


def make_override(
    orig_fn: Callable,
    backend_value: str,
    supports_window: bool,
    *,
    kernel: Callable,
    override_name: str,
    log_prefix: str,
    unsupported: Optional[Callable] = None,
    cp_kernel: Optional[Callable] = None,
    cp_unequal_kv: bool = False,
    cp_length_multiple: int = 1,
) -> Callable:
    """Wrap ``orig_fn`` so the plain path runs ``kernel`` and the rest falls back.

    A call the kernel refuses goes to torch SDPA (diffusers' native backend, see :func:`_native_sdpa`), not to
    ``orig_fn``: diffusers' FLASH function raises on any attn_mask, so a masked call (a padded text batch) would
    otherwise fail the moment the override is installed. Only a call SDPA cannot express (:func:`_sdpa_can_serve`:
    ``return_lse``, a sliding window, a ring context-parallel call) still goes to ``orig_fn``.

    Args:
        kernel: ``(q, k, v, softmax_scale=, causal=) -> out``, in the (B, S, H, D)
            layout diffusers hands over.
        unsupported: optional ``(q, k, v, is_causal) -> reason or None`` for
            calls the kernel cannot serve exactly; those fall back like the
            conditions in ``unsupported_reason``.
        cp_kernel: optional ``(q, k, v, softmax_scale=, causal=, parallel_config=)
            -> out`` for context-parallel calls, on this rank's sequence shard.
            Without it a CP call falls back.
        cp_unequal_kv: whether ``cp_kernel`` takes keys of another length than
            the queries (``usp_accepts_kv_length()`` for the Primus-Turbo kernel);
            False sends such a call to the fallback (``cp_unsupported_reason``).
        cp_length_multiple: the multiple both global lengths of such a call must
            have (the FP8 kernel's block size); 1 for none.
        supports_window: whether ``orig_fn`` accepts ``window_size``. Passing it
            to a backend that does not take it is a TypeError on the fallback
            path, which would only show up once a fallback actually triggers.
    """

    def _fallback(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        window_size,
        return_lse,
        parallel_config,
        extra,
    ):
        if _sdpa_can_serve(window_size, return_lse, extra, parallel_config):
            return _native_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                parallel_config=parallel_config,
            )
        kwargs = dict(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            return_lse=return_lse,
            _parallel_config=parallel_config,
            **extra,
        )
        if supports_window:
            kwargs["window_size"] = window_size
        return orig_fn(**kwargs)

    # The signature is a superset of both the FLASH and AITER backend signatures,
    # so dispatch_attention_fn can drive it unchanged.
    def override(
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
        cp = _parallel_config is not None
        query, key, value = _autocast_inputs(query, key, value)
        reason = unsupported_reason(
            attn_mask, dropout_p, window_size, return_lse, _parallel_config, cp_capable=cp_kernel is not None
        )
        if reason is None and extra:
            reason = f"the kernel does not take {', '.join(sorted(extra))}"
        if reason is None and cp:
            reason = cp_unsupported_reason(
                query,
                is_causal,
                _parallel_config,
                key=key,
                unequal_kv=cp_unequal_kv,
                length_multiple=cp_length_multiple,
            )
        if reason is None and unsupported is not None:
            reason = unsupported(query, key, value, is_causal)
        if reason is not None:
            _count("fallback")
            _warn_once(
                f"{override_name}:{backend_value}:{reason}",
                "%s falling back to %s on backend '%s' because %s.",
                log_prefix,
                (
                    "torch SDPA"
                    if _sdpa_can_serve(window_size, return_lse, extra, _parallel_config)
                    else "the original kernel"
                ),
                backend_value,
                reason,
            )
            return _fallback(
                query,
                key,
                value,
                attn_mask,
                dropout_p,
                is_causal,
                scale,
                window_size,
                return_lse,
                _parallel_config,
                extra,
            )
        # Installing is not the same as running: a model can reach attention by
        # another route, so say when the kernel actually serves a call.
        _info_once(
            f"{override_name}:{backend_value}:{'cp' if cp else 'plain'}",
            "%s first %scall served on backend '%s'.",
            log_prefix,
            "context-parallel " if cp else "",
            backend_value,
        )
        if cp:
            # counted at the call, not after it: the checkpoint recompute may stop inside the kernel call once it has the tensors it needs
            _count("usp_fwd")
            out = cp_kernel(
                query, key, value, softmax_scale=scale, causal=is_causal, parallel_config=_parallel_config
            )
            if _counting and getattr(out, "requires_grad", False) and not _tracing():
                # runs when the backward of this call is about to start
                out.register_hook(_count_usp_backward)
            return out
        return kernel(query, key, value, softmax_scale=scale, causal=is_causal)

    setattr(override, MARKER, override_name)
    override._primus_orig_fn = orig_fn
    return override


def install_override(
    *,
    kernel: Callable,
    override_name: str,
    log_prefix: str,
    description: str,
    probe: Callable[[], None],
    configured_backend: Optional[str] = None,
    unsupported: Optional[Callable] = None,
    cp_kernel: Optional[Callable] = None,
    cp_unequal_kv: bool = False,
    cp_length_multiple: int = 1,
) -> bool:
    """Rebind the target backends to ``kernel``. Returns whether anything took.

    Args:
        probe: called before anything is rebound and allowed to raise. A
            missing kernel library then fails the patch, which the patch runner
            logs as an error, and the original backends stay in place -- rather
            than an override being installed that cannot run. It checks that the
            kernel imports, not that it runs on this device: a device the kernel
            does not support raises at the first attention call rather than
            falling back.
        configured_backend: the run's ``model.attention_backend`` (None when
            unset, which is diffusers' default ``native`` SDPA). Only the
            backends rebound here run the override, so any other value gets a
            warning that the override will not run.
        unsupported, cp_kernel, cp_unequal_kv, cp_length_multiple: passed to ``make_override``.
    """
    probe()

    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    reg = _AttentionBackendRegistry
    # (name, original, supports_window) for every target this diffusers registers.
    targets = []
    for name_str, supports_window in TARGET_BACKENDS:
        name = getattr(AttentionBackendName, name_str, None)
        orig = reg._backends.get(name) if name is not None else None
        if orig is not None:
            targets.append((name, orig, supports_window))

    # Checked for every target before any is rebound, so a conflict on one
    # backend leaves the others untouched too.
    conflicts = [
        (name.value, getattr(orig, MARKER))
        for name, orig, _ in targets
        if getattr(orig, MARKER, None) not in (None, override_name)
    ]
    if conflicts:
        logger.warning(
            "%s NOT installed on any backend: %s. Only one attention override can be "
            "active; turn one of the two settings off.",
            log_prefix,
            "; ".join(f"the {owner} override owns '{backend}'" for backend, owner in conflicts),
        )
        return False

    if not targets:
        logger.warning(
            "%s requested but neither FLASH nor AITER is registered in diffusers; "
            "the override is NOT active.",
            log_prefix,
        )
        return False

    installed: List[str] = []
    for name, orig, supports_window in targets:
        if getattr(orig, MARKER, None) != override_name:  # already ours: installing twice is fine
            reg._backends[name] = make_override(
                orig,
                name.value,
                supports_window,
                kernel=kernel,
                override_name=override_name,
                log_prefix=log_prefix,
                unsupported=unsupported,
                cp_kernel=cp_kernel,
                cp_unequal_kv=cp_unequal_kv,
                cp_length_multiple=cp_length_multiple,
            )
        installed.append(name.value)

    logger.info(
        "%s installed %s for backends: %s (the configured attention_backend name is unchanged)",
        log_prefix,
        description,
        ", ".join(installed),
    )
    configured = str(configured_backend).lower() if configured_backend else None
    if configured not in installed:
        logger.warning(
            "%s model.attention_backend is %s, so attention does not go through %s and this "
            "override will not run. Set model.attention_backend to one of: %s.",
            log_prefix,
            repr(configured) if configured else "unset (diffusers' native SDPA)",
            " or ".join(installed),
            ", ".join(installed),
        )
    return True


def snapshot_target_backends() -> dict:
    """The registry entries of the target backends (FLASH, AITER) as they are now, for :func:`restore_target_backends`."""
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    reg = _AttentionBackendRegistry
    snapshot = {}
    for name_str, _ in TARGET_BACKENDS:
        name = getattr(AttentionBackendName, name_str, None)
        if name is not None and name in reg._backends:
            snapshot[name] = reg._backends[name]
    return snapshot


def restore_target_backends(snapshot: dict) -> None:
    """Put the entries of :func:`snapshot_target_backends` back, whatever has replaced them since."""
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    for name, fn in snapshot.items():
        _AttentionBackendRegistry._backends[name] = fn


def uninstall_override(override_name: str) -> int:
    """Restore the original backend functions owned by ``override_name``.

    Exists so tests can rebind and unwind without leaking a patched registry into
    whatever runs next.
    """
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
    )

    reg = _AttentionBackendRegistry
    restored = 0
    for name_str, _ in TARGET_BACKENDS:
        name = getattr(AttentionBackendName, name_str, None)
        if name is None:
            continue
        current = reg._backends.get(name)
        if current is not None and getattr(current, MARKER, None) == override_name:
            reg._backends[name] = current._primus_orig_fn
            restored += 1
    return restored


# --------------------------------------------------------------------------- Primus-Turbo kernels
# Distinct from AutoModel's "turbo-fp8" so both can be in one process without one treating the other's
# override as its own (the MARKER itself is shared on purpose: only one override may own an entry).
OVERRIDE_FLASH = "hf-turbo-flash"
OVERRIDE_FP8 = "hf-turbo-fp8"
MODES = ("flash", "fp8")

#: The FP8 kernel block-scales q/k/v along the sequence with this block size.
ATTN_BLOCK = 64


def _flash_kernel(deterministic: bool) -> Callable:
    def kernel(q, k, v, softmax_scale=None, causal: bool = False):
        from primus_turbo.pytorch.ops import flash_attn_func

        return flash_attn_func(
            q, k, v, softmax_scale=softmax_scale, causal=causal, deterministic=deterministic
        )

    return kernel


def pad_to_block(t, mult: int = ATTN_BLOCK):
    """Zero-pad a (B, S, H, D) tensor's sequence dim up to a multiple of ``mult``; ``(padded, real_len)``."""
    import torch

    s = t.shape[1]
    s_pad = ((s + mult - 1) // mult) * mult
    if s_pad == s:
        return t, s
    return torch.nn.functional.pad(t, (0, 0, 0, 0, 0, s_pad - s)), s


def _fp8_kernel(deterministic: bool) -> Callable:
    """FP8 flash attention. Queries are zero-padded to a multiple of 64 (exact without a causal mask:
    rows are independent); keys are never padded (a zero key adds exp(0) to the softmax denominator), and the FP8
    kernel cannot take a key length that is not a multiple of 64. A call with such keys (a Wan 2.1 self-attention at
    480x832x81 has 32760 of them) runs the bf16 Primus-Turbo kernel, with a one-time warning, instead of torch SDPA.
    This is the plain (not context-parallel) call; the context-parallel one is :func:`_usp_kernel`.
    """

    def kernel(q, k, v, softmax_scale=None, causal: bool = False):
        from primus_turbo.pytorch.ops import flash_attn_fp8_func

        if k.shape[1] % ATTN_BLOCK:
            from primus_turbo.pytorch.ops import flash_attn_func

            _warn_once(
                f"fp8-keys:{k.shape[1]}",
                "[PrimusTurboAttn] FP8 attention runs the bf16 Primus-Turbo kernel for a call whose key length "
                "%d is not a multiple of %d.",
                k.shape[1],
                ATTN_BLOCK,
            )
            return flash_attn_func(
                q, k, v, softmax_scale=softmax_scale, causal=causal, deterministic=deterministic
            )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        q_pad, sq = pad_to_block(q)
        out = flash_attn_fp8_func(
            q_pad, k, v, softmax_scale=softmax_scale, causal=causal, deterministic=deterministic
        )
        return out[:, :sq].contiguous()

    return kernel


def _usp_kernel(fp8: bool, deterministic: bool) -> Callable:
    """Turbo's Ulysses (and ring) attention. The FP8 one block-scales the sequence the head exchange gathers, so it
    cannot take a gathered length that is not a multiple of :data:`ATTN_BLOCK` (the local length times the Ulysses
    degree; Wan 2.1 at 480x832x81 has 32760 tokens): such a call runs Turbo's bf16 ``flash_attn_usp_func`` with a
    one-time warning, as a plain call with unaligned keys runs the bf16 kernel (see :func:`_fp8_kernel`)."""

    def kernel(q, k, v, softmax_scale=None, causal: bool = False, parallel_config=None):
        cp = parallel_config.context_parallel_config
        use_fp8 = fp8
        if fp8:
            if (getattr(cp, "ring_degree", 1) or 1) > 1:
                raise NotImplementedError(
                    "Primus-Turbo FP8 attention supports Ulysses context parallelism only"
                )
            degree = getattr(cp, "ulysses_degree", 1) or 1
            gathered = q.shape[1] * degree
            if gathered % ATTN_BLOCK:
                _warn_once(
                    f"fp8-usp:{gathered}",
                    "[PrimusTurboAttn] FP8 attention runs the bf16 Primus-Turbo kernel for a context-parallel call "
                    "whose gathered sequence length %d (%d per rank x Ulysses degree %d) is not a multiple of %d.",
                    gathered,
                    q.shape[1],
                    degree,
                    ATTN_BLOCK,
                )
                use_fp8 = False
        if use_fp8:
            from primus_turbo.pytorch.ops import flash_attn_fp8_usp_func as fn
        else:
            from primus_turbo.pytorch.ops import flash_attn_usp_func as fn
        # Both groups even at size 1: Turbo takes the ulysses degree from its group, and this call always names its
        # ring group (size 1 for pure Ulysses) so the result does not depend on how Turbo reads a missing one (the
        # default group, which also spans the data-parallel ranks, or no ring).
        return fn(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic,
            ulysses_group=cp._ulysses_mesh.get_group(),
            ring_group=cp._ring_mesh.get_group(),
        )

    return kernel


def _cp_kernel_if_available(fp8: bool, deterministic: bool) -> Optional[Callable]:
    # the FP8 mode also needs the bf16 one: it runs it for a gathered length the FP8 kernel cannot take
    names = ("flash_attn_fp8_usp_func", "flash_attn_usp_func") if fp8 else ("flash_attn_usp_func",)
    try:
        import primus_turbo.pytorch.ops as ops

        for name in names:
            getattr(ops, name)
    except (ImportError, AttributeError):
        return None
    return _usp_kernel(fp8, deterministic)


def _autocast_inputs(query, key, value):
    """Under autocast, cast floating q, k and v (not fp64, not already the autocast dtype) to the autocast dtype,
    as ``scaled_dot_product_attention`` does, each tensor on its own.

    With fp32 master weights the QK norms hand attention fp32 tensors even inside ``torch.autocast``; the custom
    kernels (and the stock flash kernel, which a call SDPA cannot express still reaches) are not autocast-aware and
    would otherwise refuse them.
    """
    import torch

    if not (query.is_cuda and torch.is_autocast_enabled("cuda")):
        return query, key, value
    dtype = torch.get_autocast_dtype("cuda")

    def cast(t):
        return t.to(dtype) if t.is_floating_point() and t.dtype not in (torch.float64, dtype) else t

    return cast(query), cast(key), cast(value)


def _supported_dtypes(fp8: bool):
    import torch

    return (torch.bfloat16,) if fp8 else (torch.bfloat16, torch.float16)  # FP8 backward asserts bf16


def _on_gpu(t) -> bool:
    """Whether Turbo's kernels can read ``t``. They take device tensors only: a CPU run on a machine where Primus-Turbo
    imports (a CPU-intended run on a GPU node, or the CPU workers of a test) must reach torch SDPA, not the kernel.
    """
    return t.is_cuda


def _unsupported_shape(q, k, v, is_causal, fp8: bool = False) -> Optional[str]:
    """Calls Turbo's kernels do not serve exactly (tensors off the GPU, a dtype, grouped-query heads); they fall back
    to torch SDPA (see :func:`make_override`)."""
    if not _on_gpu(q):
        return "the tensors are not on a GPU"
    if q.dtype not in _supported_dtypes(fp8):
        return f"dtype {q.dtype} is not {'bf16' if fp8 else 'bf16/fp16'}"
    if k.shape[2] != q.shape[2]:
        return "grouped-query attention (different head counts)"
    return None


def _unsupported_fp8(q, k, v, is_causal) -> Optional[str]:
    """Calls the FP8 kernel does not serve exactly; they fall back to torch SDPA. A key length that is not a multiple of
    :data:`ATTN_BLOCK` is not one of them: the FP8 kernel runs the bf16 Turbo kernel for it (see :func:`_fp8_kernel`;
    under Ulysses context parallelism the length that counts is the gathered one, see :func:`_usp_kernel`).
    """
    reason = _unsupported_shape(q, k, v, is_causal, fp8=True)
    if reason is not None:
        return reason
    if is_causal and q.shape[1] % ATTN_BLOCK:
        return (
            f"the call is causal and the query length {q.shape[1]} is not a multiple of {ATTN_BLOCK}, "
            "so padding the queries would move the causal diagonal"
        )
    return None


def check_turbo_attention(fp8: bool = False) -> None:
    """Import the Primus-Turbo attention kernel of a mode. Raises ``ImportError`` when Primus-Turbo is missing and
    ``RuntimeError`` when it imports but finds no GPU (Turbo initializes CUDA at import)."""
    if fp8:
        from primus_turbo.pytorch.ops import flash_attn_fp8_func  # noqa: F401
    else:
        from primus_turbo.pytorch.ops import flash_attn_func  # noqa: F401


def static_fallback_reasons(model, fp8: bool = False) -> List[str]:
    """Fallback conditions that hold for every attention call of ``model`` and can be read when the model is built:
    grouped-query heads (the key/value width of a diffusers ``Attention`` differs from the query width) and a
    parameter dtype the kernel does not serve. Autocast is not known yet, and it casts q, k and v to its own dtype
    (:func:`_autocast_inputs`), so a float32 model is reported as a condition, not as a certainty."""
    import torch

    if not isinstance(model, torch.nn.Module):
        return []
    reasons = []
    gqa = [
        name
        for name, m in model.named_modules()
        if getattr(m, "inner_kv_dim", None) is not None and m.inner_kv_dim != getattr(m, "inner_dim", None)
    ]
    if gqa:
        reasons.append(f"grouped-query attention in {len(gqa)} modules (for example {gqa[0]})")
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), None)
    if dtype is not None and dtype not in _supported_dtypes(fp8):
        names = ", ".join(str(d).replace("torch.", "") for d in _supported_dtypes(fp8))
        reasons.append(
            f"the parameters are {str(dtype).replace('torch.', '')} and the kernel serves {names}: calls "
            "fall back unless the run casts q, k and v under autocast"
        )
    return reasons


def install_turbo_attention(
    mode: str = "flash", *, deterministic: bool = False, configured_backend: Optional[str] = None
) -> bool:
    """Rebind diffusers' FLASH/AITER backends to Primus-Turbo. ``mode``: ``flash`` (bf16) or ``fp8``.

    Returns whether anything was rebound; ``False`` means another override owns the backends (the caller
    must not assume Turbo runs). Raises when Primus-Turbo does not import (nothing is rebound).
    Installing the same mode again replaces the earlier install, so a changed ``deterministic`` applies, and
    installing the other mode replaces that mode's install."""
    if mode not in MODES:
        raise ValueError(f"unknown turbo attention mode {mode!r}; expected one of {MODES}")
    fp8 = mode == "fp8"
    name = OVERRIDE_FP8 if fp8 else OVERRIDE_FLASH

    def probe() -> None:
        check_turbo_attention(fp8)

    cp_kernel = _cp_kernel_if_available(fp8, deterministic)
    unequal_kv = cp_kernel is not None and usp_accepts_kv_length()
    probe()  # fail before touching an existing install
    uninstall_override(name)  # re-install with the new settings
    # the other Turbo mode, installed earlier in this process, is ours too: without this its marker reads as a foreign
    # override and the install is refused
    uninstall_override(OVERRIDE_FLASH if fp8 else OVERRIDE_FP8)
    ok = install_override(
        kernel=(_fp8_kernel if fp8 else _flash_kernel)(deterministic),
        override_name=name,
        log_prefix="[PrimusTurboAttn]",
        description=f"Primus-Turbo {'FP8 (bf16 Q/K/V quantized in-kernel)' if fp8 else 'bf16'} flash attention"
        + (", also under context parallelism" if cp_kernel else "")
        + (" (keys of another length than the queries included)" if unequal_kv else ""),
        probe=probe,
        configured_backend=configured_backend,
        unsupported=_unsupported_fp8 if fp8 else _unsupported_shape,
        cp_kernel=cp_kernel,
        cp_unequal_kv=unequal_kv,
        cp_length_multiple=ATTN_BLOCK if fp8 else 1,
    )
    if ok and cp_kernel is None:
        logger.warning(
            "[PrimusTurboAttn] this Primus-Turbo has no usp attention; CP calls fall back to torch SDPA"
        )
    return ok


def uninstall_turbo_attention() -> int:
    """Restore the original backends (tests, and switching modes)."""
    return uninstall_override(OVERRIDE_FLASH) + uninstall_override(OVERRIDE_FP8)
