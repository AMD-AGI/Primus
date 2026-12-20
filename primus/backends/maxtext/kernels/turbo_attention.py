###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo FlyDSL packed (THD) causal attention for MaxText on MI355X (gfx950).

Installed by the ``maxtext.attention.turbo_flydsl_packed`` patch. With ``packing: true`` and
``use_turbo_attention: true``, ``AttentionOp.cudnn_flash_attention`` hands packed causal training attention to
``primus_turbo.jax.lax.attention_flydsl.flash_attn_varlen_flydsl``: per device (``shard_map`` over the batch and
head sharding), the segment ids become ``cu_seqlens`` on the device with a static slot count of
``rows x (max_segments_per_seq + 1)`` (the +1 is a row's padding tail, which is a segment of its own, so padding
only attends to padding), and every document is causal on its own. Anything the kernels or this wrapper do not
cover falls back to Transformer Engine unchanged, with the reason logged once per shape.
"""

import functools

_logged = set()


def _log(msg):
    from maxtext.utils import max_logging

    max_logging.log(msg)


def _log_once(key, msg):
    if key not in _logged:
        _logged.add(key)
        _log(msg)


def _gfx950():
    try:
        from primus_turbo.jax.core.utils import get_device_compute_capability

        return get_device_compute_capability() == (9, 5)
    except Exception:  # pylint: disable=broad-except
        return False


def _axes(op):
    from maxtext.common.common_types import (
        ATTN_LENGTH,
        KV_BATCH,
        KV_HEAD,
        KV_HEAD_DIM,
    )

    # The sharding attentions.py gives query/key/value before the attention op (query_axis_names).
    return (
        op._logical_to_mesh_axes((KV_BATCH, ATTN_LENGTH, KV_HEAD, KV_HEAD_DIM)),
        op._logical_to_mesh_axes((KV_BATCH, ATTN_LENGTH)),
    )


def unsupported_reason(op, query, key, value, sinks, model_mode):
    """Why this call stays on Transformer Engine (None: it takes the Turbo kernels)."""
    import jax.numpy as jnp
    from maxtext.common.common_types import MODEL_MODE_TRAIN, AttentionType

    cfg = op.config
    if not cfg.packing:
        return "packing is off"
    if model_mode != MODEL_MODE_TRAIN:
        return f"model_mode {model_mode}"
    if sinks is not None:
        return "attention sinks"
    if op.attention_type != AttentionType.GLOBAL:
        return f"attention type {op.attention_type.value}"
    if op.dropout_rate:
        return f"attention dropout {op.dropout_rate}"
    if op.mesh is not None and op.mesh.shape.get(cfg.context_sharding, 1) > 1:
        return "context parallelism"
    if query.ndim != 4 or key.shape[:2] != query.shape[:2] or value.shape[:3] != key.shape[:3]:
        return f"shapes q {query.shape} k {key.shape} v {value.shape}"
    if value.shape[-1] != query.shape[-1]:
        return f"value head dim {value.shape[-1]} != query head dim {query.shape[-1]}"
    if not (query.dtype == key.dtype == value.dtype == jnp.bfloat16):
        return f"dtypes {query.dtype}/{key.dtype}/{value.dtype} (bf16 only)"
    if not _gfx950():
        return "not gfx950"
    q_spec, _ = _axes(op)
    if len(q_spec) > 1 and q_spec[1] is not None:
        return f"sequence sharded over {q_spec[1]}"
    head_axes = q_spec[2] if len(q_spec) > 2 else None
    if head_axes is not None and op.mesh is not None:
        names = (head_axes,) if isinstance(head_axes, str) else tuple(head_axes)
        ways = 1
        for name in names:
            ways *= op.mesh.shape[name]
        if query.shape[2] % ways or key.shape[2] % ways:
            return f"heads {query.shape[2]}/{key.shape[2]} do not split {ways} ways over {names}"
    try:
        from primus_turbo.jax.lax import attention_flydsl
    except ImportError as e:
        return f"primus_turbo.jax.lax.attention_flydsl not importable ({e})"
    t = query.shape[0] * query.shape[1]
    return attention_flydsl.unsupported_reason(
        (t,) + tuple(query.shape[2:]), (t,) + tuple(key.shape[2:]), query.dtype
    )


def packed_attention(op, query, key, value, decoder_segment_ids):
    """[b, s, hq, d] / [b, s, hkv, d] packed causal attention (scale 1.0: MaxText pre-scales the query)."""
    import jax
    import jax.numpy as jnp
    import primus_turbo.jax
    from primus_turbo.jax.lax.attention_flydsl import (
        flash_attn_varlen_flydsl,
        segment_ids_to_cu_seqlens,
    )

    primus_turbo.jax.initialize()
    if decoder_segment_ids is None:
        decoder_segment_ids = jnp.ones(query.shape[:2], jnp.int32)
    slots_per_row = int(op.config.max_segments_per_seq) + 1
    q_spec, seg_spec = _axes(op)
    _log_once(
        ("use", query.shape, key.shape),
        f"Using primus_turbo FlyDSL packed attention: q {query.shape} k {key.shape} "
        f"({slots_per_row} segment slots per row), sharding {q_spec}",
    )

    @functools.partial(
        jax.shard_map,
        mesh=op.mesh,
        in_specs=(q_spec, q_spec, q_spec, seg_spec),
        out_specs=q_spec,
        check_vma=False,
    )
    def _local(q, k, v, seg):
        b, s, hq, d = q.shape
        hkv = k.shape[2]
        cu = segment_ids_to_cu_seqlens(seg, b * slots_per_row)
        out = flash_attn_varlen_flydsl(
            q.reshape(b * s, hq, d), k.reshape(b * s, hkv, d), v.reshape(b * s, hkv, d), cu, s, 1.0
        )
        return out.reshape(b, s, hq, d)

    return _local(query, key, value, decoder_segment_ids)


def log_fallback(reason, query):
    _log_once(
        ("fallback", reason), f"primus_turbo packed attention not used ({reason}); using Transformer Engine."
    )
