###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo DeepEP dispatch/combine for MaxText MoE expert parallelism.

Installed into ``maxtext.layers.moe`` as ``turbo_deepep`` by the ``maxtext.moe.turbo_deepep``
patch. With ``use_turbo_deepep_dispatch: true`` the expert-parallel token exchange of
``RoutedMoE.sparse_matmul`` (``ragged_all_to_all`` there and back) is replaced by DeepEP:

  route():   top-k on the local tokens -> ``moe_dispatch`` sends every token once to each rank that
             holds one of its experts (not once per expert) -> the received (token, local expert)
             pairs are sorted by expert into the grouped-GEMM buffer.
  combine(): the grouped-GEMM rows are weighted by their routing weights and summed per received
             token -> ``moe_combine`` returns and sums the partial outputs on the token's home rank.

Gradients flow through both exchanges (DeepEP's custom VJPs), including the router weights.

The grouped-GEMM buffer holds ``ragged_buffer_factor`` x the balanced number of (token, expert)
pairs per rank (``ragged_buffer_factor <= 0``: the worst case, never drops). A rank that receives
more pairs drops the excess and raises ``has_overflow``, which ``moe_dropless_fallback: step``
uses to replay the step with the worst-case buffer, so training stays dropless.

Primus-Turbo runs DeepEP in-process here (one process drives all local GPUs), which requires the
expert axis to span exactly the local devices, in device order.
"""

import functools
import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

# set by the maxtext.moe.turbo_deepep patch once RoutedMoE.sparse_matmul routes through this module
PATCHED = False

_state = {"setup": False, "logged": False}

# Largest (batch x sequence x min(top_k, EP)) per GPU at which in-process DeepEP training was validated exact (MI355X).
MAX_VALIDATED_RECV_TOKENS = 262144


def _log(msg):
    from maxtext.utils import max_logging

    max_logging.log(msg)


def check_mesh(mesh, axis_name):
    """DeepEP (in-process) ranks are the local device ordinals: the expert axis must be the local devices in order."""
    if isinstance(axis_name, (tuple, list)):
        if len(axis_name) != 1:
            raise ValueError(f"use_turbo_deepep_dispatch supports one expert mesh axis, got {axis_name}.")
        axis_name = axis_name[0]
    n_local = jax.local_device_count()
    if mesh.shape[axis_name] != n_local:
        raise ValueError(
            f"use_turbo_deepep_dispatch needs the '{axis_name}' mesh axis ({mesh.shape[axis_name]}) to span the "
            f"{n_local} local devices: Primus-Turbo DeepEP runs in-process with one rank per local GPU."
        )
    devices = mesh.devices
    axis = mesh.axis_names.index(axis_name)
    rows = np.moveaxis(np.arange(devices.size).reshape(devices.shape), axis, -1).reshape(-1, n_local)
    flat = devices.reshape(-1)
    for row in rows.tolist():
        group = [flat[i] for i in row]
        if group[0].process_index != jax.process_index():
            continue
        ordinals = [d.local_hardware_id if d.local_hardware_id is not None else d.id for d in group]
        if ordinals != sorted(ordinals) or len(set(d.process_index for d in group)) != 1:
            raise ValueError(
                "use_turbo_deepep_dispatch: the expert mesh axis must hold this process's devices in device order "
                f"(DeepEP rank = GPU ordinal), got ordinals {ordinals}."
            )


def ensure_setup(mesh, axis_name, emb_dim, num_cu):
    """One-time per-process Primus-Turbo DeepEP bootstrap (before the first dispatch is traced)."""
    if _state["setup"]:
        return
    from primus_turbo.jax.lax.moe import setup

    check_mesh(mesh, axis_name)
    kwargs = {"hidden_bytes": emb_dim * 2, "num_sms": num_cu}
    if jax.process_count() > 1:
        kwargs.update(mesh=mesh, ep_axis_name=axis_name if isinstance(axis_name, str) else axis_name[0])
    setup(**kwargs)
    _state["setup"] = True
    _log(f"Primus-Turbo DeepEP initialized (in-process, {jax.local_device_count()} ranks, num_cu={num_cu})")


@struct.dataclass
class DeepEPRouteMetadata:
    """RouteMetadata of the DeepEP path: the dispatch handle and where each grouped-GEMM row came from."""

    expert_shard_id: Any
    local_sorted_indices: Optional[jax.Array]
    reshaped_group_sizes: Optional[jax.Array]
    all_shards_group_sizes: Optional[jax.Array]
    # moe_dispatch handle, consumed by moe_combine
    handle: Any
    # [rows] received-token row of each grouped-GEMM row (padding rows: num_recv_rows, out of range)
    src_row: jax.Array
    # [num_recv_rows, top_k] grouped-GEMM row of each received (token, slot) (none: rows, out of range)
    slot_row: jax.Array
    # [num_recv_rows, top_k] routing weights of the received (token, slot) pairs
    slot_weights: jax.Array


def _ep_barrier(x, axis_name):
    """x, released only after every GPU of the expert axis has produced its x (scalar psum + optimization barrier)."""
    token = jax.lax.psum(x.reshape(-1)[0].astype(jnp.float32) * 0, axis_name)
    x, _ = jax.lax.optimization_barrier((x, token))
    return x


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def ep_sync(x, axis_name):
    """Cross-GPU barrier on x in the forward pass and on its cotangent in the backward pass.

    Primus-Turbo's in-process DeepEP intermittently leaves received rows unwritten when the GPUs reach consecutive
    dispatch/combine calls far apart, as they do in training (seen from ~250k received tokens per GPU and call:
    garbage rows, NaN after one or two steps). Bracketing every call with this barrier avoids it at no measurable
    cost; isolated dispatch/combine loops never showed the problem.
    """
    return _ep_barrier(x, axis_name)


def _ep_sync_fwd(x, axis_name):
    return _ep_barrier(x, axis_name), None


def _ep_sync_bwd(axis_name, _, g):
    return (_ep_barrier(g, axis_name),)


ep_sync.defvjp(_ep_sync_fwd, _ep_sync_bwd)


def _take_rows(a, idx):
    """a[idx] with out-of-range indices giving zero rows (and no memory read)."""
    return jnp.take(a, idx, axis=0, mode="fill", fill_value=0)


@jax.custom_vjp
def fan_out(recv_x, src_row, slot_row):
    """Grouped-GEMM buffer from DeepEP's receive buffer: row i = recv_x[src_row[i]] (zero for padding rows).

    The backward sums each received token's rows with a gather over its top-k slots (slot_row) instead of the
    scatter-add that differentiating the gather gives.
    """
    return _take_rows(recv_x, src_row)


def _fan_out_fwd(recv_x, src_row, slot_row):
    return _take_rows(recv_x, src_row), slot_row


def _fan_out_bwd(slot_row, g):
    grad = jnp.sum(_take_rows(g, slot_row).astype(jnp.float32), axis=1).astype(g.dtype)
    return grad, None, None


fan_out.defvjp(_fan_out_fwd, _fan_out_bwd)


@jax.custom_vjp
def fan_in(y, slot_weights, slot_row, src_row, row_slot):
    """Per received token, the routing-weighted sum of its grouped-GEMM rows: sum_k w[r, k] * y[slot_row[r, k]].

    float32 accumulation, bfloat16 result (DeepEP's combine input). Gather-reduce in both directions: the
    backward reads the token gradient per row (dy) and the row per slot (d weights), no scatter-add.
    """
    return _fan_in(y, slot_weights, slot_row)


def _fan_in(y, slot_weights, slot_row):
    # weights of slots without a row can be uninitialized (rows past the received tokens): mask, don't multiply by 0
    w = jnp.where(slot_row < y.shape[0], slot_weights.astype(jnp.float32), 0.0)
    return jnp.einsum("rkh,rk->rh", _take_rows(y, slot_row).astype(jnp.float32), w).astype(jnp.bfloat16)


def _fan_in_fwd(y, slot_weights, slot_row, src_row, row_slot):
    return _fan_in(y, slot_weights, slot_row), (y, slot_weights, slot_row, src_row, row_slot)


def _fan_in_bwd(res, g):
    y, slot_weights, slot_row, src_row, row_slot = res
    row_weights = jnp.where(src_row < g.shape[0], slot_weights.reshape(-1)[row_slot].astype(jnp.float32), 0.0)
    dy = (_take_rows(g, src_row).astype(jnp.float32) * row_weights[:, None]).astype(y.dtype)
    dw = jnp.einsum("rkh,rh->rk", _take_rows(y, slot_row).astype(jnp.float32), g.astype(jnp.float32))
    dw = jnp.where(slot_row < y.shape[0], dw, 0.0)
    return dy, dw.astype(slot_weights.dtype), None, None, None


fan_in.defvjp(_fan_in_fwd, _fan_in_bwd)


def buffer_rows(num_tokens, num_ep, num_experts, top_k, factor, force_dropless):
    """Rows of the grouped-GEMM buffer: factor x the balanced (token, expert) pairs per rank, capped at the worst case."""
    local_experts = num_experts // num_ep
    worst = num_tokens * num_ep * min(top_k, local_experts)
    if force_dropless or factor <= 0:
        return worst
    balanced = num_tokens * top_k
    rows = int(math.ceil(balanced * factor / 128.0)) * 128
    return min(rows, worst)


def drop_over_capacity(topk_idx, capacity, num_ep, local_experts, axis_name):
    """Sender-side capacity: drop (set to -1) the (token, expert) pairs that would overflow their rank's buffer.

    Each rank receives at most `capacity` pairs. Senders fill a rank's budget in rank order, and within a sender in
    (token, slot) order, so the dropped set is deterministic. Dropping before the dispatch also bounds the DeepEP
    traffic to an overloaded rank. Returns the new top-k ids and whether any pair was dropped anywhere.
    """
    num_tokens, top_k = topk_idx.shape
    valid = topk_idx >= 0
    dest = jnp.where(valid, topk_idx // local_experts, num_ep).reshape(-1)  # num_ep = no destination
    onehot = jax.nn.one_hot(dest, num_ep, dtype=jnp.int32)  # [pairs, ep]
    sent = jnp.sum(onehot, axis=0)  # pairs this rank sends to each destination
    all_sent = jax.lax.all_gather(sent, axis_name)  # [ep senders, ep destinations]
    me = jax.lax.axis_index(axis_name)
    before = jnp.sum(jnp.where(jnp.arange(num_ep)[:, None] < me, all_sent, 0), axis=0)
    allowed = jnp.clip(capacity - before, 0, sent)  # [ep]
    # position of each pair among this sender's pairs to the same destination
    position = jnp.sum((jnp.cumsum(onehot, axis=0) - 1) * onehot, axis=1)
    keep = (dest < num_ep) & (position < jnp.take(allowed, jnp.minimum(dest, num_ep - 1)))
    dropped = jax.lax.pmax(jnp.any(valid.reshape(-1) & ~keep), axis_name)
    return jnp.where(keep.reshape(num_tokens, top_k), topk_idx, -1), dropped


def route(
    moe,
    x,
    logits,
    pre_bias_logits,
    rngs,
    *,
    input_ids=None,
    forced_routed_experts=None,
    force_dropless=False,
    per_expert_scale=None,
    mesh_axis_names=None,
    compute_lb_loss=True,
):
    """DeepEP counterpart of RoutedMoE's ``ra2a_and_route``: returns (sorted_x, RouteOutput, DeepEPRouteMetadata)."""
    from maxtext.layers import moe as moe_lib
    from primus_turbo.jax.lax import moe as turbo_moe

    config = moe.config
    num_ep = moe.get_expert_parallelism_size()
    num_experts = config.num_experts
    top_k = moe.num_experts_per_tok
    batch_size, sequence_length, emb_dim = x.shape
    num_tokens = batch_size * sequence_length
    local_experts = num_experts // num_ep
    expert_shard_id = jax.lax.axis_index(moe._expert_parallelism_name)

    ensure_setup(moe.mesh, moe._expert_parallelism_name, emb_dim, config.turbo_deepep_num_cu)

    weights, selected_experts = moe.get_topk(
        logits, pre_bias_logits, rngs, input_ids, forced_routed_experts, per_expert_scale=per_expert_scale
    )
    lb_loss = None
    if compute_lb_loss and config.load_balance_loss_weight > 0.0 and not moe.is_hash_routing:
        probs_logits = pre_bias_logits if pre_bias_logits is not None else logits
        softmax_probs = jax.nn.softmax(probs_logits.astype(jnp.float32), axis=-1).astype(moe.dtype)
        lb_loss = moe.load_balance_loss(selected_experts, softmax_probs)
    bias_updates = None
    if moe.should_update_load_balance():
        bias_updates = moe_lib.calculate_expert_counts(
            selected_experts, num_experts, axis_names=mesh_axis_names
        )

    topk_idx = selected_experts.reshape(num_tokens, top_k).astype(jnp.int32)
    topk_idx = jnp.where((topk_idx >= 0) & (topk_idx < num_experts), topk_idx, -1)
    topk_weights = weights.reshape(num_tokens, top_k).astype(jnp.float32)
    x_2d = x.reshape(num_tokens, emb_dim).astype(jnp.bfloat16)

    rows = buffer_rows(num_tokens, num_ep, num_experts, top_k, moe.get_ragged_buffer_factor(), force_dropless)
    worst_rows = buffer_rows(num_tokens, num_ep, num_experts, top_k, -1.0, True)
    if rows < worst_rows:
        topk_idx, dropped = drop_over_capacity(
            topk_idx, rows, num_ep, local_experts, moe._expert_parallelism_name
        )

    # fp8 dispatch: tokens travel as e4m3 with 1x128-block scales and arrive dequantized; gradients stay bf16
    dispatch = turbo_moe.moe_dispatch_fp8 if config.turbo_deepep_fp8_dispatch else turbo_moe.moe_dispatch
    axis = moe._expert_parallelism_name
    recv_x, recv_idx, recv_weights, handle = dispatch(
        ep_sync(x_2d, axis), topk_idx=topk_idx, topk_weights=topk_weights, num_experts=num_experts
    )
    recv_x = ep_sync(recv_x, axis)
    # rank_prefix_matrix[-1, r]: tokens rank r received; rows past it are unwritten
    num_recv = handle[0][num_ep - 1, expert_shard_id]
    num_recv_rows = recv_x.shape[0]
    recv_row_valid = jnp.arange(num_recv_rows) < num_recv
    # local expert of every received (token, slot); local_experts marks "not on this rank" and sorts last
    slot_expert = jnp.where(recv_row_valid[:, None] & (recv_idx >= 0), recv_idx, local_experts).reshape(-1)

    group_sizes = jnp.sum(jax.nn.one_hot(slot_expert, local_experts, dtype=jnp.int32), axis=0)
    total = jnp.sum(group_sizes)
    # pairs dropped before the dispatch (capped buffer); the receiver-side cap below then never cuts
    has_overflow = dropped if rows < worst_rows else total > rows
    # Drop the (token, expert) pairs past the buffer, from the last experts on, as the ragged buffer does.
    group_sizes = jnp.diff(jnp.minimum(jnp.cumsum(group_sizes), rows), prepend=0).astype(jnp.int32)
    num_valid = jnp.minimum(total, rows)

    order = jnp.argsort(slot_expert, stable=True)[:rows]
    row_valid = jnp.arange(rows) < num_valid
    src_row = jnp.where(row_valid, order // top_k, num_recv_rows)
    row_expert = jnp.where(row_valid, slot_expert[order], 0)
    # inverse of `order` on the slots that got a row; the other slots point past the buffer
    slot_row = (
        jnp.full((num_recv_rows * top_k,), rows, jnp.int32)
        .at[order]
        .set(jnp.where(row_valid, jnp.arange(rows, dtype=jnp.int32), rows), unique_indices=True)
        .reshape(num_recv_rows, top_k)
    )
    row_weights = jnp.where(row_valid, recv_weights.reshape(-1)[order], 0.0)
    sorted_x = fan_out(recv_x, src_row, slot_row).astype(moe.dtype)

    if not _state["logged"]:
        _state["logged"] = True
        if num_tokens * min(top_k, num_ep) > MAX_VALIDATED_RECV_TOKENS:
            _log(
                f"WARNING: up to {num_tokens * min(top_k, num_ep)} tokens per GPU per DeepEP call (batch x sequence x "
                f"min(top_k, EP)). In-process DeepEP intermittently corrupted received tokens in training above "
                f"~250k (NaN or silently wrong loss); it was exact up to {MAX_VALIDATED_RECV_TOKENS}. Lower "
                f"per_device_batch_size."
            )
        _log(
            f"Using Primus-Turbo DeepEP dispatch/combine (EP={num_ep}, local experts={local_experts}, "
            f"receive rows={num_recv_rows}, grouped-GEMM rows={rows}, force_dropless={force_dropless})"
        )

    required_rbf = None
    if getattr(config, "log_required_ragged_buffer_factor", False):
        # probe: smallest ragged_buffer_factor that would not have dropped, max over the mesh
        wanted = jnp.sum(
            jnp.where(selected_experts >= 0, 1, 0).reshape(num_tokens, top_k)[:, :, None]
            * jax.nn.one_hot(
                selected_experts.reshape(num_tokens, top_k) // local_experts, num_ep, dtype=jnp.int32
            ),
            axis=(0, 1),
        )
        wanted = jax.lax.psum(wanted, moe._expert_parallelism_name)
        required_rbf = jax.lax.pmax(
            jnp.max(wanted).astype(jnp.float32) / (num_tokens * top_k), tuple(moe.mesh.axis_names)
        )

    routing = moe_lib.RouteOutput(
        group_sizes=group_sizes,
        selected_experts=row_expert,
        sorted_selected_experts=order,
        weights=row_weights,
        lb_loss=lb_loss,
        bias_updates=bias_updates,
        has_overflow=has_overflow,
        required_rbf=required_rbf,
    )
    metadata = DeepEPRouteMetadata(
        expert_shard_id=expert_shard_id,
        local_sorted_indices=None,
        reshaped_group_sizes=None,
        all_shards_group_sizes=None,
        handle=handle,
        src_row=src_row,
        slot_row=slot_row,
        slot_weights=recv_weights,
    )
    return sorted_x, routing, metadata


def zero_padding_rows(activations, routing):
    """Zero the grouped-GEMM buffer rows past the routed (token, expert) pairs; its transpose zeroes their gradient."""
    rows = jax.lax.broadcasted_iota(jnp.int32, (activations.shape[0], 1), 0)
    return jnp.where(rows < jnp.sum(routing.group_sizes), activations, jnp.zeros_like(activations))


def combine(moe, expert_output, routing, metadata, batch_size, sequence_length):
    """Sum each received token's routing-weighted grouped-GEMM rows and return them home with ``moe_combine``."""
    from primus_turbo.jax.lax.moe import moe_combine

    per_token = fan_in(
        expert_output,
        metadata.slot_weights,
        metadata.slot_row,
        metadata.src_row,
        routing.sorted_selected_experts,
    )
    axis = moe._expert_parallelism_name
    combined = ep_sync(moe_combine(ep_sync(per_token, axis), metadata.handle), axis)
    return combined.reshape(batch_size, sequence_length, -1).astype(moe.dtype)
