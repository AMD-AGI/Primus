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
             With Primus-Turbo's fused permute the weights scale the expert activations before the down
             projection instead (activation_epilogue) and the rows are summed unweighted.

Gradients flow through both exchanges (DeepEP's custom VJPs), including the router weights.

The grouped-GEMM buffer holds ``ragged_buffer_factor`` x the balanced number of (token, expert)
pairs per rank (``ragged_buffer_factor <= 0``: the worst case, never drops). A rank that receives
more pairs drops the excess and raises ``has_overflow``, which ``moe_dropless_fallback: step``
uses to replay the step with the worst-case buffer, so training stays dropless.

DeepEP runs with one GPU per process (Primus-Turbo PER_PROCESS mode; ``primus-cli`` launches MaxText with
torchrun when DeepEP is on), on one node: the expert axis spans all processes. The receive buffers' rows past
the received tokens must be zero: XLA can read them, and stale memory there (NaN/Inf) corrupted training. A
Primus-Turbo with ``moe_dispatch(num_worst_tokens=...)`` zeroes them in the kernel; with an older one this module
zeroes them (and their gradient).
"""

import functools
import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
from flax import struct
from jax.ad_checkpoint import checkpoint_name

# set by the maxtext.moe.turbo_deepep patch once RoutedMoE.sparse_matmul routes through this module
PATCHED = False

_state = {"setup": False, "logged": False}


def _log(msg):
    from maxtext.utils import max_logging

    max_logging.log(msg)


def ep_group(num_ep):
    """The DeepEP group of this process: num_ep consecutive process indices (one GPU per process).

    MaxText's expert axis is the innermost mesh axis and the mesh lays devices out in process order, so the expert
    groups are runs of num_ep consecutive processes: one node for num_ep = 8 (other axes, e.g. FSDP, across nodes),
    or several whole nodes for num_ep > 8 (internode DeepEP). check_ep_group verifies it against the mesh."""
    start = jax.process_index() // num_ep * num_ep
    return list(range(start, start + num_ep))


def setup(emb_dim, num_cu, num_ep):
    """Bootstrap DeepEP once per process, before any tracing: its setup exchanges IPC handles between processes."""
    if _state["setup"]:
        return
    from primus_turbo.jax.lax.moe import setup as turbo_setup

    ranks = ep_group(num_ep)
    turbo_setup(
        hidden_bytes=emb_dim * 2,
        num_sms=num_cu,
        ep_ranks=ranks if num_ep < jax.process_count() else None,
    )
    _state["setup"] = True
    _state["ep_ranks"] = ranks
    _log(
        f"Primus-Turbo DeepEP initialized (one GPU per process, EP group {ranks[0]}..{ranks[-1]} of "
        f"{jax.process_count()} processes, num_cu={num_cu})"
    )


def check_ep_group(mesh, axis_name):
    """Raise unless the processes along this process's expert-axis slot are the DeepEP group set up (once)."""
    if _state.get("ep_checked"):
        return
    import numpy as np

    devices = np.asarray(mesh.devices)
    axis = list(mesh.axis_names).index(axis_name)
    mine = [idx for idx, d in np.ndenumerate(devices) if d.process_index == jax.process_index()]
    if len(mine) != 1:
        raise RuntimeError(f"use_turbo_deepep_dispatch needs one device per process, found {len(mine)} here.")
    index = list(mine[0])
    peers = []
    for i in range(devices.shape[axis]):
        index[axis] = i
        peers.append(int(devices[tuple(index)].process_index))
    if peers != _state["ep_ranks"]:
        raise RuntimeError(
            f"DeepEP group {_state['ep_ranks']} does not match the processes of the mesh's {axis_name!r} axis "
            f"{peers}: the expert axis must hold consecutive processes."
        )
    _state["ep_checked"] = True


def _sized_recv_api():
    """Whether this Primus-Turbo has sized, fully defined receive buffers (``moe_dispatch(num_worst_tokens=...)``,
    rows past the received tokens zeroed by the kernel)."""
    if "sized_recv" not in _state:
        import inspect

        from primus_turbo.jax.lax import moe as turbo_moe

        _state["sized_recv"] = "num_worst_tokens" in inspect.signature(turbo_moe.moe_dispatch).parameters
    return _state["sized_recv"]


def _fused_permute_api():
    """Whether this Primus-Turbo has the fused permute / unpermute kernels (expert sort, gather, weighted sum)."""
    if "fused_permute" not in _state:
        from primus_turbo.jax.lax import moe as turbo_moe

        _state["fused_permute"] = hasattr(turbo_moe, "permute_preprocess")
    return _state["fused_permute"]


def _zero_rows_from(a, n):
    """a with the rows from n on set to zero."""
    return jnp.where((jnp.arange(a.shape[0]) < n)[:, None], a, jnp.zeros((), a.dtype))


def num_received(handle, num_ep, axis_name):
    """Tokens this rank received in a DeepEP dispatch, from its handle (whose layout depends on intra/internode)."""
    from primus_turbo.jax.lax import moe as turbo_moe

    if getattr(turbo_moe, "is_internode", lambda: False)():  # older Primus-Turbo: intranode only
        # internode handle: (is_token_in_rank, ..., recv_gbl_rank_prefix_sum [num_ranks], recv_src_meta, ...)
        return handle[6][num_ep - 1]
    # intranode handle: (rank_prefix_matrix [num_ranks, num_ranks], ...); [-1, r] = tokens rank r received
    return handle[0][num_ep - 1, jax.lax.axis_index(axis_name)]


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _zero_grad_rows_from(x, handle, axis_name, num_ep):
    """Identity whose gradient has the rows past this rank's received tokens zeroed."""
    return x


def _zero_grad_rows_from_fwd(x, handle, axis_name, num_ep):
    return x, handle


def _zero_grad_rows_from_bwd(axis_name, num_ep, handle, g):
    return _zero_rows_from(g, num_received(handle, num_ep, axis_name)), None


_zero_grad_rows_from.defvjp(_zero_grad_rows_from_fwd, _zero_grad_rows_from_bwd)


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
    src_row: Optional[jax.Array]
    # [num_recv_rows, top_k] grouped-GEMM row of each received (token, slot) (none: rows, out of range)
    slot_row: Optional[jax.Array]
    # [num_recv_rows, top_k] routing weights of the received (token, slot) pairs
    slot_weights: Optional[jax.Array]
    # Primus-Turbo permute_preprocess row map (fused permute / unpermute path; the three above are None)
    row_id_map: Optional[jax.Array] = None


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


def recv_capacity(num_tokens, num_ep, rows, factor):
    """DeepEP receive-buffer rows: min(num_tokens * num_ep, rows) (no rank receives more tokens than pairs), or
    ceil(factor * num_tokens) with factor > 0; always more than num_tokens (DeepEP's requirement)."""
    cap = min(num_tokens * num_ep, rows if factor <= 0 else math.ceil(factor * num_tokens))
    return max(cap, num_tokens + 1)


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


def drop_tokens_over_capacity(topk_idx, capacity, num_ep, local_experts, axis_name):
    """Sender-side token capacity: each rank receives at most `capacity` tokens (DeepEP's receive buffer rows).

    A token is sent once to every rank holding one of its experts. Senders fill a rank's budget in rank order, and
    within a sender in token order; a token over the budget loses all its pairs to that rank. Deterministic.
    Returns the new top-k ids and whether any pair was dropped anywhere.
    """
    valid = topk_idx >= 0
    dest = jnp.where(valid, topk_idx // local_experts, num_ep)
    in_rank = jnp.sum(jax.nn.one_hot(dest, num_ep, dtype=jnp.int32), axis=1) > 0  # [tokens, ep]
    sent = jnp.sum(in_rank, axis=0, dtype=jnp.int32)  # tokens this rank sends to each destination
    all_sent = jax.lax.all_gather(sent, axis_name)  # [ep senders, ep destinations]
    me = jax.lax.axis_index(axis_name)
    before = jnp.sum(jnp.where(jnp.arange(num_ep)[:, None] < me, all_sent, 0), axis=0)
    allowed = jnp.clip(capacity - before, 0, sent)  # [ep]
    keep_tok = in_rank & (jnp.cumsum(in_rank, axis=0) - 1 < allowed[None, :])  # [tokens, ep]
    keep = valid & jnp.take_along_axis(keep_tok, jnp.minimum(dest, num_ep - 1), axis=1)
    dropped = jax.lax.pmax(jnp.any(in_rank & ~keep_tok), axis_name)
    return jnp.where(keep, topk_idx, -1), dropped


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

    if not _state["setup"]:
        raise RuntimeError(
            "use_turbo_deepep_dispatch: DeepEP was not set up (done by the config validation)."
        )
    check_ep_group(moe.mesh, moe._expert_parallelism_name)

    weights, selected_experts = moe.get_topk(
        logits, pre_bias_logits, rngs, input_ids, forced_routed_experts, per_expert_scale=per_expert_scale
    )
    if getattr(config, "expert_balance", False):
        # Benchmark routing of Megatron's moe_router_force_load_balancing (type "even"): token t -> experts
        # (t * top_k + k) % num_experts, weighted by the router's probabilities of those experts
        balanced = (jnp.arange(num_tokens)[:, None] * top_k + jnp.arange(top_k)[None, :]) % num_experts
        probs = jax.nn.softmax(logits.reshape(num_tokens, num_experts).astype(jnp.float32), axis=-1)
        weights = jnp.take_along_axis(probs, balanced, axis=-1).reshape(weights.shape).astype(weights.dtype)
        selected_experts = balanced.reshape(selected_experts.shape).astype(selected_experts.dtype)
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
    dropped = jnp.array(False)
    if rows < worst_rows:
        topk_idx, dropped = drop_over_capacity(
            topk_idx, rows, num_ep, local_experts, moe._expert_parallelism_name
        )
    # DeepEP receive buffer rows: a rank receives at most `rows` tokens (one per pair at least), or fewer with
    # turbo_deepep_recv_token_factor (tokens over it dropped before the dispatch)
    sized_recv = _sized_recv_api()
    recv_tokens = recv_capacity(
        num_tokens, num_ep, rows, getattr(config, "turbo_deepep_recv_token_factor", 0.0)
    )
    dispatch_kwargs = {}
    if sized_recv and recv_tokens < num_tokens * num_ep:
        dispatch_kwargs["num_worst_tokens"] = recv_tokens
        if recv_tokens < min(rows, num_tokens * num_ep):
            topk_idx, tokens_dropped = drop_tokens_over_capacity(
                topk_idx, recv_tokens, num_ep, local_experts, moe._expert_parallelism_name
            )
            dropped = dropped | tokens_dropped

    # fp8 dispatch: tokens travel as e4m3 with 1x128-block scales and arrive dequantized; gradients stay bf16
    dispatch = turbo_moe.moe_dispatch_fp8 if config.turbo_deepep_fp8_dispatch else turbo_moe.moe_dispatch
    recv_x, recv_idx, recv_weights, handle = dispatch(
        x_2d, topk_idx=topk_idx, topk_weights=topk_weights, num_experts=num_experts, **dispatch_kwargs
    )
    # remat_extra_saved_names: [deepep_dispatch] keeps these for the backward pass instead of re-running the dispatch
    recv_x, recv_idx, recv_weights, handle = checkpoint_name(
        (recv_x, recv_idx, recv_weights, handle), "deepep_dispatch"
    )
    # tokens this rank received; receive rows past it are padding
    num_recv = num_received(handle, num_ep, moe._expert_parallelism_name)
    num_recv_rows = recv_x.shape[0]
    if not sized_recv:
        # this Primus-Turbo leaves the receive rows past num_recv uninitialized; XLA can read them (NaN/Inf from
        # stale memory corrupted training), so zero them here, and their gradient in combine()
        recv_x = _zero_rows_from(recv_x, num_recv)
        recv_weights = _zero_rows_from(recv_weights, num_recv)
    recv_row_valid = jnp.arange(num_recv_rows) < num_recv
    # local expert of every received (token, slot); local_experts marks "not on this rank" and sorts last
    slot_expert = jnp.where(recv_row_valid[:, None] & (recv_idx >= 0), recv_idx, local_experts).reshape(-1)

    row_id_map = None
    if getattr(config, "turbo_deepep_fused_permute", True) and _fused_permute_api():
        # Primus-Turbo kernels: expert-sorted layout (first `rows` pairs kept, overflow flagged), gather of the
        # tokens and their weights; rows past the kept pairs are zero
        topk_local = jnp.where(slot_expert < local_experts, slot_expert, -1).reshape(num_recv_rows, top_k)
        row_id_map, group_sizes, cut = turbo_moe.permute_preprocess(
            topk_local.astype(jnp.int32), local_experts, rows
        )
        has_overflow = dropped | cut
        sorted_x, row_weights = turbo_moe.permute(recv_x, row_id_map, probs=recv_weights, capacity=rows)
        sorted_x = sorted_x.astype(moe.dtype)
        ends = jnp.cumsum(group_sizes)
        row_ids = jnp.arange(rows, dtype=jnp.int32)
        row_expert = jnp.where(row_ids < ends[-1], jnp.searchsorted(ends, row_ids, side="right"), 0).astype(
            jnp.int32
        )
        order = jnp.arange(rows, dtype=jnp.int32)  # unused on this path (only its shape is read)
        src_row = slot_row = None
        recv_weights = None
    else:
        group_sizes = jnp.sum(jax.nn.one_hot(slot_expert, local_experts, dtype=jnp.int32), axis=0)
        total = jnp.sum(group_sizes)
        # pairs dropped before the dispatch (capped buffers); the receiver-side cap below then never cuts
        has_overflow = dropped | (total > rows)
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
        _log(
            f"Using Primus-Turbo DeepEP dispatch/combine (EP={num_ep}, local experts={local_experts}, "
            f"receive rows={num_recv_rows}, grouped-GEMM rows={rows}, force_dropless={force_dropless}, "
            f"fused permute={row_id_map is not None})"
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
        row_id_map=row_id_map,
    )
    return sorted_x, routing, metadata


def zero_padding_rows(activations, routing):
    """Zero the grouped-GEMM buffer rows past the routed (token, expert) pairs; its transpose zeroes their gradient."""
    rows = jax.lax.broadcasted_iota(jnp.int32, (activations.shape[0], 1), 0)
    return jnp.where(rows < jnp.sum(routing.group_sizes), activations, jnp.zeros_like(activations))


def activation_epilogue(activations, routing, metadata):
    """The expert activations entering the down projection: padding rows zeroed and, on the fused-permute path,
    each row scaled by its routing weight (wo(w * h) = w * wo(h)). Weighting the ffn-wide activation instead of
    the emb-wide output keeps the weights' gradient and its saved operand at the narrower width; combine() then
    sums the rows unweighted."""
    activations = zero_padding_rows(activations, routing)
    if metadata.row_id_map is None:
        return activations
    weighted = activations.astype(jnp.float32) * routing.weights[:, None].astype(jnp.float32)
    return weighted.astype(activations.dtype)


def combine(moe, expert_output, routing, metadata, batch_size, sequence_length):
    """Sum each received token's routing-weighted grouped-GEMM rows and return them home with ``moe_combine``."""
    from primus_turbo.jax.lax.moe import moe_combine, unpermute

    if metadata.row_id_map is not None:
        # rows already weighted in activation_epilogue()
        per_token = unpermute(expert_output.astype(jnp.bfloat16), metadata.row_id_map)
    else:
        per_token = fan_in(
            expert_output,
            metadata.slot_weights,
            metadata.slot_row,
            metadata.src_row,
            routing.sorted_selected_experts,
        )
    if not _sized_recv_api():
        # cached dispatch (combine backward) of an older Primus-Turbo: zero the gradient rows past num_recv
        per_token = _zero_grad_rows_from(
            per_token, metadata.handle, moe._expert_parallelism_name, moe.get_expert_parallelism_size()
        )
    combined = moe_combine(per_token, metadata.handle)
    return combined.reshape(batch_size, sequence_length, -1).astype(moe.dtype)
