###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One rank of test_turbo_deepep.test_deepep_layer_matches_dense_reference (one GPU per process).

usage: deepep_layer_worker.py <rank> <num_ranks> <coordinator port> [fan|fused]; exits non-zero on a mismatch.
fan: turbo_deepep.fan_out / fan_in (XLA); fused: Primus-Turbo permute_preprocess / permute / unpermute.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

from primus.backends.maxtext.kernels import turbo_deepep


def _rel_err(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-30)


def _deepep_layer_worker(rank, num_ep, port, mode="fan"):
    """One of num_ep processes (one GPU each): the DeepEP MoE layer vs the dense reference on this rank's tokens."""
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P
    from primus_turbo.jax.lax.moe import moe_combine, moe_dispatch

    jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=num_ep, process_id=rank)
    tokens, hidden, num_experts, top_k = 256, 128, 32, 4
    local_experts = num_experts // num_ep
    mesh = Mesh(np.array(jax.devices()), ("expert",))
    turbo_deepep.setup(hidden, 64, num_ep)

    rng = np.random.default_rng(0)
    x = rng.standard_normal((num_ep * tokens, hidden), np.float32).astype(jnp.bfloat16)
    logits = rng.standard_normal((num_ep * tokens, num_experts), np.float32)
    probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    idx = np.argsort(-probs, -1)[:, :top_k].astype(np.int32)
    w = np.take_along_axis(probs, idx, -1).astype(np.float32)
    w_exp = (rng.standard_normal((num_experts, hidden, hidden), np.float32) / 12).astype(jnp.bfloat16)
    cot = rng.standard_normal(x.shape, np.float32)

    def sharded(a, spec):
        return jax.make_array_from_callback(a.shape, NamedSharding(mesh, spec), lambda i: a[i])

    def body(x, w, idx, w_exp):
        recv_x, recv_idx, recv_w, handle = moe_dispatch(
            x, topk_idx=idx, topk_weights=w, num_experts=num_experts
        )
        n_recv = handle[0][num_ep - 1, jax.lax.axis_index("expert")]
        valid = jnp.arange(recv_x.shape[0]) < n_recv
        slot_expert = jnp.where(valid[:, None] & (recv_idx >= 0), recv_idx, local_experts).reshape(-1)
        rows = recv_x.shape[0] * top_k
        if mode == "fused":
            from primus_turbo.jax.lax.moe import permute, permute_preprocess, unpermute

            topk_local = jnp.where(slot_expert < local_experts, slot_expert, -1).reshape(-1, top_k)
            row_id_map, group_sizes, _ = permute_preprocess(topk_local, local_experts, rows)
            xs, row_w = permute(recv_x, row_id_map, probs=recv_w, capacity=rows)
            ends = jnp.cumsum(group_sizes)
            expert = jnp.minimum(jnp.searchsorted(ends, jnp.arange(rows), side="right"), local_experts - 1)
            y = jnp.einsum("rh,rhd->rd", xs, w_exp[expert]).astype(jnp.bfloat16)
            return moe_combine(unpermute(y, row_id_map, permuted_probs=row_w), handle)
        order = jnp.argsort(slot_expert, stable=True)
        row_valid = jnp.arange(rows) < jnp.sum(slot_expert < local_experts)
        src_row = jnp.where(row_valid, order // top_k, recv_x.shape[0])
        slot_row = (
            jnp.full((rows,), rows, jnp.int32)
            .at[order]
            .set(jnp.where(row_valid, jnp.arange(rows, dtype=jnp.int32), rows))
            .reshape(-1, top_k)
        )
        xs = turbo_deepep.fan_out(recv_x, src_row, slot_row)
        expert = jnp.where(row_valid, slot_expert[order], 0)
        y = jnp.einsum("rh,rhd->rd", xs, w_exp[expert]).astype(jnp.bfloat16)
        return moe_combine(turbo_deepep.fan_in(y, recv_w, slot_row, src_row, order), handle)

    f = jax.shard_map(body, mesh=mesh, in_specs=(P("expert"),) * 4, out_specs=P("expert"), check_vma=False)
    args = [sharded(a, P("expert")) for a in (x, w, idx, w_exp)]
    g_cot = sharded(cot, P("expert"))

    def loss(x, w, idx, w_exp, cot):
        return jnp.sum(f(x, w, idx, w_exp).astype(jnp.float32) * cot)

    out = jax.jit(f)(*args)
    gx, gw = jax.jit(jax.grad(loss, argnums=(0, 1)))(*args, g_cot)

    def ref(x, w):
        y = jnp.einsum("th,ehd->ted", x.astype(jnp.float32), w_exp.astype(jnp.float32))
        return jnp.einsum("tkd,tk->td", jnp.take_along_axis(y, idx[:, :, None], axis=1), w)

    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        r_out = ref(x, w)
        rx, rw = jax.grad(lambda x, w: jnp.sum(ref(x, w) * cot), argnums=(0, 1))(x, w)
    mine = slice(rank * tokens, (rank + 1) * tokens)

    def local(a):
        return np.asarray(a.addressable_shards[0].data, np.float32)

    errs = [
        _rel_err(local(out), r_out[mine]),
        _rel_err(local(gx), rx[mine]),
        _rel_err(local(gw), rw[mine]),
    ]
    assert max(errs) < 2e-2, errs


if __name__ == "__main__":
    _deepep_layer_worker(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:5])
