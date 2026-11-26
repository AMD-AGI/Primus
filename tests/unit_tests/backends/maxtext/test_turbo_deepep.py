###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for the Primus-Turbo DeepEP helpers used by MaxText MoE expert parallelism.

The fan-out/fan-in VJPs and the sender-side capacity run on any JAX backend (CPU included). The DeepEP
round trip needs 8 local GPUs and a primus_turbo build with the JAX DeepEP bindings.
"""

import functools

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
np = pytest.importorskip("numpy")
pytest.importorskip("flax")

from primus.backends.maxtext.kernels import turbo_deepep  # noqa: E402


def _rel_err(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-30)


def _routing(key, num_recv_rows, num_recv, top_k, local_experts, rows):
    """A received DeepEP buffer: tokens past num_recv are unwritten (NaN), -1 = expert on another rank."""
    k1, k2, k3 = jax.random.split(key, 3)
    idx = jax.random.randint(k1, (num_recv_rows, top_k), -1, local_experts)
    weights = jax.random.uniform(k2, (num_recv_rows, top_k), jnp.float32).at[num_recv:].set(jnp.nan)
    valid = jnp.arange(num_recv_rows) < num_recv
    slot_expert = jnp.where(valid[:, None] & (idx >= 0), idx, local_experts).reshape(-1)
    num_valid = min(int(jnp.sum(slot_expert < local_experts)), rows)
    order = jnp.argsort(slot_expert, stable=True)[:rows]
    row_valid = jnp.arange(rows) < num_valid
    src_row = jnp.where(row_valid, order // top_k, num_recv_rows)
    slot_row = (
        jnp.full((num_recv_rows * top_k,), rows, jnp.int32)
        .at[order]
        .set(jnp.where(row_valid, jnp.arange(rows, dtype=jnp.int32), rows))
        .reshape(num_recv_rows, top_k)
    )
    recv_x = jax.random.normal(k3, (num_recv_rows, 32), jnp.float32).at[num_recv:].set(jnp.nan)
    return recv_x, weights, order, row_valid, src_row, slot_row


@pytest.mark.parametrize(
    "num_recv_rows,num_recv,top_k,local_experts,rows",
    [
        (64, 50, 6, 8, 64 * 6),  # worst-case buffer
        (64, 50, 6, 8, 96),  # capped buffer: pairs past it are dropped
        (64, 64, 2, 1, 64),  # one local expert (Mixtral on 8 GPUs)
        (32, 5, 8, 16, 32 * 8),  # few received tokens
    ],
)
def test_fan_out_fan_in_match_autodiff_of_scatter(num_recv_rows, num_recv, top_k, local_experts, rows):
    recv_x, weights, order, row_valid, src_row, slot_row = _routing(
        jax.random.key(num_recv_rows + rows), num_recv_rows, num_recv, top_k, local_experts, rows
    )
    w_expert = jax.random.normal(jax.random.key(7), (32, 32), jnp.float32) / 6
    tokens = (jnp.arange(num_recv_rows) < num_recv)[:, None]
    cot = jax.random.normal(jax.random.key(8), (num_recv_rows, 32), jnp.float32)

    def custom(x, w):
        y = jnp.tanh(turbo_deepep.fan_out(x, src_row, slot_row) @ w_expert)
        return turbo_deepep.fan_in(y, w, slot_row, src_row, order).astype(jnp.float32)

    def naive(x, w):
        y = jnp.tanh(jnp.where(row_valid[:, None], jnp.nan_to_num(x)[order // top_k], 0) @ w_expert)
        row_w = jnp.where(row_valid, jnp.nan_to_num(w).reshape(-1)[order], 0.0)
        dest = jnp.where(row_valid, order // top_k, num_recv_rows)
        return jnp.zeros((num_recv_rows, 32), jnp.float32).at[dest].add(y * row_w[:, None], mode="drop")

    out, ref = custom(recv_x, weights), naive(recv_x, weights)
    assert np.all(np.isfinite(np.asarray(jnp.where(tokens, out, 0))))
    assert _rel_err(jnp.where(tokens, out, 0), jnp.where(tokens, ref, 0)) < 1e-2

    def loss(fn):
        return lambda x, w: jnp.sum(jnp.where(tokens, fn(x, w), 0) * cot)

    gx, gw = jax.grad(loss(custom), argnums=(0, 1))(recv_x, weights)
    rx, rw = jax.grad(loss(naive), argnums=(0, 1))(recv_x, weights)
    assert _rel_err(jnp.where(tokens, gx, 0), jnp.where(tokens, rx, 0)) < 1e-2
    assert _rel_err(jnp.where(tokens, gw, 0), jnp.where(tokens, rw, 0)) < 1e-2


def _capacity_reference(idx, capacity, num_ep, local_experts):
    idx = np.array(idx)
    out, used = idx.copy(), np.zeros(num_ep, int)
    for sender in range(idx.shape[0]):
        for t in range(idx.shape[1]):
            for k in range(idx.shape[2]):
                if idx[sender, t, k] < 0:
                    continue
                dest = idx[sender, t, k] // local_experts
                if used[dest] < capacity:
                    used[dest] += 1
                else:
                    out[sender, t, k] = -1
    return out


@pytest.mark.parametrize(
    "local_experts,num_tokens,top_k,capacity",
    [(1, 64, 2, 128), (8, 128, 6, 700), (16, 64, 8, 200), (1, 64, 2, 10_000)],
)
def test_drop_over_capacity_matches_reference(local_experts, num_tokens, top_k, capacity):
    num_ep = 8
    num_experts = num_ep * local_experts
    logits = jax.random.normal(jax.random.key(capacity), (num_ep, num_tokens, num_experts))
    logits = logits - 2.0 * jnp.arange(num_experts) / num_experts  # skewed toward low expert ids
    idx = jax.lax.top_k(logits, top_k)[1].astype(jnp.int32)
    idx = jnp.where(jax.random.uniform(jax.random.key(1), idx.shape) < 0.05, -1, idx)
    kept, dropped = jax.vmap(
        lambda i: turbo_deepep.drop_over_capacity(i, capacity, num_ep, local_experts, "ep"), axis_name="ep"
    )(idx)
    ref = _capacity_reference(idx, capacity, num_ep, local_experts)
    np.testing.assert_array_equal(np.asarray(kept), ref)
    assert np.bincount(ref[ref >= 0] // local_experts, minlength=num_ep).max() <= capacity
    assert bool(dropped[0]) == bool((ref != np.asarray(idx)).any())


def test_buffer_rows():
    # factor x balanced (tokens x top_k), rounded up to 128, capped at the worst case
    assert turbo_deepep.buffer_rows(1000, 8, 64, 6, 1.25, False) == 7552
    assert turbo_deepep.buffer_rows(1000, 8, 64, 6, -1.0, False) == 1000 * 8 * 6
    assert turbo_deepep.buffer_rows(1000, 8, 64, 6, 1.25, True) == 1000 * 8 * 6
    assert turbo_deepep.buffer_rows(1000, 8, 8, 2, 10.0, False) == 1000 * 8 * 1


def _has_8_gpus_with_deepep():
    try:
        import primus_turbo.jax.lax.moe  # noqa: F401
    except ImportError:
        return False
    return jax.default_backend() == "gpu" and jax.local_device_count() == 8


@pytest.mark.skipif(not _has_8_gpus_with_deepep(), reason="needs 8 local GPUs and Primus-Turbo DeepEP")
def test_deepep_layer_matches_dense_reference():
    """dispatch -> fan_out -> per-expert matmul -> fan_in -> combine equals the dense MoE, forward and backward."""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P
    from primus_turbo.jax.lax.moe import moe_combine, moe_dispatch

    num_ep, tokens, hidden, num_experts, top_k = 8, 256, 128, 32, 4
    local_experts = num_experts // num_ep
    mesh = Mesh(np.array(jax.devices()), ("expert",))
    turbo_deepep.ensure_setup(mesh, "expert", hidden, 64)
    keys = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(keys[0], (num_ep * tokens, hidden), jnp.float32).astype(jnp.bfloat16)
    w, idx = jax.lax.top_k(
        jax.nn.softmax(jax.random.normal(keys[1], (num_ep * tokens, num_experts)), -1), top_k
    )
    idx = idx.astype(jnp.int32)
    w_exp = (jax.random.normal(keys[2], (num_experts, hidden, hidden), jnp.float32) / 12).astype(jnp.bfloat16)

    def body(x, w, idx, w_exp):
        recv_x, recv_idx, recv_w, handle = moe_dispatch(
            x, topk_idx=idx, topk_weights=w, num_experts=num_experts
        )
        n_recv = handle[0][num_ep - 1, jax.lax.axis_index("expert")]
        valid = jnp.arange(recv_x.shape[0]) < n_recv
        slot_expert = jnp.where(valid[:, None] & (recv_idx >= 0), recv_idx, local_experts).reshape(-1)
        rows = recv_x.shape[0] * top_k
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

    def ref(x, w, idx, w_exp):
        y = jnp.einsum("th,ehd->ted", x.astype(jnp.float32), w_exp.astype(jnp.float32))
        return jnp.einsum("tkd,tk->td", jnp.take_along_axis(y, idx[:, :, None], axis=1), w)

    cot = jax.random.normal(jax.random.key(3), x.shape, jnp.float32)
    loss = functools.partial(lambda fn, x, w: jnp.sum(fn(x, w, idx, w_exp).astype(jnp.float32) * cot))
    out = jax.jit(f)(x, w, idx, w_exp)
    assert _rel_err(out.astype(jnp.float32), ref(x, w, idx, w_exp)) < 2e-2
    gx, gw = jax.jit(jax.grad(functools.partial(loss, f), argnums=(0, 1)))(x, w)
    rx, rw = jax.grad(functools.partial(loss, ref), argnums=(0, 1))(x, w)
    assert _rel_err(gx.astype(jnp.float32), rx) < 2e-2
    assert _rel_err(gw, rw) < 2e-2


def test_ep_sync_is_identity_in_value_and_gradient():
    x = jax.random.normal(jax.random.key(0), (8, 16, 4), jnp.float32)
    cot = jax.random.normal(jax.random.key(1), x.shape, jnp.float32)
    f = jax.vmap(lambda v: turbo_deepep.ep_sync(v, "ep") * 3.0, axis_name="ep")
    np.testing.assert_array_equal(np.asarray(f(x)), np.asarray(x * 3.0))
    (gx,) = jax.vjp(f, x)[1](cot)
    np.testing.assert_array_equal(np.asarray(gx), np.asarray(cot * 3.0))
