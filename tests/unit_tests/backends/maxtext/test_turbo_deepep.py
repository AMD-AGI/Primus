###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Tests for the Primus-Turbo DeepEP helpers used by MaxText MoE expert parallelism.

The fan-out/fan-in VJPs and the sender-side capacity run on any JAX backend (CPU included). The DeepEP
round trip needs 8 GPUs and a primus_turbo build with the JAX DeepEP bindings; it runs 8 one-GPU processes.
"""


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


def _token_capacity_reference(idx, capacity, num_ep, local_experts):
    """Per destination rank, senders in rank order and their tokens in order take the budget; a token over it
    loses all its pairs to that rank."""
    idx = np.asarray(idx).copy()
    used = np.zeros(num_ep, np.int64)
    for s in range(idx.shape[0]):
        for t in range(idx.shape[1]):
            dests = {e // local_experts for e in idx[s, t] if e >= 0}
            for r in sorted(dests):
                if used[r] < capacity:
                    used[r] += 1
                else:
                    idx[s, t][(idx[s, t] >= 0) & (idx[s, t] // local_experts == r)] = -1
    return idx


@pytest.mark.parametrize(
    "local_experts,num_tokens,top_k,capacity",
    [(8, 128, 6, 300), (16, 64, 8, 100), (1, 64, 2, 90), (8, 128, 6, 10_000)],
)
def test_drop_tokens_over_capacity_matches_reference(local_experts, num_tokens, top_k, capacity):
    num_ep = 8
    num_experts = num_ep * local_experts
    logits = jax.random.normal(jax.random.key(capacity), (num_ep, num_tokens, num_experts))
    logits = logits - 2.0 * jnp.arange(num_experts) / num_experts  # skewed toward low expert ids
    idx = jax.lax.top_k(logits, top_k)[1].astype(jnp.int32)
    idx = jnp.where(jax.random.uniform(jax.random.key(2), idx.shape) < 0.05, -1, idx)
    kept, dropped = jax.vmap(
        lambda i: turbo_deepep.drop_tokens_over_capacity(i, capacity, num_ep, local_experts, "ep"),
        axis_name="ep",
    )(idx)
    ref = _token_capacity_reference(idx, capacity, num_ep, local_experts)
    np.testing.assert_array_equal(np.asarray(kept), ref)
    tokens_per_rank = np.zeros(num_ep, np.int64)
    for row in ref.reshape(-1, top_k):
        for r in {e // local_experts for e in row if e >= 0}:
            tokens_per_rank[r] += 1
    assert tokens_per_rank.max() <= capacity
    assert bool(dropped[0]) == bool((ref != np.asarray(idx)).any())


def test_recv_capacity():
    # min(tokens x EP, grouped-GEMM rows), or factor x tokens; always more than the tokens
    assert turbo_deepep.recv_capacity(1000, 8, 6000, 0.0) == 6000
    assert turbo_deepep.recv_capacity(1000, 8, 48000, 0.0) == 8000
    assert turbo_deepep.recv_capacity(1000, 8, 6000, 2.0) == 2000
    assert turbo_deepep.recv_capacity(1000, 8, 6000, 1.0) == 1001


def test_buffer_rows():
    # factor x balanced (tokens x top_k), rounded up to 128, capped at the worst case
    assert turbo_deepep.buffer_rows(1000, 8, 64, 6, 1.25, False) == 7552
    assert turbo_deepep.buffer_rows(1000, 8, 64, 6, -1.0, False) == 1000 * 8 * 6
    assert turbo_deepep.buffer_rows(1000, 8, 64, 6, 1.25, True) == 1000 * 8 * 6
    assert turbo_deepep.buffer_rows(1000, 8, 8, 2, 10.0, False) == 1000 * 8 * 1


def _num_gpus_with_deepep():
    """GPUs usable by the DeepEP worker processes (probed in a subprocess, so this process never touches them)."""
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("primus_turbo") is None:
        return 0
    probe = "import jax, primus_turbo.jax.lax.moe; print(jax.device_count() if jax.default_backend() == 'gpu' else 0)"
    try:
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300)
        return int(r.stdout.strip().splitlines()[-1])
    except Exception:
        return 0


@pytest.mark.skipif(_num_gpus_with_deepep() < 8, reason="needs 8 GPUs and Primus-Turbo DeepEP")
@pytest.mark.parametrize("mode", ["fan", "fused"])
def test_deepep_layer_matches_dense_reference(mode):
    """dispatch -> fan_out (or Turbo permute) -> per-expert matmul -> fan_in (or unpermute) -> combine equals the
    dense MoE, forward and backward.

    Runs DeepEP the way MaxText uses it: 8 processes with one GPU each.
    """
    if mode == "fused":
        from primus_turbo.jax.lax import moe as turbo_moe

        if not hasattr(turbo_moe, "permute_preprocess"):
            pytest.skip("Primus-Turbo without the JAX permute / unpermute kernels")
    import os
    import socket
    import subprocess
    import sys

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    here = os.path.dirname(os.path.abspath(__file__))
    worker = os.path.join(here, "deepep_layer_worker.py")
    root = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))  # Primus checkout, for `import primus`
    procs = []
    for rank in range(8):
        env = dict(os.environ, HIP_VISIBLE_DEVICES=str(rank), XLA_PYTHON_CLIENT_MEM_FRACTION="0.1")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
        env.pop("CUDA_VISIBLE_DEVICES", None)
        procs.append(
            subprocess.Popen(
                [sys.executable, worker, str(rank), "8", str(port), mode],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    outs = [p.communicate(timeout=600)[0] for p in procs]
    failed = [
        f"rank {rank}:\n{out[-4000:]}" for rank, (p, out) in enumerate(zip(procs, outs)) if p.returncode != 0
    ]
    if failed:
        pytest.fail("\n\n".join(failed), pytrace=False)
