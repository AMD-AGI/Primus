###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The 8-bit expert gather's step sequence on a simulated expert data-parallel group (CPU,
stand-ins for Megatron and Primus-Turbo; the module under test is loaded by path).

Four "ranks" live in one process, each with its own instance of the module under test, its own
BFloat16 bucket buffers (only its own shard is written by the optimizer: the other shards go
stale, as in training) and stand-ins for Megatron's bucket group, Primus's grouped linear and the
collectives (an all-gather that really moves the ranks' shards; a MAX all-reduce over threads).
What is checked is the sequence and the bookkeeping; the quantize is the CPU reference.
"""
import contextlib
import importlib.util
import os
import sys
import threading
import time
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.join(
    HERE,
    "..",
    "..",
    "..",
    "..",
    "primus",
    "backends",
    "megatron",
    "core",
    "distributed",
    "expert_fp8_gather.py",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


refquant = _load("_expert_fp8_refquant", os.path.join(HERE, "_expert_fp8_refquant.py"))
RANKS = 4
G, N1, N2, K = 4, 48, 24, 40  # fc1 [G, N1, K], fc2 [G, N2, K]; the bucket holds fc2 then fc1
LAYERS = 3
PADS = {"fc1": {"pad_align_last": 128}, "fc2": {"pad_align_last": 128, "pad_align_penultimate": 128}}
_tls = threading.local()


# ---- stand-ins for the collectives -------------------------------------------------------
class World:
    def __init__(self):
        self.calls = {}  # (group key, sequence number) -> {rank: (output, input)}
        self.barrier = threading.Barrier(RANKS)
        self.lock = threading.Lock()
        self.reduce = {}
        self.gathered = []  # (dtype, bytes) of every all-gather issued by rank 0


class ProcessGroup:
    def __init__(self, world, rank, key):
        self.world, self.rank, self.key, self.seq = world, rank, key, 0


class Handle:
    def __init__(self):
        self.ops = []

    def wait(self):
        for group, seq in self.ops:
            calls = group.world.calls[(group.key, seq)]
            deadline = time.time() + 10  # a real wait blocks until every rank has issued
            while len(calls) < RANKS and time.time() < deadline:
                time.sleep(0.001)
            assert len(calls) == RANKS, "a rank waits for a gather the others never issued"
            out, _ = calls[group.rank]
            shard = out.numel() // RANKS
            for r, (_, inp) in calls.items():
                if r != group.rank:
                    out[r * shard : (r + 1) * shard].copy_(inp)


def _stack():
    if not hasattr(_tls, "handles"):
        _tls.handles = []
    return _tls.handles


@contextlib.contextmanager
def coalescing_manager(group, async_ops=False):
    h = Handle()
    _stack().append(h)
    try:
        yield h
    finally:
        _stack().pop()
    if not async_ops:
        h.wait()


def all_gather(output, inp, group=None, async_op=False):
    with group.world.lock:
        group.world.calls.setdefault((group.key, group.seq), {})[group.rank] = (output, inp)
        if group.rank == 0:
            group.world.gathered.append((str(output.dtype), output.numel() * output.element_size()))
    _stack()[-1].ops.append((group, group.seq))
    group.seq += 1


def all_reduce(tensor, op=None, group=None):
    """A MAX all-reduce over the four ranks' threads. Each call of a rank is one round, keyed by
    the rank's own count of calls, so a rank that goes on to its next all-reduce never touches
    the round the others are still finishing."""
    w = group.world
    key = (group.key, getattr(group, "reduce_seq", 0))
    group.reduce_seq = key[1] + 1
    with w.lock:
        this_round = w.reduce.setdefault(key, {})
        this_round[group.rank] = tensor
    w.barrier.wait()  # every rank has put its tensor in
    with w.lock:
        if "max" not in this_round:
            this_round["max"] = torch.stack([this_round[r] for r in range(RANKS)]).amax(dim=0)
        result = this_round["max"]
    tensor.copy_(result)


def shard_buffer(buffer, size):
    n = buffer.numel() // size
    return [buffer[r * n : (r + 1) * n] for r in range(size)]


# ---- stand-ins for Megatron's bucket group and Primus's grouped linear --------------------
class Bucket:
    def __init__(self, params, data, index):
        self.params_list, self.param_data, self.param_to_index = params, data, index


def make_group_class():
    class Group:
        """Megatron's _ParamAndGradBucketGroup, the parts read."""

        def __init__(self, buckets, pg, rank):
            self.buckets = buckets
            self.intra_distributed_optimizer_instance_group = pg
            self.intra_distributed_optimizer_instance_size = RANKS
            self.intra_distributed_optimizer_instance_rank = rank
            self.cached_param_buffer_shard_list = [None] * len(buckets)
            self.param_gather_handle = None
            self.param_gather_dispatched = False
            self.next_param_gather_bucket_group = None
            self.posts = 0

        def start_param_sync(self, force_sync=False):
            if force_sync:
                if self.param_gather_handle is not None:
                    self.param_gather_handle.wait()
                    self.param_gather_handle = None
                    self._post_param_sync()
                    return
            else:
                assert self.param_gather_handle is None
            pg = self.intra_distributed_optimizer_instance_group
            with coalescing_manager(pg, async_ops=not force_sync) as cm:
                for i, b in enumerate(self.buckets):
                    all_gather(b.param_data, shard_buffer(b.param_data, RANKS)[pg.rank], group=pg)
            self.param_gather_handle = None if force_sync else cm
            if force_sync:
                self._post_param_sync()
            self.param_gather_dispatched = True

        def finish_param_sync(self, skip_next_bucket_dispatch=False):
            if not self.param_gather_dispatched:
                self.start_param_sync()
            if self.param_gather_handle is not None:
                self.param_gather_handle.wait()
                self.param_gather_handle = None
                nxt = self.next_param_gather_bucket_group
                if nxt is not None and not skip_next_bucket_dispatch and not nxt.param_gather_dispatched:
                    nxt.start_param_sync()
                self._post_param_sync()

        def _post_param_sync(self):
            self.posts += 1

    return Group


class QT:
    def __init__(self, data, scale_inv, **meta):
        self._data, self._scale_inv, self.meta = data, scale_inv, meta

    def transpose(self, a, b):
        return QT(self._data.transpose(a, b).contiguous(), self._scale_inv, **self.meta)


def make_ext():
    ext = types.ModuleType("primus.backends.megatron.core.extensions.primus_turbo")
    ext.fp8_enabled = True
    ext.whole_calls = 0

    class Gran:
        TENSORWISE = "tensorwise"

    class QuantConfig:
        def data(self):
            return types.SimpleNamespace(granularity=Gran.TENSORWISE, block_size=None)

    def _maybe_create_quantized_weight_buffers(weight, dest_dtype, quant_config, disable_t, weight_pad=None):
        ext.whole_calls += 1
        data, sinv = refquant.quantize_whole(
            weight.detach(), weight_pad.get("pad_align_last", 0), weight_pad.get("pad_align_penultimate", 0)
        )
        row = QT(data.view(dest_dtype), sinv)
        return row, (None if disable_t else row.transpose(-2, -1))

    class PrimusTurboGroupedLinear(torch.nn.Module):
        def __init__(self, weights, role):
            super().__init__()
            self.weights, self.role, self.is_first_microbatch = weights, role, False
            self.quantized_weight_buffer = self.quantized_weight_t_buffer = None

        def prepare_weights(self, x, turbo_op="grouped_gemm", weight_role="b"):
            first, self.is_first_microbatch = self.is_first_microbatch, False
            if not ext.fp8_enabled:
                return x, self.weights, None
            if first:
                self.quantized_weight_buffer, self.quantized_weight_t_buffer = (
                    ext._maybe_create_quantized_weight_buffers(
                        self.weights, torch.float8_e4m3fn, QuantConfig(), False, weight_pad=PADS[weight_role]
                    )
                )
            return x, (self.quantized_weight_buffer, self.quantized_weight_t_buffer), None

    ext.ScalingGranularity, ext.ScalingRecipe = Gran, (lambda: "recipe")
    ext.PrimusTurboQuantizedTensor = QT
    ext.PrimusTurboGroupedLinear = PrimusTurboGroupedLinear
    ext._maybe_create_quantized_weight_buffers = _maybe_create_quantized_weight_buffers
    return ext


class Rank:
    """One simulated rank: its module instance, buffers, groups, linears and optimizer."""

    def __init__(self, rank, world, check_steps, chained):
        self.rank, self.world = rank, world
        spec = importlib.util.spec_from_file_location("fp8g_rank%d" % rank, IMPL)
        self.impl = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.impl
        spec.loader.exec_module(self.impl)
        self.impl.quantize_with_partials = refquant.quantize_with_partials
        self.impl.STATE.reset(enabled=True, check_steps=check_steps)
        self.ext = make_ext()
        self.impl.get_ext = lambda: self.ext
        self.all_reduces = 0
        Group = make_group_class()
        Group.start_param_sync = self.impl.make_start_param_sync(Group.start_param_sync)
        Group._post_param_sync = self.impl.make_post_param_sync(Group._post_param_sync)
        self.ext.PrimusTurboGroupedLinear.prepare_weights = self.impl.make_prepare_weights(
            self.ext.PrimusTurboGroupedLinear.prepare_weights
        )
        self.ext._maybe_create_quantized_weight_buffers = self.impl.make_create_quantized_weight_buffers(
            self.ext._maybe_create_quantized_weight_buffers, self.ext
        )
        n2, n1 = G * N2 * K, G * N1 * K
        self.layers, buckets = [], []
        pg = ProcessGroup(world, rank, "expert")
        for layer in range(LAYERS):
            data = torch.zeros(n2 + n1, dtype=torch.bfloat16)
            fc2 = torch.nn.Parameter(data[:n2].view(G, N2, K))
            fc1 = torch.nn.Parameter(data[n2:].view(G, N1, K))
            bucket = Bucket([fc2, fc1], data, {fc2: (0, n2), fc1: (n2, n2 + n1)})
            buckets.append(bucket)
            self.layers.append(
                {
                    "bucket": bucket,
                    "fc1": self.ext.PrimusTurboGroupedLinear(fc1, "fc1"),
                    "fc2": self.ext.PrimusTurboGroupedLinear(fc2, "fc2"),
                }
            )
        if chained:  # first stage: a group a layer, linked from the first layer on
            self.groups = [Group([b], pg, rank) for b in buckets]
            for a, b in zip(self.groups, self.groups[1:]):
                a.next_param_gather_bucket_group = b
            for layer, g in zip(self.layers, self.groups):
                layer["group"] = g
        else:  # last stage: one group for all layers
            self.groups = [Group(buckets, pg, rank)]
            for layer in self.layers:
                layer["group"] = self.groups[0]
        root = torch.nn.Module()
        for i, layer in enumerate(self.layers):
            sub = torch.nn.Module()
            sub.linear_fc1, sub.linear_fc2 = layer["fc1"], layer["fc2"]
            root.add_module("layers_%d" % i, sub)
        buffers = object()
        chunk = types.SimpleNamespace(
            module=root, expert_parallel_bucket_groups=self.groups, expert_parallel_buffers=[buffers]
        )
        rank_self = self

        class Optimizer:
            is_stub_optimizer = False
            model_chunks = [chunk]

            def __init__(self, own):
                self.buffers = [buffers] if own else [object()]

            def step_with_ready_grads(self):  # the copy-back: this rank's shard only
                if not self.buffers[0] is buffers:
                    return True
                for layer, master in zip(rank_self.layers, rank_self.masters):
                    data = layer["bucket"].param_data
                    shard = data.numel() // RANKS
                    lo, hi = rank * shard, (rank + 1) * shard
                    data[lo:hi].copy_(master[lo:hi])
                return True

        Optimizer.step_with_ready_grads = self.impl.make_step_with_ready_grads(
            Optimizer.step_with_ready_grads
        )
        self.dense_optimizer, self.expert_optimizer = Optimizer(False), Optimizer(True)


@pytest.fixture
def sim(monkeypatch):
    def build(check_steps=0, chained=True):
        world = World()
        pgb = types.ModuleType("megatron.core.distributed.param_and_grad_buffer")
        pgb.dist_all_gather_func, pgb.shard_buffer = all_gather, shard_buffer
        nmb = types.ModuleType("megatron.core.num_microbatches_calculator")
        nmb.count = 8
        nmb.get_num_microbatches = lambda: nmb.count
        dist = types.ModuleType("megatron.core.distributed")
        dist.param_and_grad_buffer = pgb
        for name, mod in (
            ("megatron", types.ModuleType("megatron")),
            ("megatron.core", types.ModuleType("megatron.core")),
            ("megatron.core.distributed", dist),
            ("megatron.core.distributed.param_and_grad_buffer", pgb),
            ("megatron.core.num_microbatches_calculator", nmb),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        import torch.distributed.distributed_c10d as c10d

        monkeypatch.setattr(c10d, "_coalescing_manager", coalescing_manager)
        monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: _tls.rank)
        ranks = [Rank(r, world, check_steps, chained) for r in range(RANKS)]
        world.nmb = nmb
        return world, ranks

    return build


def in_threads(ranks, work):
    """Every rank at once, each in its own thread (a collective needs all of them)."""
    errors = []

    def run(rank):
        try:
            _tls.rank = rank.rank
            work(rank)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            rank.world.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors


def optimizer_step(monkeypatch, ranks, seed, plant=None):
    """All ranks step: dense optimizer, then the expert one (copy-back, then the new path's work).
    ``plant``: (layer, flat index, value) written into the new weights first."""
    g = torch.Generator().manual_seed(seed)
    masters = [(torch.randn(G * (N1 + N2) * K, generator=g) * 0.02).to(torch.bfloat16) for _ in range(LAYERS)]
    if plant is not None:
        masters[plant[0]][plant[1]] = plant[2]
    errors = []

    def run(rank):
        try:
            _tls.rank = rank.rank
            rank.masters = masters
            rank.dense_optimizer.step_with_ready_grads()
            rank.expert_optimizer.step_with_ready_grads()
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            rank.world.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
    if real:
        raise real[0]
    assert not errors, errors
    return masters


def forced_gather(ranks):
    """Every rank at once: hooks off, the synchronous gather of every expert bucket group."""
    errors = []

    def run(rank):
        try:
            for g in rank.groups:
                g.start_param_sync(force_sync=True)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=run, args=(r,)) for r in ranks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors


def forward(ranks, hooks=True, early=False, first_microbatch=True):
    """One forward of every rank, layer by layer; returns per rank the caches each layer used."""
    if early:
        for rank in ranks:
            rank.groups[0].start_param_sync()
    used = [[] for _ in ranks]
    for layer in range(LAYERS):
        if hooks:
            # every rank reaches the layer's hook; a wait returns once all ranks have issued
            # (one process here, so issue for all first: finish_param_sync would do the same)
            for rank in ranks:
                group = rank.layers[layer]["group"]
                if not group.param_gather_dispatched:
                    group.start_param_sync()
            for rank in ranks:
                rank.layers[layer]["group"].finish_param_sync()
        for rank in ranks:
            for role in ("fc1", "fc2"):
                lin = rank.layers[layer][role]
                lin.is_first_microbatch = first_microbatch
                _, w, _ = lin.prepare_weights(None, "grouped_mlp", role)
                used[rank.rank].append((layer, role, w))
    return used


def end_of_step(ranks):
    for rank in ranks:
        for g in rank.groups:
            g.param_gather_dispatched = False  # Megatron: finish_grad_sync


def expect(masters, layer, role):
    n2 = G * N2 * K
    w = masters[layer][:n2].view(G, N2, K) if role == "fc2" else masters[layer][n2:].view(G, N1, K)
    return refquant.quantize_whole(
        w, PADS[role].get("pad_align_last", 0), PADS[role].get("pad_align_penultimate", 0)
    )


def assert_caches(used, masters):
    for per_rank in used:
        for layer, role, (row, col) in per_rank:
            data, sinv = expect(masters, layer, role)
            assert torch.equal(row._data.view(torch.uint8), data), (layer, role)
            assert torch.equal(row._scale_inv.reshape(1).view(torch.int32), sinv.reshape(1).view(torch.int32))
            assert torch.equal(col._data.view(torch.uint8), data.transpose(-2, -1))


@pytest.mark.parametrize("chained", [True, False])
def test_steps_gather_uint8_and_build_the_default_cache(sim, monkeypatch, chained):
    world, ranks = sim(chained=chained)
    masters = optimizer_step(monkeypatch, ranks, 1)  # step 1 ends; hooks are off during step 1
    for step in range(2, 5):
        world.gathered.clear()
        whole_before = [r.ext.whole_calls for r in ranks]
        used = forward(ranks, early=not chained)  # the last stage's early gather issues first
        assert_caches(used, masters)  # the cache equals the default one, on every rank
        assert [d for d, _ in world.gathered] == ["torch.uint8"] * LAYERS  # only 8-bit gathers
        assert sum(b for _, b in world.gathered) == LAYERS * G * (N1 + N2) * K  # half the BFloat16 bytes
        assert [r.ext.whole_calls for r in ranks] == whole_before  # the whole-tensor quantize never ran
        forward(ranks, first_microbatch=False)  # later micro-batches reuse the cache
        end_of_step(ranks)
        masters = optimizer_step(monkeypatch, ranks, step)
    n = G * (N1 + N2) * K
    stale = ranks[0].layers[0]["bucket"].param_data
    assert torch.equal(stale[: n // RANKS], masters[0][: n // RANKS])  # own shard: current
    assert not torch.equal(stale[n // RANKS :], masters[0][n // RANKS :])  # the rest: never gathered


@pytest.mark.parametrize("check_steps", [1, 3])
def test_self_check_compares_exactly_its_number_of_gathers(sim, monkeypatch, check_steps):
    """check N compares N steps' gathers, counted from the first 8-bit one (step 2: the first
    optimizer step's result), not N - 1."""
    world, ranks = sim(check_steps=check_steps)
    masters = optimizer_step(monkeypatch, ranks, 1)
    for step in (2, 3, 4, 5):
        world.gathered.clear()
        before = [r.ext.whole_calls for r in ranks]
        used = forward(ranks)
        assert_caches(used, masters)
        checking = step <= 1 + check_steps
        kinds = sorted(set(d for d, _ in world.gathered))
        assert kinds == (["torch.bfloat16", "torch.uint8"] if checking else ["torch.uint8"])
        # while checking, the whole-tensor quantize runs beside every placement and is compared with it
        assert [r.ext.whole_calls - b for r, b in zip(ranks, before)] == [
            2 * LAYERS if checking else 0
        ] * RANKS
        end_of_step(ranks)
        masters = optimizer_step(monkeypatch, ranks, step)


def test_a_bfloat16_step_inside_the_window_uses_up_none_of_it(sim, monkeypatch):
    """check 2: the 8-bit gather of step 2 is compared; step 3 takes the BFloat16 gather (a
    non-finite weight) and has nothing to compare; step 4's 8-bit gather is the second one
    compared; step 5's is not. The window counts 8-bit steps, not steps."""
    world, ranks = sim(check_steps=2)
    n = G * (N1 + N2) * K
    masters = optimizer_step(monkeypatch, ranks, 1)
    seen = []
    for step in (2, 3, 4, 5):
        world.gathered.clear()
        before = [r.ext.whole_calls for r in ranks]
        assert_caches(forward(ranks), masters)
        kinds = sorted(set(d for d, _ in world.gathered))
        whole = sorted(set(r.ext.whole_calls - b for r, b in zip(ranks, before)))
        seen.append((step, kinds, whole))
        end_of_step(ranks)
        masters = optimizer_step(
            monkeypatch, ranks, step, plant=(1, n - 7, float("nan")) if step == 2 else None
        )
    both, u8, bf16 = ["torch.bfloat16", "torch.uint8"], ["torch.uint8"], ["torch.bfloat16"]
    assert seen == [
        (2, both, [2 * LAYERS]),  # 8-bit, compared with the whole-tensor quantize: the first of two
        (3, bf16, [2 * LAYERS]),  # the fall-back step: the whole-tensor quantize builds the cache
        (4, both, [2 * LAYERS]),  # 8-bit again, compared: the second of two
        (5, u8, [0]),  # 8-bit, the window is used up
    ]
    assert all(r.impl.STATE.u8_steps_checked == 2 for r in ranks)


def test_self_check_fails_on_a_planted_byte(sim, monkeypatch):
    world, ranks = sim(check_steps=8)
    optimizer_step(monkeypatch, ranks, 1)
    plan = ranks[2].groups[1]._primus_fp8_gather.plans[0]
    plan.u8_shard[11] ^= 1  # one byte of rank 2's shard of layer 1
    with pytest.raises(RuntimeError) as err:
        forward(ranks)
    msg = str(err.value)
    assert "MISMATCH" in msg and "layers_1." in msg and "what=data" in msg
    assert "first_differing_byte=" in msg and "rank=0" in msg  # rank 0 is the first to read layer 1's cache


def test_forced_gather_restores_bfloat16_and_the_whole_tensor_quantize(sim, monkeypatch):
    world, ranks = sim()
    optimizer_step(monkeypatch, ranks, 1)
    forward(ranks)
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 2)
    forced_gather(ranks)  # checkpoint / evaluation: hooks off, forced gather
    for rank in ranks:
        for layer, master in zip(rank.layers, masters):
            assert torch.equal(layer["bucket"].param_data, master)  # the whole buffer is current
    before = [r.ext.whole_calls for r in ranks]
    world.gathered.clear()
    used = forward(ranks)  # next forward: no gather, the whole-tensor quantize
    assert_caches(used, masters)
    assert world.gathered == []
    assert [r.ext.whole_calls - b for r, b in zip(ranks, before)] == [2 * LAYERS] * RANKS
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 3)  # and the 8-bit path resumes
    world.gathered.clear()
    assert_caches(forward(ranks), masters)
    assert [d for d, _ in world.gathered] == ["torch.uint8"] * LAYERS


def test_forced_gather_while_the_uint8_gather_is_pending(sim, monkeypatch):
    world, ranks = sim(chained=False)
    masters = optimizer_step(monkeypatch, ranks, 1)
    for rank in ranks:
        rank.groups[0].start_param_sync()  # the early gather is in flight
    forced_gather(ranks)
    for rank in ranks:
        for layer, master in zip(rank.layers, masters):
            assert torch.equal(layer["bucket"].param_data, master)
    before = [r.ext.whole_calls for r in ranks]
    assert_caches(forward(ranks), masters)
    assert [r.ext.whole_calls - b for r, b in zip(ranks, before)] == [2 * LAYERS] * RANKS


def test_first_step_and_one_micro_batch_take_the_default_path(sim, monkeypatch):
    world, ranks = sim()
    for rank in ranks:  # before any optimizer step: initial weights
        for layer in rank.layers:
            layer["bucket"].param_data.fill_(0.01)
    forward(ranks, hooks=False)
    assert all(r.ext.whole_calls == 2 * LAYERS for r in ranks) and world.gathered == []
    masters = optimizer_step(monkeypatch, ranks, 1)
    world.nmb.count = 1  # one micro-batch: the direct path reads BFloat16
    world.gathered.clear()
    forward(ranks)
    assert [d for d, _ in world.gathered] == ["torch.bfloat16"] * LAYERS
    for rank in ranks:
        assert torch.equal(rank.layers[0]["bucket"].param_data, masters[0])


def threaded_forward(ranks):
    """One forward of every rank, each in its own thread, layer by layer as the hooks run it."""
    used = [[] for _ in ranks]

    def work(rank):
        for layer in range(LAYERS):
            rank.layers[layer]["group"].finish_param_sync()
            for role in ("fc1", "fc2"):
                lin = rank.layers[layer][role]
                lin.is_first_microbatch = True
                _, w, _ = lin.prepare_weights(None, "grouped_mlp", role)
                used[rank.rank].append((layer, role, w))

    in_threads(ranks, work)
    return used


@pytest.mark.parametrize("chained", [True, False])
def test_a_layer_outside_the_fp8_path_falls_back_to_bfloat16_for_good(sim, monkeypatch, chained):
    """A covered layer that does not build its cache from the gathered bytes (a per-layer
    BFloat16 override) reads the BFloat16 weights: its bucket group is gathered in BFloat16 at
    once, on every rank, and stays on that gather; training goes on with complete weights."""
    world, ranks = sim(chained=chained)
    masters = optimizer_step(monkeypatch, ranks, 1)
    for rank in ranks:
        rank.ext.fp8_enabled = False  # every expert layer runs outside the FP8 path
    world.gathered.clear()
    used = threaded_forward(ranks)
    n2 = G * N2 * K
    for per_rank in used:
        for layer, role, w in per_rank:  # the layer got the BFloat16 parameter, complete
            want = masters[layer][:n2] if role == "fc2" else masters[layer][n2:]
            assert torch.equal(w.detach().reshape(-1), want), (layer, role)
    for rank in ranks:
        assert rank.impl.STATE.by_module == {} and rank.impl.STATE.chunks == []
        assert rank.impl.STATE.fallback_groups == len(rank.groups)
        assert all("_primus_fp8_gather" not in g.__dict__ for g in rank.groups)
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 2)  # no chunk is left: no all-reduce, no quantize
    world.gathered.clear()
    used = threaded_forward(ranks)
    assert set(d for d, _ in world.gathered) == {"torch.bfloat16"}  # the BFloat16 gather from now on
    for per_rank in used:
        for layer, role, w in per_rank:
            want = masters[layer][:n2] if role == "fc2" else masters[layer][n2:]
            assert torch.equal(w.detach().reshape(-1), want), (layer, role)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_weight_sends_that_step_to_the_bfloat16_gather(sim, monkeypatch, value):
    """One rank's shard holds a NaN or an infinity after an optimizer step: every rank of the
    group gathers BFloat16 for that step and builds the cache with the whole-tensor quantize,
    as with the option off; the next finite step is 8-bit again."""
    world, ranks = sim()
    optimizer_step(monkeypatch, ranks, 1)
    assert_caches(forward(ranks), ranks[0].masters)
    end_of_step(ranks)
    n = G * (N1 + N2) * K
    masters = optimizer_step(monkeypatch, ranks, 2, plant=(1, n - 7, value))  # in the last rank's shard
    before = [r.ext.whole_calls for r in ranks]
    world.gathered.clear()
    used = forward(ranks)
    assert [d for d, _ in world.gathered] == ["torch.bfloat16"] * LAYERS  # every layer of the chunk
    assert [r.ext.whole_calls - b for r, b in zip(ranks, before)] == [2 * LAYERS] * RANKS
    assert_caches(used, masters)  # the whole-tensor quantize's own result, non-finite or not
    for rank in ranks:
        assert torch.equal(
            rank.layers[1]["bucket"].param_data.view(torch.int16), masters[1].view(torch.int16)
        )
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 3)
    world.gathered.clear()
    assert_caches(forward(ranks), masters)
    assert [d for d, _ in world.gathered] == ["torch.uint8"] * LAYERS


def test_one_micro_batch_a_step_does_no_work_after_the_optimizer_step(sim, monkeypatch):
    """With one micro-batch the gather stays BFloat16, so nothing is prepared for an 8-bit one:
    no set-up, no buffers, no all-reduce, no quantize."""
    world, ranks = sim()
    world.nmb.count = 1
    reduces = []
    real = torch.distributed.all_reduce
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda *a, **k: (reduces.append(1), real(*a, **k))[1]
    )
    quantizes = []
    for rank in ranks:
        rank.impl.quantize_with_partials = lambda *a, **k: quantizes.append(1)
    for step in (1, 2):
        masters = optimizer_step(monkeypatch, ranks, step)
        world.gathered.clear()
        forward(ranks)
        assert [d for d, _ in world.gathered] == ["torch.bfloat16"] * LAYERS
        end_of_step(ranks)
    assert reduces == [] and quantizes == []
    for rank in ranks:
        assert not rank.impl.STATE.setup_done and rank.impl.STATE.chunks == [] and rank.impl.STATE.step == 3
        assert all("_primus_fp8_gather" not in g.__dict__ for g in rank.groups)
        assert torch.equal(rank.layers[0]["bucket"].param_data, masters[0])


def test_a_group_some_ranks_cannot_cover_is_refused_by_all(sim, monkeypatch):
    """Whether a bucket group gathers in 8 bits is agreed over the expert data-parallel group at
    set-up: one rank that cannot (here: a bucket that is not BFloat16) keeps it on the BFloat16
    gather on every rank, so no rank waits for a gather the others never issue."""
    world, ranks = sim()
    odd = ranks[2].layers[1]["bucket"]
    odd.param_data = odd.param_data.to(torch.float32)  # rank 2 alone cannot cover layer 1's group
    optimizer_step(monkeypatch, ranks, 1)
    for rank in ranks:
        assert rank.impl.STATE.fallback_groups == 1 and len(rank.impl.STATE.by_module) == 2 * (LAYERS - 1)
        assert "_primus_fp8_gather" not in rank.groups[1].__dict__
        assert all("_primus_fp8_gather" in rank.groups[i].__dict__ for i in (0, 2))


def test_nothing_covered_is_refused_at_set_up(sim, monkeypatch):
    """The option on a model none of whose expert bucket groups qualifies is an error at the
    first optimizer step, not a silent no-op."""
    world, ranks = sim()
    for rank in ranks:
        for layer in rank.layers:
            layer["bucket"].param_data = layer["bucket"].param_data.to(torch.float32)
    with pytest.raises(
        RuntimeError, match=r"none of this rank's 3 expert bucket group\(s\) can gather in 8 bits"
    ):
        optimizer_step(monkeypatch, ranks, 1)


def test_switched_off_the_wrappers_pass_through(sim, monkeypatch):
    """STATE.enabled is the off switch (a later training of the same process with the option
    off): the wrappers stay installed and do nothing."""
    world, ranks = sim()
    optimizer_step(monkeypatch, ranks, 1)
    assert_caches(forward(ranks), ranks[0].masters)
    end_of_step(ranks)
    for rank in ranks:
        rank.impl.STATE.reset(enabled=False)
    masters = optimizer_step(monkeypatch, ranks, 2)
    before = [r.ext.whole_calls for r in ranks]
    world.gathered.clear()
    assert_caches(forward(ranks), masters)
    assert [d for d, _ in world.gathered] == ["torch.bfloat16"] * LAYERS
    assert [r.ext.whole_calls - b for r, b in zip(ranks, before)] == [2 * LAYERS] * RANKS
    assert all(r.impl.STATE.step == 1 and r.impl.STATE.by_module == {} for r in ranks)


def test_only_the_expert_optimizer_triggers_the_quantize(sim, monkeypatch):
    world, ranks = sim()
    optimizer_step(monkeypatch, ranks, 1)
    assert all(r.impl.STATE.step == 2 for r in ranks)  # one count a training step, not two
    assert all(r.impl.STATE.owner == id(r.expert_optimizer) for r in ranks)


def test_one_value_is_asked_of_the_device_a_step(sim, monkeypatch):
    """The host reads the reduced non-finite flag once a step and chunk, when it dispatches the
    step's first expert gather, and nothing else: Tensor.item / bool / float / int / tolist are
    refused while two steps run, and the flag's reads are counted."""
    world, ranks = sim()
    masters = optimizer_step(monkeypatch, ranks, 1)
    item = torch.Tensor.item
    reads = {r.rank: 0 for r in ranks}

    def counted(rank):
        def read_flag(flag):
            reads[rank] += 1
            assert flag.dim() == 0
            return item(flag) > 0

        return read_flag

    for rank in ranks:
        rank.impl.read_flag = counted(rank.rank)

    def refuse(*a, **k):
        raise AssertionError("a value was asked of the device inside a step")

    for name in ("item", "__bool__", "tolist", "__float__", "__int__"):
        monkeypatch.setattr(torch.Tensor, name, refuse)
    used = []
    for step in (2, 3):
        used.append((forward(ranks), masters))
        end_of_step(ranks)
        masters = optimizer_step(monkeypatch, ranks, step)
    monkeypatch.undo()
    assert reads == {r.rank: 2 for r in ranks}  # one read a rank and step, for LAYERS dispatches
    for caches, their_masters in used:
        assert_caches(caches, their_masters)  # and the caches were the whole-tensor quantize's
