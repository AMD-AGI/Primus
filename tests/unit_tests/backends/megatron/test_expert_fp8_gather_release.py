###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``expert_fp8_gather_release_u8``: the uint8 gather buffers hold no storage from the first
micro-batch's cache build to the next optimizer step, and the caches stay the option-off ones.
Same simulated expert data-parallel group as test_expert_fp8_gather_sequence (CPU)."""
import pytest
import torch

from .test_expert_fp8_gather_sequence import (  # noqa: F401  (sim is a fixture)
    LAYERS,
    N1,
    N2,
    RANKS,
    G,
    K,
    assert_caches,
    end_of_step,
    forced_gather,
    forward,
    optimizer_step,
    sim,
    threaded_forward,
)


def build(sim, release, **kw):
    world, ranks = sim(**kw)
    for rank in ranks:
        rank.impl.STATE.release_u8 = release
    return world, ranks


def u8_bytes(ranks):
    """Per rank, the storage bytes of every uint8 buffer, group by group."""
    return [
        [[p.u8.untyped_storage().nbytes() for p in g._primus_fp8_gather.plans] for g in r.groups]
        for r in ranks
    ]


def full(ranks):
    return [[[p.u8.numel() for p in g._primus_fp8_gather.plans] for g in r.groups] for r in ranks]


def empty(ranks):
    return [[[0 for _ in g._primus_fp8_gather.plans] for g in r.groups] for r in ranks]


def raw(used):
    return [
        [(l, role, w[0]._data.view(torch.uint8).clone(), w[0]._scale_inv.clone()) for l, role, w in per_rank]
        for per_rank in used
    ]


@pytest.mark.parametrize("chained", [True, False])
def test_released_between_cache_build_and_optimizer_step_with_the_option_off_caches(
    sim, monkeypatch, chained
):
    runs = {}
    for release in (False, True):
        world, ranks = build(sim, release, chained=chained)
        masters = optimizer_step(monkeypatch, ranks, 1)
        caches = []
        for step in range(2, 6):
            assert u8_bytes(ranks) == full(ranks)  # grown by the optimizer step, before its quantize
            world.gathered.clear()
            whole = [r.ext.whole_calls for r in ranks]
            used = forward(ranks, early=not chained)
            assert_caches(used, masters)
            caches.append(raw(used))
            assert [d for d, _ in world.gathered] == ["torch.uint8"] * LAYERS
            assert [r.ext.whole_calls for r in ranks] == whole
            want = empty(ranks) if release else full(ranks)
            assert u8_bytes(ranks) == want  # from the first micro-batch's cache build ...
            for _ in range(3):  # ... through the later micro-batches ...
                forward(ranks, first_microbatch=False)
                assert u8_bytes(ranks) == want
            end_of_step(ranks)
            assert u8_bytes(ranks) == want  # ... up to the optimizer step
            masters = optimizer_step(monkeypatch, ranks, step)
        runs[release] = caches
    on, off = runs[True], runs[False]
    for a, b in zip(on, off):  # the caches equal the option-off caches, byte for byte
        for ra, rb in zip(a, b):
            for (la, pa, da, sa), (lb, pb, db, sb) in zip(ra, rb):
                assert (la, pa) == (lb, pb) and torch.equal(da, db)
                assert torch.equal(sa.view(torch.int32), sb.view(torch.int32))


def test_a_chained_group_is_released_as_soon_as_its_layer_has_built_its_cache(sim, monkeypatch):
    world, ranks = build(sim, True, chained=True)
    optimizer_step(monkeypatch, ranks, 1)
    seen = []
    orig = ranks[0].ext.PrimusTurboGroupedLinear.prepare_weights

    def spy(self, *a, **k):
        out = orig(self, *a, **k)
        if self is ranks[0].layers[1]["fc2"]:
            seen.append(
                [g._primus_fp8_gather.plans[0].u8.untyped_storage().nbytes() for g in ranks[0].groups]
            )
        return out

    monkeypatch.setattr(ranks[0].ext.PrimusTurboGroupedLinear, "prepare_weights", spy)
    forward(ranks)
    n = G * (N1 + N2) * K
    assert seen == [[0, 0, n]]  # layers 0 and 1 done, layer 2 not yet built


def test_self_check_with_release(sim, monkeypatch):
    world, ranks = build(sim, True, check_steps=2)
    masters = optimizer_step(monkeypatch, ranks, 1)
    for step in (2, 3, 4):
        assert_caches(forward(ranks), masters)
        assert u8_bytes(ranks) == empty(ranks)
        end_of_step(ranks)
        masters = optimizer_step(monkeypatch, ranks, step)


def test_a_non_finite_step_releases_and_the_next_step_regrows(sim, monkeypatch):
    world, ranks = build(sim, True)
    optimizer_step(monkeypatch, ranks, 1)
    forward(ranks)
    end_of_step(ranks)
    n = G * (N1 + N2) * K
    masters = optimizer_step(monkeypatch, ranks, 2, plant=(1, n - 7, float("nan")))
    world.gathered.clear()
    assert_caches(forward(ranks), masters)
    assert [d for d, _ in world.gathered] == ["torch.bfloat16"] * LAYERS
    assert u8_bytes(ranks) == empty(ranks)  # the BFloat16 step does not hold them either
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 3)
    world.gathered.clear()
    assert_caches(forward(ranks), masters)
    assert [d for d, _ in world.gathered] == ["torch.uint8"] * LAYERS
    assert u8_bytes(ranks) == empty(ranks)


def test_forced_gathers_with_release(sim, monkeypatch):
    """A forced gather after the cache build, and one while the uint8 gather is pending: both
    leave complete BFloat16 weights, and the next step is 8-bit with the option-off caches."""
    world, ranks = build(sim, True, chained=False)
    masters = optimizer_step(monkeypatch, ranks, 1)
    for rank in ranks:
        rank.groups[0].start_param_sync()  # early uint8 gather in flight
    forced_gather(ranks)
    assert u8_bytes(ranks) == full(ranks)  # they stay until the next optimizer step (a rare path)
    for rank in ranks:
        for layer, master in zip(rank.layers, masters):
            assert torch.equal(layer["bucket"].param_data, master)
    assert_caches(forward(ranks), masters)
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 2)
    assert_caches(forward(ranks, early=True), masters)
    assert u8_bytes(ranks) == empty(ranks)
    forced_gather(ranks)  # checkpoint after the build
    for rank in ranks:
        for layer, master in zip(rank.layers, masters):
            assert torch.equal(layer["bucket"].param_data, master)
    end_of_step(ranks)
    masters = optimizer_step(monkeypatch, ranks, 3)
    world.gathered.clear()
    assert_caches(forward(ranks, early=True), masters)
    assert [d for d, _ in world.gathered] == ["torch.uint8"] * LAYERS


def test_a_second_gather_while_the_uint8_one_is_in_flight_frees_nothing(sim, monkeypatch):
    """A second, non-forced gather of a group whose uint8 gather is still in flight takes the
    BFloat16 branch: it must not free the buffers the collective writes (Megatron's own path
    then refuses the second gather)."""
    world, ranks = build(sim, True, chained=False)
    optimizer_step(monkeypatch, ranks, 1)
    for rank in ranks:
        rank.groups[0].start_param_sync()  # uint8 gather in flight
    for rank in ranks:
        with pytest.raises(AssertionError):
            rank.groups[0].start_param_sync()
    assert u8_bytes(ranks) == full(ranks)


def test_a_dropped_group_falls_back_with_release(sim, monkeypatch):
    world, ranks = build(sim, True)
    masters = optimizer_step(monkeypatch, ranks, 1)
    for rank in ranks:
        rank.ext.fp8_enabled = False
    n2 = G * N2 * K
    for per_rank in threaded_forward(ranks):
        for layer, role, w in per_rank:
            want = masters[layer][:n2] if role == "fc2" else masters[layer][n2:]
            assert torch.equal(w.detach().reshape(-1), want)
    assert all(r.impl.STATE.chunks == [] for r in ranks)


def test_one_micro_batch_with_release_allocates_nothing(sim, monkeypatch):
    world, ranks = build(sim, True)
    world.nmb.count = 1
    for step in (1, 2):
        optimizer_step(monkeypatch, ranks, step)
        forward(ranks)
        end_of_step(ranks)
    assert all(not r.impl.STATE.setup_done for r in ranks)
