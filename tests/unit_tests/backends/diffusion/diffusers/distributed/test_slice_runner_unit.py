###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The slice runner without a pipeline: the ``primus_diffusion_pp.virtual`` section (validation, the stubs that refuse), torch's
action lists for the layouts the slice plays, the synthetic neighbours, the recording file, and one slice on a world of one process
(gloo, default group)."""

import socket

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_runner as sr,
)

BASE = dict(pp=4, V=2, rank=1, microbatches=8)


def _cfg(**kw):
    return sr.SliceConfig.from_mapping(dict(BASE, **kw))


# ------------------------------------------------------------------------------------------------ the YAML section


def test_the_section_is_declared_and_read_from_the_options():
    options.load({"primus_diffusion_pp": {"virtual": dict(BASE, schedule="zbv", neighbours="synthetic")}})
    assert "primus_diffusion_pp.virtual" not in options.undeclared() and options.undeclared() == []
    cfg = sr.SliceConfig.from_options()
    assert (cfg.pp, cfg.V, cfg.rank, cfg.schedule, cfg.microbatches) == (4, 2, 1, "zbv", 8)
    assert (cfg.neighbours, cfg.timing, cfg.dp_replicas) == ("synthetic", "free", 1)
    assert cfg.stage_ids() == [1, 6] and cfg.n_stages == 8
    options.load({})
    assert sr.SliceConfig.from_options() is None


def test_interleaved_places_chunk_c_at_stage_c_times_pp_plus_rank():
    assert _cfg(rank=3).stage_ids() == [3, 7]


@pytest.mark.parametrize(
    "bad,match",
    [
        (dict(pp=1), "pp must be >= 2"),
        (dict(rank=4), r"rank must be in \[0, pp 4\)"),
        (dict(V=0), "V must be >= 1"),
        (dict(microbatches=0), "microbatches must be >= 1"),
        (dict(pp=True), "pp must be an integer"),
        (dict(schedule="gpipe"), "schedule must be one of"),
        (dict(schedule="zbv", V=3), "exactly 2 chunks"),
        (dict(neighbours="peer"), "neighbours must be one of"),
        (dict(neighbours={"mode": "synthetic", "path": "x"}), "only for mode replay"),
        (dict(neighbours={"mode": "replay", "path": "x", "extra": 1}), "takes mode and path"),
        (dict(timing="sim"), "timing must be one of"),
        (dict(dp_replicas=0), "dp_replicas must be >= 1"),
        (dict(dp_replicas="2"), "dp_replicas must be an integer"),
        (dict(colour="red"), "unknown keys"),
    ],
)
def test_the_section_refuses_a_bad_value_with_the_key_in_the_message(bad, match):
    with pytest.raises(ValueError, match=match):
        _cfg(**bad)


def test_the_required_keys_are_named():
    with pytest.raises(ValueError, match=r"needs \['rank', 'microbatches'\]"):
        sr.SliceConfig.from_mapping(dict(pp=4, V=2))
    with pytest.raises(ValueError, match="must be a mapping"):
        sr.SliceConfig.from_mapping("synthetic")


def test_dp_replicas_is_accepted_and_validated_only():
    assert _cfg(dp_replicas=4).dp_replicas == 4


# ------------------------------------------------------------------------------------------------ stubs that refuse


def test_traffic_neighbours_refuse_as_a_gpu_step():
    with pytest.raises(NotImplementedError, match="GPU step"):
        sr.TrafficNeighbours()


def test_timing_replay_refuses_for_now():
    cfg = _cfg(timing="replay")
    with pytest.raises(NotImplementedError, match="timing: replay"):
        sr.SliceRunner(cfg, torch.nn.Module())


def test_neighbours_traffic_refuses_at_the_runner():
    with pytest.raises(NotImplementedError, match="GPU step"):
        sr.SliceRunner(_cfg(neighbours="traffic"), torch.nn.Module())


# ------------------------------------------------------------------------------------------------ torch's action lists


@pytest.mark.parametrize(
    "schedule,types", [("interleaved", {"F": 16, "B": 16}), ("zbv", {"F": 16, "I": 16, "W": 16})]
)
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_every_stage_of_the_rank_runs_every_micro_batch_once_per_action_type(schedule, types, rank):
    cfg = sr.SliceConfig.from_mapping(dict(BASE, rank=rank, schedule=schedule))
    order = sr.torch_pipeline_order(schedule, 4, 2, 8, rank)
    for kind, count in types.items():
        assert sum(1 for k, _, _ in order if k == kind) == count
    for stage in cfg.stage_ids():
        for kind in types:
            assert sorted(m for k, s, m in order if k == kind and s == stage) == list(range(8)), (kind, stage)
    assert {s for _, s, _ in order} == set(cfg.stage_ids())
    # a forward comes before the backward of its micro-batch, and an I before its W
    pos = {a: i for i, a in enumerate(order)}
    for kind_b in ("B", "I"):
        for (k, s, m), i in pos.items():
            if k == kind_b:
                assert pos[("F", s, m)] < i
    for (k, s, m), i in pos.items():
        if k == "W":
            assert pos[("I", s, m)] < i


@pytest.mark.parametrize("micro", [2, 4])
def test_zbv_runs_fewer_micro_batches_than_the_pipeline_is_deep(micro):
    order = sr.torch_pipeline_order("zbv", 4, 2, micro, 0)
    assert {m for _, _, m in order} == set(range(micro)) and len(order) == 3 * 2 * micro


def test_interleaved_refuses_micro_batches_that_do_not_fill_its_rounds():
    with pytest.raises(ValueError, match="multiple of its rounds"):
        sr.torch_pipeline_order("interleaved", 4, 2, 9, 0)


# ------------------------------------------------------------------------------------------------ neighbours and the recording


def test_synthetic_neighbours_are_seeded_exact_shape_and_dtype_and_device_independent():
    meta = (((1, 5, 8), torch.float32), ((1, 8), torch.bfloat16), ((2,), torch.long))
    a, b = sr.SyntheticNeighbours(meta, 3), sr.SyntheticNeighbours(meta, 3)
    x, y = a.recv_forward(2, 5), b.recv_forward(2, 5)
    assert [(tuple(t.shape), t.dtype) for t in x] == [(s, d) for s, d in meta]
    assert all(torch.equal(p, q) for p, q in zip(x, y))
    assert not torch.equal(x[0], a.recv_forward(2, 6)[0]) and not torch.equal(x[0], a.recv_forward(3, 5)[0])
    assert not torch.equal(x[0], a.recv_backward(2, 5)[0])  # forward and backward draws differ
    assert not torch.equal(x[0], sr.SyntheticNeighbours(meta, 4).recv_forward(2, 5)[0])
    assert int(x[2].abs().sum()) == 0  # a non-floating tensor is zeros


def test_a_recording_round_trips_through_a_file_and_refuses_mixed_signatures(tmp_path):
    rec = sr.Recording(4, 2, 1, "zbv", 8)
    rec.forward[(1, 0)] = (torch.randn(2, 3), torch.randn(4))
    rec.backward[(1, 0)] = (torch.randn(2, 3), torch.randn(4))
    path = str(tmp_path / "r.pt")
    rec.save(path)
    back = sr.Recording.load(path)
    assert back.forward.keys() == rec.forward.keys() and back.carry_meta() == rec.carry_meta()
    assert all(torch.equal(a, b) for a, b in zip(back.forward[(1, 0)], rec.forward[(1, 0)]))
    rec.forward[(5, 0)] = (torch.randn(2, 4),)
    with pytest.raises(ValueError, match="different carry signatures"):
        rec.carry_meta()


def test_replay_names_what_is_missing():
    rec = sr.Recording(4, 2, 1, "zbv", 8)
    with pytest.raises(KeyError, match="no forward tensors for stage 5, micro-batch 3"):
        sr.ReplayNeighbours(rec).recv_forward(5, 3)


def test_a_recording_of_another_layout_is_refused():
    rec = sr.Recording(4, 2, 2, "interleaved", 8)  # rank 2's recording for a slice of rank 1
    cfg = _cfg(neighbours={"mode": "replay", "path": "unused"})
    with pytest.raises(ValueError, match="recording is of"):
        sr.SliceRunner(cfg, torch.nn.Module(), recording=rec)


# ------------------------------------------------------------------------------------------------ a slice on a world of one process


@pytest.fixture
def world_of_one():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        from primus.backends.diffusion.diffusers import components

        components.load_all()
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("schedule", ["interleaved", "zbv"])
def test_a_synthetic_slice_of_a_middle_rank_runs_on_a_world_of_one(world_of_one, schedule):
    """Virtual rank 2 of PP4 x V2 (no stage 0, no recording: the carry signature comes from a meta model), neighbours made up: it runs
    torch's action list, fills every parameter's gradient, is deterministic per seed, and a different seed moves the gradients.
    """
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="wan", schedule=schedule, M=8)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=2, schedule=schedule, microbatches=8))
    meta = sw._carry_meta(spec)

    def run(seed):
        out, _ = sw._slice(spec, cfg, None, seed=seed, carry_meta=meta)
        return out

    a, b, c = run(1), run(1), run(2)
    assert list(a["result"].trace) == sr.torch_pipeline_order(schedule, 4, 2, 8, 2)
    assert len(a["result"].times) == len(a["result"].trace) and all(t >= 0 for _, t in a["result"].times)
    assert a["result"].losses == {}  # rank 2 does not own the last stage
    assert a["grads"] and all(torch.isfinite(g).all() for g in a["grads"].values())
    assert all(torch.equal(g, b["grads"][n]) for n, g in a["grads"].items())
    assert any(not torch.equal(g, c["grads"][n]) for n, g in a["grads"].items())
