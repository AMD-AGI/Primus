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


def test_dp_replicas_is_validated_by_the_section_and_refused_by_the_runner():
    assert _cfg(dp_replicas=4).dp_replicas == 4
    with pytest.raises(NotImplementedError, match="dp_replicas: 4"):
        sr.SliceRunner(_cfg(dp_replicas=4), torch.nn.Module())


def test_cp_is_a_validated_key_with_default_one():
    assert _cfg().cp == 1 and _cfg(cp=4).cp == 4
    with pytest.raises(ValueError, match="cp must be >= 1"):
        _cfg(cp=0)


def test_the_trainer_setup_refuses_the_virtual_section_until_a_trainer_reads_it():
    from primus.backends.diffusion.diffusers.distributed.pp import validate_pp

    options.load({"primus_diffusion_pp": {"virtual": dict(BASE)}})
    try:
        for pp in (1, 2):
            with pytest.raises(
                ValueError, match="primus_diffusion_pp.virtual is set, but no trainer reads it"
            ):
                validate_pp(pp, "zero3", 1, 1, lora=False, quantized=False, grad_accum=2)
    finally:
        options.load({})


# ------------------------------------------------------------------------------------------------ stubs that refuse


def test_traffic_neighbours_are_not_supported_yet():
    with pytest.raises(NotImplementedError, match="not supported yet"):
        sr.TrafficNeighbours()


def test_timing_replay_refuses_for_now():
    cfg = _cfg(timing="replay")
    with pytest.raises(NotImplementedError, match="timing: replay"):
        sr.SliceRunner(cfg, torch.nn.Module())


def test_neighbours_traffic_refuses_at_the_runner():
    with pytest.raises(NotImplementedError, match="not supported yet"):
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


def test_a_recording_keeps_none_gradient_slots_in_place(tmp_path):
    rec = sr.Recording(4, 2, 1, "zbv", 8)
    rec.forward[(1, 0)] = (torch.randn(2, 3), torch.randn(4))
    rec.backward[(1, 0)] = (None, torch.randn(4))
    path = str(tmp_path / "r.pt")
    rec.save(path)
    back = sr.Recording.load(path)
    assert back.backward[(1, 0)][0] is None and back.backward[(1, 0)][1].shape == (4,)
    assert back.carry_meta() == (((2, 3), torch.float32), ((4,), torch.float32))
    got = sr.ReplayNeighbours(back).recv_backward(1, 0)
    assert got[0] is None and torch.equal(got[1], rec.backward[(1, 0)][1])


def test_the_recorder_keeps_the_position_of_a_none_gradient():
    class FakeStage:
        stage_index = 0

        def forward_one_chunk(self, *a, **k):
            return None

        backward_one_chunk = backward_weight_one_chunk = forward_one_chunk

        def _retrieve_recv_activations(self, chunk_id):
            return ()

        def _retrieve_recv_grads(self, chunk_id):
            return (None, torch.ones(2))

    st = FakeStage()
    rec = sr.PipelineRecorder(4, 2, 0, "zbv", 8).attach([st])
    st._retrieve_recv_grads(3)
    got = rec.recording().backward[(0, 3)]
    assert got[0] is None and torch.equal(got[1], torch.ones(2))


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
        options.load(
            {}
        )  # the slice tests load model options (token-choice router, ...) that other test modules must not inherit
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


# ------------------------------------------------------------------------------------------------ the action times


class _FakeEvent:
    """A CUDA event stand-in: ``record`` stamps a counter, ``elapsed_time`` is the difference in ms."""

    clock = [0.0]
    synced = []

    def __init__(self):
        self.t = None

    def record(self):
        _FakeEvent.clock[0] += 1.0
        self.t = _FakeEvent.clock[0]

    def synchronize(self):
        _FakeEvent.synced.append(self)

    def elapsed_time(self, other):
        return (other.t - self.t) * 1000.0


def test_action_timer_on_a_cuda_device_uses_events_and_synchronises_once_at_the_end():
    _FakeEvent.clock[0], _FakeEvent.synced = 0.0, []
    timer = sr.ActionTimer("cuda", event=_FakeEvent)
    for a in (("F", 0, 0), ("F", 0, 1), ("B", 0, 0)):
        timer.start()
        timer.stop(a)
    assert _FakeEvent.synced == []  # nothing waits between actions
    assert timer.seconds() == [(("F", 0, 0), 1.0), (("F", 0, 1), 1.0), (("B", 0, 0), 1.0)]
    assert len(_FakeEvent.synced) == 1  # one wait, on the last event


def test_action_timer_on_the_cpu_uses_the_clock():
    ticks = iter([1.0, 4.0, 10.0, 10.5])
    timer = sr.ActionTimer("cpu", clock=lambda: next(ticks))
    timer.start()
    timer.stop(("F", 0, 0))
    timer.start()
    timer.stop(("W", 0, 0))
    assert timer.seconds() == [(("F", 0, 0), 3.0), (("W", 0, 0), 0.5)]


def test_the_receive_is_not_part_of_an_action_time(world_of_one, monkeypatch):
    """Every receive of the synthetic neighbours sleeps; the step takes at least that long, the recorded action times do not contain it."""
    import time

    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    pause, calls = 0.05, [0]

    def slow(original):
        def recv(self, stage, mb):
            calls[0] += 1
            time.sleep(pause)
            return original(self, stage, mb)

        return recv

    monkeypatch.setattr(sr.SyntheticNeighbours, "recv_forward", slow(sr.SyntheticNeighbours.recv_forward))
    monkeypatch.setattr(sr.SyntheticNeighbours, "recv_backward", slow(sr.SyntheticNeighbours.recv_backward))
    spec = dict(model="wan", schedule="interleaved", M=8)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=2, schedule="interleaved", microbatches=8))
    meta = sw._carry_meta(spec)
    t0 = time.perf_counter()
    out, _ = sw._slice(spec, cfg, None, seed=1, carry_meta=meta)
    wall = time.perf_counter() - t0
    assert calls[0] > 0
    timed = sum(t for _, t in out["result"].times)
    assert wall >= calls[0] * pause  # the sleeps happened inside the step ...
    assert timed <= wall - 0.9 * calls[0] * pause  # ... and not inside the times


# ------------------------------------------------------------------------------------------------ the CP-local carry


#: image tokens on axis 1 only: the text travels between stages at its full length (each block splits it again, so a block sees T/cp but the
#: stage boundary carries T, which the stage glue builds the rotary table from), and the timestep embedding is not split
NUCLEUS_CP_SPLIT = (1, None, None)


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_the_cp_local_signature_divides_the_split_axes_on_the_nucleus_video_grid(cp):
    frames, h2, w2, width, text = 8, 65, 63, 6144, 1024  # 8 x 65 x 63 = 32,760 image tokens
    sig = (
        ((1, frames * h2 * w2, width), torch.bfloat16),
        ((1, text, width), torch.bfloat16),
        ((1, width), torch.bfloat16),
    )
    got = sr.cp_local_signature(sig, cp, NUCLEUS_CP_SPLIT)
    assert got == (
        ((1, 32760 // cp, width), torch.bfloat16),
        ((1, text, width), torch.bfloat16),
        ((1, width), torch.bfloat16),
    )


def test_the_cp_local_signature_refuses_what_it_cannot_split():
    sig = (((1, 10, 8), torch.float32), ((1, 8), torch.float32))
    assert sr.cp_local_signature(sig, 1, None) == sig
    with pytest.raises(ValueError, match="cp_split_dims"):
        sr.cp_local_signature(sig, 2, None)
    with pytest.raises(ValueError, match="does not divide over cp 4"):
        sr.cp_local_signature(sig, 4, (1, None))
    with pytest.raises(ValueError, match="2 entries for 3"):
        sr.cp_local_signature(sig + (((1,), torch.float32),), 2, (1, None))
    with pytest.raises(ValueError, match="no axis 3"):
        sr.cp_local_signature(sig, 2, (3, None))


def _tiny_nucleus_prologue_inputs(frames, h2, w2, text):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        ep_worker as ew,
    )

    full = PrimusNucleusMoEImageTransformer.load(
        {"arch": dict(ew.ARCH, num_layers=8), "seed": 0}, torch.float32, meta=True
    )
    on_meta = lambda *shape: torch.empty(*shape, device="meta")  # noqa: E731
    latents, t = on_meta(1, frames * h2 * w2, 16), on_meta(1)
    cond = {
        "encoder_hidden_states": on_meta(1, text, ew.ARCH["joint_attention_dim"]),
        "img_shapes": [(frames, h2, w2)],
    }
    plan = full.pp_plan()
    return (
        full,
        plan.first_args(full, latents, t, cond),
        tuple(latents.shape),
        dict(plan.stage_kwargs(full, latents, t, cond)),
    )


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_the_carry_from_the_prologue_is_the_cp_local_shape_on_a_tiny_nucleus_video_grid(cp):
    frames, h2, w2, text = 2, 4, 4, 8  # 32 image tokens
    full, args, shape, extra = _tiny_nucleus_prologue_inputs(frames, h2, w2, text)
    whole = sr.carry_meta_from_prologue(full, args, shape, extra)
    assert [s for s, _ in whole] == [(1, 32, 64), (1, 8, 48), (1, 64)]
    got = sr.carry_meta_from_prologue(full, args, shape, extra, cp=cp, cp_split_dims=NUCLEUS_CP_SPLIT)
    assert [s for s, _ in got] == [(1, 32 // cp, 64), (1, 8, 48), (1, 64)]


@pytest.mark.parametrize("cp", [1, 2])
def test_the_dry_run_of_chunk_zero_gives_the_cp_local_signature(world_of_one, cp):
    """A rank that owns stage 0 finds its carry signature from the first chunk's dry run on the full-sequence inputs."""
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="nucleus", tc=True, schedule="interleaved", M=4)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=2, rank=0, schedule="interleaved", microbatches=4, cp=cp))
    model = sw._build(spec, cfg)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, cp_split_dims=NUCLEUS_CP_SPLIT)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    runner._setup(arg_mbs, kwarg_mbs)
    full = sw._carry_meta(spec)  # the one-block-stack signature of the whole sequence
    assert runner._carry_meta == sr.cp_local_signature(full, cp, NUCLEUS_CP_SPLIT)
    assert runner._carry_meta[0][0][1] == full[0][0][1] // cp and runner._carry_meta[2][0] == full[2][0]


def test_a_cp_slice_needs_the_split_axes_when_it_has_to_find_the_signature():
    with pytest.raises(ValueError, match="cp_split_dims"):
        sr.SliceRunner(_cfg(cp=2), torch.nn.Module())


def test_the_dry_run_of_chunk_zero_carries_the_text_whole_even_when_cp_does_not_divide_it(world_of_one):
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="nucleus", tc=True, schedule="interleaved", M=4)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=2, rank=0, schedule="interleaved", microbatches=4, cp=4))
    model = sw._build(spec, cfg)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, cp_split_dims=NUCLEUS_CP_SPLIT)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    runner._setup(
        arg_mbs, kwarg_mbs
    )  # the tiny batch has 6 text tokens: not split between stages, so cp 4 does not refuse them
    full = sw._carry_meta(spec)
    assert runner._carry_meta[1][0] == full[1][0] and runner._carry_meta[0][0][1] == full[0][0][1] // 4


def test_a_model_provided_carry_function_replaces_the_axis_rule_for_cp_above_one():
    sig = (((1, 12, 8), torch.float32), ((1, 8), torch.float32))
    calls = []

    def model_fn(signature, cp):
        calls.append(cp)
        return (
            tuple(((shape[0], shape[1] // cp) + shape[2:], dtype) for shape, dtype in signature[:1])
            + signature[1:]
        )

    assert sr.cp_local_signature(sig, 1, model_fn) == sig and calls == []
    assert sr.cp_local_signature(sig, 3, model_fn) == (
        ((1, 4, 8), torch.float32),
        ((1, 8), torch.float32),
    ) and calls == [3]
