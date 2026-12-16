###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer's slice run without a process group: what ``primus_diffusion_pp.virtual`` accepts and refuses at setup, that the slice
shards a stage with the engine's FSDP policy, the record keys (per-action record, replay recording) and what the engine does with a
recorded gradient norm."""

import json
import types

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    action_record as ar,
)
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_engine as se,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_runner as sr,
)
from primus.backends.diffusion.diffusers.distributed.pp import validate_pp  # noqa: E402

VIRTUAL = dict(
    pp=2,
    V=1,
    rank=1,
    schedule="1f1b",
    microbatches=4,
    neighbours={"mode": "replay", "path": "rec_{pp_rank}_{dp_rank}.pt"},
    timing="free",
)


@pytest.fixture(autouse=True)
def _clean_options():
    yield
    options.load({})


def _load(virtual=None, **sections):
    pp = {} if virtual is None else {"virtual": dict(VIRTUAL, **virtual)}
    pp.update(sections.pop("pp", {}))
    options.load({"primus_diffusion_pp": pp, **sections})


def _validate(pp=1, sharding="zero3", cp=1, tp=1, grad_accum=4, **kw):
    kw.setdefault("lora", False)
    kw.setdefault("quantized", False)
    validate_pp(pp, sharding, cp, tp, grad_accum=grad_accum, **kw)


# ------------------------------------------------------------------------------------------------ what is accepted


def test_a_replay_slice_of_a_1f1b_pipeline_is_accepted():
    _load({})
    _validate()


@pytest.mark.parametrize("extra", [{}, {"primus_diffusion_parallel": {"activation_checkpointing": True}}])
def test_the_supported_combinations_pass_setup(extra):
    _load({}, **extra)
    _validate()
    _load({}, primus_diffusion_moe={"router": "token_choice"}, **extra)
    _validate(ep=2)
    _load({"neighbours": "synthetic", "rank": 0})
    _validate()


# ------------------------------------------------------------------------------------------------ what is refused, one test each


@pytest.mark.parametrize(
    "virtual,kw,match",
    [
        ({"V": 2, "schedule": "interleaved"}, {}, r"virtual: V: 2 .* is not supported yet"),
        ({"schedule": "interleaved"}, {}, r"schedule: interleaved .* is not supported yet"),
        ({"schedule": "zbv", "V": 2}, {}, r"V: 2 .* is not supported yet"),
        ({"neighbours": "traffic"}, {}, r"neighbours: traffic is not supported yet"),
        (
            {"neighbours": "synthetic", "rank": 1},
            {},
            r"neighbours: synthetic for rank 1 .* is not supported yet",
        ),
        ({"timing": "replay"}, {}, r"timing: replay is not supported yet"),
        ({"cp": 2}, {}, r"context parallelism .* is not supported yet"),
        ({}, {"cp": 2}, r"context parallelism .* is not supported yet"),
        ({}, {"tp": 2}, r"tensor parallelism .* is not supported yet"),
        ({}, {"dp_replicate": 2}, r"hybrid sharding .* is not supported yet"),
        ({"dp_replicas": 2}, {}, r"dp_replicas: 2 is not supported yet"),
        ({}, {"checkpoints": True}, r"a checkpoint or export .* is not supported yet"),
    ],
)
def test_the_slice_refuses_what_it_does_not_wire_yet(virtual, kw, match):
    _load(virtual)
    with pytest.raises(ValueError, match=match):
        _validate(**kw)


def test_the_slice_needs_a_world_of_one_stage():
    _load({})
    with pytest.raises(ValueError, match="needs parallelism.pp_size: 1"):
        _validate(pp=2)


def test_the_slice_refuses_expert_choice_expert_parallelism():
    _load({})
    with pytest.raises(
        ValueError, match=r"expert parallelism with primus_diffusion_moe.router: .* is not supported yet"
    ):
        _validate(ep=2)


def test_the_micro_batches_are_the_accumulation_steps():
    _load({})
    with pytest.raises(
        ValueError, match=r"microbatches \(4\) must equal training.gradient_accumulation_steps \(2\)"
    ):
        _validate(grad_accum=2)


@pytest.mark.parametrize(
    "kw,section,match",
    [
        ({"sharding": "ddp"}, {}, "every pipeline stage is an FSDP2 root"),
        ({"quantized": True}, {}, "low-precision"),
        ({"lora": True}, {}, "LoRA"),
        ({"objective": "dpo"}, {}, "dpo"),
        ({"data_source": "online"}, {}, "data.source: online"),
        ({}, {"primus_diffusion_data": {"drop_last": False}}, "drop_last"),
        (
            {},
            {"primus_diffusion_parallel": {"keep_ffn_up_outputs": True, "activation_checkpointing": True}},
            "keep_self_attention_outputs",
        ),
    ],
)
def test_the_runs_a_stage_cannot_do_are_refused_for_a_slice_alike(kw, section, match):
    _load({}, **section)
    with pytest.raises(ValueError, match=match) as err:
        _validate(**kw)
    assert "primus_diffusion_pp.virtual is refused with" in str(err.value)


def test_a_slice_does_not_record_a_pipeline():
    _load({}, pp={"record_pipeline": "x_{dp_rank}.pt"})
    with pytest.raises(ValueError, match="record_pipeline records a real pipeline"):
        _validate()


def test_the_record_keys_need_a_pipeline_or_a_slice():
    options.load({"primus_diffusion_pp": {"record_actions": "a_{dp_rank}.jsonl"}})
    with pytest.raises(ValueError, match="record_actions set without pipeline parallelism"):
        _validate()
    options.load({"primus_diffusion_pp": {"record_pipeline": "r.pt", "schedule": "gpipe"}})
    with pytest.raises(ValueError, match="record_pipeline records a .* 1f1b pipeline"):
        _validate(pp=2, grad_accum=2)


@pytest.mark.parametrize(
    "section,match",
    [
        ({"record_warmup_steps": -1}, "record_warmup_steps must be an integer >= 0"),
        (
            {"record_pipeline": "r.pt", "record_pipeline_step": 0},
            "record_pipeline_step must be an integer >= 1",
        ),
        ({"record_pipeline_step": 2}, "record_pipeline_step is set without"),
        ({"record_actions": 3}, "must be a path"),
    ],
)
def test_a_bad_record_key_is_refused(section, match):
    options.load({"primus_diffusion_pp": section})
    with pytest.raises(ValueError, match=match):
        ar.RecordConfig.from_options()


def test_the_record_keys_are_declared_and_off_by_default():
    options.load(
        {
            "primus_diffusion_pp": {
                "record_actions": "a",
                "record_warmup_steps": 1,
                "record_pipeline": "b",
                "record_pipeline_step": 2,
            }
        }
    )
    assert options.undeclared() == []
    options.load({})
    cfg = ar.RecordConfig.from_options()
    assert (cfg.actions, cfg.pipeline, cfg.warmup_steps, cfg.pipeline_step, cfg.enabled) == (
        None,
        None,
        1,
        1,
        False,
    )


# ------------------------------------------------------------------------------------------------ the hooks


def _stand_in(units):
    return types.SimpleNamespace(fsdp_wrap_units=lambda: list(units), bind_parameters=lambda: None)


@pytest.mark.parametrize(
    "parallel",
    [
        {},
        {"reshard_after_forward": False},
        {"sharding": "zero2"},
        {"bf16_all_gather": "blocks", "reduce_dtype": "bfloat16"},
        {"no_reshard_units": [0, -1], "reshard_root_after_forward": False},
    ],
)
def test_the_slice_shards_a_chunk_with_the_engines_fsdp_policy(parallel, monkeypatch):
    """One function (``fsdp.fsdp_kwargs``) gives the policy of the engine's FSDP hook and of the slice's: the arguments they pass to
    ``apply_fsdp`` are equal."""
    options.load({"primus_diffusion_parallel": parallel})
    mesh = object()
    seen = []
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: types.SimpleNamespace(mesh=mesh, fsdp_mesh=mesh))
    monkeypatch.setattr(se, "get_parallel_mesh", lambda: types.SimpleNamespace(mesh=mesh, fsdp_mesh=mesh))
    monkeypatch.setattr(fsdp, "apply_fsdp", lambda model, pmesh, **kw: seen.append(("engine", kw)) or model)
    monkeypatch.setattr(se, "apply_fsdp", lambda model, pmesh, **kw: seen.append(("slice", kw)) or model)
    config = types.SimpleNamespace(autocast_dtype=torch.bfloat16)
    units = [torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)]
    fsdp.FsdpBuildHook().apply(_stand_in(units), config)
    model = types.SimpleNamespace(**{se.CHUNKS_ATTR: [_stand_in(units)]})
    se.SliceShardBuildHook().apply(model, config)
    (_, engine), (_, sliced) = seen
    assert engine == sliced and engine["autocast_dtype"] is torch.bfloat16


def test_the_engines_fsdp_hook_leaves_a_slice_stage_to_the_slice(monkeypatch):
    options.load({})
    monkeypatch.setattr(fsdp, "get_parallel_mesh", lambda: types.SimpleNamespace(mesh=object()))
    hook = fsdp.FsdpBuildHook()
    assert hook.applies(types.SimpleNamespace(), None)
    assert not hook.applies(types.SimpleNamespace(pp_stages=(0,)), None)


def test_the_slice_hooks_apply_only_to_a_slice_run(monkeypatch):
    mesh = types.SimpleNamespace(mesh=object())
    monkeypatch.setattr(se, "get_parallel_mesh", lambda: mesh)
    options.load({})
    assert not se.SliceBuildHook().applies(None, None)
    _load({})
    assert se.SliceBuildHook().applies(None, None)
    shard = se.SliceShardBuildHook()
    assert not shard.applies(types.SimpleNamespace(), None)  # no chunks yet
    assert shard.applies(types.SimpleNamespace(**{se.CHUNKS_ATTR: []}), None)
    monkeypatch.setattr(se, "get_parallel_mesh", lambda: types.SimpleNamespace(mesh=None))
    assert not shard.applies(types.SimpleNamespace(**{se.CHUNKS_ATTR: []}), None)


def test_the_hooks_are_registered_in_the_engines_order():
    from primus.backends.diffusion.diffusers.distributed import register  # noqa: F401
    from primus.backends.diffusion.diffusers.protocols import extension_points

    order = {h.name: h.order for h in extension_points.model_build_hooks}
    assert order["pipeline_slice"] == order["pipeline_parallel"] == 350
    assert order["pipeline_slice_fsdp"] == order["fsdp"] == 400
    assert (
        order["activation_checkpointing"]
        < order["pipeline_slice"]
        < order["expert_parallel_fsdp"]
        < order["pipeline_slice_fsdp"]
    )


# ------------------------------------------------------------------------------------------------ the engine's norm


def _engine(cfg, recording=None):
    engine = se.SliceEngine.__new__(se.SliceEngine)
    engine.slice_config = sr.SliceConfig.from_mapping(cfg)
    engine._norm_note_logged = False
    engine._runner = types.SimpleNamespace(_recording=recording)
    return engine


def test_replay_clips_with_the_recorded_global_norm():
    recording = sr.Recording(2, 1, 1, "1f1b", 4, grad_norm_sq=6.25)
    engine = _engine(VIRTUAL, recording)
    local = torch.tensor(1.0)
    got = engine._global_norm_sq(local)
    assert float(got) == 6.25 and got.dtype == torch.float32


def test_replay_refuses_a_recording_without_the_norm():
    engine = _engine(VIRTUAL, sr.Recording(2, 1, 1, "1f1b", 4))
    with pytest.raises(ValueError, match="holds no global gradient norm"):
        engine._global_norm_sq(torch.tensor(1.0))


def test_synthetic_neighbours_clip_with_the_local_norm_and_say_so_once(monkeypatch):
    lines = []
    monkeypatch.setattr(se, "_log_rank_0", lines.append)
    engine = _engine(dict(VIRTUAL, rank=0, neighbours="synthetic"))
    local = torch.tensor(2.0)
    assert engine._global_norm_sq(local) is local and engine._global_norm_sq(local) is local
    assert len(lines) == 1 and "local gradient norm" in lines[0]


# ------------------------------------------------------------------------------------------------ the recording keeps the norm


def test_a_recording_keeps_the_global_norm_and_an_old_file_has_none(tmp_path):
    rec = sr.Recording(2, 1, 0, "1f1b", 4, {(1, 0): (torch.ones(2),)}, {}, grad_norm_sq=3.5)
    rec.save(str(tmp_path / "a.pt"))
    assert sr.Recording.load(str(tmp_path / "a.pt")).grad_norm_sq == 3.5
    blob = torch.load(str(tmp_path / "a.pt"), weights_only=True)
    del blob["grad_norm_sq"]
    torch.save(blob, str(tmp_path / "old.pt"))
    assert sr.Recording.load(str(tmp_path / "old.pt")).grad_norm_sq is None
    snap = rec.snapshot()
    rec.forward[(2, 0)] = (torch.zeros(1),)
    assert set(snap.forward) == {(1, 0)}


# ------------------------------------------------------------------------------------------------ the per-action record


def test_the_paths_are_filled_per_rank_and_a_shared_path_is_refused():
    assert ar.resolve_path("a_{pp_rank}_{dp_rank}", "record_actions", 1, 0, 2, 2) == "a_1_0"
    assert (
        ar.resolve_path("a_{dp_rank}", "record_actions", 1, 0, 1, 2) == "a_0"
    )  # a slice run: one stage in the run
    with pytest.raises(ValueError, match=r"put \{pp_rank\} in the path"):
        ar.resolve_path("a_{dp_rank}", "record_actions", 0, 0, 2, 2)
    with pytest.raises(ValueError, match=r"put \{dp_rank\} in the path"):
        ar.resolve_path("a_{pp_rank}", "record_actions", 0, 0, 2, 2)
    with pytest.raises(ValueError, match="only {pp_rank} and {dp_rank}"):
        ar.resolve_path("a_{host}", "record_actions", 0, 0, 1, 1)


def _times(step):
    return [
        (("F", 1, 0), 0.5 + step),
        (("B", 1, 0), 1.0),
        (("REDUCE_GRAD", 1, None), 0.01),
        (("WAIT_REDUCE_GRAD", 1, None), 0.02),
    ]


def test_the_recorder_writes_the_steps_after_the_warm_up_with_empty_memory_on_the_cpu(tmp_path):
    path = str(tmp_path / "r.jsonl")
    rec = ar.ActionRecorder(
        path, dict(source="slice", pp=2, pp_rank=1, dp_rank=0, schedule="1f1b", microbatches=4), 1, "cpu"
    )
    written = []
    for step in range(3):
        rec.begin_step()
        rec.set_times(_times(step))
        written.append(rec.end_step())
    assert written == [False, True, True]
    header, steps = ar.read_action_record(path)
    assert header["format"] == ar.FORMAT and header["source"] == "slice" and header["warmup_steps"] == 1
    assert [r["step"] for r in steps] == [2, 3]
    assert steps[0]["actions"][2] == ["REDUCE_GRAD", 1, None, 0.01]
    assert steps[0]["peak_allocated"] is None and steps[0]["peak_reserved"] is None


def test_the_recorder_resets_the_memory_peak_at_the_start_of_a_step_and_reads_it_at_the_end(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d=None: calls.append(("reset", str(d))))
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda d=None: calls.append(("alloc", str(d))) or 111
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda d=None: calls.append(("reserved", str(d))) or 222
    )
    rec = ar.ActionRecorder(str(tmp_path / "r.jsonl"), dict(source="engine"), 0, "cuda:0")
    rec.begin_step()
    rec.set_times(_times(0))
    assert rec.end_step()
    assert [c[0] for c in calls] == ["reset", "alloc", "reserved"]
    _, steps = ar.read_action_record(str(tmp_path / "r.jsonl"))
    assert (steps[0]["peak_allocated"], steps[0]["peak_reserved"]) == (111, 222)


class _Stage:
    def __init__(self, index, last=False):
        self.stage_index, self.is_last = index, last
        self.log = []

    def forward_one_chunk(self, chunk_id, *args, **kwargs):
        self.log.append(("F", chunk_id))
        return "out"

    def backward_one_chunk(self, chunk_id, loss=None, full_backward=True, last_backward=False):
        self.log.append(("B", chunk_id))

    def start_gradient_reduction(self):
        self.log.append("start")

    def wait_for_gradient_reduction(self, factor):
        self.log.append(("wait", factor))


def test_the_stage_timer_times_the_stage_calls_and_ends_the_last_forward_after_the_loss():
    clock = {"t": 0.0}

    def loss(output, target):
        clock["t"] += 5.0  # the loss takes time; the stage calls take none
        return "loss"

    stage, schedule = _Stage(1, last=True), types.SimpleNamespace(_loss_fn=loss)
    timer = ar.StageActionTimer("cpu")
    timer.timer.clock = lambda: clock["t"]
    timer.attach(stage, schedule)
    assert schedule._loss_fn("out", 0) == "loss"  # a loss call with no forward pending changes nothing
    stage.forward_one_chunk(0)
    assert timer.timer._done == []  # the forward is open until the loss has been computed
    schedule._loss_fn("out", 0)
    stage.backward_one_chunk(0)
    stage.start_gradient_reduction()
    stage.wait_for_gradient_reduction(4)
    secs = timer.seconds()
    assert [a for a, _ in secs] == [
        ("F", 1, 0),
        ("B", 1, 0),
        ("REDUCE_GRAD", 1, None),
        ("WAIT_REDUCE_GRAD", 1, None),
    ]
    assert stage.log == [("F", 0), ("B", 0), "start", ("wait", 4)]
    assert dict(secs)[("F", 1, 0)] == 5.0  # the loss is inside the forward's record
    assert dict(secs)[("B", 1, 0)] == 0.0


def test_a_stage_that_is_not_the_last_ends_its_forward_at_once():
    ticks = iter(range(100))
    stage = _Stage(0)
    timer = ar.StageActionTimer("cpu")
    timer.timer.clock = lambda: next(ticks)
    timer.attach(stage, types.SimpleNamespace(_loss_fn=None))
    stage.forward_one_chunk(3)
    assert timer.seconds() == [(("F", 0, 3), 1)]


def test_without_a_record_key_the_engine_keeps_no_state(tmp_path):
    options.load({})
    engine = types.SimpleNamespace(config=types.SimpleNamespace(device="cpu"))
    assert ar.engine_records(engine, None, 0, 2, 4, "engine") is None
    options.load({"primus_diffusion_pp": {"record_actions": str(tmp_path / "x_{pp_rank}_{dp_rank}.jsonl")}})
    mesh = types.SimpleNamespace(dp_rank=0, dp_size=1)
    records = ar.engine_records(engine, mesh, 0, 2, 4, "engine")
    assert records is not None and records.pipeline_path is None and records.timer is None


def test_the_record_file_is_one_json_object_per_line(tmp_path):
    path = str(tmp_path / "r.jsonl")
    rec = ar.ActionRecorder(path, dict(source="engine"), 0, "cpu")
    rec.begin_step()
    rec.set_times(_times(0))
    rec.end_step()
    with open(path) as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2 and lines[0]["version"] == ar.VERSION
