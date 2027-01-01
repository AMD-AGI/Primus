###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer's slice run without a process group: what ``primus_diffusion_pp.virtual`` accepts and refuses at setup, that the slice
shards a stage with the engine's FSDP policy, the record keys (per-action record, replay recording) and what the engine does with a
recorded gradient norm."""

import contextlib
import json
import threading
import time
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
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)

VIRTUAL = dict(
    pp=2,
    V=1,
    rank=1,
    schedule="1f1b",
    microbatches=4,
    neighbours={"mode": "replay", "path": "rec_{pp_rank}_{dp_rank}_s{step}.pt"},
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
    _load({"timing": "replay"})
    _validate()
    _load({"neighbours": "traffic", "rank": 0})
    _validate()
    _load({"dp_replicas": 4})
    _validate()


# ------------------------------------------------------------------------------------------------ what is refused, one test each


@pytest.mark.parametrize(
    "virtual,kw,match",
    [
        ({"V": 2, "schedule": "interleaved"}, {}, r"virtual: V: 2 .* is not supported yet"),
        ({"schedule": "interleaved"}, {}, r"schedule: interleaved .* is not supported yet"),
        ({"schedule": "zbv", "V": 2}, {}, r"V: 2 .* is not supported yet"),
        ({"neighbours": "traffic", "rank": 1}, {}, r"neighbours: traffic for rank 1 .* is not supported yet"),
        (
            {"neighbours": "synthetic", "rank": 1},
            {},
            r"neighbours: synthetic for rank 1 .* is not supported yet",
        ),
        ({"cp": 2}, {}, r"context parallelism .* is not supported yet"),
        ({}, {"cp": 2}, r"context parallelism .* is not supported yet"),
        ({}, {"tp": 2}, r"tensor parallelism .* is not supported yet"),
        ({}, {"dp_replicate": 2}, r"hybrid sharding .* is not supported yet"),
        ({}, {"checkpoints": True}, r"a checkpoint or export .* is not supported yet"),
    ],
)
def test_the_slice_refuses_what_it_does_not_wire_yet(virtual, kw, match):
    _load(virtual)
    with pytest.raises(ValueError, match=match):
        _validate(**kw)


def test_the_slice_refuses_activation_checkpointing_that_skips_the_last_blocks():
    parallel = {"activation_checkpointing": True, "activation_checkpointing_skip_last_blocks": 1}
    _load({}, primus_diffusion_parallel=parallel)
    with pytest.raises(
        ValueError, match=r"activation_checkpointing_skip_last_blocks .* is not supported yet"
    ):
        _validate()
    # the key does nothing without activation checkpointing, and a count of 0 is the plain case
    _load({}, primus_diffusion_parallel=dict(parallel, activation_checkpointing=False))
    _validate()
    _load({}, primus_diffusion_parallel=dict(parallel, activation_checkpointing_skip_last_blocks=0))
    _validate()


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
        ({"sharding": "zero1_flat"}, {}, "flat buckets and the sharded optimizer are not tested"),
        ({"quantized": True}, {}, "low-precision"),
        ({"lora": True}, {}, "LoRA"),
        ({"objective": "dpo"}, {}, "dpo"),
        ({"data_source": "online"}, {}, "data.source: online"),
        ({}, {"primus_diffusion_data": {"drop_last": False}}, "drop_last"),
        (
            {},
            {"primus_diffusion_parallel": {"keep_ffn_up_outputs": True, "activation_checkpointing": True}},
            "keep_ffn_up_outputs",
        ),
    ],
)
def test_the_runs_a_stage_cannot_do_are_refused_for_a_slice_alike(kw, section, match):
    _load({}, **section)
    with pytest.raises(ValueError, match=match) as err:
        _validate(**kw)
    assert "primus_diffusion_pp.virtual is refused with" in str(err.value)


def test_a_slice_does_not_record_a_pipeline():
    _load({}, pp={"record_pipeline": "x_{dp_rank}_{step}.pt"})
    with pytest.raises(ValueError, match="record_pipeline records a real pipeline"):
        _validate()


def test_the_record_keys_need_a_pipeline_or_a_slice():
    options.load({"primus_diffusion_pp": {"record_actions": "a_{dp_rank}.jsonl"}})
    with pytest.raises(ValueError, match="record_actions set without pipeline parallelism"):
        _validate()
    options.load({"primus_diffusion_pp": {"record_pipeline": "r_{step}.pt", "schedule": "gpipe"}})
    with pytest.raises(ValueError, match="record_pipeline records a .* 1f1b pipeline"):
        _validate(pp=2, grad_accum=2)


def test_one_real_run_does_not_record_the_pipeline_and_its_times_together():
    """The replay recording copies the received tensors inside the timed forward and backward calls."""
    options.load(
        {"primus_diffusion_pp": {"record_pipeline": "r_{step}.pt", "record_actions": "a_{pp_rank}.jsonl"}}
    )
    with pytest.raises(ValueError, match="record_pipeline and .*record_actions in one run"):
        _validate(pp=2, grad_accum=2)


def test_the_replay_path_needs_the_step_and_a_path():
    _load({"neighbours": {"mode": "replay", "path": "rec_{pp_rank}_{dp_rank}.pt"}})
    with pytest.raises(ValueError, match=r"neighbours.path .* needs \{step\}"):
        _validate()
    _load({"neighbours": "replay"})
    with pytest.raises(ValueError, match="replay needs the recording"):
        _validate()


@pytest.mark.parametrize(
    "section,match",
    [
        ({"record_warmup_steps": -1}, "record_warmup_steps must be an integer >= 0"),
        ({"record_pipeline": "r.pt"}, r"needs \{step\}"),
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
                "record_pipeline": "b_{step}",
            }
        }
    )
    assert options.undeclared() == []
    options.load({})
    cfg = ar.RecordConfig.from_options()
    assert (cfg.actions, cfg.pipeline, cfg.warmup_steps, cfg.enabled) == (None, None, 1, False)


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


def test_the_slice_refuses_a_chunk_with_mixed_parameter_dtypes_before_fsdp_wraps_it(monkeypatch):
    """The engine's FSDP hook refuses a ``param_dtype: bfloat16`` model that keeps some parameters in another dtype (FSDP2 needs one
    dtype per wrap unit); the slice shards its chunks (also the chunks of two per rank) and refuses them the same way, with the clear
    error and before ``apply_fsdp`` runs."""

    class Chunk(torch.nn.Module):
        def __init__(self, router_dtype):
            super().__init__()
            self.block = torch.nn.Linear(1, 1).to(torch.bfloat16)
            self.router = torch.nn.Linear(1, 1).to(router_dtype)

        def fsdp_wrap_units(self):
            return [self.block]

        def bind_parameters(self):
            pass

    options.load({"primus_diffusion_parallel": {"param_dtype": "bfloat16"}})
    mesh = object()
    wrapped = []
    monkeypatch.setattr(se, "get_parallel_mesh", lambda: types.SimpleNamespace(mesh=mesh, fsdp_mesh=mesh))
    monkeypatch.setattr(se, "apply_fsdp", lambda chunk, pmesh, **kw: wrapped.append(chunk) or chunk)
    config = types.SimpleNamespace(autocast_dtype=torch.bfloat16)
    mixed = types.SimpleNamespace(
        **{se.CHUNKS_ATTR: [Chunk(torch.float32)]}
    )  # an fp32 router in a bf16 chunk
    with pytest.raises(ValueError, match=r"param_dtype: bfloat16 cannot be used with FSDP for Chunk.*router"):
        se.SliceShardBuildHook().apply(mixed, config)
    assert wrapped == []  # refused before apply_fsdp ran
    uniform = Chunk(torch.bfloat16)
    se.SliceShardBuildHook().apply(types.SimpleNamespace(**{se.CHUNKS_ATTR: [uniform]}), config)
    assert wrapped == [uniform]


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


# ------------------------------------------------------------------------------------------------ the warm-up of timing: replay


@pytest.mark.parametrize(
    "timing,record_warmup,want", [("replay", None, 1), ("replay", 0, 0), ("replay", 3, 3), ("free", 3, None)]
)
def test_the_engine_measures_the_costs_of_timing_replay_after_the_real_runs_warm_up(
    monkeypatch, timing, record_warmup, want
):
    """Step 1 of a GPU run carries lazy initialisation and first launches, and the real run's records skip ``record_warmup_steps`` steps
    (default 1): the slice's cost table skips the same steps."""
    _load({"timing": timing}, pp={} if record_warmup is None else {"record_warmup_steps": record_warmup})
    made = {}
    monkeypatch.setattr(se, "SliceRunner", lambda cfg, module, **kw: made.update(kw))
    monkeypatch.setattr(se, "_one_rank_group", lambda: None)
    engine = se.SliceEngine.__new__(se.SliceEngine)
    engine.slice_config = sr.SliceConfig.from_mapping(dict(VIRTUAL, timing=timing))
    engine.module = types.SimpleNamespace(**{se.CHUNKS_ATTR: []})
    engine.config = types.SimpleNamespace(device="cpu")
    engine._loss_closure = None
    engine._build_runner(None)
    assert made["replay"] == (None if want is None else sr.ReplayTiming(warmup_steps=want))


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
    with pytest.raises(ValueError, match=r"only \{pp_rank\}, \{dp_rank\}, \{cp_rank\}"):
        ar.resolve_path("a_{host}", "record_actions", 0, 0, 1, 1)
    # the step stays open for the file of each step
    got = ar.resolve_path("a_{pp_rank}_{dp_rank}_s{step}.pt", "record_pipeline", 1, 0, 2, 2, keep=("step",))
    assert got == "a_1_0_s{step}.pt" and got.format(step=3) == "a_1_0_s3.pt"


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


# ------------------------------------------------------------------------------------------------ the header names the run's schedule


def _mesh(dp_rank=0, dp_size=1, ep=1):
    return types.SimpleNamespace(
        dp_rank=dp_rank, dp_size=dp_size, dims=types.SimpleNamespace(ep=ep, pp=2), pp_rank=0
    )


@pytest.mark.parametrize("schedule", ["1f1b", "gpipe"])
def test_the_record_header_of_a_real_pipeline_names_the_schedule_it_ran(tmp_path, schedule):
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

    options.load(
        {
            "primus_diffusion_pp": {
                "schedule": schedule,
                "record_actions": str(tmp_path / "a_{pp_rank}_{dp_rank}.jsonl"),
            }
        }
    )
    engine = PipelineEngine.__new__(PipelineEngine)
    engine.config = types.SimpleNamespace(device="cpu")
    engine.pp_config = types.SimpleNamespace(schedule=schedule)
    engine._microbatches = 4
    engine._pmesh = lambda: _mesh()
    records = engine._make_records()
    header, _ = ar.read_action_record(records.actions.path)
    assert header["schedule"] == schedule and header["source"] == "engine"


# ------------------------------------------------------------------------------------------------ the real side's recorder


class _Carry:
    """A tensor stand-in that is 'on the device': ``clone`` stays there, ``cpu`` leaves it."""

    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def clone(self):
        return _Carry(self.value)

    def cpu(self):
        return ("host", self.value)


class _RecordedStage(_Stage):
    def __init__(self, index, make):
        super().__init__(index)
        self.make, self.n = make, 0

    def backward_weight_one_chunk(self, chunk_id, last_backward=False):
        return None

    def _retrieve_recv_activations(self, chunk_id):
        self.n += 1
        return (self.make(self.n),)

    def _retrieve_recv_grads(self, chunk_id):
        self.n += 1
        return (None, self.make(-self.n))


def _records(tmp_path, warmup, stage, **kw):
    options.load(
        {
            "primus_diffusion_pp": {
                "record_pipeline": str(tmp_path / "p_{pp_rank}_{dp_rank}_s{step}.pt"),
                "record_warmup_steps": warmup,
            }
        }
    )
    records = ar.EngineRecords(ar.RecordConfig.from_options(), _mesh(0, 2, 2), 1, 2, 2, "cpu", "engine", **kw)
    records.attach(stage, types.SimpleNamespace(_loss_fn=None))
    return records


@requires_torch_pipelining
def test_the_real_recorder_keeps_no_device_tensor_once_the_step_has_run(tmp_path):
    """The recorded step is copied to the host and the recorder's device clones are dropped: the stage does not carry the recorded
    step's tensors (a micro-batch's activation and gradient each) in its memory for the rest of the run."""
    stage = _RecordedStage(1, _Carry)
    records = _records(tmp_path, 0, stage)
    records.begin_step()
    stage._retrieve_recv_activations(0)
    stage._retrieve_recv_grads(0)
    assert (
        len(records.recorder.rec.forward) == 1 and len(records.recorder.rec.backward) == 1
    )  # on the device during the step
    records.end_schedule()
    assert not records.recorder.rec.forward and not records.recorder.rec.backward  # dropped
    snap = records._snapshot
    assert snap.forward[(1, 0)] == (("host", 1),) and snap.backward[(1, 0)] == (None, ("host", -2))
    assert (snap.step, snap.dp_size, snap.ep) == (1, 2, 2)


@requires_torch_pipelining
def test_the_real_recorder_writes_one_file_per_step_after_the_warm_up(tmp_path):
    stage = _RecordedStage(1, lambda n: torch.full((2,), float(n)))
    records = _records(tmp_path, 1, stage)
    for step in (1, 2, 3):
        records.begin_step()
        stage._retrieve_recv_activations(0)
        stage._retrieve_recv_grads(0)
        records.end_schedule()
        records.end_step(torch.tensor(float(step)))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p_1_0_s2.pt", "p_1_0_s3.pt"]  # step 1 is warm-up
    for step in (2, 3):
        rec = sr.Recording.load(str(tmp_path / f"p_1_0_s{step}.pt"))
        assert (rec.step, rec.dp_size, rec.ep, rec.grad_norm_sq) == (step, 2, 2, float(step))
        assert set(rec.forward) == {(1, 0)} and rec.backward[(1, 0)][0] is None
    # a step is its own: the tensors of step 3 are not step 2's
    two, three = (sr.Recording.load(str(tmp_path / f"p_1_0_s{s_}.pt")) for s_ in (2, 3))
    assert not torch.equal(two.forward[(1, 0)][0], three.forward[(1, 0)][0])
    assert not records.recorder.rec.forward


# ------------------------------------------------------------------------------------------------ the slice replays the recording of its own step


def _replay_engine(tmp_path, dp_size=2, ep=1, device="cpu"):
    engine = se.SliceEngine.__new__(se.SliceEngine)
    engine.config = types.SimpleNamespace(device=device)
    engine.slice_config = sr.SliceConfig.from_mapping(
        dict(
            VIRTUAL, neighbours={"mode": "replay", "path": str(tmp_path / "r_{pp_rank}_{dp_rank}_s{step}.pt")}
        )
    )
    engine._replay_path = None
    engine._pmesh = lambda: _mesh(0, dp_size, ep)
    return engine


def _write(tmp_path, step, says_step=None):
    """The file of ``step``; it says it is of ``says_step`` when that is given (a mislabelled file)."""
    says = step if says_step is None else says_step
    rec = sr.Recording(2, 1, 1, "1f1b", 4, {(1, 0): (torch.full((2,), float(step)),)}, {}, 1.0, says, 2, 1)
    rec.save(str(tmp_path / f"r_1_0_s{step}.pt"))


def test_a_slice_step_replays_the_recording_of_the_real_step_with_its_number(tmp_path, monkeypatch):
    lines = []
    monkeypatch.setattr(se, "_log_rank_0", lines.append)
    for step in (1, 2, 3):
        _write(tmp_path, step)
    engine = _replay_engine(tmp_path)
    got = [float(engine._recording_for(step).forward[(1, 0)][0][0]) for step in (1, 2, 3)]
    assert got == [1.0, 2.0, 3.0]  # not step 1's at every step
    assert (
        len(lines) == 1
        and "step n replays" in lines[0]
        and "step without a recording is an error" in lines[0]
    )


def test_a_slice_step_without_a_recording_is_refused_and_names_the_step(tmp_path):
    for step in (1, 2):
        _write(tmp_path, step)
    engine = _replay_engine(tmp_path)
    engine._recording_for(1)
    engine._recording_for(2)
    with pytest.raises(
        ValueError, match=r"no recording for step 3: .*r_1_0_s3.pt does not exist.*record_warmup_steps"
    ):
        engine._recording_for(3)


def test_a_recording_of_another_step_or_another_data_layout_is_refused(tmp_path):
    _write(tmp_path, 1, says_step=2)
    with pytest.raises(ValueError, match="is the recording of step 2; step 1 was asked for"):
        _replay_engine(tmp_path)._recording_for(1)
    _write(tmp_path, 1)
    with pytest.raises(ValueError, match="recorded at data-parallel size 2, this run has 4"):
        _replay_engine(tmp_path, dp_size=4)._recording_for(1)
    with pytest.raises(ValueError, match="recorded at expert-parallel size 1, this run has 2"):
        _replay_engine(tmp_path, ep=2)._recording_for(1)
    rec = sr.Recording(
        2, 1, 1, "1f1b", 4, {(1, 0): (torch.ones(2),)}, {}, 1.0
    )  # an older file: no step, no layout
    rec.save(str(tmp_path / "r_1_0_s1.pt"))
    assert _replay_engine(tmp_path, dp_size=4)._recording_for(1).step is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_engine_pins_the_recording_it_reads_for_a_cuda_device_before_the_step(
    tmp_path, monkeypatch, device
):
    """A replayed receive on a CUDA device is an asynchronous copy from pinned memory (``ReplayNeighbours`` refuses a pageable
    source), so the file is pinned when it is read, ahead of the step's actions, and not on the CPU."""
    _write(tmp_path, 1)
    pinned = []
    monkeypatch.setattr(sr.Recording, "pin_memory", lambda self: pinned.append(self) or self)
    recording = _replay_engine(tmp_path, device=device)._recording_for(1)
    assert pinned == ([recording] if device == "cuda" else [])


def test_the_replay_path_of_a_slice_shared_by_data_ranks_is_refused(tmp_path):
    engine = _replay_engine(tmp_path)
    engine.slice_config = sr.SliceConfig.from_mapping(
        dict(VIRTUAL, neighbours={"mode": "replay", "path": str(tmp_path / "r_{pp_rank}_s{step}.pt")})
    )
    with pytest.raises(ValueError, match=r"put \{dp_rank\} in the path"):
        engine._recording_for(1)


class _StandInRunner:
    """A runner whose ``step`` runs ``on_step`` (the timed actions' place in the loop) and returns an empty result."""

    chunks = {1: object()}

    def __init__(self, on_step):
        self.on_step, self.recording = on_step, None

    def use_recording(self, recording):
        self.recording = recording

    def step(self, arg_mbs, kwarg_mbs):
        self.on_step()
        return types.SimpleNamespace(times=None)


def test_no_recording_is_read_while_the_steps_actions_run(tmp_path, monkeypatch):
    """The timed F and B actions run on the host thread that issues them; a recording read in a second thread during them slows
    that thread on a dispatch-bound loop, and the real stage has no such thread. So the file of a step is read in
    the calling thread before the step's actions: while ``runner.step`` runs, no thread beside the caller is alive and no read is in
    flight, and every read ran in the calling thread."""
    for step in (1, 2, 3):
        _write(tmp_path, step)
    read_threads, in_flight = [], []
    real_load = sr.Recording.load

    def slow_load(
        path,
    ):  # a read that takes long enough for a second thread to still be at it when the step starts
        in_flight.append(path)
        read_threads.append(threading.get_ident())
        time.sleep(0.05)
        try:
            return real_load(path)
        finally:
            in_flight.remove(path)

    monkeypatch.setattr(sr.Recording, "load", staticmethod(slow_load))
    engine = _replay_engine(tmp_path)
    monkeypatch.setattr(
        se.SliceEngine, "owns_last_stage", False
    )  # no loss on this stage: the loss closure is not needed
    engine._slice_step, engine._records, engine._runner, engine._micros = 0, None, None, []
    engine._stage_extra = lambda micro: {}
    engine._autocast = contextlib.nullcontext
    seen = []

    def on_step():
        seen.append((threading.active_count(), list(in_flight)))

    runner = _StandInRunner(on_step)

    def build_runner(recording):
        runner.use_recording(recording)
        return runner

    engine._build_runner = build_runner
    micros = [types.SimpleNamespace(loss_scale=0.25, xt=torch.zeros(1, 2, 3)) for _ in range(4)]
    threads_before = threading.active_count()
    for step in (1, 2, 3):
        engine._run_schedule(micros)
        assert float(runner.recording.forward[(1, 0)][0][0]) == float(
            step
        )  # the step's own recording is what runs
    assert (
        seen == [(threads_before, [])] * 3
    )  # no second thread and no read in flight during any step's actions
    assert read_threads == [threading.get_ident()] * 3  # one read per step, each in the calling thread
    assert threading.active_count() == threads_before


def test_the_slice_engine_refuses_stage_parameters_the_model_does_not_hold(monkeypatch):
    """``initialize`` checks that the chunks' parameters are exactly the model's: the optimizer, the clip and the checkpoint read the
    model's parameters, the step updates the chunks'."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(se.DiffusersEngine, "initialize", lambda self: None)
    a, b, c = (torch.nn.Parameter(torch.zeros(1)) for _ in range(3))

    def engine(model_params, chunk_params):
        eng = se.SliceEngine.__new__(se.SliceEngine)
        chunk = types.SimpleNamespace(named_model_parameters=lambda: iter(chunk_params))
        eng.module = types.SimpleNamespace(
            parameters=lambda: iter(model_params), pp_stages=[object()], **{se.CHUNKS_ATTR: [chunk]}
        )
        return eng

    ok = engine([a, b], [("a", a), ("b", b)])
    ok.initialize()
    assert ok.fold_grad_clip is False
    with pytest.raises(RuntimeError, match="holds 1 parameters that are not a chunk's and the chunks hold 0"):
        engine([a, b, c], [("a", a), ("b", b)]).initialize()
    with pytest.raises(RuntimeError, match="holds 0 parameters that are not a chunk's and the chunks hold 1"):
        engine([a], [("a", a), ("b", b)]).initialize()
    with pytest.raises(RuntimeError, match="the slice build hook did not run"):
        bare = se.SliceEngine.__new__(se.SliceEngine)
        bare.module = types.SimpleNamespace(parameters=lambda: iter([a]), pp_stages=None)
        bare.initialize()


def test_a_recording_keeps_its_step_and_layout_and_an_old_file_has_none(tmp_path):
    rec = sr.Recording(2, 1, 0, "1f1b", 4, {(1, 0): (torch.ones(2),)}, {}, 3.5, 7, 2, 4)
    rec.save(str(tmp_path / "a.pt"))
    back = sr.Recording.load(str(tmp_path / "a.pt"))
    assert (back.step, back.dp_size, back.ep) == (7, 2, 4)
    blob = torch.load(str(tmp_path / "a.pt"), weights_only=True)
    del blob["step"], blob["data_layout"]
    torch.save(blob, str(tmp_path / "old.pt"))
    old = sr.Recording.load(str(tmp_path / "old.pt"))
    assert (old.step, old.dp_size, old.ep) == (None, None, None)
