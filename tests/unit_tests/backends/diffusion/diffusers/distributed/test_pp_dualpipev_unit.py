###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The zero-bubble V and DualPipeV schedules (``primus_diffusion_pp.schedule: zbv`` / ``dualpipev``), single process: the V placement
against torch's own mapping, the micro-batch rules against torch's schedule constructors, the order of the weight gradients in the
lowered action lists, every refusal as an accept / refuse pair, the engine's choices (loss rank, schedule class, hook scope), the
overlap hooks (identity outside the step, the barrier protocol of the two threads, failure of either thread) and the setup line.
The multi-process runs against the interleaved 1F1B are ``test_pp_dualpipev_cpu.py``."""

import random
import sys
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    pp_overlap as po,
)
from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    OVERLAPS,
    SCHEDULES,
    V_SCHEDULES,
    PipelineEngine,
    PpConfig,
    pipeline_identity_line,
    validate_pp,
    virtual_stage_ids,
)
from primus.backends.diffusion.diffusers.distributed.pp_virtual import (  # noqa: E402
    PLACEMENT,
    V_PLACEMENT,
    VirtualPipelineEngine,
    dualpipev_accepts,
    engine_class,
    placement,
    stage_rank,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fake_turbo_wgrad as fake,
)


def _check(schedule, sections=None, pp=2, grad_accum=8, pp_section=None, **kw):
    """``validate_pp`` of a V schedule with the given option sections (loaded after the components' declarations)."""
    from primus.backends.diffusion.diffusers import components

    components.load_all()
    loaded = {"primus_diffusion_pp": {"virtual_stages": 2, "schedule": schedule, **(pp_section or {})}}
    loaded.update(sections or {})
    options.load(loaded)
    base = dict(
        sharding="zero3",
        cp=1,
        tp=1,
        lora=False,
        quantized=False,
        grad_accum=grad_accum,
        objective="flow_matching",
    )
    base.update(kw)
    return validate_pp(pp, **base)


# ---------------------------------------------------------------- the schedule values


def test_zbv_and_dualpipev_are_schedule_values_and_overlap_is_a_key():
    assert "zbv" in SCHEDULES and "dualpipev" in SCHEDULES and set(V_SCHEDULES) == {"zbv", "dualpipev"}
    assert OVERLAPS == ("sequential", "threaded")


def test_the_config_reads_the_schedule_and_the_overlap(fresh_options):
    for name in ("zbv", "dualpipev"):
        options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": name}})
        cfg = PpConfig.from_options()
        assert (
            cfg.schedule == name and cfg.overlap == "sequential"
        ), "the overlap defaults to torch's sequential run"
    options.load(
        {"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "dualpipev", "overlap": "threaded"}}
    )
    assert PpConfig.from_options().overlap == "threaded"
    options.load(
        {"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "dualpipev", "overlap": "parallel"}}
    )
    with pytest.raises(ValueError, match="overlap must be one of"):
        PpConfig.from_options()


# ---------------------------------------------------------------- the V placement


@pytest.mark.parametrize("pp", [2, 3, 4, 8])
def test_the_v_placement_is_torchs_own(pp):
    from torch.distributed.pipelining.schedules import (
        generate_rank_to_stage_mapping,
        generate_stage_to_rank_mapping,
    )

    to_rank = dict(generate_stage_to_rank_mapping(pp, 2 * pp, style="v"))
    to_stages = dict(generate_rank_to_stage_mapping(pp, 2 * pp, style="v"))
    for stage in range(2 * pp):
        assert stage_rank(stage, pp, V_PLACEMENT) == to_rank[stage], (pp, stage)
    for rank in range(pp):
        assert virtual_stage_ids(pp, 2, rank, "v") == [rank, 2 * pp - 1 - rank]
        assert sorted(virtual_stage_ids(pp, 2, rank, "v")) == sorted(to_stages[rank])
        assert [stage_rank(s, pp, PLACEMENT) for s in virtual_stage_ids(pp, 2, rank, "looped")] == [
            rank,
            rank,
        ]
    # the first and the last stage are on rank 0 (the loss and the broadcast source), the two middle stages share rank pp - 1
    assert stage_rank(0, pp, V_PLACEMENT) == stage_rank(2 * pp - 1, pp, V_PLACEMENT) == 0
    assert stage_rank(pp - 1, pp, V_PLACEMENT) == stage_rank(pp, pp, V_PLACEMENT) == pp - 1


def test_the_placement_follows_the_schedule():
    assert placement("1f1b") == PLACEMENT == "looped"
    assert placement("zbv") == placement("dualpipev") == V_PLACEMENT == "v"
    for bad in (-1, 4):
        with pytest.raises(ValueError, match="does not exist"):
            stage_rank(bad, 2, V_PLACEMENT)
    with pytest.raises(ValueError, match="placement must be"):
        stage_rank(0, 2, "zigzag")
    with pytest.raises(ValueError, match="exactly 2 chunks"):
        virtual_stage_ids(2, 3, 0, "v")


# ---------------------------------------------------------------- torch's micro-batch rules and the dW order


def _mock_stage(pp, rank, stage):
    return SimpleNamespace(
        group_size=pp,
        num_stages=2 * pp,
        group_rank=rank,
        stage_index=stage,
        submod=None,
        is_first=stage == 0,
        is_last=stage == 2 * pp - 1,
    )


def _schedules(cls, pp, m):
    """The compute-action lists ``{rank: [_Action]}`` of torch's ``cls`` for ``pp`` ranks and ``m`` micro-batches, from the schedule
    constructor itself (mock stages: it builds and validates the whole schedule and raises on a count it does not take).
    """
    out = {}
    for rank in range(pp):
        stages = [_mock_stage(pp, rank, s) for s in virtual_stage_ids(pp, 2, rank, "v")]
        out[rank] = cls(stages, m, loss_fn=lambda *a: None).pipeline_order[rank]
    return out


@pytest.mark.parametrize("pp", [2, 4])
def test_the_dualpipev_micro_batch_rule_is_torchs_own_and_zbv_takes_every_count(pp):
    from torch.distributed.pipelining import ScheduleDualPipeV, ScheduleZBVZeroBubble

    for m in range(1, 4 * pp + 1):
        stages = [_mock_stage(pp, 0, s) for s in virtual_stage_ids(pp, 2, 0, "v")]
        try:
            ScheduleDualPipeV(stages, m, loss_fn=lambda *a: None)
            takes = True
        except ValueError:
            takes = False
        assert dualpipev_accepts(pp, m) == takes == (m >= 2 * pp), (pp, m)
        ScheduleZBVZeroBubble(stages, m, loss_fn=lambda *a: None)  # raises on a count it does not take


def _dw_calls(actions):
    """``(stage, microbatch)`` of every weight-gradient computation of a rank's action list, in order: the full backward and the
    weight half of the split one (the input half computes none), also inside an ``OVERLAP_F_B``."""
    from torch.distributed.pipelining.schedules import OVERLAP_F_B, _ComputationType

    out = []
    for action in actions:
        if action is None:  # an idle slot of the bare schedule
            continue
        subs = action.sub_actions if action.computation_type == OVERLAP_F_B else (action,)
        for a in subs:
            if a.computation_type in (_ComputationType.FULL_BACKWARD, _ComputationType.BACKWARD_WEIGHT):
                out.append((a.stage_index, a.microbatch_index))
    return out


@pytest.mark.parametrize("name", ["ScheduleZBVZeroBubble", "ScheduleDualPipeV"])
@pytest.mark.parametrize("pp", [2, 4])
def test_the_weight_gradients_land_in_micro_batch_order_per_stage(name, pp):
    """The bitwise claim against the interleaved 1F1B rests on it: each stage accumulates its weight gradients micro-batch by
    micro-batch, as the 1F1B does (fp32 accumulation is order dependent)."""
    import torch.distributed.pipelining as pipelining

    cls = getattr(pipelining, name)
    for m in range(1 if name == "ScheduleZBVZeroBubble" else 2 * pp, 4 * pp + 1):
        for rank, actions in _schedules(cls, pp, m).items():
            per_stage = {}
            for stage, mb in _dw_calls(actions):
                per_stage.setdefault(stage, []).append(mb)
            assert set(per_stage) == set(virtual_stage_ids(pp, 2, rank, "v")), (name, pp, m, rank)
            for stage, order in per_stage.items():
                assert order == list(range(m)), (name, pp, m, rank, stage, order)


def test_the_checker_finds_a_swapped_order():
    """The order test above fails on a schedule that lands two micro-batches' weight gradients the other way round."""
    from torch.distributed.pipelining.schedules import _Action, _ComputationType

    swapped = [
        _Action(0, _ComputationType.FULL_BACKWARD, 1),
        _Action(0, _ComputationType.FULL_BACKWARD, 0),
    ]
    order = [mb for _, mb in _dw_calls(swapped)]
    assert order != sorted(order)


# ---------------------------------------------------------------- what is refused, and what is not


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
def test_a_v_schedule_is_accepted_with_the_defaults(fresh_options, schedule):
    _check(schedule)


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize(
    "vs,match",
    [
        (1, "needs primus_diffusion_pp.virtual_stages: 2"),
        (3, "virtual_stages: 3 is not supported"),
        (4, "virtual_stages: 4 is not supported"),
    ],
)
def test_a_v_schedule_needs_exactly_two_chunks(fresh_options, schedule, vs, match):
    with pytest.raises(ValueError, match=match):
        _check(schedule, pp_section={"virtual_stages": vs})
    _check(schedule)


def test_dualpipev_needs_two_micro_batches_per_stage_and_zbv_takes_one(fresh_options):
    for m in (1, 2, 3):
        with pytest.raises(ValueError, match=r"gradient_accumulation_steps .* >= 4"):
            _check("dualpipev", grad_accum=m)
        _check("zbv", grad_accum=m)
    _check("dualpipev", grad_accum=4)
    _check("dualpipev", grad_accum=5)  # no divisibility rule
    with pytest.raises(ValueError, match=r">= 8"):
        _check("dualpipev", pp=4, grad_accum=7)
    _check("dualpipev", pp=4, grad_accum=8)


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
def test_activation_checkpointing_is_refused(fresh_options, schedule):
    with pytest.raises(ValueError, match="activation checkpointing"):
        _check(schedule, {"primus_diffusion_parallel": {"activation_checkpointing": True}})
    _check(schedule, {"primus_diffusion_parallel": {"activation_checkpointing": False}})


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
def test_the_grouped_gemm_is_refused_without_defer_wgrad_and_the_loop_is_not(fresh_options, schedule):
    # the message names the way out
    with pytest.raises(ValueError, match=r"expert_backend: grouped_mm.*defer_wgrad: true"):
        _check(schedule, {"primus_diffusion_moe": {"expert_backend": "grouped_mm"}})
    _check(schedule, {"primus_diffusion_moe": {"expert_backend": "loop"}})


GROUPED = {"primus_diffusion_moe": {"expert_backend": "grouped_mm"}}


def test_the_defer_wgrad_key_defaults_to_off_and_is_read(fresh_options):
    options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "zbv"}})
    assert PpConfig.from_options().defer_wgrad is False
    options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "zbv", "defer_wgrad": True}})
    assert PpConfig.from_options().defer_wgrad is True
    options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "zbv", "defer_wgrad": "maybe"}})
    with pytest.raises(ValueError, match="defer_wgrad must be true or false"):
        PpConfig.from_options()


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize("overlap", [None, "threaded"])
def test_defer_wgrad_lifts_the_grouped_gemm_refusal_on_the_v_schedules(
    fresh_options, monkeypatch, schedule, overlap
):
    fake.install(monkeypatch)  # a Turbo whose grouped_gemm takes wgrad_sink
    section = {"defer_wgrad": True, **({"overlap": overlap} if overlap and schedule == "dualpipev" else {})}
    # accepted: the key is on and the backend is the grouped GEMM
    _check(schedule, GROUPED, pp_section=section)
    # the same configuration with the key off (explicitly)
    with pytest.raises(ValueError, match="expert_backend: grouped_mm"):
        _check(schedule, GROUPED, pp_section={**section, "defer_wgrad": False})


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize("overlap", [None, "threaded"])
def test_defer_wgrad_is_refused_at_setup_by_a_turbo_whose_grouped_gemm_has_no_wgrad_sink(
    fresh_options, monkeypatch, schedule, overlap
):
    fake.install(monkeypatch)

    def grouped_gemm_without_the_sink(a, b, group_lens, group_offs, trans_b=False):
        raise AssertionError("not called at setup")

    monkeypatch.setattr(
        sys.modules["primus_turbo.pytorch.ops"], "grouped_gemm", grouped_gemm_without_the_sink
    )
    section = {"defer_wgrad": True, **({"overlap": overlap} if overlap and schedule == "dualpipev" else {})}
    with pytest.raises(
        ValueError, match=r"grouped_gemm takes wgrad_sink.*feat/grouped_gemm/deferred-wgrad-sink"
    ):
        _check(schedule, GROUPED, pp_section=section)
    # the key off: the same Turbo is not asked (the grouped GEMM is refused for its own reason, the loop backend is accepted)
    _check(schedule, {"primus_diffusion_moe": {"expert_backend": "loop"}})


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
def test_defer_wgrad_is_refused_at_setup_when_turbo_cannot_be_inspected(fresh_options, monkeypatch, schedule):
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", None)  # an import of it raises ImportError
    with pytest.raises(ValueError, match=r"defer_wgrad: true needs .*grouped_gemm cannot be inspected here"):
        _check(schedule, GROUPED, pp_section={"defer_wgrad": True})


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize("backend", ["loop", "bmm", None])
def test_defer_wgrad_without_the_grouped_gemm_is_refused(fresh_options, schedule, backend):
    sections = {} if backend is None else {"primus_diffusion_moe": {"expert_backend": backend}}
    with pytest.raises(ValueError, match=r"defer_wgrad: true defers .* needs .*expert_backend: grouped_mm"):
        _check(schedule, sections, pp_section={"defer_wgrad": True})


@pytest.mark.parametrize("schedule, virtual", [("1f1b", 2), ("1f1b", 1), ("gpipe", 1)])
def test_defer_wgrad_needs_a_v_schedule(fresh_options, schedule, virtual):
    with pytest.raises(ValueError, match=r"defer_wgrad: true needs .*schedule: zbv or dualpipev"):
        _check(schedule, GROUPED, pp_section={"defer_wgrad": True, "virtual_stages": virtual})


def test_defer_wgrad_without_pipeline_parallelism_is_refused(fresh_options):
    with pytest.raises(ValueError, match="defer_wgrad set without pipeline parallelism"):
        _check("zbv", GROUPED, pp=1, pp_section={"defer_wgrad": True})


def test_the_identity_line_names_the_deferred_weight_gradients(fresh_options):
    options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "zbv"}})
    plain = pipeline_identity_line(2, PpConfig.from_options(), 8)
    options.load({"primus_diffusion_pp": {"virtual_stages": 2, "schedule": "zbv", "defer_wgrad": True}})
    line = pipeline_identity_line(2, PpConfig.from_options(), 8)
    assert "W step" not in plain and "expert weight gradients in the W step" in line


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(cp=2), "context parallelism"),
        (dict(tp=2), "tensor parallelism"),
        (dict(quantized=True), "low-precision"),
        (dict(lora=True), "LoRA"),
        (dict(sharding="ddp"), "sharding: ddp"),
        (dict(dp_replicate=2), "hybrid sharding"),
        (dict(checkpoints=True), "a checkpoint or export"),
    ],
)
def test_the_refusals_every_pipeline_has_hold_with_a_v_schedule(fresh_options, schedule, kw, match):
    with pytest.raises(ValueError, match=match):
        _check(schedule, **kw)


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize(
    "section,match",
    [
        ({"primus_diffusion_compile": {"enable": True}}, "compile"),
        ({"primus_diffusion_validation": {"every_n_steps": 10}}, "validation sampling"),
    ],
)
def test_the_option_driven_refusals_hold_with_a_v_schedule(fresh_options, schedule, section, match):
    with pytest.raises(ValueError, match=match):
        _check(schedule, section)


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
@pytest.mark.parametrize(
    "section,match",
    [
        (
            {"record_pipeline": "/tmp/p_{pp_rank}_{dp_rank}_{step}.pt"},
            "record_pipeline records a .*1f1b pipeline",
        ),
        (
            {"record_actions": "/tmp/a_{pp_rank}_{dp_rank}.jsonl"},
            "is not supported yet with .*record_actions",
        ),
        ({"record_warmup_steps": 0}, "is not supported yet with .*record_warmup_steps"),
        ({"stage_metadata": "dynamic"}, "is not supported yet with .*stage_metadata: dynamic"),
        ({"split": [1, 1, 1, 1]}, "is not supported yet with .*split"),
        ({"balance": "cost"}, "is not supported yet with .*balance"),
    ],
)
def test_the_unwired_pipeline_keys_are_refused_with_a_v_schedule(fresh_options, schedule, section, match):
    with pytest.raises(ValueError, match=match):
        _check(schedule, pp_section=section)


def test_the_overlap_key_is_dualpipevs_only(fresh_options):
    for schedule in ("1f1b", "gpipe", "zbv"):
        with pytest.raises(ValueError, match="overlap is the OVERLAP_F_B of .*schedule: dualpipev"):
            _check(
                schedule,
                pp_section={"overlap": "sequential", "virtual_stages": 2 if schedule != "gpipe" else 1},
            )
    _check("dualpipev", pp_section={"overlap": "sequential"})
    _check("dualpipev", pp_section={"overlap": "threaded"})
    _check("dualpipev")  # unset: sequential


_V_MODES = (("zbv", None), ("dualpipev", "sequential"), ("dualpipev", "threaded"))


def _v_check(schedule, overlap, parallel):
    _check(
        schedule,
        {"primus_diffusion_parallel": parallel},
        pp_section={"overlap": overlap} if overlap else None,
    )


@pytest.mark.parametrize("schedule, overlap", _V_MODES)
def test_the_v_schedules_refuse_an_explicit_reshard_after_forward_in_every_overlap_mode(
    fresh_options, schedule, overlap
):
    """Torch's input / weight backward split reads a stage's parameters before FSDP2 re-gathers them: with the parameters resharded
    after the forward the weight half finds them sharded and their gradients are lost or wrong. One sentence, naming the key.
    """
    key = "reshard_after_forward"
    with pytest.raises(
        ValueError,
        match=f"schedule: {schedule} is refused with .*{key}: true: .*before FSDP2 re-gathers them",
    ):
        _v_check(schedule, overlap, {key: True})
    _v_check(schedule, overlap, {key: False})
    _v_check(schedule, overlap, {})  # unset: the pipeline default is false


@pytest.mark.parametrize("schedule, overlap", _V_MODES)
def test_the_v_schedules_refuse_an_explicit_reshard_root_after_forward_in_every_overlap_mode(
    fresh_options, schedule, overlap
):
    """Each chunk is its own FSDP2 root and the root's own parameters (embedders, final projection) are resharded after the forward
    too: the weight half finds them sharded. A blank value is unset (the root follows the unit value, checked on its own).
    """
    key = "reshard_root_after_forward"
    with pytest.raises(ValueError, match=f"schedule: {schedule} is refused with .*{key}: true: "):
        _v_check(schedule, overlap, {key: True})
    with pytest.raises(ValueError, match=f"{key}: true"):
        _v_check(schedule, overlap, {"reshard_after_forward": False, key: "true"})
    _v_check(schedule, overlap, {key: False})
    _v_check(schedule, overlap, {key: ""})


def test_the_interleaved_schedule_takes_resharded_chunks(fresh_options):
    """Its backward is the full one, so FSDP2's own hooks re-gather in time."""
    for key in ("reshard_after_forward", "reshard_root_after_forward"):
        _check("1f1b", {"primus_diffusion_parallel": {key: True}}, pp_section={"virtual_stages": 2})


def test_the_engine_refuses_a_resolved_reshard_of_the_v_schedules(fresh_options):
    """The values the FSDP policy applies: setup sees only an explicit true, a value a perf policy resolved to true is refused when
    the engine builds the schedule. An unset root follows the unit value, ``zero2`` never reshards."""
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.distributed.pp_virtual import (
        refuse_resharded_v_chunks,
    )

    components.load_all()
    ns = "primus_diffusion_parallel"

    def load(**kw):
        options.load({ns: kw})

    for schedule in ("zbv", "dualpipev"):
        load(reshard_after_forward=False)
        refuse_resharded_v_chunks(schedule)  # unit false, root unset: accepted
        load(reshard_after_forward=False, reshard_root_after_forward=False)
        refuse_resharded_v_chunks(schedule)
        load(reshard_after_forward=False, reshard_root_after_forward=True)
        with pytest.raises(
            ValueError, match=f"schedule: {schedule} is refused with .*reshard_root_after_forward: true"
        ):
            refuse_resharded_v_chunks(schedule)
        load(reshard_after_forward=True, reshard_root_after_forward=False)
        with pytest.raises(
            ValueError, match=f"schedule: {schedule} is refused with .*reshard_after_forward: true"
        ):
            refuse_resharded_v_chunks(schedule)
        load(reshard_after_forward=True)  # the root follows the unit value
        with pytest.raises(ValueError, match="reshard_after_forward: true"):
            refuse_resharded_v_chunks(schedule)
        load(sharding="zero2", reshard_after_forward=True, reshard_root_after_forward=True)
        refuse_resharded_v_chunks(schedule)  # zero2: neither the unit nor the root reshards


@pytest.mark.parametrize("schedule, overlap", _V_MODES)
def test_the_engine_refuses_the_v_schedules_before_it_builds_them_with_the_default_reshard(
    fresh_options, schedule, overlap
):
    """Nothing resolved ``reshard_after_forward`` (no perf policy ran): the FSDP policy's own default is true, so the engine refuses."""
    eng = _engine(schedule, overlap or "sequential")
    with pytest.raises(
        ValueError, match=f"schedule: {schedule} is refused with .*reshard_after_forward: true"
    ):
        eng._build_schedule(None, None, None)


def test_the_interleaved_schedule_and_the_gpipe_refusal_are_unchanged(fresh_options):
    _check("1f1b", pp_section={"virtual_stages": 2})
    with pytest.raises(ValueError, match="multiple of its number of rounds"):
        _check("1f1b", grad_accum=5)
    with pytest.raises(
        ValueError, match="schedule: gpipe .*set primus_diffusion_pp.schedule: 1f1b, zbv or dualpipev"
    ):
        _check("gpipe")


# ---------------------------------------------------------------- the engine's choices


def _engine(schedule="dualpipev", overlap="sequential", pp=2, rank=0):
    eng = VirtualPipelineEngine.__new__(VirtualPipelineEngine)
    eng.pp_config = PpConfig(schedule=schedule, virtual_stages=2, overlap=overlap)
    dims = SimpleNamespace(pp=pp, is_mp_src=lambda r: r == 0)
    pm = SimpleNamespace(dims=dims, rank=rank, pp_rank=rank)
    eng._pmesh = lambda: pm
    return eng


def test_the_engine_class_and_the_schedule_class_follow_the_schedule():
    from torch.distributed.pipelining import (
        ScheduleDualPipeV,
        ScheduleInterleaved1F1B,
        ScheduleZBVZeroBubble,
    )

    for name, cls in (
        ("1f1b", ScheduleInterleaved1F1B),
        ("zbv", ScheduleZBVZeroBubble),
        ("dualpipev", ScheduleDualPipeV),
    ):
        assert engine_class(PpConfig(schedule=name, virtual_stages=2)) is VirtualPipelineEngine
        assert _engine(name)._schedule_class() is cls
    assert engine_class(PpConfig(schedule="1f1b")) is PipelineEngine


def test_the_loss_is_on_the_last_pipeline_rank_of_the_looped_schedule_and_on_rank_zero_of_the_v():
    for pp in (2, 4):
        assert _engine("1f1b", pp=pp)._loss_pp_rank(SimpleNamespace(dims=SimpleNamespace(pp=pp))) == pp - 1
        for name in V_SCHEDULES:
            assert _engine(name, pp=pp)._loss_pp_rank(SimpleNamespace(dims=SimpleNamespace(pp=pp))) == 0
    # the rank that holds the step's outputs: the loss holder, which is also the model-parallel source of the first stage
    assert _engine("zbv", rank=0).is_mp_src_rank_with_outputs() is True
    assert _engine("zbv", rank=1).is_mp_src_rank_with_outputs() is False


def test_the_schedule_scope_installs_the_hooks_only_for_the_threaded_overlap():
    for eng in (_engine("1f1b"), _engine("zbv"), _engine("dualpipev", "sequential")):
        assert not eng._threaded()
        with eng._schedule_scope():
            assert not po.COORDINATOR.installed
    eng = _engine("dualpipev", "threaded")
    assert eng._threaded() and not _engine("zbv", "threaded")._threaded(), "the overlap is dualpipev's only"
    with eng._schedule_scope():
        assert po.COORDINATOR.installed
    assert not po.COORDINATOR.installed


@pytest.fixture
def priority_warnings(monkeypatch):
    """A ROCm device pretended, the variable unset, the once-per-process flag reset, rank 0's logger recorded."""
    seen = []
    monkeypatch.setattr(po, "_on_hip", lambda: True)
    monkeypatch.setattr(po, "_PRIORITY_WARNED", False)
    monkeypatch.setattr(po, "_warn_rank_0", seen.append)
    monkeypatch.delenv(po.PRIORITY_ENV, raising=False)
    return seen


def _enter_threaded_steps(n):
    eng = _engine("dualpipev", "threaded")
    for _ in range(n):
        with eng._schedule_scope():
            pass


@pytest.mark.parametrize("value", [None, "1", "", "false"])
def test_the_threaded_overlap_warns_once_when_the_stream_priority_is_not_honoured(
    priority_warnings, monkeypatch, value
):
    if value is not None:
        monkeypatch.setenv(po.PRIORITY_ENV, value)
    _enter_threaded_steps(3)  # three steps, one warning
    assert len(priority_warnings) == 1
    message = priority_warnings[0]
    assert po.PRIORITY_ENV in message and 'env: {DEBUG_HIP_IGNORE_STREAM_PRIORITY: "0"}' in message
    assert ("unset" if value is None else repr(value)) in message
    assert po.warn_if_stream_priority_ignored() is False, "once per process: a later call logs nothing"
    assert len(priority_warnings) == 1


@pytest.mark.parametrize("value", ["0", " 0 "])
def test_the_threaded_overlap_does_not_warn_when_the_stream_priority_is_honoured(
    priority_warnings, monkeypatch, value
):
    monkeypatch.setenv(po.PRIORITY_ENV, value)
    _enter_threaded_steps(2)
    assert po.warn_if_stream_priority_ignored() is False
    assert priority_warnings == []
    assert po._PRIORITY_WARNED is False, "nothing was said, so nothing is remembered"


@pytest.mark.parametrize("value", [None, "1", "0"])
def test_no_other_schedule_and_no_sequential_overlap_reaches_the_stream_priority_warning(
    priority_warnings, monkeypatch, value
):
    if value is not None:
        monkeypatch.setenv(po.PRIORITY_ENV, value)
    for eng in (
        _engine("1f1b"),
        _engine("zbv"),
        _engine("zbv", "threaded"),
        _engine("dualpipev", "sequential"),
    ):
        with eng._schedule_scope():
            pass
    assert priority_warnings == []
    assert po._PRIORITY_WARNED is False


def test_the_stream_priority_warning_needs_a_rocm_device(monkeypatch):
    seen = []
    monkeypatch.setattr(po, "_PRIORITY_WARNED", False)
    monkeypatch.setattr(po, "_warn_rank_0", seen.append)
    monkeypatch.delenv(po.PRIORITY_ENV, raising=False)
    for hip, available, want in (
        ("7.1.0", True, True),  # a ROCm build with a device
        ("7.1.0", False, False),  # a ROCm build, no device (a CPU run)
        (None, True, False),  # a CUDA build: the HIP variable means nothing there
        (None, False, False),
    ):
        monkeypatch.setattr(torch.version, "hip", hip, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda available=available: available)
        assert po._on_hip() is want
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    _enter_threaded_steps(2)  # the CPU test process itself: no ROCm device, no warning, nothing remembered
    assert seen == [] and po._PRIORITY_WARNED is False


def test_the_stream_priority_warning_goes_through_the_rank_zero_logger_and_falls_back_to_the_module_logger(
    monkeypatch, caplog
):
    import primus.core.utils.module_utils as module_utils

    got = []
    monkeypatch.setattr(module_utils, "warning_rank_0", got.append)
    po._warn_rank_0("one")
    assert got == ["[Primus:Diffusion] one"]

    def broken(message):
        raise RuntimeError("no logger")

    monkeypatch.setattr(module_utils, "warning_rank_0", broken)
    with caplog.at_level("WARNING", logger=po.__name__):
        po._warn_rank_0("two")
    assert [r.getMessage() for r in caplog.records if r.name == po.__name__] == ["two"]


def test_the_identity_line_names_the_schedule():
    zbv = pipeline_identity_line(2, PpConfig(schedule="zbv", virtual_stages=2), 8)
    seq = pipeline_identity_line(2, PpConfig(schedule="dualpipev", virtual_stages=2), 8)
    thr = pipeline_identity_line(2, PpConfig(schedule="dualpipev", virtual_stages=2, overlap="threaded"), 8)
    il = pipeline_identity_line(2, PpConfig(virtual_stages=2), 8)
    assert "virtual_stages 2 stages 4 schedule zbv (zero-bubble V) world 8" in zbv
    assert "schedule dualpipev (DualPipeV, overlap sequential) world 8" in seq
    assert "schedule dualpipev (DualPipeV, overlap threaded) world 8" in thr
    assert "schedule 1f1b (interleaved 1f1b) world 8" in il


# ---------------------------------------------------------------- the overlap hooks outside a step


def test_the_hooks_are_the_tensor_itself_outside_the_threaded_step():
    assert not po.COORDINATOR.installed and not po.COORDINATOR.enabled, "the hooks are off outside a step"
    x = torch.randn(4, 3, requires_grad=True)
    for name in "ABCD":
        assert po.sync_hook(x, name) is x


def test_the_hooks_are_identities_in_the_graph_inside_the_step_and_do_not_block_without_an_action():
    x = torch.randn(4, 3, requires_grad=True)
    with po.COORDINATOR.install():
        with pytest.raises(RuntimeError, match="already installed"):
            with po.COORDINATOR.install():
                pass
        y = x
        for name in "ABCD":
            y = po.sync_hook(y, name)
        assert (
            y is not x
            and torch.equal(y, x)
            and y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        )
        (y * 2).sum().backward()  # no action has enabled the barrier: neither direction waits
    assert torch.equal(x.grad, torch.full_like(x, 2.0))
    assert not po.COORDINATOR.installed


def test_the_expert_parallel_modules_carry_the_hooks_and_the_layers_are_counted():
    from primus.backends.diffusion.diffusers.distributed.ep import PrimusEpExperts
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceExperts,
    )

    assert PrimusEpExperts.overlap_hooks is True and TokenChoiceExperts.overlap_hooks is True

    def layer(group, size):
        m = torch.nn.Module()
        m.overlap_hooks, m._ep_group, m._ep_size = True, group, size
        return m

    stage = torch.nn.Sequential(
        layer(object(), 2), torch.nn.Linear(2, 2), layer(object(), 4), layer(None, 2), layer(object(), 1)
    )
    assert (
        po.count_hooked_layers(stage) == 2
    ), "only the layers with an expert-parallel group of more than one rank"
    assert po.count_hooked_layers(torch.nn.Linear(2, 2)) == 0


# ---------------------------------------------------------------- the barrier protocol of the two threads


def _drive(lf, lb, delays, timeout=20.0):
    """One coordinated action on a fresh coordinator: a forward thread over ``lf`` layers (hooks ``A B C D``; the all-to-alls are
    ``A -> B`` and ``C -> D``) and a backward thread over ``lb`` layers (``D' C' B' A'``; the all-to-alls are ``D' -> C'`` and
    ``B' -> A'``), each sleeping ``delays(role, point)`` seconds in every region. Returns ``(violations, errors, alive)``: the moments
    both threads were inside an all-to-all, the exceptions, and the threads that did not finish."""
    co = po.HookCoordinator()
    co.enable(min(lf, lb))
    lock = threading.Lock()
    in_comm = {"forward": False, "backward": False}
    violations, errors = [], []

    def region(role, point, comm):
        if comm:
            with lock:
                if in_comm["backward" if role == "forward" else "forward"]:
                    violations.append((role, point))
                in_comm[role] = True
        time.sleep(delays(role, point))
        if comm:
            with lock:
                in_comm[role] = False

    def forward():
        try:
            for layer in range(lf):
                co.forward_hook("A")
                region("forward", ("dispatch", layer), True)
                co.forward_hook("B")
                region("forward", ("experts", layer), False)
                co.forward_hook("C")
                region("forward", ("combine", layer), True)
                co.forward_hook("D")
                region("forward", ("next", layer), False)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            co.disable()

    def backward():
        try:
            for layer in range(lb):
                co.backward_hook("D")
                region("backward", ("combine", layer), True)
                co.backward_hook("C")
                region("backward", ("experts", layer), False)
                co.backward_hook("B")
                region("backward", ("dispatch", layer), True)
                co.backward_hook("A")
                region("backward", ("next", layer), False)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            co.disable()

    threads = [threading.Thread(target=forward, daemon=True), threading.Thread(target=backward, daemon=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    alive = [t for t in threads if t.is_alive()]
    co.disable()  # releases a thread that waits, if the test is about to fail
    return violations, errors, alive


_LAYER_COUNTS = [(1, 1), (2, 2), (3, 3), (1, 3), (3, 1), (2, 4), (4, 2), (0, 2), (2, 0)]


@pytest.mark.parametrize("lf,lb", _LAYER_COUNTS)
def test_at_most_one_thread_is_in_an_all_to_all_whatever_the_timing(lf, lb):
    """The property the expert-parallel ranks rely on: with at most one thread in a collective, every rank issues its collectives in
    the same order. Seeded random delays in every region of both threads; both threads finish."""
    for seed in range(12):
        rng = random.Random(1000 * lf + 10 * lb + seed)
        table = {}

        def delays(role, point, rng=rng, table=table):
            key = (role, point)
            if key not in table:
                table[key] = rng.choice([0.0, 0.0, 0.001, 0.004])
            return table[key]

        violations, errors, alive = _drive(lf, lb, delays)
        assert not alive and not errors, (lf, lb, seed, errors)
        assert not violations, (lf, lb, seed, violations)


def test_a_slow_forward_combine_does_not_shift_the_pairs():
    """TorchTitan's backward hook reads the forward thread's layer count to know whether it is on its first hook; a forward thread
    that is still in its combine all-to-all when the backward thread reaches the next layer's ``D'`` shifted the pairs by one and
    put both threads in an all-to-all. The backward thread keeps its own flag."""

    def slow_forward_combine(role, point):
        return 0.05 if role == "forward" and point[0] == "combine" else 0.0

    violations, errors, alive = _drive(3, 3, slow_forward_combine)
    assert not alive and not errors and not violations, (violations, errors)

    def slow_backward(role, point):
        return 0.05 if role == "backward" and point[0] in ("combine", "dispatch") else 0.0

    violations, errors, alive = _drive(3, 3, slow_backward)
    assert not alive and not errors and not violations, (violations, errors)


def test_a_stage_without_expert_parallel_layers_is_not_coordinated():
    co = po.HookCoordinator()
    co.enable(0)
    assert not co.enabled
    for name in "ABCD":  # one thread, no partner: nothing waits
        co.forward_hook(name)
        co.backward_hook(name)
    co.enable(1)
    assert co.enabled
    co.forward_hook(
        "D"
    )  # the last coordinated layer ended: the coordination switches itself off (nothing waits for a partner)
    assert not co.enabled


# ---------------------------------------------------------------- the callback: both threads, either failing


class _FakeStage:
    def __init__(self, index, n, fwd=None, bwd=None, layers=1):
        self.stage_index, self.is_first, self.is_last = index, index == 0, index == n - 1
        self.device = torch.device("cpu")
        self.submod = torch.nn.Module()
        for _ in range(layers):
            m = torch.nn.Module()
            m.overlap_hooks, m._ep_group, m._ep_size = True, object(), 2
            self.submod.add_module(f"l{len(self.submod._modules)}", m)
        self._fwd, self._bwd = fwd, bwd
        self.threads = {}
        self.state = {}

    def forward_one_chunk(self, mb, args, kwargs):
        self.threads["forward"] = threading.current_thread().name
        if self._fwd is not None:
            self._fwd()
        return torch.zeros(1)

    def backward_one_chunk(self, mb, loss=None, full_backward=True, last_backward=False):
        self.threads["backward"] = threading.current_thread().name
        self.state["grad"] = torch.is_grad_enabled()
        self.state["autocast"] = torch.is_autocast_enabled("cpu")
        self.state["dtype"] = torch.get_autocast_dtype("cpu")
        if self._bwd is not None:
            self._bwd()

    def set_local_fwd_input(self, *a):
        pass

    def set_local_bwd_input(self, *a):
        pass

    def get_local_bwd_output(self, mb):
        return None


def _runtime(stages):
    from collections import defaultdict

    from torch.distributed.pipelining.schedules import _PipelineScheduleRuntime

    sched = object.__new__(_PipelineScheduleRuntime)
    sched._stages = stages
    sched.fwd_recv_ops, sched.bwd_recv_ops = {}, {}
    sched.backward_counter = defaultdict(int)
    sched._n_microbatches = 4
    sched._assert_unsharded = lambda stage: None
    sched._maybe_get_loss = lambda stage, mb: None
    sched._maybe_compute_loss = lambda stage, output, targets, mb: None
    return sched


def _overlap_action(fwd_stage, bwd_stage):
    from torch.distributed.pipelining.schedules import (
        OVERLAP_F_B,
        _Action,
        _ComputationType,
    )

    subs = (
        _Action(fwd_stage, _ComputationType.FORWARD, 0),
        _Action(bwd_stage, _ComputationType.FULL_BACKWARD, 0),
    )
    return _Action(fwd_stage, OVERLAP_F_B, None, sub_actions=subs)


def _ctx(sched):
    return SimpleNamespace(schedule_ref=sched, arg_mbs=[(torch.zeros(1),)], kwarg_mbs=[{}], target_mbs=None)


def test_the_callback_runs_the_backward_on_a_thread_with_the_schedule_threads_state():
    stages = [_FakeStage(1, 4), _FakeStage(2, 4)]
    fwd, bwd = stages[1], stages[0]  # stage 2 forward with stage 1 backward (distinct, both on this rank)
    sched = _runtime(stages)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        po.overlap_callback(_overlap_action(2, 1), _ctx(sched))
    assert fwd.threads["forward"] == threading.current_thread().name
    assert bwd.threads["backward"] == po.BACKWARD_THREAD_NAME
    assert bwd.state == {
        "grad": True,
        "autocast": True,
        "dtype": torch.bfloat16,
    }, "the backward thread has the autocast state"
    assert not po.COORDINATOR.enabled
    # without autocast on the schedule thread: none on the backward thread
    po.overlap_callback(_overlap_action(2, 1), _ctx(_runtime(stages)))
    assert bwd.state["autocast"] is False


def test_a_forward_failure_releases_the_backward_thread_and_is_raised():
    def forward():
        raise RuntimeError("forward failed")  # before the forward's first hook: the backward waits for it

    def backward():
        po.COORDINATOR.backward_hook("D")  # the unpaired first hook
        po.COORDINATOR.backward_hook("C")  # waits for the forward's ``A``, which never comes

    stages = [_FakeStage(1, 4, bwd=backward), _FakeStage(2, 4, fwd=forward)]
    with pytest.raises(RuntimeError, match="forward failed"):
        po.overlap_callback(_overlap_action(2, 1), _ctx(_runtime(stages)))
    assert not po.COORDINATOR.enabled


def test_a_backward_failure_releases_the_forward_thread_and_is_raised():
    def forward():
        po.COORDINATOR.forward_hook("A")
        po.COORDINATOR.forward_hook("B")  # waits for a partner that is gone

    def backward():
        po.COORDINATOR.backward_hook("D")
        raise ValueError("backward failed")

    stages = [_FakeStage(1, 4, bwd=backward), _FakeStage(2, 4, fwd=forward)]
    with pytest.raises(ValueError, match="backward failed"):
        po.overlap_callback(_overlap_action(2, 1), _ctx(_runtime(stages)))
    assert not po.COORDINATOR.enabled


def test_when_both_fail_the_forward_failure_is_the_one_raised():
    def forward():
        raise RuntimeError("forward failed")

    def backward():
        raise ValueError("backward failed")

    stages = [_FakeStage(1, 4, bwd=backward), _FakeStage(2, 4, fwd=forward)]
    with pytest.raises(RuntimeError, match="forward failed"):
        po.overlap_callback(_overlap_action(2, 1), _ctx(_runtime(stages)))


def test_the_callback_refuses_what_is_not_an_overlap_of_two_stages():
    from torch.distributed.pipelining.schedules import OVERLAP_F_B, _Action

    stages = [_FakeStage(1, 4), _FakeStage(2, 4)]
    with pytest.raises(ValueError, match="two different stages"):
        po.overlap_callback(_overlap_action(2, 2), _ctx(_runtime(stages)))
    with pytest.raises(ValueError, match="forward and a backward sub-action"):
        po.overlap_callback(_Action(2, OVERLAP_F_B, None, sub_actions=None), _ctx(_runtime(stages)))
    with pytest.raises(TypeError, match="_PipelineScheduleRuntime"):
        po.overlap_callback(_overlap_action(2, 1), _ctx(SimpleNamespace()))


def test_the_callback_refuses_a_pair_that_is_not_a_forward_and_a_full_backward():
    """A split backward in the pair would be run as a full one and its ``W`` would add the weight gradient a second time."""
    from torch.distributed.pipelining.schedules import (
        OVERLAP_F_B,
        _Action,
        _ComputationType,
    )

    stages = [_FakeStage(1, 4), _FakeStage(2, 4)]
    for fwd_type, bwd_type in (
        (_ComputationType.FORWARD, _ComputationType.BACKWARD_INPUT),
        (_ComputationType.FULL_BACKWARD, _ComputationType.FORWARD),
        (_ComputationType.FORWARD, _ComputationType.FORWARD),
    ):
        subs = (_Action(2, fwd_type, 0), _Action(1, bwd_type, 0))
        with pytest.raises(ValueError, match="pairs a FORWARD with a FULL_BACKWARD"):
            po.overlap_callback(_Action(2, OVERLAP_F_B, None, sub_actions=subs), _ctx(_runtime(stages)))
